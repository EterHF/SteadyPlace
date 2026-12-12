"""Run a job with the experiment conditions on the plant side of the sensor port."""

from functools import partial
from math import cos, sin

import mujoco as mj
import numpy as np

from sim.contours import ContourReader
from sim.control import Innovation
from sim.environment import PackageCell
from sim.model import TRAVEL
from sim.placement import INSPECT, place_until_empty
from sim.policy import (
    ACTION_DIM,
    FREEZE_S,
    MODES,
    TERMINAL_S,
    FeedbackPlacement,
    frame_record,
    neutral,
    observe,
)
from sim.registration import RESIDUALS, Guidance
from sim.scoring import ScoredContactCell, paired_transport
from sim.single import analytic_action, finalize, make_policy, verify_records


def waveform(windows, t):
    force = 0.0
    for start, duration, size in windows:
        if start <= t < start + duration:
            ramp = min(0.040, 0.25 * duration)
            edge = min(1.0, (t - start) / ramp, (start + duration - t) / ramp)
            force += size * 0.5 * (1.0 - cos(np.pi * edge))
    return force


class Station(ScoredContactCell):
    def __init__(self, scenario, evaluation):
        self.physical = scenario["plant"]
        self.evaluation = evaluation
        self.onset = None
        self.estimate = Innovation()
        super().__init__(scenario["job"])
        self.wrist = self.model.body("hand").id
        self.camera_profile.update(ms=self.physical["delay_ms"], drop=self.physical["drop"])
        self.reader = ContourReader(self.reader)

    def station_model(self, n):
        model = super().station_model(n)
        if self.physical.get("payload"):
            for i, (scale, shift) in zip(self.sequence, self.physical["payload"], strict=True):
                body = model.body(f"block{i + 1}").id
                model.body_mass[body] *= scale
                model.body_inertia[body] *= scale
                model.body_ipos[body, 1] += shift
            mj.mj_setConst(model, mj.MjData(model))
        return model

    def rail(self):
        t = float(self.data.time)
        modulation, rate, phase = self.physical["modulation"]
        theta = rate * t + phase
        angle = self.omega * t + self.tray_phase + modulation * sin(theta)
        speed = self.omega + modulation * rate * cos(theta)
        accel = -modulation * rate**2 * sin(theta)
        return (
            TRAVEL * cos(angle),
            -TRAVEL * speed * sin(angle),
            -TRAVEL * (speed**2 * cos(angle) + accel * sin(angle)),
        )

    def tray_reference(self):
        pos, vel, self.rail_acc = self.rail()
        return pos, vel

    def _tray_inertial_force(self, tray_mass, displacement_reference):
        return tray_mass * self.rail_acc

    def begin_measure(self, stage):
        if stage == "grip":
            self.onset = None
        if stage == "touch" and self.onset is None:
            self.onset = float(self.data.time)
        if self.evaluation:
            super().begin_measure(stage)

    def score_motion(self, stage):
        if self.evaluation:
            super().score_motion(stage)

    def apply_actuators(self, effort, grip):
        # The plant receives the scheduled load. The estimator only receives motor commands and encoders.
        elapsed = float(self.data.time) - self.onset if self.onset is not None else None
        force = 0.0 if elapsed is None else waveform(self.physical["forces"], elapsed)
        self.data.xfrc_applied[self.wrist, 1] = force
        observe_arm = self.stage in ("descend", "touch", "settle", "open")
        if observe_arm:
            self.estimate.predict(self.arm, effort, self.dt)
        super().apply_actuators(effort, grip)
        if observe_arm:
            self.estimate.update(self.arm.data.qvel, self.dt)
        else:
            self.estimate.filtered.fill(0.0)


def verify_actions(records, mode, actor, exploration, freeze, forecast):
    rng = None if exploration is None else np.random.default_rng(exploration)
    for record in records:
        previous = None
        for step in record["steps"]:
            packet = step["packet"]
            obs = observe(packet, mode, forecast)
            if freeze and packet["elapsed"] > FREEZE_S + 1.0e-8:
                action = previous
            elif actor is None:
                action = rng.uniform(-1.0, 1.0, ACTION_DIM)
            else:
                action = actor.act(obs, neutral(obs), rng)
            if obs.tolist() != step["obs"] or action.tolist() != step["action"]:
                raise ValueError("Action replay did not match the delivered observation")
            previous = action


def single_training(job, seed, actor, *, randomized=False):
    """The placement-level baseline learns on its original undisturbed jobs."""
    rng = np.random.default_rng(seed)

    def select(obs):
        if actor is None:
            return rng.uniform(-1.0, 1.0, 3)
        return actor.act(obs, analytic_action(obs), rng)

    cell = Station(job, False) if randomized else PackageCell(job)
    records = []
    try:
        _, stop, end = place_until_empty(cell.sensor_port(), make_policy(select, records))
        finalize(records, stop, end)
        verify_records(records)
        fields = ("observation", "action", "reward", "next_observation", "done")
        return [{k: record[k] for k in fields} for record in records]
    finally:
        cell.close()


def rollout(case, method, actor=None, *, exploration=None, forecast=None, upper=None,
            review=False, transport=False):
    """Training returns sensor records. Only evaluation requests physical scores."""
    mode, _, option = method.partition("_")
    if method == "fixed_split":
        mode, option = method, ""
    training = exploration is not None
    learn_alignment = training and option in ("learned", *RESIDUALS)
    if training and (review or transport):
        raise ValueError("Post-task physical diagnostics are evaluation only")
    # Exploration for the upper policy must not also perturb the frozen M2 servo.
    servo_seed = None if learn_alignment else exploration
    rng = None if servo_seed is None else np.random.default_rng(servo_seed)
    records = []
    cell = Station(case, not training)
    try:
        freeze = option == "frozen"
        if mode in ("fixed_split", "coupled"):
            from supplementary.contact import ContactPlacement

            policy = partial(ContactPlacement, mode=mode)
        elif mode in ("single", "matched"):
            policy = make_policy(lambda obs: actor.act(obs, analytic_action(obs)), records)
        elif mode in MODES and (actor is not None or rng is not None):
            policy = partial(
                FeedbackPlacement,
                mode=mode,
                actor=actor,
                rng=rng,
                records=records,
                innovation=cell.estimate.read,
                freeze=freeze,
                forecast=forecast,
            )
        else:
            raise ValueError(f"Missing controller or exploration stream for {method}")
        guide = None
        if option and not freeze:
            guide = Guidance(option, upper, exploration)
            policy = guide.wrap(policy)
        control = partial(place_until_empty, policy_type=policy)
        if training:
            port = cell.sensor_port()
            _, stop, end = control(port)
            frames = []
            if stop == "visible_empty" and records:
                port.move("observe", INSPECT, TERMINAL_S)
                frames = [frame_record(s) for s in port.vision.history if end < s.stamp <= port.now]
            result = dict(records=records, stop=stop, end=end, frames=frames)
        else:
            if review:
                from supplementary.review import support_snapshot

                cell.review = support_snapshot
            robot = paired_transport(cell, control, transport=transport)
            result = dict(robot=robot, release=cell.release_scores, geometry=cell.withdrawal)
        if mode in MODES:
            verify_actions(records, mode, actor, servo_seed, freeze, forecast)
        if guide:
            guide.verify(guide.calls, exploration)
            result["calls"] = guide.calls
            if not training:
                robot["rechecks"] = guide.rechecks
                for event, call in zip(robot["events"], guide.calls):
                    if event["command_xy_m"][1] != call["target"]:
                        raise ValueError("Issued target changed")
        return result
    finally:
        cell.close()
