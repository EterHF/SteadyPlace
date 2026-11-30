"""Gradually unload the gripper during the existing release interval."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np

from sim.learn_baselines import write_json
from sim.placement_study import match_clock, read_json, rollout
from sim.release_experiments import make_run
from sim.residual_task import ResidualEnv, TRACKING
from sim.stack import BLOCK_COUNT, HOLD, OPEN, OPEN_S
from sim.tracking_stack import TrackingStackRun


def smooth(value):
    value = min(max(value, 0.0), 1.0)
    return value * value * (3 - 2 * value)


class LoadTransferRun(TrackingStackRun):
    def __init__(self, period, *, spec, **kwargs):
        super().__init__(period, wrist_sensor=True, **kwargs)
        self.tool_mass = self.model.body_subtreemass[self.model.body("hand").id]
        self.wrist_force = self.data.sensor("wrist_force").data
        self.wrist_acceleration = self.data.sensor("wrist_acceleration").data
        self.wrist_frame = self.data.site("wrist").xmat.reshape(3, 3)
        self.spec = spec
        self.mode = "step_open"
        self.releases = []
        self.rng = np.random.default_rng(spec["seed"])

    def hand_load(self):
        # The flange sensor reacts to the hand, fingers and grasped object.
        # Remove the known tool load with the local proper acceleration.
        load_world = self.wrist_frame @ (self.wrist_force - self.tool_mass * self.wrist_acceleration)
        return float(load_world[2])

    def _interface_shear_y(self, layer):
        """Physics measurement for scoring the release; never used by control."""
        cube, support = self.cubes[layer], self.supports[layer]
        shear = 0.0
        for i, contact in enumerate(self.data.contact):
            if {int(contact.geom1), int(contact.geom2)} == {cube, support}:
                mj.mj_contactForce(self.model, self.data, i, self.force)
                direction = 1.0 if contact.geom2 == cube else -1.0
                shear += direction * float(self.force[1:3] @ contact.frame.reshape(3, 3)[1:3, 1])
        return shear

    def _open_gripper(self, layer, landing, payload_kg, measure):
        if layer < 2:
            return super()._open_gripper(layer, landing, payload_kg, measure)

        start = self.data.time
        upper, lower = self.blocks[layer], self.blocks[layer - 1]
        initial_separation = self.data.xpos[upper, 1] - self.data.xpos[lower, 1]
        initial_load = float(np.clip(self.hand_load(), -1.8, 1.4))
        load = initial_load
        trim = 0.0
        impulse = 0.0
        slip_time = None
        samples = []
        grip = OPEN
        steps = round(OPEN_S / self.dt)
        ramp_s = 0.18
        gain = self.dt / (self.spec["filter_s"] + self.dt)

        def record():
            nonlocal slip_time, impulse
            measure()
            shear = self._interface_shear_y(layer)
            impulse += abs(shear) * self.dt
            slip = self.data.xpos[upper, 1] - self.data.xpos[lower, 1] - initial_separation
            elapsed = self.data.time - start
            if slip_time is None and abs(slip) >= 0.002:
                slip_time = elapsed
            if round(elapsed / self.dt) % 5 == 0:
                samples.append([float(elapsed), self.hand_load(), self.support_force(layer),
                                float(shear), float(slip * 1000), float(grip)])

        if self.mode == "step_open":
            super()._open_gripper(layer, landing, payload_kg, record)
        else:
            label = f"{layer + 1}/{BLOCK_COUNT}  Open gripper"
            for i in range(steps):
                elapsed = (i + 1) * self.dt
                fraction = smooth(elapsed / ramp_s)
                grip = HOLD + (OPEN - HOLD) * fraction
                lateral_progress = fraction
                target = landing.copy()
                target[1] += self.data.qpos[self.slide_q]
                if self.mode == "feedback":
                    measured = self.hand_load() + self.rng.normal(0.0, self.spec["force_noise_n"])
                    load += gain * (measured - load)
                    force_error = (1 - fraction) * initial_load - load
                    trim += self.dt * np.clip(0.012 * force_error, -0.012, 0.012)
                    trim = float(np.clip(trim, -0.002, 0.002))
                    settle = 1 - smooth((elapsed - ramp_s) / (OPEN_S - ramp_s))
                    target[2] += settle * trim
                    tower_share = np.clip(1 - load / (payload_kg * 9.81), 0, 1)
                    lateral_progress = 0.5 * (fraction + tower_share)
                self._step(target, np.array([0.0, self.tray_velocity, 0.0]), grip,
                           payload_kg * (1 - fraction), 620.0, tracking_tray=True,
                           lateral_scale=1 - 0.5 * lateral_progress)
                record()
                if self.on_step is not None:
                    self.on_step(self, label)
            self.reference = landing
        self.releases.append({"layer": layer + 1, "start_s": float(start), "end_s": float(self.data.time),
                              "shear_impulse_ns": float(impulse), "first_slip_s": slip_time, "trace": samples})


def evaluate_case(item, *, spec):
    index, snapshot = item
    run = make_run(snapshot["case"], controller=LoadTransferRun, spec=spec, **TRACKING)
    env = ResidualEnv([snapshot], run=run)
    methods = {}
    for mode in ("step_open", "fixed_ramp", "feedback"):
        run.mode = mode
        run.releases = []
        run.rng = np.random.default_rng(spec["seed"] + index)
        result = rollout(env, lambda observation, turn: np.zeros(2))
        if len(run.releases) != 2 or any(not np.isclose(r["end_s"] - r["start_s"], OPEN_S)
                                         for r in run.releases):
            raise RuntimeError("Each unloading controller must fit the original opening windows")
        result["releases"] = run.releases
        methods[mode] = result
    match_clock(methods.values())
    return {"case": snapshot["case"], "methods": methods}


def evaluate(config):
    spec = read_json(config["protocol"])["load_transfer"]
    snapshots = read_json(config["bank"])[config["split"]]
    if "cases" in config:
        snapshots = snapshots[:config["cases"]]
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        cases = list(pool.map(partial(evaluate_case, spec=spec), enumerate(snapshots)))
    write_json(Path("summary.json"), {"split": config["split"], "observer": spec, "cases": cases,
                                      "trace_fields": ["elapsed_s", "hand_load_n", "support_n",
                                                       "shear_y_n", "relative_slip_mm", "grip_command"]})


if __name__ == "__main__":
    evaluate(read_json("config.json"))
