"""One optical contact decision per placement, with replayable on-robot rewards."""

from functools import partial

import numpy as np

from sim.calibration import HOLD, OPEN, OPEN_S, RETRACT_S, SETTLE_S, TRAY_XY
from sim.placement import (
    FINAL_HEIGHT,
    SERVO_TICK,
    TOUCH_BUDGET,
    PackageCentering,
    Port,
    velocity_estimate,
    visible_offsets,
)
from sim.vision import PredictiveTrayMotion, TrackingLost

OBS_DIM, ACTION_DIM = 10, 3
NORMAL_TAIL_S = TOUCH_BUDGET + SETTLE_S + OPEN_S + RETRACT_S + 0.72 + 0.32
STOPS = {
    "visible_empty",
    "feeder_unobservable",
    "support_unobservable",
    "outside_workspace",
    "support_observation_expired",
    "tray_motion_unobservable",
    "visual_no_progress",
    "equipment_timeout",
}


def _action(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (ACTION_DIM,) or not np.isfinite(value).all() or np.any(np.abs(value) > 1.000001):
        raise ValueError("Expected three finite normalized actions in [-1,1]")
    return np.clip(value, -1.0, 1.0)


def decode_action(value):
    tail, speed, ramp = _action(value)
    return dict(
        tail_s=round((0.42 + 0.08 * tail) / SERVO_TICK) * SERVO_TICK,
        speed_y_m_s=0.015 * float(speed),
        ramp_s=0.14 + 0.06 * float(ramp),
    )


def analytic_action(observation):
    """A bounded absolute action. SAC and the analytic comparator use the same state."""
    o = np.asarray(observation, dtype=np.float32)
    relative = o[2] * 0.08
    correction = -0.55 * relative / 0.015
    tail = 2 * min(abs(relative) / 0.045, 1.0) - 1.0
    ramp = 0.3 - min(abs(relative) / 0.050, 1.0)
    return np.clip([tail, correction, ramp], -0.85, 0.85).astype(np.float32)


def _track(history, now):
    tracker = PredictiveTrayMotion()
    for stamp, displacement in history:
        if stamp <= now:
            tracker.update(stamp, displacement)
    return tracker


def observation_from(witness):
    now = witness["time_s"]
    tracker = _track(witness["tray"], now)
    _, tray_v, tray_a = tracker.state(now)
    relative, source = velocity_estimate(
        now, witness["pad"], witness["support_points"], tray_v, witness["tcp_y"]
    )
    drift = witness["tcp_y"] - relative - tray_v
    v = [
        tray_v / 0.45,
        tray_a / 2.5,
        relative / 0.08,
        witness["tcp_z"] / 0.15,
        drift / 0.04,
        (now - tracker.history[-1][0]) / 0.40,
        float(source != "tray_proxy"),
        witness["object_height_m"] / 0.085,
        witness["grasp_y_m"] / 0.012 if witness["grasp_visible"] else 0.0,
        float(witness["grasp_visible"]),
    ]
    return np.clip(v, -1.0, 1.0).astype(np.float32)


def _relative_top(frame, support_z, height):
    if frame["tray"] is None:
        return None
    base = TRAY_XY + [0.0, frame["tray"]]
    matches = []
    for xyz in frame["tops"]:
        p = np.asarray(xyz)
        if np.linalg.norm(p[:2] - base) > 0.090 or abs(p[2] - support_z - height) > max(
            0.012, 0.30 * height
        ):
            continue
        matches.append(np.r_[p[:2] - base, p[2]])
    return matches[0] if len(matches) == 1 else None


def _sample_slots(outcome, first):
    """Five fixed exposure slots. Choose by timestamp before examining any detections."""
    frames = [None] * 5
    distances = [0.05000001] * 5
    for frame in outcome["frames"]:
        t = frame["t"]
        if t > outcome["at_s"]:
            continue
        elapsed = t - outcome["open_s"] - first
        i = round(elapsed / 0.10)
        if 0 <= i < 5 and abs(elapsed - 0.10 * i) < distances[i]:
            distances[i] = abs(elapsed - 0.10 * i)
            frames[i] = frame
    return [
        None if frame is None else _relative_top(frame, outcome["support_z_m"], outcome["object_height_m"])
        for frame in frames
    ]


def optical_fit(outcome):
    """Placement quality from delivered images alone, retaining coverage counts."""
    early = [None] * 5
    late = [None] * 5
    if outcome["open_s"] is not None:
        early = _sample_slots(outcome, 0.60)
        late = _sample_slots(outcome, 1.32)
    end_points = [p for p in late if p is not None]
    rise_fit, offset_cost, drift_cost = 0.0, 1.0, 1.0
    offsets = []
    drifts = [
        float(1000 * np.linalg.norm(b[:2] - a[:2]))
        for a, b in zip(early, late)
        if a is not None and b is not None
    ]
    if len(end_points) >= 2:
        height = outcome["object_height_m"]
        rise_fit = (
            sum(
                max(0.0, 1.0 - abs(p[2] - outcome["support_z_m"] - height) / (0.30 * height))
                for p in end_points
            )
            / 5
        )
        offsets = [float(1000 * np.linalg.norm(p[:2] - outcome["target_xy"])) for p in end_points]
        offset_cost -= sum(1.0 - min(x / 30.0, 1.0) for x in offsets) / 5
    if len(drifts) >= 2:
        drift_cost -= sum(1.0 - min(x / 20.0, 1.0) for x in drifts) / 5
    parts = dict(
        late_visible=len(end_points) >= 2,
        early_visible=sum(p is not None for p in early) >= 2,
        late_frames=len(end_points),
        early_frames=sum(p is not None for p in early),
        paired_frames=len(drifts),
        rise_fit=float(rise_fit),
        target_offset_mm=float(np.mean(offsets)) if offsets else None,
        optical_drift_mm=float(np.mean(drifts)) if len(drifts) >= 2 else None,
    )
    return 2.0 * rise_fit - 0.8 * offset_cost - 0.7 * drift_cost, parts


def reward_from(outcome):
    """Replay a sensor reward. Missing channels have their worst possible value."""
    quality, parts = optical_fit(outcome)
    speed = outcome["speed_sample"]
    speed_diff = None
    if speed is not None and speed["time_s"] <= outcome["at_s"]:
        try:
            tray_v = _track(speed["tray"], speed["time_s"]).state(speed["time_s"])[1]
            speed_diff, _ = velocity_estimate(
                speed["time_s"], speed["pad"], speed["support_points"], tray_v, speed["tcp_y"]
            )
        except TrackingLost:
            pass
    speed_cost = 1.0 if speed_diff is None else min(abs(speed_diff) / 0.12, 1.0)
    duration = max(outcome["at_s"] - outcome["decision_s"], NORMAL_TAIL_S)
    # An interrupted action cannot earn a shorter-time bonus.
    cost_time = min(duration / NORMAL_TAIL_S, 2.0)
    stop_cost = float(outcome["stop"] not in (None, "visible_empty"))
    value = quality - 0.35 * speed_cost - 0.06 * cost_time - stop_cost
    parts.update(
        estimated_relative_m_s=speed_diff,
        elapsed_s=outcome["at_s"] - outcome["decision_s"],
        terminal_cost=stop_cost,
    )
    return float(value), parts


def _finish_reward(row):
    row["reward"], row["reward_parts"] = reward_from(row["outcome"])


class ResidualPlacement(PackageCentering):
    def __init__(self, port, *, selector, records):
        self.sensors = port
        self.selector = selector
        self.records = records
        super().__init__(
            Port(
                port.vision,
                lambda: port.now,
                lambda: port.wrist_rotation,
                self.move,
                tcp_velocity=lambda: port.tcp_velocity,
            )
        )

    def alignment(self, vision, support, now, grip, available):
        result = super().alignment(vision, support, now, grip, available)
        self.support = support
        self.grasp_y = float(grip[1])
        self.grasp_visible = bool(available)
        return result

    def feature_witness(self):
        port = self.sensors
        now, vision = port.now, port.vision
        pad = bool(self.support.on_tray)
        velocity = port.tcp_velocity
        return dict(
            time_s=now,
            tray=[[t, float(y)] for t, y in vision.motion.history if t <= now],
            pad=pad,
            support_points=[] if pad else visible_offsets(vision, self.support, now),
            tcp_y=float(velocity[1]),
            tcp_z=float(velocity[2]),
            object_height_m=2 * vision.held_half,
            grasp_y_m=self.grasp_y,
            grasp_visible=self.grasp_visible,
        )

    def decide(self):
        witness = self.feature_witness()
        obs = observation_from(witness)
        action = _action(self.selector(obs.copy()))
        if self.records:
            previous = self.records[-1]
            if previous["reward"] is None:
                raise RuntimeError("New placement before the previous inspection")
            previous["next_observation"] = obs.tolist()
            previous["done"] = False
        physical = decode_action(action)
        # target_xy is the pre-contact receiving-face center in optical tray coordinates.
        outcome = dict(
            decision_s=witness["time_s"],
            at_s=witness["time_s"],
            open_s=None,
            stop=None,
            object_height_m=witness["object_height_m"],
            support_z_m=float(self.support.center[2]),
            target_xy=self.support.center[:2].tolist(),
            frames=[],
            speed_sample=None,
        )
        self.records.append(
            dict(
                observation=obs.tolist(),
                action=action.tolist(),
                physical=physical,
                next_observation=None,
                done=None,
                reward=None,
                witness=witness,
                outcome=outcome,
            )
        )
        return physical

    def open_gripper(self, elapsed):
        row = self.records[-1]
        outcome = row["outcome"]
        if outcome["speed_sample"] is None and elapsed >= 0.080 - 1.0e-9:
            p = self.sensors
            now = p.now
            pad = bool(self.support.on_tray)
            tray = [[t, float(y)] for t, y in p.vision.motion.history if t <= now]
            outcome["speed_sample"] = dict(
                time_s=now,
                tray=tray,
                tcp_y=float(p.tcp_velocity[1]),
                support_points=[] if pad else visible_offsets(p.vision, self.support, now),
                pad=pad,
            )
        u = min(max(elapsed / row["physical"]["ramp_s"], 0.0), 1.0)
        return HOLD + (OPEN - HOLD) * u * u * (3.0 - 2.0 * u)

    def inspect_outcome(self):
        row = self.records[-1]
        outcome = row["outcome"]
        now = self.sensors.now
        outcome["at_s"] = now
        for s in self.sensors.vision.history:
            if s.stamp > now or not 0.54 <= s.stamp - outcome["open_s"] <= 1.79:
                continue
            outcome["frames"].append(
                dict(t=s.stamp, tray=s.view.displacement, tops=[p.tolist() for p, _ in s.view.blocks])
            )
        _finish_reward(row)

    def move(self, stage, target, duration, **options):
        run = self.sensors.move
        if stage == "touch":
            controls = self.decide()
            tail = controls["tail_s"]
            run(stage, target + [0.0, 0.0, FINAL_HEIGHT], TOUCH_BUDGET - tail, **options)
            duration = tail
        elif stage == "open":
            row = self.records[-1]
            row["outcome"]["open_s"] = self.sensors.now
            # A quintic move of length v_peak*T/1.875 reaches the requested velocity
            # at its midpoint. The following normal retract returns to the unchanged target.
            dy = row["physical"]["speed_y_m_s"] * duration / 1.875
            target = target + [0.0, dy, 0.0]
            options["grip"] = self.open_gripper
        run(stage, target, duration, **options)
        if stage == "observe" and self.records and self.records[-1]["reward"] is None:
            self.inspect_outcome()


def make_policy(selector, records):
    return partial(ResidualPlacement, selector=selector, records=records)


def finalize(records, stop, end_time):
    """Close the optical episode once, before using any independent physics scores."""
    if stop not in STOPS:
        raise ValueError("Expected the optical/clock stop from place_until_empty")
    if not records:
        return records
    last = records[-1]
    if last["done"] is True:
        if last["outcome"]["stop"] != stop:
            raise ValueError("Conflicting terminal reasons")
        return records
    outcome = last["outcome"]
    if last["reward"] is None:
        outcome["at_s"] = float(end_time)
    outcome["stop"] = stop
    _finish_reward(last)
    last["done"] = True
    last["next_observation"] = [0.0] * OBS_DIM
    return records


def verify_records(records):
    for i, row in enumerate(records):
        obs = observation_from(row["witness"])
        if obs.tolist() != row["observation"] or decode_action(row["action"]) != row["physical"]:
            raise ValueError("Replayed observation or action does not match")
        reward, parts = reward_from(row["outcome"])
        if reward != row["reward"] or parts != row["reward_parts"]:
            raise ValueError("Replayed reward does not match")
        final = i == len(records) - 1
        successor = [0.0] * OBS_DIM if final else records[i + 1]["observation"]
        if row["done"] != final or row["next_observation"] != successor:
            raise ValueError("Broken optical transition chain")
    return True
