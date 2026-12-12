"""Shared 20 Hz contact policy. All distances in metres, time in seconds."""

from dataclasses import dataclass

import numpy as np

from sim.calibration import HOLD, OPEN, TRAY_XY
from sim.contours import footprint
from sim.placement import (
    SERVO_TICK,
    BlindStop,
    PackageCentering,
    Port,
    velocity_estimate,
    visible_offsets,
)
from sim.single import _relative_top, optical_fit

MODES = ("plain", "m1", "m2", "m3", "m4")
DECISION_TICKS = 25
STEP = SERVO_TICK * DECISION_TICKS
ACTION_DIM = 6
# Same network size, action domain and update count in all ablations.
OBS_DIM = 32
FREE_S, TAIL_S, HOLD_S, OPEN_S = 0.30, 0.50, 0.04, 0.34
WINDOW = FREE_S + TAIL_S + HOLD_S + OPEN_S
FREEZE_S = 0.15
TERMINAL_S = 3.2


def neutral(observation):
    return np.zeros(ACTION_DIM, dtype=np.float32)


def physical_features(packet, mode):
    """The packet contains only local sensor estimates and command history."""
    if mode not in MODES:
        raise ValueError(mode)
    p = packet
    v, a = p["tray_velocity"], p["tray_acceleration"]
    dy, gap = p["offset"], p["gap"]
    vy, vz, drift = p["vy"], p["vz"], p["drift"]
    y_rate, z_rate, damping, offset, duration, rate = p["command"]
    # Fixed scale factors, no normalization by trial statistics.
    x = [
        v / 0.45,
        a / 2.5,
        vy / 0.45,
        vz / 0.10,
        drift / 0.04,
        p["direct"],
        p["age"] / 0.40,
        dy / 0.015,
        gap / 0.025,
        p["height"] / 0.085,
        p["grasp"] / 0.012,
        p["grasp_seen"],
        p["elapsed"] / WINDOW,
        p["down"],
        p["opening"],
        (y_rate - 26.0) / 8.0,
        (z_rate - 13.0) / 4.2,
        (damping - 1.0) / 0.25,
        offset / 0.003,
        (duration - 0.44) / 0.06,
        (rate - 4.0) / 6.0,
    ]
    # Specific spring and kinetic energies. These encode the mechanics, not a desired response.
    if mode != "plain":
        relative = vy - v - drift
        y_energy = 0.5 * (relative**2 + (y_rate * (dy - offset)) ** 2)
        z_energy = 0.5 * (vz**2 + (z_rate * (gap - p["ref_gap"])) ** 2)
        x.extend((relative / 0.08, y_energy / 0.012, z_energy / 0.004))
    else:
        x.extend((0.0, 0.0, 0.0))
    x.extend(np.asarray(p["innovation"]) / 3.0 if mode in ("m2", "m3", "m4") else (0.0, 0.0))
    x.extend(stability(p) if mode in ("m3", "m4") else (0.0, 0.0, 0.0))
    x.extend((0.0, 0.0, 0.0))  # Frozen residual forecast and availability in M4.
    if len(x) != OBS_DIM or not np.isfinite(x).all():
        raise BlindStop("invalid_feedback")
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def stability(p):
    """Quasi-static support interval, uncertain COM and acceleration. Positive means inside."""
    if p["edges"] is None or not p["grasp_seen"]:
        return 0.0, 0.0, 0.0
    base, rim = p["edges"]
    center = p["offset"] + p["grasp"]
    left = max(rim[0], center + base[0])
    right = min(rim[1], center + base[1])
    a = p["tray_acceleration"]
    spread = 0.45 + 0.85 * p["age"]
    shifts = [
        fraction * p["height"] * acc / 9.81 for fraction in (0.2, 0.85) for acc in (a - spread, a + spread)
    ]
    uncertainty = 0.15 * (base[1] - base[0]) + 0.0015
    return (
        (center - max(shifts) - uncertainty - left) / 0.025,
        (right - center + min(shifts) - uncertainty) / 0.025,
        1.0,
    )


def observe(packet, mode, forecast=None):
    obs = physical_features(packet, mode)
    if mode == "m4" and forecast is not None:
        predicted = forecast.predict(obs, packet["previous"])
        obs[-3:] = np.r_[np.clip(predicted / 0.003, -1.0, 1.0), 1.0]
    return obs


@dataclass
class Command:
    impedance: tuple
    offset: float
    normal: tuple | None
    grip: float
    payload: float


class Servo:
    """Bounded, continuous action decoder. It has no access to a disturbance schedule."""

    def __init__(self, plane):
        self.plane = plane
        self.command = np.array([26.0, 13.0, 1.0, 0.0, 0.44, 4.0])
        self.previous = np.zeros(ACTION_DIM)
        self.goal = self.command.copy()
        self.down = self.opening = 0.0
        self.ref_gap = 0.023
        self.tick = 0

    def select(self, action):
        x = np.asarray(action, dtype=float)
        if x.shape != (ACTION_DIM,) or not np.isfinite(x).all() or np.max(abs(x)) > 1.00001:
            raise ValueError("Invalid impedance action")
        self.previous = x.copy()
        self.goal = np.array(
            [
                26.0 + 8.0 * x[0],
                13.0 + 4.2 * x[1],
                1.0 + 0.25 * x[2],
                0.003 * x[3],
                0.44 + 0.06 * x[4],
                max(0.0, 4.0 + 6.0 * x[5]),
            ]
        )

    def step(self):
        dt = SERVO_TICK
        elapsed = self.tick * dt
        previous_duration = self.command[4]
        self.command += (dt / 0.040) * (self.goal - self.command)
        along, normal, ratio, offset, duration, grip_rate = self.command
        reference = None
        if elapsed >= FREE_S - 1.0e-8:
            self.down = u = min(1.0, self.down + dt / duration)
            derivative = 30.0 * u**2 * (1.0 - u) ** 2
            acceleration = 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u)
            self.ref_gap = 0.008 * (1.0 - u**3 * (10.0 - 15.0 * u + 6.0 * u**2))
            rate_change = (1.0 / duration - 1.0 / previous_duration) / dt
            reference = (
                self.plane + self.ref_gap,
                -0.008 * derivative / duration,
                -0.008 * (acceleration / duration**2 + derivative * rate_change),
            )
        else:
            u = (elapsed + dt) / FREE_S
            self.ref_gap = 0.023 - 0.015 * u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
        if elapsed >= WINDOW - OPEN_S - 1.0e-8:
            # The last 140 ms reserve enough travel to complete even a delayed opening.
            if elapsed >= WINDOW - 0.14 - 1.0e-8:
                grip_rate = max(grip_rate, (1.0 - self.opening) / max(dt, WINDOW - elapsed))
            self.opening = min(1.0, self.opening + dt * grip_rate)
        g = self.opening**2 * (3.0 - 2.0 * self.opening)
        # Remove the horizontal reference offset continuously before the common retract.
        fade = min(1.0, max(0.0, (WINDOW - elapsed - dt) / 0.08))
        self.tick += 1
        return Command(
            (along, normal, ratio),
            offset * fade**2 * (3.0 - 2.0 * fade),
            reference,
            HOLD + (OPEN - HOLD) * g,
            0.085 * (1.0 - g),
        )


def frame_record(sample):
    return dict(
        t=float(sample.stamp),
        tray=sample.view.displacement,
        tops=[p.tolist() for p, _ in sample.view.blocks],
    )


def terminal_score(outcome, frames, end):
    """Only reobserved RGB top marks count. Unknown frames cannot earn credit."""
    vals = []
    for frame in frames:
        if not end < frame["t"] <= end + TERMINAL_S - 0.21:
            continue
        top = _relative_top(frame, outcome["support_z_m"], outcome["object_height_m"])
        if top is not None:
            error = np.linalg.norm(top[:2] - outcome["target_xy"])
            vals.append(max(0.0, 1.0 - error / 0.025))
    return float(2.0 * min(sum(vals) / 30.0, 1.0) - 1.0), len(vals)


def reward_steps(records, stop, end, final_frames):
    """Per-tick tracking cost, two image windows per placement and a terminal visual check."""
    samples = []
    for record in records:
        previous_velocity = None
        for step in record["steps"]:
            p = step["packet"]
            velocity = np.array([p["vy"], p["vz"]])
            motion = (
                0.0
                if previous_velocity is None
                else min(np.linalg.norm(velocity - previous_velocity) / 0.15, 1.0)
            )
            previous_velocity = velocity
            cost = 0.045 * min(abs(p["offset"]) / 0.012, 1.0) + 0.008 * motion + 0.002
            samples.append(dict(observation=step["obs"], action=step["action"], reward=-float(cost)))
        if not record["steps"]:
            continue
        score, visibility = optical_fit(record["outcome"])
        record["visual"] = visibility
        samples[-1]["reward"] += score
    if not samples:
        return []
    if stop == "visible_empty":
        score, n = terminal_score(records[-1]["outcome"], final_frames, end)
        records[-1]["terminal_visible"] = n
        samples[-1]["reward"] += score
    else:
        samples[-1]["reward"] -= 1.0
    for i, row in enumerate(samples):
        row["done"] = i + 1 == len(samples)
        row["next_observation"] = None if row["done"] else samples[i + 1]["observation"]
    return samples


class FeedbackPlacement(PackageCentering):
    def __init__(self, port, *, mode, actor, rng, innovation, records, freeze=False, forecast=None):
        self.sensors = port
        self.mode, self.actor, self.rng = mode, actor, rng
        self.innovation, self.records = innovation, records
        self.freeze, self.forecast = freeze, forecast
        super().__init__(Port(port.vision, lambda: port.now, lambda: port.wrist_rotation, self.move))

    def pickup_geometry(self, source):
        port = self.sensors
        self.base, _ = footprint(port.vision, port.now, source=source)
        support = port.vision.surface(port.now)
        self.cache = None
        if support is not None and 0 <= port.now - support.stamp <= 0.40:
            rim, _ = footprint(port.vision, port.now, support=support)
            if rim is not None:
                # Preserve the original M3/M4 cache window. M2 planning uses exposure age.
                stamp = support.stamp if self.mode == "m2" else port.now
                self.cache = (stamp, support.center.copy(), rim)
        return super().pickup_geometry(source)

    def alignment(self, vision, support, now, grip, available):
        result = super().alignment(vision, support, now, grip, available)
        self.support = support
        self.grasp, self.grasp_seen = float(grip[1]), bool(available)
        rim, _ = footprint(vision, now, support=support)
        if rim is None and self.cache is not None:
            stamp, center, old = self.cache
            if 0 <= now - stamp <= 5.0 and np.linalg.norm(center - support.center) < 0.009:
                rim = old
        self.rim = rim
        self.edges = (self.base, rim) if self.base is not None and rim is not None else None
        return result

    def packet(self, now):
        port, s = self.sensors, self.servo
        vision = port.vision
        y, v, a = vision.motion.state(now)
        pos, vel = port.tcp_position, port.tcp_velocity
        pad = self.support.on_tray
        points = [] if pad else visible_offsets(vision, self.support, now)
        rel, source = velocity_estimate(now, pad, points, v, vel[1])
        return dict(
            tray_velocity=v,
            tray_acceleration=a,
            age=now - vision.motion.samples[-1][0],
            direct=source != "tray_proxy",
            drift=float(vel[1] - v - rel),
            vy=float(vel[1]),
            vz=float(vel[2]),
            offset=float(pos[1] - TRAY_XY[1] - self.support.center[1] - y),
            gap=float(pos[2] - s.plane),
            height=2.0 * vision.held_half,
            grasp=self.grasp,
            grasp_seen=self.grasp_seen,
            elapsed=s.tick * SERVO_TICK,
            ref_gap=s.ref_gap,
            down=s.down,
            opening=s.opening,
            command=s.command.tolist(),
            previous=s.previous.tolist(),
            innovation=self.innovation(),
            edges=self.edges,
        )

    def command(self, now):
        s = self.servo
        if s.tick % DECISION_TICKS == 0:
            packet = self.packet(now)
            obs = observe(packet, self.mode, self.forecast)
            if self.freeze and packet["elapsed"] > FREEZE_S + 1.0e-8:
                action = s.previous
            elif self.actor is None:
                action = self.rng.uniform(-1.0, 1.0, ACTION_DIM)
            else:
                action = self.actor.act(obs, neutral(obs), self.rng)
            s.select(action)
            self.records[-1]["steps"].append(dict(packet=packet, obs=obs.tolist(), action=action.tolist()))
        return s.step()

    def move(self, stage, target, duration, **options):
        port = self.sensors
        if stage == "touch":
            self.servo = Servo(float(target[2]))
            outcome = dict(
                open_s=port.now + WINDOW - OPEN_S,
                at_s=port.now,
                support_z_m=float(self.support.center[2]),
                object_height_m=2.0 * port.vision.held_half,
                target_xy=self.support.center[:2].tolist(),
                frames=[],
            )
            self.records.append(dict(steps=[], outcome=outcome))
            port.move(stage, target + [0.0, 0.0, 0.008], FREE_S, impedance_control=self.command, **options)
            duration = TAIL_S
        if stage in ("touch", "settle", "open"):
            if stage == "settle":
                duration = HOLD_S
            if stage == "open":
                duration = OPEN_S
            options["impedance_control"] = self.command
        port.move(stage, target, duration, **options)
        if stage == "observe" and self.records:
            outcome = self.records[-1]["outcome"]
            outcome["at_s"] = port.now
            outcome["frames"] = [
                frame_record(f)
                for f in port.vision.history
                if 0.50 <= f.stamp - outcome["open_s"] <= 1.80 and f.stamp <= port.now
            ]
