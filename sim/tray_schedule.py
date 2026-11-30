"""Reshape tray acceleration around contact without changing scheduled throughput."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from math import ceil, floor
from pathlib import Path

import numpy as np

from sim.learn_baselines import write_json
from sim.placement_study import match_clock, read_json, rollout
from sim.release_experiments import make_run
from sim.residual_task import ResidualEnv, TRACKING
from sim.stack import DESCEND_S, OPEN_LEAD_S, OPEN_S, RETRACT_S, TOUCHDOWN_S, TRAVEL
from sim.tracking_stack import TrackingStackRun


def warped_half(u, lead, skew):
    """Position, velocity and acceleration normalized by A, Aω and Aω²."""
    ends = u * (1 - u)
    bump = 64 * ends**3
    slope = 192 * ends**2 * (1 - 2 * u)
    curvature = 384 * ends * ((1 - 2 * u)**2 - ends)
    shape = lead + skew * (2 * u - 1)
    shifted = np.pi * (u + shape * bump)
    rate = 1 + shape * slope + 2 * skew * bump
    rate2 = shape * curvature + 4 * skew * slope
    position = np.cos(shifted)
    velocity = -np.sin(shifted) * rate
    acceleration = -position * rate**2 - np.sin(shifted) * rate2 / np.pi
    return position, velocity, acceleration, rate


def feasible_warps(spec):
    u = np.linspace(0, 1, 2001)
    limit = spec["warp_limit"]
    shapes = []
    for a, b in product(np.linspace(-limit, limit, 25), repeat=2):
        p, v, acc, rate = warped_half(u, a, b)
        if (rate.min() > 0 and np.max(np.abs(v)) <= spec["speed_limit_factor"] - 1e-4 and
                np.max(np.abs(acc)) <= spec["acceleration_limit_factor"] - 1e-4):
            shapes.append((float(a), float(b)))
    if not any(a != 0 for a, _ in shapes):
        raise ValueError("No asymmetric paired time warps fit the tray drive budget")
    return shapes


def contact_windows(first, cadence, spec):
    windows = []
    for start in (first, first + cadence):
        contact = start + DESCEND_S + TOUCHDOWN_S
        opens = start + OPEN_LEAD_S
        windows.extend(((contact - spec["contact_window_s"], contact), (opens, opens + OPEN_S)))
    return windows


def schedules(run, first, cadence, shapes, spec):
    windows = contact_windows(first, cadence, spec)
    half = run.period / 2
    align, reverse = {}, {}
    for start in (first, first + cadence):
        latest = start + OPEN_LEAD_S + OPEN_S + RETRACT_S - spec["release_guard_s"]
        begin = ceil((run.omega * start + run.tray_phase) / np.pi)
        end = floor((run.omega * latest + run.tray_phase) / np.pi)
        for index in range(begin, end):
            t0 = (index * np.pi - run.tray_phase) / run.omega
            t = t0 + np.linspace(0., half, 161)
            selected = np.logical_or.reduce([(t >= lower) & (t < upper) for lower, upper in windows])
            if not selected.any():
                continue
            u = (t[selected] - t0) / half

            def score(shape):
                return np.square(warped_half(u, *shape)[2]).mean()

            a, b = min(shapes, key=score)
            if score((a, b)) + 1e-8 < min(score((0.0, 0.0)), score((-a, b))):
                align[index], reverse[index] = (a, b), (-a, b)
    return windows, align, reverse


class ScheduledTrayRun(TrackingStackRun):
    def __init__(self, period, **kwargs):
        self.schedule = {}
        self.retreats = []
        super().__init__(period, **kwargs)

    def _profile(self, time_s):
        angle = self.omega * time_s + self.tray_phase
        half = floor(angle / np.pi)
        shape = self.schedule.get(half)
        if shape is None:
            return None
        p, v, a, _ = warped_half(angle / np.pi - half, *shape)
        sign = 1 if half % 2 == 0 else -1
        return (sign * TRAVEL * p, sign * TRAVEL * self.omega * v, sign * TRAVEL * self.omega**2 * a)

    def tray_reference(self):
        profile = self._profile(self.data.time)
        return super().tray_reference() if profile is None else profile[:2]

    def reference_acceleration(self, time_s):
        profile = self._profile(time_s)
        return super().reference_acceleration(time_s) if profile is None else profile[2]

    def _tray_inertial_force(self, tray_mass, displacement_reference):
        profile = self._profile(self.data.time)
        if profile is None:
            return super()._tray_inertial_force(tray_mass, displacement_reference)
        return tray_mass * profile[2]

    def complete_placement(self, placement, **kwargs):
        result = super().complete_placement(placement, **kwargs)
        if self._profile(self.data.time) is not None:
            raise RuntimeError("Tray schedule must return to the original reference before retreat ends")
        target_y, target_v = self.tray_reference()
        self.retreats.append({"time_s": float(self.data.time), "position_m": float(self.data.qpos[self.slide_q]),
                              "speed_m_s": self.tray_velocity, "reference_position_m": float(target_y),
                              "reference_speed_m_s": float(target_v)})
        return result


def evaluate_case(snapshot, *, shapes, spec):
    run = make_run(snapshot["case"], controller=ScheduledTrayRun, **TRACKING)
    env = ResidualEnv([snapshot], run=run)
    env.reset(options={"case_index": 0})
    earlier, later = snapshot["layers"]
    cadence = later["placed_s"] - earlier["placed_s"]
    decision_time = float(run.data.time)
    windows, aligned, reversed_shape = schedules(run, decision_time, cadence, shapes, spec)
    methods = {}
    velocity_limit = TRAVEL * run.omega * spec["speed_limit_factor"]
    acceleration_limit = TRAVEL * run.omega**2 * spec["acceleration_limit_factor"]
    for method, schedule in (("original", {}), ("aligned", aligned), ("reversed", reversed_shape)):
        run.schedule = schedule
        run.retreats = []
        physical_peak = [0.0, 0.0, 0.0]

        def record_drive(run, label):
            physical_peak[0] = max(physical_peak[0], abs(run.tray_velocity))
            physical_peak[1] = max(physical_peak[1], abs(float(run.data.qacc[run.slide_v])))
            physical_peak[2] = max(physical_peak[2], abs(float(run.data.actuator_force[run.tray_drive])))

        run.on_step = record_drive
        result = rollout(env, lambda obs, turn: np.zeros(2))
        proof = np.array([run.reference_acceleration(t) for a, b in windows for t in np.linspace(a, b, 61)])
        peak_v, peak_a = 1.0, 1.0
        for shape in schedule.values():
            _, v, a, _ = warped_half(np.linspace(0, 1, 2001), *shape)
            peak_v = max(peak_v, float(np.max(np.abs(v))))
            peak_a = max(peak_a, float(np.max(np.abs(a))))
        result["metrics"]["reference_acceleration_peak_m_s2"] = peak_a * TRAVEL * run.omega**2
        end = run.retreats[-1]
        position_error = (end["position_m"] - end["reference_position_m"]) * 1000
        speed_error = (end["speed_m_s"] - end["reference_speed_m_s"]) * 1000
        result.update(schedule=schedule, contact_window_accel_rms_m_s2=float(np.sqrt(np.square(proof).mean())),
                      retreat_states=run.retreats, reference_speed_peak_m_s=peak_v * TRAVEL * run.omega,
                      drive_measurement_interval_s=[decision_time, end["time_s"]],
                      realized_speed_peak_m_s=physical_peak[0], realized_accel_peak_m_s2=physical_peak[1],
                      realized_drive_peak_n=physical_peak[2], realized_speed_within_limit=physical_peak[0] <= velocity_limit,
                      realized_accel_within_limit=physical_peak[1] <= acceleration_limit,
                      final_tracking_error_mm=position_error, final_tracking_error_mm_s=speed_error,
                      within_rejoin_tolerance=abs(position_error) <= spec["rejoin_position_mm"] and
                      abs(speed_error) <= spec["rejoin_speed_mm_s"])
        methods[method] = result
    match_clock(methods.values())
    return {"case": snapshot["case"], "windows_s": windows, "methods": methods}


def evaluate(config):
    spec = read_json(config["protocol"])["tray"]
    shapes = feasible_warps(spec)
    snapshots = read_json(config["bank"])[config["split"]]
    if "cases" in config:
        snapshots = snapshots[:config["cases"]]
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        cases = list(pool.map(partial(evaluate_case, shapes=shapes, spec=spec), snapshots))
    write_json(Path("summary.json"), {"split": config["split"], "protocol": spec,
                                      "feasible_shapes": len(shapes), "cases": cases})


if __name__ == "__main__":
    evaluate(read_json("config.json"))
