"""Tune an acceleration/velocity feedforward controller and replay residual policies on it."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from sim.course_ablation import CORNERS, error_points, load_actor, replay
from sim.arm_schedule import ArmPhaseSchedule
from sim.cartesian_tracking import CartesianTrackingRun
from sim.learn_baselines import snapshot_placement, write_json
from sim.load_transfer import LoadTransferRun
from sim.placement_study import read_json
from sim.release_experiments import make_run
from sim.residual_task import ResidualEnv, TRACKING
from sim.tolerance_learning import noise_radius
from sim.tracking_stack import CALIBRATED_DAMPING_NS_PER_M


class TrayTracking(LoadTransferRun):
    """Supplement the frozen lateral tracker. Coefficients act only on the arm."""

    def __init__(self, period, *, gains, servo=None, **kwargs):
        self.gains = gains
        self.layer = 0
        self.servo = servo
        self.stage = ""
        self.trim = np.zeros(2)
        super().__init__(period, **kwargs)

    def prepare_placement(self, layer):
        self.layer = layer
        return super().prepare_placement(layer)

    def _tray_tracking_force(self, jacobian, payload_kg):
        force = super()._tray_tracking_force(jacobian, payload_kg)
        mass, damping = self.gains[:2] if self.layer < 2 else self.gains[-2:]
        force[1] += ((mass - 7.0) * self.reference_acceleration(self.data.time)
                     + (damping - CALIBRATED_DAMPING_NS_PER_M) * self.tray_velocity)
        return force

    def move(self, label, target, duration, **kwargs):
        self.stage = label.split("  ")[-1]
        if self.servo is not None:
            self.stage_start = float(self.data.time)
            if self.stage == "Touch down":
                self.trim.fill(0.)
                self.next_sample = self.stage_start
        return super().move(label, target, duration, **kwargs)

    def _step(self, position, velocity, grip, payload_kg, vertical_stiffness, **kwargs):
        if self.servo is not None and self.stage in ("Touch down", "Settle", "Open gripper"):
            elapsed = self.data.time - self.stage_start
            if self.stage != "Open gripper" and self.data.time >= self.next_sample - 1.e-9:
                anchor_gain, feedback_gain = self.servo
                center = self.data.xpos[self.blocks[self.layer], :2]
                relative = np.zeros(2)
                if self.layer:
                    relative = self.data.xpos[self.blocks[0], :2] - self.data.xpos[self.tray, :2]
                target = position[:2] + anchor_gain * relative
                offset = self.data.site_xpos[self.tcp, :2] - center
                trim = anchor_gain * relative + offset + (feedback_gain-1.) * (target-center)
                self.trim[:] = np.clip(trim, -.008, .008)
                self.next_sample = self.data.time + .02
            blend = min(1., elapsed / .08) if self.stage == "Touch down" else 1.
            if self.stage == "Open gripper":
                blend = max(0., 1. - elapsed / .20)
            position[:2] += blend * self.trim
        super()._step(position, velocity, grip, payload_kg, vertical_stiffness, **kwargs)


def case(period, phase, mu):
    return {"period_s": period, "start_phase_deg": phase, "surface_friction": mu,
            "condition": "periodic" if mu is None else "low_friction"}


def split_cases(spec, split):
    if split == "calibration":
        return [case(p, phase, spec["friction"]) for p in spec["calibration_periods_s"]
                for phase in (9.5, 54.5, 99.5, 144.5, 189.5, 234.5, 279.5, 324.5)]
    if split not in ("validation", "confirmation"):
        raise ValueError("Unknown split")
    rng = np.random.default_rng(spec[f"{split}_phase_seed"])
    bins = spec[f"{split}_phase_bins"]
    periods = spec["periods_s"] if split == "confirmation" else spec["validation_periods_s"]
    cases = []
    for period in periods:
        phases = (np.arange(bins) + rng.uniform(.02, .98, size=bins)) * (360.0 / bins)
        for phase in phases:
            cases.extend(case(period, round(float(phase), 5), mu) for mu in (spec["friction"], None))
    return cases


def gains_key(gains):
    return ",".join(f"{v:.9g}" for v in gains)


def init(config):
    import torch
    global SPEC, SENSOR, ACTORS, RADIUS, MODELS
    torch.set_num_threads(1)
    SPEC = read_json(config["protocol"])
    SENSOR = read_json(config["transfer_protocol"])["load_transfer"]
    RADIUS = noise_radius(SPEC["execution_error"])
    ACTORS = {name: load_actor(name, file) for name, file in config["weights"].items()}
    MODELS = {k: v for k, v in config.get("planners", {}).items()}
    if MODELS:
        from sim.phase_policy import PhasePolicy
        for name, planner in MODELS.items():
            ACTORS[name] = PhasePolicy(read_json(planner["library"]), planner["tuning"], ACTORS[planner["fallback"]])


class ScheduledTracking(ArmPhaseSchedule, TrayTracking):
    pass


class ScheduledCartesian(ArmPhaseSchedule, CartesianTrackingRun):
    pass


def create_env(condition, gains, servo=None, inverse=None, schedule=None):
    options = {"schedule": schedule} if schedule is not None else {}
    if inverse is None:
        controller = ScheduledTracking if schedule is not None else TrayTracking
        run = make_run(condition, controller=controller, spec=SENSOR, gains=gains, servo=servo, **options, **TRACKING)
    else:
        controller = ScheduledCartesian if schedule is not None else CartesianTrackingRun
        run = make_run(condition, controller=controller, spec=SENSOR, tuning=inverse, **options, **TRACKING)
    first = [run.place(i) for i in range(2)]
    p = run.prepare_placement(2)
    snap = {"case": condition, **snapshot_placement(run, p, first)}
    env = ResidualEnv([snap], run=run)
    env.prefix_shifts = getattr(run, "shifts", []).copy()
    return env


def evaluate_one(item, *, probes):
    condition, variant = item
    gains, arms = variant["gains"], variant["arms"]
    env = create_env(condition, gains, variant.get("servo"), variant.get("inverse"), variant.get("schedule"))
    pool = error_points(condition, SPEC, interior=True)
    points = [k for k in probes if k in pool]
    trials = {}
    known = {}
    for arm in arms:
        settings = {"release": "step", "headroom": arm.get("headroom", False)}
        actor = ACTORS[arm["actor"]]
        scale = arm.get("scale", 1.)
        if condition["period_s"] < 1.405:
            scale = arm.get("fast_scale", scale)
        if arm["actor"] == "ff":
            scale = 0.
        key = (arm["actor"] if scale else "ff", scale, settings["headroom"])
        if key in known:
            trials[arm["name"]] = known[key]
            continue

        def policy(obs, turn):
            return scale * actor(obs, turn) if scale else np.zeros(2)

        results = {}
        for k in points:
            env.run.layer = 2  # Restoring the third-layer snapshot also restores the controller phase.
            if variant.get("inverse") is not None:
                env.run.last_yaw = np.radians(variant["inverse"].get("yaw_deg", 0.))
            if env.prefix_shifts:
                env.run.shifts = env.prefix_shifts.copy()
                env.run.transfer_shift = env.prefix_shifts[-1]
            compact, full = replay(env, policy, settings, RADIUS, pool[k])
            touch = full["metrics"]["layers"][-1]["first_touch_s"]
            compact["touch_before_open"] = touch is not None and touch <= env.run.releases[-1]["start_s"] + 1.e-9
            compact["four_grasps_and_lifts"] = all(layer["grasped"] and layer["lift_height_mm"] > 65.
                                                  for layer in full["metrics"]["layers"])
            compact["arm_contact_steps_after_retreat"] = full["metrics"]["post_release_cycle"]["arm_contact_steps"]
            if env.prefix_shifts:
                compact["transport_shift_s"] = env.run.shifts.copy()
            results[k] = compact
        trials[arm["name"]] = results
        known[key] = results
    return {"case": condition, "variant": variant.get("label"), "gains": gains, "servo": variant.get("servo"),
            "inverse": variant.get("inverse"), "schedule": variant.get("schedule"), "trials": trials}


def evaluate_case(item, *, probes):
    condition, variants = item
    # Reuse exactly the same trajectory when configurations coincide at a given commanded speed.
    # Grouping uses only the controller and known period; labels and outcomes never enter the policy.
    groups = {}
    for variant in variants:
        effective = {key: variant.get(key) for key in ("gains", "servo", "inverse", "schedule")}
        if condition["period_s"] > variant.get("inverse_cutoff", float("inf")):
            effective["inverse"] = None
        if effective["schedule"] and condition["period_s"] > effective["schedule"].get("cutoff", 2.):
            effective["schedule"] = None
        k = json.dumps(effective, sort_keys=True)
        groups.setdefault(k, (effective, []))[1].append(variant)
    rows = []
    for effective, variants in groups.values():
        arms = [{**arm, "name": variant["label"] + "/" + arm["name"]}
                for variant in variants for arm in variant["arms"]]
        row = evaluate_one((condition, {**effective, "arms": arms}), probes=probes)
        for variant in variants:
            trials = {arm["name"]: row["trials"][variant["label"] + "/" + arm["name"]]
                      for arm in variant["arms"]}
            rows.append({**row, "variant": variant["label"], "trials": trials})
    return rows


def evaluate(config):
    spec = read_json(config["protocol"])
    cases = split_cases(spec, config["split"])
    if "indices" in config:
        cases = [cases[i] for i in config["indices"]]
    probes = config.get("probes", ["clean", *CORNERS, "interior"])
    variants = config["variants"]
    # Short development runs have few cases. Give workers independent controller groups there.
    tasks = ([(case, [variant]) for case in cases for variant in variants] if len(cases) < config["workers"]
             else [(case, variants) for case in cases])
    rows = []
    with ProcessPoolExecutor(max_workers=config["workers"], initializer=init, initargs=(config,)) as executor:
        for n, group in enumerate(executor.map(partial(evaluate_case, probes=probes), tasks), 1):
            rows.extend(group)
            if n % 8 == 0:
                write_json(Path("progress.json"), {"cases_and_trackers": len(rows), "total": len(cases)*len(variants)})
    write_json(Path("summary.json"), {"split": config["split"], "probes": probes, "rows": rows})
    write_json(Path("progress.json"), {"cases_and_trackers": len(rows), "total": len(rows)})


def main():
    config = read_json("config.json")
    evaluate(config)


if __name__ == "__main__":
    main()
