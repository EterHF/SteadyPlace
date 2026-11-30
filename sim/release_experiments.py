"""Prepare and evaluate paired fourth-layer release experiments."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from sim.evaluate_baselines import centered_tower_check
from sim.learn_baselines import (
    TRAIN_CASES, LandingEnv, capture_placement, residual_controls, restore_placement, write_json,
)
from sim.motion import ConveyorMotion
from sim.predict_release import select_release, wait_limit_s
from sim.stack import StackRun


def suite_cases(protocol):
    start = protocol["first_phase_deg"]
    cases = []
    for condition, step, friction in (
        ("periodic", protocol["phase_step_deg"], None),
        ("low_friction", protocol["friction_phase_step_deg"], protocol["reduced_friction"]),
    ):
        for period, phase in product(protocol["periods_s"], np.arange(start, 360, step).tolist()):
            cases.append({"condition": condition, "period_s": period, "start_phase_deg": phase,
                          "surface_friction": friction})
    periodic = [c for c in cases if c["condition"] == "periodic"]
    train_periods = {p for p, _ in TRAIN_CASES}
    train_phases = {phase for _, phase in TRAIN_CASES}
    if any(c["period_s"] in train_periods or c["start_phase_deg"] in train_phases for c in periodic):
        raise ValueError("Periodic test periods and phases must be held out from learning")

    conveyor = protocol["conveyor"]
    for departure, speed, ramp in product(conveyor["departure_s"], conveyor["cruise_speed_m_s"],
                                          conveyor["ramp_s"]):
        cases.append({"condition": "conveyor", "motion": {
            "departure_s": departure, "cruise_speed_m_s": speed, "ramp_s": ramp,
        }})
    return cases


def make_run(case, *, timed_retreat_s=0.0, controller=StackRun, **controller_options):
    if case["condition"] == "conveyor":
        # Period is unused by the one-way motion and stability check.
        return controller(1.0, conveyor=ConveyorMotion(**case["motion"]), **controller_options)
    period = case["period_s"]
    phase = np.radians(case["start_phase_deg"]) + 2 * np.pi * timed_retreat_s / period
    return controller(period, tray_phase=phase, surface_friction=case["surface_friction"], **controller_options)


def make_scene_snapshot(case):
    return {**case, **capture_placement(make_run(case))}


def prepare(config):
    protocol = json.loads(Path(config["protocol"]).read_text())
    cases = suite_cases(protocol)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        snapshots = list(pool.map(make_scene_snapshot, cases))
    write_json(Path(config["bank"]), snapshots)
    print(f"Prepared {len(snapshots)} matched fourth-placement states.", flush=True)


def evaluate_case(item, *, include_analytics=None):
    snapshot, learned = item
    run = make_run(snapshot)
    analytic = not learned if include_analytics is None else include_analytics
    names = ["timed", *(("release_margin", "predict_time", "predict_xy_time") if analytic else ()), *learned]
    methods = {}
    for name in names:
        placement = restore_placement(run, snapshot)
        plan = None
        if name == "timed":
            offset, wait = np.zeros(2), 0.0
        elif name in learned:
            offset, wait = residual_controls(learned[name], wait_limit_s(run))
        else:
            start = perf_counter()
            choice = select_release(run, predict=name != "release_margin", adjust_xy=name != "predict_time")
            offset, wait = choice.offset_m, choice.wait_s
            plan = {
                "compute_ms": 1000 * (perf_counter() - start),
                "decision_s": choice.measured_at_s,
                "open_command_s": choice.open_command_s,
                "overturning_margin_mm": 1000 * choice.overturning_margin_m,
                "friction_margin_m_s2": choice.friction_margin_m_s2,
                "score": choice.score,
            }
        layer = run.complete_placement(placement, xy_offset=offset, pre_descent_wait=wait)
        metrics = run.evaluate_stack([*snapshot["layers"], layer])
        methods[name] = {
            "offset_xy_mm": (offset * 1000).tolist(), "wait_s": wait, "plan": plan, "metrics": metrics,
        }
    timed_finish = methods["timed"]["metrics"]["task_finished_s"]
    reference_run = make_run(snapshot, timed_retreat_s=timed_finish)
    reference = centered_tower_check(reference_run, start_s=timed_finish if run.conveyor else 0.0)
    case = {key: value for key, value in snapshot.items() if key not in ("state", "layers", "placement")}
    return {"case": case, "prebuilt": reference, "methods": methods}


def predict_policy_actions(snapshots, models):
    from stable_baselines3 import SAC, TD3
    import torch

    torch.set_num_threads(1)
    env = LandingEnv(snapshots)
    observations = np.stack([env.reset(options={"case_index": i})[0] for i in range(len(snapshots))])
    actions = {}
    training = {}
    for name, spec in models.items():
        folder = Path(spec["folder"])
        metadata = json.loads((folder / "training.json").read_text())
        if metadata["algorithm"] != spec["algorithm"] or metadata["seed"] != spec["seed"]:
            raise ValueError(f"Unexpected policy metadata for {name}")
        algorithm = {"sac": SAC, "td3": TD3}[spec["algorithm"]]
        policy = algorithm.load(folder / "policy.zip", device="cpu")
        actions[name] = policy.predict(observations, deterministic=True)[0]
        training[name] = metadata
    return [{name: all_actions[i] for name, all_actions in actions.items()}
            for i in range(len(snapshots))], training


def measurements(record):
    result = record["metrics"]
    post = result["post_release_cycle"]
    last_layer = result["layers"][-1]
    values = {
        "finish_s": result["task_finished_s"],
        "touch_peak_n": last_layer["touch_peak_n_100ms"],
        "touch_impulse_ns": last_layer["touch_impulse_ns_100ms"],
        "max_interlayer_offset_mm": post["max_interlayer_offset_mm"],
        "max_base_drift_mm": post["max_base_drift_mm"],
    }
    if "post_release_slip_mm" in record:
        values["post_release_slip_mm"] = record["post_release_slip_mm"]
    return values


def summarize(rows, reference="timed", candidates=None):
    if not rows:
        return {"n": 0, "methods": {}}
    methods = {}
    for name in rows[0]["methods"] if candidates is None else candidates:
        successes = rescued = lost = 0
        pairs = []
        for row in rows:
            trial, control = row["methods"][name], row["methods"][reference]
            success, control_success = trial["metrics"]["success"], control["metrics"]["success"]
            successes += success
            rescued += success and not control_success
            lost += control_success and not success
            if success and control_success:
                pairs.append((measurements(trial), measurements(control)))
        paired = {}
        if pairs:
            for key in pairs[0][0]:
                values = [(a[key], b[key]) for a, b in pairs if a[key] is not None and b[key] is not None]
                if values:
                    paired[key] = {"method_median": median(a for a, _ in values),
                                   "reference_median": median(b for _, b in values),
                                   "paired_delta_median": median(a - b for a, b in values),
                                   "n": len(values)}
        method = {"successes": successes, "rescued_vs_reference": rescued, "lost_vs_reference": lost,
                  "jointly_successful": len(pairs), "paired_measurements": paired}
        station = rows[0]["methods"][name]["metrics"].get("station_s")
        if station is not None:
            method["qualified_per_minute"] = successes / len(rows) * (60 / station)
        planner_times = [r["methods"][name]["plan"]["compute_ms"] for r in rows if r["methods"][name]["plan"]]
        if planner_times:
            method["planner_median_ms"] = median(planner_times)
        methods[name] = method
    return {"n": len(rows), "reference": reference, "methods": methods}


def group_results(rows, reference="timed"):
    groups = {condition: [r for r in rows if r["case"]["condition"] == condition]
              for condition in ("periodic", "low_friction", "conveyor")}
    groups["periodic_1.42s"] = [r for r in groups["periodic"] if r["case"]["period_s"] == 1.42]
    summaries = {}
    for group, records in groups.items():
        if records:
            summaries[group] = {
                "all": summarize(records, reference=reference),
                "prebuilt_feasible": summarize([r for r in records if r["prebuilt"]["stable"]], reference=reference),
            }
            if "predict_xy_time" in records[0]["methods"]:
                summaries[group]["horizon"] = summarize(records, "release_margin", ["predict_xy_time"])
                summaries[group]["land_offset"] = summarize(records, "predict_time", ["predict_xy_time"])
    return summaries


def evaluate(config):
    snapshots = json.loads(Path(config["bank"]).read_text())
    models = config.get("models", {})
    if models:
        snapshots = [snapshot for snapshot in snapshots if snapshot["condition"] != "conveyor"]
        actions, training = predict_policy_actions(snapshots, models)
    else:
        actions, training = [{} for _ in snapshots], {}
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        rows = list(pool.map(evaluate_case, zip(snapshots, actions)))
    groups = group_results(rows)
    write_json(Path(config["output"]), {"training": training, "groups": groups, "cases": rows})
    for group, scores in groups.items():
        result = scores["all"]
        counts = {name: s["successes"] for name, s in result["methods"].items()}
        print(group, f"n={result['n']}", counts, flush=True)


def main():
    config = json.loads(Path("config.json").read_text())
    {"prepare": prepare, "evaluate": evaluate}[config["stage"]](config)


if __name__ == "__main__":
    main()
