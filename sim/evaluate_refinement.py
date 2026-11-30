"""Paired rollout evaluation for tray acceleration compensation and late release."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from sim.learn_baselines import write_json
from sim.release_experiments import (
    evaluate_case, group_results, make_run, make_scene_snapshot, predict_policy_actions, suite_cases, summarize,
)
from sim.tracking_stack import TrackingStackRun


METHODS = {
    "late_release": {"tracking": "original", "preview_release": True},
    "constant_inertia": {"tracking": "constant"},
    "constant_late_release": {"tracking": "constant", "preview_release": True},
    "task_inertia": {"tracking": "inertia"},
    "inertia_late_release": {"tracking": "inertia", "preview_release": True},
}


def compare_case(item):
    snapshot, policy_actions = item
    row = evaluate_case((snapshot, policy_actions), include_analytics=True)
    for name, options in METHODS.items():
        run = make_run(row["case"], controller=TrackingStackRun, **options)
        metrics = run.run()
        plan = run.release_plan
        row["methods"][name] = {
            "offset_xy_mm": [0.0, 0.0],
            "wait_s": plan["wait_s"] if plan else 0.0,
            "plan": plan,
            "metrics": metrics,
        }
    return row


def compare(config):
    protocol = json.loads(Path(config["protocol"]).read_text())
    cases = suite_cases(protocol)
    training = {}
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        snapshots = list(pool.map(make_scene_snapshot, cases))
    actions = [{} for _ in snapshots]
    models = config.get("models", {})
    if models:
        indices = [i for i, s in enumerate(snapshots) if s["condition"] != "conveyor"]
        policy_actions, training = predict_policy_actions([snapshots[i] for i in indices], models)
        for i, choices in zip(indices, policy_actions):
            actions[i] = choices
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        rows = list(pool.map(compare_case, zip(snapshots, actions)))
    groups = group_results(rows)
    for group, result in groups.items():
        group_rows = [r for r in rows if (
            r["case"]["condition"] == group or
            (group == "periodic_1.42s" and r["case"]["condition"] == "periodic"
             and r["case"]["period_s"] == 1.42)
        )]
        result["late_preview_given_inertia"] = summarize(group_rows, "task_inertia", ["inertia_late_release"])
        result["late_preview_given_constant"] = summarize(group_rows, "constant_inertia", ["constant_late_release"])
        result["state_dependent_inertia"] = summarize(group_rows, "constant_inertia", ["task_inertia"])
        counts = {name: s["successes"] for name, s in result["all"]["methods"].items()}
        print(group, f"n={result['all']['n']}", counts, flush=True)
    write_json(Path(config["output"]), {"protocol": protocol, "groups": groups, "training": training, "cases": rows})


def main():
    compare(json.loads(Path("config.json").read_text()))


if __name__ == "__main__":
    main()
