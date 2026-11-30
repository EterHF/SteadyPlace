"""Compare tray-tracking controllers on fresh phases and reduced friction."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from sim.evaluate_baselines import centered_tower_check
from sim.learn_baselines import write_json
from sim.release_experiments import group_results, make_run, suite_cases
from sim.stack import BLOCK_WIDTH, OPEN_S, RETRACT_S
from sim.tracking_stack import CALIBRATED_MASS_CORRECTION_KG, TrackingStackRun


METHODS = {
    "fixed_feedforward": {"tracking": "constant"},
    "higher_mass": {"tracking": "constant", "tracking_mass_kg": 7.0},
    "calibrated_feedforward": {"tracking": "calibrated"},
    "higher_mass_with_damping": {"tracking": "calibrated",
                                 "tracking_mass_kg": 7.0 - CALIBRATED_MASS_CORRECTION_KG},
}


def measure(run):
    squared_error = np.zeros(4)
    count = np.zeros(4, dtype=int)
    prefix_ordered = None

    def observe(run, label):
        nonlocal prefix_ordered
        if label.endswith("Descend with tray"):
            layer = int(label[0]) - 1
            error = run.data.site_xpos[run.tcp, 1] - run.data.xpos[run.tray, 1]
            squared_error[layer] += error**2
            count[layer] += 1
            if layer == 3 and prefix_ordered is None:
                height = run.data.xpos[run.blocks[:3], 2]
                prefix_ordered = bool(np.all(np.diff(height) > BLOCK_WIDTH / 2))

    run.on_step = observe
    result = run.run()
    touched = [layer for layer in result["layers"] if layer["first_touch_s"] is not None]
    before_open = sum(
        layer["first_touch_s"] <= layer["placed_s"] - OPEN_S - RETRACT_S + 1e-8
        for layer in touched
    )
    return {
        "metrics": result,
        "plan": None,
        "first_touch_before_open": before_open,
        "interfaces_touched": len(touched),
        "prefix_ordered": prefix_ordered,
        "approach_rms_mm": (1000 * np.sqrt(squared_error / count)).tolist(),
    }


def compare_case(case):
    trials = {}
    for name, options in METHODS.items():
        run = make_run(case, controller=TrackingStackRun, **options)
        trials[name] = measure(run)
    finish = trials["fixed_feedforward"]["metrics"]["task_finished_s"]
    reference = make_run(case, timed_retreat_s=finish)
    return {
        "case": case,
        "prebuilt": centered_tower_check(reference, start_s=finish if reference.conveyor else 0.0),
        "methods": trials,
    }


def main():
    config = json.loads(Path("config.json").read_text())
    protocol = json.loads(Path(config["protocol"]).read_text())
    cases = suite_cases(protocol)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        rows = list(pool.map(compare_case, cases))
    groups = group_results(rows, reference="fixed_feedforward")
    write_json(Path(config["output"]), {"protocol": protocol, "groups": groups, "cases": rows})
    for group, scores in groups.items():
        all_cases = scores["all"]
        counts = {name: m["successes"] for name, m in all_cases["methods"].items()}
        print(group, all_cases["n"], counts, flush=True)


if __name__ == "__main__":
    main()
