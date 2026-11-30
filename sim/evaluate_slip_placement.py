"""Compare coupled slip preview with sticking-only placement on paired trials."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

from sim.evaluate_contact_refinement import METHODS, measure
from sim.learn_baselines import write_json
from sim.release_experiments import group_results, make_run, summarize
from sim.slip_placement import SlipPlacementRun


CONTROLS = {"sticking_plan": False, "slip_plan": True}


def compare_case(anchor):
    case = anchor["case"]
    feedforward = METHODS["higher_mass_with_damping"]
    trials = {"strong_feedforward": anchor["methods"]["higher_mass_with_damping"]}
    reference_finish = trials["strong_feedforward"]["metrics"]["task_finished_s"]
    for name, preview in CONTROLS.items():
        run = make_run(case, controller=SlipPlacementRun, slip_preview=preview, **feedforward)
        result = measure(run)
        if result["metrics"]["task_finished_s"] != reference_finish:
            raise RuntimeError("The placement planner changed the simulated station timeline")
        compute = [p["compute_ms"] for p in run.placement_plans if "compute_ms" in p]
        result["placement_plans"] = run.placement_plans
        if compute:
            result["plan"] = {"compute_ms": median(compute)}
        trials[name] = result
    return {"case": case, "prebuilt": anchor["prebuilt"], "methods": trials}


def main():
    config = json.loads(Path("config.json").read_text())
    baselines = json.loads(Path(config["baseline"]).read_text())
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        rows = list(pool.map(compare_case, baselines["cases"]))
    groups = group_results(rows, reference="strong_feedforward")
    for group, result in groups.items():
        selected = [r for r in rows if r["case"]["condition"] == group or (
            group == "periodic_1.42s" and r["case"]["condition"] == "periodic"
            and r["case"]["period_s"] == 1.42
        )]
        result["slip_vs_sticking"] = summarize(selected, "sticking_plan", ["slip_plan"])
        scores = result["all"]
        print(group, scores["n"], {k: v["successes"] for k, v in scores["methods"].items()}, flush=True)
    write_json(Path(config["output"]), {"protocol": baselines["protocol"], "groups": groups, "cases": rows})


if __name__ == "__main__":
    main()
