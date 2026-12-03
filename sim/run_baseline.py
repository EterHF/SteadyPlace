"""Run the released stacking baseline on one case or the full benchmark."""
import argparse
from pathlib import Path

from sim.study_io import put, read


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE = "P06_04_low_household_reverse"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--case", metavar="ID", help=f"case ID (defaults to {DEFAULT_CASE})")
    cases.add_argument("--all", action="store_true", help="run the entire 2–11 item benchmark")
    parser.add_argument("--seed", type=int, help="scene design seed (defaults to the registered benchmark)")
    parser.add_argument("--output", type=Path, default=Path("runs/baseline"), help="directory for per-case JSON")
    args = parser.parse_args()

    from sim.capacity_design import ladder_jobs
    from sim.household_station import run_job

    cfg = read(ROOT / "configs/stack_capacity.json")
    if args.seed is not None:
        if args.seed < 0:
            parser.error("--seed must be non-negative")
        cfg["seed"] = args.seed
    jobs = ladder_jobs(cfg)
    if not args.all:
        case_id = args.case or DEFAULT_CASE
        jobs = [job for job in jobs if job["key"] == case_id]
        if not jobs:
            parser.error(f"unknown case {case_id!r}; see results/stack_capacity/ladder/registration.json")

    for job in jobs:
        result = run_job(job)
        output = args.output / str(cfg["seed"]) / (job["key"] + ".json")
        put(output, {"design_seed": cfg["seed"], "job": job, **result})
        robot = result["robot"]
        print(f"{job['key']}  {robot['cause']}  work={robot['work_s']:.2f} s  {output}", flush=True)


if __name__ == "__main__":
    main()
