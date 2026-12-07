"""Evaluate stacking controllers on matched cases and optionally check the published scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from math import isclose
import multiprocessing
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from sim.contact_metrics import job_value, opening_coverage
from sim.parallel_design import TRAIN_SEEDS, design
from sim.study_io import put, read

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/reference.csv"
CONTACT = ("fixed_split", "relief", "paced", "constant_soft", "normal", "tangent", "coupled")
POLICIES = ("fixed_split", "joint", "prior", "analytic", *(f"sac{s}" for s in TRAIN_SEEDS))
IDENTITY = ("suite", "case", "delay_ms", "method")
OUTCOMES = ("six", "complete", "cause")
MEASURES = ("peak_n", "first_peak_n", "slip_020_mm", "slip_3cycle_mm", "work_s",
            "package_opens", "tray_proxy_only_opens")
COLUMNS = (*IDENTITY, *OUTCOMES, *MEASURES)


def cases(suite):
    if suite == "contact":
        return read(ROOT / "configs/contact_cases.json")
    return design()["test"]


def make_spec(suite, job, method, delay, actor=None):
    spec = dict(key=f"{method}_{delay}_{job['key']}", job=job, mode=method, delay_ms=delay)
    if suite == "policy":
        spec["stage"] = "test"
        if method in ("fixed_split", "joint"):
            spec["track"] = "planner"
        else:
            spec["track"] = "sac"
            if method == "prior":
                spec["kind"] = "prior"
            elif method == "analytic":
                spec.update(kind="analytic", setting=4)  # Selected on the original validation split.
            else:
                path = actor if method == "custom" else ROOT/"policies"/f"s{method[3:]}.npz"
                spec.update(kind="actor", actor=str(path))
    return spec


def score(suite, row):
    robot = row["robot"]
    pieces = row["release_scores"]
    packages, proxy_only = opening_coverage(row)
    return dict(suite=suite, case=row["job"]["key"], delay_ms=row["delay_ms"], method=row["mode"],
                six=int(robot["six"]), complete=int(robot["complete"]), cause=robot["cause"],
                peak_n=robot["peak_n"], first_peak_n=pieces[0]["first_peak_n"] if pieces else None,
                slip_020_mm=job_value(row, "early_slip"), slip_3cycle_mm=job_value(row, "slip3"),
                work_s=robot["work_s"], package_opens=packages, tray_proxy_only_opens=proxy_only)


def evaluate(task):
    suite, spec, traces = task
    if suite == "contact":
        from sim.handoff_scoring import contact_rollout
        row = contact_rollout(spec)
    else:
        from sim.policy_rollout import rollout
        row = rollout(spec)
    if traces is not None:
        put(traces/suite/(spec["key"]+".json"), row)
    return score(suite, row)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", dir=path.parent, newline="", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def identity(row):
    return tuple(str(row[k]) for k in IDENTITY)


def verify(rows, expected):
    for row in rows:
        key = identity(row)
        if key not in expected:
            raise ValueError(f"No published reference for {key}")
        ref = expected[key]
        for field in (*OUTCOMES, *MEASURES):
            got, saved = row[field], ref[field]
            if field in OUTCOMES:
                same = str(got) == saved
            elif got is None or saved == "":
                same = got is None and saved == ""
            else:
                same = isclose(float(got), float(saved), rel_tol=1e-6, abs_tol=1e-4)
            if not same:
                raise ValueError(f"{key} {field}: got {got!r}, reference {saved!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("contact", "policy"), default="contact")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", help="one case ID (default: first registered case)")
    selection.add_argument("--all", action="store_true", help="run every case of this suite")
    parser.add_argument("--methods", nargs="+", help=f"contact: {', '.join(CONTACT)}; policy: {', '.join(POLICIES)}")
    parser.add_argument("--delay-ms", type=int, default=100, help="camera delivery latency (milliseconds)")
    parser.add_argument("--workers", type=int, default=1, help="parallel renderers on the available device")
    parser.add_argument("--actor", type=Path, help="include your own NumPy SAC actor in the policy suite")
    parser.add_argument("--output", type=Path, help="write per-job scores to CSV")
    parser.add_argument("--traces", type=Path, help="save per-job observations, actions and evaluation records")
    parser.add_argument("--verify", action="store_true", help="compare every job with results/reference.csv")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    if args.workers < 1 or args.delay_ms < 0:
        parser.error("workers must be positive and camera delay must be nonnegative")
    if args.output and args.output.resolve() == REFERENCE:
        parser.error("write new scores to a different CSV from the published reference")
    if args.actor and (args.suite != "policy" or not args.actor.is_file()):
        parser.error("--actor requires the policy suite and an existing .npz file")
    allowed = CONTACT if args.suite == "contact" else POLICIES
    defaults = allowed
    if args.suite == "contact" and args.delay_ms == 150:
        defaults = ("fixed_split", "relief", "paced", "coupled")
    methods = args.methods or defaults
    if set(methods) - set(allowed) or len(methods) != len(set(methods)):
        parser.error(f"use distinct methods from {', '.join(allowed)}")
    if args.actor:
        methods = (*methods, "custom")
    jobs = cases(args.suite)
    if not args.all:
        name = args.case or jobs[0]["key"]
        jobs = [j for j in jobs if j["key"] == name]
        if not jobs:
            parser.error(f"unknown {args.suite} case {name!r}")
    tasks = [(args.suite, make_spec(args.suite, j, m, args.delay_ms, args.actor), args.traces)
             for j in jobs for m in methods]
    if args.verify:
        with REFERENCE.open(newline="") as f:
            expected = {identity(r): r for r in csv.DictReader(f)}
        for job in jobs:
            for method in methods:
                key = (args.suite, job["key"], str(args.delay_ms), method)
                if key not in expected:
                    parser.error(f"no reference for {key}; use --output to record this experiment")
    if args.workers == 1:
        rows = list(map(evaluate, tasks))
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(evaluate, tasks))
    if args.output:
        write_csv(args.output, rows)
    print("method         six-cycle     peak N     slip 0.20 s (mm)     work (s)")
    for method in methods:
        group = [r for r in rows if r["method"] == method]
        values = []
        for column in ("peak_n", "slip_020_mm", "work_s"):
            observed = [r[column] for r in group if r[column] is not None]
            values.append(f"{median(observed):.3f}" if observed else "—")
        print(f"{method:<14} {sum(r['six'] for r in group):>3}/{len(group):<3}"
              f" {values[0]:>10} {values[1]:>20} {values[2]:>12}")
    if args.verify:
        verify(rows, expected)
        print(f"Verified {len(rows)} matched records.")


if __name__ == "__main__":
    main()
