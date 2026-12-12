"""Train and compare visual stacking policies on paired jobs."""

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config.json", help="flat training configuration"
    )
    parser.add_argument(
        "--suite",
        choices=("main", "ablation", "contact", "mechanics", "robustness", "review", "all",
                 "factorial", "matched", "stability", "vision", "height", "transport", "timing"),
        default="main",
        help="paired experiment, default: main",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="two training jobs per learner, first seed and one evaluation case per group",
    )
    parser.add_argument("--workers", type=int, help="parallel rendering processes (default in config.json)")
    parser.add_argument("--devices", nargs="+", type=int, help="physical EGL device numbers, e.g. 0 1")
    parser.add_argument("--seeds", type=int, nargs="+", help="positive, distinct training seeds")
    parser.add_argument("--weights", type=Path, help="reuse single/M2 actors from a completed run")
    parser.add_argument(
        "--output", type=Path, help="new or empty output directory (default: runs/<suite>/<timestamp>)"
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    limits = {
        "workers": (1, None),
        "single_waves": (1, 64),
        "feedback_waves": (2, 32),
        "feedback_updates": (1, None),
        "alignment_waves": (1, 16),
    }
    if not isinstance(cfg, dict) or set(cfg) != {*limits, "seeds"}:
        parser.error("config must contain exactly the keys in config.json")
    if args.workers is not None:
        cfg["workers"] = args.workers
    if args.seeds:
        cfg["seeds"] = args.seeds
    for key, (low, high) in limits.items():
        if type(cfg[key]) is not int or cfg[key] < low or (high and cfg[key] > high):
            parser.error(f"{key} must be an integer in [{low}, {high or 'inf'}]")
    seeds = cfg["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int or s < 1 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        parser.error("provide distinct positive integer seeds")
    if args.smoke:
        cfg["seeds"] = seeds[:1]
    if args.devices and min(args.devices) < 0:
        parser.error("device numbers must be nonnegative")
    if args.output is None:
        name = args.suite + ("-smoke" if args.smoke else "")
        args.output = ROOT / "runs" / name / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be new or empty to avoid mixing experiments")
    return args, cfg


def initialize_worker(devices):
    # Select the EGL device before the first MuJoCo rendering context is created.
    if devices:
        rank = mp.current_process()._identity[-1] - 1
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(devices[rank % len(devices)])
    import cv2

    cv2.setNumThreads(1)


def main():
    args, cfg = arguments()
    os.environ.setdefault("MUJOCO_GL", "egl")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

    from sim.evaluate import (
        RULES,
        comparisons,
        evaluate,
        extend_cases,
        paired,
        summarize,
        tasks,
        transport_rows,
        write_csv,
    )
    from sim.scenarios import schedule
    from sim.train import train

    groups = list(comparisons(args.suite))
    methods = {method for _, names, _ in groups for method in names}
    plan = schedule()
    extend_cases(plan, groups)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(**cfg, suite=args.suite, smoke=args.smoke, renderer=os.environ["MUJOCO_GL"])
    if args.weights:
        from hashlib import sha256

        settings["frozen"] = {p.name: sha256(p.read_bytes()).hexdigest()
                              for p in args.weights.glob("*.npz") if p.name.startswith(("m2-", "single-"))}
    (out / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Output: {out}", flush=True)
    if args.smoke:
        print("SMOKE: shortened training and evaluation, not a benchmark.", flush=True)
    seeds = ([0] if methods.intersection(RULES) else []) + (
        cfg["seeds"] if methods.difference(RULES) else []
    )
    review = args.suite in ("review", "all")
    rows = []
    # Start the Linux rendering workers before loading the CPU learner in the parent.
    with ProcessPoolExecutor(
        cfg["workers"],
        mp_context=mp.get_context("fork"),
        initializer=initialize_worker,
        initargs=(args.devices,),
    ) as pool:
        pool.submit(os.getpid).result()
        for seed in seeds:
            actors, forecast = {}, None
            if seed:
                import torch

                torch.set_num_threads(1)
                actors, forecast = train(pool, plan, methods, seed, cfg, args.smoke, args.weights)
                for name, actor in actors.items():
                    actor.save(out / f"{name}-{seed}.npz")
            jobs = list(tasks(plan, groups, seed, actors, forecast, args.smoke, review))
            print(f"Evaluating {len(jobs)} jobs", flush=True)
            for i, row in enumerate(pool.map(evaluate, jobs), 1):
                rows.append(row)
                if i % 32 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}", flush=True)
            write_csv(out / "transport.csv", transport_rows(rows))
            write_csv(out / "trials.csv", ({k: v for k, v in r.items() if k != "transport"} for r in rows))
    if args.suite == "transport":
        from supplementary.effects import transport_summary

        write_csv(out / "transport_summary.csv", transport_summary(rows))
    if not args.smoke:
        from supplementary.review import order_results

        write_csv(out / "orders.csv", order_results(rows, plan["fresh"]))
    summary = list(summarize(rows))
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired.csv", paired(rows))
    if review:
        from supplementary.review import reversals

        write_csv(out / "reversals.csv", reversals(rows))
    for r in summary:
        print(
            f"{r['split']:5s} {r['condition']:9s} {r['method']:14s} "
            f"{r['success']}/{r['jobs']} ({r['pct']:.1f}%)"
        )
    print(f"Results: {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
