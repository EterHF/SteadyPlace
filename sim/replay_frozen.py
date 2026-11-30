"""Replay the published stacking controller and its baselines on the confirmation split."""

import argparse
from contextlib import chdir
from pathlib import Path

from sim.learn_baselines import write_json
from sim.placement_study import read_json
from sim.stack_target90 import CORNERS, evaluate
from sim.target90_report import by_method, summarize
from sim.target90_study import PROTOCOL, REPORT, ROOT, confirmation_set, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="replay all confirmation phases and friction conditions")
    parser.add_argument("--compare", action="store_true", help="include the published baselines and ablations")
    parser.add_argument("--workers", type=int, default=1, help="number of CPU simulation workers")
    parser.add_argument("--output", type=Path, help="directory for the per-trial JSON and progress")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    selection = read_json(REPORT / "selection.json")
    protocol = read_json(PROTOCOL)
    config = confirmation_set(selection)
    if args.compare:
        for seed in protocol["seeds"]:
            actor = f"sac{seed}"
            archived = Path(config["weights"][actor]).relative_to(ROOT).as_posix()
            checkpoint = ROOT / "checkpoints" / "sac" / f"seed-{seed}.zip"
            if digest(checkpoint) != selection["hashes"][archived]:
                raise ValueError(f"Checkpoint does not match the frozen SAC seed {seed}")
            config["weights"][actor] = str(checkpoint)
    else:
        config["variants"] = [v for v in config["variants"] if v["label"] == "primary"]
        config["weights"] = {"ff": None}

    config["workers"] = args.workers
    if not args.full:
        # The first condition is a low-friction phase at the fastest tray period.
        config.update(indices=[0], probes=list(CORNERS))
    scope = "full" if args.full else "sample"
    methods = "comparison" if args.compare else "primary"
    directory = (args.output or ROOT / "runs" / "replay" / f"{scope}-{methods}").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with chdir(directory):
        evaluate(config)

    groups = by_method(read_json(directory / "summary.json"))
    for name, cases in groups.items():
        successes = [points[corner]["success"]
                     for (_, _, condition), arms in cases.items() if condition == "low_friction"
                     for points in arms.values() for corner in CORNERS]
        print(f"{name}: {sum(successes)}/{len(successes)} low-friction corner trials")
    if args.full:
        write_json(directory / "metrics.json", {name: summarize(cases, protocol, "confirmation")
                                               for name, cases in groups.items()})
    print(f"Per-trial results: {directory / 'summary.json'}")


if __name__ == "__main__":
    main()
