"""Train the three-action residual SAC on the registered camera/encoder split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path

from sim.parallel_design import WAVES, check_splits, design, exploration_stream
from sim.policy_rollout import rollout
from sim.study_io import put, read

FIELDS = ("observation", "action", "reward", "next_observation", "done")


def collect(args):
    job, seed, actor = args
    spec = dict(stage="train", track="sac", mode="sac", job=job, delay_ms=100,
                kind="uniform" if actor is None else "actor", action_seed=seed)
    episode = rollout(spec, actor=actor)
    return [{key: placement[key] for key in FIELDS} for placement in episode["records"]]


def train(seed, waves, workers, output):
    from sim.residual_placement import OBS_DIM, analytic_action
    from sim.residual_sac import SACLearner

    plan = design()
    check_splits(plan)
    jobs, size = plan["train"], plan["jobs_per_wave"]
    exploration = exploration_stream(seed, len(jobs))
    # Capture both the physical sequence and the independent exploration draws for resumption.
    schedule = json.dumps([jobs, exploration], sort_keys=True, separators=(",", ":")).encode()
    run = dict(seed=seed, jobs_per_wave=size, schedule_sha256=sha256(schedule).hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    with (output/"train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output/"training.json"
        if manifest.exists() and read(manifest) != run:
            raise ValueError("This directory contains a different training split or seed")
        put(manifest, run)
        checkpoints = sorted(output.glob("wave-*.pt"))
        completed = 0
        if checkpoints:
            last = checkpoints[-1]
            completed = int(last.stem.split("-")[1])
            if waves < completed:
                raise ValueError(f"This run already completed {completed} waves")
            learner = SACLearner.load(last, prior=analytic_action)
            if learner.config["seed"] != seed:
                raise ValueError("Checkpoint seed differs from the training run")
            learner.export_actor(output/"actor.npz")
        else:
            learner = SACLearner(OBS_DIM, seed=seed, prior=analytic_action, capacity=8192)
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for start in range(completed, waves):
                indices = range(start*size, (start+1)*size)
                actor = learner.snapshot() if start else None
                tasks = [(jobs[i], exploration[i], actor) for i in indices]
                # map preserves registered order regardless of rendering time.
                samples = [sample for episode in pool.map(collect, tasks) for sample in episode]
                learner.add(samples)
                updates = len(samples) if learner.replay_size >= 32 else 0
                learner.update(updates, batch_size=64 if learner.replay_size >= 64 else 32)
                checkpoint = output/f"wave-{start+1:03}.pt"
                learner.save(checkpoint)
                learner.export_actor(output/"actor.npz")
                for previous in checkpoints:
                    previous.unlink(missing_ok=True)
                checkpoints = [checkpoint]
                print(f"wave {start+1}/{waves}  placements {learner.transitions_seen}  "
                      f"gradient updates {learner.updates}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=419, help="published seeds: 419, 793, 1259")
    parser.add_argument("--waves", type=int, default=WAVES, help="total waves, including any completed waves")
    parser.add_argument("--workers", type=int, default=1, help="parallel MuJoCo renderers on the available device")
    parser.add_argument("--output", type=Path, help="checkpoint directory (default: runs/sac/<seed>)")
    args = parser.parse_args()
    if args.seed < 0 or not 1 <= args.waves <= WAVES or args.workers < 1:
        parser.error(f"use a nonnegative seed, 1–{WAVES} waves and at least one worker")
    os.environ.setdefault("MUJOCO_GL", "egl")
    train(args.seed, args.waves, args.workers, args.output or Path("runs/sac")/str(args.seed))


if __name__ == "__main__":
    main()
