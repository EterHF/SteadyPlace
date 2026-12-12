"""Train the SAC policies from the scheduled jobs, without pre-existing weights."""

import numpy as np

from sim import policy, registration, single
from sim.rollout import rollout, single_training
from sim.sac import ActorSnapshot, SACLearner
from sim.scenarios import (
    ALIGNMENT_BATCH,
    FEEDBACK_BATCH,
    SINGLE_BATCH,
    exploration_stream,
)


def collect(task):
    case, method, seed, actor, forecast, upper = task
    if method in ("single", "matched"):
        return single_training(case, seed, actor, randomized=method == "matched")
    episode = rollout(case, method, actor, exploration=seed, forecast=forecast, upper=upper)
    if method in ("m2_learned", "m2_residual", "m2_risk"):
        return registration.transitions(**episode)
    return episode


def samples(episodes, mode, *, warmup=False):
    for episode in episodes:
        if warmup:
            # Random warm-up actions are shared. Each ablation sees only its own features.
            for record in episode["records"]:
                for step in record["steps"]:
                    step["obs"] = policy.observe(step["packet"], mode).tolist()
        yield from policy.reward_steps(
            episode["records"], episode["stop"], episode["end"], episode["frames"]
        )


def train(pool, plan, methods, seed, config, smoke=False, weights=None):
    """Optionally reuse frozen single/M2 actors. Collect new policies in a fixed order."""
    actors = {}
    forecast = None
    bases = {name.split("_")[0] for name in methods}
    if weights is not None:
        for name in sorted(bases.intersection(("single", "m2"))):
            actors[name] = ActorSnapshot.load(weights / f"{name}-{seed}.npz")
    stream = exploration_stream(seed, len(plan["single"]))
    upper_stream = np.random.default_rng([711724, seed]).integers(1, 2**60, len(plan["alignment"])).tolist()

    def batch(key, mode, start, size, actor=None, model=None, upper=None):
        jobs = plan[key]
        draws = upper_stream if key == "alignment" else stream
        tasks = [(jobs[i], mode, draws[i], actor, model, upper) for i in range(start, start + size)]
        return list(pool.map(collect, tasks))

    def report(name, wave, total, learner):
        print(
            f"{name}  seed={seed}  wave={wave}/{total}  samples={learner.transitions_seen}  "
            f"updates={learner.updates}",
            flush=True,
        )

    if "single" in bases and "single" not in actors:
        learner = SACLearner(single.OBS_DIM, seed=seed, prior=single.analytic_action, capacity=8192)
        waves = 1 if smoke else config["single_waves"]
        size = 2 if smoke else SINGLE_BATCH
        for i in range(waves):
            actor = learner.snapshot() if i else None
            episodes = batch("single", "single", i * size, size, actor)
            rows = [row for episode in episodes for row in episode]
            learner.add(rows)
            updates = 2 if smoke else len(rows) if len(learner) >= 32 else 0
            learner.update(updates, batch_size=8 if smoke else 64 if len(learner) >= 64 else 32)
            report("single", i + 1, waves, learner)
        actors["single"] = learner.snapshot()

    if "matched" in bases:
        # Same randomized jobs, warmup, gradient steps and batches as M2.
        learner = SACLearner(single.OBS_DIM, seed=seed, prior=single.analytic_action,
                             capacity=32768, initial_alpha=0.03)
        waves = 2 if smoke else config["feedback_waves"]
        for i in range(1, waves):
            size = 2 if smoke else FEEDBACK_BATCH * (2 if i == 1 else 1)
            episodes = batch("train", "matched", 0 if i == 1 else i * FEEDBACK_BATCH,
                             size, None if i == 1 else learner.snapshot())
            learner.add(row for ep in episodes for row in ep)
            learner.update(2 if smoke else config["feedback_updates"] * (2 if i == 1 else 1), 128)
            report("matched", i + 1, waves, learner)
        actors["matched"] = learner.snapshot()

    modes = [m for m in policy.MODES if m in bases and m not in actors]
    if modes:
        warm = batch("train", "m3", 0, 2 if smoke else 2 * FEEDBACK_BATCH)
        if "m4" in modes:
            from supplementary.forecast import Forecast

            forecast = Forecast.fit([episode["records"] for episode in warm], seed)
        for mode in modes:
            learner = SACLearner(
                policy.OBS_DIM,
                seed=seed,
                prior=policy.neutral,
                action_dim=policy.ACTION_DIM,
                capacity=32768,
                initial_alpha=0.03,
            )
            learner.add(samples(warm, mode, warmup=True))
            waves = 2 if smoke else config["feedback_waves"]
            updates = config["feedback_updates"]
            learner.update(2 if smoke else 2 * updates, 128)
            report(mode, 2, waves, learner)
            for i in range(2, waves):
                episodes = batch(
                    "train",
                    mode,
                    i * FEEDBACK_BATCH,
                    FEEDBACK_BATCH,
                    learner.snapshot(),
                    forecast if mode == "m4" else None,
                )
                learner.add(samples(episodes, mode))
                learner.update(updates, 128)
                report(mode, i + 1, waves, learner)
            actors[mode] = learner.snapshot()

    for name in ("m2_learned", "m2_residual", "m2_risk"):
        if name not in methods:
            continue
        bounded = name != "m2_learned"
        learner = SACLearner(
            registration.BALANCE_OBS if bounded else registration.OBS,
            seed=seed,
            action_dim=1,
            prior=registration.zero_residual if bounded else registration.prior,
            expectile=0.25 if name == "m2_risk" else 0.50,
            capacity=2048,
            gamma=0.97,
            initial_alpha=0.03,
        )
        waves = 1 if smoke else config["alignment_waves"]
        size = 2 if smoke else ALIGNMENT_BATCH
        for i in range(waves):
            upper = learner.snapshot() if i >= 2 else None
            episodes = batch("alignment", name, i * size, size, actors["m2"], upper=upper)
            learner.add(row for ep in episodes for row in ep)
            learner.update(2 if smoke else 64, 64)
            report(name, i + 1, waves, learner)
        actors[name] = learner.snapshot()
    return actors, forecast
