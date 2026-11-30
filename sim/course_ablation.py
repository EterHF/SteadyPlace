"""Single-change training and paired physical replays for the stacking course study."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from sim.evaluate_baselines import centered_tower_check
from sim.learn_baselines import train_actor, write_json
from sim.load_transfer import LoadTransferRun
from sim.placement_study import match_clock, read_json, rollout, test_cases
from sim.release_experiments import make_run
from sim.residual_task import CANDIDATES, MAX_OFFSET_M, MAX_SHIFT_S, ResidualEnv, TRACKING, make_prefix
from sim.tolerance_learning import ZERO, fourth_action, noise_radius


CORNERS = {"minus_minus": (-1, -1), "minus_plus": (-1, 1),
           "plus_minus": (1, -1), "plus_plus": (1, 1)}


class TrainingEnv(ResidualEnv):
    def __init__(self, snapshots, *, cell, radius):
        super().__init__(snapshots)
        self.cell = cell
        self.radius = radius

    def step(self, action):
        if self.placement is not None and self.placement.layer == 3:
            # Consume identical draws in the clean arm so paired seeds see the same resets.
            sample = self.np_random.uniform(-self.radius, self.radius)
            if self.cell["headroom"]:
                action = fourth_action(action, sample if self.cell["jitter"] else ZERO, self.radius)
        return super().step(action)


def training_cases(states, cell, protocol):
    fast = set(protocol["fastest_train_periods_s"])
    return [state for state in states for _ in range(
        protocol["fast_sampling_weight"] if cell["focus"] and state["case"]["period_s"] in fast else 1)]


def train(config):
    protocol = read_json(config["protocol"])
    cell = protocol["cells"][config["cell"]]
    states = read_json(config["bank"])["train"]
    population = training_cases(states, cell, protocol)
    constructor = partial(TrainingEnv, cell=cell, radius=noise_radius(protocol["execution_error"]))
    train_actor(config, population, constructor)
    metadata = read_json("training.json")
    if metadata["decisions"] != config["steps"] or metadata["updates"] != config["steps"] - 128:
        raise ValueError("Unmatched physics or optimization budget")
    metadata.update(training_case_count=len(states), reset_sampling_slots=len(population),
                    reset_population_by_period=dict(Counter(s["case"]["period_s"] for s in population)),
                    cell=config["cell"], action_mapping=cell)
    write_json(Path("training.json"), metadata)


def prepare(config):
    protocol = read_json(config["protocol"])
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        tests = list(pool.map(make_prefix, test_cases(protocol)))
    # Production of initial conditions contains no learned decision or terminal outcome.
    write_json(Path("bank.json"), {"test": tests})


def error_points(case, protocol, *, interior=True):
    points = {"clean": ZERO}
    if case["condition"] == "low_friction":
        radius = noise_radius(protocol["execution_error"])
        points.update({name: radius * signs for name, signs in CORNERS.items()})
        if interior:
            # Draw depends only on the physical case, never the seed, policy, or evaluation order.
            rng = np.random.default_rng([protocol["random_error_seed"], round(case["period_s"] * 1000),
                                         round(case["start_phase_deg"] * 10000)])
            points["interior"] = rng.uniform(-radius, radius)
    return points


def load_actor(name, weight):
    from stable_baselines3 import SAC, TD3
    import torch

    if name == "ff":
        return lambda obs, turn: ZERO
    if name == "q":
        from sim.paired_q import Ensemble
        checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
        stages = [Ensemble(checkpoint[s]) for s in ("third", "fourth")]
        return lambda obs, turn: CANDIDATES[stages[turn].choose(obs, gated=False)]
    actor = (TD3 if name == "td3" else SAC).load(weight, device="cpu")
    return lambda obs, turn: actor.predict(obs, deterministic=True)[0]


def init_evaluation(config):
    import torch
    global ACTORS, SPEC, PROTOCOL
    torch.set_num_threads(1)
    PROTOCOL = read_json(config["protocol"])
    SPEC = read_json(config["transfer_protocol"])["load_transfer"]
    ACTORS = {name: load_actor(name, weight) for name, weight in config["weights"].items()}


def replay(env, actor, arm, radius, error):
    run = env.run
    run.mode = {"step": "step_open", "ramp": "fixed_ramp"}[arm["release"]]
    run.releases = []
    commands = []
    clipped = False
    mask = arm.get("mask", "full")

    def command(observation, turn):
        nonlocal clipped
        raw = np.asarray(actor(observation, turn), dtype=float).copy()
        if mask == ("no_fourth" if turn else "no_third"):
            raw.fill(0.)
        elif mask == "only_lateral":
            raw[1] = 0.
        elif mask == "only_timing":
            raw[0] = 0.
        if not np.isfinite(raw).all() or np.any(np.abs(raw) > 1.000001):
            raise ValueError("Invalid actor command")
        center = raw * (1 - radius) if turn and arm["headroom"] else raw
        commands.append((center * [1000 * MAX_OFFSET_M, 1000 * MAX_SHIFT_S]).tolist())
        applied = center + error if turn else center
        clipped |= bool(np.any(np.abs(applied) > 1.0 + 1.e-9))
        return np.clip(applied, -1., 1.)

    record = rollout(env, command)
    match_clock([record])
    if [r["layer"] for r in run.releases] != [3, 4]:
        raise ValueError("Missing physical load transfer measurements")
    metrics = record["metrics"]
    fourth = metrics["layers"][-1]
    summary = {"success": metrics["success"], "slip_mm": record["post_release_slip_mm"],
               "peak_n": fourth["touch_peak_n_100ms"], "shear_ns": run.releases[-1]["shear_impulse_ns"],
               "finish_s": metrics["task_finished_s"], "clipped": clipped,
               "command_mm_ms": commands, "executed_mm_ms": [
                   [a["offset_y_mm"], 1000 * a["descent_shift_s"]] for a in record["actions"]],
               "supported_fraction": metrics["post_release_cycle"]["fraction_all_layers_supported"],
               "ordered": metrics["post_release_cycle"]["ordered"]}
    return summary, record


def evaluate_case(snapshot, *, arms, split, prebuilt):
    case = snapshot["case"]
    run = make_run(case, controller=LoadTransferRun, spec=SPEC, **TRACKING)
    env = ResidualEnv([snapshot], run=run)
    radius = noise_radius(PROTOCOL["execution_error"])
    errors = error_points(case, PROTOCOL, interior=split == "test")
    trials = {}
    for name, arm in arms.items():
        trials[name] = {label: replay(env, ACTORS[arm["actor"]], arm, radius, err)[0]
                        for label, err in errors.items()}
    row = {"case": case, "error_mm_ms": {k: (e * [1000 * MAX_OFFSET_M, 1000 * MAX_SHIFT_S]).tolist()
                                         for k, e in errors.items()}, "trials": trials}
    if prebuilt:
        row["prebuilt_stable"] = centered_tower_check(make_run(case, timed_retreat_s=20.92))["stable"]
    return row


def evaluate(config):
    split = config["split"]
    bank = read_json(config["bank"])[split]
    if "case_indices" in config:
        bank = [bank[i] for i in config["case_indices"]]
    arms = config["arms"]
    if "selection" in config:
        selected = read_json(config["selection"])["selected"]
        arms = {mask: {**arms[selected], "mask": mask}
                for mask in ("full", "no_third", "no_fourth", "only_lateral", "only_timing")}
        config = {**config, "weights": {arms["full"]["actor"]: config["weights"][arms["full"]["actor"]]}}
    with ProcessPoolExecutor(max_workers=config["workers"], initializer=init_evaluation,
                             initargs=(config,)) as pool:
        task = partial(evaluate_case, arms=arms, split=split, prebuilt=config.get("prebuilt", False))
        rows = []
        for row in pool.map(task, bank):
            rows.append(row)
            if len(rows) % 12 == 0 or len(rows) == len(bank):
                write_json(Path("progress.json"), {"completed_cases": len(rows), "cases": len(bank)})
    write_json(Path("summary.json"), {"seed": config.get("seed"), "split": split, "arms": arms, "cases": rows})


def witness(config):
    from sim.tolerance_learning import ExecutionNoiseEnv
    init_evaluation(config)
    radius = noise_radius(PROTOCOL["execution_error"])
    archive = read_json(config["archive_bank"])
    prior = read_json(config["bank"])
    other_originals = {k: read_json(v)["cases"] for k, v in config.get("extra_results", {}).items()}
    checks = []
    for original, indices, bank, results in (
            (True, (0, 1), archive, config["original_results"]),
            (False, (0, 1, 2), prior, config["jitter_results"])):
        rows = read_json(results)["cases"]
        for index in indices:
            state = bank["test"][index]
            run = make_run(state["case"], controller=LoadTransferRun, spec=SPEC, **TRACKING)
            env = ResidualEnv([state], run=run)
            errors = {"clean": ZERO}
            if not original and state["case"]["condition"] == "low_friction":
                probe = radius * ([-1, 1] if index % 4 < 2 else [1, 1])
                errors.update(early=-probe, late=probe)
            for actor in (("ff", "sac", *other_originals) if original else ("ff", "jitter")):
                for label, error in errors.items():
                    if original:
                        key = {"ff": "strong_feedforward", "q": "sequential_q_greedy"}.get(actor, actor)
                        ref = other_originals.get(actor, rows)[index]["methods"][key]
                    else:
                        ref = rows[index]["results"][label]["feedforward" if actor == "ff" else "sac"]
                    arm = {"headroom": not original, "release": "step"}
                    _, actual = replay(env, ACTORS[actor], arm, radius, error)
                    if any(actual[key] != ref[key] for key in ("actions", "metrics", "post_release_slip_mm")):
                        raise ValueError(f"Archived replay differs: {original=} {index=} {actor=} {label=}")
                    checks.append([original, index, actor, label])

    # Pair the seeds and resets with the archived stochastic training environment, not just evaluation.
    states = prior["train"]
    old_env = ExecutionNoiseEnv(states, radius=radius)
    new_env = TrainingEnv(states, cell=PROTOCOL["cells"]["jitter"], radius=radius)
    clean_env = TrainingEnv(states, cell=PROTOCOL["cells"]["bounded"], radius=radius)
    for episode in range(3):
        obs, _ = old_env.reset(seed=41 if episode == 0 else None)
        new, _ = new_env.reset(seed=41 if episode == 0 else None)
        clean, _ = clean_env.reset(seed=41 if episode == 0 else None)
        if not np.array_equal(obs, new) or not np.array_equal(obs, clean):
            raise ValueError("Unmatched reset, noise or RNG stream")
        for action in ([0.23, -0.44], [-0.67, 0.19]):
            a, b = old_env.step(action), new_env.step(action)
            clean_env.step(action)
            if not np.array_equal(a[0], b[0]) or a[1:] != b[1:]:
                raise ValueError("New stochastic training environment differs from archived version")
    write_json(Path("witness.json"), {"exact_old_rollouts": checks, "matched_two_decision_episodes": 3})


def main():
    config = read_json("config.json")
    {"witness": witness, "prepare": prepare, "train": train, "evaluate": evaluate}[config["stage"]](config)


if __name__ == "__main__":
    main()
