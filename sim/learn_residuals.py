"""Build paired transition data for sequential residual reinforcement learning."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np

from sim.evaluate_baselines import centered_tower_check
from sim.learn_baselines import snapshot_placement, train_actor, write_json
from sim.release_experiments import group_results, make_run
from sim.residual_task import CANDIDATES, ResidualEnv, make_prefix, make_residual_run


def scenario_sets(protocol):
    def cases(periods, phases, friction_levels):
        return [{"period_s": p, "start_phase_deg": phase, "surface_friction": mu,
                 "condition": "periodic" if mu is None else "low_friction"}
                for p, phase, mu in product(periods, phases, friction_levels)]

    sets = {
        "train": cases(protocol["train_periods_s"], protocol["train_phases_deg"], protocol["train_friction"]),
        "validation": cases(protocol["validation_periods_s"], protocol["validation_phases_deg"],
                            protocol["test_friction"]),
        "test": cases(protocol["test_periods_s"], protocol["test_phases_deg"], protocol["test_friction"]),
    }
    phase_keys = [{(c["period_s"], c["start_phase_deg"]) for c in group} for group in sets.values()]
    if any(phase_keys[i] & phase_keys[j] for i in range(3) for j in range(i)):
        raise ValueError("The train, validation and test motion conditions must be disjoint")
    return sets


def prepare(config):
    protocol = json.loads(Path(config["protocol"]).read_text())
    groups = scenario_sets(protocol)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        bank = {split: list(pool.map(make_prefix, cases)) for split, cases in groups.items()}
    witness = bank["train"][0]
    env = ResidualEnv([witness])
    env.reset()
    _, _, terminal, _, _ = env.step(CANDIDATES[0])
    if terminal:
        raise RuntimeError("The third layer must lead to a fourth-layer observation")
    _, _, terminal, _, result = env.step(CANDIDATES[0])
    if not terminal or result["metrics"] != make_residual_run(witness["case"]).run():
        raise RuntimeError("The zero-residual episode must exactly replay the strong feedforward controller")
    write_json(Path(config["bank"]), bank)
    print({split: len(states) for split, states in bank.items()}, flush=True)


def counterfactuals(snapshot):
    env = ResidualEnv([snapshot])
    first_obs, _ = env.reset()
    second_obs, immediate, terminal_reward, success = [], [], [], []
    for a in CANDIDATES:
        env.restore(snapshot)
        observation, reward, done, _, _ = env.step(a)
        if done:
            raise RuntimeError("Unexpected end before the fourth placement")
        second_obs.append(observation.tolist())
        immediate.append(reward)
        branch = snapshot_placement(env.run, env.placement, env.layers)
        rewards, outcomes = [], []
        for b in CANDIDATES:
            env.restore(branch)
            _, reward, done, _, info = env.step(b)
            if not done:
                raise RuntimeError("A fourth-layer decision must be terminal")
            rewards.append(reward)
            outcomes.append(info["success"])
        terminal_reward.append(rewards)
        success.append(outcomes)
    return {"case": snapshot["case"], "first_observation": first_obs.tolist(), "second_observation": second_obs,
            "first_reward": immediate, "last_reward": terminal_reward, "success": success}


def collect(config):
    bank = json.loads(Path(config["bank"]).read_text())
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        rows = list(pool.map(counterfactuals, bank["train"]))
    actions = len(CANDIDATES)
    result = {"simulated_transitions": len(rows) * (actions + actions**2), "rows": rows}
    write_json(Path(config["data"]), result)
    print(f"Collected {result['simulated_transitions']} transitions from {len(rows)} training conditions.", flush=True)


def online(config):
    bank = json.loads(Path(config["bank"]).read_text())
    train_actor(config, bank["train"], ResidualEnv)


_POLICIES = {}


def install_policies(config):
    import torch

    torch.set_num_threads(1)
    _POLICIES.clear()
    _POLICIES["strong_feedforward"] = lambda obs, turn: CANDIDATES[0]
    if "fitted" in config:
        from sim.paired_q import Ensemble

        data = torch.load(Path(config["fitted"]) / "policy.pt", map_location="cpu", weights_only=True)
        critics = [Ensemble(data["third"]), Ensemble(data["fourth"])]
        _POLICIES["fourth_only_q"] = lambda obs, turn: (
            CANDIDATES[critics[turn].choose(obs)] if turn else CANDIDATES[0]
        )
        _POLICIES["sequential_q_greedy"] = lambda obs, turn: CANDIDATES[critics[turn].choose(obs, gated=False)]
        _POLICIES["sequential_q_gated"] = lambda obs, turn: CANDIDATES[critics[turn].choose(obs)]

    if config.get("actors"):
        from stable_baselines3 import SAC, TD3

        for name, spec in config["actors"].items():
            algorithm = {"sac": SAC, "td3": TD3}[spec["algorithm"]]
            model = algorithm.load(Path(spec["folder"]) / "policy.zip", device="cpu")
            _POLICIES[name] = lambda obs, turn, model=model: model.predict(obs, deterministic=True)[0]


def evaluate_case(snapshot):
    env = ResidualEnv([snapshot])
    methods = {}
    for name, policy in _POLICIES.items():
        obs, _ = env.reset()
        trace = []
        for turn in range(2):
            obs, _, done, _, info = env.step(policy(obs, turn))
            if done != (turn == 1):
                raise RuntimeError("Invalid residual evaluation horizon")
            trace.append({key: info[key] for key in ("layer", "offset_y_mm", "descent_shift_s")})
        methods[name] = {
            "metrics": info["metrics"], "plan": None, "actions": trace,
            "post_release_slip_mm": info["post_release_slip_mm"],
        }
    finish = methods["strong_feedforward"]["metrics"]["task_finished_s"]
    if any(r["metrics"]["task_finished_s"] != finish for r in methods.values()):
        raise RuntimeError("Residual control changed the tested station cycle")
    case = snapshot["case"]
    reference = make_run(case, timed_retreat_s=finish)
    return {"case": case, "prebuilt": centered_tower_check(reference), "methods": methods}


def evaluate(config):
    bank = json.loads(Path(config["bank"]).read_text())
    split = config["split"]
    if split not in ("validation", "test"):
        raise ValueError("Evaluate on validation or test conditions")
    training = {}
    if "fitted" in config:
        training["paired_fitted_q"] = json.loads((Path(config["fitted"]) / "training.json").read_text())
    for name, actor in config.get("actors", {}).items():
        training[name] = json.loads((Path(actor["folder"]) / "training.json").read_text())
    with ProcessPoolExecutor(max_workers=config["workers"], initializer=install_policies, initargs=(config,)) as pool:
        rows = list(pool.map(evaluate_case, bank[split]))
    groups = group_results(rows, reference="strong_feedforward")
    write_json(Path(config["output"]), {"split": split, "groups": groups, "training": training, "cases": rows})
    for group, statistics in groups.items():
        methods = statistics["all"]["methods"]
        print(group, statistics["all"]["n"], {name: m["successes"] for name, m in methods.items()}, flush=True)


def fit(config):
    from sim.paired_q import fit as fit_q

    fit_q(config)


def main():
    config = json.loads(Path("config.json").read_text())
    {"prepare": prepare, "collect": collect, "fit": fit, "online": online, "evaluate": evaluate}[config["stage"]](config)


if __name__ == "__main__":
    main()
