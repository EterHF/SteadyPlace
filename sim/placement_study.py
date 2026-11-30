"""Shared held-out cases and rollout measurements for the four placement experiments."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from time import sleep

import numpy as np

from sim.learn_baselines import write_json
from sim.learn_residuals import scenario_sets
from sim.residual_task import ResidualEnv, make_prefix


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_cases(protocol, *, extra_friction=False):
    friction = list(protocol["test_friction"])
    if extra_friction:
        friction.append(protocol["history_extra_friction"])
    return [
        {"period_s": period, "start_phase_deg": phase, "surface_friction": mu,
         "condition": "periodic" if mu is None else "low_friction" if mu == friction[0] else "intermediate_friction"}
        for period, phase, mu in product(protocol["test_periods_s"], protocol["test_phases_deg"], friction)
    ]


def prepare(config):
    protocol = read_json(config["protocol"])
    previous = scenario_sets(read_json(config["previous_protocol"]))
    bank = read_json(config["previous_bank"])
    for split, cases in previous.items():
        if [row["case"] for row in bank[split]] != cases:
            raise ValueError(f"Snapshot bank disagrees with the previous {split} protocol")
    new = test_cases(protocol)
    used = {c["start_phase_deg"] for group in previous.values() for c in group}
    if used.intersection(c["start_phase_deg"] for c in new):
        raise ValueError("A new test phase occurs in an earlier split")
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        test = list(pool.map(make_prefix, new))
    write_json(Path("bank.json"), {"train": bank["train"], "validation": bank["validation"], "test": test})
    print(f"Prepared {len(test)} new paired test snapshots.", flush=True)


def rollout(env, policy):
    observation, _ = env.reset(options={"case_index": 0})
    actions = []
    for turn in range(2):
        action = policy(observation, turn)
        observation, _, done, truncated, info = env.step(action)
        if done != bool(turn) or truncated:
            raise RuntimeError("Expected exactly two placement decisions")
        actions.append({key: info[key] for key in ("layer", "offset_y_mm", "descent_shift_s")})
    return {"metrics": info["metrics"], "post_release_slip_mm": info["post_release_slip_mm"], "actions": actions}


def match_clock(records):
    if any(not np.isclose(r["metrics"]["task_finished_s"], 20.92, rtol=0.0, atol=1e-8) for r in records):
        raise RuntimeError("A placement changed the 20.92 s cadence")


def neutral_rollout(snapshot):
    return rollout(ResidualEnv([snapshot]), lambda observation, turn: np.zeros(2))


def await_predecessors(config):
    completed = {}
    for filename in config["statuses"]:
        while True:
            state = read_json(filename)
            stages = state["stages"]
            bad = [name for name, stage in stages.items() if stage["status"] in ("failed", "blocked")]
            if bad:
                raise RuntimeError(f"A prerequisite failed: {filename}, {bad}")
            if all(stage["status"] == "completed" and stage["exit_code"] == 0 for stage in stages.values()):
                completed[filename] = stages
                break
            if not Path(f"/proc/{state['pid']}").exists():
                raise RuntimeError(f"A prerequisite supervisor exited prematurely: {filename}")
            sleep(10)
    write_json(Path("ready.json"), completed)


if __name__ == "__main__":
    config = read_json("config.json")
    {"prepare": prepare, "await": await_predecessors}[config.get("stage", "prepare")](config)
