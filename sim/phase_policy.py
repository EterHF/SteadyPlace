"""Offline counterfactual action search for the fastest tray regime, with causal fourth-layer refinement."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from sim.learn_baselines import snapshot_placement, write_json
from sim.placement_study import read_json
from sim.residual_task import ResidualEnv, make_prefix
from sim.tolerance_learning import noise_radius


THIRD = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
                  (-.8, -.7), (.8, -.7), (-.8, .7), (.8, .7)], dtype=float)
FOURTH = np.array([(0, 0), (-.875, 0), (.875, 0), (0, -.82), (0, .82),
                   (-.68, -.64), (.68, -.64), (-.68, .64), (.68, .64)], dtype=float)


def support_features(observation):
    blocks = observation[12:].reshape(4, 10)[:3]
    # Observed lateral positions in mm, in the tray frame and between neighboring layers.
    return np.r_[blocks[0, 1], np.diff(blocks[:, 1])] * 50.


def branch_rewards(item, *, radius):
    idx, condition = item
    state = make_prefix(condition)
    env = ResidualEnv([state])
    o3, _ = env.reset(options={"case_index": 0})
    scores, supports = [], []
    # Two balanced, opposed error corners per training condition; held-out evaluation uses all four.
    probe = radius * ([-1, 1] if idx % 2 else [1, 1])
    for third in THIRD:
        env.restore(state)
        o4, _, _, _, _ = env.step(third)
        supports.append(support_features(o4).tolist())
        fourth_state = snapshot_placement(env.run, env.placement, env.layers)
        branch = []
        for choice in FOURTH:
            rewards = []
            for error in (-probe, probe):
                env.restore(fourth_state)
                _, _, done, _, info = env.step(choice + error)
                if not done:
                    raise ValueError("Incomplete physical continuation")
                post = info["metrics"]["post_release_cycle"]
                # Bounded continuous tiebreak: terminal success dominates partial support and slip.
                rewards.append(float(info["success"]) + .055*post["fraction_all_layers_supported"]
                               - .025*min(1., info["post_release_slip_mm"]/25.))
            branch.append(float(np.mean(rewards)))
        scores.append(branch)
    return {"period": condition["period_s"], "phase_at_third": float(np.arctan2(o3[0], o3[1])),
            "case": condition, "supports": supports, "scores": scores}


def collect(config):
    spec = read_json(config["protocol"])
    from sim.stack_target90 import case
    n = config["phase_bins"]
    rng = np.random.default_rng(config["seed"])
    cases = []
    for i, p in enumerate(config["periods"]):
        for j in range(n):
            deg = (j + rng.uniform(.18, .82)) * 360/n
            mu = [.218, .238] if (i+j) % 2 else [.222, .242]
            cases.append(case(p, float(deg), mu))
    radius = noise_radius(spec["execution_error"])
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        rows = []
        for row in pool.map(partial(branch_rewards, radius=radius), enumerate(cases)):
            rows.append(row)
            write_json(Path("progress.json"), {"finished": len(rows), "total": len(cases)})
    write_json(Path("library.json"), {"third": THIRD.tolist(), "fourth": FOURTH.tolist(), "rows": rows,
               "physics_decisions": len(rows) * len(THIRD) * (1 + 2*len(FOURTH))})


class PhasePolicy:
    def __init__(self, data, tuning, fallback):
        rows = data["rows"]
        self.tuning, self.fallback = tuning, fallback
        self.third, self.fourth = np.array(data["third"]), np.array(data["fourth"])
        self.period = np.array([r["period"] for r in rows])
        self.phase = np.array([r["phase_at_third"] for r in rows])
        self.supports = np.array([r["supports"] for r in rows])
        self.scores = np.array([r["scores"] for r in rows])
        self.penalty = .004 * (np.abs(self.third).sum(1)[:, None] + np.abs(self.fourth).sum(1)[None, :])
        self.index = None

    def __call__(self, obs, turn):
        if turn == 0:
            self.index = None
            period = 1.44 + .1*float(obs[2])
            if period <= self.tuning["fast_cutoff"]:
                phase = np.arctan2(obs[0], obs[1])
                phase_delta = phase - self.phase + 2*np.pi*self.tuning["lead_s"]*(1/period - 1/self.period)
                log_weights = ((np.cos(phase_delta) - 1.) / np.radians(self.tuning["width_deg"])**2
                               - .5*((period-self.period)/self.tuning["speed_width_s"])**2)
                self.weights = np.exp(log_weights - log_weights.max())
                score = np.average(self.scores, axis=0, weights=self.weights) - self.penalty
                third, _ = np.unravel_index(np.argmax(score), score.shape)
                if score.max() >= self.tuning.get("min_score", 0):
                    self.index = int(third)
                    return self.third[self.index]
        elif self.index is not None:
            weights = self.weights
            width = self.tuning.get("support_mm")
            if width:
                diff = (self.supports[:, self.index] - support_features(obs)) / width
                log_weights = np.log(np.maximum(weights, 1.e-100)) - .5*(diff**2).sum(axis=1)
                weights = np.exp(log_weights - log_weights.max())
            score = np.average(self.scores[:, self.index], axis=0, weights=weights) - self.penalty[self.index]
            return self.fourth[score.argmax()]
        return self.fallback(obs, turn)


def main():
    collect(read_json("config.json"))
