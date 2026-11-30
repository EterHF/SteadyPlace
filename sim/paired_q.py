"""Fit neutral-relative action values and back up the next-layer policy."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sim.learn_baselines import write_json
from sim.residual_task import CANDIDATES, STATE_SIZE


DISCOUNT = 0.99
MIN_GAIN = 0.15
ENSEMBLE_SIZE = 3
N_ACTIONS = len(CANDIDATES)


def value_network():
    return nn.Sequential(nn.Linear(STATE_SIZE, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                         nn.Linear(64, N_ACTIONS))


def fit_model(observations, returns, seed):
    torch.manual_seed(seed)
    x = torch.as_tensor(observations, dtype=torch.float32)
    target = torch.as_tensor(returns, dtype=torch.float32).clone()
    # The first head is the neutral return. Other heads are paired gains.
    target[:, 1:] -= target[:, :1]
    center = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp(min=0.10)
    x = ((x - center) / scale).clamp(-8, 8)
    net = value_network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.002)
    for _ in range(140):
        for indices in torch.randperm(len(x)).split(64):
            estimator = net(x[indices])
            loss = nn.functional.smooth_l1_loss(estimator, target[indices], beta=0.35)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return {"parameters": net.state_dict(), "center": center, "scale": scale}


def fit_ensemble(observations, values, motion_groups, seed):
    """Resample complete motion conditions, including their friction variants."""
    rng = np.random.default_rng(seed)
    groups = np.unique(motion_groups)
    models = []
    for i in range(ENSEMBLE_SIZE):
        sampled = rng.choice(groups, len(groups), replace=True)
        indices = np.concatenate([np.flatnonzero(motion_groups == group) for group in sampled])
        models.append(fit_model(observations[indices], values[indices], seed + i))
    return models


class Ensemble:
    def __init__(self, weights):
        self.members = []
        for record in weights:
            net = value_network()
            net.load_state_dict(record["parameters"])
            self.members.append((net.eval(), record["center"], record["scale"]))

    def gains(self, observations):
        x = torch.as_tensor(observations, dtype=torch.float32)
        with torch.inference_mode():
            outputs = [
                net(((x - center) / scale).clamp(-8, 8)).numpy()
                for net, center, scale in self.members
            ]
        values = np.stack(outputs)
        values[..., 0] = 0.0
        return values

    def choose(self, observations, *, gated=True, threshold=MIN_GAIN):
        gains = self.gains(observations)
        if not gated:
            return gains.mean(axis=0).argmax(axis=-1)
        conservative = gains.min(axis=0)
        best = conservative.argmax(axis=-1)
        return np.where(conservative.max(axis=-1) >= threshold, best, 0)


def fit(config):
    torch.set_num_threads(1)
    data = json.loads(Path(config["data"]).read_text())
    rows = data["rows"]
    first = np.asarray([r["first_observation"] for r in rows], dtype=np.float32)
    second = np.asarray([r["second_observation"] for r in rows], dtype=np.float32)
    first_reward = np.asarray([r["first_reward"] for r in rows], dtype=np.float32)
    final_reward = np.asarray([r["last_reward"] for r in rows], dtype=np.float32)
    motion = [(r["case"]["period_s"], r["case"]["start_phase_deg"]) for r in rows]
    ids = {key: i for i, key in enumerate(sorted(set(motion)))}
    groups = np.array([ids[key] for key in motion])
    seed = config["seed"]

    def final_models(selected, model_seed):
        return fit_ensemble(second[selected].reshape(-1, STATE_SIZE), final_reward[selected].reshape(-1, N_ACTIONS),
                            np.repeat(groups[selected], N_ACTIONS), model_seed)

    # The continuation values use logged rewards for the next action chosen
    # by an ensemble that never saw that motion condition during fitting.
    leaves = np.empty_like(first_reward)
    folds = np.array_split(np.random.default_rng(seed).permutation(len(ids)), 3)
    for fold, held in enumerate(folds):
        excluded = np.isin(groups, held)
        predictor = Ensemble(final_models(~excluded, seed + 10 * (fold + 1)))
        choices = predictor.choose(second[excluded])
        leaves[excluded] = np.take_along_axis(final_reward[excluded], choices[..., None], axis=-1)[..., 0]

    targets = first_reward + DISCOUNT * leaves
    torch.save({
        "third": fit_ensemble(first, targets, groups, seed),
        "fourth": final_models(np.ones(len(rows), dtype=bool), seed + 41),
    }, "policy.pt")
    write_json(Path("training.json"), {
        "algorithm": "paired_fitted_q", "seed": seed, "members": ENSEMBLE_SIZE,
        "training_cases": len(rows), "simulated_transitions": data["simulated_transitions"],
        "discount": DISCOUNT, "min_gain": MIN_GAIN, "crossfit_folds": len(folds),
    })
    print(f"Fitted both decisions from {len(rows)} cases and {data['simulated_transitions']} transitions.", flush=True)
