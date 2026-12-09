"""Self-supervised residual of a 50-ms local inertial forecast. Fit once on warmup sensors."""

from dataclasses import dataclass

import numpy as np

from sim.policy import STEP, physical_features


def inertial(p):
    return np.array(
        [
            p["offset"] + STEP * (p["vy"] - p["tray_velocity"]) - 0.5 * STEP**2 * p["tray_acceleration"],
            p["gap"] + STEP * p["vz"],
        ]
    )


def pairs(records):
    for record in records:
        steps = record["steps"]
        for before, after in zip(steps, steps[1:]):
            p, q = before["packet"], after["packet"]
            if abs(q["elapsed"] - p["elapsed"] - STEP) > 1.0e-8:
                raise ValueError("Misaligned camera/encoder transition")
            next_position = np.array([q["offset"], q["gap"]])
            yield (physical_features(p, "m3"), before["action"], next_position - inertial(p))


@dataclass
class Forecast:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def predict(self, obs, action):
        # The decision uses a held-action forecast, never the yet-unknown next action.
        inputs = np.r_[obs[:-3], action].astype(np.float32)
        return 0.003 * (self.w2 @ np.tanh(self.w1 @ inputs + self.b1) + self.b2)

    @classmethod
    def fit(cls, episodes, seed):
        import torch
        from torch import nn

        examples = [example for records in episodes for example in pairs(records)]
        if len(examples) < 64:
            raise ValueError("Insufficient adjacent warmup encoder observations")
        x = torch.tensor(np.array([np.r_[o[:-3], a] for o, a, _ in examples]), dtype=torch.float32)
        y = torch.tensor(np.array([r / 0.003 for _, _, r in examples]), dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.Tanh(), nn.Linear(48, 2))
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
            for _ in range(200):
                loss = nn.functional.smooth_l1_loss(model(x), y, beta=0.2)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite residual model")
        return cls(*(param.detach().numpy().copy() for param in model.parameters()))
