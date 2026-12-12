"""Off-policy SAC in final normalized action coordinates, with an analytic action prior.

The actor adds its learned mean to atanh(prior) before sampling and squashing.
The critics, replay and entropy all use the resulting absolute
action vector. Workers reading a NumPy actor file never import PyTorch.
"""

import math
import os
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np

ACTION_DIM = 3
LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.0
FORMAT = 1


def _vector(value, width, name):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (width,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite vector of length {width}")
    return array


def _prior(value, width=ACTION_DIM):
    array = _vector(value, width, "analytic action")
    if np.any(np.abs(array) >= 1.0):
        raise ValueError("The analytic action must be strictly inside (-1, 1) for atanh")
    return array


def _atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".save-", delete=False) as file:
        temporary = Path(file.name)
        try:
            writer(file)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ActorSnapshot:
    """Read-only CPU policy for rollout workers; pass a separate RNG for exploration."""

    def __init__(self, weights, biases):
        self.weights = tuple(np.asarray(w, dtype=np.float32) for w in weights)
        self.biases = tuple(np.asarray(b, dtype=np.float32) for b in biases)
        if len(self.weights) != 3 or len(self.biases) != 3:
            raise ValueError("Expected two hidden layers and an action head")
        previous = None
        for w, b in zip(self.weights, self.biases):
            if (
                w.ndim != 2
                or b.shape != (w.shape[0],)
                or (previous is not None and w.shape[1] != previous)
                or not np.isfinite(w).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError("Invalid actor parameters")
            previous = w.shape[0]
        if previous not in (2, 6, 12):
            raise ValueError("Expected a one-, three- or six-action Gaussian head")
        self.action_dim = previous // 2
        self.obs_dim = self.weights[0].shape[1]

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) != FORMAT:
                raise ValueError("Unrecognized actor snapshot format")
            return cls([data[f"w{i}"] for i in range(3)], [data[f"b{i}"] for i in range(3)])

    def save(self, path):
        data = {"format": np.asarray(FORMAT)}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            data[f"w{i}"], data[f"b{i}"] = w, b
        _atomic_write(path, lambda f: np.savez(f, **data))

    def act(self, observation, prior, rng=None):
        h = _vector(observation, self.obs_dim, "observation")
        for i in (0, 1):
            h = np.maximum(self.weights[i] @ h + self.biases[i], 0.0)
        raw = self.weights[2] @ h + self.biases[2]
        delta, log_std = np.split(raw, 2)
        unsquashed = np.arctanh(_prior(prior, self.action_dim)) + delta
        if rng is not None:
            noise = rng.standard_normal(self.action_dim).astype(np.float32)
            unsquashed += np.exp(np.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)) * noise
        return np.tanh(unsquashed)


class SACLearner:
    """CPU learner; a single instance owns the replay and all training RNG streams."""

    def __init__(
        self,
        obs_dim,
        *,
        seed,
        prior,
        width=64,
        capacity=100000,
        learning_rate=3.0e-4,
        gamma=0.99,
        tau=0.005,
        initial_alpha=0.10,
        action_dim=ACTION_DIM,
        expectile=0.5,
    ):
        import torch
        from torch import nn

        if (
            action_dim not in (1, 3, 6)
            or obs_dim < 1
            or width < 1
            or capacity < 1
            or learning_rate <= 0.0
            or not 0.0 <= gamma <= 1.0
            or not 0.0 < tau <= 1.0
            or initial_alpha <= 0.0
            or not 0.0 < expectile < 1.0
        ):
            raise ValueError("Invalid SAC configuration")
        self.action_dim = action_dim
        self.config = dict(
            obs_dim=int(obs_dim),
            action_dim=action_dim,
            seed=int(seed),
            width=int(width),
            capacity=int(capacity),
            learning_rate=float(learning_rate),
            gamma=float(gamma),
            tau=float(tau),
            initial_alpha=float(initial_alpha),
            expectile=float(expectile),
        )
        self.expectile = expectile
        self.torch, self.prior = torch, prior
        self.obs_dim, self.capacity = obs_dim, capacity
        self.gamma, self.tau = gamma, tau
        self.target_entropy = -float(self.action_dim)
        # Small dense layers are faster with a single CPU thread. Actor workers only use NumPy.
        torch.set_num_threads(1)
        self.sample_rng = np.random.default_rng(np.random.SeedSequence([seed, 51]))
        self.noise_rng = torch.Generator(device="cpu").manual_seed(
            int(np.random.SeedSequence([seed, 52]).generate_state(1, dtype=np.uint64)[0])
        )

        def mlp(input_width, output_width):
            return nn.Sequential(
                nn.Linear(input_width, width),
                nn.ReLU(),
                nn.Linear(width, width),
                nn.ReLU(),
                nn.Linear(width, output_width),
            )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor = mlp(obs_dim, 2 * self.action_dim)
            nn.init.zeros_(self.actor[-1].weight)
            nn.init.zeros_(self.actor[-1].bias)
            with torch.no_grad():
                self.actor[-1].bias[self.action_dim :] = -1.0
            self.critics = nn.ModuleList([mlp(obs_dim + self.action_dim, 1) for _ in range(2)])
        self.target_critics = deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=learning_rate)
        self.log_alpha = torch.tensor(math.log(initial_alpha), dtype=torch.float32, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=learning_rate)

        widths = dict(
            observation=obs_dim,
            prior=self.action_dim,
            action=self.action_dim,
            reward=1,
            next_observation=obs_dim,
            next_prior=self.action_dim,
            done=1,
        )
        self.replay = {k: np.empty((capacity, w), dtype=np.float32) for k, w in widths.items()}
        self.replay_size, self.transitions_seen, self.updates = 0, 0, 0

    def __len__(self):
        return self.replay_size

    def add(self, transitions):
        """Insert transitions from real sequential placements; store the applied normalized action."""
        entries = []
        for row in transitions:
            obs = _vector(row["observation"], self.obs_dim, "observation")
            done = row["done"]
            reward = float(row["reward"])
            action = _vector(row["action"], self.action_dim, "action")
            if done not in (True, False) or not np.isfinite(reward) or np.any(np.abs(action) > 1.0):
                raise ValueError("Invalid replay transition")
            next_obs = row["next_observation"]
            if next_obs is None and done:
                next_obs = np.zeros(self.obs_dim, dtype=np.float32)
            next_obs = _vector(next_obs, self.obs_dim, "next_observation")
            next_prior = (
                np.zeros(self.action_dim, dtype=np.float32)
                if done
                else _prior(self.prior(next_obs), self.action_dim)
            )
            entries.append(
                dict(
                    observation=obs,
                    prior=_prior(self.prior(obs), self.action_dim),
                    action=action,
                    reward=reward,
                    next_observation=next_obs,
                    next_prior=next_prior,
                    done=float(done),
                )
            )
        # Validate the whole batch before modifying a resumable replay buffer.
        for row in entries:
            slot = self.transitions_seen % self.capacity
            for key, value in row.items():
                self.replay[key][slot] = value
            self.transitions_seen += 1
        self.replay_size = min(self.capacity, self.transitions_seen)
        return len(entries)

    def _policy(self, obs, base, noise=None):
        torch = self.torch
        mean, log_std = self.actor(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        if noise is None:
            noise = torch.randn(mean.shape, generator=self.noise_rng, dtype=mean.dtype)
        z = torch.atanh(base) + mean + log_std.exp() * noise
        # log(1 - tanh(z)^2), stable even in the tails of the squashed Gaussian.
        log_jac = 2.0 * (math.log(2.0) - z - torch.nn.functional.softplus(-2.0 * z))
        log_prob = (-0.5 * (noise.square() + math.log(2.0 * math.pi)) - log_std - log_jac).sum(
            -1, keepdim=True
        )
        return z.tanh(), log_prob

    def critic_error(self, error):
        # error = prediction - target. A lower expectile penalizes overestimation.
        if self.expectile == 0.5:
            return error.square().mean()
        weight = self.torch.where(error > 0, 1.0 - self.expectile, self.expectile)
        return (2.0 * weight * error.square()).mean()

    def _step(self, batch_size):
        torch = self.torch
        indices = self.sample_rng.integers(self.replay_size, size=batch_size)
        batch = {k: torch.from_numpy(a[indices]) for k, a in self.replay.items()}
        obs, action = batch["observation"], batch["action"]
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            next_action, next_logp = self._policy(batch["next_observation"], batch["next_prior"])
            x = torch.cat((batch["next_observation"], next_action), dim=1)
            next_q = torch.minimum(self.target_critics[0](x), self.target_critics[1](x))
            target = batch["reward"] + (1.0 - batch["done"]) * self.gamma * (next_q - alpha * next_logp)

        x = torch.cat((obs, action), dim=1)
        q1, q2 = (critic(x) for critic in self.critics)
        critic_loss = 0.5 * (self.critic_error(q1 - target) + self.critic_error(q2 - target))
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critics.requires_grad_(False)
        sampled_action, logp = self._policy(obs, batch["prior"])
        x = torch.cat((obs, sampled_action), dim=1)
        sampled_q = torch.minimum(self.critics[0](x), self.critics[1](x))
        actor_loss = (alpha * logp - sampled_q).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critics.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            for target_param, param in zip(self.target_critics.parameters(), self.critics.parameters()):
                target_param.lerp_(param, self.tau)
        self.updates += 1
        return (critic_loss.item(), actor_loss.item(), alpha_loss.item(), -logp.detach().mean().item())

    def update(self, n_updates, batch_size=64):
        if n_updates < 0 or batch_size < 1 or (n_updates and not self.replay_size):
            raise ValueError("SAC needs replay samples, a positive batch, and nonnegative updates")
        total = np.zeros(4, dtype=np.float64)
        for _ in range(n_updates):
            total += self._step(batch_size)
        if not np.isfinite(total).all() or not self.torch.isfinite(self.log_alpha).item():
            raise FloatingPointError("Non-finite SAC loss or temperature")
        diagnostics = dict(
            updates=self.updates,
            batch_updates=n_updates,
            replay_size=self.replay_size,
            transitions_seen=self.transitions_seen,
            alpha=self.log_alpha.detach().exp().item(),
        )
        if n_updates:
            keys = ("critic_loss", "actor_loss", "alpha_loss", "entropy")
            diagnostics.update(zip(keys, (total / n_updates).tolist()))
        return diagnostics

    def snapshot(self):
        layers = (self.actor[0], self.actor[2], self.actor[4])
        return ActorSnapshot(
            [layer.weight.detach().numpy().copy() for layer in layers],
            [layer.bias.detach().numpy().copy() for layer in layers],
        )

    def export_actor(self, path):
        self.snapshot().save(path)

    def save(self, path):
        state = dict(
            format=FORMAT,
            config=self.config,
            actor=self.actor.state_dict(),
            critics=self.critics.state_dict(),
            target_critics=self.target_critics.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(),
            critic_optimizer=self.critic_optimizer.state_dict(),
            alpha_optimizer=self.alpha_optimizer.state_dict(),
            log_alpha=self.log_alpha.detach(),
            updates=self.updates,
            transitions_seen=self.transitions_seen,
            sample_rng=self.sample_rng.bit_generator.state,
            noise_rng=self.noise_rng.get_state(),
            replay={k: self.torch.from_numpy(v[: self.replay_size]) for k, v in self.replay.items()},
        )
        _atomic_write(path, lambda f: self.torch.save(state, f))

    @classmethod
    def load(cls, path, *, prior):
        import torch

        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["format"] != FORMAT:
            raise ValueError("Unrecognized SAC checkpoint format")
        learner = cls(**state["config"], prior=prior)
        for name in (
            "actor",
            "critics",
            "target_critics",
            "actor_optimizer",
            "critic_optimizer",
            "alpha_optimizer",
        ):
            getattr(learner, name).load_state_dict(state[name])
        with torch.no_grad():
            learner.log_alpha.copy_(state["log_alpha"])
        learner.updates, learner.transitions_seen = state["updates"], state["transitions_seen"]
        learner.replay_size = min(learner.transitions_seen, learner.capacity)
        for k, array in learner.replay.items():
            stored = state["replay"][k].numpy()
            if stored.shape != array[: learner.replay_size].shape:
                raise ValueError("Inconsistent SAC replay shape")
            array[: learner.replay_size] = stored
        learner.sample_rng.bit_generator.state = state["sample_rng"]
        learner.noise_rng.set_state(state["noise_rng"])
        return learner
