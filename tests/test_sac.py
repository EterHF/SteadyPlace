"""Distribution, Bellman mask, target updates, and resumability of the contact SAC."""

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim.sac import ACTION_DIM, LOG_STD_MAX, LOG_STD_MIN, ActorSnapshot, SACLearner


def analytic(obs):
    return 0.7 * np.tanh(np.asarray(obs[:3], dtype=np.float32))


def samples(n=48):
    rng = np.random.default_rng(5935)
    rows = []
    for i in range(n):
        obs = rng.normal(size=5).astype(np.float32)
        action = rng.uniform(-1, 1, 3).astype(np.float32)
        next_obs = obs.copy()
        next_obs[:3] += 0.2 * action
        rows.append(
            dict(
                observation=obs,
                action=action,
                reward=-float(np.linalg.norm(action - analytic(obs))),
                next_observation=next_obs,
                done=(i % 4 == 3),
            )
        )
    return rows


class SACTests(unittest.TestCase):
    def test_snapshot_uses_only_numpy_and_matches_squashed_density(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from sim.sac import ActorSnapshot; assert 'torch' not in sys.modules",
            ],
            check=True,
        )
        learner = SACLearner(5, seed=7657, prior=analytic, width=16, capacity=64)
        torch = learner.torch
        obs = samples(1)[0]["observation"]
        base = analytic(obs)
        np.testing.assert_allclose(learner.snapshot().act(obs, base), base, atol=1.0e-7)
        learner.add(samples())
        learner.update(3, batch_size=18)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.npz"
            learner.export_actor(path)
            snapshot = ActorSnapshot.load(path)
        rng = np.random.default_rng(2837)
        noise = np.random.default_rng(2837).standard_normal(ACTION_DIM).astype(np.float32)
        observation = torch.tensor(obs[None])
        with torch.no_grad():
            action, logp = learner._policy(observation, torch.tensor(base[None]), torch.tensor(noise[None]))
            mean, logstd = learner.actor(observation).numpy()[0].reshape(2, ACTION_DIM)
            logstd = np.clip(logstd, LOG_STD_MIN, LOG_STD_MAX)
            deterministic, _ = learner._policy(
                observation, torch.tensor(base[None]), torch.zeros((1, ACTION_DIM))
            )
        got = snapshot.act(obs, base, rng=rng)
        np.testing.assert_allclose(got, action.numpy()[0], atol=2.0e-7)
        np.testing.assert_allclose(snapshot.act(obs, base), deterministic.numpy()[0], atol=2.0e-7)
        log_density = -0.5 * (noise**2 + math.log(2.0 * math.pi)) - logstd - np.log1p(-(got**2))
        self.assertAlmostEqual(float(logp.item()), float(log_density.sum()), places=5)
        unshifted = np.tanh(mean + np.exp(logstd) * noise)
        self.assertFalse(np.allclose(got, unshifted))

    def test_twin_critics_target_updates_and_terminal_mask(self):
        rows = samples(12)
        # Treat each as terminal. The next sensor observation then cannot affect the update.
        a = [dict(r, done=True) for r in rows]
        b = [dict(r, done=True, next_observation=r["next_observation"] + 4.0) for r in rows]
        c = [dict(r, done=False) for r in rows]
        learners = []
        for replay in (a, b, c):
            learner = SACLearner(5, seed=215, prior=analytic, width=12, capacity=16, tau=0.1)
            first_before = learner.critics[0][0].weight.detach().clone()
            second_before = learner.critics[1][0].weight.detach().clone()
            self.assertFalse(learner.torch.equal(first_before, second_before))
            learner.add(replay)
            info = learner.update(1, batch_size=16)
            self.assertTrue(np.isfinite(list(info.values())).all())
            first_after = learner.critics[0][0].weight.detach()
            self.assertFalse(learner.torch.equal(first_before, first_after))
            learner.torch.testing.assert_close(
                learner.target_critics[0][0].weight, first_before.lerp(first_after, 0.1), rtol=0, atol=0
            )
            self.assertNotEqual(learner.log_alpha.detach().exp().item(), np.float32(0.10))
            learners.append(learner)
        torch = learners[0].torch
        for x, y in zip(learners[0].critics.parameters(), learners[1].critics.parameters()):
            self.assertTrue(torch.equal(x, y))
        self.assertTrue(
            any(
                not torch.equal(x, y)
                for x, y in zip(learners[0].critics.parameters(), learners[2].critics.parameters())
            )
        )

    def test_checkpoint_resumes_replay_rng_and_optimizers_exactly(self):
        learner = SACLearner(5, seed=6, prior=analytic, width=12, capacity=20)
        rows = samples()
        learner.add(rows[:33])
        learner.update(3, batch_size=8)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "checkpoint.pt"
            learner.save(file)
            resumed = SACLearner.load(file, prior=analytic)
        for src in (learner, resumed):
            src.add(rows[33:])
            self.assertEqual(len(src), 20)
            self.assertEqual(src.transitions_seen, len(rows))
        self.assertEqual(learner.update(5, batch_size=8), resumed.update(5, batch_size=8))
        for net in ("actor", "critics", "target_critics"):
            for x, y in zip(getattr(learner, net).parameters(), getattr(resumed, net).parameters()):
                self.assertTrue(learner.torch.equal(x, y))

    def test_rejects_nonfinite_and_executed_action_outside_bounds(self):
        learner = SACLearner(5, seed=7, prior=analytic, width=12, capacity=20)
        row = samples(1)[0]
        with self.assertRaises(ValueError):
            learner.add([row, dict(row, action=[1.2, 0.0, 0.0])])
        with self.assertRaises(ValueError):
            learner.add([dict(row, reward=np.nan)])
        self.assertEqual(len(learner), 0)


if __name__ == "__main__":
    unittest.main()
