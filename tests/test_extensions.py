"""Repeat every new decision with different hidden plant metadata."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sim.placement import BlindStop, EndJob, PackageCentering
from sim.registration import BALANCE_OBS, Guidance, decision, transitions, zero_residual
from sim.sac import SACLearner

HIDDEN = dict(index=8, remaining=2, body_id=18, friction=0.8, rail_speed=-2.1,
              true_force=29.0, profile="none", period=9.1, scene_seed=17)


def packet():
    return dict(y=0.002, scatter=0.0006, age=0.14, height=0.044, seen=True, grip=0.001,
                anchor=[], velocity=-0.1, acceleration=1.1,
                balance=dict(base=[-0.025, 0.025], rim=[-0.029, 0.029], envelope=1.3, buried=[]))


class Extensions(unittest.TestCase):
    def test_same_observations_same_commands_and_visual_returns(self):
        for method in ("balance", "active", "guard", "residual", "risk"):
            p = packet()
            a = Guidance(method, exploration=987)
            b = Guidance(method, exploration=987)
            x = a.select(p)
            y = b.select(dict(p, **HIDDEN))
            for k in ("observation", "action", "target", "offset_m", "physics"):
                self.assertEqual(x[k], y[k])
            a.verify(a.calls, 987)
            frames = [dict(t=t, tray=0, tops=[[0.52, 0.18, 0.164]]) for t in
                      (0.6, 0.7, 0.8, 1.32, 1.42, 1.52, 1.62, 1.72)]
            outcome = dict(open_s=0, at_s=1.55, support_z_m=0.12, object_height_m=0.044,
                           target_xy=[0, 0], frames=frames)
            first = transitions(a.calls, [dict(outcome=outcome)], "visible_empty", 1.76, [])
            changed = deepcopy(outcome)
            changed["frames"][-1]["tops"] = []
            changed.update(HIDDEN)
            second = transitions(b.calls, [dict(outcome=changed)], "visible_empty", 1.76, [])
            self.assertEqual(first, second)
            if method in ("residual", "risk"):
                self.assertEqual(len(x["observation"]), BALANCE_OBS)
                self.assertLessEqual(abs(x["offset_m"] - x["physics"]["offset"]), 0.001)
                self.assertGreater(x["physics"]["residual"], 0)
                fallback = decision(dict(p, balance=None), method, rng=np.random.default_rng(3))
                self.assertEqual(fallback["target"], decision(p, "both")["target"])

    def test_risk_loss_and_checkpoint(self):
        learner = SACLearner(BALANCE_OBS, prior=zero_residual, seed=2, action_dim=1,
                             expectile=0.25, capacity=16)
        e = learner.torch.tensor([1.0])
        self.assertEqual(learner.critic_error(e).item(), 3 * learner.critic_error(-e).item())
        x = decision(packet(), "risk", rng=np.random.default_rng(7))
        learner.add([dict(observation=x["observation"], action=x["action"], done=True,
                          next_observation=None, reward=-0.5)] * 4)
        learner.update(2, 4)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "checkpoint.pt"
            learner.save(path)
            next_run = SACLearner.load(path, prior=zero_residual)
            self.assertEqual(next_run.expectile, 0.25)
            self.assertEqual(next_run.update(1, 4), learner.update(1, 4))

    def test_limited_reobservation_and_expiry(self):
        def replay(hidden, empty):
            moves = []
            v = SimpleNamespace(**hidden)
            v.feeder = lambda t: ("empty" if empty and t >= 2.2 else "unknown", None)
            v.surface = lambda *a, **k: None
            p = SimpleNamespace(now=2.0, vision=v)

            def move(stage, target, duration, **options):
                moves.append((stage, target.tolist(), duration))
                p.now += duration

            p.move = move
            planner = PackageCentering(p)
            with self.assertRaises(BlindStop):
                planner.inspect_feeder()
            self.assertEqual(moves, [])
            planner.active_view = True
            with self.assertRaises(EndJob if empty else BlindStop):
                planner.inspect_feeder()
            self.assertEqual(len(moves), 2 if empty else 3)
            stale = SimpleNamespace(stamp=1.5)
            face = planner.inspect_support(stale, np.array([0.52, 0.18, 0.32]))
            with self.assertRaisesRegex(BlindStop, "expired"):
                planner.alignment(v, face, p.now, np.zeros(3), False)
            return moves

        for empty in (True, False):
            self.assertEqual(replay({}, empty), replay(HIDDEN, empty))


class Diagnostics(unittest.TestCase):
    def test_transport_denominators_and_paired_effects(self):
        from supplementary.effects import effects, transport_summary

        def group(i, valid):
            def branch(ok):
                return dict(valid=valid, six=ok and valid, peak_acc_m_s2=2., rms_acc_m_s2=1.)
            return dict(split="transport", pair=str(i), case=str(i), seed=1, profile="multiple",
                        method="m2_both", transport={"slow": branch(True), "nominal": branch(False)})

        rows = [group(i, i != 2) for i in range(3)]
        result = list(transport_summary(rows))
        self.assertEqual((result[1]["jobs"], result[1]["eligible"], result[1]["recovered"]), (3, 2, 2))
        (delta,) = list(effects(rows))
        self.assertEqual((delta["pp"], delta["pairs"]), (100., 2))

    def test_no_pseudoreplication_of_rules(self):
        from supplementary.effects import effects

        rows = [dict(split="height", method=m, profile="height_4", pair=str(p), case=str(p),
                     seed=s, six=r)
                for p in range(2)
                for m, s, r in [("m2_both", 419, 0), ("m2_both", 793, 1), ("coupled", 0, 1)]]
        (contrast,) = list(effects(rows))
        self.assertEqual((contrast["pairs"], contrast["pp"]), (2, 50.))
