import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from sim.calibration import POCKET
from sim.registration import (
    OBS,
    Guidance,
    decision,
    features,
    prior,
    registration,
    transitions,
    witness,
)
from sim.sac import SACLearner


def packet():
    return dict(
        anchor=[[t, POCKET.center[1] + 0.004] for t in (0.1, 0.2, 0.3, 0.5)],
        y=0.007,
        scatter=0.0006,
        age=0.18,
        grip=0.0,
        seen=False,
        height=0.05,
        velocity=0.12,
        acceleration=-0.55,
    )


class WithdrawalTests(unittest.TestCase):
    def test_only_delivered_reference_pixels_change_alignment(self):
        p = packet()
        good = decision(p, "anchor")
        self.assertAlmostEqual(good["target"], 0.003)
        self.assertAlmostEqual(decision(dict(p, seen=True, grip=0.002), "anchor")["target"], 0.005)
        for samples in (
            [],
            p["anchor"][:2],
            [[t, -0.178] for t in (0.5, 0.6, 0.7)],
            [[t, -0.155] for t in (0.1, 0.2, 0.3)],
            [[0.1, -0.169], [0.2, -0.176], [0.3, -0.183]],
        ):
            self.assertEqual(registration(samples), (0.0, False))
        self.assertEqual(registration(p["anchor"] + [[-0.02, 4.0], [1.0, -9.0]]), registration(p["anchor"]))
        self.assertLess(prior(features(p))[0], 0.0)
        self.assertEqual(prior(features(dict(p, y=0.001)))[0], 0.0)
        self.assertEqual(decision(dict(p, anchor=[]), "anchor")["target"], p["y"])

    def test_hidden_plant_labels_and_future_frames_do_not_change_replay(self):
        p = packet()
        history = [
            SimpleNamespace(stamp=2.0 - age, view=SimpleNamespace(pocket_y=y)) for age, y in p["anchor"]
        ]
        vision = SimpleNamespace(
            history=history, held_half=0.025, motion=SimpleNamespace(state=lambda now: (0.0, 0.12, -0.55))
        )
        support = SimpleNamespace(center=[0.0, 0.007, 0.15], scatter=0.0006, stamp=1.82)
        original = witness(vision, support, 2.0, np.zeros(3), False)
        history.append(SimpleNamespace(stamp=2.01, view=SimpleNamespace(pocket_y=4.0)))
        support.center[2] = 0.37
        self.assertEqual(original, witness(vision, support, 2.0, np.zeros(3), False))
        hidden = dict(
            seed=4,
            friction=0.1,
            index=7,
            remaining=0,
            body_id=3,
            real_velocity=0.99,
            real_bias=0.08,
            period=1.0,
            force=8.0,
            actual_contact=True,
            phase=0.34,
        )
        learner = SACLearner(OBS, seed=22, prior=prior, action_dim=1, width=8, capacity=16)
        actor = learner.snapshot()
        for mode in ("anchor", "center", "both", "learned"):
            before = decision(p, mode, actor)
            after = decision(dict(p, **hidden), mode, actor)
            for k in ("observation", "target", "action", "correction"):
                self.assertEqual(before[k], after[k])
        guide = Guidance("learned", actor, 131)
        guide.select(p)
        guide.verify(guide.calls, 131)
        frames = [
            dict(t=t, tray=0.0, tops=[[0.52, 0.18, 0.17]])
            for t in (0.6, 0.7, 0.8, 1.32, 1.42, 1.52, 1.62, 1.72)
        ]
        outcome = dict(
            at_s=1.55,
            open_s=0.0,
            object_height_m=0.05,
            support_z_m=0.12,
            target_xy=[0.0, 0.0],
            frames=frames,
        )

        def reward(o):
            return transitions(guide.calls, [dict(outcome=o)], "visible_empty", 1.7, [])

        batch = reward(outcome)
        altered = deepcopy(outcome)
        altered.update(hidden)
        altered["frames"][-2]["tops"] = []
        self.assertEqual(batch, reward(altered))
        altered["frames"][3]["tops"][0][1] += 0.015
        self.assertNotEqual(batch, reward(altered))
        learner.add(batch * 5)
        self.assertEqual(learner.update(2, 4)["updates"], 2)
