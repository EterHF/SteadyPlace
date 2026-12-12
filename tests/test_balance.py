import json
import unittest
from itertools import product
from types import SimpleNamespace

import numpy as np

from sim.balance import BalanceMemory, _upper_mean, acceleration_envelope, plan


def face(y, z, t, bare=False):
    return SimpleNamespace(center=np.array([0.0, y, z]), scatter=0.0005, stamp=t, on_tray=bare)


def packet(y=0.0):
    return dict(
        y=y, height=0.055, grip=0.0, seen=True, age=0.15, scatter=0.0005,
        balance=dict(base=[-0.022, 0.022], rim=[-0.03, 0.03], envelope=1.3, buried=[]),
    )


def part(y, below=0.0):
    return dict(
        y=y, below=below, base=[-0.020, 0.020], rim=[-0.030, 0.030],
        scatter=0.0005, below_scatter=0.0005, age=6.6, height=0.055,
    )


class BalanceTests(unittest.TestCase):
    def test_extremal_mass_loads_match_exhaustive_search(self):
        values = np.random.default_rng(7).normal(size=(6, 14))
        exact = np.max(
            [np.average(values, axis=0, weights=w) for w in product((40, 160), repeat=6)], axis=0
        )
        np.testing.assert_allclose(_upper_mean(values), exact)

    def test_acceleration_uses_exposures_and_expires(self):
        # Constant acceleration with missed images, unequal time steps and a future outlier.
        past = [(t, 0.6 * t**2 - 0.2 * t) for t in (0.0, 0.1, 0.3, 0.4, 0.5, 0.7, 0.8)]
        self.assertAlmostEqual(acceleration_envelope(past + [(1.0, 20)], 0.9), 1.3)
        self.assertIsNone(acceleration_envelope(past, 1.21))
        self.assertIsNone(acceleration_envelope(past[:3], 0.9))
        self.assertIsNone(acceleration_envelope(past + [(1.3, 0.2)], 1.4))

    def test_observed_geometry_requires_matching_new_face(self):
        def replay(hidden):
            memory = BalanceMemory()
            snap = []
            for t, support in (
                (4, face(0, 0.12, 3.85, True)),
                (11, face(0.003, 0.175, 10.85)),
                (18, face(0.007, 0.230, 17.85)),
                (25, face(0.003, 0.165, 24.85)),
            ):
                samples = [(t + d, 0.6 * d**2) for d in np.arange(-1, -0.05, 0.1)]
                samples.append((t + 1, hidden["speed"]))
                vision = SimpleNamespace(
                    held_half=0.0275, motion=SimpleNamespace(history=samples),
                    **hidden,
                )
                edges = [-0.022, 0.022]
                obs = memory.observe(vision, t, support, edges, edges)
                p = dict(packet(support.center[1]), balance=obs)
                decision = plan(p, 0.0)
                self.assertEqual(plan(json.loads(json.dumps(p)), 0.0), decision)
                self.assertEqual(plan(dict(p, **hidden), 0.0), decision)
                snap.append((obs, decision))
            return snap

        a = replay(dict(speed=9, index=1, phase=4, friction=0.3, seed=78, remaining=2, object_id=8))
        b = replay(dict(speed=-8, index=3, phase=2, friction=0.2, seed=11, remaining=1, object_id=4))
        self.assertEqual(a, b)
        self.assertEqual([d["support_count"] for _, d in a], [1, 2, 3, 1])

    def test_leaning_stack_corrects_inward_and_limits_residual(self):
        for sign in (-1, 1):
            p = packet(sign * 0.008)
            prior = -sign * 0.001
            local = plan(p, prior)
            self.assertAlmostEqual(local["offset"], prior)
            self.assertGreater(local["residual"], 0)
            p["balance"]["buried"] = [part(0.0), part(p["y"])]
            tower = plan(p, prior)
            self.assertLess(sign * tower["offset"], sign * prior)
            self.assertLess(tower["margin"], local["margin"])
            self.assertEqual(tower["residual"], 0.0)
            p["balance"]["envelope"] *= 1.5
            self.assertLess(plan(p, prior)["margin"], tower["margin"])
            self.assertLessEqual(abs(tower["offset"]), 0.003)

    def test_single_contact_matches_cop_formula_and_misses_are_not_edges(self):
        p = packet()
        single = plan(p, 0.0)
        # 22 mm base half-width, center and edge uncertainty, then inertial shift.
        expected = 0.022 - 0.0005 - 0.0005 - 0.002 - 1.3 * 0.7 * 0.055 / 9.81
        self.assertAlmostEqual(single["margin"], expected)
        p["balance"]["buried"] = [dict(part(0.0), base=None)]
        self.assertEqual(single["support_count"], plan(p, 0.0)["support_count"])
        self.assertAlmostEqual(single["margin"], plan(p, 0.0)["margin"])

    def test_missing_geometry_and_clipped_commands(self):
        for field in ("rim", "base", "envelope"):
            p = packet()
            p["balance"][field] = None
            result = plan(p, -0.001)
            self.assertEqual(result["offset"], -0.001)
            self.assertIsNone(result["margin"])
            self.assertEqual(result["residual"], 0.0)
        p = packet(0.016)
        self.assertEqual(plan(p, 0.0, -0.008)["residual"], 0.0)
        self.assertEqual(plan(dict(p, age=0.45), -0.001)["offset"], -0.001)
        good = plan(p, 0.0)
        uncertain = plan(dict(p, seen=False, scatter=0.003), 0.0)
        self.assertLess(uncertain["confidence"], good["confidence"])
        self.assertLess(uncertain["residual"], good["residual"])
