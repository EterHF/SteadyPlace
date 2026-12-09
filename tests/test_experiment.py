"""The default experiment can be reconstructed without weights or local run files."""

import unittest
from collections import Counter

from sim.evaluate import MAIN, comparisons, paired, summarize, tasks
from sim.scenarios import schedule
from supplementary.contact import feedback_targets
from supplementary.review import reversals


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = schedule()

    def test_main_design_and_independent_splits(self):
        self.assertEqual(len(self.plan["single"]), 768)
        self.assertEqual(len(self.plan["train"]), 256)
        self.assertEqual(len(self.plan["alignment"]), 256)
        train_bags = {tuple(sorted(job["items"])) for job in self.plan["single"]}
        test_bags = {tuple(sorted(c["job"]["items"])) for c in self.plan["fresh"]}
        self.assertEqual(len(test_bags), 16)
        self.assertTrue(test_bags.isdisjoint(train_bags))
        groups = list(comparisons("main"))
        counts = Counter()
        for seed in (419, 793, 1259):
            for split, c, method, s, *_ in tasks(self.plan, groups, seed, {}, None, False, False):
                self.assertEqual((split, s), ("fresh", seed))
                self.assertIn(c["profile"], ("positive", "negative", "multiple"))
                counts[method] += 1
        self.assertEqual(counts, {name: 288 for name in MAIN})

    def test_all_has_no_duplicated_comparisons(self):
        groups = list(comparisons("all"))
        keys = [
            (split, c["job"]["key"], c["profile"], name, s)
            for seed in (0, 419, 793, 1259)
            for split, c, name, s, *_ in tasks(self.plan, groups, seed, {}, None, False, True)
        ]
        self.assertEqual(len(keys), 5280)
        self.assertEqual(len(set(keys)), len(keys))

    def test_coverage_and_unmatched_trials(self):
        row = dict(
            split="fresh",
            method="m2",
            seed=419,
            case="a",
            pair="P00",
            profile="multiple",
            six=0,
            off_mm=None,
            slip_mm=None,
            peak_n=None,
            work_s=10.0,
            attempts=0,
            off_count=0,
            slip_count=0,
            peak_count=0,
        )
        other = dict(row, six=1, case="b", pair="P01", off_mm=4.0, off_count=1, attempts=1)
        (summary,) = summarize([row, other])
        self.assertEqual((summary["pct"], summary["off_mm"], summary["off_mm_jobs"]), (50.0, 4.0, 1))
        with self.assertRaises(ValueError):
            list(summarize([row, row]))
        with self.assertRaises(ValueError):
            list(paired([row, other, dict(row, method="m2_both")]))
        (pair,) = paired([row, other, dict(row, method="m2_both", six=1), dict(other, method="m2_both")])
        self.assertEqual(pair["pp"], 50.0)
        self.assertEqual(pair["bags"], 2)

    def test_reversal_review_uses_matched_jobs_only(self):
        a = dict(
            split="test",
            case="a",
            profile="negative",
            seed=419,
            method="single",
            six=1,
            cause="success",
            slip_mm=2.0,
            off_mm=4.0,
            peak_n=3.0,
            critical=2.0,
            peak_to_tray=6.0,
        )
        b = dict(a, method="m2", six=0, cause="transport_instability", slip_mm=1.0)
        (row,) = reversals([a, b, dict(a, case="b"), dict(b, case="b", six=1)])
        self.assertEqual((row["winner"], row["failure"]), ("single", "transport_instability"))
        self.assertEqual(row["m2_slip_mm"], 1.0)

    def test_coupled_control_rejects_stale_and_future_measurements(self):
        packet = dict(
            stamp=1.0,
            coefficients=[0.0, 0.01, 0.0, 0.0],
            pad=False,
            points=[[0.8, 0.0], [0.9, 0.001], [1.0, 0.002]],
        )

        def target(now, p):
            return feedback_targets(0.2, 0.0, 0.2, 0.023, now, p)

        self.assertAlmostEqual(target(1.1, packet)[1], -0.003 * 24.0)
        self.assertEqual(
            target(1.1, packet),
            target(1.1, dict(packet, points=packet["points"] + [[1.2, 8.0]], friction=0.05, layer=7)),
        )
        self.assertEqual(target(0.9, packet)[1], 0.0)
        self.assertEqual(target(1.41, packet)[1], 0.0)
