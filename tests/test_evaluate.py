import csv
from collections import defaultdict
import unittest

from sim.evaluate import CONTACT, POLICIES, REFERENCE, cases, identity, score, verify


class EvaluationTests(unittest.TestCase):
    def test_reference_rows_are_unique_and_paired_across_methods(self):
        fixtures = {suite: {job["key"] for job in cases(suite)} for suite in ("contact", "policy")}
        self.assertEqual((len(fixtures["contact"]), len(fixtures["policy"])), (88, 32))
        groups = defaultdict(list)
        with REFERENCE.open(newline="") as f:
            for row in csv.DictReader(f):
                groups[row["suite"], row["delay_ms"], row["method"]].append(row["case"])
        for (suite, _, _), group in groups.items():
            self.assertEqual(len(group), len(set(group)))
            self.assertEqual(set(group), fixtures[suite])
        for suite, methods in (("contact", CONTACT), ("policy", POLICIES)):
            self.assertEqual({m for s, d, m in groups if s == suite and d == "100"}, set(methods))

    def test_early_stops_and_unobserved_events_remain_distinct_from_zero(self):
        partial = dict(job={"key": "one"}, delay_ms=100, mode="normal",
                       robot=dict(six=False, complete=False, cause="support_unobservable",
                                  peak_n=1.23, work_s=11.1, cycles=[]),
                       release_scores=[dict(first_peak_n=1.23, early_slip_mm=None)])
        row = score("contact", partial)
        self.assertEqual(row["six"], 0)
        self.assertIsNone(row["slip_020_mm"])
        self.assertIsNone(row["slip_3cycle_mm"])
        reference = {identity(row): {k: "" if v is None else str(v) for k, v in row.items()}}
        verify([row], reference)
        with self.assertRaisesRegex(ValueError, "slip_020_mm"):
            verify([{**row, "slip_020_mm": 0.}], reference)
        with self.assertRaisesRegex(ValueError, "cause"):
            verify([{**row, "cause": "success"}], reference)
