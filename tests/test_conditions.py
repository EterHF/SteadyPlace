import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from sim.calibration import OPEN_S, RETRACT_S, SETTLE_S
from sim.placement import TOUCH_BUDGET
from sim.policy import FREE_S, WINDOW
from sim.policy import OPEN_S as FEEDBACK_OPEN_S
from sim.rollout import Station, waveform
from sim.scenarios import schedule
from supplementary.conditions import (
    FORCE_N,
    HEIGHTS,
    PULSE_S,
    PULSE_START,
    height_cases,
    nominal_visible,
    timing_cases,
    vision_cases,
)


class ConditionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fresh = schedule()["fresh"]
        cls.quiet = {c["job"]["key"]: c for c in cls.fresh if c["profile"] == "quiet"}

    def test_nested_pairs_keep_the_original_four_and_include_clipped_cases(self):
        cases = height_cases(self.fresh)
        self.assertEqual(len(cases), 32 * len(HEIGHTS))
        for c in self.fresh:
            if c["profile"] == "multiple":
                self.assertIn(dict(c, profile="height_4"), cases)
        for n in HEIGHTS:
            jobs = [c["job"] for c in cases if c["profile"] == f"height_{n}"]
            self.assertEqual(len({j["key"] for j in jobs}), 32)
            self.assertEqual(sum(map(nominal_visible, jobs)), 28 if n == 6 else 32)
            for left, right in zip(jobs[::2], jobs[1::2]):
                self.assertEqual(len(left["items"]), n)
                self.assertEqual(left["items"], right["items"][::-1])
                self.assertEqual(left["case"], right["case"])
        self.assertEqual(height_cases(self.fresh[:10]), cases[:10])
        six = [c["job"] for c in cases if c["profile"] == "height_6"]
        self.assertEqual(sum(nominal_visible(job, final=True) for job in six), 12)
        with self.assertRaises(ValueError):
            height_cases(self.fresh, profile="shift")

    @patch("sim.environment.RGBCamera")
    def test_hidden_inventory_changes_only_the_station_model(self, _camera):
        # No renderer. Same initial arm observations, different amount of unserved stock.
        observations = []
        for case in height_cases(self.fresh[:5], counts=(2, 6)):
            cell = Station(case, evaluation=True)
            try:
                n = len(case["job"]["items"])
                self.assertEqual(len(cell.cubes), n)
                self.assertEqual([cell.stock_by_id[i] for i in cell.sequence], case["job"]["items"])
                self.assertEqual(cell.model.nv, 10 + 6 * n)
                self.assertEqual(cell.arm.model.nv, 9)
                port = cell.sensor_port()
                observations.append(np.r_[port.now, port.tcp_position, port.tcp_velocity])
            finally:
                cell.close()
        np.testing.assert_allclose(*observations, rtol=0, atol=1e-12)

    def test_equal_pulses_fit_command_windows(self):
        cases = timing_cases(self.fresh)
        self.assertEqual(len(cases), 32 * 25)
        self.assertEqual(len({(c["job"]["key"], c["profile"]) for c in cases}), len(cases))
        single_open = TOUCH_BUDGET + SETTLE_S
        self.assertAlmostEqual(single_open + OPEN_S, WINDOW)
        limits = {
            "approach": (0, FREE_S),
            "landing": (FREE_S, TOUCH_BUDGET),
            "open": (max(single_open, WINDOW - FEEDBACK_OPEN_S), WINDOW),
            "retract": (WINDOW, WINDOW + RETRACT_S),
        }
        for c in cases:
            base = self.quiet[c["job"]["key"]]
            if c["profile"] == "quiet":
                self.assertEqual(c, base)
                continue
            stage, mag, direction = c["profile"].split("_")
            self.assertIn(float(mag), FORCE_N)
            t = PULSE_START[stage]
            self.assertGreaterEqual(t + 1e-9, limits[stage][0])
            self.assertLessEqual(t + PULSE_S, limits[stage][1] + 1e-9)
            expected = deepcopy(base)
            force = float(mag) * {"neg": -1, "pos": 1}[direction]
            expected["plant"]["forces"] = [[t, PULSE_S, force]]
            self.assertEqual(c, dict(expected, profile=c["profile"]))
            self.assertAlmostEqual(waveform(c["plant"]["forces"], t + PULSE_S / 2), force)

    def test_camera_variants_only_change_one_physical_parameter(self):
        cases = vision_cases(self.fresh)
        self.assertEqual(len(cases), 32 * 7)
        self.assertEqual(len({(c["job"]["key"], c["profile"]) for c in cases}), len(cases))
        for c in cases:
            base = deepcopy(self.quiet[c["job"]["key"]])
            if c["profile"] != "quiet":
                field, magnitude = c["profile"].split("_")
                if field == "delay":
                    base["plant"]["delay_ms"] = int(magnitude)
                elif field == "drop":
                    base["plant"]["drop"] = int(magnitude) / 1000
                else:
                    self.assertEqual(field, "bias")
                    setup = base["job"]["case"]
                    setup["sign"] = np.sign(setup["sign"]) * int(magnitude) / 5
            self.assertEqual(c, dict(base, profile=c["profile"]))
