"""The transport sweep changes the drive only after the robot has finished."""

from itertools import accumulate
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from sim.rollout import Station
from sim.scenarios import schedule
from sim.scoring import ScoredContactCell, paired_transport
from supplementary.transport import RAMP_S, clock, cycle_ticks, fork


class TransportTests(TestCase):
    def test_return_diagnostic_keeps_only_last_return_and_first_loss(self):
        cell = SimpleNamespace(
            watch_return=True, sequence=[0, 1], blocks=[0, 1], active=None,
            order_clearance=lambda: np.array([0.04]),
            data=SimpleNamespace(xpos=np.array([[0, 0, 0.1], [0, 0, 0.11]])),
        )
        ScoredContactCell.begin_measure(cell, "inspect")
        ScoredContactCell.score_motion(cell, "inspect")
        ScoredContactCell.score_motion(cell, "observe")
        self.assertEqual(cell.lost_stage, "inspect")
        ScoredContactCell.begin_measure(cell, "inspect")
        cell.data.xpos[1, 2] = 0.17
        ScoredContactCell.score_motion(cell, "inspect")
        self.assertIsNone(cell.lost_stage)
        cell.data.xpos[1, 2] = 0.11
        ScoredContactCell.score_motion(cell, "observe")
        self.assertEqual(cell.lost_stage, "observe")

    def test_repeated_pick_cannot_pass_with_an_unplaced_item(self):
        # Both attempts meet the lift and withdrawal criteria, but they are
        # duplicates. A mistaken empty reading must never count as completion.
        attempt = dict(id=0, grasped=True, lift_mm=80, supported=True, actual_peak_n=4.0)
        cell = SimpleNamespace(
            sequence=[0, 1], loaded=None, stock=[1], attempts=[attempt, attempt.copy()],
            sensor_port=lambda: None, tick=10, accepted=8, follow=False, verify=lambda: True,
        )
        result = paired_transport(cell, lambda port: ([{}, {}], "visible_empty", 12.0))
        self.assertEqual(result["cause"], "incomplete")
        self.assertFalse(result["six"])

    def test_continuous_time_warp_and_six_true_cycles(self):
        for mode in ("slow", "fast", "variable"):
            self.assertEqual(clock(0.0, mode), (0.0, 1.0, 0.0))
            dt = 0.002
            ticks = list(cycle_ticks(1.75, dt, mode))
            self.assertEqual(len(ticks), 6)
            for cycle, tick in enumerate(accumulate(ticks), 1):
                self.assertLess(clock((tick - 1) * dt, mode)[0], cycle * 1.75)
                self.assertGreaterEqual(clock(tick * dt, mode)[0] + 1e-10, cycle * 1.75)
            for t in (0.14, RAMP_S, 3.67):
                h = 1e-6
                before, after = (np.array(clock(t + sign * h, mode)) for sign in (-1, 1))
                derivative = (after[:2] - before[:2]) / (2 * h)
                np.testing.assert_allclose(derivative, clock(t, mode)[1:], atol=1e-6)
        self.assertAlmostEqual(clock(2, "slow")[1], 0.8)
        self.assertAlmostEqual(clock(2, "fast")[1], 1.2)

    @patch("sim.environment.RGBCamera")
    def test_fork_preserves_robot_and_nominal_trajectory(self, camera):
        # No towers are synthesized. Start in the actual not-yet-loaded station.
        case = schedule()["fresh"][1]
        a, b = Station(case, True), Station(case, True)
        for cell in (a, b):
            cell.grip_delay = 0.02
            cell.deliver_gripper(150.0)
        for mode in ("slow", "fast", "variable"):
            other = fork(a, mode)
            self.assertEqual(other.rail(), a.rail())
            self.assertFalse(np.shares_memory(a.data.qpos, other.data.qpos))
            self.assertFalse(np.shares_memory(a.arm.data.qvel, other.arm.data.qvel))
            self.assertEqual(a.grip_queue, other.grip_queue)
            self.assertIsNot(a.grip_queue, other.grip_queue)

        # Use small windows for this contract test, with real arm and drive physics.
        verify = ScoredContactCell.verify

        def short(cell, *, windows=None, trace=None):
            return verify(cell, windows=[6] * 6, trace=trace)

        decisions = []

        def stop(port):
            decisions.append(port.now)
            return [], "feeder_unobservable", port.now

        with patch.object(ScoredContactCell, "verify", short):
            plain = paired_transport(a, stop)
            swept = paired_transport(b, stop, transport=True)
        self.assertEqual(len(decisions), 2)
        rows = swept.pop("transport")
        self.assertEqual(swept, plain)
        self.assertEqual(set(rows), {"slow", "nominal", "fast", "variable"})
        for row in rows.values():
            self.assertFalse(row["six"] or row["valid"])
            self.assertEqual(row["cause"], "feeder_unobservable")
            self.assertIsNone(row["first_failed_cycle"])
            self.assertEqual(row["transport_first_failed_cycle"], 1)
            self.assertEqual(row["support_fraction"], [0.0] * 6)
            self.assertGreater(row["peak_acc_m_s2"], 0.0)
        for field in ("qpos", "qvel", "qacc", "ctrl"):
            np.testing.assert_array_equal(getattr(a.data, field), getattr(b.data, field))
        camera.return_value.read.assert_not_called()
