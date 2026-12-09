import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from sim.calibration import HOLD, OPEN, OPEN_S, TRAY_XY
from sim.placement import Port
from sim.single import (
    NORMAL_TAIL_S,
    analytic_action,
    decode_action,
    finalize,
    make_policy,
    observation_from,
    reward_from,
    verify_records,
)
from sim.vision import PredictiveTrayMotion


def tracer():
    tracker = PredictiveTrayMotion()
    for i in range(32):
        t = 0.1 * i
        tracker.update(t, 0.045 * np.sin(2.6 * t))
    return tracker


def policy_call(*, add_hidden=False, encoder_y=0.037):
    tracker = tracer()
    now = 3.25
    vision = SimpleNamespace(held_half=0.024, motion=tracker, history=[])
    velocity = np.array([0.0, encoder_y, -0.007])
    commands, rows = [], []

    def move(stage, target, duration, **kw):
        nonlocal now
        if stage == "open":
            cmd = kw["grip"]
            grips = [cmd(t) for t in (0.0, 0.08, 0.23)]
        else:
            grips = []
        commands.append((stage, target.tolist(), duration, grips))
        now += duration

    port = Port(vision, lambda: now, lambda: np.eye(3), move, tcp_velocity=lambda: velocity)
    if add_hidden:
        port.scene_seed = 44
        port.stock = ["unseen", "unseen"]
        port.tray_velocity = -0.8
        port.friction = 19.0
        vision.history.append(SimpleNamespace(stamp=now + 4.0, view=object()))
    ctrl = make_policy(analytic_action, rows)(port)
    ctrl.support = SimpleNamespace(on_tray=True, center=np.array([0.0, 0.0, 0.123]))
    ctrl.grasp_y = 0.001
    ctrl.grasp_visible = True
    target = np.array([0.45, 0.04, 0.215])
    ctrl.move("touch", target, 0.49)
    ctrl.move("settle", target, 0.14)
    ctrl.move("open", target, OPEN_S)
    ctrl.move("retract", target + [0.0, 0.0, 0.08], 0.55)
    ctrl.move("inspect", target, 0.72)
    ctrl.move("observe", target, 0.32)
    finalize(rows, "visible_empty", now)
    return rows, commands


def reward_tape():
    frames = []
    for first in (0.60, 1.32):
        for i in range(5):
            t = first + 0.1 * i
            y = 0.023 * t
            p = np.r_[TRAY_XY + [0.0, y + 0.002 * t], 0.20]
            frames.append(dict(t=t, tray=y, tops=[p.tolist()]))
    return dict(
        open_s=0.0,
        decision_s=-0.94,
        at_s=1.83,
        support_z_m=0.15,
        object_height_m=0.05,
        target_xy=[0.0, 0.0],
        frames=frames,
        speed_sample=None,
        stop=None,
    )


class ResidualPlacementTests(unittest.TestCase):
    def test_json_observation_replays_the_same_float32_analytic_prior(self):
        observation = np.zeros(10, dtype=np.float32)
        observation[2] = 0.01
        np.testing.assert_array_equal(analytic_action(observation), analytic_action(observation.tolist()))

    def test_actions_continuous_and_applied_to_clocked_path(self):
        lo, hi = decode_action([-1, -1, -1]), decode_action([1, 1, 1])
        self.assertAlmostEqual(lo["tail_s"], 0.34)
        self.assertAlmostEqual(hi["ramp_s"], 0.20)
        with self.assertRaises(ValueError):
            decode_action([np.nan, 0, 0])
        rows, commands = policy_call()
        physical = rows[0]["physical"]
        self.assertAlmostEqual(commands[0][2] + commands[1][2], 0.80)
        self.assertAlmostEqual(commands[1][2], physical["tail_s"])
        self.assertAlmostEqual(commands[1][1][1], commands[2][1][1])
        dy = commands[3][1][1] - commands[2][1][1]
        self.assertAlmostEqual(dy * 1.875 / OPEN_S, physical["speed_y_m_s"])
        self.assertEqual(commands[4][1][1], commands[2][1][1])
        self.assertEqual(commands[3][3][0], HOLD)
        self.assertEqual(commands[3][3][-1], OPEN)
        self.assertTrue(verify_records(rows))

    def test_hidden_changes_future_exposures_and_real_sensor_counterexample(self):
        base, cmds = policy_call()
        extra, cmds2 = policy_call(add_hidden=True)
        self.assertEqual((base, cmds), (extra, cmds2))
        changed, _ = policy_call(encoder_y=-0.05)
        self.assertNotEqual(base[0]["observation"], changed[0]["observation"])
        self.assertNotEqual(base[0]["action"], changed[0]["action"])
        w = deepcopy(base[0]["witness"])
        w["future_friction"] = 0.01
        w["tray"].append([w["time_s"] + 0.001, 72.0])
        self.assertEqual(observation_from(w).tolist(), base[0]["observation"])

    def test_hiding_any_reward_slot_cannot_improve_proxy(self):
        outcome = reward_tape()
        baseline, parts = reward_from(outcome)
        self.assertEqual(parts["paired_frames"], 5)
        for i in range(10):
            hidden = deepcopy(outcome)
            hidden["frames"][i]["tops"] = []
            self.assertLess(reward_from(hidden)[0], baseline)
        blind = deepcopy(outcome)
        blind["frames"] = []
        blind_value, blind_parts = reward_from(blind)
        self.assertFalse(blind_parts["late_visible"])
        self.assertIsNone(blind_parts["optical_drift_mm"])
        self.assertLess(blind_value, baseline)
        future = deepcopy(outcome)
        future["frames"].append(dict(t=outcome["at_s"] + 0.2, tray=3.0, tops=[[1, 2, 3]]))
        future["true_slip"] = 2.0e6
        self.assertEqual(reward_from(outcome), reward_from(future))

    def test_terminal_before_observe_no_early_credit_or_true_state(self):
        rows, _ = policy_call()
        row = rows[0]
        row["reward"] = row["done"] = None
        out = row["outcome"]
        out["open_s"] = None
        out["speed_sample"] = None
        finalize(rows, "support_unobservable", out["decision_s"] + 0.02)
        score = row["reward"]
        self.assertTrue(row["done"])
        self.assertFalse(row["reward_parts"]["late_visible"])
        later = dict(out, at_s=out["decision_s"] + NORMAL_TAIL_S)
        self.assertAlmostEqual(score, reward_from(later)[0])
        self.assertLess(score, reward_from(dict(out, stop="visible_empty"))[0])
        with self.assertRaises(ValueError):
            finalize(rows, "transport_instability", 30.0)
        self.assertTrue(verify_records(rows))


if __name__ == "__main__":
    unittest.main()
