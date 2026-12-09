import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from sim.calibration import HOLD, OPEN
from sim.control import EncoderArm, Innovation
from sim.model import HOME
from sim.policy import (
    ACTION_DIM,
    MODES,
    OBS_DIM,
    WINDOW,
    Servo,
    neutral,
    observe,
    reward_steps,
    terminal_score,
)
from sim.rollout import waveform
from sim.sac import ActorSnapshot, SACLearner
from sim.scenarios import PROFILES, schedule
from supplementary.forecast import pairs


def observation():
    return dict(
        tray_velocity=0.19,
        tray_acceleration=0.65,
        age=0.11,
        direct=False,
        drift=0.0,
        vy=0.16,
        vz=-0.031,
        offset=0.002,
        gap=0.0035,
        height=0.04,
        grasp=0.001,
        grasp_seen=True,
        elapsed=0.60,
        ref_gap=0.003,
        down=0.65,
        opening=0.0,
        command=[26.0, 13.0, 1.0, 0.0, 0.44, 4.0],
        previous=[0.0] * 6,
        innovation=[0.4, -0.2],
        edges=[[-0.024, 0.024], [-0.018, 0.018]],
    )


def optical_record():
    frames = [
        dict(t=t, tray=0.0, tops=[[0.52, 0.18, 0.16]])
        for t in (0.6, 0.7, 0.8, 0.9, 1.0, 1.32, 1.42, 1.52, 1.62, 1.72)
    ]
    return dict(
        at_s=1.8, open_s=0.0, object_height_m=0.04, support_z_m=0.12, target_xy=[0.0, 0.0], frames=frames
    )


class MechanicsTests(unittest.TestCase):
    def test_dynamics_uses_nominal_arm_and_applied_torque(self):
        arm = EncoderArm()
        q = np.r_[HOME, 0.024, 0.024]
        v = np.linspace(-0.06, 0.06, 9)
        arm.observe(q, v)
        torque = arm.torque(arm.position, np.zeros(3), np.zeros(3), 0.0, 0.0, 0.0, 0.0, 620.0)
        observer = Innovation()
        observer.predict(arm, torque, 0.002)
        observer.update(observer.predicted, 0.002)
        np.testing.assert_array_equal(observer.read(), [0.0, 0.0])
        direction = np.linalg.pinv(arm.jacp[:, :7]) @ [0.0, 0.002, 0.0]
        observer.update(observer.predicted + direction, 0.002)
        np.testing.assert_allclose(observer.read(), [0.002 / 0.03, 0.0], atol=1.0e-10)
        other = Innovation()
        other.predict(arm, torque, 0.002)
        other.update(other.predicted - direction, 0.002)
        np.testing.assert_allclose(other.filtered, -observer.filtered, atol=1.0e-10)

    def test_masked_ablation_and_unknown_edges(self):
        p = observation()
        inputs = [observe(p, m) for m in MODES]
        self.assertTrue(all(x.shape == (OBS_DIM,) for x in inputs))
        for m in ("plain", "m1"):
            np.testing.assert_equal(observe(p, m), observe(dict(p, innovation=[-2.0, 0.9]), m))
        self.assertNotEqual(observe(p, "m2")[24], observe(dict(p, innovation=[-2.0, 0.9]), "m2")[24])
        np.testing.assert_equal(observe(dict(p, edges=None), "m3"), observe(p, "m2"))
        self.assertTrue(observe(p, "m3")[28])
        m4 = observe(p, "m4", SimpleNamespace(predict=lambda obs, prev: np.array([0.0003, -0.0006])))
        np.testing.assert_allclose(m4[-3:], [0.1, -0.2, 1.0])

    def test_hidden_labels_and_undelivered_images_do_not_change_actions_or_reward(self):
        p = observation()
        hidden = dict(
            count=9,
            placement=8,
            object_id=16,
            friction=0.94,
            case_seed=7,
            phase=1.2,
            force=17.0,
            real_tray_speed=5.0,
            true_support=[1, 2, 3],
        )
        obs = observe(p, "m3")
        actor = ActorSnapshot(
            [np.ones((4, OBS_DIM)) * 0.01, np.eye(4), np.ones((12, 4)) * 0.25],
            [np.zeros(4), np.zeros(4), np.zeros(12)],
        )
        a = actor.act(obs, neutral(obs))
        modified = observe(dict(p, **hidden), "m3")
        np.testing.assert_equal(obs, modified)
        np.testing.assert_equal(a, actor.act(modified, neutral(modified)))
        rec = dict(outcome=optical_record(), steps=[dict(obs=obs.tolist(), packet=p, action=a.tolist())])
        altered = deepcopy(rec)
        altered["outcome"].update(hidden)
        altered["outcome"]["frames"].append(dict(t=1.81, tray=0.0, tops=[]))
        altered["steps"][0]["packet"].update(hidden)
        altered["outcome"]["at_s"] = rec["outcome"]["at_s"] = 1.70
        self.assertEqual(
            reward_steps([rec], "visible_empty", 2.0, []), reward_steps([altered], "visible_empty", 2.0, [])
        )
        dropped = deepcopy(rec)
        dropped["outcome"]["frames"] = []
        self.assertLess(
            reward_steps([dropped], "visible_empty", 2.0, [])[0]["reward"],
            reward_steps([rec], "visible_empty", 2.0, [])[0]["reward"],
        )
        self.assertEqual(terminal_score(rec["outcome"], [], 2.0), (-1.0, 0))

    def test_commands_are_bounded_and_complete_even_when_waiting(self):
        for level in (-1.0, 1.0, 0.0):
            servo = Servo(0.2)
            servo.select(np.full(6, level))
            output = [servo.step() for _ in range(round(WINDOW / 0.002))]
            self.assertEqual(output[0].grip, HOLD)
            self.assertAlmostEqual(output[-1].grip, OPEN)
            self.assertAlmostEqual(output[-1].normal[0], 0.2)
            self.assertAlmostEqual(output[-1].offset, 0.0)
            self.assertTrue(np.all(np.diff([v.grip for v in output]) >= -1.0e-9))
            self.assertLessEqual(max(abs(v.offset) for v in output), 0.003)
            self.assertTrue(
                all(18 <= v.impedance[0] <= 34 and 8.8 <= v.impedance[1] <= 17.2 for v in output)
            )

    def test_causal_forecast_does_not_bridge_placements(self):
        p = observation()
        first = dict(packet=p, action=[0.0] * 6)
        second = dict(packet=dict(p, elapsed=0.65, gap=0.005), action=[1.0] * 6)
        xs = list(pairs([dict(steps=[first, second]), dict(steps=[first])]))
        self.assertEqual(len(xs), 1)
        self.assertEqual(xs[0][1], first["action"])
        self.assertAlmostEqual(xs[0][2][1], 0.005 - p["gap"] - 0.05 * p["vz"])

    def test_force_pairs_match_everything_except_input_to_plant(self):
        plan = schedule()
        cases = plan["test"][: len(PROFILES)]
        bare = cases[0]
        for c in cases:
            self.assertEqual(c["job"], bare["job"])
            self.assertEqual(dict(c["plant"], forces=[]), bare["plant"])
            self.assertEqual(waveform(c["plant"]["forces"], 0.15), 0.0)
        self.assertEqual(waveform(cases[1]["plant"]["forces"], 0.4), 2.4)
        self.assertEqual(waveform(cases[2]["plant"]["forces"], 0.4), -2.4)
        self.assertFalse(
            {tuple(sorted(s["job"]["items"])) for s in plan["train"]}
            & {tuple(sorted(s["job"]["items"])) for s in plan["test"]}
        )

    def test_six_action_training_resume(self):
        o = observe(observation(), "m2")
        learner = SACLearner(OBS_DIM, seed=31, prior=neutral, action_dim=ACTION_DIM, capacity=32)
        learner.add(
            [dict(observation=o, action=np.zeros(6), done=False, next_observation=o, reward=0.1)] * 12
        )
        learner.update(3, 8)
        with TemporaryDirectory() as folder:
            p = Path(folder) / "step.pt"
            learner.save(p)
            loaded = SACLearner.load(p, prior=neutral)
            self.assertEqual(learner.update(4, 8), loaded.update(4, 8))
            loaded.export_actor(p.with_suffix(".npz"))
            actor = ActorSnapshot.load(p.with_suffix(".npz"))
            np.testing.assert_array_equal(actor.act(o, neutral(o)), learner.snapshot().act(o, neutral(o)))
