import unittest
from types import SimpleNamespace

import numpy as np

from sim.anonymous_station import Port
from sim.contact_handoff import (BRAKE_TIME, DEPTH, FINAL_HEIGHT, HOLD, OPEN, PROBE_TIME,
                                SERVO_TICK, HandoffPlacement, NormalProbe, jaw, load, replay_probe)
from sim.handoff_scoring import preceding_load
from sim.light_handoff import LIGHT_MODES, LightHandoff, choose_offset, replay_light


class HandoffTests(unittest.TestCase):
    def replay(self, hidden, floor, mode):
        clock = [0.]
        sensor = SimpleNamespace(z=.20 + FINAL_HEIGHT, vz=0.)
        history = [SimpleNamespace(stamp=1.e3, hidden=hidden)]
        motion = SimpleNamespace(samples=[(0., 0.)],state=lambda _: (0.,.05,0.))
        vision = SimpleNamespace(motion=motion,history=history,held_half=.03)
        plane = .20
        calls, tape = [], []
        def move(stage, target, duration, **opt):
            n = round(duration/SERVO_TICK)
            samples = []
            for tick in range(n):
                elapsed = tick*SERVO_TICK
                z = float(target[2])
                v = 0.
                if "vertical_reference" in opt:
                    z,v,_ = opt["vertical_reference"](clock[0])
                g, p = opt.get("grip",OPEN),opt.get("payload",0.)
                samples.append((z, g(elapsed) if callable(g) else g, p(elapsed) if callable(p) else p))
                sensor.z = max(z, floor)
                sensor.vz = v if z > floor else 0.
                clock[0] += SERVO_TICK
            calls.append((stage, target.tolist(), duration, samples))
        port = Port(vision, lambda:clock[0], lambda:np.eye(3), move,
                    tcp_position=lambda:np.array([0.,0.,sensor.z]), tcp_velocity=lambda:np.array([0.,.05,sensor.vz]))
        port.fixture = dict(friction=hidden, force=hidden,layer=hidden, true_tray_speed=hidden)
        cls = LightHandoff if mode in LIGHT_MODES else HandoffPlacement
        ctrl = cls(port,mode=mode,decisions=tape)
        ctrl.support = SimpleNamespace(on_tray=True)
        target=np.array([.51,.168,plane])
        ctrl.move("touch",target,.49,grip=HOLD,payload=.085)
        ctrl.move("settle",target,.14,grip=HOLD,payload=.085)
        ctrl.move("open",target,.24)
        ctrl.move("retract",np.array([.50,.18,.28]),.55)
        return tape,calls

    def test_closed_loop_is_causal_and_really_changes_motion(self):
        tape,commands=self.replay(1,.20,"full")
        self.assertEqual((tape,commands),self.replay(7373,.20,"full"))
        self.assertTrue(replay_probe(tape[0],"full"))
        self.assertIsNotNone(tape[0]["latch_s"])
        self.assertGreater(tape[0]["end_z_m"],.20-DEPTH)
        free,_=self.replay(1,.18,"full")
        self.assertIsNone(free[0]["latch_s"])
        self.assertAlmostEqual(free[0]["end_z_m"],.20-DEPTH)
        prescribed,_=self.replay(1,.20,"open_loop")
        self.assertIsNone(prescribed[0]["latch_s"])
        self.assertEqual(prescribed[0]["end_z_m"],free[0]["end_z_m"])
        self.assertEqual(commands[-1][1][:2],[.51,.168])
        self.assertAlmostEqual(sum(c[2] for c in commands),.80+.14+.24+.55)
        self.assertGreaterEqual(min(x[0] for c in commands for x in c[3]),.20-DEPTH)

    def test_invalid_samples_clear_persistence_and_fallback(self):
        probe=NormalProbe(0.,0.,True)
        for i in range(11):
            probe.step(.40+i*SERVO_TICK,.02,0.)
        probe.step(.422, None, None)
        for i in range(12):
            probe.step(.424+i*SERVO_TICK,.02,0.)
        self.assertIsNone(probe.latch)
        probe.step(.448,.02,0.)
        self.assertIsNotNone(probe.latch)
        self.assertEqual(probe.reference(probe.latch+BRAKE_TIME+.0001)[1:],(0.,0.))
        free=NormalProbe(0.,None,True)
        for t in np.arange(0.,PROBE_TIME,SERVO_TICK):
            free.step(t,.05,0.)
        self.assertIsNone(free.latch)
        self.assertAlmostEqual(free.reference(PROBE_TIME)[0],-DEPTH)

    def test_release_budget_and_preseparation_measurement(self):
        ts=np.arange(121)*SERVO_TICK
        self.assertTrue(np.all(np.diff([jaw(t) for t in ts])>=-1.e-10))
        self.assertTrue(np.all(np.diff([load(t) for t in ts])<=1.e-12))
        self.assertEqual((jaw(.08),jaw(.14),load(0.),load(.08)),(HOLD,OPEN,.085,0.))
        trace=np.column_stack((ts,np.where(ts<.10,.75,0.),np.zeros_like(ts)))
        self.assertEqual(preceding_load(trace,.1,1.,SERVO_TICK),
                         dict(sustained=True,load_fraction=.75,half_weight=True))
        self.assertIsNone(preceding_load(trace,.01,1.,SERVO_TICK))
        self.assertFalse(preceding_load(trace,.102,1.,SERVO_TICK)["sustained"])

    def test_light_control_retreats_or_settles_with_identical_timing(self):
        tape,commands = self.replay(1,.202,"relief")
        self.assertEqual((tape,commands),self.replay(98765,.202,"relief"))
        self.assertTrue(replay_light(tape[0],"relief"))
        self.assertEqual(tape[0]["relief"]["offset_m"],.001)
        free,free_commands = self.replay(1,.18,"relief")
        shallow,shallow_commands = self.replay(1,.18,"shallow")
        self.assertAlmostEqual(free[0]["relief"]["offset_m"],-.00070)
        self.assertEqual(free_commands,shallow_commands)
        self.assertTrue(replay_light(shallow[0],"shallow"))
        self.assertAlmostEqual(sum(x[2] for x in commands),sum(x[2] for x in free_commands))
        samples = tape[0]["relief"]["samples"]
        self.assertEqual(choose_offset(samples,.2,0.,True),choose_offset(samples+[[.040,.8,.4]],.2,0.,True))
        self.assertEqual(choose_offset(samples[:8],.2,0.,True),(0.,"missing"))
        self.assertEqual(choose_offset([(t,z,.25) for t,z,_ in samples],.2,0.,True),(0.,"moving"))


if __name__ == "__main__":
    unittest.main()
