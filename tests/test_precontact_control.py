import unittest
from types import SimpleNamespace

import numpy as np

from sim.anonymous_station import Port
from sim.contact_handoff import SERVO_TICK, smooth
from sim.local_visual_control import PredictiveTrayMotion
from sim.precontact_control import (MODES, SOFT_GAIN, USUAL_GAIN, PrecontactPlacement,
                                   feedback_targets, replay_precontact, visual_packet)


class PrecontactTests(unittest.TestCase):
    def test_camera_prediction_is_causal_and_missing_inputs_have_bounded_fallbacks(self):
        motion = PredictiveTrayMotion()
        for i in range(31):
            motion.update(i*.1,float(.022*np.sin(i*.25)))
        support = SimpleNamespace(on_tray=True)
        pkt = visual_packet(SimpleNamespace(motion=motion),support,3.12)
        v = motion.state(3.12)[1]
        k,a,source = feedback_targets("coupled",.20,0.,.20,v+.002,3.12,pkt)
        self.assertEqual((k,source),(SOFT_GAIN,"visible_tray"))
        self.assertAlmostEqual(a,-24.*.002,places=12)
        for now in (2.99,3.401):
            self.assertEqual(feedback_targets("coupled",.20,None,None,.4,now,pkt),
                             (SOFT_GAIN,0.,"unavailable"))
        self.assertAlmostEqual(feedback_targets("coupled",.20,0.,.211,None,3.12,pkt)[0],USUAL_GAIN)
        self.assertEqual(feedback_targets("tangent",.20,0.,.20,-2.,3.12,pkt)[1],.60)
        drift = dict(stamp=1.,coefficients=[0.,.01,0.,0.],pad=False,points=[[.8,0.],[.9,.001],[1.,.002]])
        with_future = {**drift,"points":drift["points"]+[[1.15,8.],[10.,-20.]]}
        base = feedback_targets("tangent",.2,0.,.2,.023,1.1,drift)
        self.assertEqual(base,feedback_targets("tangent",.2,0.,.2,.023,1.1,with_future))
        self.assertEqual(base[2],"support_and_tray")
        self.assertAlmostEqual(base[1],-.003*24.)
        self.assertAlmostEqual(feedback_targets("tangent",.2,0.,.2,.023,1.1,{**drift,"points":[]})[1],-.013*12.)

    def trajectory(self, mode="coupled", *, hidden=1, z_error=0., rail_change=0.):
        clock = [1.]
        sensor = SimpleNamespace(z=.223,vy=.037)
        vision = SimpleNamespace(history=[],motion=PredictiveTrayMotion())
        decisions, commands, segments = [], [], []
        for i in range(10):
            vision.motion.update(i*.1,.018*i*.1)
        def delivered():
            exposure = (int(round(clock[0]*500))//50-1)*.1
            vision.motion.update(exposure,(.018+rail_change)*exposure)
            vision.history[:] = [SimpleNamespace(stamp=exposure),SimpleNamespace(stamp=50.+hidden)]
        def move(stage,target,duration,**options):
            segments.append((stage,duration))
            free = sensor.z
            for i in range(round(duration/SERVO_TICK)):
                delivered()
                if "vertical_reference" in options:
                    options["vertical_reference"](clock[0])
                if "contact_control" in options:
                    commands.append(options["contact_control"](clock[0]))
                sensor.z = free+(float(target[2])-free)*smooth((i+1)*SERVO_TICK/duration)
                if stage=="touch" and len(segments)==2:
                    sensor.z+=z_error
                clock[0]+=SERVO_TICK
        p=Port(vision,lambda:clock[0],lambda:np.eye(3),move,
               tcp_position=lambda:np.array([.4,.1,sensor.z]),tcp_velocity=lambda:np.array([0.,sensor.vy,0.]))
        p.fixture = dict(layer=hidden,force=hidden,friction=hidden,true_tray_speed=hidden,stock=hidden)
        ctrl = PrecontactPlacement(p,mode=mode,decisions=decisions)
        ctrl.support = SimpleNamespace(on_tray=True)
        target=np.array([.4,.1,.2])
        for stage,t in (("touch",.49),("settle",.14),("open",.24),("retract",.55)):
            ctrl.move(stage,target.copy(),t)
        return decisions[0],commands,segments

    def test_servo_replay_observation_boundary_and_ablation(self):
        d,commands,segments = self.trajectory()
        self.assertEqual((d,commands,segments),self.trajectory(hidden=777))
        self.assertTrue(replay_precontact(d,"coupled"))
        self.assertEqual(segments[:2],[("touch",.30),("touch",.50)])
        self.assertAlmostEqual(sum(t for _,t in segments),1.73)
        self.assertEqual(commands[-1],(USUAL_GAIN,0.))
        self.assertIsNotNone(d["approach"]["first_gain_s"])
        self.assertIsNotNone(d["approach"]["first_rail_s"])
        self.assertTrue(all(SOFT_GAIN<=k<=USUAL_GAIN and abs(a)<=.60 for k,a in commands))
        changed_z=self.trajectory(z_error=.002)[1]
        changed_optics=self.trajectory(rail_change=.005)[1]
        self.assertNotEqual([k for k,_ in commands],[k for k,_ in changed_z])
        self.assertNotEqual([a for _,a in commands],[a for _,a in changed_optics])
        for mode in MODES:
            decision,control,phases=self.trajectory(mode=mode)
            self.assertTrue(replay_precontact(decision,mode))
            self.assertEqual(phases,segments)
            if mode in ("paced","tangent"):
                self.assertTrue(all(k==USUAL_GAIN for k,_ in control))
            if mode in ("paced","normal","constant_soft"):
                self.assertTrue(all(a==0. for _,a in control))
        d["approach"]["samples"][12][3]=1.
        self.assertFalse(replay_precontact(d,"coupled"))


if __name__=="__main__":
    unittest.main()
