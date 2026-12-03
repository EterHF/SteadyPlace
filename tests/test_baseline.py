import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from sim.anonymous_policy import BlindStop
from sim.anonymous_station import Cell
from sim.anonymous_vision import Reader, Sample, StationVision, TRAY_XY, View
from sim.capacity_design import jobs_for_pair, ladder_jobs
from sim.household_vision import PackageCentering, TopReader, TopVision
from sim.local_visual_control import LocalTrayMotion, PredictiveTrayMotion, VisualCentering
from sim.study_io import read
from sim.visual_perception import TrackingLost
from sim.workcell import TABLE_Z


class BaselineTests(unittest.TestCase):
    def test_live_estimator_has_no_case_or_simulator_dependencies(self):
        module=Path(__file__).resolve().parents[1]/'sim/local_visual_control.py'
        tree=ast.parse(module.read_text())
        names={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
        self.assertFalse(names & {'case','period','omega','phase','stock','layer','seed','height',
                                  'data','qpos','qvel','qfrc_constraint','contact','reversal_shift'})
        self.assertFalse(any(isinstance(n,ast.Import) and any(a.name=='mujoco' for a in n.names)
                             for n in ast.walk(tree)))

    def test_aperiodic_track_clock_shift_and_dropout(self):
        for origin in (0.,103.5):
            tracker=LocalTrayMotion()
            for t in (0.,.09,.21,.29,.40,.5):
                tracker.update(origin+t,.01-.08*t+.2*t*t-.21*t**3)
            t=.57
            expected=(.01-.08*t+.2*t*t-.21*t**3,-.08+.4*t-.63*t*t,.4-1.26*t)
            np.testing.assert_allclose(tracker.state(origin+t),expected,atol=1e-11)
            before=tracker.state(origin+t)
            tracker.update(origin+.3,1800.)  # Stale out-of-order exposure.
            np.testing.assert_array_equal(tracker.state(origin+t),before)
            with self.assertRaises(TrackingLost):tracker.state(origin+1.)
            tracker.update(origin+1.,.02)
            with self.assertRaises(TrackingLost):tracker.state(origin+1.)

    def test_one_centering_rule_with_no_motion_program(self):
        controller=VisualCentering(None)
        motion=LocalTrayMotion()
        for t in np.arange(6)*.1:motion.update(t,.06*t)
        vision=SimpleNamespace(motion=motion);grip=np.array([.001,-.003,0.])
        commands=[]
        for z in (.12,.17,.22,.27):
            support=SimpleNamespace(stamp=.5,center=np.array([.004,.002,z]))
            cmd,action,log=controller.alignment(vision,support,.6,grip,True)
            commands.append(cmd);np.testing.assert_allclose(cmd,[.003,.005])
            np.testing.assert_array_equal(action,[0.,0.]);self.assertEqual(log['sensor_input']['support_xyz_m'][2],z)
        with self.assertRaises(BlindStop):controller.alignment(vision,support,1.,grip,True)

    def test_decoder_arguments_and_output_for_same_pixels(self):
        self.assertEqual(tuple(inspect.signature(Reader.read).parameters),('self','rgb'))
        self.assertEqual(tuple(inspect.signature(Reader).parameters),('anchor',))
        pixels=np.full((96,128,3),255,np.uint8)
        for method in (False,True):
            first=Reader(anchor=method).read(pixels)
            self.assertEqual(first,Reader(anchor=method).read(pixels.copy()))
        with self.assertRaises(TypeError):Reader(profile='mixed',seed=1)

    def test_undelivered_and_out_of_order_frames_never_reach_reader(self):
        from heapq import heappush
        cell=object.__new__(Cell)
        cell.vision=StationVision(LocalTrayMotion());cell.tick=100;cell.accepted=0;cell.queue=[]
        cell.record=cell.packet_record=cell.sensor_score=None
        received=[]
        def decode(rgb):
            received.append(int(rgb[0,0,0]))
            return View(0.,[],None,False,False)
        cell.reader=SimpleNamespace(read=decode);cell.data=SimpleNamespace(time=.11)
        for arrival,tick,exposure in ((.20,0,0.),(.12,1,.10)):
            heappush(cell.queue,(arrival,tick,exposure,np.full((2,2,3),tick,np.uint8),np.zeros(3),np.eye(3)))
        cell.capture();self.assertEqual(received,[])
        cell.data.time=.13;cell.capture();self.assertEqual(received,[1])
        cell.data.time=.21;cell.capture();self.assertEqual(received,[1])
        self.assertEqual(cell.accepted,1)

    def test_increment_prediction_is_causal_and_has_no_speed_program(self):
        a,b=PredictiveTrayMotion(),PredictiveTrayMotion()
        for i in range(36):
            t=i*.1
            # Nonperiodic motion, including an unannounced stop and change of direction.
            position=.007+.08*min(t,1.2)-.013*max(t-1.9,0.)**2
            a.update(t,position);b.update(t+31.,position)
            if i>=5:np.testing.assert_allclose(a.state(t+.13),b.state(t+31.13),atol=2e-8)
        before=a.state(3.62);a.update(2.4,-200.)
        np.testing.assert_array_equal(a.state(3.62),before)
        with self.assertRaises(TrackingLost):a.state(4.1)
        a.update(4.3,-.02)
        with self.assertRaises(TrackingLost):a.state(4.3)

    def test_nested_matched_orders_and_speed_independent_of_stock(self):
        cfg=read(Path(__file__).resolve().parents[1]/"configs/stack_capacity.json")
        cases=jobs_for_pair(cfg,5,None)
        low={r["count"]:r for r in cases if r["ordering"]=="drawn" and r["speed"]=="low"}
        for j in cases:
            n=j["count"];self.assertEqual(j["case"]["height"],len(j["items"]))
            if j["ordering"]=="reverse":self.assertEqual(j["items"],low[n]["items"][::-1])
            if n>min(low):self.assertEqual(low[n]["items"][:-1],low[n-1]["items"])
            self.assertEqual(j["case"]["phase"],low[n]["case"]["phase"])
            self.assertEqual(j["case"]["noise"],low[n]["case"]["noise"])
            self.assertNotIn("ordering",j["case"])

    def test_policy_sees_top_geometry_and_never_receives_catalog(self):
        names={n.attr for n in ast.walk(ast.parse(inspect.getsource(__import__("sim.household_vision",fromlist=["x"]))))
               if isinstance(n,ast.Attribute)}
        self.assertFalse(names & {"case","qpos","qvel","period","seed","stock","mass","sequence","contact","ordering"})
        self.assertEqual(tuple(inspect.signature(TopReader.read).parameters),("self","rgb"))
        def grasp(hidden):
            v=TopVision(PredictiveTrayMotion())
            # Unobservable data can change elsewhere while the input sensor stream stays identical.
            p=SimpleNamespace(vision=v,fixture_metadata=hidden)
            planner=PackageCentering(p)
            return planner.pickup_geometry(np.array([.54,-.176,TABLE_Z+.038]))
        a,h=grasp(dict(n=2,friction=.22));b,k=grasp(dict(n=9,friction=.4))
        np.testing.assert_array_equal(a,b);self.assertEqual(h,k);self.assertAlmostEqual(h,.019)
        v=TopVision(PredictiveTrayMotion())
        pose,tall=PackageCentering(SimpleNamespace(vision=v)).pickup_geometry(np.array([.54,-.176,TABLE_Z+.072]))
        self.assertAlmostEqual(tall,.036);self.assertAlmostEqual(pose[2]-a[2],.017)

    def test_expired_top_observation_stays_unknown(self):
        v=TopVision(PredictiveTrayMotion())
        for t in (1.,1.1):
            v.ingest(Sample(t,View(0.,[(np.r_[TRAY_XY,.16],0.)],None,False,False),
                            np.ones(3),np.eye(3)))
        self.assertIsNotNone(v.surface(1.2));self.assertIsNone(v.surface(1.52))

    def test_benchmark_reconstructs_every_registered_case(self):
        root = Path(__file__).resolve().parents[1]
        cfg = read(root / "configs/stack_capacity.json")
        registration = read(root / "results/stack_capacity/ladder/registration.json")
        self.assertEqual(ladder_jobs(cfg), registration["jobs"])


if __name__ == "__main__":
    unittest.main()
