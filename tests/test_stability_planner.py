from types import SimpleNamespace
from pathlib import Path
import unittest

import cv2
import numpy as np

from sim.stability_planner import (AccelerationForecast, CLEARANCE_TIMES, OFFSETS, WAITS,
                                   choose, observed_track)
from sim.household_vision import TopReader
from sim.stability_vision import ContourReader, Patch, bottom_chord, fuse, project, top_chord


class PlannerTests(unittest.TestCase):
    def painted_top(self, width):
        top = np.array([.51,.13,.21])
        rgb = np.full((600,960,3), 30, dtype=np.uint8)
        def rectangle(half_x, half_y, color):
            world = top + np.array([[-half_x,-half_y,0.],[-half_x,half_y,0.],
                                    [half_x,half_y,0.],[half_x,-half_y,0.]])
            cv2.fillConvexPoly(rgb, np.rint(project(world)).astype(np.int32), color)
        if width:
            rectangle(.032, width/2, (165,80,60))
        rectangle(.01664, .01664, (255,255,255))
        rectangle(.013,.013,(0,0,0))
        return top_chord(Patch(np.zeros(2), rgb), top, 0.)

    def test_real_material_edge_changes_width_with_the_same_print(self):
        self.assertIsNone(self.painted_top(None))
        narrow,wide = self.painted_top(.046),self.painted_top(.070)
        self.assertIsNotNone(narrow)
        self.assertIsNotNone(wide)
        for side in range(2):
            self.assertGreater(abs(wide[side])-abs(narrow[side]), .008)
        self.assertIsNone(fuse([(1.,narrow)]))
        self.assertIsNone(fuse([(1.,narrow),(1.1,wide)]))

    def test_delivered_benchmark_frame_has_distinct_top_and_base_observations(self):
        fixture = Path(__file__).parent / "fixtures/planner_frame.png"
        rgb = cv2.cvtColor(cv2.imread(str(fixture)), cv2.COLOR_BGR2RGB)
        view = ContourReader(TopReader()).read(rgb)
        self.assertEqual(len(view.blocks), 1)
        (top, yaw), patch = view.blocks[0], view.patches[0]
        np.testing.assert_allclose(top_chord(patch,top,yaw), [-.023,.023], atol=.0011)
        np.testing.assert_allclose(bottom_chord(patch,top), [-.02249,.02249], atol=.001)

    def test_admittance_of_future_frames_and_hidden_fixture(self):
        def sample(t,y):
            return SimpleNamespace(stamp=t,view=SimpleNamespace(displacement=y))
        h = [sample(i*.1,.1*np.sin(.31*i)) for i in range(35)]
        now = 3.53
        a = SimpleNamespace(history=h, stock=11, phase=.44)
        b = SimpleNamespace(history=h+[sample(3.59,1000.)], stock=2, phase=-.8)
        first, second = observed_track(a,now), observed_track(b,now)
        self.assertEqual(first,second)
        f,g = AccelerationForecast(first),AccelerationForecast(second)
        for horizon in (.05,.94,1.14):
            self.assertEqual(f.band(now+horizon),g.band(now+horizon))
        self.assertEqual(f.band(now+.05)["source"],"short_rgb")
        self.assertEqual(f.band(now+.94)["source"],"validated_history")
        self.assertEqual(f.band(now+2.5)["source"],"two_sided")
        self.assertEqual(AccelerationForecast(first[-12:]).band(now+.94)["source"],"two_sided")
        self.assertEqual(observed_track(a,now+2),[])

    def test_pressure_center_direction_and_candidate_release_times(self):
        geom = dict(bottom=[-.024,.024],support=[-.014,.014],height=.09,error_y=0.,
                    baseline_y=0.,valid=True)
        def fore(fn):
            return SimpleNamespace(band=lambda t:dict(lo=fn(t)-.05, hi=fn(t)+.05, source="test_rgb"))
        right,_,a = choose(geom,fore(lambda t:1.),0.,0.,OFFSETS,(0.,))
        left,_,_ = choose(geom,fore(lambda t:-1.),0.,0.,OFFSETS,(0.,))
        self.assertGreater(right,0.)
        self.assertAlmostEqual(right,-left)
        self.assertEqual(len(a["forecasts"][0]["bands"]),len(CLEARANCE_TIMES))
        _,wait,_ = choose(geom,fore(lambda t:max(0.,2.1-5*t)),0.,0.,(0.,),WAITS)
        self.assertGreater(wait,0.)
        self.assertEqual(choose(dict(geom,valid=False),fore(lambda t:0.),0.,0.,OFFSETS,WAITS)[:2],(0.,0.))
