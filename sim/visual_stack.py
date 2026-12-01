"""Four-layer arm controller with monocular scene measurements and joint feedback."""
from math import ceil

import numpy as np

from sim.cartesian_tracking import CartesianTrackingRun
from sim.rgb_camera import RGBCamera, STATION_Y
from sim.stack import BLOCK_WIDTH, HOLD, OPEN, OPEN_LEAD_S, Placement, StackRun, TABLE_Z
from sim.visual_perception import MonocularPerception, TrackingLost, TrayEstimator


class VisualStack(CartesianTrackingRun):
    def __init__(self, period, *, schedule, image_sink=None, blackout_at_s=None, refine=True, **kwargs):
        super().__init__(period, **kwargs)
        self.limit = schedule["limit_s"]
        self.camera = RGBCamera(self.model, self.data)
        self.perception = MonocularPerception(refine=refine)
        self.tracker = TrayEstimator()
        self.image_sink = image_sink
        self.blackout_at_s = blackout_at_s
        self.next_frame = 0.
        self.last_frame = -1.
        self.frame = None
        self.pickup_cache = {}
        self.transfer_shift = 0.
        self.events = []
        self.shifts = []
        self.stage = "Start"
        self.frames = self.tray_detections = 0

    def capture(self, *, force=False):
        now = self.data.time
        if now <= self.last_frame + 1.e-8 or (not force and now < self.next_frame - 1.e-8):
            return
        rgb = self.camera.read(self.data)
        if self.blackout_at_s is not None and now >= self.blackout_at_s - 1.e-8:
            rgb.fill(0)
        self.frame = self.perception.observe(rgb)
        self.frames += 1
        self.tray_detections += int(self.frame.tray_y is not None)
        self.tracker.update(now, self.frame.tray_y)
        for layer, center in self.frame.pickups.items():
            if center[1] < -.10:
                self.pickup_cache[layer] = center
        self.last_frame = now
        while self.next_frame <= now + 1.e-8:
            self.next_frame += .1
        if self.image_sink is not None:
            self.image_sink(self, rgb, self.frame)

    def prepare_placement(self, layer):
        self.capture(force=True)
        if layer not in self.pickup_cache:
            raise TrackingLost(f"no visual pickup for block {layer+1}")
        source = self.pickup_cache[layer].copy()
        landing = np.array([.52, STATION_Y, TABLE_Z + (layer+.5)*BLOCK_WIDTH-.0018])
        above = landing + [0., 0., .084]
        lift = source.copy()
        lift[2] = max(.27, above[2])
        payload = .085
        prefix = f"{layer+1}/4  "
        self.move(prefix+"Approach block", source+[0., 0., .083], .78)
        self.move(prefix+"Approach block", source, .56)
        self.move(prefix+"Grip", source, .32, grip=HOLD)
        grasped = self.gripping(layer)  # Returned to the evaluator only.
        self.move(prefix+"Lift", lift, .60, grip=HOLD, payload_kg=payload)
        lift_height_mm = 1000*(self.data.xpos[self.blocks[layer], 2] - source[2])
        self.move(prefix+"Match tray motion", above, 1.08, follow=True, grip=HOLD, payload_kg=payload)
        return Placement(layer, landing, above, payload, grasped, float(lift_height_mm))

    def _open_gripper(self, layer, landing, payload_kg, measure):
        # Fixed opening in both arms. No physical contact observation enters this arm.
        return StackRun._open_gripper(self, layer, landing, payload_kg, measure)

    def _landing_target(self, layer, landing):
        self.stage = f"{layer+1}/4  Measure handoff"
        self.capture(force=True)
        held = self.frame.blocks.get(layer)
        lower = self.frame.blocks.get(layer-1)
        event = {"layer": layer+1, "time_s": float(self.data.time), "corrected": False}
        self.events.append(event)
        if held is None or (layer and lower is None):
            event["reason"] = "held tag missing" if held is None else "support tag missing"
            return landing
        tray_xy = np.array([.52, STATION_Y + self.tracker.state(self.data.time)[0]])
        normal = lower.rotation[:, 2] if layer else np.array([0., 0., 1.])
        if normal[2] < .94:
            event["reason"] = "support tilt exceeds guard"
            return landing
        half = BLOCK_WIDTH/2
        face = lower.center+half*normal if layer else np.r_[tray_xy, TABLE_Z]
        grasp = held.center - self.data.site_xpos[self.tcp]
        radius = half*np.abs(normal @ held.rotation).sum()
        height = (normal @ face - normal[:2] @ tray_xy + radius - .001*self.tuning["handoff"]["preload_mm"])/normal[2]
        desired = landing.copy()
        desired[:2] -= np.clip(grasp[:2], -.015, .015)
        desired[2] += np.clip(height - grasp[2] - landing[2], -.016, .016)
        event.update(corrected=True, correction_mm=(1000*(desired-landing)).tolist())
        return desired

    def acceleration_reference(self, s, ds, dds):
        y, dy, ddy = self.motion
        acc = dds*self.segment_delta
        acc[1] += (self.frame_start+self.frame_change*s)*ddy + self.frame_change*(2*ds*dy+dds*y)
        return acc

    def move(self, label, target, duration, *, follow=False, grip=OPEN, payload_kg=0.,
             vertical_stiffness=1000., measure=None):
        self.stage = label
        stage = label.split("  ")[-1]
        if stage == "Match tray motion":
            end = self.data.time + duration + OPEN_LEAD_S
            shift = self.tracker.reversal_shift(self.data.time, end)
            self.transfer_shift = round(np.clip(shift, -self.limit, self.limit)/self.dt)*self.dt
            self.shifts.append(self.transfer_shift)
            duration += self.transfer_shift
        elif stage == "Retract":
            duration -= self.transfer_shift
        steps = ceil(duration/self.dt - 1.e-9)
        self.segment_start = self.data.time
        self.segment_duration = steps*self.dt
        if label == "Post-release motion cycle":
            # The scoring horizon belongs to the evaluator. Only the camera sets
            # the duration of the empty arm's park trajectory.
            self.segment_duration = round(2*np.pi/self.tracker.fit[1]/self.dt)*self.dt
        self.controlled_segment = True
        self.segment_delta = target-self.reference
        self.frame_start = int(self.follow)
        self.frame_change = int(follow)-self.frame_start
        self.yaw_delta = 0.
        for _ in range(steps):
            self.capture()
            self.motion = self.tracker.state(self.data.time) if self.follow or follow else (0., 0., 0.)
            s, ds, _ = self.motion_fraction()
            weight = self.frame_start + self.frame_change*s
            pos = self.reference + s*self.segment_delta
            vel = ds*self.segment_delta
            pos[1] += weight*self.motion[0]
            vel[1] += weight*self.motion[1] + self.frame_change*ds*self.motion[0]
            self._step(pos, vel, grip, payload_kg, vertical_stiffness)
            if measure is not None:
                measure()
            if self.on_step is not None:
                self.on_step(self, label)
        self.reference, self.follow = target, follow
