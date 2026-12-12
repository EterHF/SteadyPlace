"""The same pick and place cycle runs until the received images indicate an empty feeder."""

from statistics import median

import numpy as np

from sim.calibration import (
    DESCEND_S,
    HOLD,
    OPEN_S,
    RETRACT_S,
    SETTLE_S,
    TABLE_Z,
    TOUCHDOWN_S,
    TRAY_XY,
)
from sim.vision import LocalTrayMotion, TrackingLost

TOUCH_BUDGET = 0.80
FINAL_HEIGHT = 0.008
SERVO_TICK = 0.002


def visible_offsets(vision, support, now):
    """Along-rail support displacement relative to the tray in each delivered frame."""
    points = []
    for sample in vision.history:
        if not 0 <= now - sample.stamp <= 0.40 or sample.view.displacement is None:
            continue
        tray_xy = TRAY_XY + [0.0, sample.view.displacement]
        held_top = sample.tcp + sample.rot @ np.array([0.0, 0.0, -vision.held_half])
        candidates = [
            top
            for top, _ in sample.view.blocks
            if abs(top[2] - support.center[2]) <= 0.014
            and np.linalg.norm(top[:2] - tray_xy) <= 0.090
            and np.linalg.norm(top - held_top) >= 0.040
        ]
        if len(candidates) == 1:
            points.append([sample.stamp, float(candidates[0][1] - tray_xy[1])])
    return points


def velocity_estimate(now, pad, points, tray_v, tcp_v):
    """Return an along-rail relative velocity plus its observation source."""
    drift, source = 0.0, "visible_tray" if pad else "tray_proxy"
    points = sorted((t, y) for t, y in points if 0 <= now - t <= 0.40)
    if not pad and len(points) >= 2 and now - points[-1][0] <= 0.25:
        slopes = [
            (b[1] - a[1]) / (b[0] - a[0])
            for i, a in enumerate(points)
            for b in points[i + 1 :]
            if b[0] - a[0] >= 0.075
        ]
        if slopes:
            slope = median(slopes)
            if abs(slope) <= 0.040 and median(abs(s - slope) for s in slopes) <= 0.015:
                drift, source = slope, "support_and_tray"
    return float(tcp_v - (tray_v + drift)), source


class Port:
    """Only robot FK, the delivered-camera estimator and a motion command cross this boundary."""

    def __init__(self, vision, clock, rotation, move, *, tcp_velocity=None, tcp_position=None):
        self.vision = vision
        self._clock = clock
        self._rotation = rotation
        self.move = move
        self._tcp_velocity = tcp_velocity
        self._tcp_position = tcp_position

    @property
    def now(self):
        return self._clock()

    @property
    def wrist_rotation(self):
        return self._rotation()

    @property
    def tcp_velocity(self):
        if self._tcp_velocity is None:
            raise RuntimeError("Encoder velocity is unavailable on this port")
        return self._tcp_velocity()

    @property
    def tcp_position(self):
        if self._tcp_position is None:
            raise RuntimeError("Encoder position is unavailable on this port")
        return self._tcp_position()


INSPECT = np.array([0.415, -0.065, 0.415])


class EndJob(Exception):
    pass


class BlindStop(Exception):
    pass


class PackageCentering:
    active_view = False

    def __init__(self, port):
        self.port = port
        self.rechecks = 0

    def inspect_feeder(self):
        p = self.port
        for attempt in range(4 if self.active_view else 1):
            if attempt:
                self.rechecks += 1
                p.move("observe", INSPECT, 0.10)
            status, source = p.vision.feeder(p.now)
            if status == "empty":
                raise EndJob
            surface = p.vision.surface(p.now)
            if status == "loaded" and surface is not None:
                return source, surface
        raise BlindStop("support_unobservable" if status == "loaded" else "feeder_unobservable")

    def inspect_support(self, surface, above):
        p = self.port
        seen = p.vision.surface(p.now, surface, exclude_gripper=True)
        if seen is not None:
            return seen
        if not self.active_view or 0 <= p.now - surface.stamp <= LocalTrayMotion.max_age_s:
            return surface
        # Move away from the camera at travel height, then return before descending.
        self.rechecks += 1
        peek = above + [-0.065, 0, 0]
        for target, duration in ((peek, 0.34), (peek, 0.18), (above, 0.30)):
            p.move("follow", target, duration, follow=True, grip=HOLD, payload=0.085)
            updated = p.vision.surface(p.now, surface, exclude_gripper=True)
            if updated is not None:
                surface = updated
        # alignment() still rejects stale estimates, including failed retries.
        return surface

    def pickup_geometry(self, source):
        half = 0.5 * (float(source[2]) - TABLE_Z)
        self.port.vision.held_half = half
        return np.r_[source[:2], TABLE_Z + half], half

    def alignment(self, vision, support, now, grip, available):
        age = now - support.stamp
        if not 0 <= age <= LocalTrayMotion.max_age_s:
            raise BlindStop("support_observation_expired")
        vision.motion.state(now)  # Refuse an expired estimate before issuing the descent.
        return np.clip(support.center[:2] - grip[:2], -0.018, 0.018)

    def pickup_and_place(self):
        p = self.port
        vision = p.vision
        source, surface = self.inspect_feeder()
        if not TABLE_Z - 0.01 <= surface.center[2] <= 0.59:
            raise BlindStop("outside_workspace")
        source, half_height = self.pickup_geometry(source)
        yaw = 0.0
        local = np.r_[TRAY_XY + surface.center[:2], surface.center[2] + half_height - 0.0007]
        above = local + [0, 0, 0.084]
        lift = source.copy()
        lift[2] = max(0.27, above[2])
        p.move("approach", source + [0, 0, 0.083], 0.78)
        p.move("approach", source, 0.56)
        p.move("grip", source, 0.32, grip=HOLD)
        since = p.now + 0.10
        p.move("lift", lift, 0.60, grip=HOLD, payload=0.085)
        unobstructed = vision.surface(p.now, surface, exclude_gripper=True)
        if unobstructed is not None:
            surface = unobstructed
        p.move("follow", above, 1.08, follow=True, grip=HOLD, payload=0.085, yaw=yaw)
        support = self.inspect_support(surface, above)
        now = p.now
        grip, available = vision.grip_offset(now, since, p.wrist_rotation)
        xy = self.alignment(vision, support, now, grip, available)
        place = np.r_[TRAY_XY + xy, support.center[2] + half_height - 0.0007 - grip[2]]
        kw = dict(follow=True, grip=HOLD, payload=0.085, yaw=yaw)
        p.move("descend", place + [0, 0, 0.023], DESCEND_S, **kw)
        p.move("touch", place, TOUCHDOWN_S, soft=True, **kw)
        p.move("settle", place, SETTLE_S, soft=True, **kw)
        p.move("open", place, OPEN_S, follow=True, yaw=yaw, soft=True)
        p.move("retract", above, RETRACT_S, follow=True, yaw=yaw)
        p.move("inspect", INSPECT, 0.72)
        p.move("observe", INSPECT, 0.32)
        return dict(support_z_m=float(support.center[2]), command_xy_m=xy.tolist())


def place_until_empty(port, policy_type):
    planner = policy_type(port)
    events = []
    stop = "visual_no_progress"
    port.move("inspect", INSPECT, 0.82)
    port.move("observe", INSPECT, 0.36)
    last_surface = None
    last_change = port.now
    try:
        while True:
            e = planner.pickup_and_place()
            events.append(e)
            if last_surface is None or abs(e["support_z_m"] - last_surface) > 0.015:
                last_surface = e["support_z_m"]
                last_change = port.now
            elif port.now - last_change > 22.0:
                break
            if port.now > 300.0:  # equipment watchdog, also active for an intermittent collapsed feeder
                stop = "equipment_timeout"
                break
    except EndJob:
        stop = "visible_empty"
    except (BlindStop, TrackingLost) as exc:
        stop = str(exc)
    return events, stop, port.now
