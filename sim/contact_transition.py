"""Contact approach and jaw opening using only delivered images and arm encoders."""
from statistics import median

import numpy as np

from sim.anonymous_station import Port
from sim.anonymous_vision import TRAY_XY
from sim.household_vision import PackageCentering
from sim.visual_perception import TrackingLost
from sim.workcell import HOLD, OPEN


MODES = ("baseline", "ramp", "slow", "fixed_split", "adaptive", "combined")
TOUCH_BUDGET = .80
FINAL_HEIGHT = .008
OPEN_RAMP = .16
SERVO_TICK = .002


def jaw_command(elapsed):
    u = min(max(elapsed / OPEN_RAMP, 0.), 1.)
    return HOLD + (OPEN - HOLD) * u * u * (3. - 2. * u)


def visible_offsets(vision, support, now):
    """Along-rail support displacement relative to the tray in each delivered frame."""
    points = []
    for sample in vision.history:
        if not 0 <= now - sample.stamp <= .40 or sample.view.displacement is None:
            continue
        tray_xy = TRAY_XY + [0., sample.view.displacement]
        held_top = sample.tcp + sample.rot @ np.array([0., 0., -vision.held_half])
        candidates = [top for top, _ in sample.view.blocks
                      if abs(top[2] - support.center[2]) <= .014
                      and np.linalg.norm(top[:2] - tray_xy) <= .090
                      and np.linalg.norm(top - held_top) >= .040]
        if len(candidates) == 1:
            points.append([sample.stamp, float(candidates[0][1] - tray_xy[1])])
    return points


def velocity_estimate(now, pad, points, tray_v, tcp_v):
    """Return an along-rail relative velocity plus its observation source."""
    drift, source = 0., "visible_tray" if pad else "tray_proxy"
    points = sorted((t, y) for t, y in points if 0 <= now - t <= .40)
    if not pad and len(points) >= 2 and now - points[-1][0] <= .25:
        slopes = [(b[1] - a[1]) / (b[0] - a[0]) for i, a in enumerate(points)
                  for b in points[i + 1:] if b[0] - a[0] >= .075]
        if slopes:
            slope = median(slopes)
            if abs(slope) <= .040 and median(abs(s - slope) for s in slopes) <= .015:
                drift, source = slope, "support_and_tray"
    return float(tcp_v - (tray_v + drift)), source


def final_duration(relative_speed):
    """Keep the total contact approach fixed, allocate more time to its last 8 mm."""
    return .34 + .16 * min(abs(relative_speed) / .040, 1.)


class ContactPlacement(PackageCentering):
    def __init__(self, port, *, mode, records):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.records = records
        self.sensors = port
        super().__init__(Port(port.vision, lambda: port.now, lambda: port.wrist_rotation,
                              self.move, tcp_velocity=lambda: port.tcp_velocity))

    def alignment(self, vision, support, now, grip, available):
        answer = super().alignment(vision, support, now, grip, available)
        self.support = support
        return answer

    def measure(self, stage):
        p = self.sensors
        now, pad = p.now, bool(self.support.on_tray)
        points = [] if pad else visible_offsets(p.vision, self.support, now)
        tcp_v = float(p.tcp_velocity[1])
        try:
            tray_v = float(p.vision.motion.state(now)[1])
            dv, source = velocity_estimate(now, pad, points, tray_v, tcp_v)
        except TrackingLost:
            tray_v, dv, source = None, None, "unavailable"
        record = dict(stage=stage, time_s=now,
                      tray_stamp=p.vision.motion.samples[-1][0] if p.vision.motion.samples else None,
                      bare_pad=pad, points=points, tray_v=tray_v, tcp_v=tcp_v,
                      relative_m_s=dv, source=source)
        self.records.append(record)
        return record

    def issue(self, stage, target, duration, **options):
        return self.sensors.move(stage, target, duration, **options)

    def move(self, stage, target, duration, **options):
        run = self.issue
        if stage == "touch":
            record = self.measure(stage)
            if self.mode in ("fixed_split", "adaptive", "combined"):
                dv = record["relative_m_s"]
                final = .42 if self.mode == "fixed_split" else (.50 if dv is None else final_duration(dv))
                record["final_requested_s"] = final
                # Quantize the two segments jointly so their tick counts sum to 400.
                first_ticks = round((TOUCH_BUDGET - final) / SERVO_TICK)
                run(stage, target + [0., 0., FINAL_HEIGHT], first_ticks * SERVO_TICK, **options)
                duration = (round(TOUCH_BUDGET / SERVO_TICK) - first_ticks) * SERVO_TICK
            elif self.mode == "slow":
                duration = TOUCH_BUDGET
        elif stage == "open":
            self.measure(stage)
            if self.mode in ("ramp", "combined"):
                options["grip"] = jaw_command
        run(stage, target, duration, **options)
