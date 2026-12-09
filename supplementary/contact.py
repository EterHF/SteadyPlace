"""Two non-learning controls with the same visual tracker and movement budget."""

from math import expm1, isfinite
from statistics import median

from sim.calibration import HOLD, OPEN, SETTLE_S
from sim.placement import (
    FINAL_HEIGHT,
    SERVO_TICK,
    TOUCH_BUDGET,
    PackageCentering,
    Port,
    velocity_estimate,
    visible_offsets,
)

UNLOAD_TIME, JAW_TIME, NOMINAL_LOAD = 0.080, 0.060, 0.085
WINDOW, LIMIT = 0.032, 0.001
USUAL_GAIN, SOFT_GAIN = 620.0, 240.0
ALPHA = -expm1(-SERVO_TICK / 0.025)
FADE_TICKS = round(0.040 / SERVO_TICK)


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u**3 * (10.0 - 15.0 * u + 6.0 * u * u)


def jaw(elapsed):
    return HOLD + (OPEN - HOLD) * smooth((elapsed - UNLOAD_TIME) / JAW_TIME)


def load(elapsed):
    return NOMINAL_LOAD * (1.0 - smooth(elapsed / UNLOAD_TIME))


def choose_offset(samples, plane, bias):
    """Positive offset lifts the reference; all distances and velocities are in SI units."""
    valid = [
        (t, z, v)
        for t, z, v in samples
        if 0 <= t < WINDOW - 1.0e-8 and z is not None and v is not None and isfinite(z) and isfinite(v)
    ]
    if (
        bias is None
        or not isfinite(bias)
        or len(valid) < 12
        or valid[-1][0] < WINDOW - 0.004 - 1.0e-8
        or any(not 0 < b[0] - a[0] <= 0.004 + 1.0e-8 for a, b in zip(valid, valid[1:]))
    ):
        return 0.0, "missing"
    if median(abs(v) for _, _, v in valid) > 0.010:
        return 0.0, "moving"
    error = median(z - plane - bias for _, z, _ in valid)
    return max(-LIMIT, min(LIMIT, 2.0 * (error - 0.00035))), "encoders"


def finite(value):
    return value is not None and isfinite(value)


def visual_packet(vision, support, now):
    """Current optical fit from delivered images, plus independently visible support offsets."""
    motion = vision.motion
    stamp = float(motion.samples[-1][0]) if motion.samples else None
    valid = finite(stamp) and 0 <= now - stamp <= motion.max_age_s and motion.coefficients is not None
    pad = bool(support.on_tray)
    return dict(
        stamp=stamp if valid else None,
        coefficients=[float(x) for x in motion.coefficients] if valid else [],
        pad=pad,
        points=[] if pad else visible_offsets(vision, support, now),
    )


def feedback_targets(plane, bias, z, vy, now, packet):
    gap = z - bias - plane if finite(bias) and finite(z) else None
    weight = smooth((gap - 0.001) / 0.007) if gap is not None else 0.0
    gain = SOFT_GAIN + (USUAL_GAIN - SOFT_GAIN) * weight
    t, coeff = packet["stamp"], packet["coefficients"]
    if not (
        finite(t)
        and 0 <= now - t <= 0.40
        and len(coeff) in (4, 5)
        and finite(vy)
        and all(map(finite, coeff))
    ):
        return gain, 0.0
    dt = now - t
    q = coeff[4] if len(coeff) == 5 else 0.0
    tray_v = coeff[1] + dt * (2 * coeff[2] + dt * (3 * coeff[3] + 4 * dt * q))
    relative, source = velocity_estimate(now, packet["pad"], packet["points"], tray_v, vy)
    damping = 12.0 if source == "tray_proxy" else 24.0
    return gain, min(0.60, max(-0.60, -damping * relative))


class ContactPlacement(PackageCentering):
    def __init__(self, port, *, mode):
        self.sensors = port
        self.coupled = mode == "coupled"
        super().__init__(Port(port.vision, lambda: port.now, lambda: port.wrist_rotation, self.move))

    def alignment(self, vision, support, now, grip, available):
        self.support = support
        return super().alignment(vision, support, now, grip, available)

    def command(self, now):
        if self.tick % 5 == 0:
            p = self.sensors
            stamp = next((s.stamp for s in reversed(p.vision.history) if s.stamp <= now), None)
            if stamp != self.last_stamp:
                self.packet = visual_packet(p.vision, self.support, now)
                self.last_stamp = stamp
            self.target_gain, self.target_acc = feedback_targets(
                self.plane, self.bias, float(p.tcp_position[2]), float(p.tcp_velocity[1]), now, self.packet
            )
        self.gain += ALPHA * (self.target_gain - self.gain)
        self.acc += ALPHA * (self.target_acc - self.acc)
        fade = 1.0 if self.end is None else smooth((self.end - self.tick - 1) / FADE_TICKS)
        self.tick += 1
        return USUAL_GAIN + fade * (self.gain - USUAL_GAIN), fade * self.acc

    def settling(self, now):
        t = now - self.start
        if t < WINDOW - 1.0e-8:
            p = self.sensors
            self.samples.append((t, float(p.tcp_position[2]), float(p.tcp_velocity[2])))
            return self.plane, 0.0, 0.0
        if self.shift is None:
            self.shift, _ = choose_offset(self.samples, self.plane, self.bias)
        duration = SETTLE_S - WINDOW
        u = min(1.0, max(0.0, (t + SERVO_TICK - WINDOW) / duration))
        return (
            self.plane + self.shift * smooth(u),
            self.shift * 30.0 * u * u * (1.0 - u) ** 2 / duration,
            self.shift * 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u) / duration**2,
        )

    def move(self, stage, target, duration, **options):
        p = self.sensors
        if stage == "touch":
            first = 0.30 if self.coupled else 0.38
            approach = target + [0.0, 0.0, FINAL_HEIGHT]
            p.move(stage, approach, first, **options)
            duration = TOUCH_BUDGET - first
            if self.coupled:
                self.plane = float(target[2])
                self.bias = float(p.tcp_position[2] - approach[2])
                self.tick, self.end, self.last_stamp = 0, None, object()
                self.gain, self.acc = USUAL_GAIN, 0.0
        if self.coupled:
            if stage in ("touch", "settle", "open"):
                options["contact_control"] = self.command
            if stage == "settle":
                self.start, self.samples, self.shift = p.now, [], None
                options["vertical_reference"] = self.settling
            elif stage == "open":
                self.end = self.tick + round(duration / SERVO_TICK)
                self.release_xy = target[:2].copy()
                target = target.copy()
                target[2] = self.plane + self.shift
                options.update(grip=jaw, payload=load)
            elif stage == "retract":
                target = target.copy()
                target[:2] = self.release_xy
        p.move(stage, target, duration, **options)
