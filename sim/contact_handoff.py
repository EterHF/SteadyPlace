"""Bounded normal approach and load transfer using camera tracking and arm encoders."""
from functools import partial
from math import isfinite

from sim.contact_transition import ContactPlacement, FINAL_HEIGHT, SERVO_TICK, TOUCH_BUDGET
from sim.workcell import HOLD, OPEN, SETTLE_S


MODES = ("fixed_split", "timed_open", "transfer", "guard", "open_loop", "full")
NAMES = dict(fixed_split="固定分段", timed_open="仅推迟开爪", transfer="仅移交与竖直撤手",
             guard="仅受阻探底", open_loop="无反馈探底加移交", full="受阻探底加移交")
FREE_SEGMENT = .38
PROBE_TIME = TOUCH_BUDGET - FREE_SEGMENT + SETTLE_S
DEPTH = .004
BRAKE_TIME = .040
UNLOAD_TIME = .080
JAW_TIME = .060
NOMINAL_LOAD = .085


def smooth(u):
    u = min(max(u, 0.), 1.)
    return u**3 * (10. - 15.*u + 6.*u*u)


def jaw(elapsed):
    return HOLD + (OPEN - HOLD)*smooth((elapsed - UNLOAD_TIME)/JAW_TIME)


def load(elapsed):
    return NOMINAL_LOAD*(1. - smooth(elapsed/UNLOAD_TIME))


class NormalProbe:
    """Compare encoder motion with the issued trajectory in real time; store a replayable witness."""
    def __init__(self, plane, bias, feedback):
        self.plane = plane
        self.bias = bias if bias is not None and isfinite(bias) else None
        self.feedback = feedback
        self.since = self.latch = self.previous = None

    def reference(self, t):
        speed, accel = 1., 0.
        if self.latch is not None and t > self.latch:
            u = min((t - self.latch)/BRAKE_TIME, 1.)
            t = self.latch + BRAKE_TIME*(u - u**3 + .5*u**4)
            speed = 1. - 3.*u*u + 2.*u**3
            accel = (-6.*u + 6.*u*u)/BRAKE_TIME
        u = min(max(t/PROBE_TIME, 0.), 1.)
        travel = -FINAL_HEIGHT - DEPTH
        v = travel*30.*u*u*(1. - u)**2/PROBE_TIME
        a = travel*60.*u*(1. - u)*(1. - 2.*u)/PROBE_TIME**2
        return self.plane + FINAL_HEIGHT + travel*smooth(u), v*speed, a*speed**2 + v*accel

    def step(self, t, z, vz):
        ref, vref, _ = self.reference(t)
        if self.previous is not None and (t <= self.previous or t - self.previous > 1.5*SERVO_TICK):
            self.since = None
        self.previous = t
        valid = self.bias is not None and z is not None and vz is not None and isfinite(z) and isfinite(vz)
        if self.feedback and self.latch is None:
            if (valid and ref <= self.plane + .004 and z - ref - self.bias >= .001
                    and vz - vref >= -.006):
                if self.since is None:
                    self.since = t
                if t - self.since >= .024 - 1.e-9:
                    self.latch = t
            else:
                self.since = None
        # The current encoder sample is taken before advancing the reference by one servo tick.
        return self.reference(t + SERVO_TICK)


class HandoffPlacement(ContactPlacement):
    def __init__(self, port, *, mode, decisions):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__(port, mode="fixed_split", records=[])
        self.variant = mode
        self.decisions = decisions
        self.probe = None

    def normal_command(self, now):
        t = now - self.current["probe_start_s"]
        z = float(self.sensors.tcp_position[2])
        vz = float(self.sensors.tcp_velocity[2])
        z, vz = z if isfinite(z) else None, vz if isfinite(vz) else None
        self.current["encoder_tape"].append([t, z, vz])
        self.normal = self.probe.step(t, z, vz)
        self.current.update(latch_s=self.probe.latch, end_z_m=self.normal[0])
        return self.normal

    def move(self, stage, target, duration, **opts):
        run = self.issue
        probing = self.variant in ("guard", "open_loop", "full")
        transfer = self.variant in ("transfer", "open_loop", "full")
        if stage == "touch":
            self.current = dict(plane_m=float(target[2]), probe_start_s=None, free_bias_m=None,
                                encoder_tape=[], latch_s=None, end_z_m=None, command_open_s=None)
            self.decisions.append(self.current)
            if probing:
                approach = target.copy()
                approach[2] += FINAL_HEIGHT
                run(stage, approach, FREE_SEGMENT, **opts)
                z = float(self.sensors.tcp_position[2])
                bias = float(z - approach[2]) if isfinite(z) else None
                self.current.update(probe_start_s=self.sensors.now, free_bias_m=bias)
                self.probe = NormalProbe(float(target[2]), bias, self.variant != "open_loop")
                run(stage, target, TOUCH_BUDGET - FREE_SEGMENT, vertical_reference=self.normal_command, **opts)
                return
        if stage == "settle" and probing:
            run(stage, target, duration, vertical_reference=self.normal_command, **opts)
            self.current.update(latch_s=self.probe.latch, end_z_m=self.normal[0])
            return
        if stage == "open":
            target = target.copy()
            if probing:
                target[2] = self.current["end_z_m"]
            self.release_xy = target[:2].copy()
            if transfer:
                opts.update(grip=jaw, payload=load)
            elif self.variant == "timed_open":
                opts.update(grip=lambda t: HOLD if t < UNLOAD_TIME else OPEN,
                            payload=lambda t: NOMINAL_LOAD if t < UNLOAD_TIME else 0.)
            delay = UNLOAD_TIME + SERVO_TICK if transfer else UNLOAD_TIME if self.variant == "timed_open" else 0.
            self.current["command_open_s"] = self.sensors.now + delay
        elif stage == "retract" and transfer:
            target = target.copy()
            target[:2] = self.release_xy
        super().move(stage, target, duration, **opts)


def policy_for(mode, decisions):
    return partial(HandoffPlacement, mode=mode, decisions=decisions)


def replay_probe(decision, mode):
    tape = decision["encoder_tape"]
    if not tape:
        return decision["probe_start_s"] is None
    probe = NormalProbe(decision["plane_m"], decision["free_bias_m"], mode != "open_loop")
    for t, z, vz in tape:
        end, _, _ = probe.step(t, z, vz)
    return probe.latch == decision["latch_s"] and end == decision["end_z_m"]
