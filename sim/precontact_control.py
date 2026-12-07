"""Normal compliance and tangential velocity feedback from the robot's sensor port."""
from functools import partial
from hashlib import sha256
from math import expm1, isfinite
from struct import pack

from sim.contact_handoff import SERVO_TICK, smooth
from sim.contact_transition import velocity_estimate, visible_offsets
from sim.light_handoff import LightHandoff, replay_light

MODES = ("paced", "constant_soft", "normal", "tangent", "coupled")
NAMES = dict(fixed_split="固定分段", relief="旧轻触卸压", paced="仅重分配下降时间",
             constant_soft="固定低增益", normal="间隙调柔顺", tangent="沿轨速度反馈",
             coupled="间隙调柔顺＋沿轨速度反馈")
USUAL_GAIN = 620.
SOFT_GAIN = 240.
ALPHA = -expm1(-SERVO_TICK / .025)
SAMPLE_TICKS = 5
FADE_TICKS = round(.040 / SERVO_TICK)


def finite(value):
    return value is not None and isfinite(value)


def visual_packet(vision, support, now):
    """Current optical fit from delivered images, plus independently visible support offsets."""
    motion = vision.motion
    stamp = float(motion.samples[-1][0]) if motion.samples else None
    valid = finite(stamp) and 0 <= now - stamp <= motion.max_age_s and motion.coefficients is not None
    pad = bool(support.on_tray)
    return dict(stamp=stamp if valid else None,
                coefficients=[float(x) for x in motion.coefficients] if valid else [],
                pad=pad, points=[] if pad else visible_offsets(vision, support, now))


def feedback_targets(mode, plane, bias, z, vy, now, packet):
    gain, acceleration = USUAL_GAIN, 0.
    if mode == "constant_soft":
        gain = SOFT_GAIN
    elif mode in ("normal", "coupled"):
        gap = z - bias - plane if finite(bias) and finite(z) else None
        weight = smooth((gap - .001) / .007) if gap is not None else 0.
        gain = SOFT_GAIN + (USUAL_GAIN - SOFT_GAIN) * weight
    source = "inactive"
    if mode in ("tangent", "coupled"):
        source = "unavailable"
        t, coeff = packet["stamp"], packet["coefficients"]
        if finite(t) and 0 <= now-t <= .40 and len(coeff) in (4,5) and finite(vy) and all(map(finite,coeff)):
            dt = now-t
            q = coeff[4] if len(coeff)==5 else 0.
            tray_v = coeff[1]+dt*(2*coeff[2]+dt*(3*coeff[3]+4*dt*q))
            relative, source = velocity_estimate(now,packet["pad"],packet["points"],tray_v,vy)
            damping = 12. if source == "tray_proxy" else 24.
            acceleration = min(.60, max(-.60, -damping*relative))
    return gain, acceleration, source


class FilteredCommands:
    def __init__(self):
        self.gain, self.acc = USUAL_GAIN, 0.
        self.target_gain, self.target_acc = self.gain, self.acc
        self.digest = sha256()

    def step(self, fade):
        self.gain += ALPHA*(self.target_gain-self.gain)
        self.acc += ALPHA*(self.target_acc-self.acc)
        gain, acc = USUAL_GAIN + fade*(self.gain-USUAL_GAIN), fade*self.acc
        self.digest.update(pack("!dd", gain, acc))
        return gain, acc


class PrecontactPlacement(LightHandoff):
    free_segment = .30

    def __init__(self, port, *, mode, decisions):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__(port, mode="relief", decisions=decisions)
        self.control_mode = mode

    def issue(self, stage, target, duration, **options):
        if stage not in ("touch","settle","open"):
            return super().issue(stage,target,duration,**options)
        if stage == "touch" and "approach" not in self.current:
            self.current["approach"] = dict(free_start_s=self.sensors.now, start_s=None, ticks=0,
                    open_end_tick=None, packets=[], samples=[], first_gain_s=None, first_rail_s=None,
                    digest=sha256().hexdigest())
            return super().issue(stage,target,duration,**options)
        log = self.current["approach"]
        if stage == "touch":
            self.filter = FilteredCommands()
            self.last_stamp = object()
            log["start_s"] = self.sensors.now
        elif stage == "open":
            log["open_end_tick"] = log["ticks"] + round(duration/SERVO_TICK)
        try:
            return super().issue(stage,target,duration,contact_control=self.command,**options)
        finally:
            log["digest"] = self.filter.digest.hexdigest()

    def command(self, now):
        log = self.current["approach"]
        tick = log["ticks"]
        if tick % SAMPLE_TICKS == 0:
            port = self.sensors
            stamp = next((s.stamp for s in reversed(port.vision.history) if s.stamp <= now),None)
            if stamp != self.last_stamp:
                log["packets"].append(visual_packet(port.vision,self.support,now))
                self.last_stamp = stamp
            z, vy = float(port.tcp_position[2]), float(port.tcp_velocity[1])
            z, vy = z if finite(z) else None, vy if finite(vy) else None
            gain, acc, source = feedback_targets(self.control_mode,self.current["plane_m"],
                    self.current["free_bias_m"],z,vy,now,log["packets"][-1])
            self.filter.target_gain, self.filter.target_acc = gain, acc
            log["samples"].append([tick,now,z,vy,len(log["packets"])-1,source])
        end = log["open_end_tick"]
        fade = 1. if end is None else smooth((end-tick-1)/FADE_TICKS)
        gain, acc = self.filter.step(fade)
        if log["first_gain_s"] is None and USUAL_GAIN-gain >= .10*(USUAL_GAIN-SOFT_GAIN):
            log["first_gain_s"] = now
        if log["first_rail_s"] is None and abs(acc) >= .05:
            log["first_rail_s"] = now
        log["ticks"] += 1
        return gain, acc


def precontact_policy(mode, decisions):
    return partial(PrecontactPlacement, mode=mode, decisions=decisions)


def replay_precontact(d, mode):
    if not replay_light(d,"relief"):
        return False
    a = d["approach"]
    if [s[0] for s in a["samples"]] != list(range(0,a["ticks"],SAMPLE_TICKS)):
        return False
    filt = FilteredCommands()
    for tick in range(a["ticks"]):
        if tick % SAMPLE_TICKS == 0:
            _, now, z, vy, index, source = a["samples"][tick//SAMPLE_TICKS]
            pkt = a["packets"][index]
            if pkt["stamp"] is not None and pkt["stamp"] > now:
                return False
            gain,acc,replayed_source = feedback_targets(mode,d["plane_m"],d["free_bias_m"],z,vy,now,pkt)
            if replayed_source != source:
                return False
            filt.target_gain, filt.target_acc = gain, acc
        end = a["open_end_tick"]
        fade = 1. if end is None else smooth((end-tick-1)/FADE_TICKS)
        filt.step(fade)
    return filt.digest.hexdigest() == a["digest"]
