"""Small normal correction during the original settling interval, before load transfer."""
from functools import partial
from math import isfinite
from statistics import median

from sim.contact_handoff import (FINAL_HEIGHT, FREE_SEGMENT, HandoffPlacement, SERVO_TICK,
                                TOUCH_BUDGET, smooth)
from sim.workcell import SETTLE_S


LIGHT_MODES = ("shallow", "relief")
LIGHT_NAMES = dict(shallow="固定浅探加移交", relief="轻触卸压加移交")
WINDOW = .032
LIMIT = .001


def choose_offset(samples, plane, bias, feedback):
    """Positive offset lifts the reference; all distances and velocities are in SI units."""
    if not feedback:
        return -.00070, "fixed"
    valid = [(t,z,v) for t,z,v in samples if 0 <= t < WINDOW - 1.e-8 and z is not None
             and v is not None and isfinite(z) and isfinite(v)]
    if (bias is None or not isfinite(bias) or len(valid)<12 or valid[-1][0] < WINDOW-.004-1.e-8
            or any(not 0 < b[0]-a[0] <= .004+1.e-8 for a,b in zip(valid,valid[1:]))):
        return 0., "missing"
    if median(abs(v) for _,_,v in valid) > .010:
        return 0., "moving"
    error = median(z - plane - bias for _,z,_ in valid)
    return max(-LIMIT,min(LIMIT,2.*(error-.00035))), "encoders"


class LightHandoff(HandoffPlacement):
    free_segment = FREE_SEGMENT

    def __init__(self, port, *, mode, decisions):
        if mode not in LIGHT_MODES:
            raise ValueError(mode)
        super().__init__(port, mode="transfer", decisions=decisions)
        self.feedback = mode == "relief"

    def settling_command(self, now):
        diary = self.current["relief"]
        t = now - diary["start_s"]
        plane = self.current["plane_m"]
        if t < WINDOW - 1.e-8:
            z,v = float(self.sensors.tcp_position[2]),float(self.sensors.tcp_velocity[2])
            diary["samples"].append([t,z if isfinite(z) else None,v if isfinite(v) else None])
            return plane,0.,0.
        if diary["offset_m"] is None:
            diary["offset_m"],diary["source"] = choose_offset(diary["samples"],plane,
                                                       self.current["free_bias_m"],self.feedback)
        duration = SETTLE_S-WINDOW
        u = min(1.,max(0.,(t+SERVO_TICK-WINDOW)/duration))
        shift = diary["offset_m"]
        return (plane+shift*smooth(u), shift*30.*u*u*(1.-u)**2/duration,
                shift*60.*u*(1.-u)*(1.-2.*u)/duration**2)

    def move(self, stage, target, duration, **opts):
        run = self.issue
        if stage == "touch":
            approach = target.copy()
            approach[2] += FINAL_HEIGHT
            self.current = dict(plane_m=float(target[2]), probe_start_s=None, free_bias_m=None,
                                encoder_tape=[], latch_s=None, end_z_m=None, command_open_s=None,
                                relief=dict(start_s=None, samples=[], offset_m=None, source=None))
            self.decisions.append(self.current)
            run(stage,approach,self.free_segment,**opts)
            z = float(self.sensors.tcp_position[2])
            self.current["free_bias_m"] = float(z-approach[2]) if isfinite(z) else None
            run(stage,target,TOUCH_BUDGET-self.free_segment,**opts)
            return
        if stage == "settle":
            self.current["relief"]["start_s"] = self.sensors.now
            run(stage,target,duration,vertical_reference=self.settling_command,**opts)
            self.current["end_z_m"] = self.current["plane_m"] + self.current["relief"]["offset_m"]
            return
        if stage == "open":
            target = target.copy()
            target[2] = self.current["end_z_m"]
        super().move(stage,target,duration,**opts)


def light_policy(mode, decisions):
    return partial(LightHandoff, mode=mode, decisions=decisions)


def replay_light(d, mode):
    log = d["relief"]
    if log["offset_m"] is None:
        return d["command_open_s"] is None
    choice = choose_offset(log["samples"],d["plane_m"],d["free_bias_m"],mode=="relief")
    return choice == (log["offset_m"],log["source"])
