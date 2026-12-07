"""One-way evaluator of the load path before physical separation from the fingers."""
from functools import partial

import cv2
import numpy as np

from sim.anonymous_station import place_until_empty
from sim.capacity_trials import paired_transport
from sim.contact_handoff import policy_for, replay_probe
from sim.contact_scoring import ScoredContactCell


class HandoffScorer(ScoredContactCell):
    def __init__(self, job):
        super().__init__(job)
        self.interface_tapes = []

    def begin_measure(self, stage):
        super().begin_measure(stage)
        if stage == "grip" and self.active is not None:
            self.interface_tapes.append([])

    def score_motion(self, stage):
        super().score_motion(stage)
        if self.active is None or stage not in ("descend", "touch", "settle", "open", "retract"):
            return
        i = self.sequence.index(self.active)
        support = self.supports[0] if i == 0 else self.cubes[self.sequence[i-1]]
        normal = self.normal(self.cubes[self.active], support)
        finger = stage in ("open", "retract") and self.finger_contact()
        self.interface_tapes[-1].append((float(self.data.time), normal, finger))


def preceding_load(trace, instant, weight, dt):
    if instant is None or not len(trace):
        return None
    # Ten consecutive 2 ms samples strictly before detachment; the unloaded sample is excluded.
    end = np.searchsorted(trace[:, 0], instant - 1.e-8)
    window = trace[max(0, end-10):end]
    if (len(window) != 10 or abs(window[-1, 0] + dt - instant) > 1.e-7
            or np.max(np.abs(np.diff(window[:, 0]) - dt)) > 1.e-7):
        return None
    fraction = float(np.mean(window[:, 1])/weight)
    return dict(sustained=bool(np.all(window[:, 1] > .05)), load_fraction=fraction,
                half_weight=bool(fraction >= .5))


def simulate(spec, *, make_policy=policy_for, verify=replay_probe):
    cv2.setNumThreads(1)
    decisions = []
    cell = HandoffScorer(spec["job"])
    try:
        cell.camera_profile["ms"] = spec["delay_ms"]
        control = partial(place_until_empty, policy_type=make_policy(spec["mode"], decisions))
        result = paired_transport(cell, control, [2*cell.part_half_height(i) for i in cell.sequence])
        if not all(verify(d, spec["mode"]) for d in decisions):
            raise ValueError("Encoder replay changed a motion decision")
        for i, (score, attempt, samples) in enumerate(zip(cell.release_scores, cell.attempts,
                                                          cell.interface_tapes, strict=True)):
            trace = np.asarray(samples)
            d = decisions[i] if i < len(decisions) else {}
            off = score["off"]["time_s"] if score["off"] else None
            gate = d["probe_start_s"] + d["latch_s"] if d.get("latch_s") is not None else None
            weight = cell.model.body_mass[cell.blocks[attempt["id"]]] * abs(cell.model.opt.gravity[2])
            before_off = preceding_load(trace, off, weight, cell.dt)
            before_gate = preceding_load(trace, gate, weight, cell.dt)
            again = None
            if off is not None and len(trace) and trace[-1, 0] - off >= .020:
                again = bool(np.any(trace[trace[:, 0] >= off + .010 - 1.e-8, 2]))
            score.update(first_peak_n=attempt["actual_peak_n"], actual_touch_s=attempt["actual_touch_s"],
                         intended_first_touch_s=attempt["first_touch_s"], before_off=before_off,
                         before_gate=before_gate, finger_recontact=again, gate_s=gate,
                         issued_open_s=d.get("command_open_s"))
        return dict(spec=spec, job=spec["job"], mode=spec["mode"], delay_ms=spec["delay_ms"],
                    decisions=decisions, release_scores=cell.release_scores, **result)
    finally:
        cell.close()


def contact_rollout(spec):
    if spec["mode"]=="fixed_split":
        return simulate(spec)
    if spec["mode"]=="relief":
        from sim.light_handoff import light_policy, replay_light
        return simulate(spec,make_policy=light_policy,verify=replay_light)
    from sim.precontact_control import precontact_policy, replay_precontact
    return simulate(spec,make_policy=precontact_policy,verify=replay_precontact)
