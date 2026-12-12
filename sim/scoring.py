"""Independent ground-truth instrumentation. The robot sensor port never exposes these values."""

import mujoco as mj
import numpy as np

from sim.calibration import OPEN, TABLE_Z
from sim.environment import PackageCell
from sim.placement import INSPECT
from sim.vision import TrackingLost


class ScoredContactCell(PackageCell):
    def __init__(self, job):
        super().__init__(job)
        self.review = None
        self.withdrawal = {}
        self.release_scores = []
        self.active = None
        self.attempts = []
        self.watch_return = False
        self.lost_stage = None

    def move_to(self, stage, *args, **kwargs):
        super().move_to(stage, *args, **kwargs)
        if stage == "retract":
            self.active = None
            if self.review is not None:
                self.withdrawal = self.review(self)

    def finger_contact(self):
        geom = self.cubes[self.active]
        bodies = self.model.geom_bodyid
        for c in self.data.contact:
            if c.dist > 0.0:
                continue
            if c.geom1 == geom and bodies[c.geom2] in self.fingers:
                return True
            if c.geom2 == geom and bodies[c.geom1] in self.fingers:
                return True
        return False

    def interface_offset(self):
        index = self.sequence.index(self.active)
        body = self.blocks[self.active]
        upper = (
            self.data.xpos[body]
            - self.part_half_height(self.active) * self.data.xmat[body].reshape(3, 3)[:, 2]
        )
        if index:
            other = self.sequence[index - 1]
            lower_body = self.blocks[other]
            lower = (
                self.data.xpos[lower_body]
                + self.part_half_height(other) * self.data.xmat[lower_body].reshape(3, 3)[:, 2]
            )
        else:
            geom = self.supports[0]
            lower = (
                self.data.geom_xpos[geom]
                + self.model.geom_size[geom, 2] * self.data.geom_xmat[geom].reshape(3, 3)[:, 2]
            )
        return float(upper[1] - lower[1])

    def begin_measure(self, stage):
        if self.watch_return and stage == "inspect":
            # Reset on each return. Only the final return is kept for post-hoc analysis.
            self.lost_stage = None
            self.order_ids = [self.blocks[i] for i in self.sequence]
            self.min_gap = self.order_clearance()
        if stage == "grip" and self.loaded is not None:
            self.active = self.loaded
            self.attempts.append(
                dict(
                    id=self.active,
                    grasped=False,
                    lift_mm=0.0,
                    actual_touch_s=None,
                    actual_peak_n=None,
                    supported=False,
                )
            )
            self.release_scores.append(dict(off=None, early_slip_mm=None))
            self.no_contact = None
        elif stage == "open" and self.active is not None:
            self.release_scores[-1]["held_at_open"] = self.finger_contact()

    def score_motion(self, stage):
        if self.watch_return and stage in ("inspect", "observe") and self.lost_stage is None:
            if np.any(np.diff(self.data.xpos[self.order_ids, 2]) <= self.min_gap):
                self.lost_stage = stage
        if self.active is None:
            return
        self.score_attempt(stage)
        row = self.release_scores[-1]
        if stage not in ("open", "retract") or not row.get("held_at_open"):
            return
        now = float(self.data.time)
        if row["off"] is None:
            if self.finger_contact():
                self.no_contact = None
                return
            if self.no_contact is None:
                self.no_contact = dict(time_s=now, center_offset_y_m=self.interface_offset())
                self.window_max = 0.0
            elapsed = now - self.no_contact["time_s"]
            origin = self.no_contact
            if elapsed >= 0.010 - 1.0e-9:
                row["off"] = origin
        else:
            origin = row["off"]
            elapsed = now - origin["time_s"]
        if row["early_slip_mm"] is None:
            self.window_max = max(
                self.window_max, 1000 * abs(self.interface_offset() - origin["center_offset_y_m"])
            )
            if elapsed >= 0.20 - 1.0e-9:
                row["early_slip_mm"] = float(self.window_max)

    def normal(self, geom, other):
        total = 0.0
        for i, contact in enumerate(self.data.contact):
            if (contact.geom1 == geom and contact.geom2 == other) or (
                contact.geom2 == geom and contact.geom1 == other
            ):
                mj.mj_contactForce(self.model, self.data, i, self.force)
                total += self.force[0]
        return total

    def score_attempt(self, stage):
        i = self.active
        m = self.attempts[-1]
        if stage == "grip" or stage == "lift":
            if not m["grasped"]:
                m["grasped"] = bool(self.gripping(i))
            m["lift_mm"] = max(
                m["lift_mm"],
                float(1000 * (self.data.xpos[self.blocks[i], 2] - TABLE_Z - self.part_half_height(i))),
            )
        elif stage in ("descend", "touch", "settle", "open", "retract"):
            pos = self.sequence.index(i)
            below = self.supports[0] if pos == 0 else self.cubes[self.sequence[pos - 1]]
            if m["actual_touch_s"] is None or self.data.time - m["actual_touch_s"] < 0.1:
                f = 0.0
                cube = self.cubes[i]
                for k, contact in enumerate(self.data.contact):
                    if cube not in (contact.geom1, contact.geom2):
                        continue
                    other = contact.geom2 if cube == contact.geom1 else contact.geom1
                    if other in self.arm_geoms:
                        continue
                    mj.mj_contactForce(self.model, self.data, k, self.force)
                    f += float(self.force[0])
                if f > 0.05 and m["actual_touch_s"] is None:
                    m["actual_touch_s"] = float(self.data.time)
                if m["actual_touch_s"] is not None:
                    m["actual_peak_n"] = max(m["actual_peak_n"] or 0.0, f)
            if stage == "retract":
                m["supported"] = bool(self.normal(self.cubes[i], below) > 0.05)

    def verify(self, *, windows=None, trace=None):
        """Six complete tray cycles after the robot parks. No further decisions are made."""
        ids = [self.blocks[i] for i in self.sequence]
        expected = [self.cubes[i] for i in self.sequence]
        pairs = {tuple(sorted((g, h))) for g, h in zip(expected, [self.supports[0], *expected[:-1]])}
        min_separation = self.order_clearance()
        if windows is None:
            windows = [round(self.period / self.dt)] * 6
        self.stage = "verify"
        stable = True
        for ticks in windows:
            hits = 0
            for _ in range(ticks):
                effort = self.arm.torque(INSPECT, np.zeros(3), np.zeros(3), 0.0, 0.0, 0.0, 0.0, 1000.0)
                self.apply_actuators(effort, self.deliver_gripper(OPEN))
                if trace is not None:
                    trace["velocities"].append(self.tray_velocity)
                if not np.all(np.diff(self.data.xpos[ids, 2]) > min_separation):
                    stable = False
                    if self.lost_stage is None:
                        self.lost_stage = "verify"
                contacts = set()
                for k, c in enumerate(self.data.contact):
                    pair = tuple(sorted((int(c.geom1), int(c.geom2))))
                    if pair in pairs:
                        mj.mj_contactForce(self.model, self.data, k, self.force)
                        if self.force[0] > 0:
                            contacts.add(pair)
                    if (c.geom1 in self.cube_ids and c.geom2 in self.arm_geoms) or (
                        c.geom2 in self.cube_ids and c.geom1 in self.arm_geoms
                    ):
                        stable = False
                hits += len(contacts) == len(pairs)
            stable = stable and hits / ticks >= 0.99
            if trace is not None:
                trace["cycles"].append((hits / ticks, stable))
        return stable


def paired_transport(cell, controller, *, transport=False):
    cell.watch_return = transport
    port = cell.sensor_port()
    events, stop, work = controller(port)
    delivered, exposures = cell.accepted, cell.tick
    if cell.follow:
        try:
            cell.move_to("inspect", INSPECT, 0.72)
        except TrackingLost:
            cell.follow = False
            cell.reference = cell.arm.position.copy()
    n = len(cell.sequence)
    attempts = cell.attempts
    complete = cell.loaded is None and not cell.stock and len({a["id"] for a in attempts}) == n
    issued = stop == "visible_empty" and len(attempts) == len(events) == n
    lifted = all(a["grasped"] and a["lift_mm"] > 65 for a in attempts)
    supported = all(a["supported"] for a in attempts)
    valid = issued and complete and lifted and supported
    peaks = [a["actual_peak_n"] for a in attempts if a["actual_peak_n"] is not None]
    if stop != "visible_empty":
        cause = stop
    elif not (issued and complete):
        cause = "incomplete"
    elif not lifted:
        cause = "grasp_or_lift"
    elif not supported:
        cause = "unsupported_at_withdrawal"
    else:
        cause = None
    result = dict(
        work_s=work,
        attempts=len(attempts),
        peak_n=max(peaks, default=None),
        events=events,
        peak_count=len(peaks),
        delivered=delivered,
        exposures=exposures,
    )
    if transport:
        from supplementary.transport import verify_branches

        result["transport"] = verify_branches(cell, cause)
        stable = result["transport"]["nominal"]["transport_six"]
    else:
        stable = cell.verify()
    result["six"] = bool(valid and stable)
    result["cause"] = cause or ("success" if stable else "transport_instability")
    return result
