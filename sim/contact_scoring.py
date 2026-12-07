"""Independent ground-truth instrumentation. The robot sensor port never exposes these values."""
import mujoco as mj
import numpy as np

from sim.household_station import PackageCell


class ScoredContactCell(PackageCell):
    def __init__(self, job):
        super().__init__(job)
        self.release_scores = []
        self.point_jac = np.empty((3, self.model.nv))

    def finger_contact(self):
        geom = self.cubes[self.active]
        bodies = self.model.geom_bodyid
        for c in self.data.contact:
            if c.dist > 0.:
                continue
            if c.geom1 == geom and bodies[c.geom2] in self.fingers:
                return True
            if c.geom2 == geom and bodies[c.geom1] in self.fingers:
                return True
        return False

    def support_geometry(self):
        index = self.sequence.index(self.active)
        body = self.blocks[self.active]
        upper = self.data.xpos[body] - self.part_half_height(self.active) * self.data.xmat[body].reshape(3, 3)[:, 2]
        if index:
            other = self.sequence[index - 1]
            lower_body = self.blocks[other]
            lower = self.data.xpos[lower_body] + self.part_half_height(other) * self.data.xmat[lower_body].reshape(3, 3)[:, 2]
        else:
            lower_body = self.tray
            geom = self.supports[0]
            lower = self.data.geom_xpos[geom] + self.model.geom_size[geom, 2] * self.data.geom_xmat[geom].reshape(3, 3)[:, 2]
        return body, lower_body, upper, lower

    def rigid_velocity(self, body, position):
        mj.mj_jac(self.model, self.data, self.point_jac, None, position, body)
        return self.point_jac @ self.data.qvel

    def at_interface(self):
        body, lower_body, upper, lower = self.support_geometry()
        support_v = self.rigid_velocity(lower_body, upper)
        relative = self.rigid_velocity(body, upper) - support_v
        # The physical TCP and support velocity are used only for scoring.
        mj.mj_jacSite(self.model, self.data, self.point_jac, None, self.tcp)
        tcp_v = self.point_jac @ self.data.qvel
        return dict(time_s=float(self.data.time), tcp_relative_y_m_s=float(tcp_v[1] - support_v[1]),
                    item_relative_y_m_s=float(relative[1]), item_relative_z_m_s=float(relative[2]),
                    center_offset_y_m=float(upper[1] - lower[1]))

    def begin_measure(self, stage):
        super().begin_measure(stage)
        if self.active is None:
            return
        if stage == "grip":
            self.release_scores.append(dict(open=None, off=None, early_slip_mm=None, preimpact_vz_m_s=None))
            self.last_preimpact = None
            self.no_contact = None
            self.window_max = 0.
        elif stage == "open":
            row = self.release_scores[-1]
            row["open"] = self.at_interface()
            row["held_at_open"] = self.finger_contact()

    def score_motion(self, stage):
        super().score_motion(stage)
        if self.active is None or stage not in ("descend", "touch", "settle", "open", "retract"):
            return
        row = self.release_scores[-1]
        attempt = self.attempts[-1]
        if attempt["actual_touch_s"] is None:
            self.last_preimpact = self.at_interface()["item_relative_z_m_s"]
        elif self.last_preimpact is not None:
            if attempt["actual_surface"] == "intended":
                row["preimpact_vz_m_s"] = self.last_preimpact
            self.last_preimpact = None
        if stage not in ("open", "retract") or not row.get("held_at_open"):
            return
        now = float(self.data.time)
        if row["off"] is None:
            if self.finger_contact():
                self.no_contact = None
                return
            if self.no_contact is None:
                self.no_contact = self.at_interface()
                self.window_max = 0.
            elapsed = now - self.no_contact["time_s"]
            origin = self.no_contact
            if elapsed >= .010 - 1.e-9:
                row["off"] = origin
        else:
            origin = row["off"]
            elapsed = now - origin["time_s"]
        if row["early_slip_mm"] is None:
            _, _, upper, lower = self.support_geometry()
            self.window_max = max(self.window_max, 1000 * abs(upper[1] - lower[1] - origin["center_offset_y_m"]))
            if elapsed >= .20 - 1.e-9:
                row["early_slip_mm"] = float(self.window_max)
