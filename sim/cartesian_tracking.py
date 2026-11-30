"""Six-dimensional computed torque for the arm's moving-tray trajectory."""

from math import ceil

import mujoco as mj
import numpy as np

from sim.load_transfer import LoadTransferRun
from sim.stack import BLOCK_WIDTH, TABLE_Z, TORQUE_LIMIT


class CartesianTrackingRun(LoadTransferRun):
    def __init__(self, period, *, tuning, **kwargs):
        super().__init__(period, **kwargs)
        self.tuning = tuning
        self.last_yaw = 0.
        self.arm_mass = np.empty((self.model.nv, self.model.nv))
        self.jdotp = np.zeros_like(self.jacp)
        self.jdotr = np.zeros_like(self.jacr)
        self.regularizer = float(tuning.get("regularizer", .0002)) * np.eye(6)
        self.tcp_body = self.model.site_bodyid[self.tcp]
        self.controlled_segment = False

    def move(self, label, target, duration, *, follow=False, **kwargs):
        self.controlled_segment = follow or self.tuning.get("all_segments", False)
        self.segment_start = self.data.time
        self.segment_duration = ceil(duration / self.dt - 1.e-9) * self.dt
        self.segment_delta = target - self.reference
        self.frame_start = int(self.follow)
        self.frame_change = int(follow) - self.frame_start
        end_yaw = np.radians(self.tuning.get("yaw_deg", 0.)) if follow else 0.
        self.yaw_delta = end_yaw - self.last_yaw
        result = super().move(label, target, duration, follow=follow, **kwargs)
        self.last_yaw = end_yaw
        return result

    def _landing_target(self, layer, landing):
        handoff = self.tuning.get("handoff")
        if handoff is None:
            return landing
        # Geometry is observed once before touchdown, with the block still in the gripper.
        # Neither contact forces nor the true friction coefficient enter this command.
        held = self.blocks[layer]
        grasp_offset = self.data.xpos[held] - self.data.site_xpos[self.tcp]
        tray_xy = self.data.xpos[self.tray, :2]
        lower = self.blocks[layer-1] if layer else self.tray
        normal = self.data.xmat[lower].reshape(3, 3)[:, 2]
        if normal[2] < .94:
            return landing
        h = BLOCK_WIDTH / 2
        support_face = (self.data.xpos[lower] + h*normal if layer else np.r_[tray_xy, TABLE_Z])
        anchor = handoff["anchor"]
        center = tray_xy + anchor * np.clip(support_face[:2] - tray_xy, -.012, .012)
        desired = landing.copy()
        if handoff.get("xy", True):
            desired[:2] += np.clip(center - tray_xy - grasp_offset[:2], -.015, .015)
        else:
            center = tray_xy + grasp_offset[:2]
        if handoff.get("z", True):
            rotation = self.data.xmat[held].reshape(3, 3)
            radius = h * np.abs(normal @ rotation).sum()
            z_center = (normal @ support_face - normal[:2] @ center + radius - .001*handoff["preload_mm"]) / normal[2]
            desired[2] += np.clip(z_center - grasp_offset[2] - landing[2], -.016, .016)
        return desired

    def motion_fraction(self):
        t = min(1., max(0., (self.data.time - self.segment_start + self.dt) / self.segment_duration))
        s = t**3 * (10 - 15*t + 6*t*t)
        ds = 30*t*t*(1-t)**2 / self.segment_duration
        dds = 60*t*(1-t)*(1-2*t) / self.segment_duration**2
        return s, ds, dds

    def acceleration_reference(self, s, ds, dds):
        result = dds * self.segment_delta
        result[1] += ((self.frame_start + self.frame_change*s) * self.reference_acceleration(self.data.time)
                      + self.frame_change * (2*ds*self.tray_velocity + dds*self.data.qpos[self.slide_q]))
        return result

    def _step(self, position, velocity, grip, payload_kg, vertical_stiffness, *, tracking_tray=False, lateral_scale=1.):
        if not self.controlled_segment:
            return super()._step(position, velocity, grip, payload_kg, vertical_stiffness,
                                 tracking_tray=tracking_tray, lateral_scale=lateral_scale)
        # The slide drive and torque limits are identical to StackRun. Only the seven arm commands change.
        tray_ref, speed_ref = self.tray_reference()
        self.data.ctrl[self.tray_drive] = (self._tray_inertial_force(self.model.body_mass[self.tray], tray_ref)
            + self.model.dof_damping[self.slide_v] * speed_ref
            + 1100. * (tray_ref - self.data.qpos[self.slide_q]) + 62. * (speed_ref - self.tray_velocity))
        jacp, jacr = self._jacobians()
        jac = np.vstack((jacp, jacr))
        dq = self.data.qvel[:7]
        frequencies = np.array([self.tuning["xy"]] * 2 + [self.tuning["z"]] + [self.tuning["rotation"]] * 3)
        if vertical_stiffness < 1000.:
            frequencies[2] *= np.sqrt(vertical_stiffness / 1000.)
        s, ds, dds = self.motion_fraction()
        angular_error = self._orientation_error()
        if self.tuning.get("yaw_deg", 0.):
            yaw = self.last_yaw + self.yaw_delta*s
            c, sn = np.cos(yaw), np.sin(yaw)
            target_rotation = np.array([[c, sn, 0.], [sn, -c, 0.], [0., 0., -1.]])
            measured = self.data.site_xmat[self.tcp].reshape(3, 3)
            angular_error = .5 * np.cross(measured.T, target_rotation.T).sum(axis=0)
        error = np.r_[position - self.data.site_xpos[self.tcp], angular_error]
        velocity_error = np.r_[velocity, 0., 0., ds*self.yaw_delta] - jac @ dq
        linear_acceleration = self.acceleration_reference(s, ds, dds)
        desired = np.r_[linear_acceleration, 0., 0., dds*self.yaw_delta]
        mj.mj_jacDot(self.model, self.data, self.jdotp, self.jdotr, self.data.site_xpos[self.tcp], self.tcp_body)
        geometric = np.r_[self.jdotp[:, :7] @ dq, self.jdotr[:, :7] @ dq]
        desired += frequencies**2 * error + 2 * self.tuning.get("zeta", 1.) * frequencies * velocity_error
        # Damped right inverse and a velocity-damping null-space acceleration.
        null_acc = -3. * dq
        ddq = null_acc + jac.T @ np.linalg.solve(jac @ jac.T + self.regularizer, desired - geometric - jac @ null_acc)
        mj.mj_fullM(self.model, self.arm_mass, self.data.qM)
        torque = self.arm_mass[:7, :7] @ ddq + self.data.qfrc_bias[:7] + self.model.dof_damping[:7] * dq
        torque += jacp.T @ (payload_kg * (linear_acceleration + [0., 0., 9.81]))
        self.data.ctrl[:7] = np.clip(torque, -TORQUE_LIMIT, TORQUE_LIMIT)
        self.data.ctrl[self.gripper] = grip
        mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)
