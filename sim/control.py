"""Computed torque from joint encoders and a separate nominal Panda model."""

from functools import lru_cache

import mujoco as mj
import numpy as np

from sim.model import TORQUE_LIMIT, StackRun, build_model


@lru_cache(maxsize=1)
def nominal_model():
    return build_model(arm_only=True)


class EncoderArm:
    def __init__(self):
        self.model = nominal_model()
        self.data = mj.MjData(self.model)
        self.site = self.model.site("tcp").id
        self.body = self.model.site_bodyid[self.site]
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros_like(self.jacp)
        self.jdotp = np.zeros_like(self.jacp)
        self.jdotr = np.zeros_like(self.jacp)
        self.mass = np.empty((self.model.nv, self.model.nv))
        self.regularizer = 0.0002 * np.eye(6)

    def observe(self, q, dq):
        self.data.qpos[:] = q
        self.data.qvel[:] = dq
        mj.mj_forward(self.model, self.data)

    @property
    def position(self):
        return self.data.site_xpos[self.site]

    @property
    def rotation(self):
        return self.data.site_xmat[self.site].reshape(3, 3)

    @property
    def velocity(self):
        """World-frame TCP velocity from the nominal arm and joint encoders."""
        mj.mj_jacSite(self.model, self.data, self.jacp, None, self.site)
        return self.jacp[:, :7] @ self.data.qvel[:7]

    def torque(
        self,
        position,
        velocity,
        acceleration,
        yaw,
        yaw_rate,
        yaw_acc,
        payload,
        vertical_stiffness,
        *,
        impedance=None,
    ):
        mj.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site)
        jac = np.vstack((self.jacp[:, :7], self.jacr[:, :7]))
        dq = self.data.qvel[:7]
        c, s = np.cos(yaw), np.sin(yaw)
        desired_rotation = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])
        orientation_error = 0.5 * np.cross(self.rotation.T, desired_rotation.T).sum(axis=0)
        error = np.r_[position - self.position, orientation_error]
        velocity_error = np.r_[velocity, 0.0, 0.0, yaw_rate] - jac @ dq
        frequencies = np.array([26.0, 26.0, 18.0 * np.sqrt(vertical_stiffness / 1000.0), 20.0, 20.0, 20.0])
        damping = np.ones(6)
        if impedance is not None:
            along, normal, ratio = impedance
            frequencies[1:3] = along, normal
            damping[1:3] = ratio
        desired = (
            np.r_[acceleration, 0.0, 0.0, yaw_acc]
            + frequencies**2 * error
            + 2 * frequencies * damping * velocity_error
        )
        mj.mj_jacDot(self.model, self.data, self.jdotp, self.jdotr, self.position, self.body)
        geometric = np.r_[self.jdotp[:, :7] @ dq, self.jdotr[:, :7] @ dq]
        null_acc = -3.0 * dq
        ddq = null_acc + jac.T @ np.linalg.solve(
            jac @ jac.T + self.regularizer, desired - geometric - jac @ null_acc
        )
        mj.mj_fullM(self.model, self.mass, self.data.qM)
        effort = self.mass[:7, :7] @ ddq + self.data.qfrc_bias[:7] + self.model.dof_damping[:7] * dq
        effort += self.jacp[:, :7].T @ (payload * (acceleration + [0.0, 0.0, 9.81]))
        return np.clip(effort, -TORQUE_LIMIT, TORQUE_LIMIT)


class CartesianTrackingRun(StackRun):
    """Adapter between the external plant and the encoder-only arm."""

    def __init__(self, period, **kwargs):
        super().__init__(period, **kwargs)
        self.arm = EncoderArm()
        self.read_encoders()
        self.last_yaw = 0.0

    def read_encoders(self):
        self.arm.observe(self.data.qpos[:9], self.data.qvel[:9])

    def motion_fraction(self):
        t = np.clip((self.data.time - self.segment_start + self.dt) / self.segment_duration, 0.0, 1.0)
        return (
            t**3 * (10 - 15 * t + 6 * t * t),
            30 * t * t * (1 - t) ** 2 / self.segment_duration,
            60 * t * (1 - t) * (1 - 2 * t) / self.segment_duration**2,
        )

    def _step(
        self,
        position,
        velocity,
        grip,
        payload,
        vertical_stiffness,
        *,
        vertical_acceleration=None,
        rail_acceleration=0.0,
        impedance=None,
    ):
        s, ds, dds = self.motion_fraction()
        acceleration = self.acceleration_reference(s, ds, dds)
        if vertical_acceleration is not None:
            acceleration[2] = vertical_acceleration
        if rail_acceleration:
            acceleration[1] += rail_acceleration
        effort = self.arm.torque(
            position,
            velocity,
            acceleration,
            self.last_yaw + self.yaw_delta * s,
            self.yaw_delta * ds,
            self.yaw_delta * dds,
            payload,
            vertical_stiffness,
            impedance=impedance,
        )
        self.apply_actuators(effort, grip)


class Innovation:
    """Uses the arm-only model evaluated at the encoder state that generated the torque."""

    def __init__(self):
        self.filtered = np.zeros(2)

    def predict(self, arm, torque, dt):
        dq = arm.data.qvel[:7]
        net = torque - arm.data.qfrc_bias[:7] - arm.model.dof_damping[:7] * dq
        self.predicted = dq + dt * np.linalg.solve(arm.mass[:7, :7], net)
        self.jac = arm.jacp[1:3, :7].copy()

    def update(self, dq, dt):
        error = self.jac @ (dq[:7] - self.predicted) / dt
        self.filtered += (dt / 0.030) * (error - self.filtered)

    def read(self):
        return self.filtered.tolist()
