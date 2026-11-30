"""Tray acceleration feedforward and a fourth-layer release-time update."""

from time import perf_counter

import mujoco as mj
import numpy as np

from sim.predict_release import overturning_margins, wait_limit_s
from sim.stack import BLOCK_COUNT, HOLD, StackRun


INVERSE_INERTIA_REGULARIZATION = 0.001 * np.eye(3)
CONSTANT_TRACKING_MASS_KG = 4.2
# Fit to the lateral impedance force in free-space descent by sim.calibrate_tracking.
CALIBRATED_MASS_CORRECTION_KG = 0.6755406545604417
CALIBRATED_DAMPING_NS_PER_M = 15.993260838846997
RELEASE_TRANSIENT_S = 0.20
HOLD_COST_M_PER_S = 0.006
MIN_CLEARANCE_GAIN_M = 0.001
RELATIVE_DRIFT_S = 0.065


class TrackingStackRun(StackRun):
    """Add nominal rigid-arm inertia while tracking the conveyor reference."""

    def __init__(self, period, *, tracking, preview_release=False,
                 tracking_mass_kg=CONSTANT_TRACKING_MASS_KG, **kwargs):
        super().__init__(period, **kwargs)
        if tracking not in ("inertia", "constant", "calibrated", "original"):
            raise ValueError(f"Unknown tracking mode {tracking}")
        if not np.isfinite(tracking_mass_kg) or tracking_mass_kg <= 0:
            raise ValueError("Tracking mass must be finite and positive")
        self.tracking = tracking
        self.tracking_mass_kg = tracking_mass_kg
        self.preview_release = preview_release
        self.release_plan = None
        if tracking == "inertia":
            self.dense_mass = np.empty((self.model.nv, self.model.nv))

    def _tray_tracking_force(self, jacobian, payload_kg):
        if self.tracking == "original":
            return None
        accel = self.reference_acceleration(self.data.time)
        translation = np.array([0.0, accel, 0.0])
        if self.tracking in ("constant", "calibrated"):
            force = (self.tracking_mass_kg + payload_kg) * translation
            if self.tracking == "calibrated":
                force[1] += (CALIBRATED_MASS_CORRECTION_KG * accel
                             + CALIBRATED_DAMPING_NS_PER_M * self.tray_velocity)
            return force

        # The arm's seven joints are the leading block of the scene mass matrix.
        # The payload is free in MuJoCo and is added as a nominal carried mass.
        mj.mj_fullM(self.model, self.dense_mass, self.data.qM)
        inverse_inertia = jacobian @ np.linalg.solve(self.dense_mass[:7, :7], jacobian.T)
        inertia_force = np.linalg.solve(inverse_inertia + INVERSE_INERTIA_REGULARIZATION, translation)
        return inertia_force + payload_kg * translation

    def _release_ready(self, layer, landing, payload_kg, measure):
        if not self.preview_release or layer != BLOCK_COUNT - 1:
            return True

        start = perf_counter()
        now = float(self.data.time)
        budget = min(self.period / 2, wait_limit_s(self))
        max_steps = int(np.floor(budget / self.dt + 1e-9))
        candidates = np.unique(np.rint(np.linspace(0, max_steps, 9))) * self.dt
        horizon = candidates[:, None] + np.linspace(0.0, RELEASE_TRANSIENT_S, 9)
        acceleration = np.array([self.reference_acceleration(now + d) for d in horizon.ravel()])
        position = self.data.xpos[self.blocks] - self.data.xpos[self.tray]
        dof = self.model.jnt_dofadr[self.model.body_jntadr[self.blocks]]
        velocity = self.data.qvel[dof[:, None] + np.arange(3)].copy()
        velocity[:, 1] -= self.tray_velocity
        drift = -RELATIVE_DRIFT_S * np.expm1(-horizon / RELATIVE_DRIFT_S)
        stack = position + drift[..., None, None] * velocity
        margin = overturning_margins(stack, acceleration.reshape(horizon.shape),
                                     self.model.geom_size[self.supports[0], :2]).min(axis=1)
        score = margin - HOLD_COST_M_PER_S * candidates
        best = int(np.argmax(score))
        chosen = best if score[best] >= score[0] + MIN_CLEARANCE_GAIN_M else 0
        wait = float(candidates[chosen])
        self.release_plan = {
            "compute_ms": (perf_counter() - start) * 1000,
            "decision_s": now,
            "open_command_s": now + wait,
            "margin_now_mm": float(1000 * margin[0]),
            "margin_selected_mm": float(1000 * margin[chosen]),
            "wait_s": wait,
        }
        if chosen:
            self.move("Hold before release", landing, wait, follow=True, grip=HOLD,
                      payload_kg=payload_kg, vertical_stiffness=620.0, measure=measure)
        return True
