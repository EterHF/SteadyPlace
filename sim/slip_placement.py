"""Choose each landing point with a coupled, one-axis friction preview."""

from time import perf_counter

import numpy as np

from sim.predict_release import GRAVITY
from sim.stack import BLOCK_COUNT, BLOCK_WIDTH, OFFSET_LIMIT_M, SETTLE_S, TABLE_Z, TOUCHDOWN_S
from sim.tracking_stack import TrackingStackRun


PREVIEW_STEP_S = 0.020
INTERLAYER_FRICTION_PRIOR = 0.21
TRAY_FRICTION_PRIOR = 0.23
LANDING_CORRECTIONS_M = np.linspace(-OFFSET_LIMIT_M, OFFSET_LIMIT_M, 5)
MIN_CLEARANCE_GAIN_M = 0.00075
CORRECTION_COST = 0.15
STICKING_CLEARANCE_TOLERANCE_M = 0.00075


def friction_preview(relative_velocity, acceleration, dt):
    """Integrate equal masses in the tray frame using bounded contact impulses."""
    n = len(relative_velocity)
    if not n:
        raise ValueError("The preview requires at least one block")
    v = np.array(relative_velocity, dtype=float)
    displacement = np.zeros((len(acceleration) + 1, n))
    absolute_acceleration = np.empty_like(displacement)
    mu = np.full(n, INTERLAYER_FRICTION_PRIOR)
    mu[0] = TRAY_FRICTION_PRIOR
    # Divide each impulse by one block's mass. Normal load includes the full substack.
    limits = mu * GRAVITY * dt * np.arange(n, 0, -1)
    for step, a_tray in enumerate(acceleration, start=1):
        free = v - a_tray * dt
        sticking_impulse = -np.cumsum(free[::-1])[::-1]
        if np.all(np.abs(sticking_impulse) <= limits):
            trial = np.zeros(n)
        else:
            impulse = np.clip(sticking_impulse, -limits, limits)
            trial = free + impulse
            trial[:-1] -= impulse[1:]
            for _ in range(120):
                largest_update = 0.0
                for i, limit in enumerate(limits):
                    supporting_velocity = trial[i - 1] if i else 0.0
                    contact_velocity = trial[i] - supporting_velocity
                    target = impulse[i] - contact_velocity / (2 if i else 1)
                    updated = min(limit, max(-limit, target))
                    change = updated - impulse[i]
                    impulse[i] = updated
                    trial[i] += change
                    if i:
                        trial[i - 1] -= change
                    largest_update = max(largest_update, abs(change))
                if largest_update < 1e-9:
                    break
        displacement[step] = displacement[step - 1] + 0.5 * (v + trial) * dt
        absolute_acceleration[step] = a_tray + (trial - v) / dt
        v = trial
    absolute_acceleration[0] = absolute_acceleration[1]
    return displacement, absolute_acceleration, v


def acceleration_samples(run, start_s, duration_s):
    steps = int(np.ceil(duration_s / PREVIEW_STEP_S))
    dt = duration_s / steps
    acceleration = [run.reference_acceleration(start_s + (i + 0.5) * dt) for i in range(steps)]
    return np.array(acceleration), dt


def local_coordinates(displacement, yaw):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    x = cosine * displacement[..., 0] + sine * displacement[..., 1]
    y = -sine * displacement[..., 0] + cosine * displacement[..., 1]
    return np.stack((x, y), axis=-1)


def support_clearance(positions, block_acceleration, yaw, tray_half):
    """Measure pressure-point clearance from both oriented faces of each contact."""
    n = positions.shape[-2]
    half = BLOCK_WIDTH / 2
    lower_yaw = np.r_[0.0, yaw[:-1]]
    lower_half = np.full((n, 2), half)
    lower_half[0] = tray_half
    lower = np.concatenate((np.zeros_like(positions[..., :1, :]), positions[..., :-1, :]), axis=-2)
    margins = []
    for interface in range(n):
        span = n - interface
        center = positions[..., interface:, :].mean(axis=-2)
        heights = BLOCK_WIDTH * (np.arange(span) + 0.5)
        center[..., 1] -= np.mean(block_acceleration[..., interface:] * heights, axis=-1) / GRAVITY
        upper_coordinates = local_coordinates(center - positions[..., interface, :], yaw[interface])
        lower_coordinates = local_coordinates(center - lower[..., interface, :], lower_yaw[interface])
        upper = (half - np.abs(upper_coordinates)).min(axis=-1)
        lower_margin = (lower_half[interface] - np.abs(lower_coordinates)).min(axis=-1)
        margins.append(np.minimum(upper, lower_margin))
    return np.stack(margins, axis=-1)


def candidate_clearance(centers, drift, acceleration, yaw, tray_half):
    positions = np.broadcast_to(centers, (len(LANDING_CORRECTIONS_M), len(drift), *centers.shape)).copy()
    positions[..., 1] += drift
    positions[..., -1, 1] += LANDING_CORRECTIONS_M[:, None]
    clearance = support_clearance(positions, acceleration, yaw, tray_half).min(axis=(1, 2))
    remaining = BLOCK_COUNT - len(centers)
    if remaining:
        # Reserve support for a centered continuation. This is a geometric
        # check with the predicted motion, not a second simulation with added mass.
        extended = np.concatenate((positions, np.repeat(positions[..., -1:, :], remaining, axis=-2)), axis=-2)
        extended_accel = np.concatenate((acceleration, np.repeat(acceleration[..., -1:], remaining, axis=-1)), axis=-1)
        extended_yaw = np.r_[yaw, np.repeat(yaw[-1], remaining)]
        reserve = support_clearance(extended, extended_accel, extended_yaw, tray_half).min(axis=(1, 2))
        clearance = np.minimum(clearance, reserve)
    return clearance


class SlipPlacementRun(TrackingStackRun):
    """Plan a bounded placement correction while preserving the motion timetable."""

    def __init__(self, period, *, slip_preview, **kwargs):
        super().__init__(period, **kwargs)
        self.slip_preview = slip_preview
        self.placement_plans = []
        self.block_dofs = self.model.jnt_dofadr[self.model.body_jntadr[self.blocks]]

    def _landing_target(self, layer, landing):
        start = perf_counter()
        now = self.data.time
        count = layer + 1
        tray_position = self.data.xpos[self.tray]
        observed = self.data.xpos[self.blocks[:count]] - tray_position
        rotation = self.data.xmat[self.blocks[:count]].reshape(count, 3, 3)
        placed_heights = self.data.xpos[self.blocks[:layer], 2]
        ordered = np.all(np.diff(np.r_[TABLE_Z - BLOCK_WIDTH / 2, placed_heights]) > BLOCK_WIDTH / 2)
        if layer and (not ordered or np.any(rotation[:layer, 2, 2] < 0.94)):
            self.placement_plans.append({"layer": count, "applied_y_mm": 0.0, "prefix_invalid": True})
            return landing

        yaw = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
        relative_velocity = self.data.qvel[self.block_dofs[:count] + 1].copy() - self.tray_velocity
        open_time = now + TOUCHDOWN_S + SETTLE_S
        horizon = self.period if self.conveyor is None else 1.4
        acceleration, dt = acceleration_samples(self, open_time, horizon)
        centers = observed[:, :2].copy()
        # The gripped block is servoed to the landing pose before opening.
        # Carry forward its measured grip offset, not its current tracking error.
        grasp_offset = self.data.xpos[self.blocks[layer], :2] - self.data.site_xpos[self.tcp, :2]
        centers[-1] = landing[:2] - self.model.body_pos[self.tray, :2] + grasp_offset
        jacobian, _ = self._jacobians()
        tcp_velocity_y = jacobian[1] @ self.data.qvel[:7]
        grasp_velocity = self.data.qvel[self.block_dofs[layer] + 1] - tcp_velocity_y
        relative_velocity[-1] = np.clip(grasp_velocity, -0.04, 0.04)

        tray_half = self.model.geom_size[self.supports[0], :2]
        zero_drift = np.zeros((len(acceleration) + 1, count))
        sticking_acceleration = np.repeat(np.r_[acceleration[0], acceleration][:, None], count, axis=1)
        sticking = candidate_clearance(centers, zero_drift, sticking_acceleration, yaw, tray_half)
        drift = zero_drift
        clearance = sticking
        zero = len(LANDING_CORRECTIONS_M) // 2
        if self.slip_preview:
            if layer:
                approach, approach_dt = acceleration_samples(self, now, open_time - now)
                pre_slip, _, relative_velocity[:layer] = friction_preview(
                    relative_velocity[:layer], approach, approach_dt)
                centers[:layer, 1] += pre_slip[-1]
            drift, body_acceleration, _ = friction_preview(relative_velocity, acceleration, dt)
            clearance = candidate_clearance(centers, drift, body_acceleration, yaw, tray_half)
        score = clearance - CORRECTION_COST * np.abs(LANDING_CORRECTIONS_M)
        if self.slip_preview:
            allowed = sticking >= sticking[zero] - STICKING_CLEARANCE_TOLERANCE_M
            score = np.where(allowed, score, -np.inf)
        best = int(np.argmax(score))
        chosen = best if score[best] >= score[zero] + MIN_CLEARANCE_GAIN_M else zero
        correction = float(LANDING_CORRECTIONS_M[chosen])
        self.placement_plans.append({
            "layer": count,
            "applied_y_mm": 1000 * correction,
            "clearance_before_mm": float(1000 * clearance[zero]),
            "clearance_selected_mm": float(1000 * clearance[chosen]),
            "max_predicted_drift_mm": float(1000 * np.max(np.abs(drift))),
            "compute_ms": 1000 * (perf_counter() - start),
        })
        return landing + [0.0, correction, 0.0]
