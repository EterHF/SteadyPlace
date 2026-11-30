"""Select a fourth-block landing and release phase from a short tray preview."""

from dataclasses import dataclass

import numpy as np

from sim.stack import (
    BLOCK_COUNT, BLOCK_WIDTH, EFFECTIVE_TCP_MASS_KG, HORIZONTAL_STIFFNESS,
    OFFSET_LIMIT_M, OPEN_LEAD_S, OPEN_S, SETTLE_S,
)


GRAVITY = 9.81
NOMINAL_FRICTION = np.array([0.48, 0.46, 0.46, 0.46])
OFFSET_AXIS = np.linspace(-OFFSET_LIMIT_M, OFFSET_LIMIT_M, 5)
OFFSET_GRID = np.array(np.meshgrid(OFFSET_AXIS, OFFSET_AXIS)).reshape(2, -1).T
WAIT_CANDIDATES = 13
LOOKAHEAD_SAMPLES = 25
TRANSITION_OFFSETS_S = np.linspace(-SETTLE_S, OPEN_S, 9)
DRIFT_TIME_CONSTANT_S = 0.10
WAIT_COST = 0.10
OFFSET_COST = 0.04
ALIGNMENT_COST = 0.20
TRANSITION_WEIGHT = 0.70


@dataclass(frozen=True)
class ReleasePlan:
    offset_m: np.ndarray
    wait_s: float
    measured_at_s: float
    open_command_s: float
    overturning_margin_m: float
    friction_margin_m_s2: float
    score: float


def wait_limit_s(run):
    return run.period if run.conveyor is None else run.conveyor.wait_limit_s


def overturning_margins(stack, acceleration, tray_half):
    """Minimum planar support clearance for each candidate and instant."""
    half = BLOCK_WIDTH / 2
    xy = stack[..., :2]
    support_xy = np.concatenate((np.zeros_like(xy[..., :1, :]), xy[..., :-1, :]), axis=-2)
    support_half = np.full((BLOCK_COUNT, 2), half)
    support_half[0] = tray_half
    low = np.maximum(xy - half, support_xy - support_half)
    high = np.minimum(xy + half, support_xy + support_half)

    # Equal nominal masses. Every interface supports the full substack above it.
    com = np.cumsum(stack[..., ::-1, :], axis=-2)[..., ::-1, :]
    com /= np.arange(BLOCK_COUNT, 0, -1)[:, None]
    height = np.maximum(0.0, com[..., 2] - (stack[..., 2] - half))
    projection = com[..., :2].copy()
    projection[..., 1] -= height * acceleration[..., None] / GRAVITY
    return np.minimum(projection - low, high - projection).min(axis=(-1, -2))


def select_release(run, *, predict, adjust_xy):
    """Rank candidates without rolling out MuJoCo or observing future contacts.

    Lower layers drift from their measured poses with damped relative velocity.
    The held block is set one block height above its support, with its observed
    lateral tracking error and the candidate offset. Face contacts are planar.
    Opening-time candidates also account for first-order impedance deflection.
    """
    wait_limit = wait_limit_s(run)
    waits = np.linspace(0.0, wait_limit, WAIT_CANDIDATES)
    offsets = OFFSET_GRID if adjust_xy else np.zeros((1, 2))
    t0 = float(run.data.time)
    # The common controller uses integer physics steps when executing the wait.
    open_times = t0 + np.ceil(waits / run.dt - 1e-9) * run.dt + OPEN_LEAD_S
    open_accel = np.array([run.reference_acceleration(t) for t in open_times])
    if predict:
        # Include the next acceleration extremum in reciprocation. In the
        # one-way case, include all remaining acceleration and braking.
        if run.conveyor is None:
            horizon = run.period / 2
            next_peak = np.ceil((run.omega * open_times + run.tray_phase) / np.pi) * np.pi
            peaks = ((next_peak - run.tray_phase) / run.omega)[:, None]
        else:
            motion = run.conveyor
            horizon = np.maximum(0.0, motion.stop_s - open_times[:, None])
            peaks = np.maximum(open_times[:, None],
                               [motion.departure_s + motion.ramp_s / 2, motion.stop_s - motion.ramp_s / 2])
        times = np.column_stack((
            open_times[:, None] + TRANSITION_OFFSETS_S,
            open_times[:, None] + horizon * np.linspace(0.0, 1.0, LOOKAHEAD_SAMPLES),
            peaks,
        ))
    else:
        # Point baseline scores only the future instant each candidate would open.
        times = open_times[:, None]
    accel = np.array([run.reference_acceleration(t) for t in times.ravel()]).reshape(times.shape)

    position = run.data.xpos[run.blocks] - run.data.xpos[run.tray]
    joints = run.model.body_jntadr[run.blocks]
    dof = run.model.jnt_dofadr[joints]
    relative_velocity = run.data.qvel[dof[:, None] + np.arange(3)].copy()
    relative_velocity[:, 1] -= run.tray_velocity
    drift = -DRIFT_TIME_CONSTANT_S * np.expm1(-(times - t0) / DRIFT_TIME_CONSTANT_S)
    stack = position[None, None, :, :] + drift[:, :, None, None] * relative_velocity
    stack[:, :, -1, :2] = position[-1, :2]
    delta_accel = open_accel - run.reference_acceleration(t0)
    stack[:, :, -1, 1] -= (EFFECTIVE_TCP_MASS_KG / HORIZONTAL_STIFFNESS) * delta_accel[:, None]
    stack[:, :, -1, 2] = stack[:, :, -2, 2] + BLOCK_WIDTH
    stack = np.repeat(stack[:, None, :, :, :], len(offsets), axis=1)
    stack[:, :, :, -1, :2] += offsets[None, :, None, :]

    half = BLOCK_WIDTH / 2
    xy = stack[..., :2]
    margins = overturning_margins(stack, accel[:, None, :], run.model.geom_size[run.supports[0], :2])
    overturn = margins.min(axis=2)
    tipping_score = overturn
    if predict:
        # The stack is especially sensitive while the gripper stops supporting
        # it. Balance clearance during that transition with the next peak load.
        split = len(TRANSITION_OFFSETS_S)
        tipping_score = (TRANSITION_WEIGHT * margins[:, :, :split].mean(axis=2)
                         + (1 - TRANSITION_WEIGHT) * margins[:, :, split:].min(axis=2))
    separation = np.linalg.norm(xy[:, :, 0, -1] - xy[:, :, 0, -2], axis=-1)
    friction = (GRAVITY * NOMINAL_FRICTION - np.abs(accel)[..., None]).min(axis=(1, 2))
    score = ((tipping_score - ALIGNMENT_COST * separation) / half
             - np.maximum(0.0, -friction[:, None]) / GRAVITY
             - WAIT_COST * waits[:, None] / wait_limit
             - OFFSET_COST * np.linalg.norm(offsets, axis=1) / OFFSET_LIMIT_M)
    i, j = np.unravel_index(score.argmax(), score.shape)
    return ReleasePlan(offsets[j].copy(), float(waits[i]), t0, float(open_times[i]),
                       float(overturn[i, j]), float(friction[i]), float(score[i, j]))
