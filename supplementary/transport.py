"""Post-parking transport sensitivity. No placement or sensor policy runs here."""

from copy import copy, deepcopy
from functools import partial
from math import cos, sin, sqrt

import numpy as np

from sim.model import TRAVEL

RAMP_S = 0.8


def clock(t, mode):
    """Elapsed drive time and its first two derivatives after the fork.

    Integrating a cubic speed ramp leaves position, velocity and acceleration
    continuous at the fork and at the end of the ramp. The two variable-speed
    components are incommensurate and share no fixed repeat period.
    """
    u = min(t / RAMP_S, 1.0)
    f = RAMP_S * u**3 * (1 - 0.5 * u) + max(t - RAMP_S, 0.0)
    df = u * u * (3 - 2 * u)
    ddf = 6 * u * (1 - u) / RAMP_S
    if mode == "variable":
        a, b = 1.0, sqrt(3.0)
        delta = 0.12 * (sin(a * f) / a + sin(b * f) / b)
        rate = 0.12 * (cos(a * f) + cos(b * f))
        accel = -0.12 * (a * sin(a * f) + b * sin(b * f))
    else:
        rate = {"slow": -0.2, "fast": 0.2}[mode]
        delta, accel = rate * f, 0.0
    return t + delta, 1 + rate * df, rate * ddf + accel * df**2


def cycle_ticks(period, dt, mode):
    """End each cycle at the first servo tick completing 2π of commanded phase."""
    tick = 0
    for cycle in range(1, 7):
        start = tick
        while clock(tick * dt, mode)[0] < cycle * period - 1e-10:
            tick += 1
        yield tick - start


def rail(data, start, omega, phase, mode):
    elapsed, rate, acceleration = clock(data.time - start, mode)
    angle = omega * (start + elapsed) + phase
    speed = omega * rate
    return (
        TRAVEL * cos(angle),
        -TRAVEL * speed * sin(angle),
        -TRAVEL * (speed**2 * cos(angle) + omega * acceleration * sin(angle)),
    )


def fork(cell, mode):
    # MjData.__copy__ copies the complete solver state, including warm starts.
    # Keep the static model and camera shared. Verification never captures RGB.
    branch = copy(cell)
    branch.data = copy(cell.data)
    arm = cell.arm
    branch.arm = deepcopy(arm, {id(arm.model): arm.model, id(arm.data): copy(arm.data)})
    branch.force = cell.force.copy()
    branch.grip_queue = cell.grip_queue.copy()
    branch.estimate = deepcopy(cell.estimate)
    branch.rail = partial(rail, branch.data, cell.data.time, cell.omega, cell.tray_phase, mode)
    return branch


def verify_branches(cell, failure):
    """Fork a real end state, including rejected jobs. Leave the nominal run on cell."""
    if cell.physical["modulation"][0] != 0:
        raise ValueError("Transport forks require a constant-rate reference before parking")
    results = {}
    for mode in ("slow", "fast", "variable", "nominal"):
        # The original trajectory and cycle boundaries remain untouched.
        trial = cell if mode == "nominal" else fork(cell, mode)
        windows = None if mode == "nominal" else cycle_ticks(cell.period, cell.dt, mode)
        trace = dict(velocities=[trial.tray_velocity], cycles=[])
        stable = trial.verify(windows=windows, trace=trace)
        accel = np.diff(trace["velocities"]) / cell.dt
        first = next((i for i, (_, held) in enumerate(trace["cycles"], 1) if not held), None)
        results[mode] = dict(
            valid=failure is None,
            six=bool(failure is None and stable),
            cause=failure or ("success" if stable else "transport_instability"),
            first_failed_cycle=first if failure is None else None,
            lost_stage=trial.lost_stage if failure is None else None,
            transport_six=bool(stable),
            transport_first_failed_cycle=first,
            support_fraction=[fraction for fraction, _ in trace["cycles"]],
            duration_s=len(accel) * cell.dt,
            peak_acc_m_s2=float(np.max(np.abs(accel))),
            rms_acc_m_s2=float(np.sqrt(np.mean(accel**2))),
        )
    return results
