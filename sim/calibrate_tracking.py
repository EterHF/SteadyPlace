"""Fit the lateral feedforward correction on free-space development trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np

from sim.stack import EFFECTIVE_TCP_MASS_KG, HORIZONTAL_STIFFNESS
from sim.tracking_stack import TrackingStackRun


CALIBRATION_PERIODS_S = (1.385, 1.415, 1.445)
CALIBRATION_PHASES_DEG = (4, 100, 196, 292)


def descent_samples(case):
    period, phase = case
    run = TrackingStackRun(period, tracking="constant", tray_phase=np.radians(phase))
    arm_geoms = set(np.flatnonzero(run.model.body_rootid[run.model.geom_bodyid] == run.arm_root))
    start = 0.0
    previous = None
    samples = []
    damping = 2 * np.sqrt(EFFECTIVE_TCP_MASS_KG * HORIZONTAL_STIFFNESS)

    def observe(run, label):
        nonlocal start, previous
        if label != previous:
            start = run.data.time
            previous = label
        if not label.endswith("Descend with tray") or not 0.22 <= run.data.time - start <= 0.42:
            return
        # Identify free-space samples offline. The runtime controller reads only the slide encoder.
        held = run.cubes[int(label[0]) - 1]
        moving = arm_geoms | {held}
        if any((c.geom1 in moving) != (c.geom2 in moving) for c in run.data.contact):
            return
        jacp, _ = run._jacobians()
        position_error = run.data.xpos[run.tray, 1] - run.data.site_xpos[run.tcp, 1]
        velocity_error = run.tray_velocity - jacp[1] @ run.data.qvel[:7]
        residual_force = HORIZONTAL_STIFFNESS * position_error + damping * velocity_error
        samples.append((run.reference_acceleration(run.data.time), run.tray_velocity, residual_force))

    run.on_step = observe
    run.run()
    return samples


def calibrate(workers):
    cases = list(product(CALIBRATION_PERIODS_S, CALIBRATION_PHASES_DEG))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        samples = np.array([row for group in pool.map(descent_samples, cases) for row in group])
    inputs, outputs = samples[:, :2], samples[:, 2]
    coefficients, _, rank, _ = np.linalg.lstsq(inputs, outputs, rcond=None)
    if rank != 2:
        raise ValueError("Calibration must excite both velocity and acceleration")
    residual = outputs - inputs @ coefficients
    return {
        "cases": cases, "samples": len(samples),
        "delta_mass_kg": float(coefficients[0]),
        "damping_n_s_m": float(coefficients[1]),
        "r2": float(1 - np.dot(residual, residual) / np.sum((outputs - outputs.mean())**2)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.workers), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
