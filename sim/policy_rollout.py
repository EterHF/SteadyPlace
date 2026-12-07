"""Run a visual planner or residual policy. Physics scores stay outside training."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=12)
def snapshot(path):
    from sim.residual_sac import ActorSnapshot
    return ActorSnapshot.load(path)


def selector_for(spec, actor=None):
    from sim.parallel_design import CONSTANTS, select_analytic
    from sim.residual_placement import analytic_action
    kind = spec["kind"]
    if kind == "constant":
        command = np.asarray(CONSTANTS[spec["setting"]], dtype=float)
        return lambda obs: command.copy()
    if kind == "analytic":
        return lambda obs: select_analytic(np.asarray(analytic_action(obs)), spec["setting"])
    if kind == "prior":
        return analytic_action
    rng = np.random.default_rng(spec["action_seed"]) if "action_seed" in spec else None
    if kind == "uniform":
        if rng is None:
            raise ValueError("Random exploration requires an independent action stream")
        return lambda obs: rng.uniform(-1., 1., 3)
    if kind != "actor":
        raise ValueError(f"Unknown actor kind {kind}")
    policy = actor if actor is not None else snapshot(spec["actor"])
    return lambda obs: policy.act(obs, analytic_action(obs), rng=rng)


def rollout(spec, *, actor=None):
    import cv2
    from sim.anonymous_station import Port, place_until_empty
    from sim.capacity_trials import paired_transport
    from sim.contact_scoring import ScoredContactCell
    from sim.household_station import PackageCell
    from sim.household_vision import PackageCentering

    cv2.setNumThreads(1)
    physical_eval = spec["stage"] in ("test", "pilot")
    cell = (ScoredContactCell if physical_eval else PackageCell)(spec["job"])
    try:
        cell.camera_profile["ms"] = spec["delay_ms"]
        records = []
        if spec["track"] == "planner":
            from sim.stability_planner import init_camera, make_policy
            init_camera(cell)
            policy = PackageCentering if spec["mode"] == "baseline" else make_policy(spec["mode"], records)
        else:
            from sim.residual_placement import make_policy, finalize, verify_records
            policy = make_policy(selector_for(spec, actor), records)
        def run(port):
            events, stop, elapsed, age = place_until_empty(port, policy_type=policy)
            if spec["track"] == "sac":
                finalize(records, stop, elapsed)
                verify_records(records)
            return events, stop, elapsed, age
        if physical_eval:
            result = paired_transport(cell, run, [2 * cell.part_half_height(i) for i in cell.sequence])
            stop, elapsed = result["robot"]["stop"], result["robot"]["work_s"]
            result["release_scores"] = cell.release_scores
            for measurement, attempt in zip(cell.release_scores, cell.attempts, strict=True):
                measurement["first_peak_n"] = attempt["actual_peak_n"]
                if spec["track"] == "planner":
                    measurement["actual_touch_s"] = attempt["actual_touch_s"]
        else:
            port = Port(cell.vision, lambda: float(cell.data.time), lambda: cell.arm.rotation.copy(),
                        cell.move_to, tcp_velocity=lambda: cell.arm.velocity)
            _, stop, elapsed, _ = run(port)
            result = {}
        return dict(spec=spec, job=spec["job"], mode=spec["mode"], delay_ms=spec["delay_ms"],
                    sensor_stop=stop, sensor_work_s=elapsed, records=records, **result)
    finally:
        cell.close()
