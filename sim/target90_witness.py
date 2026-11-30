"""Cross-check the new evaluator against archived rollouts and uninterrupted physics."""

from pathlib import Path

import numpy as np

from sim import stack_target90 as study
from sim.course_ablation import error_points
from sim.learn_baselines import write_json
from sim.placement_study import read_json
from sim.release_experiments import make_run
from sim.residual_task import ResidualEnv, TRACKING


def witness(config, variant, destination):
    root = Path(__file__).resolve().parents[1]
    archive = root / "runs/final-project/course-ablation"
    old = {a: read_json(archive / file / "summary.json")["cases"]
           for a, file in (("ff", "test-references"), ("sac41", "test-41"))}
    frozen = {"gains": variant["gains"], "arms": [{"name": a, "actor": a} for a in old]}
    study.init(config)
    logs = []
    for i in (0, 1, 82):
        condition = old["ff"][i]["case"]
        new = study.evaluate_one((condition, frozen), probes=["clean", "minus_plus"])
        for name, arm in (("ff", "ff.step"), ("sac41", "native.step")):
            for point, result in new["trials"][name].items():
                prior = old[name][i]["trials"][arm][point]
                for key in ("success", "slip_mm", "peak_n", "shear_ns", "finish_s", "ordered", "executed_mm_ms"):
                    np.testing.assert_allclose(result[key], prior[key], rtol=0, atol=1.e-8)
                logs.append([condition["period_s"], condition["start_phase_deg"], name, point])
    condition = study.split_cases(study.SPEC, "calibration")[1]
    schedule = variant["schedule"]
    inverse = variant.get("inverse")
    controller = study.ScheduledCartesian if inverse else study.ScheduledTracking
    options = {"tuning": inverse} if inverse else {"gains": variant["gains"]}
    run = make_run(condition, controller=controller, spec=study.SENSOR, schedule=schedule, **options, **TRACKING)
    # This arm never enters reset() and never reads an integration snapshot.
    first = [run.place(i) for i in range(2)]
    p = run.prepare_placement(2)
    env = ResidualEnv([{"case": condition}], run=run)
    env.layers, env.placement = first, p
    obs = env.observe()
    err = error_points(condition, study.SPEC)["minus_plus"]
    for turn in range(2):
        cmd = study.ACTORS["sac41"](obs, turn)
        obs, _, _, _, result = env.step(np.clip(cmd + (err if turn else 0.), -1., 1.))
    restored = study.evaluate_one((condition, {**variant, "arms": frozen["arms"][1:]}), probes=["minus_plus"])
    test = restored["trials"]["sac41"]["minus_plus"]
    expected = {"success": result["metrics"]["success"], "slip_mm": result["post_release_slip_mm"],
                "peak_n": result["metrics"]["layers"][-1]["touch_peak_n_100ms"],
                "finish_s": result["metrics"]["task_finished_s"], "transport_shift_s": run.shifts}
    for key, value in expected.items():
        np.testing.assert_allclose(test[key], value, rtol=0, atol=1.e-8)
    write_json(destination, {"historical_replays": logs, "uninterrupted_case": condition,
                             "uninterrupted_comparison": expected, "tolerance": 1.e-8})


def release_trace(config, variant, directory):
    """Plot an uninterrupted fourth-layer landing for a specified calibration case."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import font_manager

    condition = study.case(1.387, 54.5, [.22, .24])
    chinese = any(font.name == "Noto Sans SC" for font in font_manager.fontManager.ttflist)
    if chinese:
        plt.rcParams["font.family"] = "Noto Sans SC"
    sensor = read_json(config["transfer_protocol"])["load_transfer"]
    methods = [("Original feedforward", study.TrayTracking, {"gains": variant["gains"]}, "#915148"),
               ("Phase + pose control", study.ScheduledCartesian,
                {"tuning": variant["inverse"], "schedule": variant["schedule"]}, "#006c71")]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained")
    measurements = []
    for label, controller, options, color in methods:
        run = make_run(condition, controller=controller, spec=sensor, **options, **TRACKING)
        samples = []

        def sample(run, stage):
            if run.data.time >= 18.8:
                pos = run.data.xpos[run.blocks]
                samples.append([run.data.time, run.support_force(3), 1000*(pos[3, 1]-pos[2, 1])])

        run.on_step = sample
        layers = [run.place(i) for i in range(3)]
        layers.append(run.complete_placement(run.prepare_placement(3), xy_offset=(0., -.001), descent_shift_s=.020))
        result = run.evaluate_stack(layers)
        t, force, lateral = np.asarray(samples).T
        opened = run.releases[-1]["start_s"]
        finished = result["task_finished_s"]
        close = (t >= opened - .30) & (t <= opened + .22)
        post = t >= finished - 1.e-8
        legend = ("原强前馈" if controller is study.TrayTracking else "相位调度与落点修正") if chinese else label
        axes[0].plot(t[close] - opened, force[close], color=color, label=legend, lw=1.5)
        axes[1].plot(t[post] - finished, lateral[post] - lateral[post][0], color=color, lw=2)
        layers = result["layers"]
        measurements.append({"method": label, "success": result["success"], "open_s": float(opened),
                             "touch_s": layers[-1]["first_touch_s"], "peak_n": layers[-1]["touch_peak_n_100ms"],
                             "finish_s": finished, "post_release_cycle": result["post_release_cycle"]})
    axes[0].axvline(0., color="#929ba2", ls="--", lw=1)
    axes[0].set(title="第四块何时获得承托" if chinese else "Fourth block touches its support",
                xlabel="相对开爪指令的时间（s）" if chinese else "Time from open command (s)",
                ylabel="第三、四层之间的法向接触力（N）" if chinese else "Normal contact force (N)")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(title="撤手后第四块是否滑出" if chinese else "Fourth block after arm withdrawal",
                xlabel="撤手后的时间（s）" if chinese else "Time from arm withdrawal (s)",
                ylabel="顶块相对第三块的横向位移变化（mm）" if chinese else "Top-to-third lateral displacement change (mm)")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("同一低摩擦工况     周期 1.387 s，初相位 54.5°，末层误差 −1 mm / +20 ms" if chinese
                 else "Same fast tray, same execution error    |    1.387 s, 54.5°, −1 mm / +20 ms", fontsize=13)
    fig.savefig(directory / "release_trace.png", dpi=170)
    plt.close(fig)
    write_json(directory / "release_trace.json", {"case": condition, "fourth_error_mm_ms": [-1, 20],
                                                  "methods": measurements})


def audit_confirmation():
    import hashlib
    from sim.course_ablation import CORNERS
    from sim.target90_report import by_method, generate_report
    from sim.target90_study import BASE, PROTOCOL, REPORT, ROOT
    from sim.residual_task import MAX_OFFSET_M, MAX_SHIFT_S

    spec, selection = read_json(PROTOCOL), read_json(REPORT / "selection.json")
    config = read_json(BASE / "confirmation/config.json")
    summary = BASE / "confirmation/summary.json"
    data = read_json(summary)
    if config["variants"][0] != {**selection["variant"], "label": "primary"}:
        raise ValueError("Frozen selection differs from the evaluated controller")
    for file, expected in selection["hashes"].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input changed: {file}")
    cases = {(c["period_s"], c["start_phase_deg"], c["condition"]) for c in study.split_cases(spec, "confirmation")}
    methods = by_method(data)
    if set(methods) != set(config["labels"]) or any(set(group) != cases for group in methods.values()):
        raise ValueError("Held-out conditions differ between methods")
    tested = 0
    error = np.array([spec["execution_error"]["offset_mm"], spec["execution_error"]["timing_ms"]])
    limits = np.array([1000*MAX_OFFSET_M, 1000*MAX_SHIFT_S])
    schedule = selection["variant"]["schedule"]
    for (period, _, surface), arms in methods["primary"].items():
        for points in arms.values():
            expected = {"clean"} if surface == "periodic" else {"clean", *CORNERS, "interior"}
            if set(points) != expected:
                raise ValueError("Unexpected set of physical error probes")
            if surface == "periodic":
                continue
            for corner, signs in CORNERS.items():
                trial = points[corner]
                cmd = np.clip(np.array(trial["command_mm_ms"][-1]) + error * signs, -limits, limits)
                cmd[1] = np.rint(cmd[1] / 2.) * 2.
                np.testing.assert_allclose(trial["executed_mm_ms"][-1], cmd, rtol=0., atol=1.e-6)
                shifts = trial.get("transport_shift_s", [])
                active = period <= schedule.get("cutoff", 2.)
                if (active and len(shifts) != 4) or max(map(abs, shifts), default=0.) > schedule["limit_s"] + 1.e-8:
                    raise ValueError("Arm schedule exceeded the registered time budget")
                tested += 1
    generate_report(data, selection, config, spec, REPORT)
    m = read_json(REPORT / "comparison.json")["methods"]["primary"]
    result = {"selected": selection["id"], "met_90_percent": m["rate"] >= .90, "rate": m["rate"],
              "unique_physical_conditions": len(cases), "matched_methods": len(methods),
              "checked_fourth_actions": tested, "saturated_primary_actions": m["clipped"],
              "sha256_raw_confirmation": hashlib.sha256(summary.read_bytes()).hexdigest(),
              "frozen_hashes_verified": len(selection["hashes"]), "cadence_s": spec["cadence_s"]}
    write_json(REPORT / "audit.json", result)
    return result


def main():
    from time import sleep
    from sim.target90_study import BASE
    pid = int((BASE / "study/pid").read_text())
    proc = Path(f"/proc/{pid}/stat")
    identity = proc.read_text().split()[21] if proc.exists() else None
    while not (BASE / "study/summary.json").exists():
        state = proc.read_text().split() if proc.exists() else []
        if not state or state[2] == "Z" or state[21] != identity:
            raise RuntimeError("Upstream evaluation ended without a completed report")
        sleep(10)
    write_json(Path("summary.json"), audit_confirmation())
