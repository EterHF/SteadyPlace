"""Reproduce validation, freeze one controller, then run paired independent confirmation."""

from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from sim.learn_baselines import write_json
from sim.placement_study import read_json
from sim.stack_target90 import CORNERS, split_cases
from sim.target90_report import by_method, generate_report, summarize
from sim.tracking_stack import CALIBRATED_DAMPING_NS_PER_M

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/final-project/stack-target90"
REPORT = ROOT / "results/stack_target90"
PROTOCOL = ROOT / "configs/stack_target90.json"
GAINS = [7., CALIBRATED_DAMPING_NS_PER_M]
POSE = {"xy": 26, "z": 18, "rotation": 20, "all_segments": True, "handoff": {"anchor": 0., "preload_mm": .7}}


def arms(actor, fast=None):
    if actor == "ff":
        return [{"name": "fixed", "actor": "ff"}]
    return [{"name": f"SAC-{s}", "actor": f"sac{s}", **({"fast_scale": fast} if fast is not None else {})}
            for s in read_json(PROTOCOL)["seeds"]]


def variant(name, actor, phase=None, limit=None, pose=False, fast_only=False, fast_scale=None):
    v = {"label": name, "gains": GAINS, "arms": arms(actor, fast_scale)}
    if pose:
        v["inverse"] = POSE
        if fast_only:
            v["inverse_cutoff"] = 1.405
    if phase is not None:
        v["schedule"] = {"phase_deg": phase, "limit_s": limit, **({"cutoff": 1.405} if fast_only else {})}
    return v


def validation_set():
    return [variant("native", "sac"), variant("ff", "ff"),
            variant("pose-0-fixed", "ff", 0, .32, True),
            variant("pose-0-fast-fixed", "ff", 0, .32, True, True),
            variant("pose-0-fast-hybrid", "sac", 0, .32, True, True, 0.),
            variant("pose-30-sac", "sac", 30, .28, True),
            variant("pose-30-fast-sac", "sac", 30, .28, True, True),
            variant("pose-60-sac", "sac", 60, .12, True),
            variant("pose-60-fast-sac", "sac", 60, .12, True, True),
            variant("original-120-fast-hybrid", "sac", 120, .32, False, True, 0.),
            variant("original-90-fast-sac", "sac", 90, .28, False, True)]


def make_config(split, variants):
    return {"protocol": str(PROTOCOL), "transfer_protocol": str(ROOT / "configs/placement_study.json"),
            "weights": {"ff": None, **{f"sac{s}": str(ROOT / f"runs/final-project/course-ablation/native-{s}/policy.zip")
                                       for s in read_json(PROTOCOL)["seeds"]}},
            "split": split, "probes": ["clean", *CORNERS, *(["interior"] if split == "confirmation" else [])],
            "variants": variants, "workers": int(os.environ.get("STUDY_WORKERS", 26))}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe(v):
    s = v["schedule"]
    text = (f"每层装载运输与空载撤离共用固定时间，调度器在相差 180° 的两段输送相位中选择最近的 "
            f"{s['phase_deg']}° 目标。每层的调度上限为 ±{s['limit_s']:.2f} s。")
    if "inverse" in v:
        text += "六维逆动力学跟踪夹爪位姿，并在触台前根据所持方块偏心、朝向和支撑面高度修正落点。"
    if "cutoff" in s:
        text += "该改动用于设定的托盘周期不高于 1.405 s 的工况，另外两个周期使用原跟踪器。"
    if len(v["arms"]) == 1:
        text += "这套控制器使用确定性控制律。"
    elif v["arms"][0].get("fast_scale", 1.) == 0:
        text += "最快工况采用确定性控制，中、慢工况由冻结的两阶段 SAC 修正第三和第四层。"
    else:
        text += "第三和第四层由已有两阶段 SAC 输出落点与下降时序残差。"
    return text


def choose(config, result, spec):
    groups = by_method(result)
    scores = {}
    candidates = []
    for i, v in enumerate(config["variants"]):
        name = v["label"]
        m = summarize(groups[name], spec, "validation")
        scores[name] = {k: m[k] for k in ("rate", "fast_rate", "nominal_rate", "counts")}
        if name not in ("ff", "native") and m["nominal_rate"] >= .95:
            complexity = int("inverse" in v) + int(len(v["arms"]) > 1) + int("cutoff" in v["schedule"])
            candidates.append((m["rate"], m["fast_rate"], -complexity, -i, v))
    if not candidates or max(candidates)[0] < .9:
        write_json(REPORT / "validation.json", scores)
        raise RuntimeError("Validation target not met. Confirmation remains unopened.")
    v = max(candidates)[-1]
    return {"id": v["label"], "variant": v, "description": describe(v), "scores": scores,
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "hashes": {str(p.relative_to(ROOT)): digest(p) for p in
                       [PROTOCOL, BASE / "validation/config.json", BASE / "validation/summary.json",
                        *[ROOT / f"sim/{x}.py" for x in ("stack_target90", "cartesian_tracking", "arm_schedule", "course_ablation",
                                                        "residual_task", "load_transfer", "stack")],
                        *[Path(w) for w in config["weights"].values() if w]]}}


def confirmation_set(selection):
    choice = selection["variant"]
    main = {**choice, "label": "primary"}
    labels = {"primary": "入选方案", "native": "原两阶段 SAC", "ff": "原强前馈"}
    variants = [main, variant("native", "sac"), variant("ff", "ff")]
    unscheduled = {**choice, "label": "unscheduled"}
    unscheduled.pop("schedule")
    variants.append(unscheduled)
    labels["unscheduled"] = "关闭相位调度"
    rotated = deepcopy(choice)
    rotated["label"] = "rotated"
    rotated["schedule"]["phase_deg"] = (rotated["schedule"]["phase_deg"] + 90) % 180
    variants.append(rotated)
    labels["rotated"] = "同时间额度，相位平移 90°"
    if "inverse" in choice:
        simple = {**choice, "label": "original-tracker"}
        simple.pop("inverse")
        simple.pop("inverse_cutoff", None)
        variants.append(simple)
        labels["original-tracker"] = "相同调度，恢复原跟踪器"
    toggle = {**choice, "label": "toggle-sac", "arms": arms("ff" if len(choice["arms"]) > 1 else "sac")}
    variants.append(toggle)
    labels["toggle-sac"] = "关闭 SAC 残差" if len(choice["arms"]) > 1 else "叠加原 SAC 残差"
    return {**make_config("confirmation", variants), "labels": labels}


def check_splits(spec):
    previous = {v["start_phase_deg"] for v in split_cases(spec, "calibration") + split_cases(spec, "validation")}
    for f in ("course_ablation", "placement_study", "residual_experiments"):
        old = read_json(ROOT / f"configs/{f}.json")
        for k, values in old.items():
            if k.endswith("phases_deg"):
                previous.update(values)
    lib = BASE / "phase-library/library.json"
    if lib.exists():
        for row in read_json(lib)["rows"]:
            previous.add(row["case"]["start_phase_deg"])
    new = split_cases(spec, "confirmation")
    phases = {v["start_phase_deg"] for v in new}
    if phases & previous or len(phases) != spec["confirmation_phase_bins"] * len(spec["periods_s"]):
        raise ValueError("Non-independent confirmation phase")


def stage(config):
    directory = BASE / config["split"]
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / "config.json"
    if file.exists() and read_json(file) != config:
        raise ValueError(f"Configuration changed in {config['split']}")
    if not file.exists():
        write_json(file, config)
    if not (directory / "summary.json").exists():
        (directory / "worker.py").write_text("from sim.stack_target90 import main\n\nif __name__ == '__main__':\n    main()\n")
        env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
               "PYTHONPATH": str(ROOT), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "PYTHONNOUSERSITE": "1"}
        with (directory / "stdout.log").open("a") as log:
            with subprocess.Popen(["python", "-u", "worker.py"], cwd=directory, env=env,
                                  stdout=log, stderr=subprocess.STDOUT) as worker:
                (directory / "pid").write_text(str(worker.pid) + "\n")
                if worker.wait():
                    raise RuntimeError(f"Worker failed in {config['split']}")
    return read_json(directory / "summary.json")


def run_study(directory):
    spec = read_json(PROTOCOL)
    validation = make_config("validation", validation_set())
    data = stage(validation)
    selection_file = REPORT / "selection.json"
    if selection_file.exists():
        selection = read_json(selection_file)
        for f, expected in selection["hashes"].items():
            if digest(ROOT / f) != expected:
                raise ValueError(f"Frozen input changed: {f}")
    else:
        selection = choose(validation, data, spec)
        write_json(selection_file, selection)
    check_splits(spec)
    confirm = confirmation_set(selection)
    data = stage(confirm)
    generate_report(data, selection, confirm, spec, REPORT)
    write_json(directory / "summary.json", {"finished": True, "selected": selection["id"], "report": str(REPORT / "RESULTS.md")})


def main():
    directory = BASE / "study"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_study(directory)


if __name__ == "__main__":
    main()
