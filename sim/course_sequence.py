"""Start or resume the pre-registered sequence using generic supervisor and worker argv."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import sleep

from sim.course_freeze import LOCK, PROTOCOL, ROOT, digest, freeze, read


RUN = Path("runs/final-project/course-ablation")
PUBLIC = Path("results/course_ablation")


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def environment(root, run):
    return {**os.environ, "PATH": str(root / ".conda/envs/carryplace/bin") + ":" + os.environ["PATH"],
            "PYTHONPATH": str(run / "source"), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "MPLCONFIGDIR": str(run / "cache")}


def prepare(root=ROOT):
    run = root / RUN
    run.mkdir(parents=True, exist_ok=True)
    if (run / "manifest.json").is_file():
        verify(run)
        return
    freeze(root)
    spec = read(root / PROTOCOL)
    archive = spec["archives"]
    source = run / "source"
    shutil.copytree(root / "sim", source / "sim", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
    shutil.copytree(root / "assets", source / "assets", dirs_exist_ok=True)
    inputs = run / "inputs"
    inputs.mkdir(exist_ok=True)
    for src, dst in ((root / PROTOCOL, "protocol.json"), (root / LOCK, "baseline.lock.json"),
                     (root / PUBLIC / "PROTOCOL.md", "PROTOCOL.md"),
                     (root / "configs/placement_study.json", "transfer.json")):
        shutil.copyfile(src, inputs / dst)
    archived_states = read(root / archive["bank"])
    save(inputs / "development.json", {k: archived_states[k] for k in ("train", "validation")})
    original_weights = {}
    for name in ("sac", "td3", "q"):
        ext = ".pt" if name == "q" else ".zip"
        target = inputs / (name + ext)
        shutil.copyfile(root / archive[name] / ("policy" + ext), target)
        original_weights[name] = str(target)
    for seed in spec["seeds"]:
        shutil.copyfile(root / archive["jitter"].format(seed=seed) / "policy.zip", inputs / f"jitter-{seed}.zip")

    workers = spec["evaluation_workers"]
    dev = str(inputs / "development.json")
    common = {"protocol": str(inputs / "protocol.json"), "transfer_protocol": str(inputs / "transfer.json")}
    jobs = {}

    def job(name, module, config, artifact, after=()):
        folder = run / name
        folder.mkdir(exist_ok=True)
        save(folder / "config.json", {**common, **config})
        (folder / "worker.py").write_text(
            f'from {module} import main\n\nif __name__ == "__main__":\n    main()\n', encoding="utf-8")
        jobs[name] = {"after": list(after), "artifact": artifact}

    # Preflight replays are cheap enough to repeat on the frozen source and frozen weights.
    job("archive-check", "sim.course_ablation", {"stage": "witness", "bank": str(root / archive["bank"]),
        "archive_bank": str(root / archive["original_bank"]), "original_results": str(root / archive["sac_results"]),
        "jitter_results": str(root / archive["tolerance_results"].format(seed=41)),
        "extra_results": {n: str(root / archive[n + "_results"]) for n in ("td3", "q")},
        "weights": {"ff": None, **original_weights, "jitter": str(inputs / "jitter-41.zip")}},
        "witness.json")
    job("mechanism", "sim.course_mechanism",
        {"bank": dev, "workers": workers, "weight": str(inputs / "jitter-41.zip")}, "MECHANISM.md", ["archive-check"])
    for seed in spec["seeds"]:
        for cell in ("native", "bounded"):
            job(f"{cell}-{seed}", "sim.course_ablation",
                {"stage": "train", "bank": dev, "algorithm": "sac", "cell": cell,
                 "steps": spec["decisions"], "workers": spec["training_workers"], "seed": seed},
                "training.json", ["archive-check"])

    banks = {"validation": dev, "test": str(run / "test-prefixes/bank.json")}
    select_path = str(run / "selection/selection.json")
    train_names = [n for n in jobs if n.startswith(("native-", "bounded-"))]
    arms = {f"{cell}.{release}": {"actor": cell, "release": release, "headroom": spec["cells"][cell]["headroom"]}
            for cell, releases in spec["release_arms"].items() for release in releases}

    def evaluation(seed, split):
        weights = {cell: str(inputs / f"jitter-{seed}.zip") if cell == "jitter" else
                   str(run / f"{cell}-{seed}/policy.zip") for cell in spec["cells"]}
        return {"stage": "evaluate", "workers": workers, "seed": seed, "split": split,
                "bank": banks[split], "weights": weights, "arms": arms}

    for seed in spec["seeds"]:
        for cell in ("focused", "combined"):
            job(f"{cell}-{seed}", "sim.course_ablation",
                {"stage": "train", "bank": dev, "algorithm": "sac", "cell": cell,
                 "steps": spec["decisions"], "workers": spec["training_workers"], "seed": seed},
                "training.json", train_names)
        job(f"validation-{seed}", "sim.course_ablation", evaluation(seed, "validation"), "summary.json",
            [f"{c}-{seed}" for c in spec["cells"] if c != "jitter"])
    vals = [f"validation-{s}" for s in spec["seeds"]]
    job("selection", "sim.course_report", {"stage": "select",
        "inputs": [str(run / n / "summary.json") for n in vals]}, "selection.json", vals)
    job("test-prefixes", "sim.course_ablation", {"stage": "prepare", "workers": workers}, "bank.json", ["selection"])
    ref_arms = {f"{c}.step": {"actor": c, "release": "step", "headroom": False} for c in ("ff", "sac", "td3", "q")}
    ref_arms["ff.ramp"] = {"actor": "ff", "release": "ramp", "headroom": False}
    job("test-references", "sim.course_ablation", {"stage": "evaluate", "weights": {"ff": None, **original_weights},
        "arms": ref_arms, "bank": banks["test"], "prebuilt": True, "split": "test", "workers": workers},
        "summary.json", ["test-prefixes"])
    for seed in spec["seeds"]:
        job(f"test-{seed}", "sim.course_ablation", evaluation(seed, "test"), "summary.json", ["test-prefixes"])
    for seed in spec["seeds"]:
        job(f"masks-{seed}", "sim.course_ablation", {**evaluation(seed, "test"), "selection": select_path},
            "summary.json", [f"test-{seed}"])
    tests = [f"test-{s}" for s in spec["seeds"]]
    masks = [f"masks-{s}" for s in spec["seeds"]]
    job("report", "sim.course_report", {"stage": "report", "selection": select_path,
        "references": str(run / "test-references/summary.json"),
        "factorials": [str(run / n / "summary.json") for n in tests],
        "masks": [str(run / n / "summary.json") for n in masks]}, "RESULTS.md",
        ["mechanism", "test-references", *tests, *masks])
    (run / "worker.py").write_text('from sim.course_sequence import supervise\n\n'
                                   'if __name__ == "__main__":\n    raise SystemExit(supervise())\n')
    files = [p for dir_ in (inputs, source) for p in dir_.rglob("*") if p.is_file()]
    files += [run / "worker.py", *(run / n / f for n in jobs for f in ("config.json", "worker.py"))]
    save(run / "manifest.json", {"max_parallel": spec["max_parallel"], "jobs": jobs,
         "publish": str(root / PUBLIC), "created_utc": now(),
         "inputs_sha256": {str(p.relative_to(run)): digest(p) for p in sorted(files)}})


def verify(run):
    manifest = read(run / "manifest.json")
    for file, expected in manifest["inputs_sha256"].items():
        if digest(run / file) != expected:
            raise ValueError(f"Frozen input changed: {file}")
    return manifest


def publish(run, manifest, job, names):
    dest = Path(manifest["publish"])
    for file in names:
        tmp = dest / (file + ".tmp")
        shutil.copyfile(run / job / file, tmp)
        tmp.replace(dest / file)


def supervise():
    run = Path.cwd()
    with (run / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = verify(run)
        jobs = manifest["jobs"]
        statefile = run / "status.json"
        state = read(statefile) if statefile.exists() else {"stages": {}}
        state.update(pid=os.getpid(), status="running", started_at=now())
        for name, job in jobs.items():
            record = state["stages"].get(name, {})
            if record.get("status") == "completed":
                if digest(run / name / job["artifact"]) != record["artifact_sha256"]:
                    raise ValueError(f"Completed output changed: {name}")
                continue
            if record.get("status") == "running" and Path(f'/proc/{record["pid"]}/cwd').resolve() == run / name:
                raise RuntimeError(f"Prior worker still owns {name}")
            state["stages"][name] = {"status": "queued"}
        save(statefile, state)
        active = {}
        while True:
            stages = state["stages"]
            for name, proc in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                target = run / name / jobs[name]["artifact"]
                ok = code == 0 and target.is_file()
                stages[name].update(status="completed" if ok else "failed", finished_at=now(), exit_code=code)
                if ok:
                    stages[name]["artifact_sha256"] = digest(target)
                    if name == "mechanism":
                        publish(run, manifest, name, ("mechanism.json", "mechanism.png", "MECHANISM.md"))
                del active[name]
                save(statefile, state)
            for name, spec in jobs.items():
                if stages[name]["status"] != "queued":
                    continue
                before = [stages[n]["status"] for n in spec["after"]]
                if any(s in ("failed", "blocked") for s in before):
                    stages[name].update(status="blocked", finished_at=now())
                    save(statefile, state)
                elif all(s == "completed" for s in before) and len(active) < manifest["max_parallel"]:
                    folder = run / name
                    with (folder / "stdout.log").open("a") as log:
                        proc = subprocess.Popen(["python", "-u", "worker.py"], cwd=folder,
                                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    active[name] = proc
                    stages[name].update(status="running", started_at=now(), pid=proc.pid)
                    save(statefile, state)
            if not active and all(s["status"] != "queued" for s in stages.values()):
                break
            sleep(2)
        complete = all(s["status"] == "completed" for s in stages.values())
        if complete:
            verify(run)
            publish(run, manifest, "report", ("comparison.json", "ablation.png", "RESULTS.md"))
        state.update(status="completed" if complete else "failed", finished_at=now())
        save(statefile, state)
        return int(not complete)


def launch(root=ROOT):
    run = root / RUN
    verify(run)
    if (run / "status.json").exists() and read(run / "status.json")["status"] == "completed":
        return print("Completed sequence is already available.")
    with (run / "supervisor.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return print("Existing supervisor is active.")
    with (run / "supervisor.log").open("a") as log:
        process = subprocess.Popen(["python", "-u", "worker.py"], cwd=run, env=environment(root, run),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    print("Supervisor PID", process.pid, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "launch"))
    action = parser.parse_args().action
    {"prepare": prepare, "launch": launch}[action]()
