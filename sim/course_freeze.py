"""Content-address the published baselines, verify the paired records and seal the new phases."""

from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path("configs/course_ablation.json")
LOCK = Path("results/course_ablation/baseline.lock.json")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def freeze(root=ROOT):
    protocol = read(root / PROTOCOL)
    paths = protocol["archives"]
    files = {str(PROTOCOL), "configs/residual_experiments.json", "configs/placement_study.json",
             paths["bank"], paths["original_bank"]}
    for name in ("sac", "td3", "q", "jitter"):
        for seed in protocol["seeds"] if name == "jitter" else [41]:
            folder = paths[name].format(seed=seed)
            files.update(f"{folder}/{file}" for file in
                         ("training.json", "config.json", "policy.pt" if name == "q" else "policy.zip"))
    files.update(paths[k] for k in ("sac_results", "td3_results", "q_results"))
    files.update(paths["tolerance_results"].format(seed=s) for s in protocol["seeds"])
    files.update(str(p.relative_to(root)) for p in (root / "assets").rglob("*") if p.is_file())
    legacy_modules = ["stack.py", "scene.xml", "tracking_stack.py", "residual_task.py",
                      "evaluate_contact_refinement.py", "learn_baselines.py", "learn_residuals.py",
                      "release_experiments.py", "predict_release.py", "paired_q.py"]
    for base in ("runs/final-project/residual-rl/recovery/source/sim",
                 "runs/final-project/placement-study/tolerance/source/sim"):
        files.update(f"{base}/{name}" for name in legacy_modules)
    files.add("runs/final-project/placement-study/tolerance/source/sim/tolerance_learning.py")
    files.update(f"sim/{name}" for name in [*legacy_modules, "load_transfer.py", "tolerance_learning.py"])

    original = read(root / paths["original_bank"])
    newer = read(root / paths["bank"])
    if original["train"] != newer["train"] or original["validation"] != newer["validation"]:
        raise ValueError("The archived training or validation states changed")
    prior = {r["case"]["start_phase_deg"] for b in [original, newer] for group in b.values() for r in group}
    phases = protocol["test_phases_deg"]
    if prior.intersection(phases) or len(phases) != len(set(phases)):
        raise ValueError("Final test phases must be new")
    older = {k: read(root / paths[f"{k}_results"])["cases"] for k in ("sac", "td3", "q")}
    methods = {"feedforward": [], "sac": [], "td3": [], "fitted_q": []}
    for s, t, q, bank in zip(older["sac"], older["td3"], older["q"], original["test"], strict=True):
        if not s["case"] == t["case"] == q["case"] == bank["case"]:
            raise ValueError("Archived case identities disagree")
        ff = s["methods"]["strong_feedforward"]
        if not ff == t["methods"]["strong_feedforward"] == q["methods"]["strong_feedforward"]:
            raise ValueError("Archived physical references disagree")
        for name, result in (("feedforward", ff), ("sac", s["methods"]["sac"]),
                             ("td3", t["methods"]["td3"]), ("fitted_q", q["methods"]["sequential_q_greedy"])):
            methods[name].append((s["case"]["condition"], result["metrics"]["success"]))
    historical = {name: {condition: [sum(bool(ok) for c, ok in trials if c == condition),
                                      sum(c == condition for c, _ in trials)]
                         for condition in ("periodic", "low_friction")} for name, trials in methods.items()}
    jitter = {}
    for seed in protocol["seeds"]:
        rows = read(root / paths["tolerance_results"].format(seed=seed))["cases"]
        if [r["case"] for r in rows] != [r["case"] for r in newer["test"]]:
            raise ValueError("Archived jitter conditions disagree")
        low = [r for r in rows if r["case"]["condition"] == "low_friction"]
        jitter[str(seed)] = [sum(r["results"][kind]["sac"]["metrics"]["success"]
                                 for r in low for kind in ("early", "late")), 2 * len(low)]
        metadata = read(root / paths["jitter"].format(seed=seed) / "training.json")
        if [metadata[k] for k in ("seed", "decisions", "updates", "workers")] != [seed, 4320, 4192, 16]:
            raise ValueError("Archived jitter training budget differs")
    document = {"protocol_version": protocol["version"],
                "archived_counts": historical, "archived_two_error_jitter": jitter,
                "split_sizes": {"train": len(newer["train"]), "validation": len(newer["validation"]),
                                "fresh_test": len(phases) * len(protocol["test_periods_s"]) * 2},
                "sha256": {name: digest(root / name) for name in sorted(files)}}
    target = root / LOCK
    if target.exists():
        if document != read(target):
            raise ValueError("An input differs from the frozen baseline manifest")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return document


if __name__ == "__main__":
    locked = freeze()
    print(locked["archived_counts"], locked["archived_two_error_jitter"], locked["split_sizes"])
