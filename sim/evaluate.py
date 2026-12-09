"""Paired evaluation, with job-level metrics and explicit measurement coverage."""

import csv
from collections import defaultdict
from statistics import median

import numpy as np

from sim.rollout import rollout
from sim.scenarios import PROFILES

MAIN = ("single", "single_anchor", "m2", "m2_both")
RULES = ("fixed_split", "coupled")
METRICS = ("off_mm", "slip_mm", "peak_n", "work_s")
COVERAGE = ("attempts", "off_count", "slip_count", "peak_count")


def comparisons(suite):
    """(case list, methods, profiles). Keep ablations on the split they were run on."""
    disturbed = PROFILES[1:]
    if suite in ("main", "ablation", "all"):
        methods = MAIN if suite == "main" else (*MAIN, "m2_anchor", "m2_center", "m2_learned")
        yield "fresh", methods, disturbed
    if suite in ("robustness", "all"):
        yield "fresh", MAIN, ("quiet", "shift")
    if suite in ("contact", "all"):
        yield "test", RULES, disturbed
    if suite in ("mechanics", "all"):
        yield "test", ("plain", "m1", "m2", "m3", "m4", "m1_frozen", "m2_frozen"), disturbed
    if suite in ("review", "all"):
        yield "test", ("single", "m2"), disturbed


def evaluate(task):
    split, case, method, seed, actor, forecast, upper, review = task
    data = rollout(case, method, actor, forecast=forecast, upper=upper, review=review)
    robot, scores = data["robot"], data["release"]
    if len(scores) != robot["attempts"]:
        raise ValueError("Missing release record")
    offsets = [1000.0 * abs(s["off"]["center_offset_y_m"]) for s in scores if s["off"]]
    slips = [s["early_slip_mm"] for s in scores if s["early_slip_mm"] is not None]
    job = case["job"]
    return dict(
        split=split,
        method=method,
        seed=seed,
        case=job["key"],
        pair=job["pair"],
        profile=case["profile"],
        six=int(robot["six"]),
        cause=robot["cause"],
        work_s=robot["work_s"],
        peak_n=robot["peak_n"],
        off_mm=max(offsets, default=None),
        slip_mm=max(slips, default=None),
        attempts=robot["attempts"],
        frames_delivered=robot["delivered"],
        exposures=robot["exposures"],
        off_count=len(offsets),
        slip_count=len(slips),
        peak_count=robot["peak_count"],
        critical=data["geometry"].get("critical"),
        peak_to_tray=data["geometry"].get("peak_to_tray"),
    )


def tasks(plan, groups, seed, actors, forecast, smoke, review):
    seen = set()
    for split, methods, profiles in groups:
        cases = [c for c in plan[split] if c["profile"] in profiles]
        if smoke:
            cases = cases[:1]
        for method in methods:
            if (method in RULES) != (seed == 0):
                continue
            base = method.split("_")[0]
            for case in cases:
                key = (split, method, case["job"]["key"], case["profile"])
                if key in seen:
                    continue
                seen.add(key)
                inspect = review and split == "test" and method in ("single", "m2")
                yield (
                    split,
                    case,
                    method,
                    seed,
                    actors.get(base),
                    forecast if base == "m4" else None,
                    actors.get("m2_learned") if method == "m2_learned" else None,
                    inspect,
                )


def summarize(rows):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        k = tuple(row[key] for key in ("split", "method", "seed", "case", "profile"))
        if k in seen:
            raise ValueError(f"Duplicate trial {k}")
        seen.add(k)
        profile = row["profile"]
        condition = "disturbed" if profile in PROFILES[1:] else profile
        groups[row["split"], condition, row["method"]].append(row)
    for (split, condition, method), group in sorted(groups.items()):
        n = len(group)
        wins = sum(r["six"] for r in group)
        result = dict(
            split=split,
            condition=condition,
            method=method,
            success=wins,
            jobs=n,
            pct=round(100 * wins / n, 2),
        )
        for field in METRICS:
            values = [r[field] for r in group if r[field] is not None]
            result[field] = round(median(values), 3) if values else None
            result[field + "_jobs"] = len(values)
        result.update({field: sum(r[field] for r in group) for field in COVERAGE})
        yield result


def paired(rows):
    """Bootstrap bags, preserving both orders, all profiles and the paired training seeds."""
    by_method = defaultdict(dict)
    for r in rows:
        if r["split"] == "fresh" and r["profile"] in PROFILES[1:]:
            by_method[r["method"]][r["pair"], r["case"], r["profile"], r["seed"]] = r["six"]
    main = by_method.get("m2_both", {})
    for name, other in sorted(by_method.items()):
        if name == "m2_both":
            continue
        if main.keys() != other.keys():
            raise ValueError("Comparisons require identical jobs, profiles and seeds")
        bags = defaultdict(list)
        for k, success in main.items():
            bags[k[0]].append(100.0 * (success - other[k]))
        differences = np.array([np.mean(values) for values in bags.values()])
        if len(bags) < 2:
            continue
        rng = np.random.default_rng(548923)
        samples = rng.choice(differences, size=(10000, len(bags))).mean(axis=1)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        yield dict(
            method="m2_both",
            baseline=name,
            bags=len(bags),
            pp=round(differences.mean(), 2),
            lower95=round(lo, 2),
            upper95=round(hi, 2),
        )


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
