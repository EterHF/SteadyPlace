"""Paired evaluation, with job-level metrics and explicit measurement coverage."""

import csv
from collections import defaultdict
from statistics import median

from sim.rollout import rollout
from sim.scenarios import PROFILES

MAIN = ("single", "single_anchor", "m2", "m2_both")
ABLATION = (*MAIN, "m2_anchor", "m2_center", "m2_learned")
FACTORIAL = tuple(base + suffix for base in ("single", "m2")
                  for suffix in ("", "_anchor", "_center", "_both"))
RULES = ("fixed_split", "coupled")
METRICS = ("off_mm", "slip_mm", "peak_n", "work_s")
COVERAGE = ("attempts", "off_count", "slip_count", "peak_count")


def comparisons(suite):
    """(case list, methods, profiles). Keep ablations on the split they were run on."""
    disturbed = PROFILES[1:]
    if suite in ("main", "ablation", "all"):
        methods = MAIN if suite == "main" else ABLATION
        yield "fresh", methods, disturbed
    if suite in ("robustness", "all"):
        yield "fresh", MAIN, ("quiet", "shift")
    if suite in ("contact", "all"):
        yield "test", RULES, disturbed
    if suite in ("mechanics", "all"):
        yield "test", ("plain", "m1", "m2", "m3", "m4", "m1_frozen", "m2_frozen"), disturbed
    if suite in ("review", "all"):
        yield "test", ("single", "m2"), disturbed
    if suite == "factorial":
        yield "fresh", FACTORIAL, disturbed
    if suite == "matched":
        yield "fresh", ("matched", "matched_both", "m2", "m2_both"), disturbed
    if suite == "stability":
        yield "fresh", ("m2_both", "m2_active", "m2_balance", "m2_guard",
                        "m2_residual", "m2_risk"), disturbed
    if suite == "transport":
        yield "transport", ("single_both", "m2_both", "m2_balance"), disturbed
    if suite == "timing":
        yield "timing", ("m2_both", "m2_balance"), None
    if suite == "height":
        yield "height", ("coupled", "single_both", "m2_both", "m2_balance"), None
    if suite == "vision":
        yield "vision", ("m2_both", "m2_active"), None


def extend_cases(plan, groups):
    from supplementary.conditions import height_cases, timing_cases, vision_cases

    fresh = plan["fresh"]
    for split, _, _ in groups:
        if split == "transport":
            plan[split] = fresh
        elif split == "vision":
            plan[split] = vision_cases(fresh) + [c for c in fresh if c["profile"] == "shift"]
        elif split == "height":
            plan[split] = height_cases(fresh)
        elif split == "timing":
            plan[split] = timing_cases(fresh)


def evaluate(task):
    split, case, method, seed, actor, forecast, upper, review = task
    data = rollout(case, method, actor, forecast=forecast, upper=upper, review=review,
                   transport=split == "transport")
    robot, scores = data["robot"], data["release"]
    if len(scores) != robot["attempts"]:
        raise ValueError("Missing release record")
    offsets = [1000.0 * abs(s["off"]["center_offset_y_m"]) for s in scores if s["off"]]
    slips = [s["early_slip_mm"] for s in scores if s["early_slip_mm"] is not None]
    job = case["job"]
    calls = data.get("calls", [])
    plans = [c["physics"] for c in calls if c["physics"] is not None]
    visible = final_visible = None
    if split == "height":
        from supplementary.conditions import nominal_visible

        visible = nominal_visible(job)
        final_visible = nominal_visible(job, final=True)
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
        calls=len(calls),
        rechecks=robot.get("rechecks", 0),
        margin_count=sum(p["margin"] is not None for p in plans),
        multi_count=sum(p["support_count"] >= 2 for p in plans),
        residual_allowed=sum(p["residual"] > 0 for p in plans),
        adjusted=sum(abs(c["offset_m"] - c["physics"]["offset"]) > 1e-8
                     for c in calls if c["physics"] is not None),
        visible_before_last=visible,
        visible_final=final_visible,
        transport=robot.get("transport"),
    )


def tasks(plan, groups, seed, actors, forecast, smoke, review):
    seen = set()
    for split, methods, profiles in groups:
        cases = [c for c in plan[split] if profiles is None or c["profile"] in profiles]
        if smoke:
            # Use a real stress condition, rather than the quiet control, for each new sweep.
            sample = {"vision": "delay_200", "timing": "open_2.4_pos", "height": "height_6"}.get(split)
            cases = [next(c for c in cases if c["profile"] == sample)] if sample else cases[:1]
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
                    actors.get(method) if method in ("m2_learned", "m2_residual", "m2_risk") else None,
                    inspect,
                )


def transport_rows(rows):
    for row in rows:
        for mode, trace in (row.get("transport") or {}).items():
            identifiers = {k: row[k] for k in ("method", "case", "profile", "seed", "pair")}
            yield dict(identifiers, mode=mode, **trace)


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
    from supplementary.effects import contrast, effects

    by_method = defaultdict(dict)
    for r in rows:
        if r["split"] == "fresh" and r["profile"] in PROFILES[1:]:
            by_method[r["method"]][r["pair"], r["case"], r["profile"], r["seed"]] = r["six"]
    pairs = [("m2_both", name) for name in sorted(by_method) if name != "m2_both"]
    pairs.extend([("m2_residual", "m2_balance"), ("m2_risk", "m2_balance"),
                  ("m2_risk", "m2_residual"), ("m2", "matched"), ("m2_guard", "m2_balance")])
    for name, baseline in pairs:
        if baseline not in by_method or name not in by_method:
            continue
        current, base = by_method[name], by_method[baseline]
        if current.keys() != base.keys():
            raise ValueError("Comparisons require identical jobs, profiles and seeds")
        yield from contrast("fresh", "disturbed", name, baseline,
                            ((k[0], x, base[k]) for k, x in current.items()))
    yield from effects(rows)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
