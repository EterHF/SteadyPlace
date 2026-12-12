"""Paired contrasts for the experimental suites. Each bag is one resampling unit."""
from collections import defaultdict

import numpy as np


def contrast(group, condition, method, baseline, pairs):
    """One pair is (bag, candidate outcome, reference outcome). Outcomes may be rates."""
    pairs = list(pairs)
    if not pairs:
        return
    bags = defaultdict(list)
    for bag, current, reference in pairs:
        bags[bag].append(float(current) - float(reference))
    if len(bags) < 2:
        return
    sums, sizes = np.array([(sum(v), len(v)) for v in bags.values()]).T
    idx = np.random.default_rng(548923).integers(0, len(bags), (10000, len(bags)))
    lo, hi = np.quantile(sums[idx].sum(1) / sizes[idx].sum(1), [0.025, 0.975])
    yield dict(split=group, condition=condition, method=method, baseline=baseline,
               bags=len(bags), pairs=len(pairs), pp=round(100 * sums.sum() / sizes.sum(), 2),
               lower95=round(100 * lo, 2), upper95=round(100 * hi, 2))


def effects(rows):
    """Pair before averaging. A rule is not rerun for each training seed."""
    groups = defaultdict(dict)
    for r in rows:
        split, name, profile = r["split"], r["method"], r["profile"]
        if split not in ("height", "vision", "timing", "transport"):
            continue
        key = r["pair"], r["case"], r["seed"]
        if split == "transport":
            key += (profile,)
            for mode, branch in r["transport"].items():
                if branch["valid"]:
                    groups[split, name, mode][key] = int(branch["six"])
        else:
            groups[split, name, profile][key] = r["six"]
    for (split, name, profile), current in sorted(groups.items()):
        reference = {"height": "height_4", "transport": "nominal"}.get(split, "quiet")
        base = groups.get((split, name, reference))
        if base and profile != reference:
            if base.keys() != current.keys():
                raise ValueError("Unpaired conditions")
            pairs = ((k[0], x, base[k]) for k, x in current.items())
            yield from contrast(split, name, profile, reference, pairs)
        if split == "transport" or name == "m2_both":
            continue
        base = groups.get((split, "m2_both", profile))
        if not base:
            continue
        if name == "coupled":
            baseline = defaultdict(list)
            for k, value in base.items():
                baseline[k[:2]].append(value)
            if set(baseline) != {k[:2] for k in current}:
                raise ValueError("Rule and M2 require the same physical cases")
            pairs = ((k[0], x, np.mean(baseline[k[:2]])) for k, x in current.items())
        else:
            if base.keys() != current.keys():
                raise ValueError("Unpaired policies")
            pairs = ((k[0], x, base[k]) for k, x in current.items())
        yield from contrast(split, profile, name, "m2_both", pairs)


def transport_summary(rows):
    """Report both all submitted jobs and the subset eligible at withdrawal."""
    groups = defaultdict(list)
    for row in rows:
        for mode, b in (row.get("transport") or {}).items():
            groups[row["method"], mode].append((b, row["transport"]["nominal"]))
    for (name, mode), group in sorted(groups.items()):
        valid = [(x, y) for x, y in group if x["valid"]]
        yield dict(method=name, mode=mode, jobs=len(group), eligible=len(valid),
                   success=sum(x["six"] for x, _ in group),
                   recovered=sum(x["six"] and not y["six"] for x, y in valid),
                   lost=sum(y["six"] and not x["six"] for x, y in valid),
                   median_peak_acc_m_s2=float(np.median([x["peak_acc_m_s2"] for x, _ in group])),
                   median_rms_acc_m_s2=float(np.median([x["rms_acc_m_s2"] for x, _ in group])))
