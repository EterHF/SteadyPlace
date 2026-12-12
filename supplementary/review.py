"""Post-hoc diagnostics, kept outside observations, rewards and decisions."""

from collections import defaultdict

import numpy as np

from sim.model import CATALOG


def order_results(rows, fresh):
    """Compare the two orders for the same bag, disturbance and seed after evaluation."""
    from sim.scenarios import PROFILES

    items = {}
    for case in fresh:
        job = case["job"]
        items[job["pair"], job["key"].rsplit("_", 1)[-1]] = job["items"]
    groups = defaultdict(dict)
    for row in rows:
        if row["split"] != "fresh" or row["method"] != "m2_both" or row["profile"] not in PROFILES[1:]:
            continue
        order = row["case"].rsplit("_", 1)[-1]
        groups[row["pair"], order][row["profile"], row["seed"]] = int(row["six"])
    for pair in sorted({p for p, _ in groups}):
        drawn, reverse = groups[pair, "drawn"], groups[pair, "reverse"]
        if drawn.keys() != reverse.keys():
            raise ValueError(f"Missing order comparison for {pair}")
        order = items[pair, "drawn"]
        if order[::-1] != items[pair, "reverse"]:
            raise ValueError(f"Order mismatch for {pair}")
        yield dict(
            pair=pair, bottom_to_top=" > ".join(order), kinds=len(set(order)),
            order_changed=order != order[::-1], jobs_per_order=len(drawn),
            drawn_success=sum(drawn.values()), reverse_success=sum(reverse.values()),
            drawn_only=sum(drawn[k] > reverse[k] for k in drawn),
            reverse_only=sum(reverse[k] > drawn[k] for k in drawn),
        )


def support_snapshot(cell):
    """A simultaneous side-view, taken AFTER the last command of a segment.

    Project the two mating footprints onto the rail. The critical acceleration
    neglects angular velocity, compliance, transverse offsets and sliding.
    It is an optimistic geometry diagnostic, never a certificate of stability.
    """
    ids = cell.sequence[: len(cell.attempts)]
    d, m = cell.data, cell.model
    tray = cell.supports[0]
    surface = d.geom_xpos[tray] + m.geom_size[tray, 2] * d.geom_xmat[tray].reshape(3, 3)[:, 2]
    reference = surface[1]
    rim = m.geom_size[tray, 1]
    masses = np.array([m.body_mass[cell.blocks[i]] for i in ids])
    centers = d.xipos[[cell.blocks[i] for i in ids]]
    joints = []
    for j, i in enumerate(ids):
        body = cell.blocks[i]
        part = CATALOG[cell.stock_by_id[i]]
        rotation = d.xmat[body].reshape(3, 3)
        axis = rotation[:, 2]
        half = 0.0005 * part.height_mm * axis
        bottom, top = d.xpos[body] - half, d.xpos[body] + half
        x, y = np.abs(rotation[1, :2])
        a, b = 0.0005 * part.width_mm, 0.0005 * part.depth_mm
        radius = a * x + b * y if part.kind == "box" else np.hypot(a * x, b * y)
        base = 0.021 * np.hypot(x, y) if part.kind == "frustum" else radius
        left = max(surface[1] - rim, bottom[1] - base)
        right = min(surface[1] + rim, bottom[1] + base)
        center = np.average(centers[j:], axis=0, weights=masses[j:])
        h = center[2] - surface[2]
        clearance = min(center[1] - left, right - center[1])
        critical = 9.81 * clearance / h if h > 0.005 and axis[2] > 0.90 else None
        joints.append(
            dict(
                offset_mm=1000.0 * (bottom[1] - surface[1]),
                to_tray_mm=1000.0 * (top[1] - reference),
                margin_mm=1000.0 * clearance,
                critical_m_s2=critical,
                upright=float(axis[2]),
            )
        )
        surface = top
        rim = 0.0245 * np.hypot(x, y) if part.kind == "shoulder" else radius
    ok = len(joints) == len(cell.sequence) and all(a["supported"] for a in cell.attempts)
    if not ok or any(j["critical_m_s2"] is None for j in joints):
        return dict(joints=joints, critical=None, peak_offset=None, peak_to_tray=None)
    return dict(
        joints=joints,
        critical=min(j["critical_m_s2"] for j in joints),
        peak_offset=max(abs(j["offset_mm"]) for j in joints),
        peak_to_tray=max(abs(j["to_tray_mm"]) for j in joints),
    )


def reversals(rows):
    pairs = {}
    for r in rows:
        if r["split"] == "test" and r["method"] in ("single", "m2"):
            k = (r["case"], r["profile"], r["seed"])
            pairs.setdefault(k, {})[r["method"]] = r
    for (case, profile, seed), pair in pairs.items():
        a, b = pair["single"], pair["m2"]
        if a["six"] == b["six"]:
            continue
        winner, loser = (a, b) if a["six"] else (b, a)
        result = dict(
            case=case, profile=profile, seed=seed, winner=winner["method"], failure=loser["cause"]
        )
        for row in (a, b):
            for key in ("off_mm", "slip_mm", "peak_n", "peak_to_tray", "critical"):
                result[row["method"] + "_" + key] = row[key]
        yield result
