"""Along-rail stability of a visually observed stack. Distances are metres."""

import numpy as np


def acceleration_envelope(samples, now):
    """Two-sided acceleration estimate from delivered tray-marker displacements."""
    recent = [(t, y) for t, y in samples if 0 <= now - t <= 3.2 and y is not None]
    if len(recent) < 7 or now - recent[-1][0] > 0.4:
        return None
    t, y = np.asarray(recent).T
    dt = np.diff(t)
    if np.any(dt <= 0) or np.any(dt > 0.4) or not np.isfinite(y).all():
        return None
    a = 2 * np.diff(np.diff(y) / dt) / (dt[1:] + dt[:-1])
    return float(np.quantile(abs(a), 0.90) + 0.1)


class BalanceMemory:
    """Associate observed faces by vertical geometry. Never assume a release succeeded."""

    def __init__(self):
        self.buried = []
        self.pending = None

    def observe(self, vision, now, support, base, rim):
        """Reuse the contact controller's time-checked outlines, including unknown edges."""
        y, z = map(float, support.center[1:])
        if not 0 <= now - support.stamp <= 0.4:
            self.pending = None
            self.buried.clear()
            return None
        if self.pending is not None:
            expected, part = self.pending
            matched = abs(z - expected) <= max(0.012, 0.30 * part["height"])
            if not support.on_tray and matched and support.stamp > part["stamp"]:
                self.buried.append(dict(part, y=y, scatter=float(support.scatter)))
            else:
                self.buried.clear()
        # A buried face is an uncertain geometric prior, never a fresh pose.
        self.buried = [b for b in self.buried if 0 <= now - b["stamp"] <= 32.0]
        height = 2.0 * float(vision.held_half)
        self.pending = z + height, dict(
            stamp=float(support.stamp), height=height, base=base, rim=rim,
            below=y, below_scatter=float(support.scatter),
        )
        return dict(
            base=base,
            rim=rim,
            envelope=acceleration_envelope(vision.motion.history, now),
            buried=[dict(b, age=now - b["stamp"]) for b in self.buried],
        )


def _upper_mean(values):
    """Largest mass-weighted mean per column for independent masses in [40, 160] g.

    At an extremum the k largest values carry maximal mass, the rest minimal.
    The common mass scale cancels, leaving a ratio of four.
    """
    ranked = np.sort(values, axis=0)[::-1]
    n = len(ranked)
    k = np.arange(1, n + 1)[:, None]
    return np.max((ranked.sum(axis=0) + 3 * ranked.cumsum(axis=0)) / (n + 3 * k), axis=0)


def _margins(parts, acceleration):
    """Worst projected CoP clearance over measured interfaces and both directions."""
    heights = np.array([p["height"] for p in parts])
    bottom = heights.cumsum() - heights
    centers = np.array(np.broadcast_arrays(*(p["y"] for p in parts)))
    # Widen each hidden placement interval by 0.2 mm/s. Unknown contours do
    # not create support. The payload above a missing edge still adds weight.
    drift = np.array([p["age"] * 0.0002 for p in parts])
    uncertainty = drift + np.array([p["scatter"] for p in parts])
    margins = []
    for i, p in enumerate(parts):
        if p["base"] is None or p["rim"] is None:
            continue
        base = centers[i] + np.asarray(p["base"])[:, None]
        rim = p["below"] + np.asarray(p["rim"])[:, None]
        edge_error = drift[i] + p["below_scatter"]
        left = np.maximum(base[0] + uncertainty[i], rim[0] + edge_error)
        right = np.minimum(base[1] - uncertainty[i], rim[1] - edge_error)
        # A common COM prior: ±2 mm along the rail, at most 70% of object height.
        z = bottom[i:] - bottom[i] + 0.70 * heights[i:]
        radius = (uncertainty[i:] + 0.002 + z * acceleration / 9.81)[:, None]
        low = -_upper_mean(-centers[i:] + radius)
        high = _upper_mean(centers[i:] + radius)
        margins.append(np.minimum(low - left, right - high))
    return np.min(margins, axis=0), len(margins)


def plan(packet, fallback_m, correction_m=0.0):
    """Return a bounded placement correction and the available SAC residual radius."""
    b = packet.get("balance")
    if (
        not b or b["envelope"] is None or b["base"] is None or b["rim"] is None
        or not 0 <= packet["age"] <= 0.4
    ):
        return dict(offset=float(fallback_m), margin=None, confidence=0.0, residual=0.0, support_count=0)
    offsets = np.r_[fallback_m, np.linspace(-0.003, 0.003, 13)]
    bias = packet["grip"] + correction_m
    request = packet["y"] - bias + offsets
    y = np.clip(request, -0.018, 0.018) + bias
    held = dict(
        height=packet["height"], y=y, below=packet["y"], base=b["base"], rim=b["rim"],
        below_scatter=packet["scatter"], scatter=0.0005 if packet["seen"] else 0.0015, age=0.0,
    )
    margin, count = _margins([*b["buried"], held], b["envelope"])
    fresh = np.clip((0.4 - packet["age"]) / 0.20, 0.0, 1.0)
    trust = fresh * (1.0 if packet["seen"] else 0.75) / (1 + (packet["scatter"] / 0.004) ** 2)
    # Keep the prior once every face has 4 mm of headroom. Otherwise trade
    # 0.1 mm of clearance for a 1 mm departure from the local alignment prior.
    best = int(np.argmax(trust * np.minimum(margin, 0.004) - (offsets - fallback_m) ** 2 / 0.010))
    offset, gap = float(offsets[best]), float(margin[best])
    room = min(0.001 * trust, gap / 2, 0.003 - abs(offset), 0.018 - abs(request[best]))
    return dict(
        offset=offset, margin=gap, confidence=float(trust),
        residual=float(max(0.0, room)), support_count=count,
    )
