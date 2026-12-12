"""Paired evaluation cases. These settings and the coverage check stay on the plant side."""

from copy import deepcopy
from itertools import product

import numpy as np

from sim.calibration import HEIGHT, TABLE_Z, TAG_WIDTH, TRAY_XY, WIDTH
from sim.contours import project
from sim.model import CATALOG, HOUSEHOLD, TRAVEL
from sim.scenarios import PROFILES


HEIGHTS = (2, 3, 4, 5, 6)
PULSE_START = {"approach": 0.12, "landing": 0.68, "open": 0.94, "retract": 1.20}
PULSE_S = 0.12
FORCE_N = (1.2, 2.4, 3.6)


def height_cases(fresh, counts=HEIGHTS, profile="multiple"):
    """Nested sequences per bag. Reverse the entire sequence at each requested size."""
    counts = tuple(counts)
    if profile not in PROFILES or len(set(counts)) != len(counts) or any(
        not isinstance(n, int) or n not in HEIGHTS for n in counts
    ):
        raise ValueError("Use a regular fresh profile and two to six packages")
    cases = []
    for base in fresh:
        if base["profile"] != profile:
            continue
        job = base["job"]
        reverse = job["key"].endswith("_reverse")
        order = job["items"][::-1] if reverse else job["items"]
        # Additional items depend only on the evaluation bag, never on a rollout outcome.
        rng = np.random.default_rng([197532, int(job["pair"][1:])])
        sequence = order + rng.choice(HOUSEHOLD, size=2).tolist()
        for n in counts:
            case = deepcopy(base)
            items = sequence[:n]
            case["job"]["items"] = items[::-1] if reverse else items
            case["profile"] = f"height_{n}"
            cases.append(case)
    return cases


def nominal_visible(job, *, final=False):
    """Post-hoc framing check only. No occlusion, tracking errors or marker detection model.

    Project the full printed area of a level, centred top at both rail endpoints.
    A false value means clipping is possible, not that the actual observation failed.
    """
    stack = job["items"] if final else job["items"][:-1]
    z = TABLE_Z + sum(CATALOG[key].height_mm for key in stack) / 1000 + 0.00012
    radius = 0.64 * TAG_WIDTH
    x, y = TRAY_XY
    corners = [
        (x + dx, y + travel + dy, z)
        for travel, dx, dy in product((-TRAVEL, TRAVEL), (-radius, radius), (-radius, radius))
    ]
    uv = project(corners)
    return bool(np.all(uv >= 0) and np.all(uv < [WIDTH, HEIGHT]))


def timing_cases(fresh):
    """Matched, equal-duration wrist pulses from the touch command, not measured contact."""
    cases = []
    for base in fresh:
        if base["profile"] != "quiet":
            continue
        cases.append(deepcopy(base))
        for stage, start in PULSE_START.items():
            for amplitude in FORCE_N:
                for sign, name in ((1, "pos"), (-1, "neg")):
                    case = deepcopy(base)
                    case["profile"] = f"{stage}_{amplitude}_{name}"
                    case["plant"]["forces"] = [[start, PULSE_S, sign * amplitude]]
                    cases.append(case)
    return cases


def vision_cases(fresh):
    """One camera parameter at a time. The joint shift stress test is kept separate."""
    cases = []
    for base in fresh:
        if base["profile"] != "quiet":
            continue
        cases.append(deepcopy(base))
        for ms in (150, 200):
            case = deepcopy(base)
            case["profile"] = f"delay_{ms}"
            case["plant"]["delay_ms"] = ms
            cases.append(case)
        for permille in (15, 50):
            case = deepcopy(base)
            case["profile"] = f"drop_{permille:03}"
            case["plant"]["drop"] = permille / 1000
            cases.append(case)
        for mm in (0, 12):
            case = deepcopy(base)
            case["profile"] = f"bias_{mm}"
            # PackageCell shifts the physical optical centre by 5 * sign millimetres.
            case["job"]["case"]["sign"] = float(np.copysign(mm / 5, base["job"]["case"]["sign"]))
            cases.append(case)
    return cases
