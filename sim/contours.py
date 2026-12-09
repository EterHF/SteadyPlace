"""Visible contact contours from delivered RGB. All geometry here is in metres."""

from dataclasses import dataclass

import cv2
import numpy as np

from sim.calibration import CAMERA_TO_WORLD, EYE, TABLE_Z, TAG_WIDTH, TRAY_XY, K
from sim.vision import rays_at_plane


def project(xyz):
    ray = (np.asarray(xyz) - EYE) @ CAMERA_TO_WORLD
    xy = ray[..., :2] / ray[..., 2:3]
    return xy * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


@dataclass
class Patch:
    origin: np.ndarray
    image: np.ndarray


class ContourReader:
    def __init__(self, reader):
        self.reader = reader

    def read(self, rgb):
        view = self.reader.read(rgb)
        view.patches = []
        height, width = rgb.shape[:2]
        for top, _ in view.blocks:
            uv = np.rint(project(top)).astype(int)
            lo = np.clip(uv - [105, 55], 0, [width, height])
            hi = np.clip(uv + [105, 145], 0, [width, height])
            roi = rgb[lo[1] : hi[1], lo[0] : hi[0]].copy()
            roi.setflags(write=False)
            view.patches.append(Patch(lo, roi))
        return view


def top_chord(patch, top, yaw):
    """Intersection of three cross-rail sections. Both material edges must be visible."""
    if not patch.image.size:
        return None
    steps = np.arange(0.0, 0.063, 0.001)
    groups = []
    for sign in (-1, 1):
        lanes = []
        for x in (-0.005, 0.0, 0.005):
            offsets = np.column_stack([np.full_like(steps, x), sign * steps, np.zeros_like(steps)])
            uv = project(top + offsets) - patch.origin
            if np.any(uv < 1) or np.any(uv >= np.array(patch.image.shape[1::-1]) - 1):
                return None
            u, v = uv.astype(np.float32).T
            stripe = cv2.remap(patch.image, u[None], v[None], cv2.INTER_LINEAR)[0].astype(float)
            c, s = np.cos(yaw), np.sin(yaw)
            # Mask the entire white printed quiet zone. An edge must include a
            # visible strip of the surrounding top material on its inner side.
            in_print = (np.abs(c * x + s * sign * steps) <= 0.64 * TAG_WIDTH + 0.001) & (
                np.abs(-s * x + c * sign * steps) <= 0.64 * TAG_WIDTH + 0.001
            )
            start = int(np.flatnonzero(in_print)[-1]) + 2
            edge = None
            for j in range(start + 3, len(steps) - 4):
                inner = np.median(stripe[j - 3 : j], axis=0)
                outer = np.median(stripe[j + 1 : j + 4], axis=0)
                if np.ptp(inner) < 16 or np.max(np.linalg.norm(stripe[j - 3 : j] - inner, axis=1)) > 24:
                    continue
                if np.linalg.norm(outer - inner) >= 40 and np.linalg.norm(stripe[j + 3] - inner) >= 30:
                    edge = steps[j]
                    break
            if edge is not None:
                lanes.append(edge)
        if len(lanes) != 3 or np.ptp(lanes) > 0.007:
            return None
        groups.append(min(lanes) - 0.003)
    if min(groups) < 0.010 or max(groups) > 0.056:
        return None
    return [-float(groups[0]), float(groups[1])]


def bottom_chord(patch, top):
    """Locate the lower visible side-wall rim on the calibrated feeder plane."""
    image = patch.image
    if not image.size:
        return None
    center = top.copy()
    # At this oblique camera angle a mid-height ray may hit the top first.
    # Sample low on the camera-facing side, then validate the rim at the table.
    toward_camera = EYE[:2] - center[:2]
    center[:2] += 0.008 * toward_camera / np.linalg.norm(toward_camera)
    center[2] = TABLE_Z + 0.24 * (top[2] - TABLE_Z)
    u, v = np.rint(project(center) - patch.origin).astype(int)
    if not (4 <= u < image.shape[1] - 4 and 4 <= v < image.shape[0] - 4):
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.int16)
    seed_pixels = lab[v - 2 : v + 3, u - 2 : u + 3]
    seed = np.median(seed_pixels, axis=(0, 1))
    if np.linalg.norm(seed[1:] - 128.0) < 9:
        return None
    dist = lab - seed
    mask = (np.linalg.norm(dist[..., 1:], axis=2) < 18) & (np.abs(dist[..., 0]) < 55)
    # Reject the feeder background even when it has a similar hue. Reference
    # pixels are sampled from both sides of the pocket in this same exposure.
    table = np.array([[top[0], top[1] + d, TABLE_Z] for d in (-0.065, -0.058, 0.058, 0.065)])
    bg_uv = np.rint(project(table) - patch.origin).astype(int)
    usable = np.all((bg_uv >= 1) & (bg_uv < np.array(image.shape[1::-1]) - 1), axis=1)
    if usable.sum() < 2:
        return None
    bg_pixels = lab[bg_uv[usable, 1], bg_uv[usable, 0]]
    bg = np.median(bg_pixels, axis=0)
    spread = max(
        np.median(np.linalg.norm(seed_pixels - seed, axis=2)),
        np.median(np.linalg.norm(bg_pixels - bg, axis=1)),
    )
    contrast = np.linalg.norm(seed - bg)
    if contrast < max(6.0, 4.0 * spread):
        return None
    mask &= np.linalg.norm(dist, axis=2) + 2.0 < np.linalg.norm(lab - bg, axis=2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    label = labels[v, u]
    if not label:
        return None
    x, y, w, h, area = stats[label]
    if area < 140 or x <= 1 or x + w >= image.shape[1] - 1 or y + h >= image.shape[0] - 2:
        return None
    component = labels == label
    rim = []
    for col in range(x + 1, x + w - 1):
        indices = np.flatnonzero(component[:, col])
        if len(indices) < 6:
            continue
        row = int(indices[-1])
        if row >= image.shape[0] - 4 or not component[row - 3 : row + 1, col].all():
            continue
        jump = np.linalg.norm(lab[row - 1, col].astype(float) - lab[row + 3, col])
        if jump > max(6.0, 3.0 * spread, 0.35 * contrast):
            rim.append([col, row + 0.5])
    if len(rim) < 18:
        return None
    xy = rays_at_plane(np.asarray(rim) + patch.origin, 2, TABLE_Z)[:, :2] - top[:2]
    xy = xy[(xy[:, 0] > -0.025) & (np.linalg.norm(xy, axis=1) < 0.070)]
    if len(xy) < 18 or np.max(xy[:, 0]) < 0.010 or np.min(xy[:, 1]) > -0.010 or np.max(xy[:, 1]) < 0.010:
        return None
    # Convex, centrally symmetric flat bases: a visible rim point and its
    # reflection are in the footprint; their convex hull is an inner estimate.
    # Use robust along-rail extrema and shrink for visual registration error.
    low, high = np.quantile(xy[:, 1], [0.035, 0.965])
    xy = xy[(xy[:, 1] >= low) & (xy[:, 1] <= high)]
    hull = cv2.convexHull(np.float32(np.vstack((xy, -xy)))).reshape(-1, 2)
    widths = []
    for cross in (-0.005, 0.0, 0.005):
        cuts = []
        for a, b in zip(hull, np.roll(hull, -1, axis=0)):
            if min(a[0], b[0]) <= cross < max(a[0], b[0]):
                cuts.append(a[1] + (cross - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))
        if len(cuts) != 2:
            return None
        widths.append(min(max(cuts), -min(cuts)))
    half = float(min(widths) - 0.004)
    return [-half, half] if 0.009 <= half <= 0.053 else None


def fuse(samples):
    if len(samples) < 2:
        return None
    chords = np.asarray([c for _, c in samples])
    if np.max(np.ptp(chords, axis=0)) > 0.008:
        return None
    interval = [float(max(chords[:, 0])), float(min(chords[:, 1]))]
    return interval if interval[1] > interval[0] else None


def footprint(vision, now, *, source=None, support=None):
    """Return a defensible interval and its causal measurement provenance."""
    if (source is None) == (support is None):
        raise ValueError("Supply a visible feeder part or receiving surface")
    if support is not None and support.on_tray:
        # The marked placement area is a calibrated 72-mm square on a larger tray.
        return [-0.033, 0.033], {"kind": "marked_pad", "evidence": []}
    samples = []
    for frame in vision.history:
        if not 0 <= now - frame.stamp <= 0.40 or not hasattr(frame.view, "patches"):
            continue
        if source is None and frame.view.displacement is None:
            continue
        if source is not None:
            expected = np.asarray(source)
        else:
            expected = support.center + np.r_[TRAY_XY + [0.0, frame.view.displacement], 0.0]
        matches = []
        for (top, yaw), patch in zip(frame.view.blocks, frame.view.patches):
            if np.linalg.norm(top[:2] - expected[:2]) > 0.023 or abs(top[2] - expected[2]) > 0.012:
                continue
            if source is None and vision.held_half is not None:
                held = frame.tcp + frame.rot @ [0.0, 0.0, -vision.held_half]
                if np.linalg.norm(top - held) < 0.040:
                    continue
            matches.append((top, yaw, patch))
        if len(matches) != 1:
            continue
        top, yaw, patch = matches[0]
        chord = bottom_chord(patch, top) if source is not None else top_chord(patch, top, yaw)
        if chord is not None:
            # Support edges are expressed relative to its optical centering reference.
            shift = 0.0 if source is not None else top[1] - expected[1]
            samples.append((frame.stamp, [float(v + shift) for v in chord]))
    return fuse(samples), {
        "kind": "feed_lower_rim" if source is not None else "top_outer_edges",
        "evidence": samples,
    }
