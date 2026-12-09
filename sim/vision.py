"""Perception from delivered RGB frames and time-aligned encoder measurements."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from sim.calibration import (
    BARE,
    CAMERA_TO_WORLD,
    EMPTY,
    EYE,
    FEED,
    POCKET,
    STATION_Y,
    TABLE_Z,
    TAG_WIDTH,
    TOP,
    TRAY_LABEL,
    TRAY_XY,
    K,
    detector,
)


class TrackingLost(RuntimeError):
    pass


SQUARE = 0.5 * np.array([[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]])
INV_K = np.linalg.inv(K)


def rays_at_plane(pixels, axis, plane, origin=None):
    origin = EYE if origin is None else origin
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ INV_K.T @ CAMERA_TO_WORLD.T
    return origin + rays * ((plane - origin[axis]) / rays[:, axis])[:, None]


def refine_border(gray, corners):
    """Locate each black/white transition along a face and intersect the four fitted lines."""
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < 12:
        return corners
    tangents = edges / lengths[:, None]
    inward = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    along = np.linspace(0.15, 0.85, 19)
    offsets = np.linspace(-2.2, 2.2, 23)
    centers = corners[:, None] + edges[:, None] * along[None, :, None]
    coords = centers[:, :, None] + inward[:, None, None] * offsets[None, None, :, None]
    grid = coords.reshape(-1, len(offsets), 2).astype(np.float32)
    intensity = cv2.remap(gray, grid, None, cv2.INTER_LINEAR).reshape(4, len(along), -1).astype(float)
    lines = []
    for samples, edge_centers, normal, tangent in zip(intensity, centers, inward, tangents):
        bright, dark = samples[:, :3].mean(axis=1), samples[:, -3:].mean(axis=1)
        good = bright - dark > 30.0
        if good.sum() < 9:
            return corners
        profiles = samples[good]
        mid = ((bright + dark) / 2)[good]
        crossing = np.argmax(profiles <= mid[:, None], axis=1).clip(1, len(offsets) - 1)
        i = np.arange(len(crossing))
        before, after = profiles[i, crossing - 1], profiles[i, crossing]
        offset = offsets[crossing - 1] + (offsets[1] - offsets[0]) * (before - mid) / np.maximum(
            before - after, 1.0
        )
        positions = edge_centers[good]
        x = positions @ tangent
        slope, intercept = np.linalg.lstsq(
            np.column_stack((x - x.mean(), np.ones_like(x))), offset, rcond=None
        )[0]
        fitted = normal - slope * tangent
        lines.append((fitted, normal @ positions[0] + intercept - slope * x.mean()))
    result = []
    for i in range(4):
        normals, intercepts = zip(lines[i - 1], lines[i])
        cross = np.linalg.solve(normals, intercepts)
        if np.linalg.norm(cross - corners[i]) > 2.5:
            return corners
        result.append(cross)
    return np.array(result)


@dataclass
class View:
    displacement: float | None
    blocks: list  # list of anonymous (center, square yaw) pairs
    feeder: np.ndarray | None
    bare: bool
    empty: bool


def square_yaw(v):
    return (np.arctan2(v[1], v[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4


@dataclass
class Sample:
    stamp: float
    view: View
    tcp: np.ndarray
    rot: np.ndarray


@dataclass
class Surface:
    center: np.ndarray  # tray-relative x/y and world z of the receiving face
    yaw: float
    speed_y: float
    scatter: float
    stamp: float
    on_tray: bool  # visible landing pad


class LocalTrayMotion:
    """Short-window kinematics from exposure times and detected marker displacement in metres."""

    max_age_s = 0.40

    def __init__(self):
        self.samples = deque(maxlen=6)
        self.coefficients = None

    def update(self, stamp, displacement):
        if displacement is None or (self.samples and stamp <= self.samples[-1][0]):
            return
        if self.samples and stamp - self.samples[-1][0] > self.max_age_s:
            self.samples.clear()
            self.coefficients = None
        self.samples.append((stamp, displacement))
        if len(self.samples) < self.samples.maxlen:
            return
        times, positions = np.asarray(self.samples).T
        self.coefficients = np.polynomial.polynomial.polyfit(times - stamp, positions, 3)

    def state(self, now):
        if self.coefficients is None:
            raise TrackingLost("tray_motion_unobservable")
        dt = now - self.samples[-1][0]
        if not 0 <= dt <= self.max_age_s:
            raise TrackingLost("tray_motion_unobservable")
        p, v, a, j = self.coefficients[:4]
        q = self.coefficients[4] if len(self.coefficients) == 5 else 0.0
        return (
            p + dt * (v + dt * (a + dt * (j + dt * q))),
            v + dt * (2 * a + dt * (3 * j + 4 * dt * q)),
            2 * a + dt * (6 * j + 12 * dt * q),
        )


class PredictiveTrayMotion(LocalTrayMotion):
    """Learn local increments from past pixels. No conveyor trajectory or frequency is supplied."""

    def __init__(self):
        super().__init__()
        self.history = deque(maxlen=32)

    def update(self, stamp, displacement):
        if displacement is None or self.history and stamp <= self.history[-1][0]:
            return
        if self.history and stamp - self.history[-1][0] > self.max_age_s:
            self.history.clear()
        self.history.append((stamp, displacement))
        super().update(stamp, displacement)
        if len(self.history) < 14:
            return
        times, positions = np.asarray(self.history).T
        step = np.median(np.diff(times))
        count = min(32, int((stamp - times[0]) / step + 1e-7) + 1)
        if count < 8:
            return
        grid = stamp - step * np.arange(count)[::-1]
        increments = np.diff(np.interp(grid, times, positions))
        windows = np.lib.stride_tricks.sliding_window_view(increments, 5)
        past, next_step = windows[:, :4], windows[:, 4]
        mean = past.mean(axis=0)
        centered = past - mean
        # A finite regularizer favours persistence when the observed motion has little variation.
        prior = np.array([0.0, 0.0, 0.0, 1.0])
        ridge = len(past) * 0.001**2
        weights = np.linalg.solve(
            centered.T @ centered + ridge * np.eye(4),
            centered.T @ (next_step - next_step.mean()) + ridge * prior,
        )
        intercept = next_step.mean() - mean @ weights
        history = list(increments[-4:])
        # Forward knots are predictions made at this exposure, never later camera measurements.
        knots = list(np.interp(stamp + step * np.arange(-2, 1), times, positions))
        for _ in range(5):
            delta = float(np.dot(history[-4:], weights) + intercept)
            knots.append(knots[-1] + delta)
            history.append(delta)
        self.coefficients = np.polynomial.polynomial.polyfit(step * np.arange(-2, 6), knots, 4)


class TopReader:
    def __init__(self):
        self.detector = detector()
        self.corners_m = SQUARE * TAG_WIDTH

    def read(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        quads, ids, _ = self.detector.detectMarkers(gray)
        tray = None
        faces = []
        feed = []
        bare = empty = False
        pocket_y = None
        entries = (
            []
            if ids is None
            else sorted(zip(ids.ravel().tolist(), quads), key=lambda a: (a[0], *a[1][0].mean(axis=0)))
        )
        for kind, quad in entries:
            if kind == BARE:
                bare = True
                continue
            if kind == EMPTY:
                empty = True
                corners = refine_border(gray, quad[0].astype(float))
                pocket_y = float(rays_at_plane(corners, 2, POCKET.center[2], EYE)[:, 1].mean())
                continue
            p = refine_border(gray, quad[0].astype(float))
            if kind == 0:
                world = rays_at_plane(p, 0, 0.52 + TRAY_LABEL.center[0], EYE)
                tray = float(world[:, 1].mean() - STATION_Y)
            elif kind == TOP:
                ok, r, t = cv2.solvePnP(self.corners_m, p, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok or t[2, 0] <= 0:
                    continue
                rot = CAMERA_TO_WORLD @ cv2.Rodrigues(r)[0]
                if rot[2, 2] < 0.65:
                    continue
                top = EYE + CAMERA_TO_WORLD @ t[:, 0] - 0.00012 * rot[:, 2]
                faces.append((top, float(square_yaw(rot[:, 0]))))
                if np.linalg.norm(top[:2] - FEED) < 0.042 and TABLE_Z + 0.018 <= top[2] <= TABLE_Z + 0.105:
                    feed.append(top)
        view = View(tray, faces, np.median(feed, axis=0) if feed else None, bare, empty)
        view.pocket_y = pocket_y
        return view


class TopVision:
    def __init__(self, motion):
        self.history = deque(maxlen=36)
        self.motion = motion
        self.held_half = None

    def ingest(self, sample):
        if self.history and sample.stamp <= self.history[-1].stamp:
            return
        self.history.append(sample)
        self.motion.update(sample.stamp, sample.view.displacement)

    def feeder(self, now):
        recent = [s.view for s in self.history if now - s.stamp <= 0.48]
        pickups = [v.feeder for v in recent[-3:] if v.feeder is not None]
        if len(pickups) >= 2:
            return "loaded", np.median(pickups, axis=0)
        if len(recent) >= 3 and all(v.empty and v.feeder is None for v in recent[-3:]):
            return "empty", None
        return "unknown", None

    def surface(self, now, expected=None, *, exclude_gripper=False):
        records = []
        pads = []
        for s in self.history:
            if not 0 <= now - s.stamp <= 0.40 or s.view.displacement is None:
                continue
            rail = TRAY_XY + [0, s.view.displacement]
            visible = []
            for top, yaw in s.view.blocks:
                if np.linalg.norm(top[:2] - rail) > 0.077 or top[2] < TABLE_Z + 0.016:
                    continue
                if exclude_gripper and self.held_half is not None:
                    held_top = s.tcp + s.rot @ np.array([0.0, 0.0, -self.held_half])
                    if np.linalg.norm(top - held_top) < 0.040:
                        continue
                if expected is not None and abs(top[2] - expected.center[2]) > 0.026:
                    continue
                visible.append((top, yaw))
            if visible:
                top, yaw = max(visible, key=lambda entry: entry[0][2])
                records.append((s.stamp, np.r_[top[:2] - rail, top[2]], yaw))
            elif s.view.bare:
                pads.append(s.stamp)
        if records:
            z = max(r[1][2] for r in records)
            records = [r for r in records if z - r[1][2] < 0.020]
        if len(records) >= 2:
            pts = np.asarray([p for _, p, _ in records])
            center = np.median(pts, axis=0)
            yaw = np.angle(np.mean([np.exp(4j * a) for _, _, a in records])) / 4
            return Surface(
                center,
                float(yaw),
                0.0,
                float(np.median(np.linalg.norm(pts[:, :2] - center[:2], axis=1))),
                records[-1][0],
                False,
            )
        if len(pads) >= 2 and (expected is None or expected.on_tray):
            return Surface(np.array([0.0, 0.0, TABLE_Z]), 0.0, 0.0, 0.0, pads[-1], True)
        return None

    def grip_offset(self, now, since, wrist_rot):
        offsets = []
        for s in self.history:
            if s.stamp < since or now - s.stamp > 1.2:
                continue
            for top, _ in s.view.blocks:
                center = top + s.rot @ np.array([0.0, 0.0, self.held_half])
                if np.linalg.norm(center - s.tcp) < 0.029:
                    offsets.append(s.rot.T @ (center - s.tcp))
        if not offsets:
            return np.zeros(3), False
        return np.clip(wrist_rot @ np.median(offsets, axis=0), -0.012, 0.012), True
