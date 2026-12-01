"""Metric observations from RGB pixels, station calibration and past images."""
from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np

from sim.rgb_camera import CAMERA_TO_WORLD, EYE, K, LABELS, STATION_Y, detector
from sim.stack import BLOCK_WIDTH, TABLE_Z


class TrackingLost(RuntimeError):
    pass


@dataclass
class Pose:
    center: np.ndarray
    rotation: np.ndarray


@dataclass
class Observation:
    tags: dict
    tray_y: float | None
    blocks: dict
    pickups: dict


SQUARE = .5 * np.array([[-1., 1., 0.], [1., 1., 0.], [1., -1., 0.], [-1., -1., 0.]])
CORNERS = {i: SQUARE @ label.frame().T * label.width + label.center for i, label in LABELS.items()}
INV_K = np.linalg.inv(K)


def rays_at_plane(pixels, axis, plane):
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ INV_K.T @ CAMERA_TO_WORLD.T
    return EYE + rays * ((plane - EYE[axis]) / rays[:, axis])[:, None]


class MonocularPerception:
    def __init__(self):
        self.reader = detector()

    def observe(self, rgb):
        corners, ids, _ = self.reader.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        tags = {} if ids is None else {int(i): p[0].astype(float) for i, p in zip(ids.ravel(), corners)
                                      if int(i) in LABELS}
        tray_y = None
        if 0 in tags:
            world = rays_at_plane(tags[0], 0, .52 + CORNERS[0][:, 0])
            tray_y = float(np.mean(world[:, 1] - CORNERS[0][:, 1]) - STATION_Y)
        poses, pickups = {}, {}
        for layer in range(4):
            visible = [i for i in (2*layer+1, 2*layer+2) if i in tags]
            if not visible:
                continue
            points = np.concatenate([CORNERS[i] for i in visible])
            pixels = np.concatenate([tags[i] for i in visible])
            # An upright cube resting on the feeder has a known center height.
            # This estimate is consumed only while choosing that cube's pickup.
            on_plane = rays_at_plane(pixels, 2, TABLE_Z + BLOCK_WIDTH/2 + points[:, 2])
            pickups[layer] = np.median(on_plane - points, axis=0)
            # Initialize from a single oriented square. Refine with every visible face.
            i = visible[0]
            ok, rvec, t = cv2.solvePnP(SQUARE * LABELS[i].width, tags[i], K, None,
                                        flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            rotation = cv2.Rodrigues(rvec)[0] @ LABELS[i].frame().T
            t = t - (rotation @ LABELS[i].center).reshape(3, 1)
            rvec, t = cv2.solvePnPRefineLM(points, pixels, K, None, cv2.Rodrigues(rotation)[0], t)
            errors = np.linalg.norm(cv2.projectPoints(points, rvec, t, K, None)[0][:, 0] - pixels, axis=1)
            if t[2, 0] > 0 and errors.max() < 2.5:
                poses[layer] = Pose(EYE + CAMERA_TO_WORLD @ t[:, 0],
                                    CAMERA_TO_WORLD @ cv2.Rodrigues(rvec)[0])
        return Observation(tags, tray_y, poses, pickups)


class TrayEstimator:
    """Fit displacement versus time over recent detections; evaluate between frames."""
    def __init__(self):
        self.samples = deque()
        self.fit = None
        self.last_seen = -np.inf

    def update(self, time_s, displacement):
        if displacement is None or time_s <= self.last_seen + 1.e-8:
            return
        self.last_seen = time_s
        self.samples.append((time_s, displacement))
        while self.samples[0][0] < time_s - 2.8:
            self.samples.popleft()
        if len(self.samples) < 7 or time_s - self.samples[0][0] < .7:
            return
        t, y = np.array(self.samples).T
        t -= time_s

        def fit(omega):
            a = np.column_stack((np.ones_like(t), np.cos(omega*t), np.sin(omega*t)))
            params = np.linalg.lstsq(a, y, rcond=None)[0]
            return float(np.sum((a @ params-y)**2)), params

        omegas = np.linspace(2*np.pi/1.8, 2*np.pi/1.15, 17)
        best = int(np.argmin([fit(w)[0] for w in omegas]))
        w = omegas[best]
        if 0 < best < len(omegas)-1:
            left, middle, right = [fit(f)[0] for f in omegas[best-1:best+2]]
            w += .5*(omegas[1]-omegas[0]) * np.clip((left-right)/max(left+right-2*middle, 1.e-16), -1, 1)
        _, (bias, cosine, sine) = fit(w)
        self.fit = (time_s, w, bias, cosine, sine)

    def state(self, t):
        if self.fit is None or t - self.last_seen > .45:
            raise TrackingLost("tray motion unavailable")
        epoch, w, bias, cosine, sine = self.fit
        angle = w * (t-epoch)
        c, s = math.cos(angle), math.sin(angle)
        oscillation = cosine*c + sine*s
        return bias + oscillation, w*(-cosine*s+sine*c), -w*w*oscillation

    def reversal_shift(self, now, end):
        self.state(now)
        epoch, w, _, cosine, sine = self.fit
        phase = w*(end-epoch) + math.atan2(-sine, cosine)
        return ((-phase + np.pi/2) % np.pi - np.pi/2) / w
