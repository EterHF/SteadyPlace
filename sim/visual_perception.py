"""Metric observations from RGB pixels, station calibration and past images."""

import cv2
import numpy as np

from sim.camera_geometry import CAMERA_TO_WORLD, EYE, K


class TrackingLost(RuntimeError):
    pass


SQUARE = .5 * np.array([[-1., 1., 0.], [1., 1., 0.], [1., -1., 0.], [-1., -1., 0.]])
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
    tangents = edges/lengths[:, None]
    inward = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    along = np.linspace(.15, .85, 19)
    offsets = np.linspace(-2.2, 2.2, 23)
    centers = corners[:, None] + edges[:, None]*along[None, :, None]
    coords = centers[:, :, None] + inward[:, None, None]*offsets[None, None, :, None]
    grid = coords.reshape(-1, len(offsets), 2).astype(np.float32)
    intensity = cv2.remap(gray, grid, None, cv2.INTER_LINEAR).reshape(4, len(along), -1).astype(float)
    lines = []
    for samples, edge_centers, normal, tangent in zip(intensity, centers, inward, tangents):
        bright, dark = samples[:, :3].mean(axis=1), samples[:, -3:].mean(axis=1)
        good = bright-dark > 30.
        if good.sum() < 9:
            return corners
        profiles = samples[good]
        mid = ((bright+dark)/2)[good]
        crossing = np.argmax(profiles <= mid[:, None], axis=1).clip(1, len(offsets)-1)
        i = np.arange(len(crossing))
        before, after = profiles[i, crossing-1], profiles[i, crossing]
        offset = offsets[crossing-1] + (offsets[1]-offsets[0])*(before-mid)/np.maximum(before-after, 1.)
        positions = edge_centers[good]
        x = positions @ tangent
        slope, intercept = np.linalg.lstsq(np.column_stack((x-x.mean(), np.ones_like(x))), offset, rcond=None)[0]
        fitted = normal - slope*tangent
        lines.append((fitted, normal @ positions[0] + intercept - slope*x.mean()))
    result = []
    for i in range(4):
        normals, intercepts = zip(lines[i-1], lines[i])
        cross = np.linalg.solve(normals, intercepts)
        if np.linalg.norm(cross-corners[i]) > 2.5:
            return corners
        result.append(cross)
    return np.array(result)
