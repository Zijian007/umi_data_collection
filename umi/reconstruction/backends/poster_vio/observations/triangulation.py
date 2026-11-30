"""Estimate a natural landmark from multiple calibrated views."""

from __future__ import annotations

import numpy as np


def triangulate_track(node_indices, pixels, seed_poses, camera_from_imu, model,
                      *, maximum_rms_px=3.0, minimum_parallax_deg=.5):
    """Return a finite, positive-depth landmark, or None for weak geometry."""
    nodes, pixels, poses = map(np.asarray, (node_indices, pixels, seed_poses))
    if (nodes.ndim != 1 or len(nodes) < 2 or not np.issubdtype(nodes.dtype, np.integer)
            or np.any(np.diff(nodes) <= 0) or np.any(nodes < 0) or np.any(nodes >= len(poses))
            or pixels.shape != (len(nodes), 2) or not np.isfinite(pixels).all()):
        raise ValueError('poster_vio 自然特征轨迹形状或节点索引无效')
    cameras = poses[nodes] @ np.linalg.inv(camera_from_imu)
    point, = _triangulate_equal_length(cameras[None], pixels[None], model, maximum_rms_px,
                                      minimum_parallax_deg, scalar_condition=True)
    return point if np.isfinite(point).all() else None


def triangulate_batch(tracks, poses, camera_from_imu, model, *, maximum_rms_px=3., minimum_parallax_deg=.5):
    """Group by track length and return NaN for rejected landmarks."""
    result = np.full((len(tracks), 3), np.nan)
    groups = {}
    for index, track in enumerate(tracks):
        groups.setdefault(len(track['node_indices']), []).append(index)
    inverse = np.linalg.inv(camera_from_imu)
    for members in groups.values():
        for offset in range(0, len(members), 64):
            selected = members[offset:offset + 64]
            nodes = np.stack([tracks[i]['node_indices'] for i in selected])
            pixels = np.stack([tracks[i]['pixels'] for i in selected])
            result[selected] = _triangulate_equal_length(poses[nodes] @ inverse, pixels, model,
                                                        maximum_rms_px, minimum_parallax_deg)
    return result


def _triangulate_equal_length(cameras, pixels, model, maximum_error_px, minimum_parallax_deg, *,
                              scalar_condition=False):
    count, length = pixels.shape[:2]
    rays = model.unproject(pixels.reshape(-1, 2)).reshape(count, length, 3)
    valid = np.isfinite(rays).all(axis=(1, 2)) & (rays[:, :, 2] > 0).all(axis=1)
    rays = np.nan_to_num(rays, nan=0., posinf=0., neginf=0.)
    directions = np.einsum('blij,blj->bli', cameras[:, :, :3, :3], rays)
    directions /= np.maximum(np.linalg.norm(directions, axis=2, keepdims=True), 1e-12)
    dots = directions @ directions.swapaxes(1, 2)
    parallax = np.degrees(np.arccos(np.clip(dots.min(axis=(1, 2)), -1., 1.)))
    valid &= parallax >= minimum_parallax_deg
    projectors = np.eye(3) - directions[:, :, :, None] * directions[:, :, None, :]
    normal = projectors.sum(axis=1)
    rhs = np.einsum('blij,blj->bi', projectors, cameras[:, :, :3, 3])
    # Keep the existing conditioning rule for single-track culling and batch initialization.
    if scalar_condition:
        valid &= np.linalg.cond(normal) <= 1e6
    else:
        eigenvalues = np.linalg.eigvalsh(normal)
        valid &= eigenvalues[:, 0] > np.maximum(eigenvalues[:, -1], 1e-12) / 1e6
    result = np.full((count, 3), np.nan)
    good = np.flatnonzero(valid)
    if not len(good):
        return result
    points = np.linalg.solve(normal[good], rhs[good, :, None])[:, :, 0]
    in_camera = np.einsum('blji,blj->bli', cameras[good, :, :3, :3], points[:, None] - cameras[good, :, :3, 3])
    positive = np.isfinite(in_camera).all(axis=(1, 2)) & (in_camera[:, :, 2] > 0).all(axis=1)
    if not np.any(positive):
        return result
    good, points = good[positive], points[positive]
    predicted = model.project(in_camera[positive].reshape(-1, 3)).reshape(-1, length, 2)
    errors = np.linalg.norm(predicted - pixels[good], axis=2)
    passed = np.isfinite(errors).all(axis=1) & (errors.max(axis=1) <= maximum_error_px)
    result[good[passed]] = points[passed]
    return result
