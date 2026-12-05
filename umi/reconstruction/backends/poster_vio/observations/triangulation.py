"""Estimate a natural landmark from multiple calibrated views."""

from __future__ import annotations

import numpy as np


def triangulate_track(node_indices, pixels, seed_poses, camera_from_imu, model,
                      *, maximum_rms_px=3.0, minimum_parallax_deg=.5,
                      minimum_depth_m: float = 0.0, maximum_depth_m: float = 0.0):
    """Return a finite, positive-depth landmark, or None for weak geometry."""
    nodes, pixels, poses = map(np.asarray, (node_indices, pixels, seed_poses))
    if (nodes.ndim != 1 or len(nodes) < 2 or not np.issubdtype(nodes.dtype, np.integer)
            or np.any(np.diff(nodes) <= 0) or np.any(nodes < 0) or np.any(nodes >= len(poses))
            or pixels.shape != (len(nodes), 2) or not np.isfinite(pixels).all()):
        raise ValueError('poster_vio 自然特征轨迹形状或节点索引无效')
    cameras = poses[nodes] @ np.linalg.inv(camera_from_imu)
    point, = _triangulate_equal_length(cameras[None], pixels[None], model, maximum_rms_px,
                                      minimum_parallax_deg, scalar_condition=True,
                                      minimum_depth_m=minimum_depth_m, maximum_depth_m=maximum_depth_m)
    return point if np.isfinite(point).all() else None


def triangulate_batch(tracks, poses, camera_from_imu, model, *, maximum_rms_px=3., minimum_parallax_deg=.5,
                      minimum_depth_m: float = 0.0, maximum_depth_m: float = 0.0,
                      should_purify_front: bool = False):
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
                                                        maximum_rms_px, minimum_parallax_deg,
                                                        minimum_depth_m=minimum_depth_m,
                                                        maximum_depth_m=maximum_depth_m,
                                                        should_purify_front=should_purify_front)
    return result


def _triangulate_equal_length(cameras, pixels, model, maximum_error_px, minimum_parallax_deg, *,
                              scalar_condition=False, minimum_depth_m: float = 0.0, maximum_depth_m: float = 0.0,
                              should_purify_front: bool = False):
    count, length = pixels.shape[:2]
    rays = model.unproject(pixels.reshape(-1, 2)).reshape(count, length, 3)
    valid = np.isfinite(rays).all(axis=(1, 2)) & (rays[:, :, 2] > 0).all(axis=1)
    rays = np.nan_to_num(rays, nan=0., posinf=0., neginf=0.)
    if should_purify_front:
        # 剔除随夹爪/相机刚体平移的被夹持物特征：相机发生明显位移（>= 6 cm），但相机系视线几乎不动（< 0.35°）。
        unit_rays = rays / np.maximum(np.linalg.norm(rays, axis=2, keepdims=True), 1e-12)
        mean_ray = unit_rays.mean(axis=1)
        mean_ray /= np.maximum(np.linalg.norm(mean_ray, axis=1, keepdims=True), 1e-12)
        cam_spread_deg = np.degrees(np.arccos(np.clip(
            np.einsum('bli,bi->bl', unit_rays, mean_ray).min(axis=1), -1., 1.)))
        centers = cameras[:, :, :3, 3]
        max_disp_m = np.linalg.norm(centers - centers[:, :1, :], axis=2).max(axis=1)
        valid &= ~((max_disp_m >= 0.06) & (cam_spread_deg < 0.35))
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
    if minimum_depth_m and minimum_depth_m > 0:
        positive &= (in_camera[:, :, 2] >= float(minimum_depth_m)).all(axis=1)
    if maximum_depth_m and maximum_depth_m > 0:
        positive &= (np.linalg.norm(in_camera, axis=2) <= float(maximum_depth_m)).all(axis=1)
    if not np.any(positive):
        return result
    good, points = good[positive], points[positive]
    predicted = model.project(in_camera[positive].reshape(-1, 3)).reshape(-1, length, 2)
    errors = np.linalg.norm(predicted - pixels[good], axis=2)
    passed = np.isfinite(errors).all(axis=1) & (errors.max(axis=1) <= maximum_error_px)
    survivors, survivor_points = good[passed], points[passed]
    if should_purify_front and length >= 5 and len(survivors):
        # 前后半段独立三角化静态一致性：抑制受推撞后发生短时滑动的物体（如移动篮筐/纸盒）。
        half = (length + 1) // 2
        sub_parallax = min(float(minimum_parallax_deg), 0.35)
        pts_a = _triangulate_equal_length(
            cameras[survivors, :half], pixels[survivors, :half], model, maximum_error_px, sub_parallax,
            minimum_depth_m=minimum_depth_m, maximum_depth_m=maximum_depth_m, should_purify_front=False)
        pts_b = _triangulate_equal_length(
            cameras[survivors, length - half:], pixels[survivors, length - half:], model, maximum_error_px, sub_parallax,
            minimum_depth_m=minimum_depth_m, maximum_depth_m=maximum_depth_m, should_purify_front=False)
        both_valid = np.isfinite(pts_a).all(axis=1) & np.isfinite(pts_b).all(axis=1)
        if np.any(both_valid):
            mean_depth = np.linalg.norm(
                survivor_points[:, None] - cameras[survivors, :, :3, 3], axis=2).mean(axis=1)
            drift_m = np.linalg.norm(pts_a - pts_b, axis=1)
            static_ok = ~both_valid | (drift_m <= np.maximum(0.04, 0.08 * mean_depth))
            survivors, survivor_points = survivors[static_ok], survivor_points[static_ok]
    result[survivors] = survivor_points
    return result
