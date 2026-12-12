"""Planar poster pose hypotheses shared by trimming and VIO initialization."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_EYE3 = np.eye(3, dtype=float)


def solve_frame_candidates(points, pixels, model, *, rays=None, max_angle_deg=85.0):
    """Return valid IPPE candidates for one planar frame."""
    points = np.asarray(points, dtype=float)
    pixels = np.asarray(pixels, dtype=float)
    rays = model.unproject(pixels) if rays is None else np.asarray(rays, dtype=float)
    cos_limit = float(np.cos(np.deg2rad(max_angle_deg)))
    valid_mask = np.isfinite(rays).all(axis=1) & (rays[:, 2] > cos_limit)
    if not valid_mask.all():
        # 单标签（4 角点）要求全部角点在视野内；多标签平面自动过滤超视野极边缘标签，避免边缘单标签牵连整帧。
        if len(points) <= 4:
            raise ValueError('poster_vio 海报观测不在相机前向有效视野内')
        if len(points) % 4 == 0:
            tag_valid = valid_mask.reshape(-1, 4).all(axis=1)
            if int(np.count_nonzero(tag_valid)) < 2:
                raise ValueError('poster_vio 海报观测不在相机前向有效视野内')
            keep = np.repeat(tag_valid, 4)
        else:
            if int(np.count_nonzero(valid_mask)) < 4:
                raise ValueError('poster_vio 海报观测不在相机前向有效视野内')
            keep = valid_mask
        points, pixels, rays = points[keep], pixels[keep], rays[keep]
    camera_from_view = _EYE3
    if np.min(rays[:, 2]) < .35:
        # IPPE assumes a normalized pinhole view. Near the fisheye edge,
        # division by the original small z amplifies bearing errors.
        z = rays.mean(axis=0)
        z /= np.linalg.norm(z)
        ref = (1., 0., 0.) if abs(float(z[1])) > 0.9 else (0., 1., 0.)
        x = np.cross(ref, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        centered_view = np.column_stack((x, y, z))
        centered_rays = rays @ centered_view
        if np.all(centered_rays[:, 2] > np.cos(np.deg2rad(max_angle_deg))):
            camera_from_view, rays = centered_view, centered_rays
    normalized = np.ascontiguousarray(rays[:, :2] / rays[:, 2, None])
    object_points = np.ascontiguousarray(points, dtype=float)

    def _collect(flag):
        try:
            solved = cv2.solvePnPGeneric(object_points, normalized, _EYE3, None, flags=flag)
        except cv2.error:
            return [], []
        if not solved[0]:
            return [], []
        poses, cam_pts = [], []
        for rvec, tvec in zip(solved[1], solved[2]):
            rot = cv2.Rodrigues(rvec)[0]
            trans = np.asarray(tvec, dtype=float).ravel()
            if (not np.isfinite(rot).all() or not np.isfinite(trans).all()
                    or np.max(np.abs(trans)) > 1e4):
                continue
            rot, trans = camera_from_view @ rot, camera_from_view @ trans
            pts = object_points @ rot.T + trans
            if np.any(pts[:, 2] <= 0):
                continue
            pose = np.eye(4, dtype=float)
            pose[:3, :3] = rot
            pose[:3, 3] = trans
            poses.append(pose)
            cam_pts.append(pts)
        return poses, cam_pts

    def _score(poses, cam_pts):
        if not poses:
            return []
        n_pts = len(object_points)
        predicted = model.project(np.concatenate(cam_pts, axis=0)).reshape(len(poses), n_pts, 2)
        scored = []
        for index, pose in enumerate(poses):
            error = predicted[index] - pixels
            with np.errstate(over='ignore', invalid='ignore'):
                rms = float(np.sqrt(np.mean(np.sum(error * error, axis=1))))
            if np.isfinite(rms):
                scored.append((rms, pose))
        scored.sort(key=lambda item: item[0])
        return scored

    valid_poses, valid_camera_points = _collect(cv2.SOLVEPNP_IPPE)
    candidates = _score(valid_poses, valid_camera_points)
    # OpenCV's SOLVEPNP_IPPE has a homography sign degeneracy on axis-aligned zero-ty quads
    # (including centered peripheral fisheye views); recover exact planar solutions via SQPNP.
    if not candidates or candidates[0][0] > 2.0:
        sq_poses, sq_pts = _collect(cv2.SOLVEPNP_SQPNP)
        for rms, pose in _score(sq_poses, sq_pts):
            if not any(
                Rotation.from_matrix(pose[:3, :3].T @ kept[:3, :3]).magnitude() <= np.deg2rad(1.0)
                and np.linalg.norm(pose[:3, 3] - kept[:3, 3]) <= 1e-3
                for _, kept in candidates
            ):
                candidates.append((rms, pose))
        candidates.sort(key=lambda item: item[0])
    if not candidates:
        raise ValueError('poster_vio 海报没有有效 PnP 候选')
    return candidates


def solve_frame(points, pixels, model, maximum_rms_px, *, solve_candidates=None):
    """Solve one planar frame and reject unresolved planar ambiguity."""
    if solve_candidates is None or isinstance(solve_candidates, FrameCandidateCache):
        candidates = (solve_candidates or solve_frame_candidates)(points, pixels, model)
    else:
        candidates = solve_candidates(points, pixels, model, maximum_rms_px)
    best_rms, best_pose = candidates[0]
    if best_rms > maximum_rms_px:
        raise ValueError(f'poster_vio 海报 PnP 重投影误差过大：{best_rms:.3f} px')
    for other_rms, other_pose in candidates[1:]:
        angle = Rotation.from_matrix(best_pose[:3, :3].T @ other_pose[:3, :3]).magnitude()
        if (other_rms <= best_rms + .1 and (angle > np.deg2rad(5)
                or np.linalg.norm(best_pose[:3, 3] - other_pose[:3, 3]) > .05)):
            raise ValueError('poster_vio 海报平面 PnP 存在无法区分的多解')
    return candidates[0][1], candidates[0][0]


class FrameCandidateCache:
    """Share exact planar PnP hypotheses within one arm and task run."""

    def __init__(self):
        self.cached = {}

    def __call__(self, points, pixels, model, *, rays=None):
        # Rays are derived from the keyed model and pixels, including on trim-cache hits.
        key = (model, points.tobytes(), pixels.tobytes())
        if key not in self.cached:
            try:
                self.cached[key] = solve_frame_candidates(points, pixels, model, rays=rays)
            except ValueError as error:
                self.cached[key] = str(error)
        result = self.cached[key]
        if isinstance(result, str):
            raise ValueError(result)
        return result
