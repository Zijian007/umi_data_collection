"""Measure pixel errors, depths and held-out support on solved poses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from umi.perception.poster.geometry import project_observations, residual_metrics
from umi.perception.poster.quality import cull_threshold, position_support_metrics, whitened_tag_rms_px
from umi.reconstruction.backends.poster_vio.constants import INITIALIZATION_MAXIMUM_HYPOTHESES
from umi.reconstruction.backends.poster_vio.models import (
    PosterSolveQualityError,
    natural_camera,
    natural_training,
    track_key,
)
from umi.reconstruction.estimation.constraint_quality import residual_summary

_MIN_NATURAL_DEPTH_M = 1e-3
_INVALID_NATURAL_RESIDUAL_PX = 1e6


def natural_support_nodes(nodes):
    """A single exposure needs three landmarks from the same camera."""
    unique, counts = np.unique(nodes, return_counts=True)
    return unique[counts >= 3].astype(int)


@dataclass(frozen=True)
class _TagEvidence:
    metrics: dict
    depth: dict
    position_support: dict
    observation_rms_px: list[float]
    observation_whitened_rms_px: list[float]
    rejected: bool


def evaluate_tag_training(arm_input, poses, world_from_board) -> _TagEvidence:
    """Evaluate retained tag pixels and pose support from the same projection."""
    tag_poses = poses[arm_input.tag_indices]
    prediction, camera_points = project_observations(
        world_from_board, tag_poses @ np.linalg.inv(arm_input.T_cam_imu),
        arm_input.board_points_m, arm_input.camera_model)
    metrics = residual_metrics(prediction, arm_input.pixels)
    poster = arm_input.parameters.poster
    observation_whitened_rms, whitened_rms = whitened_tag_rms_px(
        prediction, arm_input.pixels, arm_input.camera_model, poster)
    metrics['whitened_rms_px'] = whitened_rms
    depth = _tag_depth_diagnostics(arm_input, camera_points[:, :, 2])
    position_support = position_support_metrics(
        tag_poses, world_from_board, arm_input.T_cam_imu, arm_input.board_points_m,
        arm_input.pixels, arm_input.camera_model, arm_input.times_s[arm_input.tag_indices], arm_input.parameters.poster,
        projected=(prediction, camera_points), whiten_reprojection=True)
    observation_rms = np.sqrt(np.mean(np.sum((prediction - arm_input.pixels) ** 2, axis=-1), axis=-1))
    rejected = (depth['invalid_depth_observations'] > 0
                or whitened_rms > poster.acceptance.maximum_reprojection_rms_px)
    return _TagEvidence(metrics, depth, position_support, observation_rms.tolist(),
                        observation_whitened_rms.tolist(), rejected)


def _tag_depth_diagnostics(arm_input, tag_depths: np.ndarray) -> dict:
    """标签角点在相机前方的深度分布；任何非正深度都使结果被拒绝。"""
    invalid_tag_depths = tag_depths <= 0
    return dict(
        threshold_m=0.0,
        invalid_depth_observations=int(np.count_nonzero(invalid_tag_depths)),
        min_m=float(np.min(tag_depths)), p01_m=float(np.percentile(tag_depths, 1)),
        median_m=float(np.median(tag_depths)), max_m=float(np.max(tag_depths)),
        positive_fraction=float(np.mean(tag_depths > 0)),
        invalid_details=[dict(observation=int(row), node=int(arm_input.tag_indices[row]),
            imu_time_s=float(arm_input.times_s[arm_input.tag_indices[row]]),
            invalid_corner_indices=np.flatnonzero(invalid_tag_depths[row]).astype(int).tolist(),
            depths_m=np.asarray(tag_depths[row], dtype=float).tolist())
            for row in np.flatnonzero(np.any(invalid_tag_depths, axis=1))])


@dataclass
class _NaturalEvidence:
    observations: int
    rms_px: float | None
    residuals: list
    by_camera: dict
    supported_nodes: np.ndarray
    camera_rms_values: list
    rejected: bool


def _natural_pixel_error(pose, point, camera, observed):
    """Return the pixel error and whether projection was invalid."""
    in_body = pose[:3, :3].T @ (point - pose[:3, 3])
    in_camera = camera.T_cam_imu[:3, :3] @ in_body + camera.T_cam_imu[:3, 3]
    if np.isfinite(in_camera).all() and in_camera[2] > _MIN_NATURAL_DEPTH_M:
        error = float(np.linalg.norm(camera.model.project(in_camera[None])[0] - observed))
        if np.isfinite(error):
            return error, False
    return _INVALID_NATURAL_RESIDUAL_PX, True


_DIAG_GRID_SIZE = 4


def _valid_diag_grid_cells(cx: float, cy: float, radius: float, grid_size: int = _DIAG_GRID_SIZE) -> int:
    span = 2.0 * radius
    step = span / float(grid_size)
    valid = 0
    for gy in range(grid_size):
        y0, y1 = gy * step, (gy + 1) * step
        dy = 0.0 if y0 <= cy <= y1 else min(abs(cy - y0), abs(cy - y1))
        for gx in range(grid_size):
            x0, x1 = gx * step, (gx + 1) * step
            dx = 0.0 if x0 <= cx <= x1 else min(abs(cx - x0), abs(cx - x1))
            if dx * dx + dy * dy <= radius * radius + 1e-9:
                valid += 1
    return max(1, valid)


def _empty_natural_geometry_summary(total_sampled_frames: int = 0) -> dict:
    return dict(
        total_sampled_frames=int(total_sampled_frames),
        frames_with_landmarks=0,
        zero_landmark_frame_ratio=(1.0 if total_sampled_frames > 0 else None),
        median_landmarks_per_frame=None,
        p10_landmarks_per_frame=None,
        median_spatial_spread=None,
        p10_spatial_spread=None,
        median_spatial_isotropy=None,
        p10_spatial_isotropy=None,
        median_occupied_grid_ratio=None,
        p10_occupied_grid_ratio=None,
        median_depth_m=None,
        p90_depth_m=None,
    )


def _camera_natural_geometry(
    good_nodes: np.ndarray,
    good_pixels: np.ndarray,
    good_depths: np.ndarray,
    times_s: np.ndarray,
    disc_radius: float,
    *,
    cx: float | None = None,
    cy: float | None = None,
    total_sampled_frames: int = 0,
    grid_size: int = _DIAG_GRID_SIZE,
) -> tuple[list[float], list[int], list[float], list[float], list[float], dict]:
    """统计单镜头逐节点有效自然地标数、空间跨度、各向同性与网格覆盖率（纯诊断，不参与验收决策）。"""
    if not len(good_nodes):
        return (
            [],
            [],
            [],
            [],
            [],
            _empty_natural_geometry_summary(total_sampled_frames),
        )
    order = np.argsort(good_nodes, kind='mergesort')
    sorted_nodes = good_nodes[order]
    sorted_pixels = good_pixels[order]
    uniq_nodes, starts, counts = np.unique(sorted_nodes, return_index=True, return_counts=True)
    radius = max(float(disc_radius), 1.0)
    center_x = radius if cx is None else float(cx)
    center_y = radius if cy is None else float(cy)
    valid_cells = _valid_diag_grid_cells(center_x, center_y, radius, grid_size=grid_size)
    cell_step = (2.0 * radius) / float(grid_size)
    spreads: list[float] = []
    isotropies: list[float] = []
    occupied_ratios: list[float] = []
    for start, count in zip(starts.tolist(), counts.tolist()):
        pts = sorted_pixels[start : start + count]
        gx = np.clip((pts[:, 0] / cell_step).astype(int), 0, grid_size - 1)
        gy = np.clip((pts[:, 1] / cell_step).astype(int), 0, grid_size - 1)
        occupied = len(set(zip(gx.tolist(), gy.tolist())))
        occupied_ratios.append(round(min(1.0, float(occupied) / float(valid_cells)), 4))
        if count < 2:
            spreads.append(0.0)
            isotropies.append(0.0)
            continue
        centroid = np.mean(pts, axis=0)
        centered = pts - centroid
        rms_r = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
        spreads.append(round(min(1.0, rms_r / radius), 4))
        if count < 3:
            isotropies.append(0.0)
            continue
        cov = (centered.T @ centered) / float(count)
        eigs = np.linalg.eigvalsh(cov)
        iso = 0.0 if eigs[1] <= 1e-9 else float(np.clip(eigs[0] / eigs[1], 0.0, 1.0))
        isotropies.append(round(iso, 4))
    spreads_arr = np.asarray(spreads, dtype=float)
    iso_arr = np.asarray(isotropies, dtype=float)
    occ_arr = np.asarray(occupied_ratios, dtype=float)
    denom_frames = max(int(total_sampled_frames), int(len(uniq_nodes)))
    zero_frames = max(0, denom_frames - int(len(uniq_nodes)))
    zero_ratio = round(float(zero_frames) / float(denom_frames), 4) if denom_frames > 0 else 0.0
    summary = dict(
        total_sampled_frames=int(denom_frames),
        frames_with_landmarks=int(len(uniq_nodes)),
        zero_landmark_frame_ratio=zero_ratio,
        median_landmarks_per_frame=round(float(np.median(counts)), 2),
        p10_landmarks_per_frame=round(float(np.percentile(counts, 10)), 2),
        median_spatial_spread=round(float(np.median(spreads_arr)), 4),
        p10_spatial_spread=round(float(np.percentile(spreads_arr, 10)), 4),
        median_spatial_isotropy=round(float(np.median(iso_arr)), 4),
        p10_spatial_isotropy=round(float(np.percentile(iso_arr, 10)), 4),
        median_occupied_grid_ratio=round(float(np.median(occ_arr)), 4),
        p10_occupied_grid_ratio=round(float(np.percentile(occ_arr, 10)), 4),
        median_depth_m=round(float(np.median(good_depths)), 4),
        p90_depth_m=round(float(np.percentile(good_depths, 90)), 4),
    )
    return (
        times_s[uniq_nodes].tolist(),
        counts.astype(int).tolist(),
        spreads,
        isotropies,
        occupied_ratios,
        summary,
    )


def evaluate_natural_training(arm_input, poses, landmark) -> _NaturalEvidence:
    """自然点重投影：按镜头批量投影，保持逐观测残差、各镜头 RMS 与位置支持节点等价。"""
    from umi.reconstruction.estimation.base_tag import sample_tag_frames

    vio_cfg = getattr(arm_input.parameters, 'poster_vio', None)
    keyframes_cfg = getattr(vio_cfg, 'keyframes', None)
    keyframe_dt = float(getattr(keyframes_cfg, 'maximum_dt_s', 0.0) or 0.0)
    sampled_frame_count = (
        int(np.count_nonzero(sample_tag_frames(arm_input.times_s, keyframe_dt)))
        if keyframe_dt > 0.0
        else int(len(arm_input.times_s))
    )
    per_camera = {
        name: dict(
            errors=[],
            nodes=[],
            tracks=0,
            invalid_depth_observations=0,
            observed_imu_times_s=[],
            observed_landmark_counts=[],
            observed_spatial_spread=[],
            observed_spatial_isotropy=[],
            observed_occupied_grid_ratio=[],
            geometry_summary=_empty_natural_geometry_summary(sampled_frame_count),
        )
        for name in ('front', 'rear')
    }
    n_tracks = len(arm_input.natural_tracks)
    natural_residuals = [None] * n_tracks
    grouped = {'front': [], 'rear': []}
    for track_index, track in enumerate(arm_input.natural_tracks):
        camera_name = track.get('camera', 'rear')
        per_camera[camera_name]['tracks'] += 1
        nodes = np.asarray(track['node_indices'], dtype=int)
        pixels = np.asarray(track['pixels'], dtype=float)
        point = np.asarray(landmark(camera_name, track['track_id']), dtype=float)
        grouped[camera_name].append((track_index, track, nodes, pixels, point))

    max_rms = arm_input.parameters.poster.acceptance.maximum_reprojection_rms_px
    for camera_name in ('front', 'rear'):
        entries = grouped[camera_name]
        if not entries:
            continue
        camera = natural_camera(arm_input, camera_name)
        camera_evidence = per_camera[camera_name]
        all_nodes = np.concatenate([entry[2] for entry in entries])
        all_pixels = np.concatenate([entry[3] for entry in entries])
        repeats = np.fromiter((len(entry[2]) for entry in entries), dtype=int, count=len(entries))
        all_points = np.repeat(np.stack([entry[4] for entry in entries], axis=0), repeats, axis=0)
        obs_poses = poses[all_nodes]
        in_body = np.einsum('nji,nj->ni', obs_poses[:, :3, :3], all_points - obs_poses[:, :3, 3])
        in_camera = in_body @ camera.T_cam_imu[:3, :3].T + camera.T_cam_imu[:3, 3]
        valid_depth = np.isfinite(in_camera).all(axis=1) & (in_camera[:, 2] > _MIN_NATURAL_DEPTH_M)
        all_errors = np.full(len(all_nodes), _INVALID_NATURAL_RESIDUAL_PX, dtype=float)
        all_invalid = np.ones(len(all_nodes), dtype=bool)
        valid_indices = np.flatnonzero(valid_depth)
        if len(valid_indices):
            projected = camera.model.project(in_camera[valid_indices])
            norm_errors = np.linalg.norm(projected - all_pixels[valid_indices], axis=1)
            finite_mask = np.isfinite(norm_errors)
            good_indices = valid_indices[finite_mask]
            all_errors[good_indices] = norm_errors[finite_mask]
            all_invalid[good_indices] = False

        camera_evidence['invalid_depth_observations'] = int(np.count_nonzero(all_invalid))
        camera_evidence['errors'] = all_errors.tolist()
        good_obs = (all_errors <= max_rms) & (~all_invalid)
        camera_evidence['nodes'] = all_nodes[good_obs].tolist()
        disc_radius = max(float(camera.model.cx), float(camera.model.cy), 960.0)
        obs_times, obs_counts, obs_spreads, obs_iso, obs_occ, geom_summary = _camera_natural_geometry(
            all_nodes[good_obs],
            all_pixels[good_obs],
            in_camera[good_obs, 2],
            arm_input.times_s,
            disc_radius,
            cx=float(camera.model.cx),
            cy=float(camera.model.cy),
            total_sampled_frames=max(sampled_frame_count, len(np.unique(all_nodes))),
        )
        camera_evidence['observed_imu_times_s'] = obs_times
        camera_evidence['observed_landmark_counts'] = obs_counts
        camera_evidence['observed_spatial_spread'] = obs_spreads
        camera_evidence['observed_spatial_isotropy'] = obs_iso
        camera_evidence['observed_occupied_grid_ratio'] = obs_occ
        camera_evidence['geometry_summary'] = geom_summary
        offset = 0
        for track_index, track, nodes, _, _ in entries:
            length = len(nodes)
            end = offset + length
            natural_residuals[track_index] = dict(
                key=list(track_key(track)),
                errors_px=all_errors[offset:end].tolist(),
                invalid_projections=all_invalid[offset:end].tolist())
            offset = end

    natural_errors = [error for entry in natural_residuals for error in entry['errors_px']]
    finite_natural_errors = [error for error in natural_errors
                             if np.isfinite(error) and error < _INVALID_NATURAL_RESIDUAL_PX]
    natural_rms = (float(np.sqrt(np.mean(np.square(finite_natural_errors))))
                   if finite_natural_errors else None)
    by_camera, supported_nodes, camera_rms_values, rejected = {}, [], [], False
    for camera_name, camera_evidence in per_camera.items():
        errors = camera_evidence['errors']
        finite_errors = [error for error in errors
                         if np.isfinite(error) and error < _INVALID_NATURAL_RESIDUAL_PX]
        rms = (float(np.sqrt(np.mean(np.square(finite_errors))))
               if finite_errors else None)
        if rms is not None:
            camera_rms_values.append(rms)
            rejected |= rms > max_rms
        rejected |= camera_evidence['invalid_depth_observations'] > 0
        # Require three landmarks in one camera, without mixing lens pixels.
        nodes = natural_support_nodes(camera_evidence['nodes'])
        supported_nodes.extend(nodes.tolist())
        by_camera[camera_name] = dict(
            tracks=camera_evidence['tracks'],
            observations=len(errors),
            invalid_depth_observations=camera_evidence['invalid_depth_observations'],
            reprojection_rms_px=rms,
            support_imu_times_s=arm_input.times_s[nodes].tolist(),
            observed_imu_times_s=camera_evidence['observed_imu_times_s'],
            observed_landmark_counts=camera_evidence['observed_landmark_counts'],
            observed_spatial_spread=camera_evidence['observed_spatial_spread'],
            observed_spatial_isotropy=camera_evidence['observed_spatial_isotropy'],
            observed_occupied_grid_ratio=camera_evidence['observed_occupied_grid_ratio'],
            geometry_summary=camera_evidence['geometry_summary'],
        )
    return _NaturalEvidence(len(natural_errors), natural_rms, natural_residuals, by_camera,
                            np.unique(supported_nodes).astype(int), camera_rms_values, bool(rejected))


def _vet_holdout_observations(arm_input, held: np.ndarray) -> tuple[np.ndarray, int]:
    """Filter out-of-FOV and intra-frame planar-board false-positive tags within the cull budget.

    Uses only each held-out frame's own pixels, the static board layout and rear intrinsics,
    never solved trajectories, seeds or IMU. If intra-frame outliers exceed the ordinary
    culling budget or minimum frame/span coverage, raw held-out tags are kept so evaluation rejects.
    """
    from umi.perception.poster.pnp import solve_frame_candidates
    from umi.perception.poster.quality import cull_decision, cull_threshold
    from umi.reconstruction.backends.poster_vio.initialize import (
        build_hypothesis_groups,
        evaluate_hypothesis_groups,
        select_frame_consensus,
    )

    rows = np.flatnonzero(held)
    if not len(rows):
        return held, 0
    nodes = arm_input.tag_indices[rows]
    points = arm_input.board_points_m[rows]
    pixels = arm_input.pixels[rows]
    model = arm_input.camera_model
    cos_fov_limit = float(np.cos(np.deg2rad(85.0)))
    rays = model.unproject(pixels.reshape(-1, 2)).reshape(len(rows), 4, 3)
    in_fov = np.isfinite(rays).all(axis=(1, 2)) & (rays[:, :, 2] > cos_fov_limit).all(axis=1)
    outlier = ~in_fov
    cull_limit = cull_threshold(arm_input.parameters.poster)
    for node in np.unique(nodes):
        local = np.flatnonzero(nodes == node)
        local_usable = in_fov[local]
        valid_indices = np.flatnonzero(local_usable)
        if len(valid_indices) >= 2 and len(valid_indices) * 2 > len(local):
            candidates, prefix_poses, prefix_lens = evaluate_hypothesis_groups(
                [valid_indices], points[local], pixels[local], rays[local], local_usable,
                model, arm_input.parameters, solve_frame_candidates, True,
                cull_limit=cull_limit, minimum_seed_tags=2)
            pose, inliers = None, None
            if candidates:
                pose, inliers, _, _ = select_frame_consensus(
                    candidates, np.zeros(len(candidates)), None,
                    points[local], pixels[local], model, arm_input.parameters)
            if (len(valid_indices) > 2
                    and INITIALIZATION_MAXIMUM_HYPOTHESES > 1
                    and (pose is None or int(np.count_nonzero(inliers)) < len(valid_indices))):
                pair_groups = build_hypothesis_groups(valid_indices, arm_input.parameters, minimum_seed_tags=2)[1:]
                candidates, _, _ = evaluate_hypothesis_groups(
                    pair_groups, points[local], pixels[local], rays[local], local_usable,
                    model, arm_input.parameters, solve_frame_candidates, True,
                    cull_limit=cull_limit, minimum_seed_tags=2,
                    prefix_poses=prefix_poses, prefix_lens=prefix_lens)
                if candidates:
                    pose, inliers, _, _ = select_frame_consensus(
                        candidates, np.zeros(len(candidates)), None,
                        points[local], pixels[local], model, arm_input.parameters)
                else:
                    pose = None
            if pose is not None:
                outlier[local[~inliers]] = True
            else:
                # 视野内 >=2 颗标签在平面海报几何下无任何自洽位姿（如 1 真 + 1 误检），整帧标记待预算裁决。
                outlier[local] = True
    if not np.any(outlier):
        return held, 0
    decision = cull_decision(outlier, nodes, arm_input.times_s[nodes], arm_input.parameters.poster, 2)
    if not decision['allowed']:
        return held, 0
    vetted = held.copy()
    vetted[rows[outlier]] = False
    return vetted, int(np.count_nonzero(outlier))


def _neighbor_interpolated_pose(
    times_s: np.ndarray,
    traj: np.ndarray,
    node: int,
    excluded_nodes: set[int],
) -> np.ndarray | None:
    """Estimate the smooth neighbor-consistent pose at ``node`` without using ``traj[node]``."""
    n_total = len(traj)
    prev_idx = next((idx for idx in range(node - 1, -1, -1) if idx not in excluded_nodes), None)
    next_idx = next((idx for idx in range(node + 1, n_total) if idx not in excluded_nodes), None)
    if prev_idx is not None and next_idx is not None:
        dt_total = float(times_s[next_idx] - times_s[prev_idx])
        if dt_total <= 0.0:
            return None
        alpha = float((times_s[node] - times_s[prev_idx]) / dt_total)
        t_interp = (1.0 - alpha) * traj[prev_idx, :3, 3] + alpha * traj[next_idx, :3, 3]
        r_prev = Rotation.from_matrix(traj[prev_idx, :3, :3])
        r_next = Rotation.from_matrix(traj[next_idx, :3, :3])
        delta_rot = (r_prev.inv() * r_next).as_rotvec()
        r_interp = r_prev * Rotation.from_rotvec(alpha * delta_rot)
    elif prev_idx is not None:
        prev2_idx = next((idx for idx in range(prev_idx - 1, -1, -1) if idx not in excluded_nodes), None)
        if prev2_idx is None:
            return None
        dt_prev = float(times_s[prev_idx] - times_s[prev2_idx])
        if dt_prev <= 0.0:
            return None
        alpha = float((times_s[node] - times_s[prev_idx]) / dt_prev)
        t_interp = traj[prev_idx, :3, 3] + alpha * (traj[prev_idx, :3, 3] - traj[prev2_idx, :3, 3])
        r_prev2 = Rotation.from_matrix(traj[prev2_idx, :3, :3])
        r_prev = Rotation.from_matrix(traj[prev_idx, :3, :3])
        delta_rot = (r_prev2.inv() * r_prev).as_rotvec()
        r_interp = r_prev * Rotation.from_rotvec(alpha * delta_rot)
    elif next_idx is not None:
        next2_idx = next((idx for idx in range(next_idx + 1, n_total) if idx not in excluded_nodes), None)
        if next2_idx is None:
            return None
        dt_next = float(times_s[next2_idx] - times_s[next_idx])
        if dt_next <= 0.0:
            return None
        alpha = float((times_s[next_idx] - times_s[node]) / dt_next)
        t_interp = traj[next_idx, :3, 3] - alpha * (traj[next2_idx, :3, 3] - traj[next_idx, :3, 3])
        r_next = Rotation.from_matrix(traj[next_idx, :3, :3])
        r_next2 = Rotation.from_matrix(traj[next2_idx, :3, :3])
        delta_rot = (r_next.inv() * r_next2).as_rotvec()
        r_interp = r_next * Rotation.from_rotvec(-alpha * delta_rot)
    else:
        return None
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = r_interp.as_matrix()
    pose[:3, 3] = t_interp
    return pose


def _evaluate_blur_corroboration(
    arm_input,
    solved,
    held: np.ndarray,
    outlier_mask: np.ndarray,
    per_obs_whitened: np.ndarray,
    holdout_max_rms_px: float,
) -> tuple[bool, str, list[dict]]:
    """Verify whether holdout outliers stem from observation outliers rather than a trajectory discontinuity."""
    held_nodes = arm_input.tag_indices[held]
    outlier_nodes = sorted({int(n) for n in held_nodes[outlier_mask]})
    excluded_set = set(outlier_nodes)
    traj = solved.trajectories[arm_input.arm]
    inv_t_cam_imu = np.linalg.inv(arm_input.T_cam_imu)
    board_pts_held = arm_input.board_points_m[held]
    pixels_held = arm_input.pixels[held]

    evidence_rows: list[dict] = []
    block_reasons: list[str] = []
    for node in outlier_nodes:
        in_node = held_nodes == node
        node_outliers = outlier_mask[in_node]
        whole_frame_shift = bool(np.all(node_outliers)) and int(np.count_nonzero(in_node)) >= 2
        frame_whitened = per_obs_whitened[in_node]
        frame_peak_px = float(np.max(frame_whitened)) if len(frame_whitened) else 0.0
        frame_rms_px = float(np.sqrt(np.mean(np.square(frame_whitened)))) if len(frame_whitened) else 0.0

        interp_pose = _neighbor_interpolated_pose(arm_input.times_s, traj, node, excluded_set)
        pos_jump_mm: float | None = None
        rot_jump_deg: float | None = None
        interp_rms_px: float | None = None
        trajectory_jump = False
        if interp_pose is not None:
            pos_jump_mm = float(np.linalg.norm(traj[node, :3, 3] - interp_pose[:3, 3]) * 1000.0)
            rot_jump_deg = float(np.degrees(Rotation.from_matrix(traj[node, :3, :3].T @ interp_pose[:3, :3]).magnitude()))
            pred_interp, pts_interp = project_observations(
                np.eye(4),
                np.repeat(interp_pose[None, :, :] @ inv_t_cam_imu, int(np.count_nonzero(in_node)), axis=0),
                board_pts_held[in_node],
                arm_input.camera_model,
            )
            if np.isfinite(pred_interp).all() and np.all(pts_interp[:, :, 2] > 0):
                _, interp_rms = whitened_tag_rms_px(
                    pred_interp, pixels_held[in_node], arm_input.camera_model, arm_input.parameters.poster
                )
                interp_rms_px = float(interp_rms)
            # If the neighbor-interpolated smooth trajectory explains the raw corners while traj[node] jumped,
            # the outlier is a trajectory node discontinuity rather than image blur.
            if (pos_jump_mm >= 12.0 or rot_jump_deg >= 2.0) and (
                interp_rms_px is not None and interp_rms_px <= holdout_max_rms_px
            ):
                trajectory_jump = True

        # Optional independent sharpness / exposure gyro corroboration when attached to observation.
        blur_meta = getattr(arm_input.observation, 'blur_metrics', None)
        sharpness_ok = True
        if isinstance(blur_meta, dict) and node in blur_meta:
            meta = blur_meta[node] or {}
            sharpness_ok = bool(meta.get('is_blurry', True) or meta.get('high_gyro', True))

        node_corroborated = (not trajectory_jump) and sharpness_ok
        reason = 'trajectory_discontinuity_detected' if trajectory_jump else ('sharpness_contradicts_blur' if not sharpness_ok else 'smooth_trajectory_corroborated_obs_outlier')
        if not node_corroborated:
            block_reasons.append(reason)
        evidence_rows.append(dict(
            node=int(node),
            imu_time_s=float(arm_input.times_s[node]),
            tag_count=int(np.count_nonzero(in_node)),
            outlier_count=int(np.count_nonzero(node_outliers)),
            whole_frame_shift=whole_frame_shift,
            frame_whitened_rms_px=round(frame_rms_px, 4),
            frame_peak_whitened_px=round(frame_peak_px, 4),
            neighbor_interp_whitened_rms_px=(round(interp_rms_px, 4) if interp_rms_px is not None else None),
            neighbor_pos_jump_mm=(round(pos_jump_mm, 3) if pos_jump_mm is not None else None),
            neighbor_rot_jump_deg=(round(rot_jump_deg, 3) if rot_jump_deg is not None else None),
            corroborated=node_corroborated,
            reason=reason,
        ))
    allowed = len(block_reasons) == 0
    return allowed, (block_reasons[0] if block_reasons else 'corroborated'), evidence_rows


def evaluate_tag_holdout(arm_input, solved):
    """留出的标签帧（未参与初始化和求解）的重投影与深度验收；返回 (证据, 是否拒绝, RMS 或 None)。"""
    failed, rms = False, None
    raw_held = (np.zeros(len(arm_input.pixels), dtype=bool) if arm_input.tag_holdout_mask is None else arm_input.tag_holdout_mask)
    held, consensus_removed = _vet_holdout_observations(arm_input, raw_held) if np.any(raw_held) else (raw_held, 0)
    frames = len(np.unique(arm_input.tag_indices[held]))
    holdout_cfg = arm_input.parameters.poster_vio.holdout
    initial_status = ('not_prepared' if arm_input.tag_holdout_mask is None else
                      'disabled' if not holdout_cfg.stride else 'insufficient_evidence')
    holdout = dict(status=initial_status,
        enabled=bool(holdout_cfg.stride > 0),
        active=False,
        insufficient_while_enabled=bool(holdout_cfg.stride > 0 and initial_status == 'insufficient_evidence'),
        independent_frames=frames, observations=int(np.count_nonzero(held)),
        consensus_outliers_removed=consensus_removed,
        invalid_depth_observations=0,
        invalid_depth_details=[],
        depth_summary=None,
        depth_barrier=dict(z_min_m=1e-3, transition_m=2e-4, sigma_m=1e-4,
                           uses_pixels=False),
        initialization_and_graph_excluded=arm_input.tag_holdout_mask is not None,
        independent_physical_accuracy=False,
        maximum_rms_px=holdout_cfg.maximum_rms_px)
    if np.any(held):
        prediction, points = project_observations(np.eye(4),
            solved.trajectories[arm_input.arm][arm_input.tag_indices[held]] @ np.linalg.inv(arm_input.T_cam_imu),
            arm_input.board_points_m[held], arm_input.camera_model)
        if not np.isfinite(prediction).all() or not np.isfinite(points).all():
            raise PosterSolveQualityError(f'{arm_input.arm} poster_vio 留出投影出现非有限值')
        raw_metrics = residual_metrics(prediction, arm_input.pixels[held])
        per_obs_whitened, raw_whitened_rms = whitened_tag_rms_px(
            prediction, arm_input.pixels[held], arm_input.camera_model, arm_input.parameters.poster)
        raw_metrics['whitened_rms_px'] = raw_whitened_rms
        metrics = dict(raw_metrics)
        whitened_rms = raw_whitened_rms

        held_nodes_arr = arm_input.tag_indices[held]
        frame_peak_whitened_px = {
            int(node): round(float(np.max(per_obs_whitened[held_nodes_arr == node])), 4)
            for node in np.unique(held_nodes_arr)
        }
        depths = points[:, :, 2]
        invalid_mask = depths <= 0
        invalid_depth_observations = int(np.count_nonzero(invalid_mask))
        motion_blur_outliers_removed = 0
        motion_blur_culled_nodes: list[int] = []
        motion_blur_culled_imu_times_s: list[float] = []
        blur_cull_evidence: list[dict] = []
        blur_cull_blocked_reason: str | None = None
        needs_review = False
        keep_eval = np.ones(len(per_obs_whitened), dtype=bool)
        # 若中位残差健康但 RMS 被极少数高速运动模糊离群观测拉超，按 <=15%（与 poster.culling 一致）预算剔除；
        # 整帧多标签同时超差时，必须与相邻轨迹连续性互相印证，拒绝把真实轨迹单帧突变误判为运动模糊。
        if (invalid_depth_observations == 0
                and raw_whitened_rms > holdout_cfg.maximum_rms_px
                and raw_metrics['median_px'] <= holdout_cfg.maximum_rms_px):
            blur_threshold = max(2.0 * float(holdout_cfg.maximum_rms_px), float(cull_threshold(arm_input.parameters.poster)))
            outlier_mask = np.asarray(per_obs_whitened, dtype=float) > blur_threshold
            blur_fraction = min(0.15, float(arm_input.parameters.poster.culling.maximum_fraction))
            max_blur_outliers = int(np.floor(len(per_obs_whitened) * blur_fraction + 1e-12))
            if 0 < int(np.count_nonzero(outlier_mask)) <= max_blur_outliers:
                candidate_keep = ~outlier_mask
                kept_frames = len(np.unique(held_nodes_arr[candidate_keep]))
                if kept_frames >= 2:
                    corroborated, block_reason, blur_cull_evidence = _evaluate_blur_corroboration(
                        arm_input, solved, held, outlier_mask, per_obs_whitened, float(holdout_cfg.maximum_rms_px),
                    )
                    if corroborated:
                        keep_eval = candidate_keep
                        metrics = residual_metrics(prediction[keep_eval], arm_input.pixels[held][keep_eval])
                        _, whitened_rms = whitened_tag_rms_px(
                            prediction[keep_eval], arm_input.pixels[held][keep_eval],
                            arm_input.camera_model, arm_input.parameters.poster)
                        motion_blur_outliers_removed = int(np.count_nonzero(outlier_mask))
                        motion_blur_culled_nodes = sorted({int(n) for n in held_nodes_arr[outlier_mask]})
                        motion_blur_culled_imu_times_s = [float(arm_input.times_s[n]) for n in motion_blur_culled_nodes]
                        frames = kept_frames
                        needs_review = any(row.get('whole_frame_shift') for row in blur_cull_evidence)
                    else:
                        blur_cull_blocked_reason = block_reason
                        needs_review = True
        metrics['whitened_rms_px'] = whitened_rms
        holdout['whitened_rms_px'] = whitened_rms
        holdout['raw_whitened_rms_px'] = float(raw_whitened_rms)
        holdout['raw_metrics'] = raw_metrics
        holdout['frame_peak_whitened_px'] = frame_peak_whitened_px
        holdout['motion_blur_outliers_removed'] = motion_blur_outliers_removed
        holdout['motion_blur_culled_fraction'] = (
            round(float(motion_blur_outliers_removed / len(per_obs_whitened)), 4)
            if len(per_obs_whitened) else 0.0
        )
        holdout['motion_blur_culled_nodes'] = motion_blur_culled_nodes
        holdout['motion_blur_culled_imu_times_s'] = motion_blur_culled_imu_times_s
        holdout['blur_cull_evidence'] = blur_cull_evidence
        holdout['blur_cull_blocked_reason'] = blur_cull_blocked_reason
        holdout['needs_review'] = needs_review
        holdout['depth_summary'] = dict(min_m=float(np.min(depths)),
            p01_m=float(np.percentile(depths, 1)), median_m=float(np.median(depths)),
            max_m=float(np.max(depths)), positive_fraction=float(np.mean(depths > 0)))
        held_rows = np.flatnonzero(held)
        tag_ids = np.asarray(arm_input.observation.tag_ids)
        holdout['invalid_depth_details'] = [dict(
            observation=int(row), node=int(arm_input.tag_indices[row]),
            imu_time_s=float(arm_input.times_s[arm_input.tag_indices[row]]),
            tag_id=int(tag_ids[row]),
            invalid_corner_indices=np.flatnonzero(invalid_mask[index]).astype(int).tolist(),
            depths_m=np.asarray(depths[index], dtype=float).tolist())
            for index, row in enumerate(held_rows) if np.any(invalid_mask[index])]
        holdout['invalid_depth_observations'] = invalid_depth_observations
        failed = bool(invalid_depth_observations
                      or whitened_rms > holdout_cfg.maximum_rms_px)
        final_status = 'rejected' if failed else 'passed' if frames >= 2 else 'insufficient_evidence'
        holdout.update(
            metrics=metrics,
            independent_frames=frames,
            observations=int(np.count_nonzero(keep_eval)),
            imu_times_s=np.unique(arm_input.times_s[held_nodes_arr[keep_eval]]).tolist(),
            status=final_status,
            active=bool(final_status in ('passed', 'rejected')),
            insufficient_while_enabled=bool(holdout_cfg.stride > 0 and final_status == 'insufficient_evidence'),
        )
        if np.isfinite(whitened_rms):
            rms = whitened_rms
    return holdout, failed, rms


def _vet_natural_holdout_observations(natural_holdout: list[dict], arm_input) -> tuple[list[dict], int]:
    """剔除各镜头累计剔除预算内的稀疏动态/光流滑移留出外点；超预算或破坏覆盖时原样保留以拒绝。"""
    if not natural_holdout:
        return natural_holdout, 0
    cull_cfg = arm_input.parameters.poster_vio.culling
    threshold_px = float(cull_cfg.natural_threshold_px)
    max_fraction = float(cull_cfg.maximum_natural_fraction)
    if max_fraction <= 0.0 or threshold_px <= 0.0:
        return natural_holdout, 0
    drop_indices: set[int] = set()
    for camera in ('front', 'rear'):
        cam_indices = [idx for idx, row in enumerate(natural_holdout) if row['camera'] == camera]
        if not cam_indices:
            continue
        max_outliers = int(np.floor(len(cam_indices) * max_fraction + 1e-12))
        if max_outliers <= 0:
            continue
        outliers = [
            idx for idx in cam_indices
            if row_is_invalid(natural_holdout[idx]) or natural_holdout[idx]['error_px'] > threshold_px
        ]
        if 0 < len(outliers) <= max_outliers and len(cam_indices) - len(outliers) >= 2:
            drop_indices.update(outliers)
    if not drop_indices:
        return natural_holdout, 0
    vetted = [row for idx, row in enumerate(natural_holdout) if idx not in drop_indices]
    if len(vetted) < 3 or len({row['node'] for row in vetted}) < 2:
        return natural_holdout, 0
    return vetted, len(drop_indices)


def row_is_invalid(row: dict) -> bool:
    return bool(row.get('invalid', False)) or not np.isfinite(row['error_px'])


def evaluate_natural_holdout(arm_input, solved, landmark, world_from_board):
    """留出的自然点像素按冻结地标重投影验收；返回 (证据, 是否拒绝, RMS 或 None)。"""
    failed, rms = False, None
    raw_natural_holdout, skipped = [], []
    invalid_natural_holdout = 0
    board_from_world = np.linalg.inv(world_from_board)
    for track in arm_input.natural_tracks:
        held = ~natural_training(track)
        if not np.any(held):
            continue
        camera_name = track.get('camera', 'rear')
        world_point = landmark(camera_name, track['track_id'])
        if world_point is None:
            skipped.append(list(track_key(track)))
            continue
        point = (board_from_world @ np.r_[world_point, 1.])[:3]
        calibration = natural_camera(arm_input, camera_name)
        for node, pixel in zip(np.asarray(track['node_indices'])[held], np.asarray(track['pixels'])[held]):
            pose = solved.trajectories[arm_input.arm][node]
            error, invalid = _natural_pixel_error(pose, point, calibration, pixel)
            if invalid:
                invalid_natural_holdout += 1
            raw_natural_holdout.append(dict(
                camera=camera_name, track_id=track['track_id'], node=int(node),
                error_px=error, **({'invalid': True} if invalid else {}),
            ))
    natural_holdout, outliers_removed = _vet_natural_holdout_observations(raw_natural_holdout, arm_input)
    remaining_invalid = sum(1 for row in natural_holdout if row_is_invalid(row))
    metrics = residual_summary([row['error_px'] for row in natural_holdout])
    by_camera = {camera: residual_summary([row['error_px'] for row in natural_holdout
                                                    if row['camera'] == camera]) for camera in ('front', 'rear')}
    natural_frames = len({row['node'] for row in natural_holdout})
    prepared = any('holdout_mask' in track for track in arm_input.natural_tracks)
    holdout_cfg = arm_input.parameters.poster_vio.holdout
    status = ('disabled' if not holdout_cfg.natural_stride else
              'not_prepared' if arm_input.natural_tracks and not prepared else 'insufficient_evidence')
    if len(natural_holdout) >= 3 and natural_frames >= 2:
        status = 'passed'
    if metrics['rms_px'] is not None:
        failed = bool(remaining_invalid or any(
            record['rms_px'] is not None and record['rms_px'] > holdout_cfg.maximum_rms_px
            for record in by_camera.values()))
        status = 'rejected' if failed else status
        if remaining_invalid == 0 and np.isfinite(metrics['rms_px']):
            rms = metrics['rms_px']
    natural_holdout_evidence = dict(status=status, metrics=metrics, observations=raw_natural_holdout,
        independent_frames=natural_frames, by_camera=by_camera,
        maximum_rms_px=holdout_cfg.maximum_rms_px,
        consensus_outliers_removed=outliers_removed,
        invalid_depth_observations=remaining_invalid,
        raw_invalid_depth_observations=invalid_natural_holdout,
        removed_tracks=skipped,
        triangulation_and_graph_excluded=True, independent_physical_accuracy=False)
    return natural_holdout_evidence, failed, rms
