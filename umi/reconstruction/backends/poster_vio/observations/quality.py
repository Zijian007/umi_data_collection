"""Measure pixel errors, depths and held-out support on solved poses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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


def evaluate_natural_training(arm_input, poses, landmark) -> _NaturalEvidence:
    """自然点重投影：按镜头批量投影，保持逐观测残差、各镜头 RMS 与位置支持节点等价。"""
    per_camera = {name: dict(errors=[], nodes=[], tracks=0, invalid_depth_observations=0)
                  for name in ('front', 'rear')}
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
        camera_evidence['nodes'] = all_nodes[all_errors <= max_rms].tolist()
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
        by_camera[camera_name] = dict(tracks=camera_evidence['tracks'], observations=len(errors),
            invalid_depth_observations=camera_evidence['invalid_depth_observations'],
            reprojection_rms_px=rms, support_imu_times_s=arm_input.times_s[nodes].tolist())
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


def evaluate_tag_holdout(arm_input, solved):
    """留出的标签帧（未参与初始化和求解）的重投影与深度验收；返回 (证据, 是否拒绝, RMS 或 None)。"""
    failed, rms = False, None
    raw_held = (np.zeros(len(arm_input.pixels), dtype=bool) if arm_input.tag_holdout_mask is None else arm_input.tag_holdout_mask)
    held, consensus_removed = _vet_holdout_observations(arm_input, raw_held) if np.any(raw_held) else (raw_held, 0)
    frames = len(np.unique(arm_input.tag_indices[held]))
    holdout_cfg = arm_input.parameters.poster_vio.holdout
    holdout = dict(status=('not_prepared' if arm_input.tag_holdout_mask is None else
                          'disabled' if not holdout_cfg.stride else 'insufficient_evidence'),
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
        metrics = residual_metrics(prediction, arm_input.pixels[held])
        per_obs_whitened, whitened_rms = whitened_tag_rms_px(
            prediction, arm_input.pixels[held], arm_input.camera_model, arm_input.parameters.poster)
        depths = points[:, :, 2]
        invalid_mask = depths <= 0
        invalid_depth_observations = int(np.count_nonzero(invalid_mask))
        motion_blur_outliers_removed = 0
        keep_eval = np.ones(len(per_obs_whitened), dtype=bool)
        # 若中位残差健康但 RMS 被极少数高速运动模糊离群观测拉超，按 <=15%（与 poster.culling 一致）预算剔除明显离群观测复核（不掩盖系统漂移）。
        if (invalid_depth_observations == 0
                and whitened_rms > holdout_cfg.maximum_rms_px
                and metrics['median_px'] <= holdout_cfg.maximum_rms_px):
            blur_threshold = max(2.0 * float(holdout_cfg.maximum_rms_px), float(cull_threshold(arm_input.parameters.poster)))
            outlier_mask = np.asarray(per_obs_whitened, dtype=float) > blur_threshold
            blur_fraction = min(0.15, float(arm_input.parameters.poster.culling.maximum_fraction))
            max_blur_outliers = int(np.floor(len(per_obs_whitened) * blur_fraction + 1e-12))
            if 0 < int(np.count_nonzero(outlier_mask)) <= max_blur_outliers:
                candidate_keep = ~outlier_mask
                kept_frames = len(np.unique(arm_input.tag_indices[held][candidate_keep]))
                if kept_frames >= 2:
                    keep_eval = candidate_keep
                    metrics = residual_metrics(prediction[keep_eval], arm_input.pixels[held][keep_eval])
                    _, whitened_rms = whitened_tag_rms_px(
                        prediction[keep_eval], arm_input.pixels[held][keep_eval],
                        arm_input.camera_model, arm_input.parameters.poster)
                    motion_blur_outliers_removed = int(np.count_nonzero(outlier_mask))
                    frames = kept_frames
        metrics['whitened_rms_px'] = whitened_rms
        holdout['whitened_rms_px'] = whitened_rms
        holdout['motion_blur_outliers_removed'] = motion_blur_outliers_removed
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
        holdout.update(
            metrics=metrics,
            independent_frames=frames,
            observations=int(np.count_nonzero(keep_eval)),
            imu_times_s=np.unique(arm_input.times_s[arm_input.tag_indices[held][keep_eval]]).tolist(),
            status='rejected' if failed else 'passed' if frames >= 2 else 'insufficient_evidence',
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
        consensus_outliers_removed=outliers_removed,
        invalid_depth_observations=remaining_invalid,
        raw_invalid_depth_observations=invalid_natural_holdout,
        removed_tracks=skipped,
        triangulation_and_graph_excluded=True, independent_physical_accuracy=False)
    return natural_holdout_evidence, failed, rms
