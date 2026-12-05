"""海报视觉初始化、惯性初值和缺口补种。

算法主线（`seed_arm()` 入口）：
1. 标签筛选与留出划分：`_initialize_tags()` 保留完整留出帧用于最终验收，禁止参与初值和图优化。
2. 多标签共识 PnP：`robust_seed_poses()` 仅用双标签及以上候选与 IMU 陀螺预测连续性选出无歧义板位姿。
3. 惯性对齐：`_align_seed()` 优先执行 `align_inertial()` 线性估计重力方向、加速度零偏与节点速度；
   仅在限值超标或跨手支撑缺口时进入鲁棒恢复分支（`fit_training_seed()`）。
4. 全节点补种与单标签复核：`inertial_tail_seed()` 延拓尾段状态，`bridge_training_gaps()` 对全部长缺口做 IMU 桥接，
   `reject_single_tag_geometry()` 剔除几何不自洽单标签。
"""

from __future__ import annotations

from dataclasses import dataclass

import gtsam
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from umi.core.geometry import resample_pose_series
from umi.core.timing import video_to_imu_seconds
from umi.perception.poster.geometry import skew_batch, transform_points
from umi.perception.poster.pnp import FrameCandidateCache, solve_frame_candidates
from umi.perception.poster.quality import (
    corner_sigma_px, cull_decision, cull_threshold, whitened_tag_rms_px,
)
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.backends.poster_vio.observations.selection import (
    sample_tag_frames, select_holdout_frames, select_keyframes, select_tag_observations,
)
from umi.reconstruction.estimation.poster_factors import base_tag_corners_m
from umi.reconstruction.estimation.inertial import build_inertial_graph, integrate_gyro_rotation, preintegrate_samples
from umi.reconstruction.estimation.metric_initialization import (
    INERTIAL_KEYFRAME_S,
    fit_poster_gyro_bias,
    fit_training_seed,
    InertialSeedQualityError,
    PosterInitializationQualityError,
)


@dataclass(frozen=True)
class _TagRows:
    times: np.ndarray
    ids: np.ndarray
    points: np.ndarray
    pixels: np.ndarray
    holdout: np.ndarray
    initialized: np.ndarray
    single_tag: np.ndarray

    def select(self, rows: np.ndarray) -> _TagRows:
        return _TagRows(self.times[rows], self.ids[rows], self.points[rows], self.pixels[rows],
                        self.holdout[rows], self.initialized[rows], self.single_tag[rows])


@dataclass(frozen=True)
class ArmSeed:
    node_times: np.ndarray
    tag_indices: np.ndarray
    tags: _TagRows
    training_times: np.ndarray
    poses: np.ndarray
    gravity: np.ndarray
    acc_bias: np.ndarray
    velocities: np.ndarray
    gyro_bias: np.ndarray
    rear_imu_times: np.ndarray
    rear_feature_mask: np.ndarray
    inertial: dict
    evidence: dict
    pnp_rms: np.ndarray


def seed_arm(arm, detections, board, imu, output_times, rear, parameters, fusion, *,
             rear_offset_ns, keyframe_maximum_dt_s, solve_candidates=None, coverage_gap=None) -> ArmSeed:
    """Estimate a metric pose and velocity seed from in-memory tag and IMU observations."""
    if (len(output_times) < 3 or not np.isfinite(output_times).all()
            or np.any(np.diff(output_times) <= 0)
            or imu[0, 0] > output_times[0] or imu[-1, 0] < output_times[-1]):
        raise ValueError(f'{arm} poster_vio IMU 未完整覆盖工作镜头曝光时刻')
    ids, points, pixels, times = select_tag_observations(
        detections, board, rear_offset_ns, parameters,
        start_s=output_times[0], end_s=output_times[-1], model=rear.model)
    times = np.round(times, 9)
    if len(np.unique(times)) < 3:
        raise PosterVioQualityError('poster_vio 标签时刻至少需要三个')
    tags, training_times, tag_seeds, pnp_rms, initialization = _initialize_tags(
        (ids, points, pixels, times), rear, imu, fusion, parameters, solve_candidates)
    tag_seeds, gravity, acc_bias, velocities, inertial = _align_seed(
        training_times, tag_seeds, imu, fusion, arm, robust=True, coverage_gap=coverage_gap)

    # 联合图只保留按关键帧间隔采样的完整标签帧；种子不受影响。
    tags = tags.select(sample_tag_frames(tags.times, keyframe_maximum_dt_s))
    if len(np.unique(tags.times)) < 3:
        raise PosterVioQualityError('poster_vio 求解采样后标签时刻至少需要三个')

    # 输出时刻与环境镜头特征时刻都成为图节点，即使该时刻看不到标签。
    all_rear_times = video_to_imu_seconds(detections.video_times_s, rear_offset_ns)
    selected = (all_rear_times >= output_times[0]) & (all_rear_times <= output_times[-1])
    rear_times = np.round(all_rear_times[selected], 9)
    held_times = np.unique(tags.times[tags.holdout])
    feature_selected = selected & ~np.isin(np.round(all_rear_times, 9), held_times)
    node_times = np.unique(np.round(np.r_[output_times, rear_times], 9))
    gyro_bias = np.asarray(inertial['initial_gyro_bias_rad_s'])
    seed, node_velocities, tail_seed = inertial_tail_seed(training_times, tag_seeds, velocities, node_times,
        imu, gravity, gyro_bias, acc_bias,
        parameters=parameters, fusion=fusion)
    bridged = bridge_training_gaps(
        training_times, tag_seeds, velocities, node_times, seed, node_velocities, imu,
        gravity, gyro_bias, acc_bias, match_endpoint_velocity=('recovery_trigger' in inertial))
    if bridged > 0 or 'recovery_trigger' in inertial:
        inertial['imu_bridged_nodes'] = bridged
    inertial['tail_seed'] = tail_seed
    tag_indices = np.searchsorted(node_times, tags.times)
    initialization['single_tag_geometry_rejections'] = reject_single_tag_geometry(
        tags.single_tag, tags.points, tags.pixels, tags.ids, tags.times, seed[tag_indices],
        rear.T_cam_imu, rear.model, parameters)

    return ArmSeed(
        node_times=node_times, tag_indices=tag_indices, tags=tags, training_times=training_times,
        poses=seed, gravity=gravity, acc_bias=acc_bias, velocities=node_velocities, gyro_bias=gyro_bias,
        rear_imu_times=all_rear_times, rear_feature_mask=feature_selected, inertial=inertial,
        evidence=initialization, pnp_rms=pnp_rms)


def _initialize_tags(observed, rear, imu, fusion, parameters, solve_candidates):
    """Reserve complete tag frames for validation and fit the training poses."""
    ids, points, pixels, times = observed
    holdout = select_holdout_frames(times, parameters)
    training_rows = np.flatnonzero(~holdout)
    training_times, training_indices = np.unique(times[training_rows], return_inverse=True)
    if len(training_times) < 3:
        raise PosterVioQualityError('poster_vio 留出后训练标签时刻不足')
    training_times, poses, rms, keep, evidence = robust_seed_poses(
        training_times, training_indices, points[training_rows], pixels[training_rows],
        rear.T_cam_imu, rear.model, parameters, imu=imu,
        max_rotation_step_deg=fusion.split_rotation_deg,
        solve_candidates=solve_candidates)
    initialized = np.ones(len(points), dtype=bool)
    initialized[training_rows] = keep
    single_tag = np.zeros(len(points), dtype=bool)
    for record in evidence['removed']:
        row = int(training_rows[record['observation']])
        record.update(observation=row, tag_id=int(ids[row]))
        single_tag[row] = record.get('single_tag_candidate', False)
    return _TagRows(times, ids, points, pixels, holdout, initialized, single_tag), training_times, poses, rms, evidence


def _align_seed(times, poses, imu, fusion, arm, *, robust, coverage_gap):
    """Try normal inertial alignment, with recovery for an IMU limit or a partner gap."""
    if coverage_gap is None:
        try:
            gravity, bias, velocities, evidence = align_inertial(times, poses, imu, fusion)
            return poses, gravity, bias, velocities, evidence
        except InertialAlignmentLimitError as limit:
            if not robust:
                raise
            trigger = dict(gravity_norm_m_s2=limit.gravity_norm, acc_bias_norm_m_s2=limit.bias_norm)
    else:
        trigger = dict(partner_training_support_gap_s=coverage_gap)
    try:
        poses, gravity, bias, velocities, evidence = fit_training_seed(times, poses, imu, fusion)
    except InertialSeedQualityError as error:
        raise PosterVioQualityError(f'{arm} poster_vio 鲁棒惯性初始化失败：{error}') from error
    evidence['recovery_trigger'] = trigger
    return poses, gravity, bias, velocities, evidence


def _build_hypothesis_groups(valid_indices: np.ndarray, parameters, *, minimum_seed_tags: int = 2) -> list[np.ndarray]:
    """Build full-board and capped tag-pair subsets for planar PnP hypothesis generation."""
    # Full board + distributed tag pairs, with deterministic cap. Single tags are
    # deliberately excluded: their planar PnP solution is not a reliable seed.
    groups = [valid_indices] if len(valid_indices) >= minimum_seed_tags else []
    if len(valid_indices) > minimum_seed_tags:
        groups += [np.array([valid_indices[i], valid_indices[j]]) for i in range(len(valid_indices))
                   for j in range(i + 1, len(valid_indices))]
    maximum = parameters.backends.poster_vio.initialization.maximum_hypotheses
    if len(groups) > maximum:
        chosen = np.unique(np.linspace(0, len(groups) - 1, maximum).astype(int))
        groups = [groups[i] for i in chosen]
    return groups


def _evaluate_hypothesis_groups(groups, local_points, local_pixels, rays, usable, model, parameters,
                                solve_candidates, reuse_rays, *, cull_limit: float, minimum_seed_tags: int = 2,
                                prefix_poses=None, prefix_lens=None) -> tuple[list[tuple], list, list[int]]:
    """对给定标签子集生成 IPPE 位姿，并用一次向量化 KB4 重投影筛选严格多数共识候选。"""
    raw_poses = list(prefix_poses) if prefix_poses else []
    raw_group_lens = list(prefix_lens) if prefix_lens else []
    for group in groups:
        if len(group) < minimum_seed_tags:
            continue
        try:
            # External four-argument solvers retain their existing contract.
            arguments = (local_points[group].reshape(-1, 3), local_pixels[group].reshape(-1, 2), model)
            group_candidates = (solve_candidates(*arguments, rays=rays[group].reshape(-1, 3))
                                if reuse_rays else solve_candidates(*arguments, parameters.shared.poster.acceptance.maximum_reprojection_rms_px))
        except ValueError:
            continue
        group_len = len(group)
        for _, pose in group_candidates:
            raw_poses.append(pose)
            raw_group_lens.append(group_len)
    if not raw_poses:
        return [], raw_poses, raw_group_lens

    # 将该帧全部假设位姿合并为一次向量化投影，避免逐假设重复调度 KB4 投影。
    pose_stack = np.stack(raw_poses, axis=0)
    n_cand = len(raw_poses)
    n_tags = len(local_points)
    camera_points = (np.einsum('mij,tcj->mtci', pose_stack[:, :3, :3], local_points)
                     + pose_stack[:, None, None, :3, 3])
    predicted = model.project(camera_points.reshape(-1, 3)).reshape(n_cand, n_tags, 4, 2)
    finite_cand = np.isfinite(predicted).all(axis=(1, 2, 3))
    if not np.any(finite_cand):
        return [], raw_poses, raw_group_lens

    with np.errstate(over='ignore', invalid='ignore'):
        errors, _ = whitened_tag_rms_px(predicted, local_pixels, model, parameters.shared.poster)
    inlier_masks = (usable[None] & np.isfinite(errors) & (errors <= cull_limit)
                    & (camera_points[:, :, :, 2] > 0).all(axis=2))
    inlier_counts = inlier_masks.sum(axis=1)
    candidates = []
    for ci in np.flatnonzero(finite_cand & (inlier_counts * 2 > n_tags)):
        inliers = inlier_masks[ci]
        count = int(inlier_counts[ci])
        local_rms = float(np.sqrt(np.mean(errors[ci, inliers] ** 2))) if count else float('inf')
        candidates.append((count, local_rms, raw_poses[ci], inliers, raw_group_lens[ci]))
    return candidates, raw_poses, raw_group_lens


def _select_frame_consensus(candidates, errors, max_rotation_step_deg,
                            local_points, local_pixels, model, parameters):
    """按 IMU 旋转连续性、多解歧义门限和内点重投影检查选出单帧唯一板位姿。"""
    viable = [i for i, error in enumerate(errors)
              if max_rotation_step_deg is None or error <= max_rotation_step_deg]
    empty_inliers = np.zeros(len(local_points), dtype=bool)
    if not viable:
        return None, empty_inliers, None, 'imu_discontinuity'
    # Prefer a candidate that is both a board majority and continuous with the
    # previous accepted pose/IMU prediction; lower pixel RMS alone must not
    # pick the opposite IPPE branch.
    viable.sort(key=lambda i: (-candidates[i][0], -candidates[i][4], errors[i], candidates[i][1]))
    ranked = [candidates[i] for i in viable]
    count, _, pose, inliers, _ = ranked[0]
    ambiguous = any(
        other[0] == count and other[1] <= ranked[0][1] + .1
        and (Rotation.from_matrix(pose[:3, :3].T @ other[2][:3, :3]).magnitude() > np.deg2rad(5)
             or np.linalg.norm(pose[:3, 3] - other[2][:3, 3]) > .05)
        for other in ranked[1:]
    )
    if ambiguous:
        return None, empty_inliers, None, 'ambiguous_board_pose'
    try:
        camera_points = local_points[inliers] @ pose[:3, :3].T + pose[:3, 3]
        predicted = model.project(camera_points.reshape(-1, 3)).reshape(-1, 4, 2)
        residual = predicted - local_pixels[inliers]
        rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=2))))
        _, whitened_rms = whitened_tag_rms_px(predicted, local_pixels[inliers], model, parameters.shared.poster)
        if not np.isfinite(whitened_rms) or whitened_rms > parameters.shared.poster.acceptance.maximum_reprojection_rms_px:
            raise ValueError('PnP 共识内点重投影误差超限')
    except ValueError:
        return None, empty_inliers, None, 'ambiguous_or_high_residual'
    return pose, inliers, rms, 'board_consensus_outlier'


def _validate_initialization_budget(keep, tag_indices, times, retained_times,
                                    rejection_counts, minimum_seed_tags, parameters) -> dict:
    """校验初始化保留量是否满足累计剔除预算、最少时刻、时间跨度与最大间隔门限。"""
    vio = parameters.backends.poster_vio
    minimum_frames = vio.minimum_training_observation_times
    decision = cull_decision(~keep, tag_indices, times[tag_indices], parameters.shared.poster, minimum_frames)
    failure_reasons = []
    if np.any(~keep) and not decision['allowed']:
        failure_reasons.append(f'观测剔除预算/覆盖={decision["reason"]}')
    if len(retained_times) < minimum_frames:
        failure_reasons.append(f'有效标签时刻不足({len(retained_times)}<{minimum_frames})')
    if len(retained_times) and np.ptp(retained_times) < vio.minimum_time_span_s:
        failure_reasons.append(f'时间跨度不足({np.ptp(retained_times):.3f}s<{vio.minimum_time_span_s:.3f}s)')
    if len(retained_times) > 1:
        max_gap = float(np.max(np.diff(retained_times)))
        if max_gap > vio.maximum_observation_gap_s:
            failure_reasons.append(
                f'最大海报观测缺口{max_gap:.3f}s>{vio.maximum_observation_gap_s:.3f}s')
    if rejection_counts.get('imu_discontinuity'):
        failure_reasons.append(f'PnP/IMU 连续性拒绝{rejection_counts["imu_discontinuity"]}个观测时刻')
    if failure_reasons:
        if weak_frames := rejection_counts.get('insufficient_tags'):
            failure_reasons.append(f'{weak_frames} 个观测时刻单帧标签不足（至少需要 {minimum_seed_tags} 个有效标签）')
        raise PosterInitializationQualityError('poster_vio 鲁棒初始化失败：' + '；'.join(failure_reasons))
    return decision


def robust_seed_poses(times, tag_indices, points, pixels, camera_from_imu, model, parameters,
                      *, imu=None, max_rotation_step_deg=None, solve_candidates=None):
    """Whole-tag board consensus with a single cumulative initialization budget.

    Hypotheses use fixed board coordinates, never a consensus of moving camera
    poses. Ambiguous/unsupported frames may be removed only within the same
    original-observation budget used by subsequent joint refinement.
    """
    reuse_rays = solve_candidates is None or isinstance(solve_candidates, FrameCandidateCache)
    solve_candidates = solve_candidates or solve_frame_candidates
    times, tag_indices, points, pixels = map(np.asarray, (times, tag_indices, points, pixels))
    keep = np.zeros(len(points), dtype=bool)
    seeds, seed_times, rms_values, removed = [], [], [], []
    minimum_seed_tags = 2
    rejection_counts = {}
    imu = None if imu is None else np.asarray(imu, dtype=float)
    if imu is not None and (imu.ndim != 2 or imu.shape[1] < 4 or not np.isfinite(imu).all()
                            or len(imu) < 2 or np.any(np.diff(imu[:, 0]) <= 0)):
        raise ValueError('poster_vio 初始化 IMU 时间轴无效')
    previous_pose = None
    previous_time = None
    discontinuity_times = []

    def continuity_errors(candidates, time):
        if imu is None or previous_pose is None:
            return np.zeros(len(candidates))
        if time <= previous_time:
            return np.full(len(candidates), np.inf)
        delta = integrate_gyro_rotation(imu[:, 0], imu[:, 1:4], np.zeros(3), previous_time, time)
        predicted = previous_pose[:3, :3] @ delta
        poses = np.linalg.inv(np.stack([row[2] for row in candidates])) @ camera_from_imu
        return np.degrees(Rotation.from_matrix(predicted.T @ poses[:, :3, :3]).magnitude())

    max_rotation_step_deg = None if max_rotation_step_deg is None else float(max_rotation_step_deg)
    cull_limit = cull_threshold(parameters.shared.poster)
    cos_fov_limit = float(np.cos(np.deg2rad(85)))
    # 预先按帧下标分组，避免每帧扫描整个 tag_indices 数组。
    frame_order = np.argsort(tag_indices, kind='mergesort')
    sorted_frames = tag_indices[frame_order]
    frame_starts = np.searchsorted(sorted_frames, np.arange(len(times)), side='left')
    frame_ends = np.searchsorted(sorted_frames, np.arange(len(times)), side='right')

    for frame, time in enumerate(times):
        indices = frame_order[frame_starts[frame]:frame_ends[frame]]
        local_points, local_pixels = points[indices], pixels[indices]
        rays = model.unproject(local_pixels.reshape(-1, 2)).reshape(-1, 4, 3)
        usable = np.isfinite(rays).all(axis=(1, 2)) & (rays[:, :, 2] > cos_fov_limit).all(axis=1)
        valid_indices = np.flatnonzero(usable)
        usable_count = len(valid_indices)
        reason = 'insufficient_tags' if usable_count < minimum_seed_tags else 'no_majority'
        pose = None
        if usable_count >= minimum_seed_tags and usable_count * 2 > len(local_points):
            # 先只用整板假设；若全部可用标签皆为内点且通过连续性/歧义/RMS 门限，直接跳过标签对枚举。
            candidates, prefix_poses, prefix_lens = _evaluate_hypothesis_groups(
                [valid_indices], local_points, local_pixels, rays, usable, model, parameters,
                solve_candidates, reuse_rays, cull_limit=cull_limit, minimum_seed_tags=minimum_seed_tags)
            if candidates:
                pose, inliers, rms, reason = _select_frame_consensus(
                    candidates, continuity_errors(candidates, float(time)), max_rotation_step_deg,
                    local_points, local_pixels, model, parameters)
            if (usable_count > minimum_seed_tags
                    and parameters.backends.poster_vio.initialization.maximum_hypotheses > 1
                    and (pose is None or int(np.count_nonzero(inliers)) < usable_count)):
                pair_groups = _build_hypothesis_groups(valid_indices, parameters, minimum_seed_tags=minimum_seed_tags)[1:]
                candidates, _, _ = _evaluate_hypothesis_groups(
                    pair_groups, local_points, local_pixels, rays, usable, model, parameters,
                    solve_candidates, reuse_rays, cull_limit=cull_limit, minimum_seed_tags=minimum_seed_tags,
                    prefix_poses=prefix_poses, prefix_lens=prefix_lens)
                if candidates:
                    pose, inliers, rms, reason = _select_frame_consensus(
                        candidates, continuity_errors(candidates, float(time)), max_rotation_step_deg,
                        local_points, local_pixels, model, parameters)
                else:
                    pose = None
                    reason = 'no_majority'
            if pose is not None:
                keep[indices[inliers]] = True
                seeds.append(np.linalg.inv(pose) @ camera_from_imu)
                seed_times.append(float(time))
                rms_values.append(rms)
                previous_pose = seeds[-1]
                previous_time = float(time)
        for local_index in np.flatnonzero(~keep[indices]):
            removed.append(dict(observation=int(indices[local_index]), time_s=float(time), reason=reason,
                                single_tag_candidate=bool(reason == 'insufficient_tags' and usable[local_index])))
        if reason == 'imu_discontinuity':
            discontinuity_times.append(float(time))
        elif reason != 'board_consensus_outlier':
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    retained_times = np.asarray(seed_times)
    # Reject a sustained PnP/IMU disagreement. A lone bad frame bracketed
    # closely by continuous poses can be dropped under the normal cull budget.
    brackets, counts = np.unique(np.searchsorted(retained_times, discontinuity_times), return_counts=True)
    resolved = sum(count == 1 and 0 < stop < len(retained_times)
                   and retained_times[stop] - retained_times[stop - 1] <= .5
                   for stop, count in zip(brackets, counts))
    rejection_counts['imu_discontinuity'] = len(discontinuity_times) - int(resolved)
    decision = _validate_initialization_budget(
        keep, tag_indices, times, retained_times, rejection_counts, minimum_seed_tags, parameters)
    return retained_times, np.asarray(seeds), np.asarray(rms_values), keep, dict(
        status='culled' if np.any(~keep) else 'clean',
        budget=decision, removed=removed, retained_observations=int(keep.sum()),
        isolated_imu_discontinuity_frames=int(resolved))


def _mount_seed_consensus(candidates, *, max_rotation_deg: float = 25., max_translation_m: float = .05):
    """Rank mount hypotheses by distinct exposures agreeing in SE(3) and average each cluster."""
    rows, matrices = zip(*candidates)
    matrices = np.stack(matrices)
    rotations, translations = matrices[:, :3, :3], matrices[:, :3, 3]
    # trace(R_i.T @ R_j) gives the geodesic rotation distance without a matrix log.
    rotation_cos = (np.einsum('aij,bij->ab', rotations, rotations) - 1.) / 2.
    distance = np.linalg.norm(translations[:, None] - translations[None, :], axis=-1)
    neighbors = (rotation_cos >= np.cos(np.deg2rad(max_rotation_deg))) & (distance <= max_translation_m)
    rows = np.asarray(rows)
    votes = np.array([len(np.unique(rows[near])) for near in neighbors], dtype=int)
    seeds = []
    chosen_indices = []
    for index in np.argsort(-votes, kind='stable'):
        if any(rotation_cos[index, prev] >= np.cos(np.deg2rad(5.))
               and distance[index, prev] <= .02 for prev in chosen_indices):
            continue
        chosen_indices.append(index)
        near = np.flatnonzero(neighbors[index])
        # Keep one best-matching candidate per exposure before averaging in SE(3).
        by_row = {}
        for item_idx in near:
            row_id = int(rows[item_idx])
            score = (1. - float(rotation_cos[index, item_idx])) + float(distance[index, item_idx])
            if row_id not in by_row or score < by_row[row_id][0]:
                by_row[row_id] = (score, item_idx)
        cluster_idx = np.array([entry[1] for entry in by_row.values()], dtype=int)
        averaged = np.eye(4, dtype=float)
        averaged[:3, :3] = Rotation.from_matrix(rotations[cluster_idx]).mean().as_matrix()
        averaged[:3, 3] = np.median(translations[cluster_idx], axis=0)
        seeds.append((averaged, int(votes[index]), np.array(sorted(by_row), dtype=int)))
        if len(seeds) == 3:
            break
    return seeds


def estimate_cross_tag_extrinsic(
        cross_observations, size_m: float, *, poster_parameters=None, maximum_rms_px: float = 5.,
        maximum_cull_fraction: float = .15, minimum_frames: int = 5,
        cross_sigma_px: float | None = None) -> tuple[np.ndarray, dict]:
    """Fit a single owner-IMU mount seed using cross sightings with two poster-anchored seed poses.

    Fixed pre-BA poster seed poses have centimetre-level jitter that amplifies at close gripper
    range. We therefore validate physical rigidity via SE(3) consensus clustering across viewpoints
    and refine with Huber-weighted KB4 reprojection under the cross-camera noise scale, leaving
    final millimetre-level convergence to the joint factor graph.
    """
    count = len(cross_observations)
    if count < minimum_frames:
        raise ValueError(f'跨手锚点观测时刻不足（仅有 {count} 个，要求 {minimum_frames} 个）')

    tag_points = base_tag_corners_m(float(size_m))
    twist = np.concatenate((-skew_batch(tag_points), np.broadcast_to(np.eye(3), (4, 3, 3))), axis=2)
    camera_from_owner = np.stack([ext @ np.linalg.inv(observer) @ owner
                                  for observer, owner, ext, _, _, _, _ in cross_observations])
    observed = np.stack([entry[4] for entry in cross_observations])
    base_sigma = float(poster_parameters.corners.sigma_px) if poster_parameters is not None else 1.0
    cross_scale = (1.0 if cross_sigma_px is None else float(cross_sigma_px) / max(base_sigma, 1e-12))
    candidates, camera_groups = [], {}
    scale = np.full((count, 4), 1.0 / max(cross_scale, 1e-12), dtype=float)
    for row, (_, _, _, model, pixels, _, _) in enumerate(cross_observations):
        camera_groups.setdefault(id(model), (model, []))[1].append(row)
        if poster_parameters is not None:
            scale[row] = (base_sigma / corner_sigma_px(pixels, model, poster_parameters)) / max(cross_scale, 1e-12)
        try:
            camera_tags = solve_frame_candidates(tag_points, pixels, model)
        except ValueError:
            continue
        owner_from_camera = np.linalg.inv(camera_from_owner[row])
        candidates.extend((row, owner_from_camera @ camera_tag) for _, camera_tag in camera_tags)
    if not candidates:
        raise ValueError('base tag 没有有效的跨手位姿 PnP 候选')
    camera_groups = [(model, np.asarray(rows)) for model, rows in camera_groups.values()]

    consensus_seeds = _mount_seed_consensus(candidates)
    required_votes = max(minimum_frames, int(np.ceil(0.5 * count)))
    best_votes = max((votes for _, votes, _ in consensus_seeds), default=0)
    if best_votes < required_votes:
        raise ValueError(f'base tag 跨手锚点位姿缺乏一致 SE(3) 共识：观测={count}，'
                         f'最大共识={best_votes}，要求={required_votes}')

    def project(mount, *, jacobian=False):
        camera_tags = camera_from_owner @ mount
        points = tag_points @ camera_tags[:, :3, :3].transpose(0, 2, 1) + camera_tags[:, None, :3, 3]
        valid = np.isfinite(points).all(axis=(1, 2)) & (points[..., 2] > 1e-3).all(axis=1)
        residuals = np.full_like(observed, 1e4)
        jac = np.zeros((count, 4, 2, 6)) if jacobian else None
        for model, rows in camera_groups:
            rows = rows[valid[rows]]
            if not len(rows):
                continue
            local_points = points[rows].reshape(-1, 3)
            prediction = model.project(local_points).reshape(-1, 4, 2)
            finite = np.isfinite(prediction).all(axis=(1, 2))
            valid[rows[~finite]] = False
            rows = rows[finite]
            residuals[rows] = prediction[finite] - observed[rows]
            if jacobian and len(rows):
                projection = model.project_jacobian(points[rows].reshape(-1, 3)).reshape(-1, 4, 2, 3)
                jac[rows] = projection @ camera_tags[rows, None, :3, :3] @ twist
        return residuals, valid, jac

    def refine(seed_matrix, keep):
        seed = gtsam.Pose3(seed_matrix)

        def fun(delta):
            residuals, _, _ = project(seed.retract(delta).matrix())
            return (residuals[keep] * scale[keep, :, None]).ravel()

        def jac(delta):
            _, _, derivatives = project(seed.retract(delta).matrix(), jacobian=True)
            local = derivatives[keep] * scale[keep, :, None, None]
            return local.reshape(-1, 6) @ gtsam.Pose3.ExpmapDerivative(delta)

        fit = least_squares(fun, np.zeros(6), jac=jac, loss='huber', f_scale=maximum_rms_px, max_nfev=100)
        return seed.retract(fit.x).matrix() if fit.success and np.isfinite(fit.x).all() else None

    seed_rms_limit = max(40.0, 8.0 * maximum_rms_px)
    maximum_removed = int(np.floor(count * maximum_cull_fraction + 1e-12))

    def measure(mount):
        residuals, valid, _ = project(mount)
        raw_squared = np.sum(residuals ** 2, axis=-1)
        whitened_squared = raw_squared * scale ** 2
        per_obs_whitened = np.sqrt(np.mean(whitened_squared, axis=1))
        return raw_squared, whitened_squared, valid, per_obs_whitened

    best, best_rank = None, None
    best_median_rms = float('inf')
    min_valid = max(minimum_frames, count - maximum_removed)
    for seed_matrix, votes, cluster_rows in consensus_seeds:
        if votes < required_votes:
            continue
        cluster_mask = np.zeros(count, dtype=bool)
        cluster_mask[cluster_rows] = True
        seed_raw_sq, seed_white_sq, seed_valid, seed_per_obs = measure(seed_matrix)
        seed_med = float(np.median(seed_per_obs[seed_valid])) if int(seed_valid.sum()) >= minimum_frames else float('inf')
        # Only run fixed-pose LM refinement when the consensus seed already projects
        # cleanly (e.g. tight poster seeds). With noisy pre-BA seeds, fixed-pose LM
        # would push T_imu_base_tag into empty space to absorb inter-arm seed error.
        mount = refine(seed_matrix, cluster_mask) if seed_med <= 2. * maximum_rms_px else None
        if mount is not None:
            rot_drift = Rotation.from_matrix(seed_matrix[:3, :3].T @ mount[:3, :3]).magnitude()
            trans_drift = float(np.linalg.norm(mount[:3, 3] - seed_matrix[:3, 3]))
            raw_squared, whitened_squared, valid, per_obs_whitened = measure(mount)
            refined_med = float(np.median(per_obs_whitened[valid])) if int(valid.sum()) >= min_valid else float('inf')
            if not (rot_drift <= np.deg2rad(15.0) and trans_drift <= 0.03
                    and int(valid.sum()) >= min_valid and refined_med <= seed_med + 1e-6):
                mount = seed_matrix
                raw_squared, whitened_squared, valid, per_obs_whitened = (
                    seed_raw_sq, seed_white_sq, seed_valid, seed_per_obs)
        else:
            mount = seed_matrix
            raw_squared, whitened_squared, valid, per_obs_whitened = (
                seed_raw_sq, seed_white_sq, seed_valid, seed_per_obs)
        if int(valid.sum()) < min_valid:
            continue
        median_rms = float(np.median(per_obs_whitened[valid]))
        best_median_rms = min(best_median_rms, median_rms)
        if not np.isfinite(median_rms) or median_rms > seed_rms_limit:
            continue
        inliers = valid & (per_obs_whitened <= max(2. * maximum_rms_px, 2. * median_rms))
        if int(inliers.sum()) < minimum_frames:
            inliers = valid
        rank = (-votes, median_rms)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best = mount, dict(
                status='fitted', prior_source='cross_observation_seed', observations=count,
                consensus_votes=votes, retained_observations=int(inliers.sum()),
                reprojection_rms_px=float(np.sqrt(np.mean(raw_squared[inliers]))),
                whitened_reprojection_rms_px=float(np.sqrt(np.mean(whitened_squared[inliers]))),
                median_whitened_rms_px=median_rms)
    if best is None:
        residual_detail = (f'，最佳候选等效 RMS 中位数={best_median_rms:.2f}px'
                           if np.isfinite(best_median_rms) else '')
        raise ValueError(f'base tag 跨手安装拟合未通过共识或种子重投影门限：观测={count}，'
                         f'最大共识={best_votes}，允许种子中位阈值={seed_rms_limit:.1f}px{residual_detail}')
    return best


class InertialAlignmentLimitError(PosterInitializationQualityError):
    """Finite estimates outside the configured gravity or accelerometer bias limits."""

    def __init__(self, gravity_norm, bias_norm):
        super().__init__('poster_vio 惯性初始化的重力或加速度零偏超限')
        self.gravity_norm = float(gravity_norm)
        self.bias_norm = float(bias_norm)


def align_inertial(times, poses, imu, parameters):
    """Estimate gravity and accelerometer bias in the arbitrary poster frame.

    Eliminate velocities between consecutive metric pose intervals.  The only
    regularizer is the configured accelerometer-bias prior; report and reject
    gravity or bias inconsistent with the existing inertial limits.
    """
    gyro_bias = fit_poster_gyro_bias(times, poses, imu, parameters)
    intervals = [preintegrate_samples(imu[:, 0], imu[:, 1:4], imu[:, 4:7],
                 start, end, gyro_bias, np.zeros(3)) for start, end in zip(times[:-1], times[1:])]
    matrices, vectors = [], []
    for index in range(len(intervals) - 1):
        delta_rotation, delta_velocity, delta_position, velocity_jac, position_jac, dt = intervals[index]
        _, _, next_position, _, next_jac, next_dt = intervals[index + 1]
        rotation, next_rotation = poses[index, :3, :3], poses[index + 1, :3, :3]
        mismatch = Rotation.from_matrix((rotation @ delta_rotation).T @ next_rotation).magnitude()
        if np.degrees(mismatch) > parameters.split_rotation_deg > 0:
            raise ValueError('poster_vio 海报 PnP 旋转与陀螺仪不一致')
        delta = ((poses[index + 2, :3, 3] - poses[index + 1, :3, 3]) / next_dt
                 - (poses[index + 1, :3, 3] - poses[index, :3, 3]) / dt)
        bias_jac = rotation @ velocity_jac + next_rotation @ next_jac / next_dt - rotation @ position_jac / dt
        scale = 2. / (dt + next_dt)
        matrices.append(np.column_stack((np.eye(3), bias_jac * scale)))
        vectors.append((delta - rotation @ delta_velocity - next_rotation @ next_position / next_dt
                        + rotation @ delta_position / dt) * scale)
    matrix, vector = np.concatenate(matrices), np.concatenate(vectors)
    prior = np.column_stack((np.zeros((3, 3)), np.eye(3) / parameters.acc_bias_prior_sigma))
    estimate = np.linalg.lstsq(np.vstack((matrix, prior)), np.r_[vector, np.zeros(3)], rcond=None)[0]
    gravity, acc_bias = estimate[:3], estimate[3:]
    magnitude = np.linalg.norm(gravity)
    if not np.isfinite(estimate).all():
        raise PosterInitializationQualityError('poster_vio 惯性初始化的重力或加速度零偏非有限')
    if (magnitude < 1. or abs(magnitude - parameters.gravity_m_s2) > parameters.gravity_tolerance_m_s2
            or np.linalg.norm(acc_bias) > parameters.maximum_acc_bias_m_s2):
        raise InertialAlignmentLimitError(magnitude, np.linalg.norm(acc_bias))
    gravity *= parameters.gravity_m_s2 / magnitude
    velocities = []
    for index, (_, delta_velocity, delta_position, _, position_jac, dt) in enumerate(intervals):
        rotation = poses[index, :3, :3]
        velocity = ((poses[index + 1, :3, 3] - poses[index, :3, 3]
                    - .5 * gravity * dt ** 2 - rotation @ (delta_position + position_jac @ acc_bias)) / dt)
        velocities.append(velocity)
    velocities.append(velocities[-1] + gravity * dt + rotation @ (delta_velocity + intervals[-1][3] @ acc_bias))
    return gravity, acc_bias, np.asarray(velocities), dict(
        gravity_m_s2=gravity.tolist(), initial_acc_bias_m_s2=acc_bias.tolist(),
        initial_gyro_bias_rad_s=gyro_bias.tolist(),
        fitted_gravity_norm_m_s2=float(magnitude),
        acceleration_fit_rms_m_s2=float(np.sqrt(np.mean((matrix @ estimate - vector) ** 2))))


def interpolate_seed(times, poses, node_times):
    """Interpolate/clamp only optimizer initial values, never final trajectories."""
    return resample_pose_series(times, poses, np.clip(node_times, times[0], times[-1]))


def single_tag_geometry(points, pixels, board_from_camera_rotation, model, maximum_rms_px):
    """Fit only translation to four bearings at the independently seeded orientation."""
    rays = model.unproject(pixels)
    projectors = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    rotated = points @ board_from_camera_rotation
    # For each measured ray, the perpendicular component of R*P + t vanishes.
    translation, _, rank, _ = np.linalg.lstsq(
        projectors.reshape(-1, 3), -(projectors @ rotated[:, :, None]).ravel(), rcond=None)
    in_camera = rotated + translation
    if rank < 3 or np.any(in_camera[:, 2] <= 0):
        return 'invalid_depth_or_rank'
    rms = np.sqrt(np.mean(np.sum((model.project(in_camera) - pixels)**2, axis=1)))
    return None if np.isfinite(rms) and rms <= maximum_rms_px else 'incompatible_corner_geometry'


def reject_single_tag_geometry(single_tag_mask, points, pixels, ids, raw_times, tag_seeds, ext, model,
                                parameters) -> list[dict]:
    """单标签因子候选按初值几何复核；不合格者从掩码中移除并返回原因（就地修改掩码）。"""
    rejected = []
    imu_from_rear_rotation = ext[:3, :3].T
    cull_limit = cull_threshold(parameters.shared.poster)
    for row in np.flatnonzero(single_tag_mask):
        reason = single_tag_geometry(points[row], pixels[row],
            tag_seeds[row, :3, :3] @ imu_from_rear_rotation, model, cull_limit)
        if reason:
            single_tag_mask[row] = False
            rejected.append(dict(tag_id=int(ids[row]), imu_time_s=float(raw_times[row]), reason=reason))
    return rejected


def _fit_tail_start(times, poses, velocities, imu, gravity, gyro_bias, acc_bias, parameters, fusion):
    """Smooth training PnP poses with IMU before extrapolating the last state."""
    import gtsam
    from gtsam.symbol_shorthand import B, V, X

    indices = select_keyframes(times, poses, parameters)
    anchors = poses[indices]
    graph, values = build_inertial_graph(times[indices], imu, Rotation.from_matrix(anchors[:, :3, :3]),
        anchors[:, :3, 3], velocities[indices], fusion, gravity_m_s2=gravity,
        initial_acc_bias=acc_bias, initial_gyro_bias=gyro_bias)
    map_pose = parameters.shared.visual.map_pose
    sigmas = np.repeat([np.deg2rad(map_pose.rotation_sigma_deg), map_pose.rear_position_sigma_m], 3)
    noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(map_pose.huber),
                                           gtsam.noiseModel.Diagonal.Sigmas(sigmas))
    for i, anchor in enumerate(anchors):
        graph.add(gtsam.PriorFactorPose3(X(i), gtsam.Pose3(anchor), noise))
    settings = gtsam.LevenbergMarquardtParams()
    settings.setMaxIterations(fusion.lm_iterations)
    fitted = gtsam.LevenbergMarquardtOptimizer(graph, values, settings).optimize()
    last = len(anchors) - 1
    bias = fitted.atConstantBias(B(last))
    error = graph.error(fitted)
    if (not np.isfinite(error) or error > graph.error(values) + 1e-5
            or np.linalg.norm(bias.accelerometer()) > fusion.maximum_acc_bias_m_s2):
        raise PosterInitializationQualityError('poster_vio 尾段惯性初值拟合失败')
    return fitted.atPose3(X(last)).matrix(), fitted.atVector(V(last)), bias.gyroscope(), bias.accelerometer()


def inertial_tail_seed(times, poses, velocities, node_times, imu, gravity, gyro_bias, acc_bias,
                       *, parameters, fusion):
    """Interpolate anchored states and propagate the trailing seed in the board frame."""
    seed = interpolate_seed(times, poses, node_times)
    speeds = np.column_stack([np.interp(node_times, times, component) for component in velocities.T])
    previous_time = times[-1]
    pose, velocity = poses[-1], velocities[-1]
    duration = float(node_times[-1] - previous_time)
    evidence = dict(duration_s=duration, method='endpoint_preintegration' if duration > 0 else 'interpolated')
    if duration > np.median(np.diff(times)):
        try:
            pose, velocity, gyro_bias, acc_bias = _fit_tail_start(
                times, poses, velocities, imu, gravity, gyro_bias, acc_bias, parameters, fusion)
        except (ValueError, RuntimeError) as error:
            # This auxiliary fit only initializes features. The joint graph still
            # has the original training pixels and IMU if the fit is unusable.
            evidence.update(method='clamped', reason=str(error))
            return seed, speeds, evidence
        evidence['method'] = 'smoothed_endpoint_preintegration'

    for index in np.flatnonzero(node_times > previous_time):
        time = node_times[index]
        rotation, dv, dp, _, _, dt = preintegrate_samples(
            imu[:, 0], imu[:, 1:4], imu[:, 4:7], previous_time, time, gyro_bias, acc_bias)
        orientation = pose[:3, :3]
        seed[index, :3, :3] = orientation @ rotation
        seed[index, :3, 3] = pose[:3, 3] + velocity * dt + 0.5 * gravity * dt**2 + orientation @ dp
        speeds[index] = velocity + gravity * dt + orientation @ dv
        pose, velocity, previous_time = seed[index], speeds[index], time
    return seed, speeds, evidence


def bridge_training_gaps(times, poses, velocities, node_times, seed, speeds, imu, gravity, gyro_bias, acc_bias, *,
                         match_endpoint_velocity: bool = True):
    """Fill interior nodes in long training gaps using IMU and endpoint states."""
    bridged = 0
    for i in np.flatnonzero(np.diff(times) >= INERTIAL_KEYFRAME_S):
        start, end = times[i : i + 2]
        # The graph rounds timestamps to nanoseconds; leave matching anchors alone.
        lo, hi = np.searchsorted(node_times, [start + 1e-9, end - 1e-9])
        if hi <= lo:
            continue
        targets = np.r_[node_times[lo:hi], end]
        rot, pos, vel = poses[i, :3, :3], poses[i, :3, 3], velocities[i]
        previous = start
        for j, t in enumerate(targets):
            dr, dv, dp, _, _, dt = preintegrate_samples(
                imu[:, 0], imu[:, 1:4], imu[:, 4:7], previous, t, gyro_bias, acc_bias
            )
            pos = pos + vel * dt + 0.5 * gravity * dt**2 + rot @ dp
            vel = vel + gravity * dt + rot @ dv
            rot = rot @ dr
            if j < hi - lo:
                seed[lo + j, :3, :3], seed[lo + j, :3, 3], speeds[lo + j] = rot, pos, vel
            previous = t
        duration = end - start
        fraction = (node_times[lo:hi] - start) / duration
        blend = fraction**2 * (3 - 2 * fraction)
        ep = poses[i + 1, :3, 3] - pos
        if match_endpoint_velocity:
            # Hermite endpoint correction keeps both position and velocity continuous.
            ev = velocities[i + 1] - vel
            seed[lo:hi, :3, 3] += np.outer(blend, ep) + np.outer(duration * fraction**2 * (fraction - 1), ev)
            speeds[lo:hi] += np.outer(6 * fraction * (1 - fraction) / duration, ep) + np.outer(
                fraction * (3 * fraction - 2), ev
            )
        else:
            # In normal align_inertial(), velocities[i] already solves the gap interval while
            # velocities[i+1] is a noisy 1-frame difference; apply constant-velocity position closure.
            seed[lo:hi, :3, 3] += np.outer(fraction, ep)
            speeds[lo:hi] += ep / duration
        correction = Rotation.from_matrix(poses[i + 1, :3, :3] @ rot.T).as_rotvec()
        seed[lo:hi, :3, :3] = Rotation.from_rotvec(np.outer(blend, correction)).as_matrix() @ seed[lo:hi, :3, :3]
        bridged += hi - lo
    return int(bridged)
