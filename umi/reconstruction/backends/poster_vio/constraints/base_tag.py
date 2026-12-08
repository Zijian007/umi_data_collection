"""Poster VIO cross-arm base-tag node expansion, mount fitting, and factor graph binding."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from umi.core.geometry import resample_pose_series, validate_transform
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.backends.poster_vio.constraints.schema import VioKeySpace
from umi.reconstruction.backends.poster_vio.models import ArmSolveInput, PosterVioProblem, training_tags
from umi.reconstruction.estimation.base_tag import (
    NODE_SNAP_TOLERANCE_S,
    BaseTagRows,
    active_owners,
    add_cross_base_tag_graph,
    effective_cross_sigma_px,
    estimate_cross_tag_extrinsic,
    evaluate_cross_base_tag,
    matching_node,
    nearest_node_index,
    observation_rows,
    observation_times,
    select_best_tag_frames,
    vet_single_tag_observation,
)

__all__ = [
    'BaseTagMountError',
    'BaseTagRows',
    'NODE_SNAP_TOLERANCE_S',
    'active_owners',
    'add_graph',
    'effective_cross_sigma_px',
    'estimate_cross_tag_extrinsic',
    'evaluate',
    'expand_nodes',
    'fit_mounts',
    'matching_node',
    'observation_rows',
    'observation_times',
    'select_best_tag_frames',
    'vet_single_tag_observation',
]


def expand_nodes(request: PosterVioProblem, arms: tuple[ArmSolveInput, ...]) -> tuple[ArmSolveInput, ...]:
    """Add exact cross-observation times to both chains before graph selection."""
    if not any(len(obs.base_tag_times_s) for obs in request.observations):
        return tuple(arms)
    by_arm = {arm_input.arm: arm_input for arm_input in arms}
    extra: dict[str, list[float]] = {arm_input.arm: [] for arm_input in arms}
    for obs in request.observations:
        for target, time_s in zip(obs.base_tag_target_arms, obs.base_tag_times_s):
            observer = by_arm[obs.arm]
            if not observer.times_s[0] <= time_s <= observer.times_s[-1]:
                raise ValueError('base tag 观察时刻超出观察者时间范围')
            if target != obs.arm:
                owner_time = observation_times(request, obs.arm, target, time_s)
                owner = by_arm[target]
                if owner.times_s[0] <= owner_time <= owner.times_s[-1]:
                    extra[obs.arm].append(float(time_s))
                    extra[target].append(float(owner_time))
    result: list[ArmSolveInput] = []
    for arm_input in arms:
        source_times = np.round(arm_input.times_s, 9)
        if np.any(np.diff(source_times) <= 0):
            raise ValueError('base tag 原始状态时刻在纳秒舍入后不唯一')
        candidates = np.unique(np.round(extra[arm_input.arm], 9))
        added: list[float] = []
        for candidate in candidates:
            t_val = float(candidate)
            if nearest_node_index(source_times, t_val, NODE_SNAP_TOLERANCE_S) is not None:
                continue
            if added and abs(t_val - added[-1]) <= NODE_SNAP_TOLERANCE_S + 1e-12:
                continue
            added.append(t_val)
        times = np.unique(np.r_[source_times, added]) if added else source_times
        base_indices = (
            np.unique([matching_node(times, float(t)) for t in candidates]).astype(int)
            if len(candidates) else np.empty(0, dtype=int)
        )
        if np.array_equal(times, arm_input.times_s) and np.array_equal(base_indices, arm_input.base_tag_indices):
            result.append(arm_input)
            continue
        seeds = resample_pose_series(source_times, arm_input.seed_poses, times)
        velocities = (
            None if arm_input.seed_velocities is None else np.column_stack([
                np.interp(times, source_times, arm_input.seed_velocities[:, axis]) for axis in range(3)
            ])
        )
        result.append(replace(
            arm_input,
            times_s=times,
            seed_poses=seeds,
            seed_velocities=velocities,
            tag_indices=np.searchsorted(times, source_times[arm_input.tag_indices]),
            observation=replace(
                arm_input.observation,
                natural_tracks=tuple(
                    dict(track, node_indices=np.searchsorted(times, source_times[track['node_indices']]))
                    for track in arm_input.natural_tracks
                ),
            ),
            base_tag_indices=base_indices,
        ))
    return tuple(result)


def add_graph(request: PosterVioProblem, arms, graph, values, keys, camera_for):
    """Attach shared rigid mount variables, priors, and cross-arm KB4 factors for poster_vio."""
    return add_cross_base_tag_graph(
        request,
        arms,
        graph,
        values,
        keys,
        camera_for,
        tag_key_fn=VioKeySpace.base_tag,
    )


def evaluate(arms, tag_keys, records, optimized):
    """Evaluate cross-arm base-tag residuals and physical mount acceptance limits."""
    return evaluate_cross_base_tag(arms, tag_keys, records, optimized)


class BaseTagMountError(PosterVioQualityError):
    def __init__(self, arm: str, reason: str, evidence: dict[str, dict | None]):
        self.arm = arm
        self.reason = reason
        self.evidence = evidence
        super().__init__(f'{arm} base tag 安装拟合失败：{reason}')


def _train_anchor_times(arm_input: ArmSolveInput) -> np.ndarray:
    keep = training_tags(arm_input)
    if arm_input.tag_initialization_mask is not None:
        keep = keep & arm_input.tag_initialization_mask
    return np.unique(arm_input.times_s[arm_input.tag_indices[keep]])


def _cross_observations_for_owner(
    problem: PosterVioProblem,
    solve_inputs,
    owner_item: ArmSolveInput,
    *,
    maximum_samples: int,
    max_support_dt_s: float,
) -> tuple:
    """收集双方时间范围内、两端都有直接海报锚点的跨手观测。"""
    anchors = {arm_input.arm: _train_anchor_times(arm_input) for arm_input in solve_inputs}
    entries = []
    for obs_index, observer in enumerate(solve_inputs):
        if observer.arm == owner_item.arm or 'front' not in observer.natural_cameras:
            continue
        obs = problem.observations[obs_index]
        for target, time_s, pixels in zip(obs.base_tag_target_arms, obs.base_tag_times_s, obs.base_tag_corners_px):
            if target != owner_item.arm:
                continue
            owner_time = observation_times(problem, obs.arm, owner_item.arm, time_s)
            if (observer.times_s[0] <= time_s <= observer.times_s[-1]
                    and owner_item.times_s[0] <= owner_time <= owner_item.times_s[-1]):
                if (
                        nearest_node_index(anchors[obs.arm], time_s, max_support_dt_s) is None
                        or nearest_node_index(anchors[owner_item.arm], owner_time, max_support_dt_s) is None):
                    continue
                entries.append((observer, float(time_s), float(owner_time), pixels))
    by_time = {}
    for entry in entries:
        by_time.setdefault(entry[2], entry)
    entries = [by_time[time_val] for time_val in sorted(by_time)]
    if not entries:
        return ()
    if len(entries) > maximum_samples:
        chosen = np.unique(np.linspace(0, len(entries) - 1, maximum_samples).astype(int))
        entries = [entries[i] for i in chosen]
    by_observer = {}
    for observer, time_s, owner_time, pixels in entries:
        by_observer.setdefault(observer.arm, (observer, [], [], []))[1].append(time_s)
        by_observer[observer.arm][2].append(owner_time)
        by_observer[observer.arm][3].append(pixels)
    result = []
    for observer, obs_times, owner_times, obs_pixels in by_observer.values():
        front = observer.natural_cameras['front']
        obs_poses = resample_pose_series(observer.times_s, observer.seed_poses, np.asarray(obs_times))
        owner_poses = resample_pose_series(owner_item.times_s, owner_item.seed_poses, np.asarray(owner_times))
        for obs_pose, owner_pose, pixels, obs_time, owner_time in zip(
                obs_poses, owner_poses, obs_pixels, obs_times, owner_times):
            result.append((obs_pose, owner_pose, front.T_cam_imu, front.model, pixels, obs_time, owner_time))
    return tuple(result)


def fit_mounts(problem: PosterVioProblem, solve_inputs) -> tuple[list[ArmSolveInput], dict[str, dict | None]]:
    """为跨手可见的基座标签加载离线外参，或利用双端海报支撑拟合；无离线外参且在线拟合不可行时温和跳过该手跨手约束。"""
    solve_inputs = list(solve_inputs)
    owners = active_owners(problem, solve_inputs)
    evidence_by_arm: dict[str, dict | None] = {}
    skipped_owners: set[str] = set()
    for index, arm_input in enumerate(solve_inputs):
        if arm_input.arm not in owners:
            evidence_by_arm[arm_input.arm] = None
            continue
        spec = problem.base_tag_specs[arm_input.arm]
        if spec.get('T_camera_base_tag') is not None:
            front = arm_input.natural_cameras['front']
            T_camera_base_tag = validate_transform(np.asarray(spec['T_camera_base_tag'], dtype=float))
            T_imu_cam_front = validate_transform(np.linalg.inv(front.T_cam_imu))
            mount = validate_transform(T_imu_cam_front @ T_camera_base_tag)
            solve_inputs[index] = replace(arm_input, T_imu_base_tag=mount, base_tag_prior_source='kit_calibrated_extrinsic')
            evidence_by_arm[arm_input.arm] = dict(
                status='calibrated',
                prior_source='kit_calibrated_extrinsic',
                independent_mount_measurement=True,
                T_camera_base_tag=T_camera_base_tag.tolist(),
                T_imu_base_tag=mount.tolist(),
            )
            continue
        poster = arm_input.parameters.poster
        config = arm_input.parameters.base_tag
        size = problem.base_tag_specs[arm_input.arm]['size_m']
        fit_options = dict(
            poster_parameters=poster,
            maximum_rms_px=poster.acceptance.maximum_reprojection_rms_px,
            maximum_cull_fraction=poster.culling.maximum_fraction,
        )
        cross = _cross_observations_for_owner(
            problem,
            solve_inputs,
            arm_input,
            max_support_dt_s=config.anchor_support_max_dt_s,
            maximum_samples=max(48, config.minimum_cross_frames),
        )
        try:
            if len(cross) < config.minimum_cross_frames:
                raise ValueError(
                    f'双端海报支撑的跨手观测时刻仅有 {len(cross)} 个，要求 {config.minimum_cross_frames} 个')
            mount, evidence = estimate_cross_tag_extrinsic(
                cross,
                size,
                minimum_frames=config.minimum_cross_frames,
                cross_sigma_px=config.cross_reproj_sigma_px,
                **fit_options,
            )
            evidence.update(anchor_owner_imu_times_s=sorted(row[6] for row in cross))
        except ValueError as error:
            evidence_by_arm[arm_input.arm] = dict(
                status='skipped',
                anchored_cross_frames=len(cross),
                prior_source='cross_observation_seed',
                reason=str(error),
            )
            skipped_owners.add(arm_input.arm)
            continue
        solve_inputs[index] = replace(arm_input, T_imu_base_tag=mount, base_tag_prior_source='cross_observation_seed')
        evidence_by_arm[arm_input.arm] = evidence

    if skipped_owners:
        for index, arm_input in enumerate(solve_inputs):
            obs = arm_input.observation
            if not len(obs.base_tag_times_s):
                continue
            keep = np.array([target not in skipped_owners for target in obs.base_tag_target_arms], dtype=bool)
            if np.all(keep):
                continue
            filtered = replace(
                obs,
                base_tag_target_arms=tuple(t for t, flag in zip(obs.base_tag_target_arms, keep) if flag),
                base_tag_times_s=obs.base_tag_times_s[keep],
                base_tag_ids=obs.base_tag_ids[keep],
                base_tag_corners_px=obs.base_tag_corners_px[keep],
            )
            solve_inputs[index] = replace(arm_input, observation=filtered)
    return solve_inputs, evidence_by_arm
