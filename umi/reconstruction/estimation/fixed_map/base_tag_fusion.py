"""双臂固定场景地图（scene_map）跨手夹爪基座标签（base_tag）联合融合。

在保留各手已对齐场景系 ORB 地图位姿先验与 IMU 预积分链的基础上，将双手放入同一
GTSAM 因子图，在共同时间窗内出现跨手基座标签观测的精确异步时刻插入 IMU 节点并施加
KB4 四角点重投影耦合因子（复用 poster_vio 的刚性安装变量、径向/快门模糊权重与物理门控）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
from time import monotonic
from typing import Any

import gtsam
import numpy as np
from scipy.spatial.transform import Rotation

from umi.config.parameter_models import (
    FusionParameters,
    ReconstructionParameters,
    ZuptParameters,
)
from umi.core.geometry import resample_pose_series, validate_transform
from umi.infra.execution import daemon_map
from umi.perception.poster import detection
from umi.perception.poster.geometry import camera_model
from umi.perception.poster.quality import cull_threshold
from umi.reconstruction.backend_result import FusedTrajectory
from umi.reconstruction.backends.poster_vio.constraints import base_tag
from umi.reconstruction.backends.poster_vio.initialize import (
    estimate_cross_tag_extrinsic,
)
from umi.reconstruction.estimation.fixed_map import fusion
from umi.reconstruction.estimation.fixed_map.fusion import SceneFusionQualityError
from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations
from umi.reconstruction.estimation.inertial import InertialGraphKeys, build_inertial_graph


_NODE_SNAP_TOLERANCE_S = 5e-4


@dataclass(frozen=True)
class FixedMapArmContext:
    """单只手已完成场景定位与基线融合后的全部固定地图输入。"""

    arm: str
    baseline: FusedTrajectory
    times: np.ndarray
    imu: np.ndarray
    observations: dict[str, VisualObservations]
    T_cam_imu: dict[str, np.ndarray]
    front_measured: dict[str, Any]
    front_offset_ns: int


@dataclass(frozen=True)
class _CameraAdapter:
    T_cam_imu: np.ndarray
    model: Any


@dataclass(frozen=True)
class _ObservationAdapter:
    arm: str
    base_tag_target_arms: tuple[str, ...]
    base_tag_times_s: np.ndarray
    base_tag_ids: np.ndarray
    base_tag_corners_px: np.ndarray


@dataclass(frozen=True)
class _ArmGraphAdapter:
    arm: str
    context: FixedMapArmContext
    times_s: np.ndarray
    output_indices: np.ndarray
    imu: np.ndarray
    seed_poses: np.ndarray
    parameters: ReconstructionParameters
    observation: _ObservationAdapter
    front_camera: _CameraAdapter
    T_imu_base_tag: np.ndarray | None = None
    base_tag_prior_source: str = 'cross_observation_seed'


@dataclass(frozen=True)
class _RequestAdapter:
    arms: tuple[str, ...]
    base_tag_specs: dict[str, dict[str, Any]]
    clock_offsets_s: dict[str, float]


class _InsufficientOnlineMountSeed(Exception):
    def __init__(self, arm: str, detail: dict[str, Any]):
        self.arm = arm
        self.detail = detail
        super().__init__(detail.get('reason', f'{arm} base_tag 在线安装初值观测不足'))


def base_tag_specifications(recordings: dict[str, Any], arms: tuple[str, ...], *, enabled: bool) -> dict[str, dict]:
    specs: dict[str, dict] = {}
    if not enabled or len(arms) <= 1:
        return specs
    for arm in arms:
        spec = getattr(recordings[arm].camera, 'base_tag', None)
        if spec is not None:
            entry = dict(
                id=int(spec['id']),
                size_m=float(spec['size_mm']) / 1000.0,
                dictionary=spec.get('dictionary', 'DICT_4X4_100'),
            )
            if spec.get('T_camera_base_tag_matrix') is not None:
                entry['T_camera_base_tag'] = spec['T_camera_base_tag_matrix']
            specs[arm] = entry
    return specs


def detect_scene_base_tags(
    *,
    videos: dict[str, Path],
    arms: tuple[str, ...],
    base_tag_specs: dict[str, dict],
    cache_root: Path,
    frame_step: int,
    parameters: ReconstructionParameters,
    board_ids: tuple[int, ...] = (),
    console=None,
    recording_name: str = '',
    cache_audit=None,
) -> tuple[dict[int, str], dict[str, detection.TagObservations]]:
    owners_by_tag_id = {int(spec['id']): arm for arm, spec in base_tag_specs.items()}
    if len(owners_by_tag_id) != len(base_tag_specs):
        raise ValueError('双手 base tag ID 必须唯一')
    if board_ids and (set(owners_by_tag_id) & set(int(i) for i in board_ids)):
        raise ValueError('base tag ID 不能与环境海报 ID 冲突')
    if len(arms) <= 1 or not owners_by_tag_id:
        return owners_by_tag_id, {}

    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    workers = max(1, min(12, available // max(1, 2 * len(arms))))
    det_cfg = parameters.shared.poster.detection
    bt_settings = detection.DetectionSettings(
        border_bits=1,
        frame_step=frame_step,
        full_frame_every=1,
        ids=tuple(sorted(owners_by_tag_id)),
        lens='front',
        minimum_side_px=det_cfg.minimum_side_px,
        max_radius_half_px=det_cfg.max_radius_half_px,
        minimum_decision_margin=det_cfg.minimum_decision_margin,
        thin_border_fallback=True,
    )

    def run_arm(arm: str):
        arm_cache = cache_root / arm
        detection.cached(
            videos[arm],
            arm_cache,
            bt_settings,
            progress=console.write if console is not None else None,
            cache_audit=cache_audit,
            stage='base_tags',
            label='基座标签',
            workers=workers,
        )
        return arm, detection.load_observations(arm_cache / 'observations.npz')

    if all(detection.is_cached(videos[arm], cache_root / arm, bt_settings) for arm in arms):
        detected = dict(run_arm(arm) for arm in arms)
        if console is not None:
            console.write('场景融合基座标签检测（复用共享解码缓存）', recording=recording_name, step=(2, 3))
        return owners_by_tag_id, detected

    started = monotonic()
    if console is not None:
        console.write('场景融合基座标签检测（双手并行）', recording=recording_name, step=(2, 3))
    detected = dict(daemon_map(run_arm, arms))
    if console is not None:
        console.write(f'场景融合基座标签检测耗时 {monotonic() - started:.1f}s', recording=recording_name, step=(2, 3))
    return owners_by_tag_id, detected


def _remap_visual_observations(
    observations: dict[str, VisualObservations],
    source_times: np.ndarray,
    output_indices: np.ndarray,
    maximum_gap_s: float,
) -> dict[str, VisualObservations]:
    sampled = {
        lens: fusion.sample_observations(obs, source_times, maximum_gap_s)
        for lens, obs in observations.items()
    }
    return {
        lens: VisualObservations(
            obs.imu_times_s,
            obs.T_reference_camera,
            output_indices[obs.indices],
            obs.reference_frame,
        )
        for lens, obs in sampled.items()
    }


def _expand_arm_nodes(
    request: _RequestAdapter,
    adapters: list[_ArmGraphAdapter],
) -> list[_ArmGraphAdapter]:
    by_arm = {item.arm: item for item in adapters}
    extra: dict[str, list[float]] = {item.arm: [] for item in adapters}
    for item in adapters:
        obs = item.observation
        for target, t_s in zip(obs.base_tag_target_arms, obs.base_tag_times_s):
            if target == item.arm:
                continue
            owner = by_arm[target]
            owner_t = float(base_tag.observation_times(request, item.arm, target, t_s))
            if (item.times_s[0] <= t_s <= item.times_s[-1]
                    and owner.times_s[0] <= owner_t <= owner.times_s[-1]):
                extra[item.arm].append(float(t_s))
                extra[target].append(owner_t)

    expanded: list[_ArmGraphAdapter] = []
    for item in adapters:
        source_times = np.round(item.context.times, 9)
        candidates = np.unique(np.round(extra[item.arm], 9)) if extra[item.arm] else np.empty(0, dtype=float)
        added: list[float] = []
        for cand in candidates:
            t_val = float(cand)
            if base_tag._nearest_node_index(source_times, t_val, _NODE_SNAP_TOLERANCE_S) is not None:
                continue
            if added and abs(t_val - added[-1]) <= _NODE_SNAP_TOLERANCE_S + 1e-12:
                continue
            added.append(t_val)
        node_times = np.unique(np.r_[source_times, added]) if added else source_times
        output_indices = np.array(
            [base_tag.matching_node(node_times, float(t)) for t in source_times], dtype=int
        )
        seeds = (
            item.context.baseline.T_reference_imu
            if np.array_equal(node_times, source_times)
            else resample_pose_series(source_times, item.context.baseline.T_reference_imu, node_times)
        )
        expanded.append(replace(item, times_s=node_times, output_indices=output_indices, seed_poses=seeds))
    return expanded


def _collect_map_supported_cross_observations(
    request: _RequestAdapter,
    adapters: list[_ArmGraphAdapter],
    owner_item: _ArmGraphAdapter,
    *,
    max_support_dt_s: float | None,
    maximum_samples: int = 48,
) -> tuple:
    supported_times = {}
    for item in adapters:
        parts = [item.context.times[item.context.baseline.tracked]]
        for vis in item.context.observations.values():
            if len(vis.imu_times_s):
                parts.append(vis.imu_times_s)
        supported_times[item.arm] = np.unique(np.round(np.concatenate(parts), 9))
    entries = []
    for observer in adapters:
        if observer.arm == owner_item.arm:
            continue
        obs = observer.observation
        for target, time_s, pixels in zip(obs.base_tag_target_arms, obs.base_tag_times_s, obs.base_tag_corners_px):
            if target != owner_item.arm:
                continue
            owner_time = float(base_tag.observation_times(request, observer.arm, owner_item.arm, time_s))
            if not (observer.context.times[0] <= time_s <= observer.context.times[-1]
                    and owner_item.context.times[0] <= owner_time <= owner_item.context.times[-1]):
                continue
            if max_support_dt_s is not None:
                if (base_tag._nearest_node_index(supported_times[observer.arm], float(time_s), max_support_dt_s) is None
                        or base_tag._nearest_node_index(supported_times[owner_item.arm], owner_time, max_support_dt_s) is None):
                    continue
            entries.append((observer, float(time_s), owner_time, pixels))
    if not entries:
        return ()
    if max_support_dt_s is not None:
        by_owner_t = {}
        for entry in entries:
            by_owner_t.setdefault(entry[2], entry)
        entries = [by_owner_t[t] for t in sorted(by_owner_t)]
    if len(entries) > maximum_samples:
        chosen = np.unique(np.linspace(0, len(entries) - 1, maximum_samples).astype(int))
        entries = [entries[i] for i in chosen]
    result = []
    for observer, obs_t, own_t, pixels in entries:
        obs_pose = resample_pose_series(
            observer.context.times, observer.context.baseline.T_reference_imu, np.array([obs_t])
        )[0]
        own_pose = resample_pose_series(
            owner_item.context.times, owner_item.context.baseline.T_reference_imu, np.array([own_t])
        )[0]
        front = observer.front_camera
        result.append((obs_pose, own_pose, front.T_cam_imu, front.model, pixels, obs_t, own_t))
    return tuple(result)


def _prune_target_arm(adapters: list[_ArmGraphAdapter], dropped_arm: str) -> list[_ArmGraphAdapter]:
    pruned: list[_ArmGraphAdapter] = []
    for cand in adapters:
        obs = cand.observation
        keep = np.array([t != dropped_arm for t in obs.base_tag_target_arms], dtype=bool)
        if np.all(keep):
            pruned.append(cand)
            continue
        pruned.append(
            replace(
                cand,
                observation=_ObservationAdapter(
                    arm=obs.arm,
                    base_tag_target_arms=tuple(t for t, k in zip(obs.base_tag_target_arms, keep) if k),
                    base_tag_times_s=obs.base_tag_times_s[keep],
                    base_tag_ids=obs.base_tag_ids[keep],
                    base_tag_corners_px=obs.base_tag_corners_px[keep],
                ),
            )
        )
    return pruned


def _fit_scene_mounts(
    request: _RequestAdapter,
    adapters: list[_ArmGraphAdapter],
) -> tuple[list[_ArmGraphAdapter], dict[str, dict | None]]:
    owners = base_tag.active_owners(request, adapters)
    updated = list(adapters)
    mount_evidence: dict[str, dict | None] = {}
    skipped_arms: list[tuple[str, dict[str, Any]]] = []
    for index, item in enumerate(updated):
        if item.arm not in owners:
            mount_evidence[item.arm] = None
            continue
        spec = request.base_tag_specs[item.arm]
        front = item.front_camera
        if spec.get('T_camera_base_tag') is not None:
            T_camera_base_tag = validate_transform(np.asarray(spec['T_camera_base_tag'], dtype=float))
            T_imu_cam_front = validate_transform(np.linalg.inv(front.T_cam_imu))
            mount = validate_transform(T_imu_cam_front @ T_camera_base_tag)
            updated[index] = replace(item, T_imu_base_tag=mount, base_tag_prior_source='kit_calibrated_extrinsic')
            mount_evidence[item.arm] = dict(
                status='calibrated',
                prior_source='kit_calibrated_extrinsic',
                independent_mount_measurement=True,
                T_camera_base_tag=T_camera_base_tag.tolist(),
                T_imu_base_tag=mount.tolist(),
            )
            continue

        poster_cfg = item.parameters.shared.poster
        bt_cfg = item.parameters.backends.poster_vio.base_tag
        size_m = float(spec['size_m'])
        fit_options = dict(
            poster_parameters=poster_cfg,
            maximum_rms_px=poster_cfg.acceptance.maximum_reprojection_rms_px,
            maximum_cull_fraction=poster_cfg.culling.maximum_fraction,
        )
        cross_anchored = _collect_map_supported_cross_observations(
            request,
            updated,
            item,
            max_support_dt_s=bt_cfg.anchor_support_max_dt_s,
            maximum_samples=max(48, bt_cfg.minimum_cross_frames),
        )
        if len(cross_anchored) < bt_cfg.minimum_cross_frames:
            skip_detail = dict(
                status='skipped_insufficient_mount_seed',
                arm=item.arm,
                anchored_cross_frames=len(cross_anchored),
                minimum_cross_frames=bt_cfg.minimum_cross_frames,
                reason=(
                    f'{item.arm} 未配置离线标定 base_tag 外参，地图支撑跨手观测时刻仅有 '
                    f'{len(cross_anchored)} 个，要求 {bt_cfg.minimum_cross_frames} 个'
                ),
            )
            mount_evidence[item.arm] = skip_detail
            skipped_arms.append((item.arm, skip_detail))
            continue
        try:
            mount, evidence = estimate_cross_tag_extrinsic(
                cross_anchored,
                size_m,
                minimum_frames=bt_cfg.minimum_cross_frames,
                cross_sigma_px=bt_cfg.cross_reproj_sigma_px,
                **fit_options,
            )
        except ValueError as err:
            skip_detail = dict(
                status='skipped_insufficient_mount_seed',
                arm=item.arm,
                anchored_cross_frames=len(cross_anchored),
                reason=str(err),
            )
            mount_evidence[item.arm] = skip_detail
            skipped_arms.append((item.arm, skip_detail))
            continue
        updated[index] = replace(item, T_imu_base_tag=mount, base_tag_prior_source='cross_observation_seed')
        mount_evidence[item.arm] = evidence
    for dropped_arm, _ in skipped_arms:
        updated = _prune_target_arm(updated, dropped_arm)
    if skipped_arms and not base_tag.active_owners(request, updated):
        first_arm, first_detail = skipped_arms[0]
        raise _InsufficientOnlineMountSeed(first_arm, first_detail)
    return updated, mount_evidence


def _solve_joint_scene_graph(
    request: _RequestAdapter,
    adapters: list[_ArmGraphAdapter],
    fusion_parameters: FusionParameters,
    zupt_parameters: ZuptParameters,
):
    expanded = _expand_arm_nodes(request, adapters)
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    keys_by_arm: dict[str, InertialGraphKeys] = {}
    remapped_by_arm: dict[str, dict[str, VisualObservations]] = {}
    zero_nodes_by_arm: dict[str, int] = {}

    for arm_index, item in enumerate(expanded):
        ctx = item.context
        keys = InertialGraphKeys(arm_index * 1_000_000)
        keys_by_arm[item.arm] = keys
        rotations = Rotation.from_matrix(item.seed_poses[:, :3, :3])
        positions = item.seed_poses[:, :3, 3]
        velocities = np.gradient(positions, item.times_s, axis=0)
        arm_graph, arm_values = build_inertial_graph(
            item.times_s,
            ctx.imu,
            rotations,
            positions,
            velocities,
            fusion_parameters,
            pose_key_fn=keys.pose,
            velocity_key_fn=keys.velocity,
            bias_key_fn=keys.bias,
        )
        graph.push_back(arm_graph)
        values.insert(arm_values)
        max_gap_s = item.parameters.backends.scene_map.mapping.alignment.maximum_gap_s
        remapped = _remap_visual_observations(
            ctx.observations, np.round(ctx.times, 9), item.output_indices, max_gap_s
        )
        remapped_by_arm[item.arm] = remapped
        fusion.add_map_pose_priors(graph, remapped, ctx.T_cam_imu, item.parameters, pose_key_fn=keys.pose)
        zero_nodes_by_arm[item.arm] = fusion.add_zero_velocity(
            graph, item.times_s, ctx.imu, zupt_parameters, velocity_key_fn=keys.velocity
        )

    tag_keys, records = base_tag.add_graph(
        request,
        expanded,
        graph,
        values,
        keys_by_arm,
        lambda obs_item, _lens: obs_item.front_camera,
    )
    solver = gtsam.LevenbergMarquardtParams()
    solver.setMaxIterations(fusion_parameters.lm_iterations)
    initial_error = float(graph.error(values))
    if not np.isfinite(initial_error):
        raise SceneFusionQualityError('场景地图跨手 base_tag 初始图残差非有限')
    optimized = gtsam.LevenbergMarquardtOptimizer(graph, values, solver).optimize()
    final_error = float(graph.error(optimized))
    base_evidence, base_rejected = base_tag.evaluate(expanded, tag_keys, records, optimized)
    return dict(
        expanded=expanded,
        keys_by_arm=keys_by_arm,
        remapped_by_arm=remapped_by_arm,
        zero_nodes_by_arm=zero_nodes_by_arm,
        optimized=optimized,
        initial_error=initial_error,
        final_error=final_error,
        base_evidence=base_evidence,
        base_rejected=base_rejected,
    )


def _propose_single_round_cull(
    adapters: list[_ArmGraphAdapter],
    base_evidence: dict[str, dict],
) -> tuple[list[_ArmGraphAdapter], dict[str, list[dict]]] | None:
    """Allow one bounded outlier-removal pass on base_tag sightings within culling.maximum_fraction."""
    updated: list[_ArmGraphAdapter] = []
    removed_by_arm: dict[str, list[dict]] = {}
    any_removed = False
    for item in adapters:
        poster_cfg = item.parameters.shared.poster
        bt_cfg = item.parameters.backends.poster_vio.base_tag
        limit = cull_threshold(poster_cfg)
        obs = item.observation
        n = len(obs.base_tag_times_s)
        keep = np.ones(n, dtype=bool)
        eligible = np.ones(n, dtype=bool)
        arm_removed: list[dict] = []
        for rec in base_evidence[item.arm]['observations']:
            row = int(rec['observation'])
            if rec['status'] == 'skipped':
                eligible[row] = False
                continue
            err = rec.get('whitened_rms_px', rec.get('rms_px'))
            if rec['status'] == 'used' and err is not None and float(err) > limit:
                keep[row] = False
                arm_removed.append(dict(
                    observation=row,
                    target=obs.base_tag_target_arms[row],
                    time_s=float(obs.base_tag_times_s[row]),
                    whitened_rms_px=float(err),
                ))
        if not arm_removed:
            updated.append(item)
            continue
        for target in set(obs.base_tag_target_arms):
            t_mask = np.array([owner == target for owner in obs.base_tag_target_arms], dtype=bool)
            elig_total = int(np.count_nonzero(t_mask & eligible))
            rem_count = int(np.count_nonzero(t_mask & eligible & ~keep))
            max_rem = int(np.floor(elig_total * poster_cfg.culling.maximum_fraction + 1e-12))
            if rem_count > max_rem:
                return None
            if rem_count > 0:
                rem_unique = len(np.unique(obs.base_tag_times_s[t_mask & eligible & keep]))
                if rem_unique < bt_cfg.minimum_cross_frames:
                    return None
        any_removed = True
        removed_by_arm[item.arm] = arm_removed
        new_obs = _ObservationAdapter(
            arm=obs.arm,
            base_tag_target_arms=tuple(t for t, k in zip(obs.base_tag_target_arms, keep) if k),
            base_tag_times_s=obs.base_tag_times_s[keep],
            base_tag_ids=obs.base_tag_ids[keep],
            base_tag_corners_px=obs.base_tag_corners_px[keep],
        )
        updated.append(replace(item, observation=new_obs))
    return (updated, removed_by_arm) if any_removed else None


def fuse_bimanual_with_base_tags(
    contexts: dict[str, FixedMapArmContext],
    *,
    raw_detections: dict[str, detection.TagObservations | None],
    base_tag_specs: dict[str, dict[str, Any]],
    offsets_s: dict[str, float],
    parameters: ReconstructionParameters,
) -> dict[str, FusedTrajectory]:
    """Run joint fixed-map + cross-hand base_tag fusion when active cross sightings exist."""
    arms = tuple(contexts)
    if len(arms) <= 1 or not base_tag_specs:
        return {arm: contexts[arm].baseline for arm in arms}

    owners_by_tag_id = {int(spec['id']): arm for arm, spec in base_tag_specs.items()}
    tag_sizes_m = {arm: float(spec['size_m']) for arm, spec in base_tag_specs.items()}
    det_cfg = parameters.shared.poster.detection
    bt_cfg = parameters.backends.poster_vio.base_tag
    kf_dt_s = parameters.backends.poster_vio.keyframes.maximum_dt_s
    clock_offsets = {
        arm: float(offsets_s.get(arm, 0.0)) - contexts[arm].front_offset_ns * 1e-9
        for arm in arms
    }
    request = _RequestAdapter(arms=arms, base_tag_specs=base_tag_specs, clock_offsets_s=clock_offsets)

    adapters: list[_ArmGraphAdapter] = []
    for arm in arms:
        ctx = contexts[arm]
        front_model = camera_model(ctx.front_measured)
        rows = base_tag.observation_rows(
            raw_detections.get(arm),
            ctx.front_offset_ns,
            ctx.times,
            owners_by_tag_id,
            maximum_dt_s=kf_dt_s,
            cross_maximum_dt_s=bt_cfg.cross_maximum_dt_s,
            minimum_cross_frames=bt_cfg.minimum_cross_frames,
            observer_arm=arm,
            model=front_model,
            max_radius_px=det_cfg.max_radius_half_px,
            minimum_side_px=det_cfg.minimum_side_px,
            tag_sizes_m=tag_sizes_m,
            maximum_single_tag_rms_px=bt_cfg.maximum_single_tag_rms_px,
            cross_maximum_grazing_deg=bt_cfg.cross_maximum_grazing_deg,
        )
        obs_adapter = _ObservationAdapter(
            arm=arm,
            base_tag_target_arms=rows.target_arms,
            base_tag_times_s=rows.times,
            base_tag_ids=rows.ids,
            base_tag_corners_px=rows.pixels,
        )
        adapters.append(
            _ArmGraphAdapter(
                arm=arm,
                context=ctx,
                times_s=np.round(ctx.times, 9),
                output_indices=np.arange(len(ctx.times), dtype=int),
                imu=ctx.imu,
                seed_poses=ctx.baseline.T_reference_imu,
                parameters=parameters,
                observation=obs_adapter,
                front_camera=_CameraAdapter(ctx.T_cam_imu['front'], front_model),
            )
        )

    owners = base_tag.active_owners(request, adapters)
    if not owners:
        return {
            arm: replace(
                contexts[arm].baseline,
                evidence=dict(
                    contexts[arm].baseline.evidence,
                    base_tag=dict(status='unused', reason='no_cross_camera_observations'),
                ),
            )
            for arm in arms
        }

    try:
        adapters, mount_seed_evidence = _fit_scene_mounts(request, adapters)
    except _InsufficientOnlineMountSeed as skip_err:
        return {
            arm: replace(
                contexts[arm].baseline,
                evidence=dict(contexts[arm].baseline.evidence, base_tag=skip_err.detail),
            )
            for arm in arms
        }

    solved = _solve_joint_scene_graph(
        request, adapters, parameters.fusion, parameters.shared.zupt
    )
    culled_records: dict[str, list[dict]] = {}
    cull_plan = _propose_single_round_cull(adapters, solved['base_evidence'])
    if cull_plan is not None:
        culled_adapters, plan_records = cull_plan
        if base_tag.active_owners(request, culled_adapters):
            solved = _solve_joint_scene_graph(
                request, culled_adapters, parameters.fusion, parameters.shared.zupt
            )
            culled_records = plan_records

    if (solved['base_rejected']
            or not np.isfinite(solved['final_error'])
            or solved['final_error'] > solved['initial_error'] + 1e-5):
        raise SceneFusionQualityError('场景地图双臂跨手 base_tag 联合优化未通过物理修正或重投影门限')

    optimized = solved['optimized']
    out: dict[str, FusedTrajectory] = {}
    for item in solved['expanded']:
        arm = item.arm
        ctx = item.context
        keys = solved['keys_by_arm'][arm]
        full_poses = np.array([optimized.atPose3(keys.pose(i)).matrix() for i in range(len(item.times_s))])
        if not np.isfinite(full_poses).all():
            raise SceneFusionQualityError(f'{arm} 场景地图跨手 base_tag 优化位姿非有限')
        map_rms = fusion.measure_map_consistency(
            full_poses, solved['remapped_by_arm'][arm], ctx.T_cam_imu, parameters
        )
        arm_poses = full_poses[item.output_indices]
        bt_ev = dict(
            solved['base_evidence'][arm],
            status='fused',
            mount_seed=mount_seed_evidence.get(arm),
            culled_observations=culled_records.get(arm, []),
            added_sync_nodes=int(len(item.times_s) - len(ctx.times)),
        )
        updated_evidence = dict(
            ctx.baseline.evidence,
            visual_consistency_rms_m=map_rms,
            initial_error=solved['initial_error'],
            final_error=solved['final_error'],
            zero_velocity_nodes=solved['zero_nodes_by_arm'][arm],
            base_tag=bt_ev,
        )
        out[arm] = replace(ctx.baseline, T_reference_imu=arm_poses, evidence=updated_evidence)
    return out
