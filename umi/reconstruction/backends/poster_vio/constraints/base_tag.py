"""Rigid mount variables, synchronized cross-arm factors and auditable residuals.

The graph structure follows specialist compose.py (see NOTICE.md). KB4
Jacobians, exact asynchronous IMU nodes and cumulative rejection are local.
"""
from dataclasses import dataclass, field, replace

import gtsam
import numpy as np

from umi.core.geometry import resample_pose_series
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.backends.poster_vio.constraints.schema import VioKeySpace
from umi.reconstruction.backends.poster_vio.initialize import estimate_static_tag_extrinsic
from umi.reconstruction.backends.poster_vio.models import ArmSolveInput
from umi.reconstruction.backends.poster_vio.models import PosterVioProblem
from umi.reconstruction.backends.poster_vio.observations.selection import sample_tag_frames
from umi.reconstruction.estimation import poster_factors as factors
from umi.reconstruction.estimation.constraint_quality import residual_summary


_NODE_SNAP_TOLERANCE_S = 5e-4


def _nearest_node_index(times: np.ndarray, time_s: float, tolerance_s: float) -> int | None:
    if not len(times):
        return None
    pos = int(np.searchsorted(times, time_s))
    best_index = None
    best_dist = float('inf')
    for candidate in (pos - 1, pos):
        if 0 <= candidate < len(times):
            dist = abs(float(times[candidate]) - time_s)
            if dist <= tolerance_s + 1e-12 and dist < best_dist:
                best_dist = dist
                best_index = candidate
    return best_index


def matching_node(times, time, *, tolerance_s: float = _NODE_SNAP_TOLERANCE_S):
    index = _nearest_node_index(np.asarray(times, dtype=float), float(np.round(time, 9)), tolerance_s)
    if index is None:
        raise ValueError('base tag 观测缺少精确同步 IMU 节点')
    return index


def observation_times(request, observer, target, time):
    return np.round(time + request.clock_offsets_s[observer]
                    - request.clock_offsets_s[target], 9)


def active_owners(request, arms):
    """Only mounts seen by another hand within both native time spans are needed."""
    by_arm = {item.arm: item for item in arms}
    owners = set()
    for observer in arms:
        obs = observer.observation
        for target, time in zip(obs.base_tag_target_arms, obs.base_tag_times_s):
            if target == obs.arm:
                continue
            owner = by_arm[target]
            owner_time = observation_times(request, obs.arm, target, time)
            if (observer.times_s[0] <= time <= observer.times_s[-1]
                    and owner.times_s[0] <= owner_time <= owner.times_s[-1]):
                owners.add(target)
    return owners


def expand_nodes(request, arms):
    """Add exact cross-observation times to both chains before graph selection.

    Values are only initial guesses. Added states have real IMU factors and no
    fabricated visual evidence. Out-of-overlap cross observations stay in the
    request for explicit skipped diagnostics; they are never extrapolated.
    """
    if not any(len(obs.base_tag_times_s) for obs in request.observations):
        return tuple(arms)
    by_arm = {item.arm: item for item in arms}
    extra = {item.arm: [] for item in arms}
    for obs in request.observations:
        for target, time in zip(obs.base_tag_target_arms, obs.base_tag_times_s):
            observer = by_arm[obs.arm]
            if not observer.times_s[0] <= time <= observer.times_s[-1]:
                raise ValueError('base tag 观察时刻超出观察者时间范围')
            if target != obs.arm:
                owner_time = observation_times(request, obs.arm, target, time)
                owner = by_arm[target]
                if owner.times_s[0] <= owner_time <= owner.times_s[-1]:
                    extra[obs.arm].append(float(time))
                    extra[target].append(float(owner_time))
    result = []
    for item in arms:
        source_times = np.round(item.times_s, 9)
        if np.any(np.diff(source_times) <= 0):
            raise ValueError('base tag 原始状态时刻在纳秒舍入后不唯一')
        candidates = np.unique(np.round(extra[item.arm], 9))
        added = []
        for candidate in candidates:
            t = float(candidate)
            if _nearest_node_index(source_times, t, _NODE_SNAP_TOLERANCE_S) is not None:
                continue
            if added and abs(t - added[-1]) <= _NODE_SNAP_TOLERANCE_S + 1e-12:
                continue
            added.append(t)
        times = np.unique(np.r_[source_times, added]) if added else source_times
        base_indices = (np.unique([matching_node(times, t) for t in candidates]).astype(int)
                        if len(candidates) else np.empty(0, dtype=int))
        if np.array_equal(times, item.times_s) and np.array_equal(base_indices, item.base_tag_indices):
            result.append(item)
            continue
        seeds = resample_pose_series(source_times, item.seed_poses, times)
        velocities = (None if item.seed_velocities is None else np.column_stack([
            np.interp(times, source_times, item.seed_velocities[:, axis]) for axis in range(3)]))
        result.append(replace(item, times_s=times, seed_poses=seeds, seed_velocities=velocities,
            tag_indices=np.searchsorted(times, source_times[item.tag_indices]),
            observation=replace(item.observation, natural_tracks=tuple(
                dict(track, node_indices=np.searchsorted(times, source_times[track['node_indices']]))
                for track in item.natural_tracks)),
            base_tag_indices=base_indices))
    return tuple(result)


def add_graph(request, arms, graph, values, keys, camera_for):
    """Return mount keys and all used/skipped observations, preserving row IDs."""
    tag_keys, records = {}, []
    by_arm = {item.arm: item for item in arms}
    owners = active_owners(request, arms)
    for arm_index, item in enumerate(arms):
        if item.arm not in owners:
            continue
        if item.T_imu_base_tag is None:
            raise ValueError(f'{item.arm} base tag 有跨手观测但缺少经自身观测验证的安装初值')
        key = VioKeySpace.base_tag(arm_index)
        tag_keys[item.arm] = key
        base_tag_cfg = item.parameters.backends.poster_vio.base_tag
        factors.add_base_tag_prior(graph, values, key, item.T_imu_base_tag,
            rotation_sigma_rad=base_tag_cfg.prior_rotation_sigma_rad,
            translation_sigma_m=base_tag_cfg.prior_translation_sigma_m)
        owner_camera = camera_for(item, 'front')
        factors.add_base_tag_self_depth_barrier(
            graph, tag_key=key, T_cam_imu=owner_camera.T_cam_imu,
            size_m=request.base_tag_specs[item.arm]['size_m'])
    self_batches = {}
    for observer in arms:
        obs = observer.observation
        for row, (target, time, pixels) in enumerate(zip(
                obs.base_tag_target_arms, obs.base_tag_times_s, obs.base_tag_corners_px)):
            record = dict(observer=obs.arm, owner=target, observation=row, imu_time_s=float(time),
                          status='used', kind='self' if obs.arm == target else 'cross')
            records.append(record)
            if target == obs.arm and target not in owners:
                record.update(status='skipped', reason='no_cross_camera_observations')
                continue
            owner = by_arm[target]
            owner_time = observation_times(request, obs.arm, target, time)
            if not owner.times_s[0] <= owner_time <= owner.times_s[-1]:
                record.update(status='skipped', reason='outside_common_time_span')
                continue
            camera = camera_for(observer, 'front')
            spec = request.base_tag_specs[target]
            record.update(pixels=pixels, size_m=spec['size_m'], tag_key=tag_keys[target],
                          camera=camera, owner_imu_time_s=float(owner_time))
            params = dict(size_m=spec['size_m'], scene=observer.parameters.shared.poster)
            if target == obs.arm:
                self_batches.setdefault((obs.arm, target), (tag_keys[target], camera, params, []))[3].append(pixels)
            else:
                observer_node = matching_node(observer.times_s, time)
                owner_node = matching_node(owner.times_s, owner_time)
                record.update(observer_key=keys[obs.arm].pose(observer_node),
                              owner_key=keys[target].pose(owner_node))
                factors.add_cross_base_tag_factor(graph,
                    observer_key=record['observer_key'], owner_key=record['owner_key'],
                    tag_key=tag_keys[target], T_cam_imu=camera.T_cam_imu,
                    model=camera.model, pixels=pixels, parameters=params)
                factors.add_cross_base_tag_depth_barrier(graph,
                    observer_key=record['observer_key'], owner_key=record['owner_key'],
                    tag_key=tag_keys[target], T_cam_imu=camera.T_cam_imu, size_m=spec['size_m'])
    for tag_key, camera, params, pixels_list in self_batches.values():
        for start in range(0, len(pixels_list), 8):
            factors.add_base_tag_self_batch_factor(
                graph, tag_key=tag_key, T_cam_imu=camera.T_cam_imu, model=camera.model,
                pixels_batch=pixels_list[start:start + 8], parameters=params)
    return tag_keys, records


def evaluate(arms, tag_keys, records, optimized):
    """Per-arm measurements; only physical gates determine acceptance."""
    evidence = {item.arm: dict(self_errors=[], cross_errors=[], observations=[], corrections=None)
                for item in arms}
    rejected = False
    for item in arms:
        if item.arm not in tag_keys:
            continue
        pose = optimized.atPose3(tag_keys[item.arm])
        delta = gtsam.Pose3(item.T_imu_base_tag).between(pose)
        angle = float(np.degrees(np.linalg.norm(gtsam.Rot3.Logmap(delta.rotation()))))
        shift = float(np.linalg.norm(delta.translation()))
        base_tag_cfg = item.parameters.backends.poster_vio.base_tag
        failed = (not np.isfinite(pose.matrix()).all()
                  or angle > base_tag_cfg.maximum_rotation_correction_deg
                  or shift > base_tag_cfg.maximum_translation_correction_m)
        rejected |= failed
        evidence[item.arm]['corrections'] = dict(
            T_imu_base_tag_initial=item.T_imu_base_tag.tolist(),
            T_imu_base_tag_optimized=pose.matrix().tolist(), rotation_deg=angle, translation_m=shift,
            maximum_rotation_deg=base_tag_cfg.maximum_rotation_correction_deg,
            maximum_translation_m=base_tag_cfg.maximum_translation_correction_m,
            prior_rotation_sigma_rad=base_tag_cfg.prior_rotation_sigma_rad,
            prior_translation_sigma_m=base_tag_cfg.prior_translation_sigma_m,
            prior_source='self_observation_seed', independent_mount_measurement=False,
            status='rejected' if failed else 'within_limits')
    params_by_arm = {item.arm: item.parameters for item in arms}
    for record in records:
        public = {key: record[key] for key in ('observer', 'owner', 'observation', 'imu_time_s', 'kind', 'status')}
        result = evidence[record['observer']]
        if record['status'] != 'used':
            public['reason'] = record['reason']
            public['rms_px'] = None
            result['observations'].append(public)
            continue
        tag = optimized.atPose3(record['tag_key'])
        camera = record['camera']
        corners = factors.base_tag_corners_m(record['size_m'])
        camera_tag = camera.T_cam_imu @ tag.matrix()
        if record['kind'] == 'cross':
            camera_tag = (camera.T_cam_imu
                          @ np.linalg.inv(optimized.atPose3(record['observer_key']).matrix())
                          @ optimized.atPose3(record['owner_key']).matrix() @ tag.matrix())
        points = factors.transform_points(camera_tag, corners)
        pixels = camera.model.project(points)
        valid = (np.isfinite(points).all() and np.isfinite(pixels).all()
                 and np.all(points[:, 2] > 0))
        errors = np.linalg.norm(pixels - record['pixels'], axis=1) if valid else np.full(4, np.inf)
        rms = float(np.sqrt(np.mean(errors ** 2)))
        # Invalid geometry is a hard rejection, not a removable outlier.
        rejected |= not valid
        public.update(rms_px=rms if valid else None, geometry_valid=bool(valid),
                      owner_imu_time_s=record['owner_imu_time_s'])
        result['observations'].append(public)
        result[record['kind'] + '_errors'].extend(errors.tolist())
    for arm, result in evidence.items():
        threshold = params_by_arm[arm].shared.poster.acceptance.maximum_reprojection_rms_px
        for kind in ('self', 'cross'):
            errors = result.pop(kind + '_errors')
            metrics = residual_summary(errors)
            # Avoid NaN/Inf JSON even when the geometry gate rejected the run.
            if errors and not np.isfinite(errors).all():
                metrics = dict(count=len(errors), rms_px=None, geometry_valid=False)
            if not errors:
                metrics['status'] = 'unused'
            elif metrics.get('geometry_valid') is False or (
                    metrics['rms_px'] is not None and metrics['rms_px'] > threshold):
                metrics['status'] = 'rejected'
                rejected = True
            else:
                metrics['status'] = 'passed'
            result[kind] = metrics
    return evidence, bool(rejected)


@dataclass
class BaseTagRows:
    """一只手看到的（其他手）夹爪基座标签观测；单手或未声明时为空。"""

    target_arms: tuple[str, ...] = ()
    times: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    pixels: np.ndarray = field(default_factory=lambda: np.empty((0, 4, 2), dtype=float))
    frame_polygons: dict = field(default_factory=dict)


def _expand_polygon(corners: np.ndarray, *, scale_margin: float = 0.35, min_margin_px: float = 6.0) -> np.ndarray:
    """将标签四角点向外扩展以覆盖白边 quiet zone 与贴纸边缘，避免干扰光流特征跟踪。"""
    corners = np.asarray(corners, dtype=float)
    center = corners.mean(axis=0)
    offsets = corners - center
    norms = np.linalg.norm(offsets, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-6, norms, 1.0)
    extra = np.maximum(norms * scale_margin, min_margin_px)
    return center + offsets + (offsets / safe_norms) * extra


def observation_rows(detections, offset_ns, output_times, owners_by_tag_id, *,
                     maximum_dt_s: float = 0.0, minimum_self_frames: int = 0,
                     self_arm: str | None = None) -> BaseTagRows:
    """Select in-window base tags, decimate per target to keyframes, and keep expanded exclusion polygons."""
    if detections is None:
        return BaseTagRows()
    base_imu_times = detections.imu_times_s(offset_ns)
    valid = (detections.usable & (base_imu_times >= output_times[0])
             & (base_imu_times <= output_times[-1]))
    base_rows = np.flatnonzero(valid)
    base_corners = detections.corners_px
    frame_polygons = {}
    for row in base_rows:
        source_frame = int(detections.source_frame_indices[detections.sample_indices[row]])
        frame_polygons.setdefault(source_frame, []).append(_expand_polygon(base_corners[row]))
    target_arms = np.array([owners_by_tag_id[int(detections.tag_ids[row])] for row in base_rows], dtype=object)
    times = np.round(base_imu_times[base_rows], 9)
    if maximum_dt_s > 0 and len(base_rows):
        keep = np.zeros(len(base_rows), dtype=bool)
        for target in set(target_arms):
            group_indices = np.flatnonzero(target_arms == target)
            group_times = times[group_indices]
            selected = sample_tag_frames(group_times, maximum_dt_s)
            if target == self_arm and minimum_self_frames > 0:
                unique_times = np.unique(group_times)
                if len(unique_times) >= minimum_self_frames and len(np.unique(group_times[selected])) < minimum_self_frames:
                    picked = unique_times[np.unique(np.linspace(0, len(unique_times) - 1, minimum_self_frames).astype(int))]
                    selected = selected | np.isin(group_times, picked)
            keep[group_indices[selected]] = True
        base_rows = base_rows[keep]
        target_arms = target_arms[keep]
        times = times[keep]
    return BaseTagRows(
        target_arms=tuple(target_arms),
        times=times, ids=detections.tag_ids[base_rows],
        pixels=base_corners[base_rows], frame_polygons=frame_polygons)


class BaseTagMountError(PosterVioQualityError):
    def __init__(self, arm: str, reason: str, evidence: dict[str, dict | None]):
        self.arm = arm
        self.reason = reason
        self.evidence = evidence
        super().__init__(f'{arm} base tag 安装拟合失败：{reason}')


def _cross_observations_for_owner(problem: PosterVioProblem, solve_inputs, owner_item: ArmSolveInput,
                                  *, maximum_samples: int = 16) -> tuple:
    """收集共同时间范围内的跨手观测初值，用于打破自身单视角平面多解歧义。"""
    entries = []
    for obs_index, observer in enumerate(solve_inputs):
        if observer.arm == owner_item.arm or 'front' not in observer.natural_cameras:
            continue
        obs = problem.observations[obs_index]
        for target, time, pixels in zip(obs.base_tag_target_arms, obs.base_tag_times_s, obs.base_tag_corners_px):
            if target != owner_item.arm:
                continue
            owner_time = observation_times(problem, obs.arm, owner_item.arm, time)
            if (observer.times_s[0] <= time <= observer.times_s[-1]
                    and owner_item.times_s[0] <= owner_time <= owner_item.times_s[-1]):
                entries.append((observer, float(time), float(owner_time), pixels))
    if not entries:
        return ()
    if len(entries) > maximum_samples:
        chosen = np.unique(np.linspace(0, len(entries) - 1, maximum_samples).astype(int))
        entries = [entries[i] for i in chosen]
    by_observer = {}
    for observer, time, owner_time, pixels in entries:
        by_observer.setdefault(observer.arm, (observer, [], [], []))[1].append(time)
        by_observer[observer.arm][2].append(owner_time)
        by_observer[observer.arm][3].append(pixels)
    result = []
    for observer, obs_times, owner_times, obs_pixels in by_observer.values():
        front = observer.natural_cameras['front']
        obs_poses = resample_pose_series(observer.times_s, observer.seed_poses, np.asarray(obs_times))
        owner_poses = resample_pose_series(owner_item.times_s, owner_item.seed_poses, np.asarray(owner_times))
        for obs_pose, owner_pose, pixels in zip(obs_poses, owner_poses, obs_pixels):
            result.append((obs_pose, owner_pose, front.T_cam_imu, front.model, pixels))
    return tuple(result)


def fit_mounts(problem: PosterVioProblem, solve_inputs, *,
               minimum_frames: int) -> tuple[list[ArmSolveInput], dict[str, dict | None]]:
    """只为被另一只手看到的基座标签拟合安装外参。

    Discover cross-hand use before fitting any mount: self pixels alone do
    not constrain a trajectory with fixed camera calibration and TCP geometry.
    """
    solve_inputs = list(solve_inputs)
    owners = active_owners(problem, solve_inputs)
    evidence_by_arm = {}
    for index, item in enumerate(solve_inputs):
        if item.arm not in owners:
            evidence_by_arm[item.arm] = None
            continue
        observation = problem.observations[index]
        own_rows = np.array([target == item.arm for target in observation.base_tag_target_arms], dtype=bool)
        unique_self = int(len(np.unique(observation.base_tag_times_s[own_rows])))
        if unique_self < minimum_frames:
            reason = f'跨手约束需要足够的自身观测时刻（仅有 {unique_self} 个，要求 {minimum_frames} 个）'
            evidence_by_arm[item.arm] = dict(
                status='rejected', observations=int(np.count_nonzero(own_rows)),
                unique_frames=unique_self, reason=reason)
            raise BaseTagMountError(item.arm, reason, evidence_by_arm)
        front = item.natural_cameras['front']
        cross_obs = _cross_observations_for_owner(problem, solve_inputs, item)
        try:
            mount, evidence = estimate_static_tag_extrinsic(
                observation.base_tag_corners_px[own_rows], front.T_cam_imu, front.model,
                problem.base_tag_specs[item.arm]['size_m'],
                maximum_rms_px=item.parameters.shared.poster.acceptance.maximum_reprojection_rms_px,
                maximum_cull_fraction=item.parameters.shared.poster.culling.maximum_fraction,
                minimum_frames=minimum_frames, cross_observations=cross_obs)
        except ValueError as error:
            evidence_by_arm[item.arm] = dict(
                status='rejected', observations=int(np.count_nonzero(own_rows)),
                unique_frames=unique_self, reason=str(error))
            raise BaseTagMountError(item.arm, str(error), evidence_by_arm) from error
        solve_inputs[index] = replace(item, T_imu_base_tag=mount)
        evidence_by_arm[item.arm] = evidence
    return solve_inputs, evidence_by_arm
