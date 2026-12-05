"""Rigid mount variables, synchronized cross-arm factors and auditable residuals.

The graph structure follows specialist compose.py (see NOTICE.md). KB4
Jacobians, exact asynchronous IMU nodes and cumulative rejection are local.
"""
from dataclasses import dataclass, field, replace

import gtsam
import numpy as np

from umi.core.geometry import resample_pose_series, validate_transform
from umi.perception.poster.pnp import solve_frame_candidates
from umi.perception.poster.quality import whitened_corner_errors_px
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.backends.poster_vio.constraints.schema import VioKeySpace
from umi.reconstruction.backends.poster_vio.initialize import estimate_cross_tag_extrinsic
from umi.reconstruction.backends.poster_vio.models import ArmSolveInput, PosterVioProblem, training_tags
from umi.reconstruction.backends.poster_vio.observations.selection import forward_fov_mask, sample_tag_frames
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


def _imu_gyro_norm_at(imu: np.ndarray | None, time_s: float, *, half_window_s: float = 0.015) -> float:
    """Return mean gyroscope magnitude (rad/s) around ``time_s`` for motion-blur noise scaling."""
    if imu is None or len(imu) == 0:
        return 0.0
    times = imu[:, 0]
    left = int(np.searchsorted(times, time_s - half_window_s, side='left'))
    right = int(np.searchsorted(times, time_s + half_window_s, side='right'))
    if right > left:
        return float(np.mean(np.linalg.norm(imu[left:right, 1:4], axis=1)))
    nearest = int(np.clip(np.searchsorted(times, time_s), 0, len(times) - 1))
    return float(np.linalg.norm(imu[nearest, 1:4]))


def effective_cross_sigma_px(observer_item, owner_item, obs_time_s: float, owner_time_s: float) -> float:
    """Cross-hand corner noise σ (px): base depth-of-field σ plus angular-velocity shutter blur."""
    cfg = observer_item.parameters.backends.poster_vio.base_tag
    base_sigma = float(cfg.cross_reproj_sigma_px)
    gyro_gain = float(getattr(cfg, 'cross_gyro_sigma_px_per_rad_s', 0.0))
    if gyro_gain <= 0.0:
        return base_sigma
    omega_sum = (
        _imu_gyro_norm_at(getattr(observer_item, 'imu', None), float(obs_time_s))
        + _imu_gyro_norm_at(getattr(owner_item, 'imu', None), float(owner_time_s))
    )
    return float(np.hypot(base_sigma, gyro_gain * omega_sum))


def _mount_prior_and_limits(item):
    config = item.parameters.backends.poster_vio.base_tag
    if item.base_tag_prior_source == 'kit_calibrated_extrinsic':
        return (config.calibrated_prior_rotation_sigma_rad, config.calibrated_prior_translation_sigma_m,
                config.calibrated_maximum_rotation_correction_deg, config.calibrated_maximum_translation_correction_m)
    return (config.cross_prior_rotation_sigma_rad, config.cross_prior_translation_sigma_m,
            config.cross_maximum_rotation_correction_deg, config.cross_maximum_translation_correction_m)


def add_graph(request, arms, graph, values, keys, camera_for):
    """Return mount keys and all used/skipped observations, preserving row IDs."""
    tag_keys, records = {}, []
    by_arm = {item.arm: item for item in arms}
    owners = active_owners(request, arms)
    for arm_index, item in enumerate(arms):
        if item.arm not in owners:
            continue
        if item.T_imu_base_tag is None:
            raise ValueError(f'{item.arm} base tag 有跨手观测但缺少经过验证的安装初值')
        key = VioKeySpace.base_tag(arm_index)
        tag_keys[item.arm] = key
        rotation_sigma, translation_sigma, _, _ = _mount_prior_and_limits(item)
        factors.add_base_tag_prior(graph, values, key, item.T_imu_base_tag,
            rotation_sigma_rad=rotation_sigma, translation_sigma_m=translation_sigma)
    for observer in arms:
        obs = observer.observation
        for row, (target, time, pixels) in enumerate(zip(
                obs.base_tag_target_arms, obs.base_tag_times_s, obs.base_tag_corners_px)):
            record = dict(observer=obs.arm, owner=target, observation=row, imu_time_s=float(time),
                          status='used', kind='self' if obs.arm == target else 'cross')
            records.append(record)
            if target == obs.arm:
                record.update(status='skipped', reason='self_observation_disabled')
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
            base_sigma = float(observer.parameters.shared.poster.corners.sigma_px)
            cross_sigma = effective_cross_sigma_px(observer, owner, float(time), float(owner_time))
            params['sigma_scale'] = cross_sigma / max(base_sigma, 1e-12)
            observer_node = matching_node(observer.times_s, time)
            owner_node = matching_node(owner.times_s, owner_time)
            record.update(observer_key=keys[obs.arm].pose(observer_node),
                          owner_key=keys[target].pose(owner_node),
                          effective_cross_sigma_px=cross_sigma)
            factors.add_cross_base_tag_factor(graph,
                observer_key=record['observer_key'], owner_key=record['owner_key'],
                tag_key=tag_keys[target], T_cam_imu=camera.T_cam_imu,
                model=camera.model, pixels=pixels, parameters=params)
            factors.add_cross_base_tag_depth_barrier(graph,
                observer_key=record['observer_key'], owner_key=record['owner_key'],
                tag_key=tag_keys[target], T_cam_imu=camera.T_cam_imu, size_m=spec['size_m'])
    return tag_keys, records


def evaluate(arms, tag_keys, records, optimized):
    """Per-arm measurements; only physical gates determine acceptance."""
    evidence = {item.arm: dict(cross_errors=[], cross_whitened_errors=[], observations=[], corrections=None)
                for item in arms}
    rejected = False
    for item in arms:
        if item.arm not in tag_keys:
            continue
        pose = optimized.atPose3(tag_keys[item.arm])
        delta = gtsam.Pose3(item.T_imu_base_tag).between(pose)
        angle = float(np.degrees(np.linalg.norm(gtsam.Rot3.Logmap(delta.rotation()))))
        shift = float(np.linalg.norm(delta.translation()))
        rotation_sigma, translation_sigma, max_rotation, max_translation = _mount_prior_and_limits(item)
        failed = not np.isfinite(pose.matrix()).all() or angle > max_rotation or shift > max_translation
        rejected |= failed
        evidence[item.arm]['corrections'] = dict(
            T_imu_base_tag_initial=item.T_imu_base_tag.tolist(),
            T_imu_base_tag_optimized=pose.matrix().tolist(), rotation_deg=angle, translation_m=shift,
            maximum_rotation_deg=max_rotation, maximum_translation_m=max_translation,
            prior_rotation_sigma_rad=rotation_sigma, prior_translation_sigma_m=translation_sigma,
            prior_source=item.base_tag_prior_source,
            independent_mount_measurement=(item.base_tag_prior_source == 'kit_calibrated_extrinsic'),
            status='rejected' if failed else 'within_limits')
    params_by_arm = {item.arm: item.parameters for item in arms}
    for record in records:
        public = {key: record[key] for key in ('observer', 'owner', 'observation', 'imu_time_s', 'kind', 'status')}
        result = evidence[record['observer']]
        if record['status'] != 'used':
            public['reason'] = record['reason']
            public.update(rms_px=None, whitened_rms_px=None)
            result['observations'].append(public)
            continue
        tag = optimized.atPose3(record['tag_key'])
        camera = record['camera']
        corners = factors.base_tag_corners_m(record['size_m'])
        camera_tag = (camera.T_cam_imu
                      @ np.linalg.inv(optimized.atPose3(record['observer_key']).matrix())
                      @ optimized.atPose3(record['owner_key']).matrix() @ tag.matrix())
        points = factors.transform_points(camera_tag, corners)
        pixels = camera.model.project(points)
        valid = (np.isfinite(points).all() and np.isfinite(pixels).all()
                 and np.all(points[:, 2] > 0))
        errors = np.linalg.norm(pixels - record['pixels'], axis=1) if valid else np.full(4, np.inf)
        obs_params = params_by_arm[record['observer']]
        whitened = (whitened_corner_errors_px(pixels, record['pixels'], camera.model,
                    obs_params.shared.poster) if valid else errors)
        if valid:
            eff_cross_sigma = float(record.get(
                'effective_cross_sigma_px',
                obs_params.backends.poster_vio.base_tag.cross_reproj_sigma_px,
            ))
            cross_scale = eff_cross_sigma / max(float(obs_params.shared.poster.corners.sigma_px), 1e-12)
            whitened = whitened / max(cross_scale, 1e-12)
        # Invalid geometry is a hard rejection, not a removable outlier.
        rejected |= not valid
        public.update(rms_px=float(np.sqrt(np.mean(errors ** 2))) if valid else None,
                      whitened_rms_px=float(np.sqrt(np.mean(whitened ** 2))) if valid else None,
                      geometry_valid=bool(valid), owner_imu_time_s=record['owner_imu_time_s'])
        result['observations'].append(public)
        result['cross_errors'].extend(errors)
        result['cross_whitened_errors'].extend(whitened)
    for arm, result in evidence.items():
        threshold = params_by_arm[arm].shared.poster.acceptance.maximum_reprojection_rms_px
        errors = result.pop('cross_errors')
        whitened = result.pop('cross_whitened_errors')
        metrics = residual_summary(errors)
        metrics['whitened_rms_px'] = residual_summary(whitened)['rms_px']
        if errors and not np.isfinite(errors).all():
            metrics = dict(count=len(errors), rms_px=None, whitened_rms_px=None, geometry_valid=False)
        if not errors:
            metrics['status'] = 'unused'
        elif metrics.get('geometry_valid') is False or metrics['whitened_rms_px'] > threshold:
            metrics['status'] = 'rejected'
            rejected = True
        else:
            metrics['status'] = 'passed'
        result['cross'] = metrics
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


def _quad_convex_winding(corners: np.ndarray) -> tuple[bool, float]:
    """Return ``(is_strictly_convex, signed_2d_cross_sum)`` for a 4-corner quad."""
    pts = np.asarray(corners, dtype=float).reshape(4, 2)
    edges = np.roll(pts, -1, axis=0) - pts
    next_edges = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    if np.all(cross > 1e-3):
        return True, float(np.sum(cross))
    if np.all(cross < -1e-3):
        return True, float(np.sum(cross))
    return False, 0.0


def vet_single_tag_observation(
    corners: np.ndarray,
    size_m: float,
    model,
    *,
    max_rms_px: float = 4.0,
    max_grazing_deg: float = 80.0,
    max_fov_deg: float = 85.0,
) -> tuple[bool, float]:
    """Gate one single-tag sighting by planar IPPE PnP, winding-consistent cheirality,
    grazing angle, physical range and KB4 reprojection RMS; return ``(ok, quality_score)``."""
    pts = np.asarray(corners, dtype=float).reshape(4, 2)
    is_convex, winding = _quad_convex_winding(pts)
    if not is_convex:
        return False, -np.inf
    side_px = float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).min())
    max_radius = float(np.linalg.norm(pts - np.array([model.cx, model.cy], dtype=float), axis=1).max())
    if max_rms_px <= 0.0:
        return True, side_px - 0.01 * max_radius
    tag_points = factors.base_tag_corners_m(float(size_m))
    try:
        candidates = solve_frame_candidates(tag_points, pts, model, max_angle_deg=max_fov_deg)
    except ValueError:
        return False, -np.inf
    cos_grazing_min = float(np.cos(np.deg2rad(max_grazing_deg)))
    min_dist_m = 0.5 * float(size_m)
    max_dist_m = max(2.0, 65.0 * float(size_m))
    best_score = -np.inf
    passed = False
    for rms_px, pose in candidates:
        if rms_px > max_rms_px:
            continue
        trans = pose[:3, 3]
        dist_m = float(np.linalg.norm(trans))
        if not (min_dist_m <= dist_m <= max_dist_m):
            continue
        dot_nt = float(pose[:3, 2] @ trans)
        # Projective winding identity: (R[:, 2] · t) and 2D quad cross-product have opposite signs
        # for any non-flipped planar projection in front of the lens.
        if dot_nt * winding >= 0.0:
            continue
        cos_incidence = abs(dot_nt) / max(dist_m, 1e-9)
        if cos_incidence < cos_grazing_min:
            continue
        passed = True
        score = side_px * (0.5 + 0.5 * cos_incidence) / (1.0 + float(rms_px)) - 0.01 * max_radius
        if score > best_score:
            best_score = score
    return passed, best_score


def select_best_tag_frames(times: np.ndarray, scores: np.ndarray | None, maximum_dt_s: float) -> np.ndarray:
    """Select the highest-quality sighting within each ``maximum_dt_s`` window while
    preventing adjacent selections from clumping closer than ``0.5 * maximum_dt_s``."""
    times = np.asarray(times, dtype=float)
    if not len(times) or maximum_dt_s <= 0.0:
        return np.ones(len(times), dtype=bool)
    if scores is None or np.allclose(scores, scores[0]):
        return sample_tag_frames(times, maximum_dt_s)
    scores = np.asarray(scores, dtype=float)
    unique_times = np.unique(times)
    unique_scores = np.array([float(np.max(scores[times == t])) for t in unique_times], dtype=float)
    n = len(unique_times)
    picked_times: list[float] = []
    idx = 0
    min_step = 0.5 * maximum_dt_s - 1e-9
    while idx < n:
        window_end = unique_times[idx] + maximum_dt_s - 1e-9
        stop = int(np.searchsorted(unique_times, window_end, side='right'))
        stop = max(stop, idx + 1)
        best_local = idx + int(np.argmax(unique_scores[idx:stop]))
        chosen_t = float(unique_times[best_local])
        picked_times.append(chosen_t)
        next_min_t = max(unique_times[idx] + maximum_dt_s - 1e-9, chosen_t + min_step)
        idx = int(np.searchsorted(unique_times, next_min_t, side='left'))
    if unique_times[-1] - picked_times[-1] >= min_step:
        picked_times.append(float(unique_times[-1]))
    return np.isin(times, np.asarray(picked_times, dtype=float))


def observation_rows(detections, offset_ns, output_times, owners_by_tag_id, *,
                     maximum_dt_s: float = 0.0, cross_maximum_dt_s: float = 0.0,
                     minimum_cross_frames: int = 0, observer_arm: str | None = None, model=None,
                     max_radius_px: float | None = None, minimum_side_px: float = 0.0,
                     tag_sizes_m: dict[str, float] | None = None,
                     maximum_single_tag_rms_px: float = 4.0,
                     cross_maximum_grazing_deg: float = 80.0) -> BaseTagRows:
    """Select in-window base tags, align calibrated (cx, cy) disc, gate single-tag IPPE geometry,
    decimate per target to best-quality keyframes, and keep expanded exclusion polygons."""
    if detections is None:
        return BaseTagRows()
    raw_imu_times = detections.imu_times_s(offset_ns)
    raw_in_window = (raw_imu_times >= output_times[0]) & (raw_imu_times <= output_times[-1])
    raw_known = np.isin(detections.tag_ids, list(owners_by_tag_id))
    raw_corners = detections.corners_px
    frame_polygons = {}
    for row in np.flatnonzero(raw_known & raw_in_window):
        source_frame = int(detections.source_frame_indices[detections.sample_indices[row]])
        frame_polygons.setdefault(source_frame, []).append(_expand_polygon(raw_corners[row]))
    if (model is not None and max_radius_px is not None
            and hasattr(model, 'cx') and hasattr(model, 'cy')
            and hasattr(detections, 'with_principal_disc')):
        detections = detections.with_principal_disc(
            model.cx, model.cy, max_radius_px=max_radius_px, minimum_side_px=minimum_side_px,
        )
    base_imu_times = detections.imu_times_s(offset_ns)
    in_window = (base_imu_times >= output_times[0]) & (base_imu_times <= output_times[-1])
    known = np.isin(detections.tag_ids, list(owners_by_tag_id))
    base_corners = detections.corners_px
    base_rows = np.flatnonzero(known & in_window & detections.usable)
    target_arms = np.array([owners_by_tag_id[int(detections.tag_ids[row])] for row in base_rows], dtype=object)
    cross = target_arms != observer_arm
    base_rows, target_arms = base_rows[cross], target_arms[cross]
    scores = None
    if model is not None:
        in_fov = forward_fov_mask(base_corners[base_rows], model)
        base_rows, target_arms = base_rows[in_fov], target_arms[in_fov]
        if tag_sizes_m and len(base_rows):
            geom_ok = np.zeros(len(base_rows), dtype=bool)
            row_scores = np.full(len(base_rows), -np.inf, dtype=float)
            for idx, (row, target) in enumerate(zip(base_rows, target_arms)):
                size_m = tag_sizes_m.get(str(target))
                if size_m is None:
                    geom_ok[idx] = True
                    row_scores[idx] = float(detections.side_px[row])
                    continue
                ok, score = vet_single_tag_observation(
                    base_corners[row],
                    size_m,
                    model,
                    max_rms_px=maximum_single_tag_rms_px,
                    max_grazing_deg=cross_maximum_grazing_deg,
                )
                geom_ok[idx] = ok
                row_scores[idx] = score
            base_rows = base_rows[geom_ok]
            target_arms = target_arms[geom_ok]
            scores = row_scores[geom_ok]
    times = np.round(base_imu_times[base_rows], 9)
    dt_s = cross_maximum_dt_s if cross_maximum_dt_s > 0 else maximum_dt_s
    if dt_s > 0 and len(base_rows):
        keep = np.zeros(len(base_rows), dtype=bool)
        for target in set(target_arms):
            group_indices = np.flatnonzero(target_arms == target)
            group_times = times[group_indices]
            group_scores = None if scores is None else scores[group_indices]
            selected = select_best_tag_frames(group_times, group_scores, dt_s)
            minimum_frames = minimum_cross_frames
            if minimum_frames > 0:
                unique_times = np.unique(group_times)
                if len(unique_times) >= minimum_frames and len(np.unique(group_times[selected])) < minimum_frames:
                    picked = unique_times[np.unique(np.linspace(0, len(unique_times) - 1, minimum_frames).astype(int))]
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


def _train_anchor_times(item):
    keep = training_tags(item)
    if item.tag_initialization_mask is not None:
        keep = keep & item.tag_initialization_mask
    return np.unique(item.times_s[item.tag_indices[keep]])


def _cross_observations_for_owner(problem: PosterVioProblem, solve_inputs, owner_item: ArmSolveInput,
                                  *, maximum_samples: int, max_support_dt_s: float) -> tuple:
    """收集双方时间范围内、两端都有直接海报锚点的跨手观测。"""
    anchors = {item.arm: _train_anchor_times(item) for item in solve_inputs}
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
                if (
                        _nearest_node_index(anchors[obs.arm], time, max_support_dt_s) is None
                        or _nearest_node_index(anchors[owner_item.arm], owner_time, max_support_dt_s) is None):
                    continue
                entries.append((observer, float(time), float(owner_time), pixels))
    # A timestamp counts once even if multiple cameras saw the mount.
    by_time = {}
    for entry in entries:
        by_time.setdefault(entry[2], entry)
    entries = [by_time[time] for time in sorted(by_time)]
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
        for obs_pose, owner_pose, pixels, obs_time, owner_time in zip(
                obs_poses, owner_poses, obs_pixels, obs_times, owner_times):
            result.append((obs_pose, owner_pose, front.T_cam_imu, front.model, pixels, obs_time, owner_time))
    return tuple(result)


def fit_mounts(problem: PosterVioProblem, solve_inputs) -> tuple[list[ArmSolveInput], dict[str, dict | None]]:
    """为跨手可见的基座标签加载离线外参，或利用双端海报支撑拟合。"""
    solve_inputs = list(solve_inputs)
    owners = active_owners(problem, solve_inputs)
    evidence_by_arm = {}
    for index, item in enumerate(solve_inputs):
        if item.arm not in owners:
            evidence_by_arm[item.arm] = None
            continue
        spec = problem.base_tag_specs[item.arm]
        if spec.get('T_camera_base_tag') is not None:
            front = item.natural_cameras['front']
            T_camera_base_tag = validate_transform(np.asarray(spec['T_camera_base_tag'], dtype=float))
            T_imu_cam_front = validate_transform(np.linalg.inv(front.T_cam_imu))
            mount = validate_transform(T_imu_cam_front @ T_camera_base_tag)
            solve_inputs[index] = replace(item, T_imu_base_tag=mount, base_tag_prior_source='kit_calibrated_extrinsic')
            evidence_by_arm[item.arm] = dict(
                status='calibrated',
                prior_source='kit_calibrated_extrinsic',
                independent_mount_measurement=True,
                T_camera_base_tag=T_camera_base_tag.tolist(),
                T_imu_base_tag=mount.tolist(),
            )
            continue
        poster = item.parameters.shared.poster
        config = item.parameters.backends.poster_vio.base_tag
        size = problem.base_tag_specs[item.arm]['size_m']
        fit_options = dict(poster_parameters=poster,
                           maximum_rms_px=poster.acceptance.maximum_reprojection_rms_px,
                           maximum_cull_fraction=poster.culling.maximum_fraction)
        cross = _cross_observations_for_owner(
            problem, solve_inputs, item, max_support_dt_s=config.anchor_support_max_dt_s,
            maximum_samples=max(48, config.minimum_cross_frames))
        try:
            if len(cross) < config.minimum_cross_frames:
                raise ValueError(
                    f'双端海报支撑的跨手观测时刻仅有 {len(cross)} 个，要求 {config.minimum_cross_frames} 个')
            mount, evidence = estimate_cross_tag_extrinsic(
                cross, size, minimum_frames=config.minimum_cross_frames,
                cross_sigma_px=config.cross_reproj_sigma_px, **fit_options)
            evidence.update(anchor_owner_imu_times_s=sorted(row[6] for row in cross))
        except ValueError as error:
            evidence_by_arm[item.arm] = dict(
                status='rejected', anchored_cross_frames=len(cross),
                prior_source='cross_observation_seed', reason=str(error))
            raise BaseTagMountError(item.arm, str(error), evidence_by_arm) from error
        solve_inputs[index] = replace(item, T_imu_base_tag=mount, base_tag_prior_source='cross_observation_seed')
        evidence_by_arm[item.arm] = evidence
    return solve_inputs, evidence_by_arm
