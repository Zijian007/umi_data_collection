"""Shared cross-arm base-tag mount contracts, geometry vetting, and GTSAM factor helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import gtsam
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from umi.config.parameter_models import ReconstructionParameters
from umi.core.geometry import validate_transform
from umi.devices.x3.factory_geometry import Kb4Model
from umi.perception.poster.geometry import skew_batch
from umi.perception.poster.pnp import solve_frame_candidates
from umi.perception.poster.quality import (
    corner_sigma_px,
    whitened_corner_errors_px,
)
from umi.reconstruction.estimation import poster_factors as factors
from umi.reconstruction.estimation.constraint_quality import residual_summary

NODE_SNAP_TOLERANCE_S = 5e-4


def base_tag_key(arm_index: int) -> int:
    """GTSAM symbol key ``t<arm_index>`` for a rigid IMU-to-base-tag mount."""
    return gtsam.symbol('t', arm_index)


@dataclass(frozen=True)
class BaseTagMountSpec:
    """Declared physical specification and optional calibrated extrinsic for one arm's base tag."""

    id: int
    size_m: float
    dictionary: str = 'DICT_4X4_100'
    T_camera_base_tag: np.ndarray | None = None


@dataclass(frozen=True)
class BaseTagCameraContext:
    """Calibrated front camera extrinsic and KB4 projection model used by base-tag factors."""

    T_cam_imu: np.ndarray
    model: Kb4Model


@dataclass(frozen=True)
class BaseTagArmObservations:
    """One arm's selected cross-hand base-tag corner detections."""

    arm: str
    base_tag_target_arms: tuple[str, ...]
    base_tag_times_s: np.ndarray
    base_tag_ids: np.ndarray
    base_tag_corners_px: np.ndarray


@dataclass(frozen=True)
class BaseTagPrior:
    """Prior sigmas and physical acceptance limits for a rigid base-tag mount."""

    rotation_sigma_rad: float
    translation_sigma_m: float
    maximum_rotation_correction_deg: float
    maximum_translation_correction_m: float


@dataclass(frozen=True)
class BaseTagRequest:
    """Cross-arm mount metadata and clock offsets shared across scene_map and poster_vio."""

    arms: tuple[str, ...]
    base_tag_specs: dict[str, dict[str, Any]]
    clock_offsets_s: dict[str, float]


@dataclass
class BaseTagRows:
    """Selected cross-hand base-tag rows and expanded exclusion polygons for one arm."""

    target_arms: tuple[str, ...] = ()
    times: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    pixels: np.ndarray = field(default_factory=lambda: np.empty((0, 4, 2), dtype=float))
    frame_polygons: dict[int, list[np.ndarray]] = field(default_factory=dict)


class BaseTagArmLike(Protocol):
    arm: str
    times_s: np.ndarray
    imu: np.ndarray | None
    parameters: ReconstructionParameters
    observation: Any
    T_imu_base_tag: np.ndarray | None
    base_tag_prior_source: str


def quad_convex_winding(corners: np.ndarray) -> tuple[bool, float]:
    """Return ``(is_strictly_convex, signed_2d_cross_sum)`` for a 4-corner quad."""
    pts = np.asarray(corners, dtype=float).reshape(4, 2)
    edges = np.roll(pts, -1, axis=0) - pts
    next_edges = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    if np.all(cross > 1e-3) or np.all(cross < -1e-3):
        return True, float(np.sum(cross))
    return False, 0.0


def sample_tag_frames(times: np.ndarray, maximum_dt_s: float) -> np.ndarray:
    """Select complete tag frames spaced by at least ``maximum_dt_s`` while keeping endpoints."""
    times_arr = np.asarray(times, dtype=float)
    if not len(times_arr) or not maximum_dt_s:
        return np.ones(len(times_arr), dtype=bool)
    unique = np.unique(times_arr)
    selected_times = [unique[0]]
    for time_s in unique[1:]:
        if time_s - selected_times[-1] >= maximum_dt_s - 1e-9:
            selected_times.append(time_s)
    if selected_times[-1] != unique[-1]:
        selected_times.append(unique[-1])
    return np.isin(times_arr, selected_times)


def forward_fov_mask(pixels: np.ndarray, model: Kb4Model, *, max_angle_deg: float = 85.0) -> np.ndarray:
    """Keep tag observations whose four corners unproject inside the calibrated forward cone."""
    pixels_arr = np.asarray(pixels, dtype=float)
    if not len(pixels_arr):
        return np.zeros(0, dtype=bool)
    cos_fov_limit = float(np.cos(np.deg2rad(max_angle_deg)))
    rays = model.unproject(pixels_arr.reshape(-1, 2)).reshape(len(pixels_arr), 4, 3)
    return np.isfinite(rays).all(axis=(1, 2)) & (rays[:, :, 2] > cos_fov_limit).all(axis=1)


def nearest_node_index(times: np.ndarray, time_s: float, tolerance_s: float) -> int | None:
    """Return index of nearest timestamp within ``tolerance_s``, or ``None``."""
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


def matching_node(times: np.ndarray, time: float, *, tolerance_s: float = NODE_SNAP_TOLERANCE_S) -> int:
    """Return the exact synchronized graph node index for ``time`` or raise ``ValueError``."""
    index = nearest_node_index(np.asarray(times, dtype=float), float(np.round(time, 9)), tolerance_s)
    if index is None:
        raise ValueError('base tag 观测缺少精确同步 IMU 节点')
    return index


def observation_times(clock_source: dict[str, float] | Any, observer: str, target: str, time: float | np.ndarray):
    """Map ``observer`` IMU timestamp(s) into ``target`` IMU clock."""
    offsets = clock_source if isinstance(clock_source, dict) else clock_source.clock_offsets_s
    return np.round(time + offsets[observer] - offsets[target], 9)


def expand_polygon(corners: np.ndarray, *, scale_margin: float = 0.35, min_margin_px: float = 6.0) -> np.ndarray:
    """Expand detected tag quad outward to cover white border quiet zone for optical-flow masking."""
    corners_arr = np.asarray(corners, dtype=float)
    center = corners_arr.mean(axis=0)
    offsets = corners_arr - center
    norms = np.linalg.norm(offsets, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-6, norms, 1.0)
    extra = np.maximum(norms * scale_margin, min_margin_px)
    return center + offsets + (offsets / safe_norms) * extra


def vet_single_tag_observation(
    corners: np.ndarray,
    size_m: float,
    model: Kb4Model,
    *,
    max_rms_px: float = 4.0,
    max_grazing_deg: float = 80.0,
    max_fov_deg: float = 85.0,
) -> tuple[bool, float]:
    """Gate one single-tag sighting by planar IPPE PnP, winding-consistent cheirality,
    grazing angle, physical range and KB4 reprojection RMS; return ``(ok, quality_score)``."""
    pts = np.asarray(corners, dtype=float).reshape(4, 2)
    is_convex, winding = quad_convex_winding(pts)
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
    times_arr = np.asarray(times, dtype=float)
    if not len(times_arr) or maximum_dt_s <= 0.0:
        return np.ones(len(times_arr), dtype=bool)
    if scores is None or np.allclose(scores, scores[0]):
        return sample_tag_frames(times_arr, maximum_dt_s)
    scores_arr = np.asarray(scores, dtype=float)
    unique_times = np.unique(times_arr)
    unique_scores = np.array([float(np.max(scores_arr[times_arr == t])) for t in unique_times], dtype=float)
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
    return np.isin(times_arr, np.asarray(picked_times, dtype=float))


def observation_rows(
    detections: Any,
    offset_ns: int,
    output_times: np.ndarray,
    owners_by_tag_id: dict[int, str],
    *,
    maximum_dt_s: float = 0.0,
    cross_maximum_dt_s: float = 0.0,
    minimum_cross_frames: int = 0,
    observer_arm: str | None = None,
    model: Kb4Model | None = None,
    max_radius_px: float | None = None,
    minimum_side_px: float = 0.0,
    tag_sizes_m: dict[str, float] | None = None,
    maximum_single_tag_rms_px: float = 4.0,
    cross_maximum_grazing_deg: float = 80.0,
) -> BaseTagRows:
    """Select in-window cross-arm base-tag observations, align principal disc, vet IPPE geometry,
    and preserve expanded exclusion polygons for natural-feature tracking."""
    if detections is None:
        return BaseTagRows()
    raw_imu_times = detections.imu_times_s(offset_ns)
    raw_in_window = (raw_imu_times >= output_times[0]) & (raw_imu_times <= output_times[-1])
    raw_known = np.isin(detections.tag_ids, list(owners_by_tag_id))
    raw_corners = detections.corners_px
    frame_polygons: dict[int, list[np.ndarray]] = {}
    for row in np.flatnonzero(raw_known & raw_in_window):
        source_frame = int(detections.source_frame_indices[detections.sample_indices[row]])
        frame_polygons.setdefault(source_frame, []).append(expand_polygon(raw_corners[row]))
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
            if minimum_cross_frames > 0:
                unique_times = np.unique(group_times)
                if (len(unique_times) >= minimum_cross_frames
                        and len(np.unique(group_times[selected])) < minimum_cross_frames):
                    picked = unique_times[np.unique(np.linspace(0, len(unique_times) - 1, minimum_cross_frames).astype(int))]
                    selected = selected | np.isin(group_times, picked)
            keep[group_indices[selected]] = True
        base_rows = base_rows[keep]
        target_arms = target_arms[keep]
        times = times[keep]
    return BaseTagRows(
        target_arms=tuple(str(arm) for arm in target_arms),
        times=times,
        ids=detections.tag_ids[base_rows],
        pixels=base_corners[base_rows],
        frame_polygons=frame_polygons,
    )


def imu_gyro_norm_at(imu: np.ndarray | None, time_s: float, *, half_window_s: float = 0.015) -> float:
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


def effective_cross_sigma_px(
    observer_item: BaseTagArmLike,
    owner_item: BaseTagArmLike,
    obs_time_s: float,
    owner_time_s: float,
) -> float:
    """Cross-hand corner noise sigma (px): base depth-of-field sigma plus angular-velocity shutter blur."""
    cfg = observer_item.parameters.base_tag
    base_sigma = float(cfg.cross_reproj_sigma_px)
    gyro_gain = float(cfg.cross_gyro_sigma_px_per_rad_s)
    if gyro_gain <= 0.0:
        return base_sigma
    omega_sum = (
        imu_gyro_norm_at(observer_item.imu, float(obs_time_s))
        + imu_gyro_norm_at(owner_item.imu, float(owner_time_s))
    )
    return float(np.hypot(base_sigma, gyro_gain * omega_sum))


def mount_prior_and_limits(arm_input: BaseTagArmLike) -> BaseTagPrior:
    """Resolve prior sigmas and acceptance limits for calibrated vs. online-seeded mounts."""
    config = arm_input.parameters.base_tag
    if arm_input.base_tag_prior_source == 'kit_calibrated_extrinsic':
        return BaseTagPrior(
            rotation_sigma_rad=config.calibrated_prior_rotation_sigma_rad,
            translation_sigma_m=config.calibrated_prior_translation_sigma_m,
            maximum_rotation_correction_deg=config.calibrated_maximum_rotation_correction_deg,
            maximum_translation_correction_m=config.calibrated_maximum_translation_correction_m,
        )
    return BaseTagPrior(
        rotation_sigma_rad=config.cross_prior_rotation_sigma_rad,
        translation_sigma_m=config.cross_prior_translation_sigma_m,
        maximum_rotation_correction_deg=config.cross_maximum_rotation_correction_deg,
        maximum_translation_correction_m=config.cross_maximum_translation_correction_m,
    )


def _mount_seed_consensus(
    candidates: Sequence[tuple[int, np.ndarray]],
    *,
    max_rotation_deg: float = 25.,
    max_translation_m: float = .05,
) -> list[tuple[np.ndarray, int, np.ndarray]]:
    """Rank mount hypotheses by distinct exposures agreeing in SE(3) and average each cluster."""
    rows, matrices = zip(*candidates)
    matrices_arr = np.stack(matrices)
    rotations, translations = matrices_arr[:, :3, :3], matrices_arr[:, :3, 3]
    rotation_cos = (np.einsum('aij,bij->ab', rotations, rotations) - 1.) / 2.
    distance = np.linalg.norm(translations[:, None] - translations[None, :], axis=-1)
    neighbors = (rotation_cos >= np.cos(np.deg2rad(max_rotation_deg))) & (distance <= max_translation_m)
    rows_arr = np.asarray(rows)
    votes = np.array([len(np.unique(rows_arr[near])) for near in neighbors], dtype=int)
    seeds = []
    chosen_indices: list[int] = []
    for index in np.argsort(-votes, kind='stable'):
        if any(rotation_cos[index, prev] >= np.cos(np.deg2rad(5.))
               and distance[index, prev] <= .02 for prev in chosen_indices):
            continue
        chosen_indices.append(int(index))
        near = np.flatnonzero(neighbors[index])
        by_row: dict[int, tuple[float, int]] = {}
        for item_idx in near:
            row_id = int(rows_arr[item_idx])
            score = (1. - float(rotation_cos[index, item_idx])) + float(distance[index, item_idx])
            if row_id not in by_row or score < by_row[row_id][0]:
                by_row[row_id] = (score, int(item_idx))
        cluster_idx = np.array([entry[1] for entry in by_row.values()], dtype=int)
        averaged = np.eye(4, dtype=float)
        averaged[:3, :3] = Rotation.from_matrix(rotations[cluster_idx]).mean().as_matrix()
        averaged[:3, 3] = np.median(translations[cluster_idx], axis=0)
        seeds.append((averaged, int(votes[index]), np.array(sorted(by_row), dtype=int)))
        if len(seeds) == 3:
            break
    return seeds


def estimate_cross_tag_extrinsic(
    cross_observations: Sequence[tuple[Any, ...]],
    size_m: float,
    *,
    poster_parameters: Any = None,
    maximum_rms_px: float = 5.,
    maximum_cull_fraction: float = .15,
    minimum_frames: int = 5,
    cross_sigma_px: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit a single owner-IMU mount seed using cross sightings with two anchored seed poses."""
    count = len(cross_observations)
    if count < minimum_frames:
        raise ValueError(f'跨手锚点观测时刻不足（仅有 {count} 个，要求 {minimum_frames} 个）')

    tag_points = factors.base_tag_corners_m(float(size_m))
    twist = np.concatenate((-skew_batch(tag_points), np.broadcast_to(np.eye(3), (4, 3, 3))), axis=2)
    camera_from_owner = np.stack([ext @ np.linalg.inv(observer) @ owner
                                  for observer, owner, ext, _, _, _, _ in cross_observations])
    observed = np.stack([entry[4] for entry in cross_observations])
    base_sigma = float(poster_parameters.corners.sigma_px) if poster_parameters is not None else 1.0
    cross_scale = (1.0 if cross_sigma_px is None else float(cross_sigma_px) / max(base_sigma, 1e-12))
    candidates: list[tuple[int, np.ndarray]] = []
    camera_groups_map: dict[int, tuple[Any, list[int]]] = {}
    scale = np.full((count, 4), 1.0 / max(cross_scale, 1e-12), dtype=float)
    for row, (_, _, _, model, pixels, _, _) in enumerate(cross_observations):
        camera_groups_map.setdefault(id(model), (model, []))[1].append(row)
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
    camera_groups = [(model, np.asarray(rows)) for model, rows in camera_groups_map.values()]

    consensus_seeds = _mount_seed_consensus(candidates)
    required_votes = max(minimum_frames, int(np.ceil(0.5 * count)))
    best_votes = max((votes for _, votes, _ in consensus_seeds), default=0)
    if best_votes < required_votes:
        raise ValueError(f'base tag 跨手锚点位姿缺乏一致 SE(3) 共识：观测={count}，'
                         f'最大共识={best_votes}，要求={required_votes}')

    def project(mount: np.ndarray, *, jacobian: bool = False):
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

    def refine(seed_matrix: np.ndarray, keep: np.ndarray) -> np.ndarray | None:
        seed = gtsam.Pose3(seed_matrix)

        def fun(delta):
            residuals, _, _ = project(seed.retract(delta).matrix())
            return (residuals[keep] * scale[keep, :, None]).ravel()

        def jac(delta):
            _, _, derivatives = project(seed.retract(delta).matrix(), jacobian=True)
            assert derivatives is not None
            local = derivatives[keep] * scale[keep, :, None, None]
            return local.reshape(-1, 6) @ gtsam.Pose3.ExpmapDerivative(delta)

        fit = least_squares(fun, np.zeros(6), jac=jac, loss='huber', f_scale=maximum_rms_px, max_nfev=100)
        return seed.retract(fit.x).matrix() if fit.success and np.isfinite(fit.x).all() else None

    seed_rms_limit = max(40.0, 8.0 * maximum_rms_px)
    maximum_removed = int(np.floor(count * maximum_cull_fraction + 1e-12))

    def measure(mount: np.ndarray):
        residuals, valid, _ = project(mount)
        raw_squared = np.sum(residuals ** 2, axis=-1)
        whitened_squared = raw_squared * scale ** 2
        per_obs_whitened = np.sqrt(np.mean(whitened_squared, axis=1))
        return raw_squared, whitened_squared, valid, per_obs_whitened

    best = None
    best_rank = None
    best_median_rms = float('inf')
    min_valid = max(minimum_frames, count - maximum_removed)
    for seed_matrix, votes, cluster_rows in consensus_seeds:
        if votes < required_votes:
            continue
        cluster_mask = np.zeros(count, dtype=bool)
        cluster_mask[cluster_rows] = True
        seed_raw_sq, seed_white_sq, seed_valid, seed_per_obs = measure(seed_matrix)
        seed_med = float(np.median(seed_per_obs[seed_valid])) if int(seed_valid.sum()) >= minimum_frames else float('inf')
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
                status='fitted',
                prior_source='cross_observation_seed',
                observations=count,
                consensus_votes=votes,
                retained_observations=int(inliers.sum()),
                reprojection_rms_px=float(np.sqrt(np.mean(raw_squared[inliers]))),
                whitened_reprojection_rms_px=float(np.sqrt(np.mean(whitened_squared[inliers]))),
                median_whitened_rms_px=median_rms,
            )
    if best is None:
        residual_detail = (f'，最佳候选等效 RMS 中位数={best_median_rms:.2f}px'
                           if np.isfinite(best_median_rms) else '')
        raise ValueError(f'base tag 跨手安装拟合未通过共识或种子重投影门限：观测={count}，'
                         f'最大共识={best_votes}，允许种子中位阈值={seed_rms_limit:.1f}px{residual_detail}')
    return best


def active_owners(request: Any, arms: Sequence[BaseTagArmLike]) -> set[str]:
    """Only mounts seen by another hand within both native time spans are needed."""
    by_arm = {arm_input.arm: arm_input for arm_input in arms}
    owners: set[str] = set()
    for observer in arms:
        obs = observer.observation
        for target, time_s in zip(obs.base_tag_target_arms, obs.base_tag_times_s):
            if target == obs.arm:
                continue
            owner = by_arm[target]
            owner_time = observation_times(request, obs.arm, target, time_s)
            if (observer.times_s[0] <= time_s <= observer.times_s[-1]
                    and owner.times_s[0] <= owner_time <= owner.times_s[-1]):
                owners.add(target)
    return owners


def add_cross_base_tag_graph(
    request: Any,
    arms: Sequence[BaseTagArmLike],
    graph: gtsam.NonlinearFactorGraph,
    values: gtsam.Values,
    keys: dict[str, Any],
    camera_for: Callable[[Any, str], Any],
    *,
    tag_key_fn: Callable[[int], int] = base_tag_key,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Add rigid mount variables, priors, and cross-hand KB4 factors; return ``(tag_keys, records)``."""
    tag_keys: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    by_arm = {arm_input.arm: arm_input for arm_input in arms}
    owners = active_owners(request, arms)
    for arm_index, arm_input in enumerate(arms):
        if arm_input.arm not in owners:
            continue
        if arm_input.T_imu_base_tag is None:
            raise ValueError(f'{arm_input.arm} base tag 有跨手观测但缺少经过验证的安装初值')
        key = tag_key_fn(arm_index)
        tag_keys[arm_input.arm] = key
        prior = mount_prior_and_limits(arm_input)
        factors.add_base_tag_prior(
            graph,
            values,
            key,
            arm_input.T_imu_base_tag,
            rotation_sigma_rad=prior.rotation_sigma_rad,
            translation_sigma_m=prior.translation_sigma_m,
        )
    for observer in arms:
        obs = observer.observation
        for row, (target, time_s, pixels) in enumerate(zip(
                obs.base_tag_target_arms, obs.base_tag_times_s, obs.base_tag_corners_px)):
            record: dict[str, Any] = dict(
                observer=obs.arm,
                owner=target,
                observation=row,
                imu_time_s=float(time_s),
                status='used',
                kind='self' if obs.arm == target else 'cross',
            )
            records.append(record)
            if target == obs.arm:
                record.update(status='skipped', reason='self_observation_disabled')
                continue
            owner = by_arm[target]
            owner_time = observation_times(request, obs.arm, target, time_s)
            if not owner.times_s[0] <= owner_time <= owner.times_s[-1]:
                record.update(status='skipped', reason='outside_common_time_span')
                continue
            camera = camera_for(observer, 'front')
            spec = request.base_tag_specs[target]
            record.update(
                pixels=pixels,
                size_m=spec['size_m'],
                tag_key=tag_keys[target],
                camera=camera,
                owner_imu_time_s=float(owner_time),
            )
            params = dict(size_m=spec['size_m'], scene=observer.parameters.poster)
            base_sigma = float(observer.parameters.poster.corners.sigma_px)
            cross_sigma = effective_cross_sigma_px(observer, owner, float(time_s), float(owner_time))
            params['sigma_scale'] = cross_sigma / max(base_sigma, 1e-12)
            observer_node = matching_node(observer.times_s, time_s)
            owner_node = matching_node(owner.times_s, owner_time)
            record.update(
                observer_key=keys[obs.arm].pose(observer_node),
                owner_key=keys[target].pose(owner_node),
                effective_cross_sigma_px=cross_sigma,
            )
            factors.add_cross_base_tag_factor(
                graph,
                observer_key=record['observer_key'],
                owner_key=record['owner_key'],
                tag_key=tag_keys[target],
                T_cam_imu=camera.T_cam_imu,
                model=camera.model,
                pixels=pixels,
                parameters=params,
            )
            factors.add_cross_base_tag_depth_barrier(
                graph,
                observer_key=record['observer_key'],
                owner_key=record['owner_key'],
                tag_key=tag_keys[target],
                T_cam_imu=camera.T_cam_imu,
                size_m=spec['size_m'],
            )
    return tag_keys, records


def evaluate_cross_base_tag(
    arms: Sequence[BaseTagArmLike],
    tag_keys: dict[str, int],
    records: Sequence[dict[str, Any]],
    optimized: gtsam.Values,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Compute per-arm cross-base-tag residuals and physical correction gate results."""
    evidence: dict[str, dict[str, Any]] = {
        arm_input.arm: dict(cross_errors=[], cross_whitened_errors=[], observations=[], corrections=None)
        for arm_input in arms
    }
    rejected = False
    for arm_input in arms:
        if arm_input.arm not in tag_keys:
            continue
        assert arm_input.T_imu_base_tag is not None
        pose = optimized.atPose3(tag_keys[arm_input.arm])
        delta = gtsam.Pose3(arm_input.T_imu_base_tag).between(pose)
        angle = float(np.degrees(np.linalg.norm(gtsam.Rot3.Logmap(delta.rotation()))))
        shift = float(np.linalg.norm(delta.translation()))
        prior = mount_prior_and_limits(arm_input)
        failed = (
            not np.isfinite(pose.matrix()).all()
            or angle > prior.maximum_rotation_correction_deg
            or shift > prior.maximum_translation_correction_m
        )
        rejected |= failed
        evidence[arm_input.arm]['corrections'] = dict(
            T_imu_base_tag_initial=arm_input.T_imu_base_tag.tolist(),
            T_imu_base_tag_optimized=pose.matrix().tolist(),
            rotation_deg=angle,
            translation_m=shift,
            maximum_rotation_deg=prior.maximum_rotation_correction_deg,
            maximum_translation_m=prior.maximum_translation_correction_m,
            prior_rotation_sigma_rad=prior.rotation_sigma_rad,
            prior_translation_sigma_m=prior.translation_sigma_m,
            prior_source=arm_input.base_tag_prior_source,
            independent_mount_measurement=(arm_input.base_tag_prior_source == 'kit_calibrated_extrinsic'),
            status='rejected' if failed else 'within_limits',
        )
    params_by_arm = {arm_input.arm: arm_input.parameters for arm_input in arms}
    for record in records:
        public: dict[str, Any] = {
            key: record[key] for key in ('observer', 'owner', 'observation', 'imu_time_s', 'kind', 'status')
        }
        result = evidence[record['observer']]
        if record['status'] != 'used':
            public['reason'] = record['reason']
            public.update(rms_px=None, whitened_rms_px=None)
            result['observations'].append(public)
            continue
        tag = optimized.atPose3(record['tag_key'])
        camera = record['camera']
        corners = factors.base_tag_corners_m(record['size_m'])
        camera_tag = (
            camera.T_cam_imu
            @ np.linalg.inv(optimized.atPose3(record['observer_key']).matrix())
            @ optimized.atPose3(record['owner_key']).matrix()
            @ tag.matrix()
        )
        points = factors.transform_points(camera_tag, corners)
        pixels = camera.model.project(points)
        valid = (np.isfinite(points).all() and np.isfinite(pixels).all() and np.all(points[:, 2] > 0))
        errors = np.linalg.norm(pixels - record['pixels'], axis=1) if valid else np.full(4, np.inf)
        obs_params = params_by_arm[record['observer']]
        whitened = (
            whitened_corner_errors_px(pixels, record['pixels'], camera.model, obs_params.poster)
            if valid else errors
        )
        if valid:
            eff_cross_sigma = float(record.get(
                'effective_cross_sigma_px',
                obs_params.base_tag.cross_reproj_sigma_px,
            ))
            cross_scale = eff_cross_sigma / max(float(obs_params.poster.corners.sigma_px), 1e-12)
            whitened = whitened / max(cross_scale, 1e-12)
        rejected |= not valid
        public.update(
            rms_px=float(np.sqrt(np.mean(errors ** 2))) if valid else None,
            whitened_rms_px=float(np.sqrt(np.mean(whitened ** 2))) if valid else None,
            geometry_valid=bool(valid),
            owner_imu_time_s=record['owner_imu_time_s'],
        )
        result['observations'].append(public)
        result['cross_errors'].extend(errors)
        result['cross_whitened_errors'].extend(whitened)
    for arm, result in evidence.items():
        threshold = params_by_arm[arm].poster.acceptance.maximum_reprojection_rms_px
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
