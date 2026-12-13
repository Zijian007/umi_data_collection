"""离线夹爪基座标签外参标定（./umi-calib.sh base-tag）。

通过两台已安装 1920×1920 KB4 标定的 X3 相机共同观测同一块 AprilGrid 标定板，
闭环求解目标夹爪基座标签相对目标前镜头（front）的刚性外参 T_camera_base_tag，
并以 Huber 鲁棒 KB4 重投影优化精化。
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Sequence

import av
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from umi.calibration.pipeline import inputs as calib_inputs
from umi.calibration.pipeline import recordings as calib_recordings
from umi.calibration.pipeline import runtime
from umi.calibration.pipeline.board_detection import GridDetector, detect_up
from umi.calibration.solve import board_pnp
from umi.config import audio_sync as sync_config
from umi.config import loader as config_loader
from umi.core.frame import LENS_HALF, SRC_H, SRC_W, crop_xywh
from umi.core.geometry import resample_pose_series, validate_transform
from umi.devices import calibration_assets, registry
from umi.devices.x3 import imu_reader
from umi.devices.x3.factory_geometry import Kb4Model
from umi.infra.cache import read_npz_cache, write_npz_cache
from umi.infra.files import write_json
from umi.infra.provenance import canonical_hash, file_hash
from umi.perception.audio import kiwi
from umi.perception.audio.media import AudioSyncError
from umi.perception.poster.detection import DetectionSettings, PosterDetector
from umi.perception.poster.pnp import solve_frame_candidates
from umi.perception.video.decode import configure_decoder
from umi.reconstruction.estimation.base_tag import quad_convex_winding

MINIMUM_REFERENCE_TAGS = 12
MINIMUM_BASE_TAG_SIDE_PX = 14.0
MAXIMUM_BASE_TAG_RADIUS_PX = 760.0
MAXIMUM_BASE_TAG_GRAZING_DEG = 75.0
MINIMUM_DECISION_MARGIN = 10.0

STATIC_GYRO_P95_DEG_S = 2.0
MOVING_GYRO_P95_DEG_S = 5.0
STATIC_TRANSLATION_STD_M = 0.0015
STATIC_EDGE_TRIM_MAX_S = 1.5
STATIC_EDGE_TRIM_MIN_DURATION_S = 6.0
STATIC_EDGE_TRIM_FRACTION = 0.15
STATIC_FRAME_GYRO_HALF_WINDOW_S = 0.15
MINIMUM_STATIC_TARGET_FRAMES = 3
STATIC_TARGET_SAMPLE_HZ = 2.0
STATIC_TARGET_MAX_SAMPLES = 40
DYNAMIC_PAIR_MAX_DT_S = 0.05
DYNAMIC_INTERP_MAX_SPAN_S = 0.16
DYNAMIC_MAX_GYRO_DEG_S = 15.0
OBSERVER_MAX_GYRO_DEG_S = 28.0
OBSERVER_GYRO_HALF_WINDOW_S = 0.04

CONSENSUS_ROTATION_DEG = 5.0
CONSENSUS_TRANSLATION_M = 0.008
REPROJECTION_INLIER_FRAME_RMS_PX = 2.2
REPROJECTION_INLIER_CORNER_PX = 3.5

MINIMUM_INLIER_FRAMES = 15
MINIMUM_VIEWPOINT_SPAN_DEG = 10.0
MAXIMUM_REPROJECTION_RMS_PX = 1.5
MAXIMUM_REPROJECTION_P95_PX = 2.5
MAXIMUM_CLOSE_RANGE_RMS_MM = 0.75
MAXIMUM_CLOSE_RANGE_P95_MM = 1.25
MAXIMUM_REPROJECTION_HARD_CAP_RMS_PX = 2.0
MAXIMUM_REPROJECTION_HARD_CAP_P95_PX = 3.2
MAXIMUM_MEDIAN_TRANSLATION_DEV_MM = 3.0
MAXIMUM_MEDIAN_ROTATION_DEV_DEG = 2.0


@dataclass(frozen=True)
class BaseTagFrameObservation:
    """单帧闭环观测：两相机在 AprilGrid 坐标系下的位姿 + 观测相机检出的 base_tag 四角点。"""

    time_s: float
    T_grid_target_front: np.ndarray  # (4, 4)
    T_grid_observer: np.ndarray      # (4, 4)
    tag_corners_px: np.ndarray       # (4, 2)


def base_tag_corners_m(size_m: float) -> np.ndarray:
    """ArUco 顺序（TL, TR, BR, BL）的标签局部三维角点，与 poster_vio 一致。"""
    if not math.isfinite(size_m) or size_m <= 0:
        raise ValueError('base tag 尺寸必须为正')
    return np.array([[-1., 1., 0.], [1., 1., 0.], [1., -1., 0.], [-1., -1., 0.]], dtype=float) * float(size_m) / 2.0


def _geodesic_mean_rotation(rotations: Sequence[np.ndarray], *, iterations: int = 12) -> np.ndarray:
    mats = [np.asarray(rot, dtype=float) for rot in rotations]
    mean = mats[0].copy()
    for _ in range(iterations):
        deltas = [Rotation.from_matrix(mean.T @ rot).as_rotvec() for rot in mats]
        step = np.mean(deltas, axis=0)
        mean = mean @ Rotation.from_rotvec(step).as_matrix()
        if float(np.linalg.norm(step)) < 1e-10:
            break
    u, _, vt = np.linalg.svd(mean)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    return rot


def _rotation_distance_deg(a: np.ndarray, b: np.ndarray) -> float:
    trace = float(np.clip((np.trace(a.T @ b) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(trace)))


def _pose_from_rt(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = rot
    pose[:3, 3] = trans
    return validate_transform(pose)


def aggregate_static_pose(poses: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    """对静止目标相机的多帧 AprilGrid 位姿做 SE(3) 聚合，返回 (平均位姿, 平移标准差 m)。"""
    if not poses:
        raise ValueError('目标相机没有有效的 AprilGrid 观测帧')
    translations = np.asarray([pose[:3, 3] for pose in poses], dtype=float)
    rotations = [np.asarray(pose[:3, :3], dtype=float) for pose in poses]
    median_t = np.median(translations, axis=0)
    mean_r = _geodesic_mean_rotation(rotations)
    # 剔除明显单帧 PnP 异常值后重新聚合
    t_dist = np.linalg.norm(translations - median_t, axis=1)
    r_dist = np.array([_rotation_distance_deg(mean_r, rot) for rot in rotations], dtype=float)
    inliers = (t_dist <= max(0.01, float(np.median(t_dist)) * 3.0 + 1e-3)) & (r_dist <= max(2.0, float(np.median(r_dist)) * 3.0 + 0.5))
    if int(inliers.sum()) >= 3:
        translations = translations[inliers]
        rotations = [rotations[idx] for idx in np.flatnonzero(inliers)]
    mean_pose = _pose_from_rt(_geodesic_mean_rotation(rotations), np.median(translations, axis=0))
    translation_std_m = float(np.sqrt(np.mean(np.sum((translations - np.mean(translations, axis=0)) ** 2, axis=1))))
    return mean_pose, translation_std_m


def _viewpoint_span_deg(observations: Sequence[BaseTagFrameObservation]) -> float:
    if len(observations) < 2:
        return 0.0
    rel_rots = [
        obs.T_grid_target_front[:3, :3].T @ obs.T_grid_observer[:3, :3]
        for obs in observations
    ]
    max_angle = 0.0
    for i in range(len(rel_rots)):
        r_i = rel_rots[i]
        for j in range(i + 1, len(rel_rots)):
            angle = _rotation_distance_deg(r_i, rel_rots[j])
            if angle > max_angle:
                max_angle = angle
    return float(max_angle)


def _se3_consensus_cluster(
    frame_candidates: list[tuple[int, np.ndarray]],
    *,
    max_rotation_deg: float = CONSENSUS_ROTATION_DEG,
    max_translation_m: float = CONSENSUS_TRANSLATION_M,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """在每帧至多 2 个 IPPE 候选中寻找最大 SE(3) 共识簇（每帧最多贡献 1 个内点）。"""
    if not frame_candidates:
        raise ValueError('没有可用于 SE(3) 共识筛选的候选位姿')
    best_by_frame: dict[int, np.ndarray] = {}
    best_cost = float('inf')

    for _, seed in frame_candidates:
        seed_r, seed_t = seed[:3, :3], seed[:3, 3]
        matched: dict[int, tuple[float, np.ndarray]] = {}
        for frame_idx, cand in frame_candidates:
            t_err = float(np.linalg.norm(cand[:3, 3] - seed_t))
            if t_err > max_translation_m:
                continue
            r_err = _rotation_distance_deg(seed_r, cand[:3, :3])
            if r_err > max_rotation_deg:
                continue
            score = (r_err / max_rotation_deg) ** 2 + (t_err / max_translation_m) ** 2
            previous = matched.get(frame_idx)
            if previous is None or score < previous[0]:
                matched[frame_idx] = (score, cand)
        cost = sum(item[0] for item in matched.values())
        if len(matched) > len(best_by_frame) or (len(matched) == len(best_by_frame) and cost < best_cost):
            best_by_frame = {idx: item[1] for idx, item in matched.items()}
            best_cost = cost

    if not best_by_frame:
        raise ValueError('SE(3) 共识聚类为空')
    inlier_poses = list(best_by_frame.values())
    seed_pose = _pose_from_rt(
        _geodesic_mean_rotation([pose[:3, :3] for pose in inlier_poses]),
        np.median([pose[:3, 3] for pose in inlier_poses], axis=0),
    )
    return best_by_frame, seed_pose


def _parallax_span_deg(observations: Sequence[BaseTagFrameObservation], T_camera_base_tag: np.ndarray) -> float:
    """True 3D viewing-ray intersection angle span across observer camera centers relative to base_tag."""
    if len(observations) < 2:
        return 0.0
    rays = []
    for obs in observations:
        p_grid_tag = (obs.T_grid_target_front @ T_camera_base_tag)[:3, 3]
        vec = obs.T_grid_observer[:3, 3] - p_grid_tag
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            rays.append(vec / norm)
    if len(rays) < 2:
        return 0.0
    ray_mat = np.asarray(rays, dtype=float)
    dots = np.clip(ray_mat @ ray_mat.T, -1.0, 1.0)
    return float(np.degrees(np.arccos(np.min(dots))))


def reprojection_rms_accepted(
    rms_px: float | None,
    rms_mm: float | None = None,
    *,
    max_rms_px: float = MAXIMUM_REPROJECTION_RMS_PX,
) -> bool:
    if rms_px is None or not math.isfinite(float(rms_px)):
        return False
    val_px = float(rms_px)
    if val_px <= max_rms_px:
        return True
    if (
        max_rms_px == MAXIMUM_REPROJECTION_RMS_PX
        and rms_mm is not None
        and math.isfinite(float(rms_mm))
        and float(rms_mm) <= MAXIMUM_CLOSE_RANGE_RMS_MM
        and val_px <= MAXIMUM_REPROJECTION_HARD_CAP_RMS_PX
    ):
        return True
    return False


def reprojection_p95_accepted(
    p95_px: float | None,
    p95_mm: float | None = None,
    *,
    max_p95_px: float = MAXIMUM_REPROJECTION_P95_PX,
) -> bool:
    if p95_px is None or not math.isfinite(float(p95_px)):
        return False
    val_px = float(p95_px)
    if val_px <= max_p95_px:
        return True
    if (
        max_p95_px == MAXIMUM_REPROJECTION_P95_PX
        and p95_mm is not None
        and math.isfinite(float(p95_mm))
        and float(p95_mm) <= MAXIMUM_CLOSE_RANGE_P95_MM
        and val_px <= MAXIMUM_REPROJECTION_HARD_CAP_P95_PX
    ):
        return True
    return False


def _observer_corner_weights(obs_uv: np.ndarray, observer_kb4: Kb4Model) -> np.ndarray:
    """Normalized radial inverse-sigma weights (= 1.0 near principal point, smoothly lower near edge)."""
    sigmas = board_pnp.board_corner_sigma_px(obs_uv, observer_kb4)
    base_sigma = float(board_pnp.PNP_BASE_SIGMA_PX)
    return base_sigma / np.maximum(sigmas, base_sigma)


def _collect_base_tag_candidates(
    observations: Sequence[BaseTagFrameObservation],
    observer_kb4: Kb4Model,
    tag_points: np.ndarray,
    *,
    maximum_grazing_deg: float,
) -> tuple[list[np.ndarray], list[tuple[int, np.ndarray]]]:
    frame_candidates: list[tuple[int, np.ndarray]] = []
    obs_from_target_list: list[np.ndarray] = []
    cos_grazing_min = float(np.cos(np.deg2rad(maximum_grazing_deg)))
    for idx, obs in enumerate(observations):
        T_obs_target = validate_transform(np.linalg.inv(obs.T_grid_observer) @ obs.T_grid_target_front)
        obs_from_target_list.append(T_obs_target)
        is_convex, winding = quad_convex_winding(obs.tag_corners_px)
        if not is_convex:
            continue
        T_target_obs = np.linalg.inv(T_obs_target)
        try:
            ippe_candidates = solve_frame_candidates(tag_points, obs.tag_corners_px, observer_kb4)
        except ValueError:
            continue
        for rms_px, T_obs_tag in ippe_candidates:
            if rms_px > 4.0:
                continue
            trans = T_obs_tag[:3, 3]
            dist_m = float(np.linalg.norm(trans))
            if dist_m <= 1e-3:
                continue
            dot_nt = float(T_obs_tag[:3, 2] @ trans)
            if dot_nt * winding >= 0.0 or abs(dot_nt) / dist_m < cos_grazing_min:
                continue
            frame_candidates.append((idx, validate_transform(T_target_obs @ T_obs_tag)))
    return obs_from_target_list, frame_candidates


def _fit_base_tag_reprojection(
    observations: Sequence[BaseTagFrameObservation],
    obs_from_target_list: list[np.ndarray],
    observer_kb4: Kb4Model,
    tag_points: np.ndarray,
    indices: list[int],
    initial_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rels = [obs_from_target_list[i] for i in indices]
    obs_uv = np.concatenate([observations[i].tag_corners_px for i in indices], axis=0)
    weights = _observer_corner_weights(obs_uv, observer_kb4)[:, None]

    def _project_all(params: np.ndarray) -> np.ndarray:
        rot = Rotation.from_rotvec(params[:3]).as_matrix()
        in_target = tag_points @ rot.T + params[3:]
        in_obs = np.concatenate([in_target @ T[:3, :3].T + T[:3, 3] for T in rels], axis=0)
        if np.any(in_obs[:, 2] <= 1e-4):
            return np.full((len(in_obs), 2), np.nan)
        return observer_kb4.project(in_obs)

    def _residual(params: np.ndarray) -> np.ndarray:
        diff = (_project_all(params) - obs_uv) * weights
        return np.nan_to_num(diff, nan=1e4, posinf=1e4, neginf=-1e4).ravel()

    solved = least_squares(_residual, initial_vec, loss='huber', f_scale=1.5, max_nfev=200)
    if not solved.success or not np.isfinite(solved.x).all():
        raise ValueError(f'base_tag 联合重投影优化未收敛：{solved.message}')
    predicted = _project_all(solved.x)
    if not np.isfinite(predicted).all():
        raise ValueError('base_tag 精化后存在无效重投影角点')
    return solved.x, np.linalg.norm(predicted - obs_uv, axis=1)


def solve_base_tag_extrinsic(
    observations: Sequence[BaseTagFrameObservation],
    observer_kb4: Kb4Model,
    tag_size_m: float,
    *,
    minimum_inlier_frames: int = MINIMUM_INLIER_FRAMES,
    minimum_viewpoint_span_deg: float = MINIMUM_VIEWPOINT_SPAN_DEG,
    maximum_reprojection_rms_px: float = MAXIMUM_REPROJECTION_RMS_PX,
    maximum_reprojection_p95_px: float = MAXIMUM_REPROJECTION_P95_PX,
    maximum_median_translation_dev_mm: float = MAXIMUM_MEDIAN_TRANSLATION_DEV_MM,
    maximum_median_rotation_dev_deg: float = MAXIMUM_MEDIAN_ROTATION_DEV_DEG,
    maximum_grazing_deg: float = MAXIMUM_BASE_TAG_GRAZING_DEG,
) -> dict:
    """从闭环帧观测求解并验收 T_camera_base_tag（目标前镜头坐标系 → base_tag 坐标系）。"""
    tag_points = base_tag_corners_m(tag_size_m)
    obs_from_target_list, frame_candidates = _collect_base_tag_candidates(
        observations, observer_kb4, tag_points, maximum_grazing_deg=maximum_grazing_deg,
    )
    if not frame_candidates:
        raise ValueError('所有观测帧均无法求得有效的 base_tag 单帧 IPPE 候选位姿')

    inlier_candidates_by_frame, seed_pose = _se3_consensus_cluster(frame_candidates)
    inlier_indices = sorted(inlier_candidates_by_frame)
    inlier_obs = [observations[i] for i in inlier_indices]
    if len(inlier_indices) < minimum_inlier_frames:
        raise ValueError(f'base_tag 有效共识内点帧数不足：{len(inlier_indices)} < {minimum_inlier_frames} 帧')

    viewpoint_span_deg = _viewpoint_span_deg(inlier_obs)
    if viewpoint_span_deg < minimum_viewpoint_span_deg:
        raise ValueError(f'观测相机视角旋转激励不足：{viewpoint_span_deg:.2f}° < {minimum_viewpoint_span_deg:.1f}°')

    seed_vec = np.r_[Rotation.from_matrix(seed_pose[:3, :3]).as_rotvec(), seed_pose[:3, 3]]
    fit_x, corner_errors_px = _fit_base_tag_reprojection(
        observations, obs_from_target_list, observer_kb4, tag_points, inlier_indices, seed_vec,
    )

    # 第二轮重投影内点精化：剔除细白边局部截断或运动模糊造成的单帧离群角点，
    # 仅在剩余内点数与视角张角均满足硬门槛时采用精化集合。
    per_frame_errs = corner_errors_px.reshape(len(inlier_indices), 4)
    per_frame_rms = np.sqrt(np.mean(per_frame_errs ** 2, axis=1))
    per_frame_max = np.max(per_frame_errs, axis=1)
    refined_indices = [
        idx for idx, f_rms, f_max in zip(inlier_indices, per_frame_rms, per_frame_max)
        if float(f_rms) <= REPROJECTION_INLIER_FRAME_RMS_PX and float(f_max) <= REPROJECTION_INLIER_CORNER_PX
    ]
    if len(inlier_indices) > len(refined_indices) >= minimum_inlier_frames:
        refined_obs = [observations[i] for i in refined_indices]
        refined_span = _viewpoint_span_deg(refined_obs)
        if refined_span >= minimum_viewpoint_span_deg:
            inlier_indices, inlier_obs, viewpoint_span_deg = refined_indices, refined_obs, refined_span
            fit_x, corner_errors_px = _fit_base_tag_reprojection(
                observations, obs_from_target_list, observer_kb4, tag_points, inlier_indices, fit_x,
            )

    T_camera_base_tag = _pose_from_rt(Rotation.from_rotvec(fit_x[:3]).as_matrix(), fit_x[3:])
    reproj_rms_px = float(np.sqrt(np.mean(corner_errors_px ** 2)))
    reproj_p95_px = float(np.percentile(corner_errors_px, 95))

    focal_px = float(np.sqrt(max(observer_kb4.fx * observer_kb4.fy, 1e-6)))
    in_target_final = tag_points @ T_camera_base_tag[:3, :3].T + T_camera_base_tag[:3, 3]
    in_obs_final = np.concatenate(
        [in_target_final @ obs_from_target_list[i][:3, :3].T + obs_from_target_list[i][:3, 3] for i in inlier_indices],
        axis=0,
    )
    corner_depths_mm = np.linalg.norm(in_obs_final, axis=1) * 1000.0
    corner_errors_mm = corner_errors_px * corner_depths_mm / focal_px
    reproj_rms_mm = float(np.sqrt(np.mean(corner_errors_mm ** 2)))
    reproj_p95_mm = float(np.percentile(corner_errors_mm, 95))
    median_tag_distance_mm = float(np.median(corner_depths_mm))
    parallax_span_deg = _parallax_span_deg(inlier_obs, T_camera_base_tag)

    trans_devs_mm = np.array([
        float(np.linalg.norm(inlier_candidates_by_frame[i][:3, 3] - T_camera_base_tag[:3, 3])) * 1000.0
        for i in inlier_indices
    ], dtype=float)
    rot_devs_deg = np.array([
        _rotation_distance_deg(inlier_candidates_by_frame[i][:3, :3], T_camera_base_tag[:3, :3])
        for i in inlier_indices
    ], dtype=float)
    median_trans_dev_mm = float(np.median(trans_devs_mm))
    median_rot_dev_deg = float(np.median(rot_devs_deg))
    mad_trans_mm = float(np.median(np.abs(trans_devs_mm - median_trans_dev_mm)))
    mad_rot_deg = float(np.median(np.abs(rot_devs_deg - median_rot_dev_deg)))

    reasons = []
    if not reprojection_rms_accepted(reproj_rms_px, reproj_rms_mm, max_rms_px=maximum_reprojection_rms_px):
        reasons.append(
            f'重投影 RMS {reproj_rms_px:.3f} px（等效 {reproj_rms_mm:.2f} mm）> '
            f'{maximum_reprojection_rms_px:.2f} px（近距允许 <= {MAXIMUM_CLOSE_RANGE_RMS_MM:.2f} mm 且 <= {MAXIMUM_REPROJECTION_HARD_CAP_RMS_PX:.1f} px）'
        )
    if not reprojection_p95_accepted(reproj_p95_px, reproj_p95_mm, max_p95_px=maximum_reprojection_p95_px):
        reasons.append(
            f'重投影 P95 {reproj_p95_px:.3f} px（等效 {reproj_p95_mm:.2f} mm）> '
            f'{maximum_reprojection_p95_px:.2f} px（近距允许 <= {MAXIMUM_CLOSE_RANGE_P95_MM:.2f} mm 且 <= {MAXIMUM_REPROJECTION_HARD_CAP_P95_PX:.1f} px）'
        )
    if median_trans_dev_mm > maximum_median_translation_dev_mm:
        reasons.append(f'单帧平移中位偏差 {median_trans_dev_mm:.2f} mm > {maximum_median_translation_dev_mm:.1f} mm')
    if median_rot_dev_deg > maximum_median_rotation_dev_deg:
        reasons.append(f'单帧旋转中位偏差 {median_rot_dev_deg:.2f}° > {maximum_median_rotation_dev_deg:.1f}°')
    if reasons:
        raise ValueError('base_tag 离线标定未通过验收：' + '；'.join(reasons))

    return dict(
        T_camera_base_tag=T_camera_base_tag,
        inlier_frames=len(inlier_indices),
        total_candidate_frames=len(observations),
        viewpoint_span_deg=viewpoint_span_deg,
        parallax_span_deg=parallax_span_deg,
        observer_median_tag_distance_mm=median_tag_distance_mm,
        reprojection_rms_px=reproj_rms_px,
        reprojection_p95_px=reproj_p95_px,
        reprojection_rms_mm=reproj_rms_mm,
        reprojection_p95_mm=reproj_p95_mm,
        translation_median_dev_mm=median_trans_dev_mm,
        rotation_median_dev_deg=median_rot_dev_deg,
        translation_mad_mm=mad_trans_mm,
        rotation_mad_deg=mad_rot_deg,
    )


def _polygon_min_side_px(corners: np.ndarray) -> float:
    edges = np.roll(corners, -1, axis=0) - corners
    return float(np.min(np.linalg.norm(edges, axis=1)))


def _resolve_e_cache_dir(target_video: Path, output_path: Path) -> Path | None:
    """Choose a shared 2D-corner cache directory reused across front, base-tag, and joint runs."""
    for candidate in (target_video.parent / '.cache', output_path.parent / '.base_tag_cache'):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            continue
    return None


def _pack_grid_rows(rows: list[tuple[float, dict[int, np.ndarray]]]) -> dict[str, np.ndarray]:
    times = np.asarray([row[0] for row in rows], dtype=np.float64)
    g_frames, g_tags, g_corners = [], [], []
    for fi, (_, det) in enumerate(rows):
        for tid, pts in det.items():
            g_frames.append(fi)
            g_tags.append(int(tid))
            g_corners.append(np.asarray(pts, dtype=np.float64).reshape(4, 2))
    return dict(
        t=times,
        g_frames=np.asarray(g_frames, dtype=np.int64),
        g_tags=np.asarray(g_tags, dtype=np.int64),
        g_corners=np.asarray(g_corners, dtype=np.float64).reshape(-1, 4, 2),
    )


def _unpack_grid_rows(arrays: dict[str, np.ndarray]) -> list[tuple[float, dict[int, np.ndarray]]]:
    times = arrays['t']
    dets: list[dict[int, np.ndarray]] = [{} for _ in range(len(times))]
    for fi, tid, pts in zip(arrays['g_frames'], arrays['g_tags'], arrays['g_corners']):
        dets[int(fi)][int(tid)] = np.asarray(pts, dtype=float)
    return [(float(times[i]), dets[i]) for i in range(len(times))]


def _extract_target_poses(
    video: Path,
    *,
    lens: str,
    kb4: Kb4Model,
    grid_points: dict,
    board_params,
    workers: int,
    imu_info: tuple[np.ndarray, np.ndarray, float] | None = None,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    is_imu_static = bool(
        imu_info is not None and len(imu_info[0]) >= 2 and float(imu_info[2]) < STATIC_GYRO_P95_DEG_S
    )
    clip_window: tuple[float, float] | None = None
    if is_imu_static and imu_info is not None:
        t0, t1 = float(imu_info[0][0]), float(imu_info[0][-1])
        margin = _static_edge_margin_s(t1 - t0)
        if t1 - t0 - 2.0 * margin >= 2.0:
            clip_window = (t0 + margin, t1 - margin)

    sample_hz = STATIC_TARGET_SAMPLE_HZ if is_imu_static else 10.0
    raw_2d: list[tuple[float, dict[int, np.ndarray]]] | None = None
    cache_npz = cache_json = None
    cache_ident = None
    if cache_dir is not None and video.is_file():
        cache_ident = dict(
            schema_version=1,
            kind='e_target_2d',
            video_sha256=file_hash(video),
            lens=lens,
            upscale=float(board_params.detection_upscale),
            sample_hz=sample_hz,
            clip_window=[round(clip_window[0], 4), round(clip_window[1], 4)] if clip_window else None,
        )
        digest = canonical_hash(cache_ident)[:16]
        cache_npz = cache_dir / f'target_{digest}.npz'
        cache_json = cache_dir / f'target_{digest}.json'
        saved = read_npz_cache(cache_npz, cache_json, cache_ident)
        if saved is not None:
            try:
                raw_2d = _unpack_grid_rows(saved[0])
            except (KeyError, TypeError, ValueError):
                raw_2d = None

    if raw_2d is None:
        x, y, w, h = crop_xywh(LENS_HALF[lens])
        tls = threading.local()

        def detect_2d(sample):
            time_s, gray = sample
            if not hasattr(tls, 'grid'):
                tls.grid = GridDetector()
            det = detect_up(gray, tls.grid, up=board_params.detection_upscale)
            if len(det) < MINIMUM_REFERENCE_TAGS:
                return None
            return time_s, {int(k): np.asarray(v, dtype=float) for k, v in det.items()}

        with av.open(str(video)) as container, ThreadPoolExecutor(max(1, workers)) as pool:
            stream = container.streams.video[0]
            if (stream.width, stream.height) != (SRC_W, SRC_H):
                raise ValueError(f'base-tag 标定需要 {SRC_W}×{SRC_H} X3 原片：{video}')
            configure_decoder(stream)
            fps = float(stream.average_rate or 60.0)
            step = max(1, round(fps / sample_hz))
            pending, rows = deque(), []
            accepted_samples = 0
            for index, frame in enumerate(container.decode(stream)):
                if index % step:
                    continue
                if frame.format.name not in calib_recordings.LUMA_FORMATS or frame.pts is None:
                    raise ValueError(f'{video} 像素格式或时间戳不受支持')
                ts = float(frame.pts * frame.time_base)
                if clip_window is not None:
                    if ts < clip_window[0]:
                        continue
                    if ts > clip_window[1] and accepted_samples >= MINIMUM_STATIC_TARGET_FRAMES:
                        break
                if is_imu_static and accepted_samples >= STATIC_TARGET_MAX_SAMPLES:
                    break
                accepted_samples += 1
                plane = frame.planes[0]
                half = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)[y:y + h, x:x + w].copy()
                pending.append(pool.submit(detect_2d, (ts, half)))
                if len(pending) >= max(2, workers * 2):
                    rows.append(pending.popleft().result())
            rows.extend(job.result() for job in pending)

        raw_2d = [row for row in rows if row is not None]
        if cache_npz is not None and cache_json is not None and cache_ident is not None:
            try:
                write_npz_cache(cache_npz, cache_json, cache_ident, **_pack_grid_rows(raw_2d))
            except OSError:
                pass

    valid = []
    for time_s, det in raw_2d:
        ids = [i for i in det if i in grid_points]
        if len(ids) < MINIMUM_REFERENCE_TAGS:
            continue
        solved = board_pnp.pnp_from_detections(det, kb4, grid_points, parameters=board_params)
        if solved is None or solved['n_tags'] < MINIMUM_REFERENCE_TAGS:
            continue
        valid.append((time_s, solved['T_bc']))

    if not valid:
        raise ValueError(f'目标相机录像 {video.name} 未检出足够的 AprilGrid 标定板（每帧需 >= {MINIMUM_REFERENCE_TAGS} 个标签）')
    times = np.array([row[0] for row in valid], dtype=float)
    poses = [row[1] for row in valid]
    return times, poses


def _extract_observer_frames(
    video: Path,
    *,
    tag_id: int,
    kb4: Kb4Model,
    grid_points: dict,
    board_params,
    workers: int,
    cache_dir: Path | None = None,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    raw_obs_2d: list[tuple[float, np.ndarray, dict[int, np.ndarray]]] | None = None
    cache_npz = cache_json = None
    cache_ident = None
    if cache_dir is not None and video.is_file():
        cache_ident = dict(
            schema_version=1,
            kind='e_observer_2d',
            video_sha256=file_hash(video),
            tag_id=int(tag_id),
            upscale=float(board_params.detection_upscale),
            min_side_px=MINIMUM_BASE_TAG_SIDE_PX,
            min_margin=MINIMUM_DECISION_MARGIN,
        )
        digest = canonical_hash(cache_ident)[:16]
        cache_npz = cache_dir / f'observer_{digest}.npz'
        cache_json = cache_dir / f'observer_{digest}.json'
        saved = read_npz_cache(cache_npz, cache_json, cache_ident)
        if saved is not None:
            try:
                arrays = saved[0]
                bt_arr = np.asarray(arrays['bt_corners'], dtype=float).reshape(-1, 4, 2)
                unpacked_grid = _unpack_grid_rows(arrays)
                if len(bt_arr) == len(unpacked_grid):
                    raw_obs_2d = [
                        (t_s, bt_arr[i], det) for i, (t_s, det) in enumerate(unpacked_grid)
                    ]
            except (KeyError, TypeError, ValueError):
                raw_obs_2d = None

    if raw_obs_2d is None:
        x, y, w, h = crop_xywh(LENS_HALF['front'])
        settings = DetectionSettings(
            border_bits=1,
            ids=(int(tag_id),),
            dictionary='DICT_4X4_100',
            lens='front',
            minimum_side_px=MINIMUM_BASE_TAG_SIDE_PX,
            max_radius_half_px=MAXIMUM_BASE_TAG_RADIUS_PX,
            minimum_decision_margin=MINIMUM_DECISION_MARGIN,
            thin_border_fallback=True,
        )
        tls = threading.local()

        def detect_obs_2d(sample):
            time_s, gray = sample
            if not hasattr(tls, 'grid'):
                tls.grid = GridDetector()
                tls.poster = PosterDetector(settings)
            found, _, _ = tls.poster.detect(gray)
            tag_corners = next((corners for found_id, corners in found if found_id == tag_id), None)
            if tag_corners is None or _polygon_min_side_px(tag_corners) < MINIMUM_BASE_TAG_SIDE_PX:
                return None
            det = detect_up(gray, tls.grid, up=board_params.detection_upscale)
            if len(det) < MINIMUM_REFERENCE_TAGS:
                return None
            return (
                time_s,
                np.asarray(tag_corners, dtype=float),
                {int(k): np.asarray(v, dtype=float) for k, v in det.items()},
            )

        with av.open(str(video)) as container, ThreadPoolExecutor(max(1, workers)) as pool:
            stream = container.streams.video[0]
            if (stream.width, stream.height) != (SRC_W, SRC_H):
                raise ValueError(f'base-tag 标定需要 {SRC_W}×{SRC_H} X3 原片：{video}')
            configure_decoder(stream)
            step = max(1, round(float(stream.average_rate or 60.0) / 10.0))
            pending, rows = deque(), []
            for index, frame in enumerate(container.decode(stream)):
                if index % step:
                    continue
                if frame.format.name not in calib_recordings.LUMA_FORMATS or frame.pts is None:
                    raise ValueError(f'{video} 像素格式或时间戳不受支持')
                plane = frame.planes[0]
                half = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)[y:y + h, x:x + w].copy()
                pending.append(pool.submit(detect_obs_2d, (float(frame.pts * frame.time_base), half)))
                if len(pending) >= max(2, workers * 2):
                    rows.append(pending.popleft().result())
            rows.extend(job.result() for job in pending)

        raw_obs_2d = [row for row in rows if row is not None]
        if cache_npz is not None and cache_json is not None and cache_ident is not None:
            try:
                packed_grid = _pack_grid_rows([(r[0], r[2]) for r in raw_obs_2d])
                bt_corners = (
                    np.stack([r[1] for r in raw_obs_2d], axis=0).astype(np.float64)
                    if raw_obs_2d
                    else np.empty((0, 4, 2), dtype=np.float64)
                )
                write_npz_cache(cache_npz, cache_json, cache_ident, bt_corners=bt_corners, **packed_grid)
            except OSError:
                pass

    pp = np.array([kb4.cx, kb4.cy], dtype=float)
    valid: list[tuple[float, np.ndarray, np.ndarray]] = []
    for time_s, tag_corners, det in raw_obs_2d:
        radii = np.linalg.norm(tag_corners - pp, axis=1)
        if float(np.max(radii)) > MAXIMUM_BASE_TAG_RADIUS_PX or _polygon_min_side_px(tag_corners) < MINIMUM_BASE_TAG_SIDE_PX:
            continue
        ids = [i for i in det if i in grid_points]
        if len(ids) < MINIMUM_REFERENCE_TAGS:
            continue
        solved = board_pnp.pnp_from_detections(det, kb4, grid_points, parameters=board_params)
        if solved is None or solved['n_tags'] < MINIMUM_REFERENCE_TAGS:
            continue
        valid.append((time_s, solved['T_bc'], np.asarray(tag_corners, dtype=float)))

    if not valid:
        raise ValueError(
            f'观测相机录像 {video.name} 未同时检出 AprilGrid（>= {MINIMUM_REFERENCE_TAGS} 个标签）与 base_tag ID={tag_id}'
        )
    return valid


def _static_edge_margin_s(duration_s: float) -> float:
    if duration_s < STATIC_EDGE_TRIM_MIN_DURATION_S:
        return 0.0
    return min(STATIC_EDGE_TRIM_MAX_S, duration_s * STATIC_EDGE_TRIM_FRACTION)


def _select_static_target_poses(
    target_times: np.ndarray,
    target_poses: Sequence[np.ndarray],
    imu_info: tuple[np.ndarray, np.ndarray, float] | None,
) -> list[np.ndarray]:
    """剔除首尾按键抖动区间与 IMU 消震/触碰高角速度帧，仅保留平稳静置帧用于静态位姿聚合。"""
    n_poses = len(target_poses)
    if n_poses <= MINIMUM_STATIC_TARGET_FRAMES or len(target_times) != n_poses:
        return list(target_poses)

    if imu_info is not None and len(imu_info[0]) >= 2:
        clip_start, clip_end = float(imu_info[0][0]), float(imu_info[0][-1])
    else:
        clip_start, clip_end = float(target_times[0]), float(target_times[-1])

    indices = list(range(n_poses))
    margin_s = _static_edge_margin_s(clip_end - clip_start)
    if margin_s > 0.0:
        interior = [
            idx for idx in indices
            if clip_start + margin_s <= float(target_times[idx]) <= clip_end - margin_s
        ]
        if len(interior) >= MINIMUM_STATIC_TARGET_FRAMES:
            indices = interior

    if imu_info is not None and imu_info[2] < STATIC_GYRO_P95_DEG_S:
        imu_t, imu_gyro_deg_s, _ = imu_info
        quiet: list[int] = []
        for idx in indices:
            t_frame = float(target_times[idx])
            lo = int(np.searchsorted(imu_t, t_frame - STATIC_FRAME_GYRO_HALF_WINDOW_S, side='left'))
            hi = int(np.searchsorted(imu_t, t_frame + STATIC_FRAME_GYRO_HALF_WINDOW_S, side='right'))
            if hi > lo:
                peak_gyro = float(np.max(imu_gyro_deg_s[lo:hi]))
            else:
                peak_gyro = float(np.interp(t_frame, imu_t, imu_gyro_deg_s))
            if peak_gyro <= STATIC_GYRO_P95_DEG_S:
                quiet.append(idx)
        if len(quiet) >= MINIMUM_STATIC_TARGET_FRAMES:
            indices = quiet

    return [target_poses[idx] for idx in indices]


def _read_imu_gyro_deg_s(video: Path) -> tuple[np.ndarray, np.ndarray, float] | None:
    try:
        imu = imu_reader.read_imu_and_meta(video)
    except (OSError, ValueError, RuntimeError):
        return None
    t_s = np.asarray(imu['t_s'], dtype=float)
    gyro_deg_s = np.degrees(np.linalg.norm(np.asarray(imu['gyr'], dtype=float), axis=1))
    if not len(gyro_deg_s):
        return None
    # Trim up to 1.5 s from both ends so physical start/stop button presses on a 6–20 s
    # stationary clip do not falsely trip the static P95 gyro check.
    duration_s = float(t_s[-1] - t_s[0]) if len(t_s) >= 2 else 0.0
    margin_s = _static_edge_margin_s(duration_s)
    if margin_s > 0.0:
        interior = gyro_deg_s[(t_s >= t_s[0] + margin_s) & (t_s <= t_s[-1] - margin_s)]
        summary_samples = interior if len(interior) >= 10 else gyro_deg_s
    else:
        summary_samples = gyro_deg_s
    return t_s, gyro_deg_s, float(np.percentile(summary_samples, 95))


def _filter_observer_blur_frames(
    observer_frames: list[tuple[float, np.ndarray, np.ndarray]],
    obs_imu_info: tuple[np.ndarray, np.ndarray, float] | None,
    *,
    max_gyro_deg_s: float = OBSERVER_MAX_GYRO_DEG_S,
    minimum_keep: int = MINIMUM_INLIER_FRAMES,
) -> tuple[list[tuple[float, np.ndarray, np.ndarray]], int]:
    """Filter out handheld observer motion-blur frames when sufficient calm frames exist."""
    if obs_imu_info is None or len(observer_frames) <= minimum_keep:
        return observer_frames, 0
    imu_t, imu_gyro_deg_s, _ = obs_imu_info
    if not len(imu_t):
        return observer_frames, 0
    calm: list[tuple[float, np.ndarray, np.ndarray]] = []
    for row in observer_frames:
        t_frame = float(row[0])
        lo = int(np.searchsorted(imu_t, t_frame - OBSERVER_GYRO_HALF_WINDOW_S, side='left'))
        hi = int(np.searchsorted(imu_t, t_frame + OBSERVER_GYRO_HALF_WINDOW_S, side='right'))
        if hi > lo:
            local_gyro = float(np.mean(imu_gyro_deg_s[lo:hi]))
        else:
            local_gyro = float(np.interp(t_frame, imu_t, imu_gyro_deg_s))
        if local_gyro <= max_gyro_deg_s:
            calm.append(row)
    if len(calm) >= minimum_keep:
        return calm, len(observer_frames) - len(calm)
    return observer_frames, 0


def _read_cam_time_offset_s(json_path: Path) -> float:
    measured = calibration_assets.read_basalt(Path(json_path))
    return float(measured['cam_time_offset_ns']) * 1e-9


def _interpolate_target_pose_at(
    target_times: np.ndarray,
    target_poses: Sequence[np.ndarray],
    query_time_s: float,
) -> np.ndarray | None:
    """Interpolate target camera pose in SE(3) across adjacent <=160ms board sightings,
    eliminating +-50ms staircase error in dynamic pairing mode."""
    if not len(target_times):
        return None
    pos = int(np.searchsorted(target_times, query_time_s))
    for cand in (pos - 1, pos):
        if 0 <= cand < len(target_times) and abs(float(target_times[cand]) - query_time_s) <= 1e-6:
            return target_poses[cand]
    if 0 < pos < len(target_times):
        t_left = float(target_times[pos - 1])
        t_right = float(target_times[pos])
        if t_right - t_left <= DYNAMIC_INTERP_MAX_SPAN_S + 1e-9:
            pair_times = np.array([t_left, t_right], dtype=float)
            pair_poses = np.stack([target_poses[pos - 1], target_poses[pos]], axis=0)
            return validate_transform(resample_pose_series(pair_times, pair_poses, np.array([query_time_s]))[0])
    best_idx = None
    best_dt = float('inf')
    for cand in (pos - 1, pos):
        if 0 <= cand < len(target_times):
            dt = abs(float(target_times[cand]) - query_time_s)
            if dt <= DYNAMIC_PAIR_MAX_DT_S and dt < best_dt:
                best_dt = dt
                best_idx = cand
    return target_poses[best_idx] if best_idx is not None else None


def identify_static_target_role(
    video_a: Path,
    video_b: Path,
    *,
    moving_threshold_deg_s: float = MOVING_GYRO_P95_DEG_S,
) -> tuple[Path, Path, bool, tuple[float | None, float | None]]:
    """按 IMU 角速度 P95 自动区分静止目标相机（放桌上）与运动观测相机（绕圈拍）。

    返回 ``(target_video, observer_video, swapped, (target_p95_deg_s, observer_p95_deg_s))``。
    仅当一段明显静止（< STATIC_GYRO_P95_DEG_S）且另一段明显运动（>= moving_threshold_deg_s）时才判定交换；
    否则保持传入顺序不变（兼容动态模式及无 IMU 的测试输入）。
    """
    info_a = _read_imu_gyro_deg_s(video_a)
    info_b = _read_imu_gyro_deg_s(video_b)
    p95_a = info_a[2] if info_a is not None else None
    p95_b = info_b[2] if info_b is not None else None
    if p95_a is not None and p95_b is not None:
        if p95_b < STATIC_GYRO_P95_DEG_S and p95_a >= moving_threshold_deg_s:
            return video_b, video_a, True, (p95_b, p95_a)
        if p95_a < STATIC_GYRO_P95_DEG_S and p95_b >= moving_threshold_deg_s:
            return video_a, video_b, False, (p95_a, p95_b)
    return video_a, video_b, False, (p95_a, p95_b)


def _estimate_observer_to_target_offset_s(target_video: Path, observer_video: Path) -> dict:
    try:
        pair = kiwi.RecordingPair.read(target_video, observer_video, parameters=sync_config.load('kiwi'))
        estimate = pair.estimate()
    except (AudioSyncError, OSError, ValueError, RuntimeError) as error:
        raise ValueError(
            f'动态模式下 E 段双机音频时间同步失败（{error}）；'
            '为避免匀速运动把时钟误差伪装为刚性外参平移，拒绝回退至 0 偏移，请静态录制 E 段或保证双机录音可同步'
        ) from error
    offset_s = -float(estimate.other_started_later_s)
    mode = str(getattr(estimate, 'method', '') or '').strip()
    if not math.isfinite(offset_s) or not mode or mode == 'timestamp_nearest_fallback':
        raise ValueError(f'动态模式下 E 段同步结果不可靠（mode={mode!r}, offset_s={offset_s!r}），拒绝继续验收')
    quality: dict[str, float | None] = {}
    for field in ('peak_ratio', 'peak_value', 'coarse_offset_s', 'sample_rate_hz'):
        val = getattr(estimate, field, None)
        if isinstance(val, (int, float)) and math.isfinite(val):
            quality[field] = float(val)
    # other_started_later_s > 0 表示同一事件在 observer 本地时间更晚，故 t_target = t_observer - other_started_later_s
    return dict(
        offset_s=offset_s,
        mode=mode,
        degraded=False,
        quality=quality,
    )


def resolve_calibration_json(
    path: Path,
    *,
    expected_serial: str | None = None,
    expected_lens: str = 'front',
) -> tuple[Path, str]:
    """解析标定 JSON 或标定结果目录，校验 1920 KB4 与可选设备身份，返回 (json_path, calib_id)。"""
    import json
    from umi.infra.provenance import file_hash

    resolved = Path(path).expanduser().resolve()
    json_path = calibration_assets.calibration_path(resolved) if resolved.is_dir() else resolved
    if not json_path.is_file():
        raise ValueError(f'找不到相机标定文件：{json_path}')
    calibration_assets.read_basalt(json_path)
    raw = json.loads(json_path.read_text(encoding='utf-8'))
    if isinstance(raw, dict):
        if expected_serial and raw.get('camera_serial') and raw['camera_serial'] != expected_serial:
            raise ValueError(
                f'标定文件 {json_path} 属于相机 {raw["camera_serial"]}，与录像序列号 {expected_serial} 不一致'
            )
        if expected_lens and raw.get('lens') and raw['lens'] != expected_lens:
            raise ValueError(
                f'标定文件 {json_path} 镜头为 {raw["lens"]}，需要 {expected_lens}'
            )
    manifest_path = json_path.with_name('manifest.json')
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if expected_serial and manifest.get('camera_serial') and manifest['camera_serial'] != expected_serial:
            raise ValueError(
                f'标定文件 {json_path} 属于相机 {manifest["camera_serial"]}，与录像序列号 {expected_serial} 不一致'
            )
        if expected_lens and manifest.get('lens') and manifest['lens'] != expected_lens:
            raise ValueError(
                f'标定文件 {json_path} 镜头为 {manifest["lens"]}，需要 {expected_lens}'
            )
    return json_path, file_hash(json_path)[:12]


def _load_target_calibration(
    serial: str,
    *,
    target_front_calib_path: Path | None = None,
) -> tuple[str, Kb4Model, Path]:
    """返回 (target_calibration_id, target_front_kb4, target_json_path)。"""
    if target_front_calib_path is not None:
        front_json, front_id = resolve_calibration_json(
            target_front_calib_path, expected_serial=serial, expected_lens='front'
        )
        return front_id, board_pnp.read_kb4(front_json), front_json
    front_record = registry.get(serial)
    front_json = Path(front_record['json'])
    return front_record['calibration_version'], board_pnp.read_kb4(front_json), front_json


def _extract_e_pair_frames(
    target_video: Path,
    observer_video: Path,
    *,
    tag_id: int,
    target_grid_kb4: Kb4Model,
    observer_kb4_model: Kb4Model,
    grid_points: np.ndarray,
    board_params,
    worker_count: int,
    imu_info,
    e_cache_dir: Path | None,
    parallel: bool,
):
    if parallel:
        tgt_workers = max(1, worker_count // 3)
        obs_workers = max(1, worker_count - tgt_workers)
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix='e-extract') as pair_pool:
            tgt_future = pair_pool.submit(
                _extract_target_poses, target_video, lens='front', kb4=target_grid_kb4,
                grid_points=grid_points, board_params=board_params, workers=tgt_workers,
                imu_info=imu_info, cache_dir=e_cache_dir,
            )
            obs_future = pair_pool.submit(
                _extract_observer_frames, observer_video, tag_id=tag_id, kb4=observer_kb4_model,
                grid_points=grid_points, board_params=board_params, workers=obs_workers, cache_dir=e_cache_dir,
            )
            return tgt_future.result(), obs_future.result()
    target_result = _extract_target_poses(
        target_video, lens='front', kb4=target_grid_kb4, grid_points=grid_points,
        board_params=board_params, workers=worker_count, imu_info=imu_info, cache_dir=e_cache_dir,
    )
    observer_frames_raw = _extract_observer_frames(
        observer_video, tag_id=tag_id, kb4=observer_kb4_model, grid_points=grid_points,
        board_params=board_params, workers=worker_count, cache_dir=e_cache_dir,
    )
    return target_result, observer_frames_raw


def _pair_e_observations(
    target_video: Path,
    observer_video: Path,
    target_times: np.ndarray,
    target_front_poses: np.ndarray,
    observer_frames: list,
    *,
    imu_info,
    obs_imu_info,
    target_cam_toff_s: float,
    observer_cam_toff_s: float,
    target_gyro_p95_deg_s: float | None,
    independent_sync: tuple[float, str] | None = None,
) -> tuple[list[BaseTagFrameObservation], dict, bool, float]:
    static_candidates = _select_static_target_poses(target_times, target_front_poses, imu_info)
    static_pose, target_translation_std_m = aggregate_static_pose(static_candidates)
    is_static = (
        target_translation_std_m < STATIC_TRANSLATION_STD_M
        and (target_gyro_p95_deg_s is None or target_gyro_p95_deg_s < STATIC_GYRO_P95_DEG_S)
    )
    if is_static:
        observations = [
            BaseTagFrameObservation(time_s, static_pose, T_grid_obs, corners_px)
            for time_s, T_grid_obs, corners_px in observer_frames
        ]
        sync_info = dict(
            mode='static_target_pose',
            offset_s=0.0,
            cam_toff_diff_s=0.0,
            degraded=False,
            quality={},
        )
        return observations, sync_info, True, target_translation_std_m

    if independent_sync is not None:
        sync_offset_raw, sync_mode_raw = independent_sync
        if not math.isfinite(sync_offset_raw) or not str(sync_mode_raw).strip() or sync_mode_raw == 'timestamp_nearest_fallback':
            raise ValueError(f'显式独立时间基准无效（mode={sync_mode_raw!r}）')
        sync_info = dict(
            mode=str(sync_mode_raw).strip(),
            offset_s=float(sync_offset_raw),
            degraded=False,
            quality={'independent_reference': True},
        )
    else:
        sync_info = _estimate_observer_to_target_offset_s(target_video, observer_video)
    if sync_info.get('degraded') or sync_info.get('mode') == 'timestamp_nearest_fallback':
        raise ValueError('动态模式下 E 段同步发生退化，拒绝在无可靠时间基准下求解外参')

    sync_offset_s = float(sync_info['offset_s'])
    # 视频帧时间戳使用容器 PTS；若各相机内参标定了不同的 IMU–相机时偏，则按既有约定叠加其差值。
    # 请用真实物理同步事件验证音频与 PTS 时钟基准后再变更此偏移公式。
    cam_toff_diff_s = observer_cam_toff_s - target_cam_toff_s
    sync_info['cam_toff_diff_s'] = cam_toff_diff_s
    sync_info['target_cam_toff_s'] = target_cam_toff_s
    sync_info['observer_cam_toff_s'] = observer_cam_toff_s
    observations: list[BaseTagFrameObservation] = []
    for time_s, T_grid_obs, corners_px in observer_frames:
        target_time_s = time_s + sync_offset_s + cam_toff_diff_s
        interp_target_pose = _interpolate_target_pose_at(target_times, target_front_poses, target_time_s)
        if interp_target_pose is None:
            continue
        if imu_info is not None:
            imu_t, imu_gyro_deg_s, _ = imu_info
            if float(np.interp(target_time_s, imu_t, imu_gyro_deg_s)) > DYNAMIC_MAX_GYRO_DEG_S:
                continue
        observations.append(BaseTagFrameObservation(time_s, interp_target_pose, T_grid_obs, corners_px))
    if not observations:
        raise ValueError('动态模式下双机时间配对失败或运动角速度过高，无有效配对观测帧')
    return observations, sync_info, False, target_translation_std_m


def calibrate_from_paths(
    *,
    target_video: Path,
    observer_video: Path,
    tag_id: int,
    base_tag_size_mm: float,
    grid_tag_size_mm: float = 24.0,
    target_calib_path: Path | None = None,
    observer_calib_path: Path | None = None,
    output_path: Path,
    report_path: Path | None = None,
    workers: int | None = None,
    board_params=None,
    parallel: bool = True,
) -> tuple[dict, dict]:
    """执行 E 段 / 独立 base-tag 标定并写出外参 JSON 与诊断报告，返回 (document, report)。"""
    target_video = Path(target_video).expanduser().resolve()
    observer_video = Path(observer_video).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    report_path = (
        Path(report_path).expanduser().resolve()
        if report_path is not None
        else output_path.with_name(f'{output_path.stem}_report.json')
    )
    tag_id, base_tag_size_mm, grid_tag_size_mm = int(tag_id), float(base_tag_size_mm), float(grid_tag_size_mm)
    if not target_video.is_file():
        raise ValueError(f'目标相机录像不存在：{target_video}')
    if not observer_video.is_file():
        raise ValueError(f'观测相机录像不存在：{observer_video}')
    if not 0 <= tag_id < 100:
        raise ValueError('--tag-id 必须是 0–99 之间的整数')
    if not math.isfinite(base_tag_size_mm) or base_tag_size_mm <= 0:
        raise ValueError('--base-tag-size-mm 必须是有限正毫米数')
    if not math.isfinite(grid_tag_size_mm) or grid_tag_size_mm <= 0:
        raise ValueError('--tag-size-mm 必须是有限正毫米数')

    worker_count = calib_recordings.n_workers(workers)
    target_serial = registry.read_insv_serial(target_video)
    observer_serial = registry.read_insv_serial(observer_video)
    if target_serial == observer_serial:
        raise ValueError(f'目标相机与观测相机不能是同一台相机（序列号均为 {target_serial}）')

    target_calib_id, target_grid_kb4, target_json = _load_target_calibration(
        target_serial, target_front_calib_path=target_calib_path
    )
    if observer_calib_path is not None:
        observer_json, observer_calib_id = resolve_calibration_json(
            observer_calib_path, expected_serial=observer_serial, expected_lens='front'
        )
    else:
        observer_record = registry.get(observer_serial)
        observer_json = Path(observer_record['json'])
        observer_calib_id = observer_record['calibration_version']
    observer_kb4_model = board_pnp.read_kb4(observer_json)
    target_cam_toff_s = _read_cam_time_offset_s(target_json)
    observer_cam_toff_s = _read_cam_time_offset_s(observer_json)

    grid = calib_inputs.load_board(grid_tag_size_mm)
    grid_points = board_pnp.grid_points_3d(grid)
    board_params = board_params if board_params is not None else config_loader.load('calibration').values.board

    runtime.console.write(
        f'目标相机 {target_serial} (front) ← 观测相机 {observer_serial} (front)，base_tag ID={tag_id} ({base_tag_size_mm:g} mm)'
    )
    imu_info = _read_imu_gyro_deg_s(target_video)
    obs_imu_info = _read_imu_gyro_deg_s(observer_video)
    target_gyro_p95_deg_s = imu_info[2] if imu_info is not None else None
    observer_gyro_p95_deg_s = obs_imu_info[2] if obs_imu_info is not None else None

    (target_times, target_front_poses), observer_frames_raw = _extract_e_pair_frames(
        target_video, observer_video, tag_id=tag_id, target_grid_kb4=target_grid_kb4,
        observer_kb4_model=observer_kb4_model, grid_points=grid_points, board_params=board_params,
        worker_count=worker_count, imu_info=imu_info,
        e_cache_dir=_resolve_e_cache_dir(target_video, output_path), parallel=parallel,
    )
    observer_frames, observer_blur_filtered = _filter_observer_blur_frames(observer_frames_raw, obs_imu_info)
    observations, sync_info, is_static, target_translation_std_m = _pair_e_observations(
        target_video, observer_video, target_times, target_front_poses, observer_frames,
        imu_info=imu_info, obs_imu_info=obs_imu_info,
        target_cam_toff_s=target_cam_toff_s, observer_cam_toff_s=observer_cam_toff_s,
        target_gyro_p95_deg_s=target_gyro_p95_deg_s,
    )
    sync_mode = str(sync_info['mode'])
    sync_offset_s = float(sync_info['offset_s'])
    sync_degraded = bool(sync_info['degraded'])
    cam_toff_diff_s = float(sync_info.get('cam_toff_diff_s', 0.0))
    sync_quality = dict(sync_info.get('quality') or {})

    solved = solve_base_tag_extrinsic(observations, observer_kb4_model, base_tag_size_mm / 1000.0)
    T_camera_base_tag = solved['T_camera_base_tag']

    document = {
        'kind': 'umi_base_tag_camera_extrinsic',
        'schema_version': 1,
        'status': 'CALIBRATED',
        'units': 'metres',
        'camera_serial': target_serial,
        'tag_id': tag_id,
        'tag_size_mm': base_tag_size_mm,
        'dictionary': 'DICT_4X4_100',
        'T_camera_base_tag': {'R_rows': T_camera_base_tag[:3, :3].tolist(), 't_m': T_camera_base_tag[:3, 3].tolist()},
        'provenance': {
            'target_calibration_id': target_calib_id,
            'observer_serial': observer_serial,
            'observer_calibration_id': observer_calib_id,
            'target_static': is_static,
            'sync_mode': sync_mode,
            'sync_offset_s': sync_offset_s,
            'sync_degraded': sync_degraded,
            'sync_quality': sync_quality,
            'cam_toff_diff_s': cam_toff_diff_s,
            'inlier_frames': solved['inlier_frames'],
            'reprojection_rms_px': round(solved['reprojection_rms_px'], 4),
            'reprojection_rms_mm': round(solved['reprojection_rms_mm'], 4),
            'translation_mad_mm': round(solved['translation_mad_mm'], 4),
            'rotation_mad_deg': round(solved['rotation_mad_deg'], 4),
        },
    }
    report = {
        'kind': 'umi_base_tag_calibration_report',
        'schema_version': 1,
        'status': 'PASS',
        'target_video': str(target_video),
        'observer_video': str(observer_video),
        'target_serial': target_serial,
        'target_lens': 'front',
        'observer_serial': observer_serial,
        'tag_id': tag_id,
        'tag_size_mm': base_tag_size_mm,
        'grid_tag_size_mm': grid_tag_size_mm,
        'sync_mode': sync_mode,
        'sync_offset_s': sync_offset_s,
        'sync_degraded': sync_degraded,
        'sync_quality': sync_quality,
        'cam_toff_diff_s': cam_toff_diff_s,
        'target_static': is_static,
        'target_valid_grid_frames': len(target_front_poses),
        'target_translation_std_mm': round(target_translation_std_m * 1000.0, 4),
        'target_gyro_p95_deg_s': round(target_gyro_p95_deg_s, 4) if target_gyro_p95_deg_s is not None else None,
        'observer_gyro_p95_deg_s': round(observer_gyro_p95_deg_s, 4) if observer_gyro_p95_deg_s is not None else None,
        'observer_valid_frames': len(observer_frames),
        'observer_blur_filtered_frames': observer_blur_filtered,
        'paired_observations': len(observations),
        'inlier_frames': solved['inlier_frames'],
        'viewpoint_span_deg': round(solved['viewpoint_span_deg'], 3),
        'parallax_span_deg': round(solved['parallax_span_deg'], 3),
        'observer_median_tag_distance_mm': round(solved['observer_median_tag_distance_mm'], 2),
        'reprojection_rms_px': round(solved['reprojection_rms_px'], 4),
        'reprojection_p95_px': round(solved['reprojection_p95_px'], 4),
        'reprojection_rms_mm': round(solved['reprojection_rms_mm'], 4),
        'reprojection_p95_mm': round(solved['reprojection_p95_mm'], 4),
        'translation_median_dev_mm': round(solved['translation_median_dev_mm'], 4),
        'rotation_median_dev_deg': round(solved['rotation_median_dev_deg'], 4),
        'translation_mad_mm': round(solved['translation_mad_mm'], 4),
        'rotation_mad_deg': round(solved['rotation_mad_deg'], 4),
        'output_file': str(output_path),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, document)
    write_json(report_path, report)
    runtime.console.write(
        f'标定完成（{sync_mode}）：内点 {solved["inlier_frames"]} 帧，张角 {solved["viewpoint_span_deg"]:.1f}°'
        f'（视差 {solved["parallax_span_deg"]:.1f}°，距离 {solved["observer_median_tag_distance_mm"] / 10.0:.1f} cm），'
        f'重投影 RMS {solved["reprojection_rms_px"]:.3f} px（{solved["reprojection_rms_mm"]:.2f} mm），已写入 {output_path}',
        state='通过',
    )
    return document, report


def _resolve_video_pair(args) -> tuple[Path, Path]:
    paths = [Path(p).expanduser().resolve() for p in args.inputs]
    if len(paths) == 1 and paths[0].is_dir():
        videos = sorted(p for p in paths[0].iterdir() if p.is_file() and p.suffix.lower() == '.insv')
        if len(videos) != 2:
            raise ValueError(f'{paths[0]} 中有 {len(videos)} 个 .insv，E 段目录需要正好 2 个')
        return videos[0], videos[1]
    if len(paths) == 2:
        return paths[0], paths[1]
    raise ValueError('base-tag 需要传入 1 个包含 2 个 .insv 的 E/ 目录，或 2 个 .insv 文件')


def detect_base_tag_id(observer_video: Path, candidate_ids: tuple[int, ...], *, max_frames: int = 30) -> int:
    """Auto-detect the unique base_tag ID visible in ``observer_video`` from ``candidate_ids``."""
    ids_tuple = tuple(sorted({int(i) for i in candidate_ids}))
    if not ids_tuple:
        raise ValueError('缺少候选 base_tag ID，请显式传入 --tag-id')
    if len(ids_tuple) == 1:
        return ids_tuple[0]

    crop_x, crop_y, crop_w, crop_h = crop_xywh(LENS_HALF['front'])

    def _read_frames(nonkey_only: bool, stride: int, hard_cap: int) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        with av.open(str(observer_video)) as container:
            stream = container.streams.video[0]
            if nonkey_only:
                stream.codec_context.skip_frame = 'NONKEY'
            configure_decoder(stream)
            for idx, frame in enumerate(container.decode(stream)):
                if idx % stride != 0:
                    continue
                y_plane = frame.planes[0]
                gray = np.frombuffer(y_plane, np.uint8).reshape(y_plane.height, y_plane.line_size)[
                    crop_y : crop_y + crop_h, crop_x : crop_x + crop_w
                ].copy()
                out.append(gray)
                if len(out) >= hard_cap:
                    break
        return out

    frames = _read_frames(True, 1, max(max_frames * 4, 120))
    if len(frames) < 5:
        frames = _read_frames(False, 30, max(max_frames * 4, 120))
    if len(frames) > max_frames:
        indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[int(i)] for i in indices]

    detector = PosterDetector(
        DetectionSettings(
            border_bits=1,
            ids=ids_tuple,
            dictionary='DICT_4X4_100',
            lens='front',
            minimum_side_px=MINIMUM_BASE_TAG_SIDE_PX,
            max_radius_half_px=MAXIMUM_BASE_TAG_RADIUS_PX,
            minimum_decision_margin=MINIMUM_DECISION_MARGIN,
            thin_border_fallback=True,
        )
    )
    counts: dict[int, int] = {tag_id: 0 for tag_id in ids_tuple}
    for gray in frames:
        found, _, _ = detector.detect(gray)
        for tag_id in {int(found_id) for found_id, _ in found if int(found_id) in counts}:
            counts[tag_id] += 1

    ranked = sorted(((count, tag_id) for tag_id, count in counts.items() if count > 0), reverse=True)
    if not ranked:
        raise ValueError(
            f'未在观测录像 {observer_video.name} 中检出 gripper.yaml 候选 base_tag {list(ids_tuple)}，'
            '请确认标签清晰可见或显式传入 --tag-id'
        )
    top_count, top_id = ranked[0]
    if len(ranked) >= 2 and ranked[1][0] >= 3 and ranked[1][0] >= 0.25 * top_count:
        detail = '、'.join(f'ID {tid}({cnt}帧)' for cnt, tid in ranked)
        raise ValueError(f'观测录像中同时检出多个候选 base_tag（{detail}），无法自动唯一识别，请显式传入 --tag-id')
    return int(top_id)


def run(args) -> int:
    target_video, observer_video = _resolve_video_pair(args)
    target_video, observer_video, swapped, (target_p95, observer_p95) = identify_static_target_role(
        target_video, observer_video
    )
    if swapped:
        runtime.console.write(
            f'已按 IMU 自动识别角色：目标相机（静止，角速度 P95={target_p95:.2f}°/s）= {target_video.name}；'
            f'观测相机（运动，P95={observer_p95:.2f}°/s）= {observer_video.name}'
        )
    tag_id = getattr(args, 'tag_id', None)
    base_tag_size_mm = getattr(args, 'base_tag_size_mm', None)
    if tag_id is None or base_tag_size_mm is None:
        candidate_ids, default_size_mm = calib_inputs.load_default_base_tag_config()
        if base_tag_size_mm is None:
            base_tag_size_mm = default_size_mm
        if tag_id is None:
            tag_id = (
                candidate_ids[0]
                if len(candidate_ids) == 1
                else detect_base_tag_id(observer_video, candidate_ids)
            )
            runtime.console.write(
                f'已从观测录像自动识别 base_tag ID={int(tag_id)}（尺寸 {float(base_tag_size_mm):g} mm，来自 gripper.yaml）'
            )
    raw_grid_size = getattr(args, 'tag_size_mm', None)
    grid_tag_size_mm = float(raw_grid_size) if raw_grid_size is not None else calib_inputs.default_tag_size_mm()
    out_arg = getattr(args, 'out', None)
    output_path = Path(out_arg).expanduser().resolve() if out_arg is not None else (target_video.parent / 'base_tag_extrinsic.json')

    document, _ = calibrate_from_paths(
        target_video=target_video,
        observer_video=observer_video,
        tag_id=int(tag_id),
        base_tag_size_mm=float(base_tag_size_mm),
        grid_tag_size_mm=grid_tag_size_mm,
        output_path=output_path,
        workers=getattr(args, 'workers', None),
    )
    if getattr(args, 'install', False):
        installed = registry.register_base_tag(output_path, camera_serial=document['camera_serial'])
        runtime.console.write(
            f"已更新当前标定：相机 {installed['serial']}；base_tag (ID={installed['tag_id']}, 版本 {installed['version']})",
            state='完成',
        )
    return 0
