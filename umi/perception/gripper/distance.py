"""双标签三维测距流程：检测、几何缓存、任务时间对齐与报告。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from umi.core.frame import CROP, SRC_H, VALID_TAG_DISTANCE_SOURCES, validate_roi
from umi.infra import provenance as artifact_identity
from umi.infra.cache import is_current, mark_used, read_npz_cache, write_npz_cache
from umi.perception.video.decode import ScanProgress, VideoDecode
from umi.perception.gripper import default_tag_roi, detection, recovery
from umi.perception.gripper.sampling import ProgressCallback, SampledDetectionCache

RECOVERY_RECIPE = recovery.RECIPE
_SYMMETRY_MIN_PAIRS = 10
_SYMMETRY_MAX_FIT_RMSE_MM = 2.0
_SYMMETRY_MAX_LATERAL_DEV_MM = 20.0


@dataclass(frozen=True)
class TagPoseQuality:
    max_reprojection_error_px: float
    max_center_ambiguity_mm: float

    def __post_init__(self) -> None:
        for threshold in (self.max_reprojection_error_px, self.max_center_ambiguity_mm):
            if not np.isfinite(threshold) or threshold <= 0:
                raise ValueError('夹爪标签测距质量门限必须为正')


class _RequiredTagMeasurement(TypedDict):
    tag_sizes_mm: dict[str, float]


class TagMeasurement(_RequiredTagMeasurement, total=False):
    closed_mm: float
    open_mm: float


@dataclass(frozen=True)
class TagDistanceRequest:
    video: Path
    recording_sha256: str
    measurement: TagMeasurement
    measurement_sha256: str
    camera: dict
    camera_sha256: str
    video_times_s: NDArray[np.float64]
    episode_offset_s: float
    quality: TagPoseQuality
    min_valid_fraction: float = .5
    max_missing_frames: int = 15
    roi_px: tuple[int, int, int, int] = field(default_factory=default_tag_roi)
    detection_times_s: NDArray[np.float64] | None = None
    verified_gap_recovery: bool = False
    full_search_interval: int | None = None
    candidate_limit: int | None = None
    recovery_candidate_limit: int | None = None
    recovery_batch_size: int | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.min_valid_fraction) or not 0 < self.min_valid_fraction <= 1:
            raise ValueError('夹爪标签中心距最低有效比例必须在 (0, 1] 内')
        if type(self.max_missing_frames) is not int or self.max_missing_frames < 0:
            raise ValueError('夹爪标签中心距最大连续缺失帧数必须为非负整数')
        for field_name in ('full_search_interval', 'candidate_limit', 'recovery_candidate_limit', 'recovery_batch_size'):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f'夹爪标签测距 {field_name} 必须为正整数')
        validate_roi(self.roi_px)


@dataclass(frozen=True)
class TagDistanceSeries:
    times_s: NDArray[np.float64]
    distance_mm: NDArray[np.float64]
    source: NDArray[np.str_]
    closure: NDArray[np.float64] | None = None

    @property
    def valid(self) -> NDArray[np.bool_]:
        return _valid_distances(self.distance_mm, self.source)


def normalize_gripper_closure(
    distance_mm: NDArray[np.float64],
    *,
    closed_mm: float,
    open_mm: float,
) -> NDArray[np.float64]:
    """将指尖标签中心距（mm）线性归一化并截断为闭合度 [0.0, 1.0]（0=全开，1=全闭）。"""
    closed, opened = float(closed_mm), float(open_mm)
    if closed >= opened:
        raise ValueError(f'closed_mm（{closed:g}）必须小于 open_mm（{opened:g}）')
    values = np.asarray(distance_mm, dtype=float)
    return np.clip((opened - values) / (opened - closed), 0.0, 1.0)


@dataclass(frozen=True)
class TagDistanceResult:
    samples: TagDistanceSeries
    report: dict


def identity(*, full_search_interval: int | None = None, candidate_limit: int | None = None,
             recovery_candidate_limit: int | None = None, recovery_batch_size: int | None = None) -> dict:
    """测距缓存的检测设置；不含代码或依赖版本。"""
    return dict(
        detector=detection.identity(
            full_search_interval=full_search_interval,
            candidate_limit=candidate_limit,
            recovery_candidate_limit=recovery_candidate_limit,
            recovery_batch_size=recovery_batch_size,
        ),
        border_mode='inner_black_v1',
        single_tag_symmetry='v1',
    )


def prepare_scan(video: Path, cache: Path, recording_sha256: str, query_times_s: np.ndarray, *,
                 decoder: VideoDecode, roi_px: tuple[int, int, int, int],
                 full_search_interval: int | None = None, candidate_limit: int | None = None,
                 recovery_candidate_limit: int | None = None, recovery_batch_size: int | None = None,
                 progress: ProgressCallback | None = None,
                 on_progress: Callable[[ScanProgress], None] | None = None) -> None:
    """为共用解码注册轨迹时刻上的原始角点检测。"""
    SampledDetectionCache.open(
        video, cache, recording_sha256, query_times_s, progress,
        roi_px=roi_px,
        full_search_interval=full_search_interval,
        candidate_limit=candidate_limit,
        recovery_candidate_limit=recovery_candidate_limit,
        recovery_batch_size=recovery_batch_size,
        on_progress=on_progress,
        decoder=decoder,
    )


def measure_tag_distances(request: TagDistanceRequest, cache: Path, *,
            progress: ProgressCallback | None = None, strict: bool = True) -> TagDistanceResult:
    """按输出曝光求三维间距，补检并验收最终序列。"""
    started = time.monotonic()
    detections = _load_samples(request, cache, progress)
    estimator = TagPoseEstimator(request.camera, request.measurement, quality=request.quality)
    inputs = _measurement_inputs(request, detections)
    distances, sources = _load_distances(cache, inputs, detections, estimator)
    valid = _valid_distances(distances, sources)
    symmetry = _fill_single_tag_distances(detections, estimator, distances, sources, valid)

    stop_reason = recovery.recover_conventional(
        detections, estimator.distance, distances, sources, valid,
        min_valid_fraction=request.min_valid_fraction, max_missing_frames=request.max_missing_frames,
        batch_size=request.recovery_batch_size,
        recovery_candidate_limit=request.recovery_candidate_limit,
        full_search_interval=request.full_search_interval,
        progress=progress)
    symmetry_after = _fill_single_tag_distances(detections, estimator, distances, sources, valid)
    symmetry = _merge_symmetry_reports(symmetry, symmetry_after)
    if symmetry is not None and acceptance_report(valid, request)['passed']:
        stop_reason = 'accepted'
    # 几何缓存跟随常规角点的内容；复核角点有自己的缓存和记录。
    inputs['detections'] = dict(detections.hashes)
    _save_distances(cache, inputs, distances, sources)

    verified = None
    if request.verified_gap_recovery:
        verified = recovery.recover_verified(
            detections, estimator.distance, distances, sources, valid,
            stop_reason=stop_reason, max_missing_frames=request.max_missing_frames,
            fingerprint=inputs,
            batch_size=request.recovery_batch_size,
            recovery_candidate_limit=request.recovery_candidate_limit,
            full_search_interval=request.full_search_interval,
            progress=progress)

    return _result(request, detections, inputs, distances, sources, valid, stop_reason, verified,
                   symmetry=symmetry, started=started, progress=progress, strict=strict)


def _load_samples(request: TagDistanceRequest, cache: Path, progress: ProgressCallback | None) -> SampledDetectionCache:
    detector_kwargs = dict(
        roi_px=request.roi_px,
        full_search_interval=request.full_search_interval,
        candidate_limit=request.candidate_limit,
        recovery_candidate_limit=request.recovery_candidate_limit,
        recovery_batch_size=request.recovery_batch_size,
    )
    return SampledDetectionCache.open(
        request.video, cache, request.recording_sha256,
        request.video_times_s, progress,
        quick_source_times_s=request.detection_times_s,
        **detector_kwargs,
    )


def _valid_distances(distances, sources):
    return np.isin(sources, tuple(VALID_TAG_DISTANCE_SOURCES)) & np.isfinite(distances)


def _measurement_inputs(request: TagDistanceRequest, detections: SampledDetectionCache) -> dict:
    code = identity(
        full_search_interval=request.full_search_interval,
        candidate_limit=request.candidate_limit,
        recovery_candidate_limit=request.recovery_candidate_limit,
        recovery_batch_size=request.recovery_batch_size,
    )
    tag_sizes = request.measurement['tag_sizes_mm']
    # 三维毫米距仅取决于标签物理边长，不依赖 closed_mm / open_mm；调整夹爪行程时直接命中测距缓存。
    return dict(
        recording_sha256=request.recording_sha256,
        tag_sizes_sha256=artifact_identity.canonical_hash(tag_sizes),
        camera_sha256=request.camera_sha256,
        measurement=dict(tag_sizes_mm=tag_sizes),
        camera={name: request.camera[name] for name in ('camera_type', 'resolution', 'fx', 'fy', 'cx', 'cy', 'k')},
        policy=asdict(request.quality), roi_px=list(request.roi_px), code=code, detections=dict(detections.hashes))


def _cache_paths(cache: Path, inputs: dict) -> tuple[Path, Path]:
    directory = cache / 'tag_distance' / artifact_identity.canonical_hash(inputs)[:20]
    return directory / 'distances.npz', directory / 'ready.json'


def _load_distances(cache, inputs, detections, estimator):
    path, marker = _cache_paths(cache, inputs)
    saved = read_npz_cache(path, marker, inputs, mismatch='标签三维间距缓存身份或哈希变化')
    if saved is not None:
        arrays, _ = saved
        mark_used(marker.parent)
        return arrays['distance_mm'], arrays['source']

    frame_measurements = [estimator.distance(corners) for corners in detections.corners]
    distances = np.array([value for value, _ in frame_measurements])
    sources = np.array([source for _, source in frame_measurements], dtype='<U32')
    sources[detections.blocked] = 'ambiguous_detection'
    sources[~np.isfinite(detections.native_times_s)] = 'unmatched_time'
    return distances, sources


def _save_distances(cache, inputs, distances, sources):
    path, marker = _cache_paths(cache, inputs)
    if not is_current(marker):
        write_npz_cache(path, marker, inputs, distance_mm=distances, source=sources)


def _result(request, detections, inputs, distances, sources, valid, stop_reason, verified, *,
            symmetry=None, started, progress, strict):
    acceptance = acceptance_report(valid, request)
    closure = None
    if 'closed_mm' in request.measurement and 'open_mm' in request.measurement:
        closure = np.where(
            valid,
            normalize_gripper_closure(
                distances,
                closed_mm=request.measurement['closed_mm'],
                open_mm=request.measurement['open_mm'],
            ),
            np.nan,
        )
    aligned = TagDistanceSeries(np.asarray(request.video_times_s) + request.episode_offset_s,
                                distances, sources, closure=closure)
    source_names, source_counts = np.unique(sources, return_counts=True)
    if verified is not None:
        stop_reason = 'accepted' if acceptance['passed'] else verified.stop_reason
    report = dict(
        measurement='tag_center_distance_3d', units='mm', tag_ids=[0, 1],
        tag_sizes_mm=request.measurement['tag_sizes_mm'], inputs=inputs,
        rows=len(aligned.times_s), valid_fraction=float(valid.mean()),
        sources=dict(zip(source_names.tolist(), source_counts.tolist())), actual_error='not_measured',
        acceptance=acceptance,
        detection=dict(output_frames=len(distances), recovery_attempted=int(detections.attempted.sum()),
                       stop_reason=stop_reason, elapsed_s=time.monotonic() - started))
    if 'closed_mm' in request.measurement and 'open_mm' in request.measurement:
        report['closed_mm'] = float(request.measurement['closed_mm'])
        report['open_mm'] = float(request.measurement['open_mm'])
    if verified is not None:
        report['detection']['verified_gap_recovery'] = verified.gaps
        if verified.short is not None:
            report['detection']['short_gap_recovery'] = verified.short
    if symmetry is not None:
        report['detection']['single_tag_symmetry'] = symmetry
    if progress:
        progress(f'夹爪标签中心距验收：{acceptance["valid_rows"]}/{len(distances)} 帧'
                 f'（{report["valid_fraction"]:.1%}），最长连续缺失 '
                 f'{acceptance["longest_missing_frames"]} 帧，'
                 f'耗时 {report["detection"]["elapsed_s"]:.1f} 秒')
    if strict and not acceptance['passed']:
        raise TagDistanceAcceptanceError(report)
    return TagDistanceResult(aligned, report)


class TagDistanceAcceptanceError(ValueError):
    def __init__(self, report: dict):
        self.report = report
        acceptance = report['acceptance']
        reasons = []
        if report['valid_fraction'] < acceptance['minimum_valid_fraction']:
            reasons.append(f'有效比例 {report["valid_fraction"]:.1%}'
                           f'（{acceptance["valid_rows"]}/{report["rows"]} 帧）'
                           f'低于要求 {acceptance["minimum_valid_fraction"]:.1%}')
        if acceptance['longest_missing_frames'] > acceptance['maximum_missing_frames']:
            start, end = acceptance['longest_missing_interval_s']
            reasons.append(f'连续缺失 {acceptance["longest_missing_frames"]} 帧'
                           f'（录像 {start:.2f}–{end:.2f} 秒）'
                           f'超过上限 {acceptance["maximum_missing_frames"]} 帧')
        super().__init__('夹爪标签中心距验收失败：' + '；'.join(reasons))


def acceptance_report(valid: np.ndarray, request: TagDistanceRequest) -> dict:
    gaps = recovery.missing_runs(valid)
    longest = max(gaps, key=lambda interval: interval[1] - interval[0], default=None)
    longest_frames = int(longest[1] - longest[0]) if longest is not None else 0
    valid_rows = int(valid.sum())
    fraction = valid_rows / len(valid)
    return dict(minimum_valid_fraction=request.min_valid_fraction, valid_rows=valid_rows,
                maximum_missing_frames=request.max_missing_frames, longest_missing_frames=longest_frames,
                longest_missing_interval_s=[float(request.video_times_s[longest[0]]),
                                           float(request.video_times_s[longest[1] - 1])] if longest is not None else None,
                overlong_gaps=[dict(start_row=int(begin), end_row=int(end - 1), frames=int(end - begin),
                                    video_interval_s=[float(request.video_times_s[begin]), float(request.video_times_s[end - 1])])
                               for begin, end in gaps if end - begin > request.max_missing_frames],
                passed=fraction >= request.min_valid_fraction and longest_frames <= request.max_missing_frames)


class TagPoseEstimator:
    def __init__(self, camera: dict, measurement: dict, *, quality: TagPoseQuality) -> None:
        if camera.get('camera_type') != 'kb4' or camera.get('resolution') != [CROP, CROP]:
            raise ValueError(f'标签三维间距需要已标定的 {CROP}×{CROP} KB4 工作镜头参数')
        self.camera_matrix = np.array([[camera['fx'], 0., camera['cx']],
                           [0., camera['fy'], camera['cy']], [0., 0., 1.]])
        self.distortion_coefficients = np.asarray(camera['k'], dtype=float)
        if (self.distortion_coefficients.shape != (4,) or not np.isfinite(self.distortion_coefficients).all() or not np.isfinite(self.camera_matrix).all()
                or self.camera_matrix[0, 0] <= 0 or self.camera_matrix[1, 1] <= 0):
            raise ValueError('标签测距内参无效')
        self.object_corners_m_by_tag = []
        for tag in ('0', '1'):
            side = measurement['tag_sizes_mm'][tag]
            if not np.isfinite(side) or side <= 0:
                raise ValueError('标签边长必须为正')
            # IPPE_SQUARE 约定的角点顺序，对应 ArUco 的左上、右上、右下、左下。
            self.object_corners_m_by_tag.append(np.array([[-1., 1., 0.], [1., 1., 0.],
                                          [1., -1., 0.], [-1., -1., 0.]]) * side / 2000.)
        self.quality = quality

    def centre(self, native: np.ndarray, tag: int) -> tuple[np.ndarray | None, str]:
        import cv2

        if native.shape != (4, 2) or not np.isfinite(native).all():
            return None, 'missing'
        pixels = np.asarray(native, dtype=float) - (SRC_H - CROP) / 2
        if np.any(pixels < 0) or np.any(pixels >= CROP):
            return None, 'outside_calibration'
        contour = pixels.astype(np.float32)
        if (not cv2.isContourConvex(contour) or abs(cv2.contourArea(contour)) < 16
                or np.linalg.norm(np.roll(pixels, 1, axis=0) - pixels, axis=1).min() < 4):
            return None, 'invalid_geometry'
        try:
            normalized = cv2.fisheye.undistortPoints(pixels.reshape(4, 1, 2), self.camera_matrix, self.distortion_coefficients)
            if (not np.isfinite(normalized).all()
                    or np.any(np.arctan(np.linalg.norm(normalized[:, 0], axis=1)) >= np.deg2rad(85))):
                return None, 'outside_calibration'
            objects = self.object_corners_m_by_tag[tag]
            _, rotations, translations, _ = cv2.solvePnPGeneric(
                objects, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            candidates = []
            for rotation, translation in zip(rotations, translations):
                points = objects @ cv2.Rodrigues(rotation)[0].T + translation.ravel()
                if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
                    continue
                projected, _ = cv2.fisheye.projectPoints(objects.reshape(4, 1, 3), rotation, translation, self.camera_matrix, self.distortion_coefficients)
                error = float(np.sqrt(np.mean(np.sum((projected[:, 0] - pixels) ** 2, axis=1))))
                if np.isfinite(error):
                    candidates.append((error, translation.ravel()))
        except cv2.error:
            return None, 'pose_failed'
        if not candidates:
            return None, 'pose_failed'
        candidates.sort(key=lambda candidate: candidate[0])
        error, centre = candidates[0]
        if error > self.quality.max_reprojection_error_px:
            return None, 'high_reprojection_error'
        # 平面标签有两个候选位姿。重投影相近但中心差异明显时，不猜测距离。
        if any(other_error <= error + .25 and np.linalg.norm(other - centre) * 1000 > self.quality.max_center_ambiguity_mm
               for other_error, other in candidates[1:]):
            return None, 'ambiguous_pose'
        return centre, 'two_tags'

    def distance(self, corners: np.ndarray) -> tuple[float, str]:
        centres = []
        for tag in (0, 1):
            centre, status = self.centre(corners[tag], tag)
            if centre is None:
                return float('nan'), status
            centres.append(centre)
        return float(np.linalg.norm(centres[0] - centres[1]) * 1000), 'two_tags'


@dataclass(frozen=True)
class _SymmetryModel:
    """同录像双标签帧拟合出的刚体对称滑轨模型（相机系下，单位 mm）。"""
    mid_mm: NDArray[np.float64]
    axis: NDArray[np.float64]
    perp_med_mm: tuple[NDArray[np.float64], NDArray[np.float64]]
    pair_count: int
    rmse_mm: tuple[float, float]

    def predict(self, centre_m: NDArray[np.float64], tag: int) -> float | None:
        point = np.asarray(centre_m, dtype=float) * 1000.0
        offset = point - self.mid_mm
        along = float(offset @ self.axis)
        signed_half = -along if tag == 0 else along
        if not np.isfinite(signed_half) or signed_half <= 0.0:
            return None
        perp = offset - along * self.axis
        if float(np.linalg.norm(perp - self.perp_med_mm[tag])) > _SYMMETRY_MAX_LATERAL_DEV_MM:
            return None
        return float(2.0 * signed_half)


def _fit_symmetry_model(centres_0_m: list[np.ndarray], centres_1_m: list[np.ndarray]) -> _SymmetryModel | None:
    if len(centres_0_m) < _SYMMETRY_MIN_PAIRS:
        return None
    p0 = np.asarray(centres_0_m, dtype=float) * 1000.0
    p1 = np.asarray(centres_1_m, dtype=float) * 1000.0
    diff = p1 - p0
    d_true = np.linalg.norm(diff, axis=1)
    good = np.isfinite(d_true) & (d_true > 1e-3)
    if int(good.sum()) < _SYMMETRY_MIN_PAIRS:
        return None
    p0, p1, diff, d_true = p0[good], p1[good], diff[good], d_true[good]
    mid = np.median(0.5 * (p0 + p1), axis=0)
    axis = np.median(diff / d_true[:, None], axis=0)
    axis_norm = float(np.linalg.norm(axis))
    if not np.isfinite(axis_norm) or axis_norm <= 0.5:
        return None
    axis = axis / axis_norm
    pred0 = 2.0 * ((mid - p0) @ axis)
    pred1 = 2.0 * ((p1 - mid) @ axis)
    rmse0 = float(np.sqrt(np.mean((pred0 - d_true) ** 2)))
    rmse1 = float(np.sqrt(np.mean((pred1 - d_true) ** 2)))
    if not (np.isfinite(rmse0) and np.isfinite(rmse1)) or max(rmse0, rmse1) > _SYMMETRY_MAX_FIT_RMSE_MM:
        return None
    v0 = p0 - mid
    v1 = p1 - mid
    perp0 = v0 - ((v0 @ axis)[:, None] * axis)
    perp1 = v1 - ((v1 @ axis)[:, None] * axis)
    return _SymmetryModel(
        mid_mm=mid,
        axis=axis,
        perp_med_mm=(np.median(perp0, axis=0), np.median(perp1, axis=0)),
        pair_count=int(len(d_true)),
        rmse_mm=(rmse0, rmse1),
    )


def _fill_single_tag_distances(
    detections: SampledDetectionCache,
    estimator: TagPoseEstimator,
    distances: np.ndarray,
    sources: np.ndarray,
    valid: np.ndarray,
) -> dict | None:
    """用同录像双标签拟合的对称滑轨模型，填补单侧标签被遮挡的帧。"""
    corners = detections.corners
    candidate_mask = ~valid & ~detections.blocked & np.isfinite(detections.native_times_s)
    has_tag0 = np.isfinite(corners[:, 0]).all(axis=(1, 2))
    has_tag1 = np.isfinite(corners[:, 1]).all(axis=(1, 2))
    candidates = np.flatnonzero(candidate_mask & (has_tag0 | has_tag1))
    if not len(candidates):
        return None

    two_tag_rows = np.flatnonzero((sources == 'two_tags') & np.isfinite(distances))
    if len(two_tag_rows) < _SYMMETRY_MIN_PAIRS:
        return None

    centres_0, centres_1 = [], []
    for row in two_tag_rows:
        c0, _ = estimator.centre(corners[row, 0], 0)
        c1, _ = estimator.centre(corners[row, 1], 1)
        if c0 is not None and c1 is not None:
            centres_0.append(c0)
            centres_1.append(c1)

    model = _fit_symmetry_model(centres_0, centres_1)
    if model is None:
        return None

    filled_by_tag = [0, 0]
    for row in candidates:
        c0, _ = estimator.centre(corners[row, 0], 0) if has_tag0[row] else (None, 'missing')
        c1, _ = estimator.centre(corners[row, 1], 1) if has_tag1[row] else (None, 'missing')
        if (c0 is None) == (c1 is None):
            continue
        tag = 0 if c0 is not None else 1
        pred = model.predict(c0 if tag == 0 else c1, tag)
        if pred is None:
            continue
        distances[row] = pred
        sources[row] = f'single_tag_{tag}'
        valid[row] = True
        filled_by_tag[tag] += 1

    total_filled = filled_by_tag[0] + filled_by_tag[1]
    if total_filled == 0:
        return None
    return dict(
        calibration_pairs=model.pair_count,
        fit_rmse_mm=[round(model.rmse_mm[0], 3), round(model.rmse_mm[1], 3)],
        filled_rows=total_filled,
        filled_by_tag={'0': filled_by_tag[0], '1': filled_by_tag[1]},
    )


def _merge_symmetry_reports(first: dict | None, second: dict | None) -> dict | None:
    if first is None:
        return second
    if second is None:
        return first
    by_tag = {
        tag: first['filled_by_tag'][tag] + second['filled_by_tag'][tag]
        for tag in ('0', '1')
    }
    return dict(
        calibration_pairs=second['calibration_pairs'],
        fit_rmse_mm=second['fit_rmse_mm'],
        filled_rows=by_tag['0'] + by_tag['1'],
        filled_by_tag=by_tag,
    )


DEFAULT_CROSSING_GAP_MIN_FRAMES = 10


def detect_gripper_crossing_gaps(
    times: np.ndarray,
    closures: np.ndarray,
    valid: np.ndarray,
    *,
    close_threshold: float = 0.25,
    min_missing_frames: int = DEFAULT_CROSSING_GAP_MIN_FRAMES,
) -> list[dict[str, float | int]]:
    """识别跨越夹爪开闭阈值的连续缺失区间（两端观测分居阈值两侧，插值切变时刻不确定）。"""
    times_arr = np.asarray(times, dtype=float)
    closures_arr = np.asarray(closures, dtype=float)
    valid_arr = np.asarray(valid, dtype=bool)
    count = len(valid_arr)
    if count == 0 or not np.any(valid_arr):
        return []
    gaps: list[dict[str, float | int]] = []
    idx = 0
    while idx < count:
        if valid_arr[idx]:
            idx += 1
            continue
        start = idx
        while idx < count and not valid_arr[idx]:
            idx += 1
        end = idx
        if start > 0 and end < count:
            missing_frames = int(end - start)
            if missing_frames >= min_missing_frames:
                c0 = float(closures_arr[start - 1])
                c1 = float(closures_arr[end])
                if np.isfinite(c0) and np.isfinite(c1):
                    if (c0 < close_threshold <= c1) or (c1 < close_threshold <= c0):
                        t0 = float(times_arr[start - 1])
                        t1 = float(times_arr[end])
                        gaps.append({
                            'start_row': int(start),
                            'end_row': int(end - 1),
                            'missing_frames': missing_frames,
                            'start_s': round(t0, 4),
                            'end_s': round(t1, 4),
                            'duration_s': round(t1 - t0, 4),
                            'start_closure': round(c0, 4),
                            'end_closure': round(c1, 4),
                        })
    return gaps
