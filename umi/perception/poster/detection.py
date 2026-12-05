"""环境海报的原始角点观测与可见性；不假定 ID 排版、不求位姿或融合轨迹。"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np

from umi.core.frame import CROP, FPS_SRC, FPS_TOLERANCE, MAX_FISHEYE_RADIUS_HALF_PX, SRC_H, SRC_W
from umi.core.timing import video_to_imu_seconds
from umi.infra import provenance
from umi.infra.cache import mark_used, read_npz_cache, write_npz_cache
from umi.infra.files import write_json
from umi.perception.video.decode import ScanProgress, VideoDecode

if TYPE_CHECKING:
    from umi.perception.poster.layout import TagBoardLayout

_FOLLOW_MARGIN_PX = 160
_REACQUISITION_MINIMUM_TAGS = 2
_APRILTAG_REFINE_PAD_PX = 24
_MAX_PARALLEL_BLOCK_FRAMES = 64
_LUMA_FORMATS = frozenset({'yuv420p', 'yuvj420p', 'nv12', 'gray'})


def _reacquisition_minimum_tags(settings: DetectionSettings) -> int:
    return min(_REACQUISITION_MINIMUM_TAGS, len(settings.ids))


def _default_detection_workers() -> int:
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or 1
    return max(1, min(8, available // 2))


def _detect_followed_sequence(
    detector: PosterDetector,
    frames: list[tuple[int, float, np.ndarray]],
    full_frame_every: int,
    reacquisition_minimum_tags: int = _REACQUISITION_MINIMUM_TAGS,
) -> list[tuple[int, float, list, int, int]]:
    """Run deterministic ROI-following + full-frame reacquisition on an independent block."""
    results = []
    last_corners: list[np.ndarray] = []
    for local_index, (source_index, timestamp, gray) in enumerate(frames):
        follow = None
        if last_corners and (local_index % full_frame_every):
            points = np.concatenate(last_corners, axis=0)
            margin = _FOLLOW_MARGIN_PX
            follow = (
                int(np.floor(points[:, 0].min() - margin)),
                int(np.floor(points[:, 1].min() - margin)),
                int(np.ceil(points[:, 0].max() + margin + 1)),
                int(np.ceil(points[:, 1].max() + margin + 1)),
            )
        found, duplicate, unknown = detector.detect(gray, roi=follow)
        if follow is not None and len(found) < reacquisition_minimum_tags:
            full_found, full_duplicate, full_unknown = detector.detect(gray, roi=None)
            if len(full_found) > len(found):
                found, duplicate, unknown = full_found, full_duplicate, full_unknown
        last_corners = [points for _, points in found]
        results.append((source_index, timestamp, found, duplicate, unknown))
    return results


def _extract_half_gray(frame, lens: str) -> np.ndarray:
    begin = SRC_H if lens == 'front' else 0
    fmt = getattr(frame, 'format', None)
    if fmt is not None and getattr(fmt, 'name', None) in _LUMA_FORMATS and hasattr(frame, 'planes'):
        plane = frame.planes[0]
        return np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)[:SRC_H, begin:begin + SRC_H].copy()
    return np.ascontiguousarray(frame.to_ndarray(format='gray')[:, begin:begin + SRC_H])


@dataclass(frozen=True)
class DetectionSettings:
    """现有海报的字典与 ID；黑边须由排版确认后显式指定。"""
    border_bits: int
    frame_step: int = 2
    minimum_side_px: float = 0.0
    ids: tuple[int, ...] = tuple(range(12, 89))
    dictionary: str = 'DICT_4X4_100'
    full_frame_every: int = 15
    lens: str = 'rear'
    max_radius_half_px: float = MAX_FISHEYE_RADIUS_HALF_PX
    minimum_decision_margin: float = 8.0
    thin_border_fallback: bool = False

    def __post_init__(self):
        if self.lens not in ('front', 'rear'):
            raise ValueError('标签检测镜头必须是 front/rear')
        if self.dictionary != 'DICT_4X4_100':
            raise ValueError('环境海报当前只支持 DICT_4X4_100')
        if type(self.border_bits) is not int or self.border_bits < 1:
            raise ValueError('border_bits 必须为正整数')
        if type(self.frame_step) is not int or self.frame_step < 1:
            raise ValueError('frame_step 必须为正整数')
        if type(self.full_frame_every) is not int or self.full_frame_every < 1:
            raise ValueError('full_frame_every 必须为正整数')
        if not np.isfinite(self.minimum_side_px) or self.minimum_side_px < 0:
            raise ValueError('minimum_side_px 必须为有限非负数')
        if not np.isfinite(self.max_radius_half_px) or self.max_radius_half_px <= 0:
            raise ValueError('max_radius_half_px 必须为有限正数')
        if not np.isfinite(self.minimum_decision_margin) or self.minimum_decision_margin < 0:
            raise ValueError('minimum_decision_margin 必须为有限非负数')
        if (not self.ids or any(type(i) is not int or not 0 <= i < 100 for i in self.ids)
                or len(set(self.ids)) != len(self.ids)):
            raise ValueError('海报 ID 必须为不重复的 0–99 整数')


@dataclass(frozen=True)
class TagObservations:
    """N 个采样时刻，M 次唯一 ID 观测；像素为所选镜头的原片半幅坐标。

    sample_indices 将 M 次观测关联到 N 个采样帧，不将同帧的多个 ID 当成多个时刻。
    保留标定视场外角点供报告，但 usable=False，后续几何不得使用。
    """
    source_frame_indices: np.ndarray  # (N,) 解码源帧号
    video_times_s: np.ndarray         # (N,) 原片真实 PTS 秒，不含镜头–IMU 偏移
    sample_indices: np.ndarray        # (M,) 对上述 N 个时刻的索引
    tag_ids: np.ndarray               # (M,)
    corners_half_px: np.ndarray       # (M, 4, 2)
    side_px: np.ndarray               # (M,) 最短投影边长
    in_calibrated_crop: np.ndarray    # (M,)
    usable: np.ndarray               # (M,)
    duplicate_ids: np.ndarray         # (N,) 本帧重复的已配置 ID 个数，全部拒绝
    unknown_detections: np.ndarray    # (N,) 未配置 ID 的检测个数

    @property
    def corners_px(self) -> np.ndarray:
        """1920 标定坐标，保留浮点像素中心，不作缩放。"""
        return self.corners_half_px - (SRC_H - CROP) / 2

    def imu_times_s(self, camera_offset_ns: int) -> np.ndarray:
        return video_to_imu_seconds(self.video_times_s[self.sample_indices], camera_offset_ns)

    def with_principal_disc(
        self,
        cx: float,
        cy: float,
        *,
        max_radius_px: float = MAX_FISHEYE_RADIUS_HALF_PX,
        minimum_side_px: float = 0.0,
    ) -> TagObservations:
        """Re-evaluate circular fisheye validity around a calibrated principal point (cx, cy)."""
        if not len(self.tag_ids):
            return self
        edge_margin = 4.0
        in_bounds = ((self.corners_half_px >= edge_margin) & (self.corners_half_px <= SRC_H - edge_margin)).all(axis=(1, 2))
        radii = np.linalg.norm(self.corners_px - np.array([float(cx), float(cy)], dtype=float), axis=2)
        inside = in_bounds & (radii <= float(max_radius_px)).all(axis=1)
        explicitly_culled = self.in_calibrated_crop & (self.side_px >= float(minimum_side_px)) & ~self.usable
        usable = inside & (self.side_px >= float(minimum_side_px)) & ~explicitly_culled
        updated = replace(self, in_calibrated_crop=inside, usable=usable)
        updated.validate()
        return updated

    def validate(self) -> None:
        n, m = len(self.video_times_s), len(self.tag_ids)
        if n == 0 or self.source_frame_indices.shape != (n,) or self.sample_indices.shape != (m,):
            raise ValueError('标签观测时间轴或索引维度无效')
        if (not np.isfinite(self.video_times_s).all() or not np.all(np.diff(self.video_times_s) > 0)
                or not np.all(np.diff(self.source_frame_indices) > 0)
                or np.any(self.source_frame_indices < 0)):
            raise ValueError('标签观测帧号或时间必须严格递增且有效')
        for indices in (self.source_frame_indices, self.sample_indices, self.tag_ids):
            if not np.issubdtype(indices.dtype, np.integer):
                raise ValueError('标签观测索引必须为整数')
        if np.any(self.sample_indices < 0) or np.any(self.sample_indices >= n):
            raise ValueError('标签观测索引越界')
        if self.corners_half_px.shape != (m, 4, 2) or not np.isfinite(self.corners_half_px).all():
            raise ValueError('标签角点无效')
        if self.side_px.shape != (m,) or not np.isfinite(self.side_px).all() or np.any(self.side_px <= 0):
            raise ValueError('标签投影边长无效')
        for mask in (self.in_calibrated_crop, self.usable):
            if mask.shape != (m,) or mask.dtype != np.bool_:
                raise ValueError('标签有效性数组无效')
        for counts in (self.duplicate_ids, self.unknown_detections):
            if counts.shape != (n,) or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
                raise ValueError('标签诊断计数无效')
        if len(set(zip(self.sample_indices.tolist(), self.tag_ids.tolist()))) != m:
            raise ValueError('标签观测含同帧重复 ID')
        if np.any(self.usable & ~self.in_calibrated_crop):
            raise ValueError('标定视场外角点不能用于几何')


def load_observations(path: Path) -> TagObservations:
    """恢复原始角点并校验数据契约；来源哈希和缓存身份由调用方核对。"""
    with np.load(path, allow_pickle=False) as archive:
        return _read_observations(archive)


def _read_observations(arrays) -> TagObservations:
    observations = TagObservations(**{field.name: arrays[field.name] for field in fields(TagObservations)})
    observations.validate()
    return observations


@dataclass(frozen=True)
class DetectionSnapshot:
    directory: Path
    layout: TagBoardLayout
    observations: TagObservations
    report: dict


def _marker_decision_margin(gray_image: np.ndarray, corners_roi: np.ndarray,
                            expected_grid: np.ndarray) -> float:
    grid_size = len(expected_grid)
    cell_px = 8
    patch_size = grid_size * cell_px
    edge = patch_size - 1
    destination = np.array([[0, 0], [edge, 0], [edge, edge], [0, edge]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(corners_roi.astype(np.float32), destination)
    patch = cv2.warpPerspective(gray_image, transform, (patch_size, patch_size),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cells = patch.reshape(grid_size, cell_px, grid_size, cell_px)[:, 2:6, :, 2:6]
    medians = np.median(cells, axis=(1, 3))
    white, black = medians[expected_grid], medians[~expected_grid]
    midpoint = (np.median(white) + np.median(black)) / 2
    bit_margin = min(np.min(white - midpoint), np.min(midpoint - black))
    contrast = np.percentile(white, 25) - np.percentile(black, 75)
    return float(min(bit_margin, contrast / 2))


class PosterDetector:
    def __init__(self, settings: DetectionSettings):
        self.wanted_ids = frozenset(settings.ids)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        parameters = cv2.aruco.DetectorParameters()
        parameters.markerBorderBits = settings.border_bits
        # Running CORNER_REFINE_APRILTAG across the full 1920x1920 frame switches OpenCV's
        # entire candidate segmentation to slow union-find (~225 ms/frame even on empty frames).
        # Instead, locate candidate quads fast with CORNER_REFINE_NONE and run signed-gradient
        # CORNER_REFINE_APRILTAG only inside a tight local patch around matched wanted_ids.
        if settings.thin_border_fallback:
            parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
            april_params = cv2.aruco.DetectorParameters()
            april_params.markerBorderBits = settings.border_bits
            april_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
            self._apriltag_refiner: cv2.aruco.ArucoDetector | None = cv2.aruco.ArucoDetector(
                dictionary, april_params
            )
        else:
            parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._apriltag_refiner = None
        self.detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        self.minimum_decision_margin = settings.minimum_decision_margin
        self.last_low_margin_rejected = 0
        grid_size = 4 + 2 * settings.border_bits
        self.expected_grids = np.stack([
            cv2.aruco.generateImageMarker(dictionary, tag_id, grid_size,
                                          borderBits=settings.border_bits) > 127
            for tag_id in range(dictionary.bytesList.shape[0])
        ]) if self.minimum_decision_margin else None

    def _refine_thin_border_quad(self, image: np.ndarray, tag_id: int, points: np.ndarray) -> np.ndarray:
        if self._apriltag_refiner is None:
            return points
        h, w = image.shape
        pad = _APRILTAG_REFINE_PAD_PX
        x0 = max(0, int(np.floor(points[:, 0].min())) - pad)
        y0 = max(0, int(np.floor(points[:, 1].min())) - pad)
        x1 = min(w, int(np.ceil(points[:, 0].max())) + pad + 1)
        y1 = min(h, int(np.ceil(points[:, 1].max())) + pad + 1)
        if x1 - x0 >= 10 and y1 - y0 >= 10:
            patch = np.ascontiguousarray(image[y0:y1, x0:x1])
            ref_corners, ref_ids, _ = self._apriltag_refiner.detectMarkers(patch)
            if ref_ids is not None:
                center = points.mean(axis=0)
                best_pts = None
                best_dist = float('inf')
                for ref_id, ref_poly in zip(ref_ids.ravel().tolist(), ref_corners):
                    if ref_id != tag_id:
                        continue
                    cand = np.asarray(ref_poly, float).reshape(4, 2) + np.array([x0, y0], float)
                    if not np.isfinite(cand).all():
                        continue
                    dist = float(np.linalg.norm(cand.mean(axis=0) - center))
                    if dist < best_dist:
                        best_dist = dist
                        best_pts = cand
                side = float(np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1).min())
                if best_pts is not None and best_dist <= max(8.0, 0.5 * side):
                    return best_pts
        if (np.all(points[:, 0] >= 3.0) and np.all(points[:, 1] >= 3.0)
                and np.all(points[:, 0] <= w - 4.0) and np.all(points[:, 1] <= h - 4.0)):
            refined = points.astype(np.float32).reshape(-1, 1, 2).copy()
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
            cv2.cornerSubPix(image, refined, (2, 2), (-1, -1), criteria)
            return refined.reshape(4, 2).astype(float)
        return points

    def detect(self, gray: np.ndarray, roi=None):
        """仅接收原始单镜头半幅，返回唯一 ID 角点和拒绝计数。"""
        if gray.shape != (SRC_H, SRC_H) or gray.dtype != np.uint8:
            raise ValueError('标签检测需要原始 1920×1920 单镜头灰度半幅')
        self.last_low_margin_rejected = 0
        offset = np.zeros(2, dtype=float)
        image = gray
        if roi is not None:
            x0, y0, x1, y1 = (int(value) for value in roi)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(SRC_H, x1), min(SRC_H, y1)
            if x1 <= x0 or y1 <= y0:
                return [], 0, 0
            image = np.ascontiguousarray(gray[y0:y1, x0:x1])
            offset[:] = (x0, y0)
        corners, ids, _ = self.detector.detectMarkers(image)
        if ids is None:
            return [], 0, 0
        candidates, unknown = [], 0
        for tag_id, polygon in zip(ids.ravel().tolist(), corners):
            if tag_id not in self.wanted_ids:
                unknown += 1
                continue
            points = np.asarray(polygon, float).reshape(4, 2)
            if not np.isfinite(points).all():
                continue
            if self._apriltag_refiner is not None:
                points = self._refine_thin_border_quad(image, tag_id, points)
            if self.expected_grids is not None:
                margin = _marker_decision_margin(image, points, self.expected_grids[tag_id])
                if margin < self.minimum_decision_margin:
                    self.last_low_margin_rejected += 1
                    continue
            candidates.append((tag_id, points + offset))
        if not candidates:
            return [], 0, unknown
        counts = Counter(tag_id for tag_id, _ in candidates)
        repeated = sum(count > 1 for count in counts.values())
        found = [(tag_id, points) for tag_id, points in candidates if counts[tag_id] == 1]
        return sorted(found, key=lambda item: item[0]), repeated, unknown


class PosterDetection:
    """按源帧号采样环境半幅；完整源时间轴仍逐帧校验。"""

    def __init__(self, settings: DetectionSettings, progress: Callable[[str], None] | None = None, *,
                 on_progress: Callable[[ScanProgress], None] | None = None,
                 label: str = '环境标签', workers: int = 1):
        if type(workers) is not int or workers < 1:
            raise ValueError('检测线程数必须为正整数')
        self.settings, self.progress, self.on_progress = settings, progress, on_progress
        self.label = label
        self.total = None
        self.detector = PosterDetector(settings)
        self.frames, self.times, self.samples, self.ids, self.corners = [], [], [], [], []
        self.duplicates, self.unknowns = [], []
        self.last_corners = []
        self.previous_time, self.updated = None, time.monotonic()
        self._reacquisition_minimum_tags = _reacquisition_minimum_tags(settings)
        if settings.full_frame_every == 1:
            self._block_size = 8
            self._workers = workers
        elif settings.full_frame_every <= _MAX_PARALLEL_BLOCK_FRAMES:
            self._block_size = settings.full_frame_every
            self._workers = workers
        else:
            self._block_size = 1
            self._workers = 1
        self._pool: ThreadPoolExecutor | None = None
        self._tls = threading.local()
        self._pending: deque = deque()
        self._current_block: list[tuple[int, float, np.ndarray]] = []

    def _detect_block_in_worker(self, block: list[tuple[int, float, np.ndarray]]):
        detector = getattr(self._tls, 'detector', None)
        if detector is None:
            detector = PosterDetector(self.settings)
            self._tls.detector = detector
        return _detect_followed_sequence(
            detector, block, self.settings.full_frame_every, self._reacquisition_minimum_tags
        )

    def _record_result(self, source_index: int, timestamp: float, found, duplicate: int, unknown: int) -> None:
        sample_index = len(self.times)
        self.frames.append(source_index)
        self.times.append(timestamp)
        self.duplicates.append(duplicate)
        self.unknowns.append(unknown)
        for tag_id, points in found:
            self.samples.append(sample_index)
            self.ids.append(tag_id)
            self.corners.append(points)
        self.last_corners = [points for _, points in found]
        if self.on_progress is not None:
            total = self.total if self.total is None or self.total >= len(self.times) else None
            self.on_progress(ScanProgress(len(self.times), total, timestamp, len(self.ids)))
        if self.progress is not None and time.monotonic() - self.updated >= 3:
            self.progress(f'{self.label}：已采样 {len(self.times)} 帧，原片 {timestamp:.2f} s，唯一 ID 观测 {len(self.ids)} 次')
            self.updated = time.monotonic()

    def _drain_one(self) -> None:
        block_results = self._pending.popleft().result()
        for source_index, timestamp, found, duplicate, unknown in block_results:
            self._record_result(source_index, timestamp, found, duplicate, unknown)

    def _submit_current_block(self) -> None:
        if not self._current_block:
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix='poster-det')
        block = self._current_block
        self._current_block = []
        self._pending.append(self._pool.submit(self._detect_block_in_worker, block))
        if len(self._pending) >= self._workers * 2:
            self._drain_one()

    def close(self) -> None:
        self._current_block.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
            self._pending.clear()

    def _shutdown_pool(self) -> None:
        self.close()

    def validate(self, streams) -> None:
        if len(streams) != 1:
            raise ValueError('环境标签检测需要单路 X3 4K60 原片')
        stream = streams[0]
        if (stream.codec_context.width, stream.codec_context.height) != (SRC_W, SRC_H):
            raise ValueError('环境标签检测需要 X3 原始 3840×1920 双镜头画面')
        if stream.average_rate is None or abs(float(stream.average_rate) - FPS_SRC) > FPS_TOLERANCE:
            raise ValueError('环境标签检测需要 X3 4K60 录制模式')
        if self.on_progress is not None and (frame_count := getattr(stream, 'frames', 0)):
            self.total = (frame_count + self.settings.frame_step - 1) // self.settings.frame_step

    def consume(self, source_index: int, frame) -> None:
        if frame.pts is None or frame.time_base is None:
            self._shutdown_pool()
            raise ValueError('环境标签原片缺少帧时间戳')
        timestamp = float(frame.pts * frame.time_base)
        if not np.isfinite(timestamp) or self.previous_time is not None and timestamp <= self.previous_time:
            self._shutdown_pool()
            raise ValueError('环境标签原片时间戳非递增或无效')
        self.previous_time = timestamp
        if source_index % self.settings.frame_step:
            return
        gray = _extract_half_gray(frame, self.settings.lens)
        if self._workers > 1:
            self._current_block.append((source_index, timestamp, gray))
            if len(self._current_block) >= self._block_size:
                self._submit_current_block()
            return
        sample_index = len(self.times)
        follow = None
        if self.last_corners and sample_index % self.settings.full_frame_every:
            points = np.concatenate(self.last_corners, axis=0)
            margin = _FOLLOW_MARGIN_PX
            follow = (int(np.floor(points[:, 0].min() - margin)),
                      int(np.floor(points[:, 1].min() - margin)),
                      int(np.ceil(points[:, 0].max() + margin + 1)),
                      int(np.ceil(points[:, 1].max() + margin + 1)))
        found, duplicate, unknown = self.detector.detect(gray, roi=follow)
        # A tracked ROI can retain one stale/partial tag after the board has
        # been occluded or moved. Reacquire on the full half-frame whenever a
        # follow-up scan does not recover a minimal two-tag board. The weak
        # ROI result is kept only when the full scan finds no better evidence.
        if follow is not None and len(found) < self._reacquisition_minimum_tags:
            full_found, full_duplicate, full_unknown = self.detector.detect(gray, roi=None)
            if len(full_found) > len(found):
                found, duplicate, unknown = full_found, full_duplicate, full_unknown
        self._record_result(source_index, timestamp, found, duplicate, unknown)

    def finish(self) -> TagObservations:
        try:
            if self._workers > 1 and self._current_block:
                self._submit_current_block()
            while self._pending:
                self._drain_one()
        finally:
            self._shutdown_pool()
        points = np.asarray(self.corners, float).reshape(-1, 4, 2)
        sides = np.linalg.norm(points - np.roll(points, -1, axis=1), axis=2).min(axis=1)
        edge_margin = 4.0
        in_bounds = ((points >= edge_margin) & (points <= SRC_H - edge_margin)).all(axis=(1, 2))
        radii = np.linalg.norm(points - SRC_H / 2.0, axis=2)
        inside = in_bounds & (radii <= self.settings.max_radius_half_px).all(axis=1)
        result = TagObservations(np.asarray(self.frames, int), np.asarray(self.times, float), np.asarray(self.samples, int),
            np.asarray(self.ids, int), points, sides, inside, inside & (sides >= self.settings.minimum_side_px),
            np.asarray(self.duplicates, int), np.asarray(self.unknowns, int))
        result.validate()
        return result


def detect(video: Path, settings: DetectionSettings, *, progress: Callable[[str], None] | None = None,
           on_progress: Callable[[ScanProgress], None] | None = None,
           label: str = '环境标签', workers: int | None = None) -> TagObservations:
    """顺序解码真实 PTS，按源帧号抽样；不读取 IMU，不插值或沿用角点。"""
    resolved_workers = _default_detection_workers() if workers is None else workers
    decoder = VideoDecode(video)
    decoder.add(PosterDetection(settings, progress, on_progress=on_progress, label=label, workers=resolved_workers))
    return decoder.run()[0]


def _visibility(edges: np.ndarray, sample_indices: np.ndarray) -> dict:
    visible = np.zeros(len(edges) - 1, bool)
    visible[sample_indices] = True
    transitions = np.diff(np.r_[False, ~visible, False].astype(int))
    longest = max((float(edges[end] - edges[start]) for start, end in
                   zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1))), default=0.)
    return dict(frames=int(visible.sum()), fraction=float(visible.mean()), maximum_sampled_gap_s=longest)


def report(observations: TagObservations, settings: DetectionSettings) -> dict:
    observations.validate()
    return _visibility_report(observations, settings)


def _visibility_report(observations: TagObservations, settings: DetectionSettings) -> dict:
    n = len(observations.video_times_s)
    # 每个采样点代表到下一采样点的区间，末帧使用名义采样周期。
    times = observations.video_times_s
    edges = np.r_[times, times[-1] + settings.frame_step / FPS_SRC]
    valid = observations.usable
    counts = np.bincount(observations.sample_indices[valid], minlength=n)
    per_id = {}
    for tag_id in settings.ids:
        selected = observations.tag_ids == tag_id
        sides = observations.side_px[selected]
        per_id[str(tag_id)] = dict(
            detected=_visibility(edges, observations.sample_indices[selected]),
            usable=_visibility(edges, observations.sample_indices[selected & valid]),
            side_px_quantiles=np.quantile(sides, [.1, .5, .9]).tolist() if len(sides) else None)
    total = len(observations.tag_ids)
    return dict(kind='umi_environment_tag_visibility', schema_version=1, lens=settings.lens,
        dictionary=settings.dictionary, sampled_frames=n, observations=total,
        detection_schedule=dict(frame_step=settings.frame_step,
                                full_frame_every=settings.full_frame_every,
                                follow_window_margin_px=_FOLLOW_MARGIN_PX,
                                reacquisition_minimum_tags=_reacquisition_minimum_tags(settings)),
        first_video_time_s=float(observations.video_times_s[0]), last_video_time_s=float(observations.video_times_s[-1]),
        at_least_one_usable=_visibility(edges, observations.sample_indices[valid]),
        usable_ids_per_frame=counts.tolist(), usable_corners_per_frame=(counts * 4).tolist(),
        outside_calibrated_crop_fraction=float((~observations.in_calibrated_crop).mean()) if total else None,
        rejected_duplicate_ids=int(observations.duplicate_ids.sum()),
        unknown_detections=int(observations.unknown_detections.sum()), per_id=per_id,
        coordinates=dict(corners_half_px=f'original_{settings.lens}_1920', corners_px='calibrated_1920',
                         time='source_video_pts_seconds', imu_offset_applied=False),
        geometry_status='not_evaluated', actual_error='not_measured',
        note='采样可见性报告；usable 仅表示像素尺寸及圆形标定视场筛选通过，不代表位姿可观测或轨迹精度。')


def _detection_cache_identity(video: Path, settings: DetectionSettings) -> dict:
    identity = dict(schema_version=3, recording_sha256=provenance.file_hash(video), settings=asdict(settings))
    if settings.thin_border_fallback:
        identity['corner_refinement'] = 'apriltag_v1'
    return identity


def is_cached(video: Path, output: Path, settings: DetectionSettings) -> bool:
    """Quickly check whether valid cached detections already exist for ``video`` and ``settings``."""
    video, output = Path(video).expanduser().resolve(), Path(output).expanduser().resolve()
    if not video.is_file() or not (output / 'observations.npz').is_file():
        return False
    try:
        identity = _detection_cache_identity(video, settings)
        saved = read_npz_cache(output / 'observations.npz', output / 'detection.json', identity)
        return saved is not None
    except (OSError, ValueError):
        return False


def cached(video: Path, output: Path, settings: DetectionSettings, *,
           progress: Callable[[str], None] | None = None, layout: TagBoardLayout | None = None,
           decoder: VideoDecode | None = None, cache_audit=None,
           on_ready: Callable[[TagObservations, dict], None] | None = None,
           on_progress: Callable[[ScanProgress], None] | None = None,
           stage: str = 'environment_tags', label: str = '环境标签',
           workers: int | None = None) -> dict | None:
    """角点缓存独立绑定检测身份；decoder 将缺失检测推迟到共享解码。"""

    video, output = video.expanduser().resolve(), output.expanduser().resolve()
    if not video.is_file():
        raise ValueError(f'原片不存在：{video}')
    if video.is_relative_to(output):
        raise ValueError('检测输出目录不能包含输入原片，请指定独立目录')
    if layout is not None and (settings.dictionary != layout.dictionary or settings.border_bits != layout.border_bits
                               or not set(settings.ids).issubset(layout.ids) or settings.lens != 'rear'):
        raise ValueError('检测字典、黑边或 ID 与海报布局不一致')
    identity = _detection_cache_identity(video, settings)
    key = provenance.canonical_hash(identity)
    cache_file, manifest_file = output / 'observations.npz', output / 'detection.json'
    observations = None
    saved = read_npz_cache(cache_file, manifest_file, identity)
    if saved is not None:
        try:
            observations = _read_observations(saved[0])
        except (KeyError, TypeError, ValueError):
            observations = None
        if observations is not None:
            mark_used(output)
            if cache_audit is not None:
                cache_audit.record(stage=stage, key=key, path=str(output), status='reused',
                                   reason='detection.json 输入身份和 observations.npz 哈希校验通过')
    def publish(observations: TagObservations, reused: bool) -> dict:
        if not reused:
            if provenance.file_hash(video) != identity['recording_sha256']:
                raise ValueError('原片在标签检测期间发生变化，未保存检测结果')
            write_npz_cache(cache_file, manifest_file, identity,
                            **{field.name: getattr(observations, field.name) for field in fields(observations)})
        result = dict(_visibility_report(observations, settings), identity_hash=key, recording=str(video),
                      settings=identity['settings'], cache_reused=reused, observations_file=str(cache_file))
        if layout is not None:
            result['board_layout'] = layout.record()
            result['geometry_status'] = 'layout_known_pose_not_estimated'
            # 角点缓存与物理布局分开：更正打印尺寸复用像素，但报告携带当前布局身份。
            result['report_identity_hash'] = provenance.canonical_hash(dict(detection=key, layout=layout.asset_hash))
        write_json(output / 'report.json', result)
        if cache_audit is not None and not reused:
            cache_audit.record(stage=stage, key=key, path=str(output), status='computed',
                               reason=f'未命中{label}缓存，完成检测并发布角点')
        if on_progress is not None:
            frames = result['sampled_frames']
            on_progress(ScanProgress(frames, frames, result['last_video_time_s'], result['observations'], reused))
        if on_ready is not None:
            on_ready(observations, result)
        return result

    if observations is not None:
        return publish(observations, True)
    resolved_workers = _default_detection_workers() if workers is None else workers
    if decoder is not None:
        consumer = PosterDetection(settings, progress, on_progress=on_progress, label=label, workers=resolved_workers)
        decoder.add(consumer, lambda found: publish(found, False), background=True)
        return None
    return publish(detect(video, settings, progress=progress, on_progress=on_progress, label=label, workers=resolved_workers), False)
