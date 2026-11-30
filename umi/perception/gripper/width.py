"""从夹爪标签像素间距求开口宽度。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from umi.devices.gripper_assets import Anchor
from umi.core.frame import SRC_H, SRC_W
from umi.infra import provenance as artifact_identity
from umi.infra.cache import mark_used, read_npz_cache, write_npz_cache
from umi.perception.video.decode import VideoDecode
from umi.perception.gripper import default_tag_roi, detection
from umi.perception.gripper.detection import FrameDetector


MISSING, TWO_TAGS, INTERPOLATED, OUT_OF_RANGE = 0, 1, 2, 3
SOURCE_NAMES = {MISSING: 'missing', TWO_TAGS: 'two_tags', INTERPOLATED: 'interpolated', OUT_OF_RANGE: 'out_of_range'}


@dataclass(frozen=True)
class WidthSeries:
    times_s: np.ndarray
    width_mm: np.ndarray
    source: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        return np.isin(self.source, [TWO_TAGS, INTERPOLATED]) & np.isfinite(self.width_mm)


@dataclass(frozen=True)
class WidthResult:
    samples: WidthSeries
    report: dict
    closed_threshold_mm: float


def identity() -> dict:
    """宽度结果的检测设置；不含代码或依赖版本。"""
    return dict(detector=detection.identity())


def process(video: Path, measurement: dict, video_times_s: np.ndarray, offset_s: float,
            cache: Path, recording_sha256: str, *, calibration_sha256: str, max_gap_s: float,
            closed_threshold_mm: float) -> WidthResult:
    if not np.isfinite(closed_threshold_mm) or not 0 <= closed_threshold_mm < measurement['open_width_mm']:
        raise ValueError('gripper_width_closed_threshold_mm 必须在零与标定最大开口之间')
    raw = prepare_scan(video, cache, recording_sha256)
    found = np.isfinite(raw.distance_px)
    widths = np.full(len(raw.times_s), np.nan)
    above = np.zeros(len(raw.times_s), dtype=bool)
    widths[found], above[found] = pixel_distances_to_widths(raw.distance_px[found], measurement['anchors'])
    aligned = align(raw.times_s, widths, above, video_times_s, max_gap_s)
    report = dict(status='ok', calibration=measurement,
                inputs=dict(recording_sha256=recording_sha256,
                            calibration_sha256=calibration_sha256, code=identity()),
                valid_fraction=float(aligned.valid.mean()), rows=len(aligned.times_s),
                sources={name: int((aligned.source == code).sum()) for code, name in SOURCE_NAMES.items()},
                closed_fraction=float((aligned.width_mm[aligned.valid] <= closed_threshold_mm).mean())
                if aligned.valid.any() else None)
    return WidthResult(WidthSeries(aligned.times_s + offset_s, aligned.width_mm, aligned.source),
                       report, closed_threshold_mm)


def align(times: np.ndarray, widths: np.ndarray, above: np.ndarray,
          query: np.ndarray, max_gap_s: float) -> WidthSeries:
    """原片邻近三帧中位数，随后仅补短缺口；超出标定范围不插值掩盖。"""
    indices = np.clip(np.searchsorted(times, query), 1, len(times) - 1)
    indices -= (query - times[indices - 1]) <= (times[indices] - query)
    values = np.full(len(query), np.nan)
    source = np.full(len(query), MISSING, dtype=np.uint8)
    tolerance = .5 * float(np.median(np.diff(times))) + 1e-6
    for k, i in enumerate(indices):
        if abs(times[i]-query[k]) > tolerance:
            continue
        neighbours = slice(max(0, i-1), min(len(times), i+2))
        if above[neighbours].any():
            source[k] = OUT_OF_RANGE
            continue
        samples = widths[neighbours]
        samples = samples[np.isfinite(samples)]
        if len(samples):
            values[k] = float(np.median(samples))
            source[k] = TWO_TAGS
    have = np.flatnonzero(np.isfinite(values))
    for left, right in zip(have[:-1], have[1:]):
        if (right - left > 1 and query[right] - query[left] <= max_gap_s + 1e-8
                and not np.any(source[left:right] == OUT_OF_RANGE)):
            values[left + 1:right] = np.interp(query[left + 1:right], query[[left, right]], values[[left, right]])
            source[left + 1:right] = INTERPOLATED
    return WidthSeries(query, values, source)


def pixel_distances_to_widths(distances_px: np.ndarray, anchors: list[Anchor]) -> tuple[np.ndarray, np.ndarray]:
    """分段线性换算；闭合以下截为零，最大锚点以上外推并标记。

    保留 main/f331ad9 width_4k60.py 的毫米映射，供正式场景流程使用。
    """
    anchor_pixels = np.array([anchor['x'] for anchor in anchors])
    anchor_widths_mm = np.array([anchor['mm'] for anchor in anchors])
    widths_mm = np.interp(distances_px, anchor_pixels, anchor_widths_mm)
    exceeds_calibrated_range = distances_px > anchor_pixels[-1]
    widths_mm[exceeds_calibrated_range] = anchor_widths_mm[-1] + (
        (distances_px[exceeds_calibrated_range] - anchor_pixels[-1])
        * (anchor_widths_mm[-1] - anchor_widths_mm[-2]) / (anchor_pixels[-1] - anchor_pixels[-2]))
    return np.maximum(widths_mm, 0.), exceeds_calibrated_range


@dataclass(frozen=True)
class DetectionSeries:
    times_s: np.ndarray
    distance_px: np.ndarray
    corners_px: np.ndarray  # [frame, ID 0/1, corner, xy]，原始工作半幅坐标


class WidthDetection:
    """逐个源帧检测，保持宽度检测器的独立状态和原始时间轴。"""

    def __init__(self, roi: tuple[int, int, int, int] | None = None):
        self.detector = FrameDetector(default_tag_roi() if roi is None else roi, mode='cascade')
        self.times_s, self.distances_px, self.corners_px = [], [], []

    def validate(self, streams) -> None:
        stream = streams[0]
        if (stream.codec_context.width, stream.codec_context.height) != (SRC_W, SRC_H):
            raise ValueError('夹爪宽度估计需要 X3 原始 3840×1920 工作镜头画面')

    def consume(self, index: int, frame) -> None:
        if frame.pts is None or frame.time_base is None:
            raise ValueError('宽度检测原片缺少帧时间戳')
        detected = self.detector.detect(frame)
        self.times_s.append(float(frame.pts * frame.time_base))
        self.distances_px.append(detected.distance_px)
        self.corners_px.append(detected.target_corners())

    def finish(self) -> DetectionSeries:
        timestamps = np.asarray(self.times_s)
        if len(timestamps) < 2 or not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0):
            raise ValueError('宽度检测视频时间无效或非递增')
        return DetectionSeries(timestamps, np.asarray(self.distances_px), np.asarray(self.corners_px))


def scan_width(video: Path, *, roi: tuple[int, int, int, int] | None = None) -> DetectionSeries:
    decoder = VideoDecode(video)
    decoder.add(WidthDetection(roi))
    return decoder.run()[0]


def prepare_scan(video: Path, cache: Path, recording_sha256: str, *,
           decoder: VideoDecode | None = None) -> DetectionSeries | None:
    """读取或保存独立缓存；传入 decoder 时将缺失检测推迟到其 run()。"""
    fingerprint = dict(recording_sha256=recording_sha256, detector=detection.identity())
    directory = cache / artifact_identity.canonical_hash(fingerprint)[:20]
    marker = directory / 'ready.json'
    array_path = directory / 'detections.npz'
    saved = read_npz_cache(array_path, marker, fingerprint, mismatch='夹爪原始检测缓存身份或哈希变化')
    if saved is not None:
        arrays, _ = saved
        mark_used(directory)
        return DetectionSeries(arrays['times_s'], arrays['distance_px'], arrays['corners_px'])

    def save(detected: DetectionSeries) -> None:
        write_npz_cache(array_path, marker, fingerprint, times_s=detected.times_s,
                        distance_px=detected.distance_px, corners_px=detected.corners_px)

    if decoder is not None:
        decoder.add(WidthDetection(), save)
        return None
    detected = scan_width(video)
    save(detected)
    return detected
