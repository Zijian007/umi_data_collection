"""按轨迹时刻匹配真实曝光，维护快速角点与常规补检缓存。"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import threading

import av
import numpy as np

from umi.config import operational_settings as settings
from umi.core.frame import FPS_SRC, SRC_H, SRC_W, validate_roi
from umi.infra import provenance as artifact_identity
from umi.infra.cache import mark_used, read_npz_cache, write_npz_cache
from umi.perception.video.decode import ScanProgress, VideoDecode, configure_decoder
from umi.perception.gripper import default_tag_roi
from umi.perception.gripper.detection import FrameDetector, crop_gray, distance_detector_identity


ProgressCallback = Callable[[str], None]


class DetectionProgress:
    def __init__(self, stage: str, total: int, callback: ProgressCallback | None):
        self.stage, self.total, self.callback = stage, total, callback
        self.started = time.monotonic()
        self.last_update = self.started

    def update(self, completed: int, *, force: bool = False, detail: str = '') -> None:
        now = time.monotonic()
        if self.callback is None or not force and now - self.last_update < 3:
            return
        self.last_update = now
        elapsed = now - self.started
        rate = completed / elapsed if elapsed > 0 else 0.
        remaining = (self.total - completed) / rate if rate > 0 else 0.
        self.callback(f'{self.stage}：{completed}/{self.total} 帧，{rate:.1f} 帧/秒，'
                      f'耗时 {elapsed:.1f} 秒，预计剩余 {remaining:.1f} 秒{detail}')


class NearestFrames:
    """保留相邻两帧选择最近 PTS；等距选前帧，范围外保持缺失。"""

    def __init__(self, query_times_s: np.ndarray, indices: np.ndarray):
        self.query_times_s, self.ordered = query_times_s, np.sort(indices)
        self.cursor = 0
        self.previous_frame, self.previous_time, self.first_time = None, None, None
        self.tolerance_s = .5 / FPS_SRC + 1e-6

    @property
    def is_done(self) -> bool:
        return self.cursor == len(self.ordered)

    def feed(self, frame) -> Iterator[tuple[int, float, object | None]]:
        if self.is_done:
            return
        if frame.pts is None or frame.time_base is None:
            raise ValueError('夹爪标签检测原片缺少帧时间戳')
        timestamp = float(frame.pts * frame.time_base)
        if not np.isfinite(timestamp) or self.previous_time is not None and timestamp <= self.previous_time:
            raise ValueError('夹爪标签检测原片时间无效或非递增')
        if self.first_time is None:
            self.first_time = timestamp
        while not self.is_done and self.query_times_s[self.ordered[self.cursor]] <= timestamp:
            index = int(self.ordered[self.cursor])
            query = self.query_times_s[index]
            nearest, native_time = frame, timestamp
            if self.previous_time is not None and query - self.previous_time <= timestamp - query:
                nearest, native_time = self.previous_frame, self.previous_time
            if query < self.first_time - 1e-8 or abs(native_time - query) > self.tolerance_s:
                nearest, native_time = None, float('nan')
            yield index, native_time, nearest
            self.cursor += 1
        if self.is_done:
            self.previous_frame = None
        else:
            self.previous_frame, self.previous_time = frame, timestamp

    def finish(self) -> Iterator[tuple[int, float, object | None]]:
        while not self.is_done:
            index = int(self.ordered[self.cursor])
            query = self.query_times_s[index]
            if (self.previous_time is not None and query <= self.previous_time + 1e-8
                    and abs(query - self.previous_time) <= self.tolerance_s):
                yield index, self.previous_time, self.previous_frame
            else:
                yield index, float('nan'), None
            self.cursor += 1
        self.previous_frame = None


def sampled_frames(video: Path, query_times_s: np.ndarray,
                   indices: np.ndarray) -> Iterator[tuple[int, float, object | None]]:
    """按真实 PTS 选最近源帧；补检可从首个目标前的关键帧开始。"""
    if len(indices) == 0:
        return
    selection = NearestFrames(query_times_s, indices)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if (stream.codec_context.width, stream.codec_context.height) != (SRC_W, SRC_H):
            raise ValueError('夹爪标签检测需要 X3 原始 3840×1920 工作镜头画面')
        configure_decoder(stream)
        seek_time_s = float(query_times_s[selection.ordered[0]]) - 2 / FPS_SRC
        if seek_time_s > 0:
            container.seek(int(seek_time_s / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            yield from selection.feed(frame)
            if selection.is_done:
                return
        yield from selection.finish()


_ORIGINAL_FRAME_DETECT = FrameDetector.detect


def _quick_detection_workers(total_frames: int) -> int:
    if total_frames < 8:
        return 1
    try:
        threads = int(settings.values('runtime')['opencv_threads'])
    except (KeyError, ValueError, OSError):
        threads = 4
    return min(4, max(1, threads))


class QuickDetection:
    """中心距快速检测消费者；每个查询时刻独立检测所选原帧。"""

    def __init__(self, cache: SampledDetectionCache):
        self.cache = cache
        self._detector_kwargs = dict(
            mode='fast',
            candidate_limit=cache.candidate_limit,
            full_search_interval=cache.full_search_interval,
            inner_black_border=True,
        )
        self.detector = FrameDetector(cache.roi_px, **self._detector_kwargs)
        self.selection = NearestFrames(cache.query_times_s, np.arange(len(cache.query_times_s)))
        self.progress = DetectionProgress('快速检测', len(cache.query_times_s), cache.progress)
        self.completed = 0
        self._workers = _quick_detection_workers(len(cache.query_times_s))
        self._converter = av.video.reformatter.VideoReformatter()
        self._worker_local = threading.local()
        self._executor: ThreadPoolExecutor | None = None
        self._pending: deque[tuple[int, float, Future | None]] = deque()
        self._max_in_flight = self._workers * 2

    def _use_parallel(self) -> bool:
        return (
            self._workers > 1
            and FrameDetector.detect is _ORIGINAL_FRAME_DETECT
            and getattr(self.detector.detect, '__func__', None) is _ORIGINAL_FRAME_DETECT
        )

    def _detect_gray_in_worker(self, gray: np.ndarray):
        detector = getattr(self._worker_local, 'detector', None)
        if detector is None:
            detector = FrameDetector(self.cache.roi_px, **self._detector_kwargs)
            self._worker_local.detector = detector
        return detector.detect_gray(gray)

    def _record_result(self, index: int, native_time: float, detected) -> None:
        self.cache.native_times_s[index] = native_time
        if detected is not None:
            self.cache.quick_corners[index] = detected.target_corners()
            self.cache.blocked[index] = detected.has_duplicate_targets
        self.completed += 1
        if self.cache.on_progress is not None:
            self.cache.on_progress(ScanProgress(self.completed, len(self.cache.query_times_s)))
        self.progress.update(self.completed)

    def _drain_one(self) -> None:
        index, native_time, future = self._pending.popleft()
        detected = future.result() if future is not None else None
        self._record_result(index, native_time, detected)

    def validate(self, streams) -> None:
        stream = streams[0]
        if (stream.codec_context.width, stream.codec_context.height) != (SRC_W, SRC_H):
            raise ValueError('夹爪标签检测需要 X3 原始 3840×1920 工作镜头画面')

    def accept(self, index: int, native_time: float, frame) -> None:
        if not self._use_parallel():
            detected = self.detector.detect(frame) if frame is not None else None
            self._record_result(index, native_time, detected)
            return
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix='gripper-det')
        if frame is not None:
            gray = crop_gray(frame, self.cache.roi_px, self._converter)
            future: Future | None = self._executor.submit(self._detect_gray_in_worker, gray)
        else:
            future = None
        self._pending.append((index, native_time, future))
        if len(self._pending) >= self._max_in_flight:
            self._drain_one()

    def consume(self, index: int, frame) -> None:
        for selected in self.selection.feed(frame):
            self.accept(*selected)

    def flush(self) -> None:
        try:
            while self._pending:
                self._drain_one()
        finally:
            self.close()
        self.progress.update(len(self.cache.query_times_s), force=True)

    def finish(self) -> None:
        for selected in self.selection.finish():
            self.accept(*selected)
        self.flush()

    def close(self) -> None:
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            self._pending.clear()


class SampledDetectionCache:
    def __init__(self, video: Path, cache: Path, recording_sha256: str,
                 query_times_s: np.ndarray, progress: ProgressCallback | None, *,
                 roi_px: tuple[int, int, int, int] | None = None,
                 full_search_interval: int | None = None,
                 candidate_limit: int | None = None,
                 recovery_candidate_limit: int | None = None,
                 recovery_batch_size: int | None = None,
                 on_progress: Callable[[ScanProgress], None] | None = None):

        self.video, self.cache, self.progress, self.on_progress = video, cache, progress, on_progress
        self.roi_px = default_tag_roi() if roi_px is None else validate_roi(roi_px)
        self.full_search_interval = full_search_interval
        self.candidate_limit = candidate_limit
        self.recovery_candidate_limit = recovery_candidate_limit
        self.recovery_batch_size = recovery_batch_size
        self.query_times_s = np.asarray(query_times_s, dtype=float)
        if (self.query_times_s.ndim != 1 or not len(self.query_times_s)
                or not np.isfinite(self.query_times_s).all() or not np.all(np.diff(self.query_times_s) > 0)):
            raise ValueError('标签检测输出时间轴必须非空、有限且严格递增')
        detector_id = distance_detector_identity(
            full_search_interval=full_search_interval,
            candidate_limit=candidate_limit,
            recovery_candidate_limit=recovery_candidate_limit,
            recovery_batch_size=recovery_batch_size,
        )
        self.inputs = dict(recording_sha256=recording_sha256, detector=detector_id,
                           roi_px=list(self.roi_px),
                           query_times_s=self.query_times_s.tolist())
        self.directory = cache / 'sampled_tags' / artifact_identity.canonical_hash(self.inputs)[:20]
        mark_used(self.directory)
        self.native_times_s = np.full(len(self.query_times_s), np.nan)
        self.quick_corners = np.full((len(self.query_times_s), 2, 4, 2), np.nan, dtype=np.float32)
        self.blocked = np.zeros(len(self.query_times_s), dtype=bool)
        self.recovered_corners = self.quick_corners.copy()
        self.attempted = self.blocked.copy()
        self.hashes: dict[str, str] = {}

    @classmethod
    def open(cls, video: Path, cache: Path, recording_sha256: str,
             query_times_s: np.ndarray, progress: ProgressCallback | None, *,
             decoder: VideoDecode | None = None,
             quick_source: SampledDetectionCache | None = None,
             quick_source_times_s: np.ndarray | None = None,
             require_cached: bool = False,
             **kwargs) -> SampledDetectionCache | None:
        """Create and load a sampled detection cache so callers never read an unloaded instance."""
        instance = cls(video, cache, recording_sha256, query_times_s, progress, **kwargs)
        if require_cached and not (instance.directory / 'quick.json').is_file():
            return None
        instance.load(decoder=decoder, quick_source=quick_source, quick_source_times_s=quick_source_times_s)
        return instance

    def _read(self, stage: str) -> dict | None:
        saved = read_npz_cache(self.directory / f'{stage}.npz', self.directory / f'{stage}.json', self.inputs,
                               mismatch='标签角点缓存身份或哈希变化')
        if saved is None:
            return None
        arrays, self.hashes[stage] = saved
        return arrays

    def _save(self, stage: str, **arrays) -> None:
        self.hashes[stage] = write_npz_cache(self.directory / f'{stage}.npz', self.directory / f'{stage}.json',
                                             self.inputs, **arrays)

    def _save_quick(self, _=None) -> None:
        self._save('quick', native_times_s=self.native_times_s, corners_px=self.quick_corners, blocked=self.blocked)

    def load(self, *, decoder: VideoDecode | None = None,
             quick_source: SampledDetectionCache | None = None,
             quick_source_times_s: np.ndarray | None = None) -> None:
        saved = self._read('quick')
        if saved is not None:
            self.native_times_s, self.quick_corners, self.blocked = (
                saved['native_times_s'], saved['corners_px'], saved['blocked'])
            cached_scan = '复用快速检测'
        elif quick_source is not None or quick_source_times_s is not None:
            source = quick_source or SampledDetectionCache.open(
                self.video, self.cache, self.inputs['recording_sha256'],
                quick_source_times_s, None,
                roi_px=self.roi_px,
                full_search_interval=self.full_search_interval,
                candidate_limit=self.candidate_limit,
                recovery_candidate_limit=self.recovery_candidate_limit,
                recovery_batch_size=self.recovery_batch_size,
            )
            # The full and clipped queries address the same original exposures.
            # Keep recovery scoped to the clipped job so its ROI and budget are unchanged.
            start = int(np.searchsorted(source.query_times_s, self.query_times_s[0]))
            window = slice(start, start + len(self.query_times_s))
            if (dict(source.inputs, query_times_s=self.inputs['query_times_s']) != self.inputs
                    or not np.array_equal(source.query_times_s[window], self.query_times_s)):
                raise ValueError('裁剪测距帧与原片检测缓存不一致')
            if 'quick' not in source.hashes:
                source.load()
            self.native_times_s = source.native_times_s[window].copy()
            self.quick_corners = source.quick_corners[window].copy()
            self.blocked = source.blocked[window].copy()
            self._save_quick()
            cached_scan = '复用原片快速检测'
        else:
            cached_scan = None
            consumer = QuickDetection(self)
            if decoder is not None:
                decoder.add(consumer, self._save_quick)
            else:
                try:
                    for selected in sampled_frames(self.video, self.query_times_s, np.arange(len(self.query_times_s))):
                        consumer.accept(*selected)
                    # sampled_frames 已处理末尾缺失；这里排空并发检测并完成进度报告。
                    consumer.flush()
                finally:
                    consumer.close()
                self._save_quick()
        if cached_scan is not None:
            frames = len(self.query_times_s)
            if self.progress:
                self.progress(f'{cached_scan}：{frames} 帧')
            if self.on_progress is not None:
                self.on_progress(ScanProgress(frames, frames, cached=True))
        recovered = self._read('recovery')
        if recovered is not None:
            self.recovered_corners, self.attempted = recovered['corners_px'], recovered['attempted']

    @property
    def corners(self) -> np.ndarray:
        return np.where(self.attempted[:, None, None, None], self.recovered_corners, self.quick_corners)

    def save_recovered(self) -> None:
        self._save('recovery', corners_px=self.recovered_corners, attempted=self.attempted)


def verified_exposures(cache: SampledDetectionCache, *, allow_unmatched: bool, mismatch: str):
    """Yield aligned source frames and their gray ROI for verified recovery."""
    converter = av.video.reformatter.VideoReformatter()
    native = cache.native_times_s

    def read(rows):
        for row, timestamp, frame in sampled_frames(cache.video, cache.query_times_s, rows):
            if allow_unmatched and frame is None and not np.isfinite(native[row]):
                continue
            if (frame is None or not np.isfinite(timestamp) or allow_unmatched and not np.isfinite(native[row])
                    or abs(native[row] - timestamp) > 1e-8):
                raise ValueError(mismatch)
            yield row, frame, crop_gray(frame, cache.roi_px, converter)

    return read


def verified_candidates(parent, inputs, compute, *, mismatch, progress, message):
    directory = parent / artifact_identity.canonical_hash(inputs)[:20]
    path, marker = directory / 'corners.npz', directory / 'ready.json'
    saved = read_npz_cache(path, marker, inputs, mismatch=mismatch)
    if saved is None:
        if progress:
            progress(message)
        corners, methods = compute()
        write_npz_cache(path, marker, inputs, corners=corners, methods=methods)
    else:
        arrays, _ = saved
        corners, methods = arrays['corners'], arrays['methods']
    mark_used(directory)
    return corners, methods, directory.name
