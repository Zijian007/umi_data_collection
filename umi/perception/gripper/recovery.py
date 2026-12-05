"""夹爪测距补检的批次选择、停机条件和长短缺口复核。"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

import cv2
import numpy as np
from numpy.typing import NDArray

from umi.config import reconstruction
from umi.perception.gripper import sampling
from umi.perception.gripper.detection import (
    FrameDetection,
    FrameDetector,
    MarkerDetector,
    UNIT_SQUARE,
    normalize_corners,
    reads_tag_code,
    reconcile_detections,
    rectify_quad,
    refine_tag_border,
    tag_grids,
)
from umi.perception.gripper.sampling import DetectionProgress, ProgressCallback, SampledDetectionCache

MeasureDistance = Callable[[np.ndarray], tuple[float, str]]

_CORNER_TOLERANCE_PX = 1.5
RECIPE = 'raw_border_consensus_v6'
_DIRECT_METHODS = ('native', 'clahe', 'local_contrast', 'consensus')


def missing_runs(valid: NDArray[np.bool_]) -> NDArray[np.int64]:
    """返回缺失段 [begin, end)，包括首尾；所有无效原因都计为缺失。"""
    boundaries = np.flatnonzero(np.diff(np.r_[False, ~valid, False]))
    return boundaries.reshape(-1, 2)


def _recovery_batch(pending: np.ndarray, quick_corners: np.ndarray, gaps: np.ndarray,
                    limit: int, batch_size: int) -> np.ndarray:
    available = np.flatnonzero(pending)
    if not len(available):
        return available
    if not len(gaps):
        return recovery_order(available, quick_corners)[:batch_size]
    begin, end = max(gaps, key=lambda interval: interval[1] - interval[0])
    candidates = available[(available >= begin) & (available < end)]
    if not len(candidates):
        return candidates
    centre = int(candidates[np.argmin(np.abs(candidates - (begin + end) // 2))])
    # 先修复长缺口中间的一小段；若连续 limit+1 帧完成补检仍无效，其他帧无法桥接它。
    window_size = min(batch_size, limit + 1, int(end - begin))
    left = max(int(begin), min(centre - window_size // 2, int(end) - window_size))
    return candidates[(candidates >= left) & (candidates < left + window_size)]


def recover_conventional(detections: SampledDetectionCache, measure: MeasureDistance,
                         distances_mm: np.ndarray, sources: np.ndarray, valid: np.ndarray, *,
                         min_valid_fraction: float, max_missing_frames: int,
                         batch_size: int | None = None,
                         recovery_candidate_limit: int | None = None,
                         full_search_interval: int | None = None,
                         progress: ProgressCallback | None) -> str:
    frame_count = len(valid)
    if progress:
        valid_count = int(valid.sum())
        progress(f'三维中心距有效 {valid_count}/{frame_count} 帧'
                 f'（{valid_count / frame_count:.1%}），要求至少 {min_valid_fraction:.1%}，'
                 f'连续缺失最多 {max_missing_frames} 帧')
    pending = ~valid & ~detections.blocked & ~detections.attempted & np.isfinite(detections.native_times_s)
    reporter = DetectionProgress('标签补检', int(pending.sum()), progress)
    recovered_count = 0

    def on_recovered(valid_count):
        nonlocal recovered_count
        recovered_count += 1
        reporter.update(recovered_count,
                        detail=f'，当前有效 {valid_count}/{frame_count} 帧（{valid_count / frame_count:.1%}）')

    def read_candidates(rows, *, is_needed):
        return _recover_samples(
            detections, rows, is_needed=is_needed,
            candidate_limit=recovery_candidate_limit,
            full_search_interval=full_search_interval,
        )

    effective_batch_size = (
        batch_size if batch_size is not None else reconstruction.gripper_tag_detection_defaults()['recovery_batch_size']
    )
    stop_reason = _recover_missing(detections.quick_corners, pending, read_candidates, measure,
                                   distances_mm, sources, valid, min_valid_fraction, max_missing_frames,
                                   effective_batch_size, on_recovered)
    if recovered_count:
        reporter.total = recovered_count
        reporter.update(recovered_count, force=True)
    return stop_reason


def _recover_missing(quick_corners, pending, read_candidates, measure, distances_mm, sources, valid,
                     min_valid_fraction, limit, batch_size, on_recovered):
    """Select recovery batches and stop once the measurement coverage can be decided."""
    frame_count = len(valid)
    valid_count = int(valid.sum())
    required_count = ceil(frame_count * Fraction(str(min_valid_fraction)))

    def check_status():
        gaps = missing_runs(valid)
        overlong = gaps[gaps[:, 1] - gaps[:, 0] > limit]
        if not len(overlong) and valid_count / frame_count >= min_valid_fraction:
            return overlong, 'accepted'
        # 连续缺失且无法继续补检的帧组成不可恢复的缺口。
        if len(overlong) and any(end - begin > limit for begin, end in missing_runs(valid | pending)):
            return overlong, 'unrecoverable_gap'
        return overlong, None

    def is_needed(index: int) -> bool:
        return valid_count < required_count or any(begin <= index < end for begin, end in gaps)

    gaps, stop_reason = check_status()
    while stop_reason is None:
        batch = _recovery_batch(pending, quick_corners, gaps, limit, batch_size)
        if not len(batch):
            stop_reason = 'recovery_exhausted'
            break
        with closing(read_candidates(batch, is_needed=is_needed)) as recovered:
            for index, corners in recovered:
                distances_mm[index], sources[index] = measure(corners)
                valid[index] = sources[index] == 'two_tags' and np.isfinite(distances_mm[index])
                pending[index] = False
                valid_count += int(valid[index])
                on_recovered(valid_count)
                gaps, stop_reason = check_status()
                if stop_reason is not None:
                    break
    return stop_reason

@dataclass(frozen=True)
class VerifiedRecovery:
    stop_reason: str
    gaps: list[dict]
    short: dict | None


def recover_verified(detections: SampledDetectionCache, measure: MeasureDistance,
                     distances_mm: np.ndarray, sources: np.ndarray, valid: np.ndarray, *,
                     stop_reason: str, max_missing_frames: int, fingerprint: dict,
                     batch_size: int | None = None,
                     recovery_candidate_limit: int | None = None,
                     full_search_interval: int | None = None,
                     progress: ProgressCallback | None) -> VerifiedRecovery:
    """先复核超限缺口，再补短缺口。每个阶段保留自己的接受规则。"""
    gap_reports = []
    if stop_reason != 'accepted':
        gaps = missing_runs(valid)
        overlong = gaps[gaps[:, 1] - gaps[:, 0] > max_missing_frames]
        gap_reports = _recover_long(
            detections, overlong, valid, measure, distances_mm, sources, fingerprint, progress,
            candidate_limit=recovery_candidate_limit, full_search_interval=full_search_interval,
        )
        if gap_reports:
            stop_reason = 'verified_gaps_insufficient'

    eligible = ~valid & ~detections.blocked & np.isfinite(detections.native_times_s)
    eligible &= np.isin(sources, ('missing', 'high_reprojection_error'))
    for begin, end in missing_runs(valid):
        if end - begin > max_missing_frames:
            eligible[begin:end] = False
    short_report = None
    if len(short_rows := np.flatnonzero(eligible)):
        budget = (
            batch_size if batch_size is not None
            else reconstruction.gripper_tag_detection_defaults()['recovery_batch_size']
        )
        ordered = recovery_order(short_rows, detections.corners)
        short_report = _recover_short(
            detections, np.sort(ordered[:budget]), valid, measure, distances_mm, sources, fingerprint, progress,
            candidate_limit=recovery_candidate_limit, full_search_interval=full_search_interval,
        )
    return VerifiedRecovery(stop_reason, gap_reports, short_report)


def recovery_order(indices: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """优先已看到标签的帧；每组从中间向两侧展开，分散补检时间点。"""
    visible_count = np.isfinite(corners).all(axis=(2, 3)).sum(axis=1)
    ordered = []
    for count in (2, 1, 0):
        candidates = indices[visible_count[indices] == count]
        intervals = [(0, len(candidates))]
        for begin, end in intervals:
            if begin >= end:
                continue
            midpoint = (begin + end) // 2
            ordered.append(int(candidates[midpoint]))
            intervals.extend(((begin, midpoint), (midpoint + 1, end)))
    return np.asarray(ordered, dtype=np.int64)


def _conventional_detector(roi_px, quick_corners, *, candidate_limit, search_interval):
    """Build the same native-image detector used by the conventional recovery pass."""
    visible = quick_corners[np.isfinite(quick_corners).all(axis=(2, 3))]
    bounds = roi_px
    if len(visible):
        vertices = visible.reshape(-1, 2)
        padding = max(96, int(np.ceil(np.linalg.norm(np.roll(visible, 1, axis=1) - visible, axis=2).max() * 4)))
        minimum, maximum = vertices.min(axis=0), vertices.max(axis=0)
        left, top, right, bottom = roi_px
        bounds = (max(left, int(minimum[0]) - padding), max(top, int(minimum[1]) - padding),
                  min(right, int(maximum[0]) + padding + 1), min(bottom, int(maximum[1]) + padding + 1))
    local = FrameDetector(bounds, candidate_limit=candidate_limit, inner_black_border=True)
    full = FrameDetector(roi_px, candidate_limit=candidate_limit, inner_black_border=True) if bounds != roi_px else local

    def detect(index, frame):
        return (full if index % search_interval == 0 else local).detect(frame)

    return detect


def _native_detector(roi_px, quick_corners, *, candidate_limit=None, full_search_interval=None):
    parameters = reconstruction.gripper_tag_detection_defaults()
    return _conventional_detector(
        roi_px, quick_corners,
        candidate_limit=parameters['recovery_candidate_limit'] if candidate_limit is None else candidate_limit,
        search_interval=parameters['full_search_interval'] if full_search_interval is None else full_search_interval,
    )


def _recover_samples(cache: SampledDetectionCache, indices: np.ndarray, *,
                     is_needed: Callable[[int], bool],
                     candidate_limit: int | None = None,
                     full_search_interval: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    detect = _native_detector(
        cache.roi_px, cache.quick_corners,
        candidate_limit=candidate_limit, full_search_interval=full_search_interval,
    )
    try:
        for index, native_time, frame in sampling.sampled_frames(cache.video, cache.query_times_s, indices):
            if not is_needed(index):
                continue
            if frame is None or abs(native_time - cache.native_times_s[index]) > 1e-8:
                raise ValueError('标签补检与快速检测的原片时间戳不一致')
            detected = detect(index, frame)
            quick = FrameDetection.from_target_corners(cache.quick_corners[index])
            reconciled = reconcile_detections(quick, detected)
            cache.recovered_corners[index] = reconciled.target_corners()
            cache.attempted[index] = True
            yield index, cache.recovered_corners[index]
    finally:
        cache.save_recovered()


def _local_contrast(gray):
    gray = gray.astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 4)
    scale = cv2.GaussianBlur(abs(detail), (0, 0), 4)
    return np.clip(128. + 70. * detail / (scale + 4.), 0., 255.).astype(np.uint8)


class _Tracker:
    def __init__(self, anchors):
        self.previous = np.float32(anchors).copy()
        self.grids = []
        self.templates = []
        for cells in tag_grids():
            marker = np.repeat(np.repeat(cells, 12, axis=0), 12, axis=1)
            self.grids.append(cells > 0)
            margin = np.pad(marker, 6, constant_values=180)
            self.templates.append(normalize_corners(cv2.GaussianBlur(margin, (0, 0), 0.9)))

    def observe(self, gray):
        verified = np.full((2, 4, 2), np.nan, np.float32)
        for tag, previous in enumerate(self.previous):
            patch, transform = rectify_quad(gray, previous)
            try:
                correlation, warp = cv2.findTransformECC(
                    self.templates[tag],
                    normalize_corners(patch),
                    np.eye(3, dtype=np.float32),
                    cv2.MOTION_HOMOGRAPHY,
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1e-4),
                    None,
                    3,
                )
            except cv2.error:
                continue  # Singular alignment or no convergence on this exposure.
            corners = cv2.perspectiveTransform(UNIT_SQUARE[None], transform @ warp)[0]
            if (
                not np.isfinite(correlation)
                or correlation < 0.5
                or not np.isfinite(corners).all()
                or np.max(np.linalg.norm(corners - previous, axis=1)) > 25
                or not cv2.isContourConvex(corners)
                or np.any(corners < 0)
                or np.any(corners >= [gray.shape[1], gray.shape[0]])
            ):
                continue
            # An alignment is a search seed. Only a fresh read of all 36 cells
            # on raw pixels can supply a measurement.
            self.previous[tag] = corners
            patch, _ = rectify_quad(gray, corners)
            if reads_tag_code(patch, self.grids[tag], local_contrast=True):
                verified[tag] = corners
        return verified


def _agree(first, second):
    return bool(np.max(np.linalg.norm(first - second, axis=-1)) <= _CORNER_TOLERANCE_PX)


def _compatible(reference, candidate):
    return not reference.has_duplicate_targets and reconcile_detections(reference, candidate) is candidate


class _DirectDetector:
    def __init__(self, roi, measure, *, candidate_limit: int | None = None, full_search_interval: int | None = None):
        left, top, right, bottom = roi
        self.origin = np.float32([left, top])
        self.measure = measure
        self.detector = MarkerDetector(
            (0, 0, right - left, bottom - top), fast=True,
            candidate_limit=candidate_limit, full_search_interval=full_search_interval,
            inner_black_border=True,
        )
        self.contrast = cv2.createCLAHE(3, (10, 4))
        self.grids = tuple(cells > 0 for cells in tag_grids())

    def _valid(self, gray, corners):
        return np.isfinite(self.measure(corners)[0]) and all(
            reads_tag_code(rectify_quad(gray, c - self.origin)[0], grid, local_contrast=True)
            for c, grid in zip(corners, self.grids)
        )

    def detect(self, gray, references, *, include_native=False):
        candidates = [('native', reference) for reference in references] if include_native else []
        candidates += [(name, self.detector.detect(transform(gray)).translated(self.origin))
                       for name, transform in (('clahe', self.contrast.apply), ('local_contrast', _local_contrast))]
        edge_image = cv2.GaussianBlur(gray, (3, 3), .65).astype(np.float32)
        accepted = []
        geometric = np.full((2, 4, 2), np.nan, np.float32)
        for method, detection in candidates:
            if detection.has_duplicate_targets or any(not _compatible(ref, detection) for ref in references):
                return geometric, 'conflict'
            references.append(detection)
            seed = detection.target_corners()
            if not np.isfinite(seed).all():
                continue
            if not np.isfinite(geometric).all() and np.isfinite(self.measure(seed)[0]):
                geometric = seed
            fitted = np.asarray([refine_tag_border(edge_image, c) for c in seed - self.origin]) + self.origin
            if self._valid(gray, fitted):
                accepted.append((fitted, method))
            elif self._valid(gray, seed):
                accepted.append((seed, method))
        if not accepted:
            return geometric, 'missing'
        if len(accepted) == 1:
            return accepted[0]
        if any(not _agree(corners, other) for index, (corners, _) in enumerate(accepted)
               for other, _ in accepted[:index]):
            return geometric, 'conflict'
        combined = np.mean([corners for corners, _ in accepted], axis=0)
        return (combined, 'consensus') if self._valid(gray, combined) else (geometric, 'conflict')


@dataclass(frozen=True)
class _GapEvidence:
    forward: np.ndarray
    direct: np.ndarray
    direct_method: str
    references: list[FrameDetection]
    observed: np.ndarray


def _native_observed_corners(references: list[FrameDetection]) -> np.ndarray:
    """Extract per-tag corners consistently observed in native detections before enhancement."""
    observed = np.full((2, 4, 2), np.nan, np.float32)
    per_tag = ([], [])
    for reference in references:
        corners = reference.target_corners()
        for tag in (0, 1):
            if np.isfinite(corners[tag]).all():
                per_tag[tag].append(corners[tag])
    for tag in (0, 1):
        candidates = per_tag[tag]
        if len(candidates) == 1:
            observed[tag] = candidates[0]
        elif len(candidates) > 1 and all(
            _agree(first, second)
            for index, first in enumerate(candidates)
            for second in candidates[:index]
        ):
            observed[tag] = candidates[-1]
    return observed


def _select_tracked_candidate(
    forward_corners: np.ndarray,
    reverse_corners: np.ndarray,
    observed: np.ndarray,
    measure: MeasureDistance,
) -> np.ndarray | None:
    """Build a valid pair from bidirectional tracks, allowing single-tag native complement."""
    tag_agreed = [False, False]
    tag_tracked = np.full((2, 4, 2), np.nan, np.float32)
    for tag in (0, 1):
        if (
            np.isfinite(forward_corners[tag]).all()
            and np.isfinite(reverse_corners[tag]).all()
            and _agree(reverse_corners[tag], forward_corners[tag])
        ):
            tag_agreed[tag] = True
            tag_tracked[tag] = (reverse_corners[tag] + forward_corners[tag]) * 0.5

    candidates = []
    if tag_agreed[0] and tag_agreed[1]:
        candidates.append(np.stack((tag_tracked[0], tag_tracked[1])))
    if any(tag_agreed):
        for tracked_tag in (0, 1):
            other = 1 - tracked_tag
            if not tag_agreed[tracked_tag] or not np.isfinite(observed[other]).all():
                continue
            if tag_agreed[other] and not _agree(observed[other], tag_tracked[other]):
                continue
            hybrid = np.full((2, 4, 2), np.nan, np.float32)
            hybrid[tracked_tag] = tag_tracked[tracked_tag]
            hybrid[other] = observed[other]
            candidates.append(hybrid)

    for candidate in candidates:
        if np.isfinite(measure(candidate)[0]):
            return candidate
    return None


@dataclass(frozen=True)
class _VerifiedObservations:
    roi_px: tuple[int, int, int, int]
    quick_corners: np.ndarray
    recovered_corners: np.ndarray
    attempted: np.ndarray
    blocked: np.ndarray


_ReadExposures = Callable[[np.ndarray], Iterator[tuple[int, object, np.ndarray]]]


def _reanchor_tracker(
    tracker: _Tracker,
    gray: np.ndarray,
    origin: np.ndarray,
    observed: np.ndarray,
    tracked_corners: np.ndarray,
) -> None:
    """Refresh ECC search seeds from verified per-frame native detections to bound drift."""
    for tag in (0, 1):
        if not np.isfinite(observed[tag]).all():
            continue
        local = (observed[tag] - origin).astype(np.float32)
        if np.isfinite(tracked_corners[tag]).all() and _agree(observed[tag], tracked_corners[tag]):
            tracker.previous[tag] = local
        elif (
            not np.isfinite(tracked_corners[tag]).all()
            and cv2.isContourConvex(local)
            and not np.any(local < 0)
            and not np.any(local >= [gray.shape[1], gray.shape[0]])
            and reads_tag_code(rectify_quad(gray, local)[0], tracker.grids[tag], local_contrast=True)
        ):
            tracker.previous[tag] = local


def _measure_gap(observations: _VerifiedObservations, exposures: _ReadExposures, conventional,
                 begin, end, anchors, measure, *, candidate_limit=None, full_search_interval=None):
    """Use two bounded-memory sweeps. Rows [begin, end) exclude both anchors."""
    left, top, _, _ = observations.roi_px
    origin = np.float32([left, top])
    indices = np.arange(begin - 1, end + 1)
    forward = _Tracker(anchors[0] - origin)
    backward = _Tracker(anchors[1] - origin)
    detector = _DirectDetector(
        observations.roi_px, measure,
        candidate_limit=candidate_limit, full_search_interval=full_search_interval,
    )
    result = np.full((end - begin, 2, 4, 2), np.nan, np.float32)
    methods = np.full(end - begin, 'missing', dtype='<U16')
    evidence: dict[int, _GapEvidence] = {}

    for i, frame, gray in exposures(indices):
        forward_corners = forward.observe(gray) + origin
        if not begin <= i < end:
            continue
        j = i - begin
        quick = FrameDetection.from_target_corners(observations.quick_corners[i])
        refs = [quick]
        if observations.attempted[i]:
            full = conventional(i, frame)
            if not _compatible(quick, full):
                methods[j] = 'conflict'
                continue
            refs.append(full)
        if observations.blocked[i]:
            methods[j] = 'conflict'
            continue
        observed = _native_observed_corners(refs)
        _reanchor_tracker(forward, gray, origin, observed, forward_corners)
        direct, method = detector.detect(gray, refs)
        if method == 'conflict':
            methods[j] = 'conflict'
        else:
            evidence[i] = _GapEvidence(forward_corners, direct, method, refs, observed)

    # Decode a short block in time order before traversing it backwards.
    for stop in range(len(indices), 0, -32):
        block = [(i, gray) for i, _, gray in exposures(indices[max(0, stop - 32) : stop])]
        for i, gray in reversed(block):
            reverse = backward.observe(gray) + origin
            forward_pass = evidence.get(i)
            if forward_pass is None:
                continue
            _reanchor_tracker(backward, gray, origin, forward_pass.observed, reverse)
            j = i - begin
            direct = forward_pass.direct
            tracked = _select_tracked_candidate(forward_pass.forward, reverse, forward_pass.observed, measure)
            tracked_ok = tracked is not None
            if tracked_ok:
                candidate = FrameDetection.from_target_corners(tracked)
                if any(not _compatible(ref, candidate) for ref in forward_pass.references):
                    methods[j] = 'conflict'
                    continue
            if tracked_ok and np.isfinite(direct).all() and not _agree(direct, tracked):
                methods[j] = 'conflict'
                continue
            if forward_pass.direct_method != 'missing':
                result[j], methods[j] = direct, forward_pass.direct_method
            elif tracked_ok and all(
                reads_tag_code(rectify_quad(gray, c - origin)[0], grid, local_contrast=True)
                for c, grid in zip(tracked, forward.grids)
            ):
                result[j], methods[j] = tracked, 'template'
    return result, methods


def _apply_candidates(rows, corners, methods, measure, distances, sources, valid, *, accepted_methods):
    for row, candidate, method in zip(rows, corners, methods, strict=True):
        if method in accepted_methods:
            distances[row], sources[row] = measure(candidate)
            valid[row] = np.isfinite(distances[row]) and sources[row] == 'two_tags'
        elif method == 'conflict':
            sources[row] = 'ambiguous_detection'


def _verified_observations(cache: SampledDetectionCache) -> _VerifiedObservations:
    return _VerifiedObservations(cache.roi_px, cache.quick_corners, cache.recovered_corners,
                                 cache.attempted, cache.blocked)


def _verify_gap(cache, begin, end, anchors, measure, *, candidate_limit=None, full_search_interval=None):
    observations = _verified_observations(cache)
    conventional = _native_detector(
        observations.roi_px, observations.quick_corners,
        candidate_limit=candidate_limit, full_search_interval=full_search_interval,
    )
    exposures = sampling.verified_exposures(
        cache, allow_unmatched=True, mismatch='双向补检与原始检测的曝光时刻不一致')
    return _measure_gap(
        observations, exposures, conventional, begin, end, anchors, measure,
        candidate_limit=candidate_limit, full_search_interval=full_search_interval,
    )


def _recover_long(cache, gaps, valid, measure, distances, sources, fingerprint, progress, *,
                  candidate_limit=None, full_search_interval=None):
    """Cache verified native corners separately from all conventional detections."""
    reports = []
    corners = cache.corners
    for begin, end in gaps:
        begin, end = int(begin), int(end)
        if begin == 0 or end == len(valid):
            continue
        anchors = corners[[begin - 1, end]]
        inputs = dict(method=RECIPE, base=fingerprint, rows=[begin, end])
        recovered, methods, cache_key = sampling.verified_candidates(
            cache.directory / 'verified_gaps', inputs,
            lambda b=begin, e=end, a=anchors: _verify_gap(
                cache, b, e, a, measure,
                candidate_limit=candidate_limit, full_search_interval=full_search_interval,
            ),
            mismatch='双向夹爪补检缓存不一致', progress=progress, message=f'双向夹爪标签补检：第 {begin}–{end - 1} 帧')
        _apply_candidates(range(begin, end), recovered, methods, measure, distances, sources, valid,
                          accepted_methods=(*_DIRECT_METHODS, 'template'))
        labels, counts = np.unique(methods, return_counts=True)
        reports.append(
            dict(
                start_row=begin,
                end_row=end - 1,
                counts=dict(zip(labels.tolist(), counts.tolist())),
                accepted_rows=(begin + np.flatnonzero(valid[begin:end])).tolist(),
                cache_key=cache_key,
            )
        )
    return reports


def _measure_direct_rows(observations: _VerifiedObservations, exposures: _ReadExposures, rows, measure, *,
                         candidate_limit=None, full_search_interval=None):
    detector = _DirectDetector(
        observations.roi_px, measure,
        candidate_limit=candidate_limit, full_search_interval=full_search_interval,
    )
    recovered, methods = [], []
    for row, _, gray in exposures(rows):
        references = [FrameDetection.from_target_corners(observations.quick_corners[row])]
        if observations.attempted[row]:
            references.append(FrameDetection.from_target_corners(observations.recovered_corners[row]))
        corners, method = detector.detect(gray, references, include_native=True)
        recovered.append(corners)
        methods.append(method)
    return np.asarray(recovered), np.asarray(methods)


def _recover_short(cache, rows, valid, measure, distances, sources, fingerprint, progress, *,
                   candidate_limit=None, full_search_interval=None):
    inputs = dict(method=RECIPE, base=fingerprint, short_rows=rows.tolist())

    def compute():
        exposures = sampling.verified_exposures(
            cache, allow_unmatched=False, mismatch='夹爪短缺口补检与原始检测的曝光时刻不一致')
        return _measure_direct_rows(
            _verified_observations(cache), exposures, rows, measure,
            candidate_limit=candidate_limit, full_search_interval=full_search_interval,
        )

    recovered, methods, cache_key = sampling.verified_candidates(
        cache.directory / 'short_gaps', inputs, compute,
        mismatch='夹爪短缺口补检缓存不一致', progress=progress, message=f'夹爪短缺口补检：{len(rows)} 帧')
    _apply_candidates(rows, recovered, methods, measure, distances, sources, valid,
                      accepted_methods=_DIRECT_METHODS)
    return dict(attempted_rows=len(rows), accepted_rows=rows[valid[rows]].tolist(),
                conflicting_rows=rows[methods == 'conflict'].tolist(), cache_key=cache_key)
