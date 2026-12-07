"""Deterministic A/B frame screening, blur filtering, gap diagnostics and coarse time-offset estimation."""

from __future__ import annotations

import math
import threading
import zipfile
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from umi.calibration.pipeline.board_detection import GridDetector
from umi.calibration.solve import board_pnp
from umi.config.parameter_models import (
    BoardParameters,
    CameraImuSelectionParameters,
    IntrinsicsSelectionParameters,
)
from umi.devices.x3.factory_geometry import Kb4Model
from umi.infra import provenance as artifact_identity
from umi.infra.files import atomic_file

SCREEN_CACHE_VERSION = 1


@dataclass(frozen=True)
class ScreenedFrame:
    """Fast native-resolution screening summary for one EuRoC camera frame."""

    index: int
    timestamp_ns: int
    dets: dict[int, np.ndarray]
    sharpness: float

    @property
    def n_tags(self) -> int:
        return len(self.dets)


def read_cam_rows(euroc: Path) -> list[tuple[int, str]]:
    """Read (timestamp_ns, filename) rows from an EuRoC folder; return [] if absent."""
    cam_csv = Path(euroc) / 'mav0' / 'cam0' / 'data.csv'
    if not cam_csv.is_file():
        return []
    rows: list[tuple[int, str]] = []
    for line in cam_csv.read_text(encoding='utf-8').splitlines():
        text = line.strip()
        if not text or text.startswith('#'):
            continue
        ts, name = text.split(',')[:2]
        rows.append((int(ts.strip()), name.strip()))
    return rows


def tag_region_sharpness(gray: np.ndarray, dets: dict[int, np.ndarray]) -> float:
    """Contrast-normalized edge sharpness computed strictly inside detected AprilTag boxes."""
    if not dets or gray.ndim != 2:
        return 0.0
    height, width = gray.shape
    scores: list[float] = []
    for corners in dets.values():
        pts = np.asarray(corners, dtype=float)
        if pts.shape != (4, 2) or not np.isfinite(pts).all():
            continue
        x0 = max(0, int(math.floor(float(pts[:, 0].min()))) - 4)
        y0 = max(0, int(math.floor(float(pts[:, 1].min()))) - 4)
        x1 = min(width, int(math.ceil(float(pts[:, 0].max()))) + 5)
        y1 = min(height, int(math.ceil(float(pts[:, 1].max()))) + 5)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        patch = gray[y0:y1, x0:x1].astype(np.float32, copy=False)
        lo, hi = np.percentile(patch, (5.0, 95.0))
        contrast = float(hi - lo)
        if contrast < 10.0:
            scores.append(0.0)
            continue
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)
        scores.append(float(np.percentile(grad_mag, 90.0)) / contrast)
    return float(np.median(scores)) if scores else 0.0


def _load_screen_cache(cache: Path, key: str) -> list[ScreenedFrame] | None:
    try:
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved['identity'].item()) != key:
                return None
            indices = saved['indices']
            timestamps = saved['timestamps']
            sharpness = saved['sharpness']
            det_frames = saved['det_frames']
            det_tags = saved['det_tags']
            det_corners = saved['det_corners']
            if not (indices.ndim == 1 and timestamps.shape == indices.shape and sharpness.shape == indices.shape):
                return None
            if det_frames.shape != det_tags.shape or det_corners.shape != (len(det_tags), 4, 2):
                return None
            by_frame: dict[int, dict[int, np.ndarray]] = {int(idx): {} for idx in indices}
            for frame_idx, tag_id, corners in zip(det_frames, det_tags, det_corners):
                by_frame[int(frame_idx)][int(tag_id)] = np.asarray(corners, dtype=float)
            return [
                ScreenedFrame(int(idx), int(ts), by_frame[int(idx)], float(score))
                for idx, ts, score in zip(indices, timestamps, sharpness)
            ]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def _save_screen_cache(cache: Path, key: str, screened: list[ScreenedFrame]) -> None:
    corner_rows = [(frame.index, tag_id, corners) for frame in screened for tag_id, corners in frame.dets.items()]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(cache) as temporary, temporary.open('wb') as stream:
        np.savez_compressed(
            stream,
            identity=key,
            indices=np.asarray([frame.index for frame in screened], dtype=np.int64),
            timestamps=np.asarray([frame.timestamp_ns for frame in screened], dtype=np.int64),
            sharpness=np.asarray([frame.sharpness for frame in screened], dtype=float),
            det_frames=np.asarray([entry[0] for entry in corner_rows], dtype=np.int64),
            det_tags=np.asarray([entry[1] for entry in corner_rows], dtype=np.int64),
            det_corners=np.asarray([entry[2] for entry in corner_rows], dtype=float).reshape(-1, 4, 2),
        )


def screen_euroc_frames(
    euroc: Path,
    *,
    step: int = 1,
    workers: int = 4,
    cache: Path | None = None,
    source_identity: str | None = None,
    cancelled=None,
) -> list[ScreenedFrame]:
    """Run fast native-resolution (up=1.0, refine=False) AprilGrid screening with optional disk cache."""
    euroc = Path(euroc)
    rows = read_cam_rows(euroc)
    if not rows:
        return []
    key = None
    if cache is not None and source_identity is not None:
        key = artifact_identity.canonical_hash(dict(
            version=SCREEN_CACHE_VERSION,
            source=source_identity,
            step=int(step),
            n_rows=len(rows),
        ))
        cached = _load_screen_cache(cache, key)
        if cached is not None:
            return cached

    data_dir = euroc / 'mav0' / 'cam0' / 'data'
    local = threading.local()

    def detect_one(idx: int) -> ScreenedFrame | None:
        if cancelled is not None and cancelled.is_set():
            raise CancelledError('帧筛选已取消')
        if not hasattr(local, 'det'):
            local.det = GridDetector(refine=False)
        ts_ns, name = rows[idx]
        gray = cv2.imread(str(data_dir / name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None
        dets = local.det.detect(gray)
        score = tag_region_sharpness(gray, dets) if dets else 0.0
        return ScreenedFrame(idx, ts_ns, dets, score)

    indices = list(range(0, len(rows), max(1, int(step))))
    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        screened_frames = [frame for frame in pool.map(detect_one, indices) if frame is not None]
    screened_frames.sort(key=lambda frame: frame.timestamp_ns)
    if cache is not None and key is not None:
        _save_screen_cache(cache, key, screened_frames)
    return screened_frames


def estimate_coarse_time_offset_ns(
    pose_times_s: np.ndarray,
    rotations: np.ndarray,
    imu_times_s: np.ndarray,
    imu_gyro: np.ndarray,
    *,
    max_offset_ms: float = 50.0,
    step_ms: float = 0.5,
) -> dict:
    """Estimate coarse t_imu - t_cam offset (ns) by correlating visual angular speed with gyro norm."""
    t_cam = np.asarray(pose_times_s, dtype=float)
    rots = np.asarray(rotations, dtype=float)
    t_imu = np.asarray(imu_times_s, dtype=float)
    gyr = np.asarray(imu_gyro, dtype=float)
    if len(t_cam) < 25 or len(t_imu) < 50:
        return dict(status='insufficient', offset_ns=0, correlation=0.0, pairs=0)

    dt = np.diff(t_cam)
    usable = (dt >= 0.005) & (dt <= 0.12)
    ids = np.flatnonzero(usable)
    if len(ids) < 20:
        return dict(status='insufficient', offset_ns=0, correlation=0.0, pairs=int(len(ids)))

    rel_rot = rots[ids].transpose(0, 2, 1) @ rots[ids + 1]
    omega_vis = np.linalg.norm(Rotation.from_matrix(rel_rot).as_rotvec(), axis=1) / dt[ids]
    t_mid = 0.5 * (t_cam[ids] + t_cam[ids + 1])

    vis_std = float(np.std(omega_vis))
    if not math.isfinite(vis_std) or vis_std < 0.1:
        return dict(status='insufficient', offset_ns=0, correlation=0.0, pairs=int(len(ids)))
    vis_centered = (omega_vis - float(np.mean(omega_vis))) / vis_std

    gyro_norm = np.linalg.norm(gyr, axis=1)
    imu_dt = float(np.median(np.diff(t_imu)))
    smooth_n = max(1, int(round(float(np.median(dt[ids])) / max(imu_dt, 1e-4))))
    if smooth_n > 1 and smooth_n < len(gyro_norm):
        kernel = np.ones(smooth_n, dtype=float) / smooth_n
        gyro_smooth = np.convolve(gyro_norm, kernel, mode='same')
    else:
        gyro_smooth = gyro_norm

    offsets_s = np.arange(-max_offset_ms, max_offset_ms + 0.5 * step_ms, step_ms, dtype=float) * 1e-3
    corrs = np.full(len(offsets_s), -1.0, dtype=float)
    t_lo, t_hi = float(t_imu[0]), float(t_imu[-1])
    for i, tau in enumerate(offsets_s):
        q = t_mid + tau
        mask = (q >= t_lo) & (q <= t_hi)
        if int(mask.sum()) < 20:
            continue
        sampled = np.interp(q[mask], t_imu, gyro_smooth)
        s_std = float(np.std(sampled))
        if s_std < 1e-6:
            continue
        v_sub = vis_centered[mask]
        v_sub_std = float(np.std(v_sub))
        if v_sub_std < 1e-6:
            continue
        corrs[i] = float(np.mean(((v_sub - np.mean(v_sub)) / v_sub_std) * ((sampled - np.mean(sampled)) / s_std)))

    best_idx = int(np.argmax(corrs))
    best_corr = float(corrs[best_idx])
    if best_corr <= 0.0:
        return dict(status='insufficient', offset_ns=0, correlation=0.0, pairs=int(len(ids)))

    tau_best = float(offsets_s[best_idx])
    if 0 < best_idx < len(offsets_s) - 1:
        y0, y1, y2 = float(corrs[best_idx - 1]), float(corrs[best_idx]), float(corrs[best_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-12:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            tau_best += delta * (step_ms * 1e-3)

    return dict(
        status='ok',
        offset_ns=int(round(tau_best * 1e9)),
        correlation=round(best_corr, 4),
        pairs=int(len(ids)),
    )


def _sustained_bounds(
    timestamps_ns: list[int],
    *,
    min_run: int = 3,
    max_step_ns: int = 120_000_000,
) -> tuple[int, int]:
    """Return inclusive indices of the first and last sustained visible run to reject isolated edge frames."""
    n = len(timestamps_ns)
    if n <= min_run:
        return 0, n - 1

    def is_contiguous(start: int) -> bool:
        return all(
            timestamps_ns[start + k + 1] - timestamps_ns[start + k] <= max_step_ns
            for k in range(min_run - 1)
        )

    first = 0
    for i in range(n - min_run + 1):
        if is_contiguous(i):
            first = i
            break
    last = n - 1
    for i in range(n - 1, min_run - 2, -1):
        if is_contiguous(i - min_run + 1):
            last = i
            break
    if last < first:
        return 0, n - 1
    return first, last


def _drop_blur_gap_aware(
    frames: list[ScreenedFrame],
    *,
    blur_ratio: float,
    max_gap_s: float,
    minimum_kept: int,
) -> tuple[list[ScreenedFrame], int]:
    """Drop extreme interior blur outliers without ever breaking visual continuity past max_gap_s."""
    if len(frames) <= max(3, minimum_kept):
        return frames, 0
    sharp_values = np.asarray([frame.sharpness for frame in frames], dtype=float)
    median_sharp = float(np.median(sharp_values))
    if median_sharp <= 0.0:
        return frames, 0
    threshold = blur_ratio * median_sharp
    max_gap_ns = int(round(max_gap_s * 1e9))

    # Never drop first or last frame (preserve trimmed boundary).
    blur_indices = [idx for idx in range(1, len(frames) - 1) if frames[idx].sharpness < threshold]
    blur_indices.sort(key=lambda idx: (frames[idx].sharpness, frames[idx].timestamp_ns))
    is_kept = [True] * len(frames)
    kept_count = len(frames)
    dropped = 0
    for idx in blur_indices:
        if kept_count <= minimum_kept:
            break
        prev_idx = idx - 1
        while prev_idx >= 0 and not is_kept[prev_idx]:
            prev_idx -= 1
        next_idx = idx + 1
        while next_idx < len(frames) and not is_kept[next_idx]:
            next_idx += 1
        if prev_idx < 0 or next_idx >= len(frames):
            continue
        if frames[next_idx].timestamp_ns - frames[prev_idx].timestamp_ns <= max_gap_ns:
            is_kept[idx] = False
            kept_count -= 1
            dropped += 1
    return [frame for frame, keep in zip(frames, is_kept) if keep], dropped


def _max_gap_seconds(timestamps_ns: list[int]) -> float:
    if len(timestamps_ns) < 2:
        return 0.0
    diffs = np.diff(np.asarray(timestamps_ns, dtype=np.int64))
    return round(float(diffs.max()) / 1e9, 4)


_BASALT_SPLINE_KNOT_NS = 10_000_000
_BASALT_MIN_TAIL_KNOT_NS = 2_500_000
_BASALT_TAIL_BACKOFF_NS = 2_000_000


def _avoid_basalt_tail_knot_sliver(
    imu_ts_ns: np.ndarray,
    imu_lo: int,
    imu_hi: int,
    *,
    min_hi: int,
) -> int:
    """Keep Basalt's 10 ms quintic B-spline from allocating a near-empty final knot interval.

    When ``(last_imu - first_imu) % 10 ms`` is a tiny sliver (e.g. < 2.5 ms), the
    trailing 5th-order B-spline control point receives near-zero basis weight
    (``u^5``), causing Newton increments to blow up and locking LM at ``lambda = 100``.
    Trimming 2–4.5 ms off the trailing IMU padding moves the end safely into the
    previous knot segment while preserving ample padding past the last camera frame.
    """
    if len(imu_ts_ns) < 2 or imu_hi <= imu_lo:
        return imu_hi
    i0 = int(np.searchsorted(imu_ts_ns, imu_lo, side='left'))
    i1 = int(np.searchsorted(imu_ts_ns, imu_hi, side='right')) - 1
    if i0 < 0 or i1 <= i0 or i1 >= len(imu_ts_ns):
        return imu_hi
    span_ns = int(imu_ts_ns[i1]) - int(imu_ts_ns[i0])
    rem_ns = span_ns % _BASALT_SPLINE_KNOT_NS
    if rem_ns < _BASALT_MIN_TAIL_KNOT_NS:
        trimmed = int(imu_ts_ns[i1]) - rem_ns - _BASALT_TAIL_BACKOFF_NS
        if trimmed >= min_hi:
            return trimmed
    return imu_hi


def select_camera_imu_frames(
    euroc: Path,
    kb4: Kb4Model | None,
    grid: dict | None,
    parameters: CameraImuSelectionParameters,
    *,
    board_parameters: BoardParameters | None = None,
    workers: int = 4,
    cache: Path | None = None,
    source_identity: str | None = None,
    cancelled=None,
) -> dict:
    """Clean B-segment frames before bag packing: tag/PnP filter, head/tail trim, gap-aware blur drop and coarse toff."""
    noop = dict(
        active=False,
        selected_timestamps_ns=None,
        imu_window_ns=None,
        prealign_toff_ns=0,
        stats=dict(enabled=bool(parameters.enabled), active=False),
    )
    if not parameters.enabled:
        return noop
    euroc = Path(euroc)
    screened = screen_euroc_frames(
        euroc, step=1, workers=workers, cache=cache, source_identity=source_identity, cancelled=cancelled
    )
    if not screened:
        return noop

    total_frames = len(screened)
    tag_ok = [item for item in screened if item.n_tags >= parameters.min_tags]
    dropped_low_tag = total_frames - len(tag_ok)

    pnp_poses: dict[int, np.ndarray] = {}
    dropped_pnp = 0
    if kb4 is not None and grid is not None and tag_ok:
        pts3d = board_pnp.grid_points_3d(grid)
        verified: list[ScreenedFrame] = []
        for item in tag_ok:
            pose = board_pnp.pnp_from_detections(item.dets, kb4, pts3d, parameters=board_parameters)
            if pose is None or pose['reproj_deg_med'] > parameters.max_pnp_reproj_deg:
                dropped_pnp += 1
                continue
            pnp_poses[item.timestamp_ns] = pose['T_bc'][:3, :3]
            verified.append(item)
        candidates = verified
    else:
        candidates = tag_ok

    if not candidates:
        raise ValueError(
            f'B 段未检测到满足条件的有效标定板帧（共 {total_frames} 帧，低标签丢弃 {dropped_low_tag} 帧，PnP 外点丢弃 {dropped_pnp} 帧）；'
            '请检查 B 段标定板清晰度、光照或是否全程出画'
        )

    cand_ts = [item.timestamp_ns for item in candidates]
    first_i, last_i = _sustained_bounds(cand_ts)
    t_first, t_last = cand_ts[first_i], cand_ts[last_i]
    trimmed = candidates[first_i : last_i + 1]

    trimmed_head_frames = sum(1 for item in screened if item.timestamp_ns < t_first)
    trimmed_tail_frames = sum(1 for item in screened if item.timestamp_ns > t_last)

    kept_items, dropped_blur = _drop_blur_gap_aware(
        trimmed,
        blur_ratio=parameters.blur_sharpness_ratio,
        max_gap_s=parameters.max_blur_drop_gap_s,
        minimum_kept=parameters.minimum_kept_frames,
    )
    selected_ts = [item.timestamp_ns for item in kept_items]
    max_gap_s = _max_gap_seconds(selected_ts)

    margin_ns = int(round(parameters.imu_margin_s * 1e9))
    imu_csv = euroc / 'mav0' / 'imu0' / 'data.csv'
    imu_window: tuple[int, int] | None = None
    coarse_toff = dict(status='skipped', offset_ns=0, correlation=0.0, pairs=0)
    imu_data = None
    if imu_csv.is_file():
        loaded_imu = np.loadtxt(imu_csv, delimiter=',', comments='#', ndmin=2)
        if len(loaded_imu) > 0 and loaded_imu.shape[1] >= 7:
            imu_data = loaded_imu
            if pnp_poses and len(kept_items) >= 25:
                pose_ts = np.asarray([item.timestamp_ns for item in kept_items if item.timestamp_ns in pnp_poses], dtype=float) * 1e-9
                rots = np.asarray([pnp_poses[item.timestamp_ns] for item in kept_items if item.timestamp_ns in pnp_poses], dtype=float)
                coarse_toff = estimate_coarse_time_offset_ns(pose_ts, rots, imu_data[:, 0] * 1e-9, imu_data[:, 1:4])

    prealign_toff_ns = 0
    min_apply_ns = int(round(parameters.coarse_toff_min_apply_ms * 1e6))
    if (
        parameters.coarse_toff_prealign_enabled
        and coarse_toff.get('status') == 'ok'
        and coarse_toff.get('correlation', 0.0) >= parameters.coarse_toff_min_corr
        and abs(int(coarse_toff['offset_ns'])) >= min_apply_ns
    ):
        prealign_toff_ns = int(coarse_toff['offset_ns'])

    if imu_data is not None:
        # Ensure IMU window covers both raw and pre-aligned image timestamps plus margin,
        # while avoiding a near-empty trailing 10 ms Basalt B-spline knot interval.
        imu_ts_ns = imu_data[:, 0].astype(np.int64)
        imu_lo = max(int(imu_ts_ns[0]), selected_ts[0] + min(0, prealign_toff_ns) - margin_ns)
        imu_hi = min(int(imu_ts_ns[-1]), selected_ts[-1] + max(0, prealign_toff_ns) + margin_ns)
        min_imu_hi = selected_ts[-1] + max(0, prealign_toff_ns) + min(margin_ns // 2, 50_000_000)
        if imu_hi >= imu_lo:
            imu_hi = _avoid_basalt_tail_knot_sliver(imu_ts_ns, imu_lo, imu_hi, min_hi=min_imu_hi)
            imu_window = (imu_lo, imu_hi)

    span_frames = sum(1 for item in screened if t_first <= item.timestamp_ns <= t_last)
    stats = dict(
        enabled=True,
        active=True,
        total_frames=total_frames,
        kept_frames=len(selected_ts),
        trimmed_head_frames=trimmed_head_frames,
        trimmed_tail_frames=trimmed_tail_frames,
        dropped_low_tag_frames=dropped_low_tag,
        dropped_pnp_frames=dropped_pnp,
        dropped_blur_frames=dropped_blur,
        max_board_gap_s=max_gap_s,
        valid_frame_fraction=round(len(selected_ts) / max(1, span_frames), 3),
        insufficient_frames=len(selected_ts) < parameters.minimum_kept_frames,
        pnp_verified=bool(pnp_poses),
        coarse_toff=coarse_toff,
        prealign_toff_ns=prealign_toff_ns,
    )
    return dict(
        active=True,
        selected_timestamps_ns=selected_ts,
        imu_window_ns=imu_window,
        prealign_toff_ns=prealign_toff_ns,
        stats=stats,
    )


def perspective_tilt_score(dets: dict[int, np.ndarray]) -> float:
    """Fast proxy for board inclination / perspective foreshortening without needing intrinsics."""
    tag_sizes: list[float] = []
    ratios: list[float] = []
    for corners in dets.values():
        pts = np.asarray(corners, dtype=float)
        if pts.shape != (4, 2) or not np.isfinite(pts).all():
            continue
        edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        min_e = float(edges.min())
        if min_e < 1.0:
            continue
        ratios.append(float(edges.max()) / min_e - 1.0)
        tag_sizes.append(float(edges.mean()))
    if not tag_sizes:
        return 0.0
    foreshorten = float(np.median(ratios))
    scale_grad = (max(tag_sizes) / max(min(tag_sizes), 1.0) - 1.0) if len(tag_sizes) >= 2 else 0.0
    return float(min(2.5, 0.5 * foreshorten + 1.2 * scale_grad))


def _filter_sharp_frames(
    frames: list[ScreenedFrame],
    *,
    blur_ratio: float,
    minimum_frames: int,
) -> tuple[list[ScreenedFrame], float]:
    sharp_vals = np.asarray([frame.sharpness for frame in frames], dtype=float)
    median_sharp = float(np.median(sharp_vals))
    if median_sharp <= 0.0:
        return frames, 0.0
    threshold = blur_ratio * median_sharp
    sharp_frames = [frame for frame in frames if frame.sharpness >= threshold]
    floor_count = min(len(frames), minimum_frames)
    if len(sharp_frames) < floor_count:
        by_sharpness = sorted(frames, key=lambda frame: (-frame.sharpness, frame.timestamp_ns))
        sharp_frames = sorted(by_sharpness[:floor_count], key=lambda frame: frame.timestamp_ns)
    return sharp_frames, median_sharp


def _select_round_robin_buckets(
    profiles: list[dict],
    selected_ts: set[int],
    *,
    bucket_key: str,
    bucket_count: int,
    max_per_bucket: int,
    target_frames: int,
    rank_key,
) -> dict[int, int]:
    buckets: dict[int, list[dict]] = {bucket_id: [] for bucket_id in range(bucket_count)}
    for profile in profiles:
        if profile['frame'].timestamp_ns in selected_ts:
            continue
        for bucket_id in profile[bucket_key]:
            buckets[bucket_id].append(profile)
    for bucket in buckets.values():
        bucket.sort(key=rank_key)

    counts = {bucket_id: 0 for bucket_id in range(bucket_count)}
    while len(selected_ts) < target_frames:
        has_progress = False
        for bucket_id in sorted(range(bucket_count), key=lambda b: (counts[b], b)):
            if len(selected_ts) >= target_frames or counts[bucket_id] >= max_per_bucket:
                continue
            chosen = next((p for p in buckets[bucket_id] if p['frame'].timestamp_ns not in selected_ts), None)
            if chosen is None:
                continue
            selected_ts.add(chosen['frame'].timestamp_ns)
            for touched_id in chosen[bucket_key]:
                counts[touched_id] += 1
            has_progress = True
        if not has_progress:
            break
    return counts


def _frame_spatial_profile(
    frame: ScreenedFrame,
    *,
    center_r: float,
    outer_r: float,
    radius_px: float = board_pnp.COVERAGE_RADIUS_PX,
) -> dict:
    """Classify a frame's corner spread across center, 4 mid quadrants and 8 outer sectors."""
    uv = np.concatenate(list(frame.dets.values()), axis=0) - np.array([radius_px, radius_px], dtype=float)
    radii = np.linalg.norm(uv, axis=1) / radius_px
    min_r = float(radii.min())
    max_r = float(radii.max())
    radial_span = max(0.0, max_r - min_r)
    angles = np.arctan2(uv[:, 1], uv[:, 0])

    outer_sectors: set[int] = set()
    mid_quadrants: set[int] = set()
    outer_mask = radii >= outer_r
    if np.any(outer_mask):
        sec = np.floor(((angles[outer_mask] + math.pi / 8.0) % (2.0 * math.pi)) / (math.pi / 4.0)).astype(int) % 8
        outer_sectors = {int(s) for s in sec}
    mid_mask = (radii >= center_r) & ~outer_mask
    if np.any(mid_mask):
        dx = uv[mid_mask, 0]
        dy = uv[mid_mask, 1]
        quad = ((dx < 0).astype(int) + 2 * (dy < 0).astype(int))
        mid_quadrants = {int(q) for q in quad}

    tier = 'outer' if outer_sectors else ('mid' if mid_quadrants else 'center')
    return dict(
        frame=frame,
        min_r=min_r,
        max_r=max_r,
        radial_span=radial_span,
        tilt=perspective_tilt_score(frame.dets),
        outer_sectors=outer_sectors,
        mid_quadrants=mid_quadrants,
        tier=tier,
    )


def select_intrinsics_frames(
    euroc: Path,
    parameters: IntrinsicsSelectionParameters,
    *,
    workers: int = 4,
    cache: Path | None = None,
    source_identity: str | None = None,
    cancelled=None,
) -> dict:
    """Select a sharp, radially balanced A-segment subset anchoring center, mid-ring and outer sectors."""
    noop = dict(
        active=False,
        selected_timestamps_ns=None,
        screened_by_ts={},
        stats=dict(enabled=bool(parameters.enabled), active=False),
    )
    if not parameters.enabled:
        return noop
    screened = screen_euroc_frames(
        Path(euroc),
        step=parameters.screen_step_frames,
        workers=workers,
        cache=cache,
        source_identity=source_identity,
        cancelled=cancelled,
    )
    if not screened:
        return noop

    tag_valid = [frame for frame in screened if frame.n_tags >= parameters.min_tags]
    if not tag_valid:
        return noop

    sharp_frames, median_sharp = _filter_sharp_frames(
        tag_valid,
        blur_ratio=parameters.blur_sharpness_ratio,
        minimum_frames=parameters.minimum_frames_after_prune,
    )
    sharp_scale = max(median_sharp, 1e-6)
    profiles = [
        _frame_spatial_profile(frame, center_r=parameters.center_radius, outer_r=parameters.outer_radius)
        for frame in sharp_frames
    ]

    def outer_rank(profile: dict) -> tuple[float, int]:
        sharp_norm = min(2.0, profile['frame'].sharpness / sharp_scale)
        # Reward wide radial span (center-to-edge in one rigid pose) and perspective tilt alongside reach.
        score = (
            1.1 * profile['max_r']
            + 1.4 * profile['radial_span']
            + 1.1 * profile['tilt']
            + 0.35 * sharp_norm
            + 0.02 * profile['frame'].n_tags
        )
        return (-score, profile['frame'].timestamp_ns)

    def mid_rank(profile: dict) -> tuple[float, int]:
        sharp_norm = min(2.0, profile['frame'].sharpness / sharp_scale)
        score = (
            1.5 * profile['radial_span']
            + 1.3 * profile['tilt']
            + 0.4 * sharp_norm
            + 0.025 * profile['frame'].n_tags
        )
        return (-score, profile['frame'].timestamp_ns)

    def center_rank(profile: dict) -> tuple[float, int]:
        sharp_norm = min(2.0, profile['frame'].sharpness / sharp_scale)
        score = (
            1.6 * profile['tilt']
            + 1.0 * profile['radial_span']
            + 0.5 * sharp_norm
            + 0.025 * profile['frame'].n_tags
        )
        return (-score, profile['frame'].timestamp_ns)

    outer_profiles = [p for p in profiles if p['tier'] == 'outer']
    mid_profiles = [p for p in profiles if p['tier'] == 'mid']
    center_profiles = [p for p in profiles if p['tier'] == 'center']

    # Reserve capacity for existing mid and center frames so outer frames cannot starve mid-ring anchors.
    available_center = min(parameters.max_center_frames, len(center_profiles))
    available_mid = min(4 * parameters.max_mid_frames_per_quadrant, len(mid_profiles), parameters.target_frames // 3)
    outer_budget = max(
        min(len(outer_profiles), 8 * 4),
        parameters.target_frames - available_center - available_mid,
    )
    outer_target = min(parameters.target_frames, outer_budget)

    selected_ts: set[int] = set()
    outer_counts = _select_round_robin_buckets(
        outer_profiles,
        selected_ts,
        bucket_key='outer_sectors',
        bucket_count=8,
        max_per_bucket=parameters.max_outer_frames_per_sector,
        target_frames=outer_target,
        rank_key=outer_rank,
    )
    mid_target = min(parameters.target_frames, max(len(selected_ts), parameters.target_frames - available_center))
    _select_round_robin_buckets(
        mid_profiles,
        selected_ts,
        bucket_key='mid_quadrants',
        bucket_count=4,
        max_per_bucket=parameters.max_mid_frames_per_quadrant,
        target_frames=mid_target,
        rank_key=mid_rank,
    )

    center_quota = min(parameters.max_center_frames, max(0, parameters.target_frames - len(selected_ts)))
    center_pool = [p for p in center_profiles if p['frame'].timestamp_ns not in selected_ts]
    if len(center_pool) < center_quota:
        center_pool += [p for p in mid_profiles if p['frame'].timestamp_ns not in selected_ts]
    if center_quota > 0 and center_pool:
        center_pool.sort(key=lambda p: p['frame'].timestamp_ns)
        for bin_indices in np.array_split(np.arange(len(center_pool)), min(center_quota, len(center_pool))):
            if len(bin_indices) == 0 or len(selected_ts) >= parameters.target_frames:
                continue
            best = min((center_pool[int(idx)] for idx in bin_indices), key=center_rank)
            selected_ts.add(best['frame'].timestamp_ns)

    ordered_ts = sorted(selected_ts)
    profile_by_ts = {profile['frame'].timestamp_ns: profile for profile in profiles}
    tier_counts = dict(outer=0, mid=0, center=0)
    for ts in ordered_ts:
        tier_counts[profile_by_ts[ts]['tier']] += 1

    stats = dict(
        enabled=True,
        active=True,
        total_frames=len(screened),
        selected_frames=len(ordered_ts),
        dropped_low_tag_frames=len(screened) - len(tag_valid),
        dropped_blur_frames=len(tag_valid) - len(sharp_frames),
        outer_frames=tier_counts['outer'],
        mid_frames=tier_counts['mid'],
        center_frames=tier_counts['center'],
        outer_sector_counts={str(s): outer_counts[s] for s in range(8)},
        outlier_pruned_frames=0,
    )
    return dict(
        active=True,
        selected_timestamps_ns=ordered_ts,
        screened_by_ts={frame.timestamp_ns: frame for frame in sharp_frames},
        stats=stats,
    )


def find_intrinsics_outlier_timestamps(
    screened_by_ts: dict[int, ScreenedFrame],
    selected_ts: list[int],
    kb4: Kb4Model,
    grid: dict,
    *,
    board_parameters: BoardParameters | None = None,
    max_rms_px: float = 2.5,
    minimum_frames: int = 80,
    outer_radius: float = 0.75,
) -> tuple[list[int], int]:
    """Evaluate per-frame KB4 pixel reprojection RMS and prune bad frames while protecting sparse outer sectors."""
    if not selected_ts or len(selected_ts) <= minimum_frames:
        return list(selected_ts), 0
    pts3d = board_pnp.grid_points_3d(grid)
    model = kb4
    sector_membership: dict[int, set[int]] = {}
    sector_counts = {s: 0 for s in range(8)}
    for ts in selected_ts:
        frame = screened_by_ts.get(ts)
        if frame is not None and frame.dets:
            profile = _frame_spatial_profile(frame, center_r=0.55, outer_r=outer_radius)
            sector_membership[ts] = profile['outer_sectors']
            for s in profile['outer_sectors']:
                sector_counts[s] += 1
        else:
            sector_membership[ts] = set()

    catastrophic_rms_px = max(5.0, 2.0 * max_rms_px)
    kept: list[int] = []
    for ts in selected_ts:
        frame = screened_by_ts.get(ts)
        if frame is None:
            kept.append(ts)
            continue
        pose = board_pnp.pnp_from_detections(frame.dets, kb4, pts3d, parameters=board_parameters)
        if pose is None:
            continue
        T_cb = np.linalg.inv(pose['T_bc'])
        ids = [tag_id for tag_id in frame.dets if tag_id in pts3d]
        if not ids:
            continue
        obj = np.concatenate([pts3d[tag_id] for tag_id in ids], axis=0)
        obs = np.concatenate([frame.dets[tag_id] for tag_id in ids], axis=0)
        cam_pts = (T_cb[:3, :3] @ obj.T + T_cb[:3, 3:4]).T
        valid = cam_pts[:, 2] > 1e-6
        if int(valid.sum()) < 4:
            continue
        proj = model.project(cam_pts[valid])
        if not np.isfinite(proj).all():
            continue
        rms = float(np.sqrt(np.mean(np.sum((proj - obs[valid]) ** 2, axis=1))))
        is_sparse_outer = any(sector_counts[s] <= 3 for s in sector_membership[ts])
        limit = catastrophic_rms_px if is_sparse_outer else max_rms_px
        if rms <= limit:
            kept.append(ts)
        else:
            for s in sector_membership[ts]:
                sector_counts[s] = max(0, sector_counts[s] - 1)
    pruned = len(selected_ts) - len(kept)
    if pruned <= 0 or len(kept) < minimum_frames:
        return list(selected_ts), 0
    return kept, pruned

