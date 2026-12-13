"""独立轨迹的逐帧约束、跟踪统计与可重新评估的质量提醒。"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from umi.config import parameter_models


def frame_constraints(fuse_info: dict, n: int) -> np.ndarray:
    """'full' = position from a camera map, 'rot' = only orientation from a camera map, 'imu' = bridged by the IMU."""
    kind = np.array(["imu"] * n, dtype=object)
    rank = {"imu": 0, "rot": 1, "full": 2}
    for lens_chains in (fuse_info.get("chains") or {}).values():
        for (k0, k1), kd in lens_chains:
            kd = "full" if kd == "full" else "rot"
            for k in range(int(k0), min(int(k1), n - 1) + 1):
                if rank[kd] > rank[kind[k]]:
                    kind[k] = kd
    return kind


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, k = [], 0
    while k < len(mask):
        if mask[k]:
            j = k
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append((k, j))
            k = j + 1
        else:
            k += 1
    return out


def longest_gap(times: np.ndarray, observed: np.ndarray) -> float:
    frame_duration_s = float(np.median(np.diff(times)))
    edges = np.diff(np.r_[False, ~observed, False].astype(int))
    gap_starts = np.where(edges == 1)[0]
    gap_ends = np.where(edges == -1)[0]
    return max(
        (float(times[gap_end - 1] - times[gap_start] + frame_duration_s) for gap_start, gap_end in zip(gap_starts, gap_ends)),
        default=0.0,
    )


def maximum_support_gap(times: np.ndarray, visual: np.ndarray, poster_times: np.ndarray) -> float:
    """使用真实观测时刻计算共同位置支持缺口，不把海报吸附到输出帧。"""
    supported = np.unique(np.r_[times[visual], poster_times])
    return float(np.max(np.diff(np.r_[times[0], supported, times[-1]])))


def _support_interval_metrics(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """基于精确支持事件时刻计算每帧距上次支持的时间与所处支持间隔长度。"""
    t = np.asarray(times, dtype=float)
    if not len(t):
        empty = np.empty(0, dtype=float)
        return empty, empty
    t0, t1 = float(t[0]), float(t[-1])
    ev = np.unique(np.clip(np.asarray(events, dtype=float), t0, t1)) if len(events) else np.empty(0, dtype=float)
    if not len(ev):
        return np.maximum(0.0, t - t0), np.full(len(t), max(0.0, t1 - t0), dtype=float)
    prev_idx = np.searchsorted(ev, t + 1e-6, side='right') - 1
    prev_t = np.where(prev_idx >= 0, ev[np.maximum(prev_idx, 0)], t0)
    time_since = np.maximum(0.0, t - prev_t)
    next_idx = np.searchsorted(ev, t - 1e-6, side='left')
    next_t = np.where(next_idx < len(ev), ev[np.minimum(next_idx, len(ev) - 1)], t1)
    gap_s = np.maximum(0.0, next_t - prev_t)
    return time_since, gap_s


def support_timing_diagnostics(
    times: np.ndarray,
    visual: np.ndarray,
    poster: dict | None,
    support: dict,
    *,
    high_direct_gap_s: float = 0.25,
    medium_combined_gap_s: float = 0.5,
) -> dict:
    """按精确曝光时刻计算逐帧确定性位置支持时距、缺口长度与经验质量分级（纯诊断）。"""
    n = len(times)
    if support.get('poster_position_supported') is None:
        return dict(
            time_since_direct_support_s=None,
            time_since_position_support_s=None,
            position_support_gap_s=None,
            direct_support_gap_s=None,
            quality_tier=['unknown'] * n,
        )
    fused = poster is not None and poster.get('status') == 'fused'
    poster_events = (poster.get('position_support_video_times_s') or []) if fused else []
    cross_events = (poster.get('cross_position_support_video_times_s') or []) if fused else []
    natural_events = poster.get('natural_support_video_times_s') if fused else None
    if natural_events is None:
        visual_events = np.asarray(times, dtype=float)[np.asarray(visual, dtype=bool)]
    else:
        visual_events = np.asarray(natural_events, dtype=float)
    direct_events = np.r_[visual_events, np.asarray(poster_events, dtype=float)]
    combined_events = np.r_[direct_events, np.asarray(cross_events, dtype=float)]
    since_direct, direct_gap = _support_interval_metrics(times, direct_events)
    since_combined, combined_gap = _support_interval_metrics(times, combined_events)
    tiers = [
        'high' if d_gap <= high_direct_gap_s + 1e-9
        else 'medium' if c_gap <= medium_combined_gap_s + 1e-9
        else 'low'
        for d_gap, c_gap in zip(direct_gap.tolist(), combined_gap.tolist())
    ]
    return dict(
        time_since_direct_support_s=since_direct,
        time_since_position_support_s=since_combined,
        position_support_gap_s=combined_gap,
        direct_support_gap_s=direct_gap,
        quality_tier=tiers,
    )


def position_support(times: np.ndarray, visual: np.ndarray, poster: dict | None) -> dict:
    """仅为输出关联最近帧的时间单元（区分直接观测与跨手支持）；求解器与缺口检查仍使用精确观测时间。

    历史融合记录缺少观测/几何证据时返回 unknown，不推断海报未使用。
    """
    fused = poster is not None and poster.get('status') == 'fused'
    observed = poster.get('observation_video_times_s') if fused else []
    supported = poster.get('position_support_video_times_s') if fused else []
    cross_supported = (poster.get('cross_position_support_video_times_s') or []) if fused else []

    def cells(events):
        if events is None:
            return None
        events = np.asarray(events, float)
        if (events.ndim != 1 or not np.isfinite(events).all() or np.any(np.diff(events) <= 0)
                or np.any(events < times[0] - 1e-8) or np.any(events > times[-1] + 1e-8)):
            raise ValueError('海报支持时间证据无效')
        mask = np.zeros(len(times), bool)
        mask[np.searchsorted((times[:-1] + times[1:]) / 2, events, side='right')] = True
        return mask

    observed_mask, poster_mask, cross_mask = cells(observed), cells(supported), cells(cross_supported)
    if supported is not None and observed is not None and not np.isin(supported, observed).all():
        raise ValueError('海报位置支持不属于已记录观测')
    direct_mask = (visual | poster_mask) if poster_mask is not None else None
    combined_mask = (direct_mask | cross_mask) if (direct_mask is not None and cross_mask is not None) else direct_mask
    return dict(
        visual_position_supported=visual,
        poster_observed=observed_mask,
        poster_position_supported=poster_mask,
        direct_position_supported=direct_mask,
        cross_position_supported=cross_mask,
        position_supported=combined_mask,
    )


def position_support_summary(times: np.ndarray, visual: np.ndarray, poster: dict) -> dict:
    masks = position_support(times, visual, poster)
    if masks['position_supported'] is None:
        raise ValueError('缺少海报几何支持证据')
    poster_times = np.asarray(poster['position_support_video_times_s'], float)
    cross_times = np.asarray(poster.get('cross_position_support_video_times_s') or [], float)
    combined_times = np.r_[poster_times, cross_times] if len(cross_times) else poster_times
    return dict(
        position_support_fraction=float(masks['position_supported'].mean()),
        direct_position_support_fraction=float(masks['direct_position_supported'].mean()),
        cross_position_support_fraction=float(masks['cross_position_supported'].mean()),
        maximum_position_support_gap_s=maximum_support_gap(times, visual, combined_times),
        poster_supported_frames=len(poster_times),
        cross_supported_frames=len(cross_times),
    )


def assess_required_poster_support(times, visual, poster, *, minimum_frames, maximum_gap_s) -> tuple[dict, str | None]:
    """Measure coverage and apply the hard gate for publishing a poster-referenced trajectory."""
    if not poster or poster.get('status') != 'fused':
        return {}, '未实际融合环境海报，拒绝发布海报坐标轨迹'
    try:
        observed = np.asarray(poster.get('observation_video_times_s'), dtype=float)
    except (TypeError, ValueError):
        return {}, '独立海报观测时间证据不足或无效'
    if (observed.ndim != 1 or len(observed) < max(1, minimum_frames) or not np.isfinite(observed).all()
            or np.any(np.diff(observed) <= 0) or observed[0] < times[0] - 1e-8 or observed[-1] > times[-1] + 1e-8):
        return {}, '独立海报观测时间证据不足或无效'
    try:
        support = position_support_summary(times, visual, poster)
    except (TypeError, ValueError):
        return {}, '独立海报几何有效的位置支持不足或证据无效'
    support['maximum_poster_observation_gap_s'] = float(np.max(np.diff(np.r_[times[0], observed, times[-1]])))
    if support['poster_supported_frames'] < minimum_frames:
        return support, '独立海报几何有效的位置支持不足或证据无效'
    gap = support['maximum_position_support_gap_s']
    return support, (f'自然视觉和海报共同约束缺口过长：{gap:.3f} s' if gap > maximum_gap_s else None)


def front_tracked(frames_csv: Path, n: int) -> np.ndarray:
    ok = np.zeros(n, dtype=bool)
    if frames_csv.is_file():
        with frames_csv.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                k = int(row["frame_idx"])
                if k < n and row["ok"] == "1":
                    ok[k] = True
    return ok


def scale_consistency(segments):
    """Compare each full-position segment to its own initialization, never another map."""
    rows = []
    for segment in segments:
        row = dict(segment)
        initial, final = row['scale_initial'], row['scale_final']
        valid = all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (initial, final))
        ratio = max(final / initial, initial / final) if valid else None
        row['change_ratio'] = ratio if ratio is not None and math.isfinite(ratio) else None
        for key in ('scale_initial', 'scale_final'):
            if not isinstance(row[key], (int, float)) or not math.isfinite(row[key]):
                row[key] = None
        rows.append(row)
    valid = bool(rows) and all(r['change_ratio'] is not None for r in rows)
    return dict(status='valid' if valid else 'invalid' if rows else 'unavailable',
                maximum_change_ratio=max(r['change_ratio'] for r in rows) if valid else None,
                segments=rows)


def scale_failure(evidence, maximum_ratio):
    """A gross divergence guard, not an accuracy estimate or a calibration verdict."""
    if not isinstance(evidence, dict) or evidence.get('status') != 'valid':
        return '缺少有效的融合前后尺度一致性证据'
    ratio = evidence.get('maximum_change_ratio')
    if not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio < 1:
        return '融合尺度变化倍率无效'
    if ratio > maximum_ratio:
        return f'融合尺度相对初始化变化 {ratio:.3f} 倍，超过 {maximum_ratio:g} 倍上限'
    return None


def residual_summary(errors):
    errors = np.asarray(errors, dtype=float).ravel()
    if not len(errors):
        return dict(count=0, rms_px=None, median_px=None, p95_px=None, maximum_px=None)
    return dict(count=len(errors), rms_px=float(np.sqrt(np.mean(errors ** 2))),
                median_px=float(np.median(errors)), p95_px=float(np.percentile(errors, 95)),
                maximum_px=float(np.max(errors)))


def assess_reconstruction(attempt_diagnostics: dict, video_times_s: np.ndarray,
                          parameters: parameter_models.SegmentEngineRetryParameters,
                          poster_parameters: parameter_models.PosterParameters, *,
                          tag_fusion_enabled: bool = False,
                          maximum_position_support_gap_s: float | None = None,
                          require_poster_support: bool = False) -> dict:
    """Apply the segment retry and acceptance rules to numerical evidence."""
    lens = attempt_diagnostics.get('init_lens')
    if lens != 'rear':
        lens = 'front'
    chains = (attempt_diagnostics.get('chains') or {}).get(lens, [])
    full = [c for c in chains if c[1] == 'full']
    grouped = (attempt_diagnostics.get('params', {}).get('chain_groups') or {}).get(lens, {})
    placements = max(1, len(full) - len(grouped))
    n = max(1, int(attempt_diagnostics.get('frames') or 1))
    full_fraction = sum(int(c[0][1]) - int(c[0][0]) + 1 for c in full) / n
    support = {}
    poster_failure = None
    basis = 'natural_visual'
    coverage_passed = full_fraction >= parameters.target_localized_fraction
    max_gap_s = (poster_parameters.acceptance.maximum_position_support_gap_s
                 if maximum_position_support_gap_s is None else maximum_position_support_gap_s)
    minimum_frames = poster_parameters.detection.minimum_pose_observation_times
    poster = attempt_diagnostics.get('environment_poster') or {}
    use_poster_for_retry = (parameters.use_poster_position_support and tag_fusion_enabled
                            and poster.get('status') == 'fused'
                            and 'position_support_video_times_s' in poster and 'observation_video_times_s' in poster)
    if require_poster_support or use_poster_for_retry:
        times = video_times_s
        if len(times) != n or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError('轨迹与位置支持证据的时间轴不一致')
        if require_poster_support:
            front_chains = (attempt_diagnostics.get('chains') or {}).get('front', [])
            visual = frame_constraints({'chains': {'front': front_chains}}, n) == 'full'
            support, poster_failure = assess_required_poster_support(times, visual, poster,
                minimum_frames=minimum_frames,
                maximum_gap_s=max_gap_s)
        else:
            visual = frame_constraints(attempt_diagnostics, n) == 'full'
            support = position_support_summary(times, visual, poster)
        if use_poster_for_retry and support.get('poster_supported_frames', 0) >= minimum_frames:
            basis = 'visual_and_poster'
            coverage_passed = support['maximum_position_support_gap_s'] <= max_gap_s
    scale = attempt_diagnostics.get('scale_consistency')
    # With a fixed metric layout and qualified poster support there may be no
    # ORB map scale to check. Any estimated map scale still uses the same guard.
    poster_coverage_passed = (poster_failure is None if require_poster_support
                              else basis == 'visual_and_poster' and coverage_passed)
    metric_poster_only = (attempt_diagnostics.get('init_lens') == 'poster'
                          and (attempt_diagnostics.get('poster_initialization') or {}).get('status') == 'accepted'
                          and poster_coverage_passed and not full
                          and isinstance(scale, dict) and scale.get('status') == 'unavailable' and scale.get('segments') == [])
    failure = poster_failure or (None if metric_poster_only else scale_failure(scale, parameters.maximum_scale_change_ratio))
    quality = dict(placements=placements, full_fraction=round(full_fraction, 4),
        coverage_basis=basis, position_coverage_passed=coverage_passed, **support,
        scale_consistency=scale, usable=failure is None,
        suspicious=bool(failure or placements > parameters.maximum_placements or not coverage_passed))
    if require_poster_support:
        quality['poster_acceptance_passed'] = poster_coverage_passed
    if failure:
        quality.update(reason=failure, failed_stage='重建质量检查')
    return quality
