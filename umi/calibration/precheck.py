"""10 秒级现场录片快检（./umi-calib.sh precheck）：只读、内存稀疏解码、不落盘、不改档案。"""

from __future__ import annotations

import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

from umi.calibration import base_tag as bt_module
from umi.calibration import imu_physical_check
from umi.calibration.pipeline import inputs, recordings, runtime
from umi.calibration.pipeline.board_detection import GridDetector
from umi.calibration.solve import board_pnp
from umi.calibration.solve.frame_selection import perspective_tilt_score, tag_region_sharpness
from umi.config import loader as config_loader
from umi.core.frame import SRC_H, SRC_W, crop_xywh
from umi.devices import registry
from umi.devices.x3 import imu_reader
from umi.infra import provenance as artifact_identity
from umi.perception.poster.detection import DetectionSettings, PosterDetector
from umi.perception.video.decode import configure_decoder

_STATUS_RANK = {'OK': 0, 'WARN': 1, 'FAIL': 2}
_DIRECTION_LABELS = {'right': '右', 'left': '左', 'down': '下', 'up': '上'}


def _worst(statuses: list[str]) -> str:
    return max(statuses, key=lambda s: _STATUS_RANK.get(s, 0)) if statuses else 'OK'


def _video_meta(video: Path) -> dict:
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        width = int(stream.codec_context.width)
        height = int(stream.codec_context.height)
        duration_s = float(container.duration) / float(av.time_base) if container.duration else None
        fps = float(stream.average_rate) if stream.average_rate else None
    return dict(width=width, height=height, duration_s=round(duration_s, 1) if duration_s is not None else None, fps=fps)


def _decode_sparse_luma(video: Path, lens: str, *, keyframe_stride: int = 2, max_frames: int = 100) -> list[tuple[float, np.ndarray]]:
    """Decode keyframes uniformly across the full clip in memory without writing PNG files."""
    crop_x, crop_y, crop_w, crop_h = crop_xywh('right' if lens == 'front' else 'left')
    hard_cap = max(int(max_frames) * 4, 600)

    def _read(nonkey_only: bool, stride: int) -> list[tuple[float, np.ndarray]]:
        out: list[tuple[float, np.ndarray]] = []
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            if nonkey_only:
                stream.codec_context.skip_frame = 'NONKEY'
            configure_decoder(stream)
            tb = float(stream.time_base)
            for idx, frame in enumerate(container.decode(stream)):
                if idx % stride != 0:
                    continue
                y_plane = frame.planes[0]
                gray = np.frombuffer(y_plane, np.uint8).reshape(y_plane.height, y_plane.line_size)[
                    crop_y : crop_y + crop_h, crop_x : crop_x + crop_w
                ].copy()
                t_s = float(frame.pts * tb) if frame.pts is not None else idx / 60.0
                out.append((t_s, gray))
                if len(out) >= hard_cap:
                    break
        return out

    frames = _read(True, max(1, keyframe_stride))
    if len(frames) < 5:
        frames = _read(False, 30)
    if len(frames) > max_frames:
        indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[int(i)] for i in indices]
    return frames


def _decode_luma_window(
    video: Path,
    lens: str,
    start_s: float,
    end_s: float,
    *,
    sample_hz: float = 10.0,
) -> list[tuple[float, np.ndarray]]:
    """Seek near ``start_s`` and decode luma frames at ~``sample_hz`` up to ``end_s`` (for dense B-gap refinement)."""
    crop_x, crop_y, crop_w, crop_h = crop_xywh('right' if lens == 'front' else 'left')
    min_dt = 1.0 / max(1.0, sample_hz)
    out: list[tuple[float, np.ndarray]] = []
    last_t = -1e9
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        configure_decoder(stream)
        tb = float(stream.time_base)
        seek_ts = int(max(0.0, start_s - 0.1) * float(av.time_base))
        try:
            container.seek(seek_ts, backward=True, any_frame=False)
        except av.error.FFmpegError:
            pass
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t_s = float(frame.pts * tb)
            if t_s < start_s + 0.02:
                continue
            if t_s > end_s - 0.02:
                break
            if t_s - last_t < min_dt:
                continue
            y_plane = frame.planes[0]
            gray = np.frombuffer(y_plane, np.uint8).reshape(y_plane.height, y_plane.line_size)[
                crop_y : crop_y + crop_h, crop_x : crop_x + crop_w
            ].copy()
            out.append((t_s, gray))
            last_t = t_s
    return out


def _refine_b_gaps(
    video: Path,
    lens: str,
    valid_times: list[float],
    *,
    min_tags: int,
    gap_threshold_s: float,
    workers: int,
    max_windows: int = 3,
) -> list[float]:
    """Locally decode candidate B-segment dropout gaps at ~10 Hz to separate sparse-sampling artifacts from real gaps."""
    if len(valid_times) < 2:
        return valid_times
    gaps = [
        (t1 - t0, t0, t1)
        for t0, t1 in zip(valid_times[:-1], valid_times[1:])
        if (t1 - t0) > gap_threshold_s
    ]
    if not gaps:
        return valid_times
    gaps.sort(reverse=True)
    extra_times: list[float] = []
    for _, t0, t1 in gaps[:max_windows]:
        dense_frames = _decode_luma_window(video, lens, t0, t1, sample_hz=10.0)
        if not dense_frames:
            continue
        dense_dets = _detect_sparse_aprilgrid(dense_frames, workers=workers)
        extra_times.extend(t_s for t_s, dets, _, _ in dense_dets if len(dets) >= min_tags)
    if not extra_times:
        return valid_times
    return sorted(valid_times + extra_times)


def _resolution_failure(segment: str, video: Path, meta: dict) -> dict | None:
    if meta['width'] == SRC_W and meta['height'] == SRC_H:
        return None
    return dict(
        segment=segment,
        status='FAIL',
        video=video.name,
        metrics=meta,
        summary=f"分辨率 {meta['width']}×{meta['height']} 不符（需要 {SRC_W}×{SRC_H}）",
        advice=[f'请切回 4K60 360 模式重新录制 {segment} 段'],
    )


def _read_imu_or_fail(segment: str, video: Path, meta: dict) -> tuple[dict | None, dict | None]:
    imu = imu_reader.read_imu_and_meta(video)
    if len(imu['t_s']) > 0:
        return imu, None
    return None, dict(
        segment=segment,
        status='FAIL',
        video=video.name,
        metrics=meta,
        summary='缺少有效 IMU 样本',
        advice=[f'请确认录像包含完整 IMU 流后重录 {segment} 段'],
    )


def _detect_sparse_aprilgrid(
    frames: list[tuple[float, np.ndarray]], *, workers: int
) -> list[tuple[float, dict, float, bool]]:
    local = threading.local()

    def detect_frame(sample: tuple[float, np.ndarray]) -> tuple[float, dict, float, bool]:
        t_s, gray = sample
        if not hasattr(local, 'det'):
            local.det = GridDetector(refine=False)
        dets = local.det.detect(gray)
        wild = bool(getattr(local.det, 'last_wild_tags', False))
        score = tag_region_sharpness(gray, dets) if dets else 0.0
        return t_s, dets, score, wild

    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        return list(pool.map(detect_frame, frames))


def _check_wild_apriltags(
    segment: str,
    wild_frames: int,
    visible_frames: int,
    statuses: list[str],
    advice: list[str],
) -> None:
    if wild_frames <= 0:
        return
    denom = max(1, visible_frames)
    ratio = wild_frames / denom
    if wild_frames >= 3 and ratio >= 0.15:
        statuses.append('FAIL')
        advice.append(
            f'{segment} 段有 {wild_frames}/{denom} 帧拍到重复或非标定板 AprilTag（190° 鱼眼同时拍到了第二块板或多余标签），'
            'Basalt 会整帧丢弃导致标定失效；请收起/扣放多余标定板后重录'
        )
    else:
        statuses.append('WARN')
        advice.append(
            f'{segment} 段有 {wild_frames}/{denom} 帧拍到重复或非标定板 AprilTag（可能蹭到了第二块板边缘），'
            '建议收起多余标定板以免 Basalt 丢帧'
        )


def _save_a_diagnostic_plots(
    plot_dir: Path,
    prefix: str,
    lens: str,
    sampled: list[tuple[float, np.ndarray]],
    detections: list[tuple[float, dict, float, bool]],
    reach_threshold: float,
) -> dict[str, str]:
    """Render coverage scatter map and 4-sector extreme frames for immediate visual inspection."""
    if not sampled:
        return {}
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    radius_px = board_pnp.COVERAGE_RADIUS_PX
    center = (int(radius_px), int(radius_px))
    stride = max(1, len(sampled) // 30)
    mean_img = np.mean([gray.astype(np.float32) for _, gray in sampled[::stride]], axis=0)
    vis = cv2.cvtColor(np.clip(mean_img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    height, width = mean_img.shape[:2]
    cv2.line(vis, (0, 0), (width, height), (120, 120, 120), 2)
    cv2.line(vis, (0, height), (width, 0), (120, 120, 120), 2)
    for r_val, color in ((0.5, (255, 255, 0)), (reach_threshold, (0, 255, 0)), (0.9, (0, 165, 255)), (1.0, (0, 0, 255))):
        cv2.circle(vis, center, int(round(radius_px * r_val)), color, 3)
        cv2.putText(
            vis,
            f'r={r_val:g}',
            (center[0] + int(radius_px * r_val * 0.707), center[1] - int(radius_px * r_val * 0.707)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            color,
            2,
        )

    all_pts = [np.concatenate(list(dets.values()), axis=0) for _, dets, _, _ in detections if dets]
    if all_pts:
        pts_arr = np.concatenate(all_pts, axis=0)
        for pt in pts_arr[::2]:
            cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 2, (255, 0, 255), -1)

    cov_path = plot_dir / f'{prefix}_{lens}_A_coverage.png'
    cv2.imwrite(str(cov_path), cv2.resize(vis, (960, 960), interpolation=cv2.INTER_AREA))

    dir_best = {k: (0, 0.0) for k in ('up', 'down', 'left', 'right')}
    for fi, (_, dets, _, _) in enumerate(detections):
        if not dets:
            continue
        pts = np.concatenate(list(dets.values()), axis=0)
        uv = pts - np.array([radius_px, radius_px], dtype=float)
        radii = np.linalg.norm(uv, axis=1) / radius_px
        horiz = np.abs(uv[:, 0]) >= np.abs(uv[:, 1])
        masks = {
            'right': horiz & (uv[:, 0] > 0),
            'left': horiz & (uv[:, 0] < 0),
            'down': (~horiz) & (uv[:, 1] > 0),
            'up': (~horiz) & (uv[:, 1] < 0),
        }
        for k_dir, m in masks.items():
            if np.any(m):
                r_max = float(np.max(radii[m]))
                if r_max > dir_best[k_dir][1]:
                    dir_best[k_dir] = (fi, r_max)

    tiles = []
    for k_dir in ('up', 'down', 'left', 'right'):
        fi, r_dir = dir_best[k_dir]
        t_s, gray = sampled[min(fi, len(sampled) - 1)]
        dets = detections[min(fi, len(detections) - 1)][1] if detections else {}
        tile = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.circle(tile, center, int(round(radius_px * reach_threshold)), (0, 255, 0), 4)
        cv2.circle(tile, center, int(round(radius_px * 0.90)), (0, 165, 255), 3)
        for pts in dets.values():
            cv2.polylines(tile, [np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 3)
        cv2.putText(
            tile,
            f'{lens} {k_dir} t={t_s:.1f}s r={r_dir:.2f} tags={len(dets)}',
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (0, 255, 255),
            4,
        )
        tiles.append(cv2.resize(tile, (640, 640), interpolation=cv2.INTER_AREA))
    ext_path = plot_dir / f'{prefix}_{lens}_A_extremes.png'
    montage = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    cv2.imwrite(str(ext_path), montage)
    return dict(coverage_map=str(cov_path), extreme_frames=str(ext_path))


def check_a_segment(
    video: Path,
    lens: str,
    configuration,
    *,
    workers: int,
    plot_dir: Path | None = None,
    plot_prefix: str | None = None,
) -> dict:
    meta = _video_meta(video)
    resolution_err = _resolution_failure('A', video, meta)
    if resolution_err is not None:
        return resolution_err
    advice: list[str] = []
    statuses: list[str] = ['OK']
    dur = meta['duration_s']
    if dur is not None and dur < 15.0:
        statuses.append('WARN')
        advice.append(f'A 段时长偏短（{dur:.1f} s），建议 35–50 s 充分扫满边缘与倾角')
    elif dur is not None and dur > 60.0:
        statuses.append('WARN')
        advice.append(f'A 段时长偏长（{dur:.1f} s），建议控制在 35–50 s')

    sampled = _decode_sparse_luma(video, lens, keyframe_stride=1, max_frames=240)
    detections = _detect_sparse_aprilgrid(sampled, workers=workers)
    radius_px = board_pnp.COVERAGE_RADIUS_PX
    reach_threshold = configuration.values.board.coverage_reach
    min_dir_frames = int(configuration.values.board.minimum_direction_frames)
    reach_list: list[float] = []
    real_tilts: list[float] = []
    by_dir = {'right': 0, 'left': 0, 'down': 0, 'up': 0}
    corner_counts: list[int] = []
    visible_frames = 0
    wild_frames = 0
    for _, dets, _, wild in detections:
        corner_counts.append(4 * len(dets))
        if wild:
            wild_frames += 1
        if not dets:
            continue
        visible_frames += 1
        pts = np.concatenate(list(dets.values()), axis=0)
        uv = pts - np.array([radius_px, radius_px], dtype=float)
        radii = np.linalg.norm(uv, axis=1) / radius_px
        max_r = float(np.max(radii))
        reach_list.append(max_r)
        for direction in board_pnp.corners_reaching_directions(uv, radii, reach_threshold):
            by_dir[direction] += 1
        if len(dets) >= 6 and float(np.ptp(pts, axis=0).max()) >= 20.0:
            real_tilts.append(perspective_tilt_score(dets))

    mean_corners = round(float(np.mean(corner_counts)), 1) if corner_counts else 0.0
    reach_p95 = round(float(np.percentile(reach_list, 95.0)), 3) if reach_list else 0.0
    tilt_p90 = round(float(np.percentile(real_tilts, 90.0)), 3) if real_tilts else None
    if visible_frames < 5 or mean_corners < 12.0:
        statuses.append('FAIL')
        advice.append('A 段有效标定板帧过少，请检查光照、对焦与标定板距离后重录')
    else:
        min_reach = configuration.values.checks.intrinsics_minimum_reach
        if reach_p95 < min_reach:
            statuses.append('WARN')
            advice.append(
                f'A 段外圈覆盖半径偏小（P95={reach_p95:.2f} < {min_reach:g}，以 1920 鱼眼圆半径 960 px 归一），'
                '请凑近 15–25 cm 并大偏角（50°–65°）把板推到鱼眼外圈（勿按机身小屏构图）'
            )
        missing = [f'{_DIRECTION_LABELS[k]}{by_dir[k]}' for k in ('right', 'left', 'down', 'up') if by_dir[k] < min_dir_frames]
        if missing:
            statuses.append('WARN')
            advice.append(
                f"A 段边缘方向达标帧不足（需各 ≥{min_dir_frames} 帧，当前缺：{'、'.join(missing)}），建议滚转或偏转相机补扫缺失边缘"
            )
        if tilt_p90 is not None and len(real_tilts) >= 12 and tilt_p90 < 0.22:
            statuses.append('WARN')
            advice.append(
                f'A 段缺少斜视近大远小透视梯度（倾角指标 P90={tilt_p90:.2f} < 0.22），'
                '仅原地正对旋转易导致焦距漂移，建议补拍 35°–50° 侧斜视角'
            )
    _check_wild_apriltags('A', wild_frames, visible_frames, statuses, advice)

    gyro_p95 = None
    try:
        imu_a = imu_reader.read_imu_and_meta(video)
        if len(imu_a['t_s']) > 0:
            gyro_p95 = round(float(np.percentile(np.linalg.norm(imu_a['gyr'], axis=1), 95.0)), 3)
    except (OSError, ValueError):
        gyro_p95 = None

    plots = (
        _save_a_diagnostic_plots(plot_dir, plot_prefix or video.stem, lens, sampled, detections, reach_threshold)
        if plot_dir is not None and sampled
        else {}
    )
    if plots:
        advice.append(f"已导出 A 段覆盖诊断图：{plots['coverage_map']}")

    metrics = dict(
        **meta,
        sampled_frames=len(detections),
        visible_frames=visible_frames,
        mean_corners_per_frame=mean_corners,
        reach_radius_p95=reach_p95,
        perspective_tilt_p90=tilt_p90,
        frames_reaching_by_direction=by_dir,
        minimum_direction_frames=min_dir_frames,
        wild_tag_frames=wild_frames,
        gyro_norm_p95_rad_s=gyro_p95,
    )
    if plots:
        metrics['diagnostic_plots'] = plots
    dir_str = f"右{by_dir['right']}/左{by_dir['left']}/下{by_dir['down']}/上{by_dir['up']}"
    summary = (
        f"时长 {dur or 0:.1f} s · 平均 {mean_corners:.1f} 角点/帧"
        f" · 外圈半径 P95={reach_p95:.2f}（需≥{configuration.values.checks.intrinsics_minimum_reach:g}，{dir_str}）"
    )
    return dict(segment='A', status=_worst(statuses), video=video.name, metrics=metrics, summary=summary, advice=advice)


def check_b_segment(video: Path, lens: str, configuration, *, workers: int) -> dict:
    meta = _video_meta(video)
    resolution_err = _resolution_failure('B', video, meta)
    if resolution_err is not None:
        return resolution_err
    imu, imu_err = _read_imu_or_fail('B', video, meta)
    if imu_err is not None:
        return imu_err
    advice: list[str] = []
    statuses: list[str] = ['OK']
    dur = meta['duration_s']
    if dur is not None and dur < 15.0:
        statuses.append('WARN')
        advice.append(f'B 段偏短（{dur:.1f} s），建议 35–50 s 包含 6 轴连续激励')
    elif dur is not None and dur > 60.0:
        statuses.append('WARN')
        advice.append(f'B 段偏长（{dur:.1f} s），建议 35–50 s')

    t_b = imu['t_s']
    b_in_video = t_b >= 0.0
    gyr_b = imu['gyr'][b_in_video] if np.any(b_in_video) else imu['gyr']
    acc_b = imu['acc'][b_in_video] if np.any(b_in_video) else imu['acc']
    gyr_norm = np.linalg.norm(gyr_b, axis=1)
    acc_norm = np.linalg.norm(acc_b, axis=1)
    gyro_p95 = round(float(np.percentile(gyr_norm, 95.0)), 3)
    acc_std = round(float(np.std(acc_norm)), 3)

    sampled = _decode_sparse_luma(video, lens, keyframe_stride=1, max_frames=240)
    detections = _detect_sparse_aprilgrid(sampled, workers=workers)
    min_tags = configuration.values.camera_imu_selection.min_tags
    valid_times = [t_s for t_s, dets, _, _ in detections if len(dets) >= min_tags]
    sharp_vals = [score for _, dets, score, _ in detections if len(dets) >= min_tags]
    wild_frames = sum(1 for _, _, _, wild in detections if wild)
    _check_wild_apriltags('B', wild_frames, len(valid_times), statuses, advice)
    gap_span_s: list[float] | None = None
    if len(valid_times) < 8:
        statuses.append('FAIL')
        advice.append('B 段有效见板帧严重不足，请确保全程平稳对准标定板后重录')
        max_gap_s = None
        head_gap_s = None
        tail_gap_s = None
    else:
        gap_limit_s = configuration.values.checks.maximum_board_gap_s
        refined_times = _refine_b_gaps(
            video,
            lens,
            valid_times,
            min_tags=min_tags,
            gap_threshold_s=gap_limit_s,
            workers=workers,
        )
        if len(refined_times) >= 2:
            diffs = np.diff(refined_times)
            worst_idx = int(np.argmax(diffs))
            max_gap_s = round(float(diffs[worst_idx]), 2)
            gap_span_s = [round(float(refined_times[worst_idx]), 1), round(float(refined_times[worst_idx + 1]), 1)]
        else:
            max_gap_s = 0.0
        t_start = detections[0][0]
        t_end = detections[-1][0]
        head_gap_s = round(max(0.0, refined_times[0] - t_start), 2)
        tail_gap_s = round(max(0.0, t_end - refined_times[-1]), 2)
        if max_gap_s > max(0.6, gap_limit_s + 0.1):
            statuses.append('WARN')
            span_hint = f'（位于 {gap_span_s[0]:.1f}–{gap_span_s[1]:.1f} s）' if gap_span_s else ''
            advice.append(f'B 段中途存在断板间隙 {max_gap_s:.2f} s{span_hint}，建议回放确认是否甩糊或出画')
        if head_gap_s > 3.0 or tail_gap_s > 3.0:
            advice.append(f'B 段首尾无板空段较长（首 {head_gap_s:.1f} s / 尾 {tail_gap_s:.1f} s），求解时将自动裁剪')

    if gyro_p95 < 0.3:
        statuses.append('FAIL')
        advice.append(f'B 段旋转激励严重不足（P95={gyro_p95:.2f} rad/s），无法辨识外参')
    elif gyro_p95 < configuration.values.checks.minimum_gyro_p95_rad_s:
        statuses.append('WARN')
        advice.append(f'B 段旋转激励偏弱（P95={gyro_p95:.2f} < {configuration.values.checks.minimum_gyro_p95_rad_s:g} rad/s）')
    if acc_std < configuration.values.checks.minimum_accel_std_m_s2:
        statuses.append('WARN')
        advice.append(f'B 段平移加速度激励偏弱（std={acc_std:.2f} < {configuration.values.checks.minimum_accel_std_m_s2:g} m/s²），易影响杠杆臂精度')

    median_sharp = round(float(np.median(sharp_vals)), 3) if sharp_vals else 0.0
    metrics = dict(
        **meta,
        gyro_norm_p95_rad_s=gyro_p95,
        accel_norm_std_m_s2=acc_std,
        sampled_frames=len(detections),
        valid_frames=len(valid_times),
        max_board_gap_s=max_gap_s,
        max_board_gap_span_s=gap_span_s,
        head_no_board_s=head_gap_s,
        tail_no_board_s=tail_gap_s,
        median_sharpness=median_sharp,
    )
    if max_gap_s is not None and gap_span_s is not None and max_gap_s > max(0.6, configuration.values.checks.maximum_board_gap_s + 0.1):
        gap_text = f' · 最长断板 {max_gap_s:.2f} s ({gap_span_s[0]:.1f}–{gap_span_s[1]:.1f} s)'
    elif max_gap_s is not None:
        gap_text = f' · 最长断板 {max_gap_s:.2f} s'
    else:
        gap_text = ''
    summary = (
        f"时长 {dur or 0:.1f} s · 旋转 P95={gyro_p95:.2f} rad/s · 加速度 std={acc_std:.2f} m/s²"
        f" · 见板 {len(valid_times)}/{len(detections)}{gap_text}"
    )
    return dict(segment='B', status=_worst(statuses), video=video.name, metrics=metrics, summary=summary, advice=advice)


def check_c_segment(video: Path, lens: str, configuration, *, workers: int) -> dict:
    meta = _video_meta(video)
    resolution_err = _resolution_failure('C', video, meta)
    if resolution_err is not None:
        return resolution_err
    imu, imu_err = _read_imu_or_fail('C', video, meta)
    if imu_err is not None:
        return imu_err
    advice: list[str] = []
    statuses: list[str] = ['OK']
    dur = meta['duration_s']
    if dur is not None and dur < 15.0:
        statuses.append('WARN')
        advice.append(f'C 段偏短（{dur:.1f} s），建议 25–35 s')
    elif dur is not None and dur > 45.0:
        statuses.append('WARN')
        advice.append(f'C 段偏长（{dur:.1f} s），过长易引入尺度漂移，建议 25–35 s')

    t_raw = imu['t_s']
    in_video = t_raw >= 0.0
    if dur is not None and dur > 0:
        in_video = in_video & (t_raw <= dur + 0.2)
    t_s = t_raw[in_video] if np.any(in_video) else t_raw
    gyr_c = imu['gyr'][in_video] if np.any(in_video) else imu['gyr']
    gyr_dps = np.degrees(np.linalg.norm(gyr_c, axis=1))
    gyro_p95 = round(float(np.percentile(np.linalg.norm(gyr_c, axis=1), 95.0)), 3)
    head_mask = t_s <= t_s[0] + 4.0
    has_head_static = bool(np.any(head_mask) and float(np.percentile(gyr_dps[head_mask], 25.0)) < 3.0)
    if not has_head_static:
        statuses.append('WARN')
        advice.append('C 段开头缺少 1–2 s 静止段，可能影响 IMU 初始零偏估计')
    if gyro_p95 < 0.25:
        statuses.append('WARN')
        advice.append(f'C 段运动幅度偏小（gyro P95={gyro_p95:.2f} rad/s），请包含平稳平移与转角')

    sampled = _decode_sparse_luma(video, lens, keyframe_stride=6, max_frames=20)
    detections = _detect_sparse_aprilgrid(sampled, workers=workers)
    min_tags = configuration.values.board.minimum_pnp_tags
    board_frames = sum(1 for _, dets, _, _ in detections if len(dets) >= min_tags)
    wild_frames = sum(1 for _, _, _, wild in detections if wild)
    _check_wild_apriltags('C', wild_frames, board_frames, statuses, advice)
    if board_frames == 0:
        statuses.append('FAIL')
        advice.append('C 段抽检未检出标定板，请确认镜头对准标定板且距离合适后重录')
    elif len(detections) >= 6 and board_frames / len(detections) < 0.25:
        statuses.append('WARN')
        advice.append(f'C 段见板比例偏低（{board_frames}/{len(detections)}），请保证大部分时间清晰拍到标定板')

    metrics = dict(
        **meta,
        gyro_norm_p95_rad_s=gyro_p95,
        head_static=has_head_static,
        sampled_frames=len(detections),
        board_frames=board_frames,
    )
    summary = (
        f"时长 {dur or 0:.1f} s · 运动 P95={gyro_p95:.2f} rad/s · 见板 {board_frames}/{len(detections)} · "
        f"开头静止 {'是' if has_head_static else '否'}"
    )
    return dict(segment='C', status=_worst(statuses), video=video.name, metrics=metrics, summary=summary, advice=advice)


def check_d_segment(video: Path, configuration) -> dict:
    grav = configuration.values.gravity
    checks = configuration.values.checks
    imu, imu_err = _read_imu_or_fail('D', video, dict(duration_s=0.0, distinct_directions=0))
    if imu_err is not None:
        return imu_err
    t_s = imu['t_s'] - float(imu['t_s'][0])
    wins, n_total, n_eval = imu_physical_check.quasi_static_windows(
        t_s,
        imu['gyr'],
        imu['acc'],
        grav.window_s,
        grav.maximum_gyro_deg_s,
        grav.maximum_acc_norm_std_m_s2,
        grav.minimum_samples,
        grav.minimum_window_span_fraction,
    )
    dirs = [np.asarray(w['gravity_dir_body_raw'], dtype=float) for w in wins if w.get('gravity_dir_body_raw') is not None]
    coverage = imu_physical_check.direction_coverage(dirs, grav.distinct_direction_cosine)
    n_dirs = int(coverage['n_distinct_gravity_directions'])
    advice: list[str] = []
    if len(wins) == 0:
        status = 'FAIL'
        advice.append('D 段未检测到合格静止窗口，请每朝向静止放置 >=2 秒后重录')
    elif n_dirs < checks.minimum_gravity_directions:
        status = 'WARN'
        advice.append(f'D 段仅检测到 {n_dirs} 个静止朝向（要求 >= {checks.minimum_gravity_directions}，推荐 6 朝向）')
    else:
        status = 'OK'
    metrics = dict(
        duration_s=round(float(t_s[-1] - t_s[0]), 1) if len(t_s) >= 2 else 0.0,
        qualifying_windows=len(wins),
        evaluated_windows=n_eval,
        total_windows=n_total,
        distinct_directions=n_dirs,
    )
    summary = f"时长 {metrics['duration_s']:.1f} s · 合格静止窗口 {len(wins)} 个 · 独立朝向 {n_dirs} 个"
    return dict(segment='D', status=status, video=video.name, metrics=metrics, summary=summary, advice=advice)


def _collect_observer_base_tag_stats(
    obs_frames: list,
    obs_grid_dets: list,
    candidate_ids: tuple[int, ...],
    statuses: list[str],
    advice: list[str],
) -> tuple[int | None, int, list[float], float | None]:
    resolved_tag_id: int | None = candidate_ids[0] if len(candidate_ids) == 1 else None
    obs_tag_hits = 0
    tag_sides: list[float] = []
    tag_centers: list[np.ndarray] = []
    hits_by_id: dict[int, list[np.ndarray]] = {int(tid): [] for tid in candidate_ids}
    if candidate_ids:
        settings = DetectionSettings(
            border_bits=1,
            ids=tuple(int(tid) for tid in candidate_ids),
            dictionary='DICT_4X4_100',
            lens='front',
            minimum_side_px=bt_module.MINIMUM_BASE_TAG_SIDE_PX,
            max_radius_half_px=bt_module.MAXIMUM_BASE_TAG_RADIUS_PX,
            minimum_decision_margin=bt_module.MINIMUM_DECISION_MARGIN,
            thin_border_fallback=True,
        )
        poster = PosterDetector(settings)
        for (_, gray), (_, g_dets, _, _) in zip(obs_frames, obs_grid_dets):
            if len(g_dets) < bt_module.MINIMUM_REFERENCE_TAGS:
                continue
            found_tags, _, _ = poster.detect(gray)
            for found_id, corners in found_tags:
                fid = int(found_id)
                if fid in hits_by_id:
                    hits_by_id[fid].append(np.asarray(corners, dtype=float))
        ranked = sorted(((len(items), tid) for tid, items in hits_by_id.items() if items), reverse=True)
        if ranked:
            resolved_tag_id = int(ranked[0][1])
            if len(ranked) >= 2 and ranked[1][0] >= 3 and ranked[1][0] >= 0.25 * ranked[0][0]:
                statuses.append('WARN')
                advice.append(
                    f'观测画面同时出现多个候选 base_tag（ID {ranked[0][1]}:{ranked[0][0]}帧 / ID {ranked[1][1]}:{ranked[1][0]}帧），'
                    '建议单独拍目标夹爪或运行时显式传 --tag-id'
                )
            for corners in hits_by_id[resolved_tag_id]:
                obs_tag_hits += 1
                edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
                tag_sides.append(float(edges.mean()))
                tag_centers.append(corners.mean(axis=0))

    tag_center_span_px = None
    if len(tag_centers) >= 2:
        pts = np.asarray(tag_centers, dtype=float)
        tag_center_span_px = round(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 1)
    return resolved_tag_id, obs_tag_hits, tag_sides, tag_center_span_px


def check_e_segment(
    e_videos: tuple[Path, Path],
    camera_serial: str,
    *,
    workers: int,
) -> dict:
    v1, v2 = e_videos
    s1, s2 = registry.read_insv_serial(v1), registry.read_insv_serial(v2)
    if s1 == camera_serial and s2 != camera_serial:
        target_video, observer_video, observer_serial = v1, v2, s2
    elif s2 == camera_serial and s1 != camera_serial:
        target_video, observer_video, observer_serial = v2, v1, s1
    else:
        return dict(
            segment='E', status='FAIL', video=f'{v1.name} + {v2.name}',
            metrics=dict(serials=[s1, s2]),
            summary=f'E 段序列号不匹配（本机 {camera_serial}，实际 {s1} / {s2}）',
            advice=['请放入 1 个本机录像和 1 个观测机录像'],
        )

    advice: list[str] = []
    statuses: list[str] = ['OK']
    _, _, reversed_motion, (static_p95, moving_p95) = bt_module.identify_static_target_role(target_video, observer_video)
    if reversed_motion:
        return dict(
            segment='E', status='FAIL', video=f'{target_video.name} + {observer_video.name}',
            metrics=dict(target_p95_deg_s=moving_p95, observer_p95_deg_s=static_p95),
            summary=f'疑似放反左右手：本机在动（P95={moving_p95:.1f}°/s），观测机静止（P95={static_p95:.1f}°/s）',
            advice=[f'这组视频应移至 {observer_serial} 的 front/E/'],
        )
    if moving_p95 is not None and moving_p95 > 35.0:
        statuses.append('WARN')
        advice.append(
            f'观测相机手持扫拍偏快（角速度 P95={moving_p95:.1f}°/s > 35°/s），'
            '易造成 22 mm 基座标签快门模糊，建议控制在 ≤15–20°/s 慢扫'
        )

    try:
        candidate_ids, _ = inputs.load_default_base_tag_config()
    except (OSError, ValueError):
        candidate_ids = ()

    target_frames = _decode_sparse_luma(target_video, 'front', keyframe_stride=4, max_frames=20)
    target_dets = _detect_sparse_aprilgrid(target_frames, workers=workers)
    target_good = sum(1 for _, dets, _, _ in target_dets if len(dets) >= bt_module.MINIMUM_REFERENCE_TAGS)

    obs_frames = _decode_sparse_luma(observer_video, 'front', keyframe_stride=2, max_frames=40)
    obs_grid_dets = _detect_sparse_aprilgrid(obs_frames, workers=workers)
    obs_grid_good = sum(1 for _, dets, _, _ in obs_grid_dets if len(dets) >= bt_module.MINIMUM_REFERENCE_TAGS)

    resolved_tag_id, obs_tag_hits, tag_sides, tag_center_span_px = _collect_observer_base_tag_stats(
        obs_frames, obs_grid_dets, candidate_ids, statuses, advice,
    )

    if target_good < 2:
        statuses.append('FAIL')
        advice.append('目标相机（front）几乎未拍到足够 AprilGrid 标签，请调整机位使标定板清晰入画')
    if obs_grid_good < 4:
        statuses.append('FAIL')
        advice.append('观测相机未拍到足够的桌面 AprilGrid 标签')
    if candidate_ids:
        if resolved_tag_id is None or obs_tag_hits < 3:
            statuses.append('WARN')
            id_desc = f'id={resolved_tag_id}' if resolved_tag_id is not None else f'候选 {list(candidate_ids)}'
            advice.append(f'观测相机仅在 {obs_tag_hits}/{len(obs_frames)} 抽样帧中同时拍到桌面板与 base_tag ({id_desc})')
        elif tag_sides and float(np.median(tag_sides)) < bt_module.MINIMUM_BASE_TAG_SIDE_PX:
            statuses.append('WARN')
            advice.append(f'base_tag 画面尺寸偏小（中位边长 {np.median(tag_sides):.1f} px < {bt_module.MINIMUM_BASE_TAG_SIDE_PX:g} px），请靠近拍摄')
        elif tag_center_span_px is not None and tag_center_span_px < 100.0:
            statuses.append('WARN')
            advice.append(f'观测相机视角移动范围偏小（标签像面跨度 {tag_center_span_px:.0f} px），建议绕目标多角度拍摄')
    else:
        advice.append('未在 hardware/grippers/gripper.yaml 中读取到 base_tag 配置，跳过 base_tag 可见性抽检')

    metrics = dict(
        observer_serial=observer_serial, tag_id=resolved_tag_id,
        target_p95_deg_s=round(static_p95, 2) if static_p95 is not None else None,
        observer_p95_deg_s=round(moving_p95, 2) if moving_p95 is not None else None,
        target_grid_frames=target_good, observer_grid_frames=obs_grid_good,
        observer_joint_tag_frames=obs_tag_hits,
        median_tag_side_px=round(float(np.median(tag_sides)), 1) if tag_sides else None,
        tag_center_span_px=tag_center_span_px,
    )
    tag_text = f' · 共同见 tag({resolved_tag_id}) {obs_tag_hits} 帧' if resolved_tag_id is not None else ''
    summary = f"目标见板 {target_good}/{len(target_frames)} · 观测见板 {obs_grid_good}/{len(obs_frames)}{tag_text}"
    return dict(
        segment='E', status=_worst(statuses), video=f'{target_video.name} + {observer_video.name}',
        metrics=metrics, summary=summary, advice=advice,
    )


def check_segment_mixups(found: dict[str, Path], results: list[dict]) -> list[dict]:
    """Cross-segment guardrails to catch swapped or duplicated A/B/C/D recordings early."""
    alerts: list[dict] = []
    by_segment = {segment_report['segment']: segment_report for segment_report in results}

    # 1. Exact duplicate recording check across A/B/C/D.
    hashes: dict[str, list[str]] = {}
    for stage in ('A', 'B', 'C', 'D'):
        path = found.get(stage)
        if path is not None and path.is_file():
            digest = artifact_identity.file_hash(path)
            hashes.setdefault(digest, []).append(stage)
    for stages in hashes.values():
        if len(stages) > 1:
            joined = ' / '.join(stages)
            alerts.append(dict(
                status='FAIL',
                code='mixup.duplicate_recording',
                summary=f'检测到重复原片：{joined} 段为同一文件',
                advice='请检查是否把同一段录像重复拷贝到了多个子目录',
            ))

    a_metrics = (by_segment.get('A') or {}).get('metrics') or {}
    b_metrics = (by_segment.get('B') or {}).get('metrics') or {}
    c_metrics = (by_segment.get('C') or {}).get('metrics') or {}
    d_metrics = (by_segment.get('D') or {}).get('metrics') or {}

    a_gyro = a_metrics.get('gyro_norm_p95_rad_s')
    b_gyro = b_metrics.get('gyro_norm_p95_rad_s')
    c_gyro = c_metrics.get('gyro_norm_p95_rad_s')
    d_windows = d_metrics.get('qualifying_windows')

    # 2. B vs D swap: B nearly static while D has zero qualifying static windows.
    if b_gyro is not None and b_gyro < 0.25 and d_windows == 0:
        alerts.append(dict(
            status='FAIL',
            code='mixup.b_d_swapped',
            summary=f'疑似将 B 与 D 目录放反（B 几乎静止 P95={b_gyro:.2f} rad/s，而 D 无静止窗口）',
            advice='请核对 B/ 与 D/ 里的录像内容并互换',
        ))

    # 3. D (no board, long static) accidentally placed in A or B.
    for stage, metrics, vis_key in (('A', a_metrics, 'visible_frames'), ('B', b_metrics, 'valid_frames')):
        dur = metrics.get('duration_s') or 0.0
        vis = metrics.get(vis_key)
        gyr = metrics.get('gyro_norm_p95_rad_s')
        if vis == 0 and dur >= 60.0 and (gyr is None or gyr < 0.5):
            alerts.append(dict(
                status='WARN',
                code=f'mixup.d_in_{stage.lower()}',
                summary=f'疑似将无标定板的 D 段放进了 {stage} 目录（时长 {dur:.1f} s 且 0 帧见板）',
                advice=f'请检查 {stage}/ 是否误放了六朝向静止 D 段录像',
            ))

    # 4. A vs B swap: A rotating rapidly while B moves very slowly.
    if a_gyro is not None and b_gyro is not None and a_gyro > 1.8 and b_gyro < 0.6:
        alerts.append(dict(
            status='WARN',
            code='mixup.a_b_swapped',
            summary=f'疑似将 A 与 B 目录放反（A 旋转剧烈 P95={a_gyro:.2f} rad/s，B 偏慢 P95={b_gyro:.2f} rad/s）',
            advice='请核对 A/（慢扫边缘）与 B/（六轴激励）是否放反',
        ))

    # 5. B vs C swap: B short & slow while C is long & vigorous.
    b_dur = b_metrics.get('duration_s') or 0.0
    c_dur = c_metrics.get('duration_s') or 0.0
    if b_gyro is not None and c_gyro is not None and b_gyro < 0.5 and c_gyro > 1.2 and b_dur < 35.0 and c_dur > 45.0:
        alerts.append(dict(
            status='WARN',
            code='mixup.b_c_swapped',
            summary=f'疑似将 B 与 C 目录放反（B 仅 {b_dur:.1f} s 且偏慢，C 长达 {c_dur:.1f} s 且运动剧烈）',
            advice='请核对 B/ 与 C/ 里的录像内容',
        ))

    return alerts


def _evaluate_single_target(
    folder: Path,
    *,
    configuration,
    n_workers: int,
    plot_dir: Path | None = None,
) -> dict:
    started = time.monotonic()
    folder = Path(folder).expanduser()
    lens = inputs.recording_lens(folder)
    found = inputs.discover_recordings(folder, allow_e=True)
    e_videos = found.pop('E', None)
    if e_videos is not None and lens != 'front':
        raise ValueError('E 段（基座标签外参标定）仅支持工作镜头 front 目录')

    serials = {stage: registry.read_insv_serial(path) for stage, path in found.items()}
    if len(set(serials.values())) != 1:
        raise ValueError('四段录像不是同一台相机：' + '，'.join(f'{k}={v}' for k, v in serials.items()))
    serial = serials['C']
    per_segment_workers = max(1, n_workers // 3)
    with ThreadPoolExecutor(max_workers=5 if e_videos is not None else 4) as pool:
        futures = [
            pool.submit(
                check_a_segment,
                found['A'],
                lens,
                configuration,
                workers=per_segment_workers,
                plot_dir=plot_dir,
                plot_prefix=serial,
            ),
            pool.submit(check_b_segment, found['B'], lens, configuration, workers=per_segment_workers),
            pool.submit(check_c_segment, found['C'], lens, configuration, workers=per_segment_workers),
            pool.submit(check_d_segment, found['D'], configuration),
        ]
        if e_videos is not None:
            futures.append(pool.submit(
                check_e_segment,
                e_videos,
                serial,
                workers=per_segment_workers,
            ))
        results = [future.result() for future in futures]

    mixups = check_segment_mixups(found, results)
    overall = _worst([row['status'] for row in results] + [item['status'] for item in mixups])
    elapsed_s = round(time.monotonic() - started, 2)
    return dict(
        schema_version=1,
        serial=serial,
        lens=lens,
        folder=str(folder.resolve()),
        overall=overall,
        elapsed_s=elapsed_s,
        segments=results,
        mixups=mixups,
    )


def _print_report(report: dict) -> None:
    from umi.infra.terminal import badge as terminal_badge

    runtime.console.section(
        f"现场快检：{report['serial']} · {report['lens']} · {report['overall']}（{report['elapsed_s']:.1f} s）"
    )
    lines: list[str] = []
    for row in report['segments']:
        lines.append(
            f"  {terminal_badge(row['status'])} {row['segment']} │ {row['summary']}   [{row['video']}]"
        )
        indent = ' ' * (10 + len(str(row['segment'])))
        for tip in row['advice']:
            lines.append(f'{indent}└─ 建议：{tip}')
    for alert in report.get('mixups', ()):
        lines.append(f"  {terminal_badge(alert['status'])} 防呆 │ {alert['summary']}")
        lines.append(f"           └─ 建议：{alert['advice']}")
    runtime.console.block(lines)


def _decode_sparse_dual_luma(video: Path, *, max_frames: int = 40) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Decode keyframes across the full clip in memory and slice front (right) and rear (left) halves."""
    fx, fy, fw, fh = crop_xywh('right')
    rx, ry, rw, rh = crop_xywh('left')

    def _read(nonkey_only: bool, stride: int, hard_cap: int) -> list[tuple[float, np.ndarray, np.ndarray]]:
        out: list[tuple[float, np.ndarray, np.ndarray]] = []
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            if nonkey_only:
                stream.codec_context.skip_frame = 'NONKEY'
            configure_decoder(stream)
            tb = float(stream.time_base)
            for idx, frame in enumerate(container.decode(stream)):
                if idx % stride != 0:
                    continue
                y_plane = frame.planes[0]
                full = np.frombuffer(y_plane, np.uint8).reshape(y_plane.height, y_plane.line_size)
                front = full[fy : fy + fh, fx : fx + fw].copy()
                rear = full[ry : ry + rh, rx : rx + rw].copy()
                t_s = float(frame.pts * tb) if frame.pts is not None else idx / 60.0
                out.append((t_s, front, rear))
                if len(out) >= hard_cap:
                    break
        return out

    frames = _read(True, 1, max(max_frames * 4, 160))
    if len(frames) < 5:
        frames = _read(False, 30, max(max_frames * 4, 160))
    if len(frames) > max_frames:
        indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[int(i)] for i in indices]
    return frames


_NOMINAL_X3_KB4_FOCAL_PX = 506.0


def _median_tag_edge_px(dets: dict) -> float | None:
    edges = []
    for corners in dets.values():
        pts = np.asarray(corners, dtype=float)
        if pts.shape == (4, 2) and np.isfinite(pts).all():
            side = float(np.mean(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)))
            if side >= 4.0:
                edges.append(side)
    return float(np.median(edges)) if edges else None


def _dual_gyro_excitation(imu: dict, joint_times: list[float], statuses: list[str], advice: list[str]) -> tuple[float, list[float], float, bool]:
    t_imu = imu['t_s']
    if len(joint_times) >= 2:
        in_joint = (t_imu >= joint_times[0]) & (t_imu <= joint_times[-1])
        gyr_window = imu['gyr'][in_joint] if int(np.sum(in_joint)) >= 10 else imu['gyr'][t_imu >= 0.0]
    else:
        gyr_window = imu['gyr'][t_imu >= 0.0]
    if len(gyr_window) == 0:
        gyr_window = imu['gyr']
    gyro_p95 = round(float(np.percentile(np.linalg.norm(gyr_window, axis=1), 95.0)), 3)
    centered = gyr_window - gyr_window.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False) / np.sqrt(max(1, len(centered)))
    s0 = float(singular[0]) if len(singular) >= 1 else 0.0
    s1 = float(singular[1]) if len(singular) >= 2 else 0.0
    ratio = round(s1 / s0, 3) if s0 > 1e-9 else 0.0
    multiaxis_ok = s1 >= 0.06 and ratio >= 0.15
    if not multiaxis_ok:
        statuses.append('FAIL')
        advice.append(
            f'共同见板时段缺少多轴旋转激励（第二主轴 RMS={s1:.3f} rad/s，比值 {ratio:.2f}），'
            '不能纯平移，请绕滚转/俯仰/偏航各缓慢摆动 ±20°–35°'
        )
    if gyro_p95 > 1.2:
        statuses.append('WARN')
        advice.append(f'dual 段转动偏快（P95={gyro_p95:.2f} rad/s），易引入卷帘快门错位，建议放慢至 ≤ 0.7 rad/s（~40°/s）')
    return gyro_p95, [round(float(x), 4) for x in singular], ratio, multiaxis_ok


def check_dual_segment(
    video: Path,
    expected_serial: str,
    configuration,
    *,
    rear_tag_size_mm: float | None = None,
    workers: int = 4,
) -> dict:
    """10-second field precheck for a dual-AprilGrid recording."""
    meta = _video_meta(video)
    resolution_err = _resolution_failure('DUAL', video, meta)
    if resolution_err is not None:
        return resolution_err
    actual_serial = registry.read_insv_serial(video)
    if actual_serial != expected_serial:
        return dict(
            segment='DUAL', status='FAIL', video=video.name, metrics=dict(**meta, serial=actual_serial),
            summary=f'序列号不匹配（期望 {expected_serial}，实际 {actual_serial}）',
            advice=['请确认 dual/ 中放的是同一台相机录制的双板原片'],
        )
    imu, imu_err = _read_imu_or_fail('DUAL', video, meta)
    if imu_err is not None:
        return imu_err

    advice: list[str] = []
    statuses: list[str] = ['OK']
    dur = meta['duration_s']
    if dur is not None and dur < 15.0:
        statuses.append('WARN')
        advice.append(f'dual 段偏短（{dur:.1f} s），建议 25–35 s 包含慢速多轴摆动与平移')
    elif dur is not None and dur > 55.0:
        statuses.append('WARN')
        advice.append(f'dual 段偏长（{dur:.1f} s），建议控制在 25–35 s')

    sampled = _decode_sparse_dual_luma(video, max_frames=40)
    local = threading.local()

    def _detect_pair(sample: tuple[float, np.ndarray, np.ndarray]) -> tuple[float, int, int, bool, float | None, float | None]:
        t_s, front_gray, rear_gray = sample
        if not hasattr(local, 'det'):
            local.det = GridDetector(refine=False)
        det_f = local.det.detect(front_gray)
        wild_f = bool(getattr(local.det, 'last_wild_tags', False))
        det_r = local.det.detect(rear_gray)
        wild_r = bool(getattr(local.det, 'last_wild_tags', False))
        return (t_s, len(det_f), len(det_r), (wild_f or wild_r),
                _median_tag_edge_px(det_f) if det_f else None,
                _median_tag_edge_px(det_r) if det_r else None)

    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        counts = list(pool.map(_detect_pair, sampled))

    min_tags = int(configuration.values.board.minimum_reference_tags)
    joint_times = [t_s for t_s, nf, nr, _, _, _ in counts if nf >= min_tags and nr >= min_tags]
    wild_frames = sum(1 for _, _, _, wild, _, _ in counts if wild)
    front_mean_corners = round(float(np.mean([4 * nf for _, nf, _, _, _, _ in counts])), 1) if counts else 0.0
    rear_mean_corners = round(float(np.mean([4 * nr for _, _, nr, _, _, _ in counts])), 1) if counts else 0.0
    front_edges = [ef for _, nf, nr, _, ef, _ in counts if nf >= min_tags and nr >= min_tags and ef is not None]
    rear_edges = [er for _, nf, nr, _, _, er in counts if nf >= min_tags and nr >= min_tags and er is not None]
    front_tag_mm = float(configuration.values.board.tag_size_mm)
    rear_tag_mm = float(rear_tag_size_mm) if rear_tag_size_mm is not None and rear_tag_size_mm > 0 else front_tag_mm
    est_front_dist_cm = round(0.1 * _NOMINAL_X3_KB4_FOCAL_PX * front_tag_mm / float(np.median(front_edges)), 1) if front_edges else None
    est_rear_dist_cm = round(0.1 * _NOMINAL_X3_KB4_FOCAL_PX * rear_tag_mm / float(np.median(rear_edges)), 1) if rear_edges else None
    if len(joint_times) < 8:
        statuses.append('FAIL')
        advice.append(
            f'同步见板帧不足（仅 {len(joint_times)}/{len(counts)} 帧两侧同时 ≥ {min_tags} 标签），'
            '请确认两块 AprilGrid 面对面间距 40–50 cm（A3 板 60–80 cm）、居中对准且无遮挡'
        )
    else:
        far_sides = []
        if est_front_dist_cm is not None and est_front_dist_cm > 1.25 * front_tag_mm:
            far_sides.append(f'front ~{est_front_dist_cm:.0f} cm')
        if est_rear_dist_cm is not None and est_rear_dist_cm > 1.25 * rear_tag_mm:
            far_sides.append(f'rear ~{est_rear_dist_cm:.0f} cm')
        if far_sides:
            statuses.append('WARN')
            advice.append(
                f"dual 单侧距板偏远（{'、'.join(far_sides)}），画面占比偏小易放大焦距与基线耦合误差，"
                f'建议缩近两板间距使单侧距板约 {round(0.83 * front_tag_mm)}–{round(1.08 * front_tag_mm)} cm'
            )
    if wild_frames >= 3:
        statuses.append('FAIL')
        advice.append(
            f'dual 段有 {wild_frames}/{len(counts)} 帧单侧鱼眼拍到重复或多余 AprilTag（可能两板过近或旁侧另有标定板），'
            '请确保单侧半球内只看到对应 1 块 AprilGrid'
        )
    elif wild_frames >= 1:
        statuses.append('WARN')
        advice.append(f'dual 段有 {wild_frames}/{len(counts)} 帧单侧边缘蹭到多余 AprilTag，建议检查两板摆放角度')

    gyro_p95, svd_rms, ratio, multiaxis_ok = _dual_gyro_excitation(imu, joint_times, statuses, advice)
    metrics = dict(
        **meta, serial=actual_serial, sampled_frames=len(counts), joint_valid_frames=len(joint_times),
        front_mean_corners=front_mean_corners, rear_mean_corners=rear_mean_corners,
        estimated_front_distance_cm=est_front_dist_cm, estimated_rear_distance_cm=est_rear_dist_cm,
        gyro_norm_p95_rad_s=gyro_p95, gyro_svd_rms_rad_s=svd_rms,
        gyro_svd_ratio_s1_s0=ratio, multiaxis_ok=multiaxis_ok,
    )
    axis_label = '正常' if multiaxis_ok else '退化'
    dist_text = (
        f' · 板距 ~{est_front_dist_cm:.0f}/{est_rear_dist_cm:.0f} cm'
        if est_front_dist_cm is not None and est_rear_dist_cm is not None
        else ''
    )
    summary = (
        f"时长 {dur or 0:.1f} s · 同步见板 {len(joint_times)}/{len(counts)}{dist_text}"
        f" · 旋转 P95={gyro_p95:.2f} rad/s · 多轴激励 {axis_label}"
    )
    return dict(segment='DUAL', status=_worst(statuses), video=video.name, metrics=metrics, summary=summary, advice=advice)


def _evaluate_dual_session(
    dual_video: Path,
    *,
    expected_serial: str,
    session_hashes: dict[str, list[str]],
    configuration,
    rear_tag_size_mm: float | None,
    n_workers: int,
) -> dict:
    started = time.monotonic()
    dual_row = check_dual_segment(
        dual_video,
        expected_serial,
        configuration,
        rear_tag_size_mm=rear_tag_size_mm,
        workers=n_workers,
    )
    mixups: list[dict] = []
    digest = artifact_identity.file_hash(dual_video)
    if digest in session_hashes:
        dup = ' / '.join(session_hashes[digest])
        mixups.append(dict(
            status='FAIL',
            code='mixup.duplicate_dual_recording',
            summary=f'检测到重复原片：dual 与 {dup} 为同一文件',
            advice='dual/ 必须放单独录制的双 AprilGrid 原片，不能复用 A/B/C/D',
        ))
    overall = _worst([dual_row['status']] + [item['status'] for item in mixups])
    return dict(
        schema_version=1,
        serial=expected_serial,
        lens='dual',
        folder=str(dual_video.parent.resolve()),
        overall=overall,
        elapsed_s=round(time.monotonic() - started, 2),
        segments=[dual_row],
        mixups=mixups,
    )


def run_precheck(
    folder: Path | list[Path],
    *,
    json_output: bool = False,
    rear_tag_size_mm: float | None = None,
    plot_dir: Path | None = None,
) -> int:
    folders = list(folder) if isinstance(folder, (list, tuple)) else [folder]
    targets = inputs.expand_calibration_targets(folders)
    configuration = config_loader.load('calibration', None)
    n_workers = recordings.n_workers(None)
    resolved_plot_dir = Path(plot_dir).expanduser().resolve() if plot_dir is not None else None

    single_kwargs = dict(configuration=configuration, n_workers=n_workers)
    if resolved_plot_dir is not None:
        single_kwargs['plot_dir'] = resolved_plot_dir
    reports = [
        _evaluate_single_target(target, **single_kwargs)
        for target in targets
    ]
    by_session: dict[Path, dict[str, dict]] = {}
    for target, rep in zip(targets, reports):
        session = target.expanduser().resolve().parent
        by_session.setdefault(session, {})[rep['lens']] = rep

    for session, pair in by_session.items():
        if 'front' not in pair or 'rear' not in pair:
            continue
        dual_video = inputs.discover_dual_recording(session)
        if dual_video is None:
            continue
        session_hashes: dict[str, list[str]] = {}
        for lens_name in ('front', 'rear'):
            try:
                found = inputs.discover_recordings(session / lens_name)
            except ValueError:
                continue
            for stage in ('A', 'B', 'C', 'D'):
                path = found.get(stage)
                if path is not None and path.is_file():
                    session_hashes.setdefault(artifact_identity.file_hash(path), []).append(f'{lens_name}/{stage}')
        reports.append(
            _evaluate_dual_session(
                dual_video,
                expected_serial=pair['front']['serial'],
                session_hashes=session_hashes,
                configuration=configuration,
                rear_tag_size_mm=rear_tag_size_mm,
                n_workers=n_workers,
            )
        )

    overall = _worst([rep['overall'] for rep in reports])
    if len(reports) == 1:
        if json_output:
            print(json.dumps(reports[0], ensure_ascii=False, indent=2))
        else:
            _print_report(reports[0])
        return 1 if overall == 'FAIL' else 0

    combined = dict(
        schema_version=1,
        overall=overall,
        elapsed_s=round(sum(rep['elapsed_s'] for rep in reports), 2),
        targets=reports,
    )
    if json_output:
        print(json.dumps(combined, ensure_ascii=False, indent=2))
    else:
        for rep in reports:
            _print_report(rep)
        summary_parts = [f"{rep['serial']}/{rep['lens']}={rep['overall']}" for rep in reports]
        runtime.console.write(
            f"快检汇总（{len(reports)} 项）：{overall} · " + ' · '.join(summary_parts),
            state='完成',
        )
    return 1 if overall == 'FAIL' else 0
