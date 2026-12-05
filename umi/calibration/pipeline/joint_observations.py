"""Extract synchronous optical observations for dual-board joint extrinsics refinement."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, astuple
from pathlib import Path
import threading

import av
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from umi.calibration.pipeline.board_detection import GridDetector, detect_up
from umi.calibration.pipeline.recordings import LUMA_FORMATS
from umi.calibration.solve.board_pnp import grid_points_3d, pnp_from_detections, read_kb4
from umi.core.frame import CROP, LENS_HALF, MAX_FISHEYE_RADIUS_HALF_PX, SRC_H, SRC_W, crop_xywh
from umi.devices.x3.factory_geometry import Kb4Model
from umi.infra.cache import read_npz_cache, write_npz_cache
from umi.infra.provenance import canonical_hash
from umi.perception.video.decode import configure_decoder
from umi.perception.poster.detection import DetectionSettings, PosterDetector
from umi.perception.poster.pnp import solve_frame


def _refine_kb4_pose(
    pose_cam_board: np.ndarray,
    xyz: np.ndarray,
    uv: np.ndarray,
    model: Kb4Model,
    *,
    max_rms_px: float = 2.5,
) -> np.ndarray | None:
    """Refine T_cam_board directly in KB4 pixel space with Huber loss and return T_board_cam."""
    def residual(v):
        p = xyz @ Rotation.from_rotvec(v[:3]).as_matrix().T + v[3:]
        if (p[:, 2] <= 1e-6).any():
            return np.full(uv.size, 1e3, dtype=float)
        proj = model.project(p)
        if not np.isfinite(proj).all():
            return np.full(uv.size, 1e3, dtype=float)
        return (proj - uv).ravel()

    seed = np.r_[Rotation.from_matrix(pose_cam_board[:3, :3]).as_rotvec(), pose_cam_board[:3, 3]]
    fit = least_squares(residual, seed, loss='huber', f_scale=1.5, max_nfev=40)
    if not fit.success or not np.isfinite(fit.fun).all():
        return None
    if float(np.sqrt(np.mean(np.sum(fit.fun.reshape(-1, 2) ** 2, axis=1)))) > max_rms_px:
        return None
    refined = np.eye(4, dtype=float)
    refined[:3, :3] = Rotation.from_rotvec(fit.x[:3]).as_matrix()
    refined[:3, 3] = fit.x[3:]
    return np.linalg.inv(refined)


def _poster_pairs(detector, half):
    detections, _, _ = detector.detect(half)
    margin = (SRC_H - CROP) / 2
    return [
        (int(i), np.asarray(p - margin, dtype=float))
        for i, p in detections
        if np.all((p >= margin) & (p < margin + CROP))
        and np.all(np.linalg.norm(p - SRC_H / 2.0, axis=1) <= MAX_FISHEYE_RADIUS_HALF_PX)
    ]


def _poster_pose_from_pairs(pairs, layout, model, min_tags):
    if len(pairs) < min_tags:
        return None
    xyz = np.concatenate([layout.corners_m[i] for i, _ in pairs])
    uv = np.concatenate([p for _, p in pairs])
    try:
        pose, _ = solve_frame(xyz, uv, model, maximum_rms_px=4.0)
    except ValueError:
        return None
    T_bc = _refine_kb4_pose(pose, xyz, uv, model, max_rms_px=2.5)
    if T_bc is None:
        return None
    return T_bc, xyz, uv


def _grid_pose_from_dets(det: dict, kb, model, geometry, board, *, refine_pixels: bool):
    ids = sorted(geometry.keys() & det.keys())
    if len(ids) < board.minimum_reference_tags:
        return None
    result = pnp_from_detections(det, kb, geometry, parameters=board)
    if result is None:
        return None
    xyz = np.concatenate([geometry[i] for i in ids])
    uv = np.concatenate([det[i] for i in ids])
    bearings = model.unproject(uv)
    in_disc = np.linalg.norm(uv - SRC_H / 2.0, axis=1) <= MAX_FISHEYE_RADIUS_HALF_PX
    keep = np.isfinite(bearings).all(axis=1) & (bearings[:, 2] > board.minimum_bearing_z) & in_disc
    if int(keep.sum()) < 4 * board.minimum_reference_tags:
        return None
    xyz = xyz[keep]
    uv = uv[keep]
    T_bc = result['T_bc']
    if refine_pixels:
        T_bc = _refine_kb4_pose(np.linalg.inv(T_bc), xyz, uv, model, max_rms_px=2.5)
        if T_bc is None:
            return None
    return T_bc, xyz, uv


def _pack_raw_detections(raw_rows: list[tuple]) -> dict[str, np.ndarray]:
    times = np.asarray([row[0] for row in raw_rows], dtype=np.float64)
    p_frames, p_tags, p_corners = [], [], []
    s_frames, s_tags, s_corners = [], [], []
    for frame_idx, (_, primary_det, secondary_det) in enumerate(raw_rows):
        for tag_id, pts in primary_det.items():
            p_frames.append(frame_idx)
            p_tags.append(int(tag_id))
            p_corners.append(np.asarray(pts, dtype=np.float64).reshape(4, 2))
        if secondary_det is not None:
            for tag_id, pts in secondary_det.items():
                s_frames.append(frame_idx)
                s_tags.append(int(tag_id))
                s_corners.append(np.asarray(pts, dtype=np.float64).reshape(4, 2))
    return dict(
        t=times,
        p_frames=np.asarray(p_frames, dtype=np.int64),
        p_tags=np.asarray(p_tags, dtype=np.int64),
        p_corners=np.asarray(p_corners, dtype=np.float64).reshape(-1, 4, 2),
        s_frames=np.asarray(s_frames, dtype=np.int64),
        s_tags=np.asarray(s_tags, dtype=np.int64),
        s_corners=np.asarray(s_corners, dtype=np.float64).reshape(-1, 4, 2),
    )


def _unpack_raw_detections(arrays: dict[str, np.ndarray], *, dual: bool) -> list[tuple[float, dict, dict | None]]:
    times = arrays['t']
    n = len(times)
    primary = [{} for _ in range(n)]
    secondary = ([{} for _ in range(n)] if dual else [None] * n)
    for fi, tid, pts in zip(arrays['p_frames'], arrays['p_tags'], arrays['p_corners']):
        primary[int(fi)][int(tid)] = np.asarray(pts, dtype=float)
    if dual:
        for fi, tid, pts in zip(arrays['s_frames'], arrays['s_tags'], arrays['s_corners']):
            secondary[int(fi)][int(tid)] = np.asarray(pts, dtype=float)
    return [(float(times[i]), primary[i], secondary[i]) for i in range(n)]


def _prune_managed_cache(cache: Path, *, max_entries: int = 48) -> None:
    """Keep observations/ bounded by evicting oldest marker-backed (.npz + .json) cache entries."""
    managed = [
        (npz.stat().st_mtime, npz, npz.with_suffix('.json'))
        for npz in cache.glob('*.npz')
        if npz.with_suffix('.json').is_file()
    ]
    if len(managed) <= max_entries:
        return
    managed.sort(key=lambda item: item[0], reverse=True)
    for _, npz, marker in managed[max_entries:]:
        npz.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)


def _raw_detection_rows(
    video: Path,
    signature,
    lens: str,
    *,
    grid_lens: str,
    dual: bool,
    dual_target: str,
    board,
    grid: dict,
    effective_rear_grid: dict,
    layout,
    cache: Path,
    workers: int,
) -> list:
    raw_identity = dict(
        version=1,
        video=signature,
        lens=lens,
        dual_target=dual_target if dual else 'aprilgrid',
        detection_upscale=board.detection_upscale,
        grid=grid,
        rear_grid=effective_rear_grid if (dual and dual_target == 'aprilgrid') else None,
        layout=layout.geometry_hash if (dual and dual_target == 'poster') else None,
        opencv=cv2.__version__,
    )
    raw_path = cache / f'raw_det_{canonical_hash(raw_identity)}.npz'
    raw_marker = raw_path.with_suffix('.json')
    cached_raw = read_npz_cache(raw_path, raw_marker, raw_identity)
    if cached_raw is not None:
        return _unpack_raw_detections(cached_raw[0], dual=dual)

    tls = threading.local()
    x, y, w, h = crop_xywh(LENS_HALF[grid_lens])
    rx, ry, rw, rh = crop_xywh(LENS_HALF['rear'])

    def detect_2d(sample):
        time_s, gray = sample
        if not hasattr(tls, 'grid'):
            tls.grid = GridDetector()
            if dual and dual_target == 'poster':
                tls.poster = PosterDetector(
                    DetectionSettings(
                        layout.border_bits,
                        ids=layout.ids,
                        dictionary=layout.dictionary,
                        minimum_decision_margin=0.0,
                    )
                )
        det_primary = detect_up(gray[y : y + h, x : x + w], tls.grid, up=board.detection_upscale)
        if not dual:
            return time_s, det_primary, None
        if dual_target == 'aprilgrid':
            det_secondary = detect_up(gray[ry : ry + rh, rx : rx + rw], tls.grid, up=board.detection_upscale)
        else:
            det_secondary = dict(_poster_pairs(tls.poster, gray[:, :SRC_H]))
        return time_s, det_primary, det_secondary

    with av.open(str(video)) as container, ThreadPoolExecutor(workers) as pool:
        stream = container.streams.video[0]
        if (stream.width, stream.height) != (SRC_W, SRC_H):
            raise ValueError(f'双镜头联合标定需要 {SRC_W}×{SRC_H} 原片：{video}')
        configure_decoder(stream)
        step = max(1, round(float(stream.average_rate) / (5 if dual else 10)))
        pending, raw_rows = deque(), []
        for i, frame in enumerate(container.decode(stream)):
            if i % step:
                continue
            if frame.format.name not in LUMA_FORMATS or frame.pts is None:
                raise ValueError(f'{video} 图像格式或时间戳不受支持')
            gray = np.frombuffer(frame.planes[0], np.uint8).reshape(frame.height, -1)[:, : frame.width].copy()
            pending.append(pool.submit(detect_2d, (float(frame.pts * frame.time_base), gray)))
            if len(pending) >= workers * 2:
                raw_rows.append(pending.popleft().result())
        raw_rows.extend(job.result() for job in pending)
    cache.mkdir(parents=True, exist_ok=True)
    write_npz_cache(raw_path, raw_marker, raw_identity, **_pack_raw_detections(raw_rows))
    return raw_rows


def _solve_observation_rows(
    raw_rows: list,
    *,
    video: Path,
    lens: str,
    dual: bool,
    dual_target: str,
    kb: Kb4Model,
    kb_rear: Kb4Model | None,
    grid: dict,
    effective_rear_grid: dict,
    layout,
    board,
    workers: int,
) -> dict:
    geometry = grid_points_3d(grid)
    rear_geometry = grid_points_3d(effective_rear_grid) if (dual and dual_target == 'aprilgrid') else None

    def solve_row(item):
        time_s, det_primary, det_secondary = item
        primary = _grid_pose_from_dets(det_primary, kb, kb, geometry, board, refine_pixels=dual)
        if primary is None:
            return None
        if not dual:
            return time_s, primary[0]
        if dual_target == 'aprilgrid':
            posterior = _grid_pose_from_dets(
                det_secondary, kb_rear, kb_rear, rear_geometry, board, refine_pixels=True
            )
        else:
            pairs = sorted(det_secondary.items())
            posterior = _poster_pose_from_pairs(pairs, layout, kb_rear, board.minimum_reference_tags)
        if posterior is None:
            return None
        return (time_s, primary[0], posterior[0], primary[1], primary[2], posterior[1], posterior[2])

    with ThreadPoolExecutor(max(1, workers)) as pool:
        rows = [r for r in pool.map(solve_row, raw_rows) if r is not None]
    if len(rows) < 12:
        raise ValueError(f'{video.name} 的 {lens} 有效标定板帧不足：{len(rows)}')
    data = dict(t=np.array([r[0] for r in rows]), poses=np.stack([r[1] for r in rows]))
    if not np.all(np.diff(data['t']) > 0):
        raise ValueError(f'{video} 帧时间戳未严格递增')
    if dual:
        data['rear'] = np.stack([r[2] for r in rows])
        for name, index in [('front', 3), ('rear', 5)]:
            data[name + '_ends'] = np.cumsum([len(r[index]) for r in rows])
            data[name + '_xyz'] = np.concatenate([r[index] for r in rows])
            data[name + '_uv'] = np.concatenate([r[index + 1] for r in rows])
    return data


def observe(
    video,
    signature,
    lens,
    calibrations,
    grid,
    layout,
    board,
    cache,
    workers,
    *,
    dual_target: str = 'aprilgrid',
    rear_grid: dict | None = None,
):
    """For 'dual', store both poses and actual pixels. Single lenses see an AprilGrid.

    2D pixel detections are cached independently of KB4 intrinsics so updating A-segment
    intrinsics re-solves PnP in milliseconds without re-decoding or 2x-upscaling the video.
    """
    dual = lens == 'dual'
    if dual and dual_target not in ('aprilgrid', 'poster'):
        raise ValueError(f'不支持的双板观测模式：{dual_target!r}')
    if dual and dual_target == 'poster' and layout is None:
        raise ValueError('poster 模式需要提供海报布局 layout')
    grid_lens = 'front' if dual else lens
    kb = read_kb4(calibrations[grid_lens])
    effective_rear_grid = rear_grid if rear_grid is not None else grid
    identity = dict(
        version=3, video=signature, lens=lens, grid=grid,
        board=asdict(board), kb4=list(astuple(kb)), opencv=cv2.__version__,
    )
    kb_rear = None
    if dual:
        kb_rear = read_kb4(calibrations['rear'])
        identity['dual_target'] = dual_target
        identity['rear'] = asdict(kb_rear)
        if dual_target == 'aprilgrid':
            identity['rear_grid'] = effective_rear_grid
        else:
            identity['layout'] = layout.geometry_hash
    cache = Path(cache)
    path = cache / (canonical_hash(identity) + '.npz')
    marker = path.with_suffix('.json')
    cached = read_npz_cache(path, marker, identity)
    if cached is not None:
        return cached[0]

    raw_rows = _raw_detection_rows(
        video, signature, lens, grid_lens=grid_lens, dual=dual, dual_target=dual_target,
        board=board, grid=grid, effective_rear_grid=effective_rear_grid, layout=layout,
        cache=cache, workers=workers,
    )
    data = _solve_observation_rows(
        raw_rows, video=video, lens=lens, dual=dual, dual_target=dual_target,
        kb=kb, kb_rear=kb_rear, grid=grid, effective_rear_grid=effective_rear_grid,
        layout=layout, board=board, workers=workers,
    )
    cache.mkdir(parents=True, exist_ok=True)
    write_npz_cache(path, marker, identity, **data)
    _prune_managed_cache(cache)
    return data
