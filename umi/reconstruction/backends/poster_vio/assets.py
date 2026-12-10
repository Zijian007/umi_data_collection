"""Prepare the recorded inputs used by Poster VIO."""
from __future__ import annotations

import shutil
from contextlib import contextmanager
from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING

import cv2
import numpy as np

from umi.config import operational_settings as settings
from umi.core.frame import CROP, SRC_H, SRC_W
from umi.infra.execution import available_cpu_count, daemon_map
from umi.infra.files import write_json
from umi.infra.provenance import file_hash
from umi.perception.poster import detection
from umi.perception.video import hwaccel
from umi.perception.video.decode import configure_decoder
from umi.reconstruction.backends.poster_vio.models import natural_camera
from umi.reconstruction.backends.poster_vio.track import track_frames


if TYPE_CHECKING:
    from umi.reconstruction.backends.poster_vio.prepare import VioTaskInput


def _read_feature_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError('poster_vio 自然特征遮手图必须是可读取的正方形图像')
    # X3 assets mark occlusion with nonzero pixels, the inverse of OpenCV's feature mask.
    return np.where(cv2.resize(mask, (CROP, CROP), interpolation=cv2.INTER_NEAREST) == 0,
                    255, 0).astype(np.uint8)


def inflate_polygons(frame_polygons: dict, scale: float) -> dict[int, list[np.ndarray]]:
    """按给定倍数围绕质心膨胀多边形（用于遮挡对侧手基座标签周围的手腕与夹爪壳体）。"""
    if not frame_polygons:
        return {}
    scale = float(scale)
    out: dict[int, list[np.ndarray]] = {}
    for frame_idx, polygons in frame_polygons.items():
        if not polygons:
            continue
        scaled = []
        for poly in polygons:
            pts = np.asarray(poly, dtype=float)
            if scale > 1.0:
                center = pts.mean(axis=0, keepdims=True)
                pts = center + scale * (pts - center)
            scaled.append(np.clip(pts, 0.0, float(CROP - 1)))
        out[int(frame_idx)] = scaled
    return out


def gripper_jaw_polygons(inputs: VioTaskInput, arm: str, recording, frame_step: int,
                         front_selection: np.ndarray) -> dict[int, list[np.ndarray]]:
    """复用已缓存的夹爪双指标签检测结果，构造逐帧双指间夹持腔及被夹持物包络多边形。"""
    if not len(front_selection):
        return {}
    cache_root = inputs.gripper_tag_cache
    if cache_root is None and inputs.base_tag_cache is not None:
        cache_root = inputs.base_tag_cache.parent
    camera_files = recording.camera.files
    if (cache_root is None or 'tag_distance' not in camera_files
            or arm not in inputs.videos
            or arm not in inputs.recording_hashes):
        return {}
    from umi.perception.gripper.sampling import SampledDetectionCache

    full_times = recording.full_video_times_s
    query_times = np.asarray(recording.video_times_s if full_times is None else full_times, dtype=float)
    if query_times.ndim != 1 or not len(query_times) or not np.all(np.diff(query_times) > 0):
        raise ValueError(f'{arm} 夹爪测距查询时间轴无效，无法构造工作镜头双指遮罩')
    gripper_tags = inputs.parameters.gripper_tags
    sample_cache = SampledDetectionCache.open(
        inputs.videos[arm], cache_root, inputs.recording_hashes[arm], query_times, None,
        roi_px=tuple(gripper_tags.roi_px),
        full_search_interval=gripper_tags.full_search_interval_frames,
        candidate_limit=gripper_tags.candidate_limit,
        recovery_candidate_limit=gripper_tags.recovery_candidate_limit,
        recovery_batch_size=gripper_tags.recovery_batch_size,
        require_cached=True,
    )
    if sample_cache is None:
        return {}
    corners = sample_cache.corners

    valid_tags = np.isfinite(corners).all(axis=(2, 3))
    both_valid = valid_tags[:, 0] & valid_tags[:, 1]
    w_p90 = 0.0
    if np.any(both_valid):
        spans = np.linalg.norm(corners[both_valid, 1].mean(axis=1) - corners[both_valid, 0].mean(axis=1), axis=1)
        w_p90 = float(np.percentile(spans, 90))

    jaw_quads: list[np.ndarray | None] = [None] * len(query_times)
    valid_indices = np.flatnonzero(both_valid)
    for q_idx in valid_indices:
        c0, c1 = corners[q_idx, 0].astype(float), corners[q_idx, 1].astype(float)
        p0, p1 = c0.mean(axis=0), c1.mean(axis=0)
        s0 = float(np.linalg.norm(np.roll(c0, -1, axis=0) - c0, axis=1).mean())
        s1 = float(np.linalg.norm(np.roll(c1, -1, axis=0) - c1, axis=1).mean())
        side = max(16.0, 0.5 * (s0 + s1))
        if p0[0] > p1[0]:
            p0, p1 = p1, p0
        diff = p1 - p0
        span = float(np.linalg.norm(diff))
        u = diff / max(span, 1.0)
        mid = 0.5 * (p0 + p1)
        normal = np.array([u[1], -u[0]], dtype=float)
        if float(normal @ (np.array([CROP * 0.5, CROP * 0.5], dtype=float) - mid)) < 0.0:
            normal = -normal
        holding = (w_p90 > 0.0) and (span < 0.90 * w_p90)
        half_w = 0.5 * span + (1.4 if holding else 1.0) * side
        d_back = 1.2 * side
        d_fwd = (3.4 if holding else 2.6) * side
        quad = np.array([
            mid - half_w * u - d_back * normal,
            mid + half_w * u - d_back * normal,
            mid + half_w * u + d_fwd * normal,
            mid - half_w * u + d_fwd * normal,
        ], dtype=float)
        jaw_quads[int(q_idx)] = np.clip(quad, 0.0, float(CROP - 1))

    video_times = np.asarray(recording.video_times_s, dtype=float)
    source_start = int(recording.source_frame_start)
    polygons_by_source: dict[int, list[np.ndarray]] = {}
    for sel in np.asarray(front_selection, dtype=int):
        t_vid = float(video_times[sel])
        pos = int(np.searchsorted(query_times, t_vid))
        q_idx = None
        for cand in (pos - 1, pos):
            if 0 <= cand < len(query_times) and abs(float(query_times[cand]) - t_vid) <= 1e-3:
                q_idx = cand
                break
        if q_idx is None:
            continue
        frame_polys: list[np.ndarray] = []
        quad = jaw_quads[q_idx]
        if quad is None and len(valid_indices):
            ins = int(np.searchsorted(valid_indices, q_idx))
            nearest = min(
                (valid_indices[k] for k in (ins - 1, ins) if 0 <= k < len(valid_indices)),
                key=lambda idx: abs(float(query_times[idx]) - t_vid),
                default=None,
            )
            if nearest is not None and abs(float(query_times[nearest]) - t_vid) <= 0.35:
                quad = jaw_quads[int(nearest)]
        if quad is not None:
            frame_polys.append(quad)
        for tag_slot in (0, 1):
            if valid_tags[q_idx, tag_slot] and not both_valid[q_idx]:
                tc = corners[q_idx, tag_slot].astype(float)
                ctr = tc.mean(axis=0, keepdims=True)
                frame_polys.append(np.clip(ctr + 1.5 * (tc - ctr), 0.0, float(CROP - 1)))
        if frame_polys:
            polygons_by_source[source_start + int(sel) * int(frame_step)] = frame_polys
    return polygons_by_source


def _frame_to_gray(frame, reformatter, threads: int, *, fast_luma: bool = False) -> np.ndarray:
    import av

    if isinstance(frame, av.VideoFrame):
        if fast_luma or (
            getattr(getattr(frame, 'format', None), 'name', None) == 'nv12'
            and getattr(frame, 'color_range', 0) == 2
        ):
            return hwaccel.extract_luma_gray(frame, reformatter=reformatter, threads=threads)
        src = hwaccel.wrap_nv12_full_range_luma(frame)
        return reformatter.reformat(src, format='gray', threads=threads).to_ndarray()
    return frame.to_ndarray(format='gray')


def _selected_exposures(frames, selected, *, fast_luma: bool = False):
    import av

    reformatter = av.video.reformatter.VideoReformatter()
    threads = min(4, max(1, settings.values('runtime')['decode_threads']))
    max_index = max(selected)
    for index, frame in enumerate(frames):
        if index in selected:
            timestamp = float(frame.pts * frame.time_base) if frame.pts is not None and frame.time_base else None
            gray = _frame_to_gray(frame, reformatter, threads, fast_luma=fast_luma)
            yield index, gray, timestamp
            if index == max_index:
                break


def _seeked_selected_exposures(container, stream, selected: set[int], time_by_frame: dict[int, float], *,
                               fast_luma: bool = False):
    """Jump to the nearest preceding I-frame when the earliest requested exposure is far into the clip."""
    import av

    min_index = min(selected)
    max_index = max(selected)
    if min_index <= 60 or min_index not in time_by_frame or not stream.time_base:
        frames = hwaccel.iter_decoded_frames(container, stream, configure_sw=configure_decoder)
        yield from _selected_exposures(frames, selected, fast_luma=fast_luma)
        return

    target_pairs = sorted((time_by_frame[idx], idx) for idx in selected if idx in time_by_frame)
    if len(target_pairs) != len(selected):
        frames = hwaccel.iter_decoded_frames(container, stream, configure_sw=configure_decoder)
        yield from _selected_exposures(frames, selected, fast_luma=fast_luma)
        return

    target_times = np.array([pair[0] for pair in target_pairs], dtype=np.float64)
    target_indices = np.array([pair[1] for pair in target_pairs], dtype=np.int64)
    first_time = float(target_times[0])
    seek_time = max(0.0, first_time - 1.0)
    seek_pts = int(seek_time / float(stream.time_base))
    try:
        container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
    except (av.FFmpegError, OSError, ValueError):
        container.seek(0)
        frames = hwaccel.iter_decoded_frames(container, stream, configure_sw=configure_decoder)
        yield from _selected_exposures(frames, selected, fast_luma=fast_luma)
        return

    reformatter = av.video.reformatter.VideoReformatter()
    threads = min(4, max(1, settings.values('runtime')['decode_threads']))
    decoded_iter = iter(hwaccel.iter_decoded_frames(container, stream, configure_sw=configure_decoder))
    try:
        first_frame = next(decoded_iter)
    except StopIteration:
        first_frame = None

    first_ts = (
        float(first_frame.pts * first_frame.time_base)
        if first_frame is not None and first_frame.pts is not None and first_frame.time_base
        else None
    )
    if first_frame is None or first_ts is None or first_ts > first_time + 1e-7:
        container.seek(0)
        frames = hwaccel.iter_decoded_frames(container, stream, configure_sw=configure_decoder)
        yield from _selected_exposures(frames, selected, fast_luma=fast_luma)
        return

    def _chain_first():
        yield first_frame
        yield from decoded_iter

    delivered = 0
    for frame in _chain_first():
        if frame.pts is None or not frame.time_base:
            continue
        ts = float(frame.pts * frame.time_base)
        pos = int(np.searchsorted(target_times, ts))
        matched_pos = None
        for cand in (pos - 1, pos):
            if 0 <= cand < len(target_times) and abs(float(target_times[cand]) - ts) <= 1e-6:
                matched_pos = cand
                break
        if matched_pos is not None:
            src_idx = int(target_indices[matched_pos])
            gray = _frame_to_gray(frame, reformatter, threads, fast_luma=fast_luma)
            yield src_idx, gray, ts
            delivered += 1
            if src_idx == max_index or delivered == len(target_indices):
                break


def track_cameras(video, cameras, *, masks=None, **options):
    """Decode X3 exposures once and feed both lens trackers."""
    import av

    masks = masks or {}
    cameras = tuple(replace(camera_input, feature_mask=_read_feature_mask(masks[camera_input.camera]))
                    if camera_input.camera in masks else camera_input for camera_input in cameras)
    time_by_frame = {
        int(idx): float(ts)
        for cam in cameras
        for idx, ts in zip(cam.source_frames, cam.video_times_s)
    }
    parameters = options.get('parameters')
    fast_luma = (
        parameters is not None
        and hwaccel.resolve_flow_backend(parameters.frontend.flow_backend) == 'dis_cuda'
    )

    @contextmanager
    def read_frames(selected):
        with av.open(str(video)) as container:
            if len(container.streams.video) != 1:
                raise ValueError('poster_vio 自然特征需要单路 X3 原片')
            stream = container.streams.video[0]
            if (stream.codec_context.width, stream.codec_context.height) != (SRC_W, SRC_H):
                raise ValueError('poster_vio 自然特征需要原始 3840×1920 X3 录像')
            yield _seeked_selected_exposures(
                container, stream, set(selected), time_by_frame, fast_luma=fast_luma
            )

    return track_frames(cameras, read_frames, **options)


def specifications(inputs: VioTaskInput, arms: tuple[str, ...]) -> dict[str, dict]:
    """套件声明的各手夹爪基座标签；批次关闭基座标签时为空。"""
    specs = {}
    for arm in arms:
        spec = inputs.recordings[arm].camera.base_tag if inputs.base_tag_enabled else None
        if spec is not None:
            entry = dict(id=int(spec['id']), size_m=float(spec['size_mm']) / 1000.,
                         dictionary=spec.get('dictionary', 'DICT_4X4_100'))
            if spec.get('T_camera_base_tag_matrix') is not None:
                entry['T_camera_base_tag'] = spec['T_camera_base_tag_matrix']
            specs[arm] = entry
    return specs


def clock_offsets(inputs: VioTaskInput, arms: tuple[str, ...]) -> dict[str, float]:
    """Convert native IMU times to task time for cross-arm observations."""
    return {arm: float(inputs.offsets_s[arm])
            - inputs.recordings[arm].camera.measurements['front']['cam_time_offset_ns'] * 1e-9
            for arm in arms}


def _base_tag_workers(arm_count: int) -> int:
    return max(1, min(12, available_cpu_count() // max(1, 2 * arm_count)))


def detect_base_tags(inputs: VioTaskInput, arms: tuple[str, ...], board, base_tag_specs: dict):
    owners_by_tag_id = {spec['id']: arm for arm, spec in base_tag_specs.items()}
    if len(owners_by_tag_id) != len(base_tag_specs):
        raise ValueError('双手 base tag ID 必须唯一')
    if len(arms) > 1 and set(owners_by_tag_id) & set(board.ids):
        raise ValueError('base tag ID 不能与环境海报 ID 冲突')

    base_tag_cache_dirs = {}
    if len(arms) > 1 and base_tag_specs:
        workers = _base_tag_workers(len(arms))
        bt_settings = detection.DetectionSettings(
            border_bits=1,
            frame_step=inputs.frame_step,
            full_frame_every=1,
            ids=tuple(sorted(owners_by_tag_id)),
            lens='front',
            minimum_side_px=inputs.parameters.poster.detection.minimum_side_px,
            minimum_decision_margin=inputs.parameters.poster.detection.minimum_decision_margin,
            thin_border_fallback=True,
        )

        def prepare_base_tag_cache(arm: str):
            cache_dir = inputs.base_tag_cache / arm
            detection.cached(
                inputs.videos[arm], cache_dir, bt_settings,
                progress=inputs.console.write, cache_audit=inputs.cache_audit,
                stage='base_tags', label='基座标签', workers=workers)
            return arm, cache_dir

        if all(detection.is_cached(inputs.videos[arm], inputs.base_tag_cache / arm, bt_settings) for arm in arms):
            base_tag_cache_dirs = dict(prepare_base_tag_cache(arm) for arm in arms)
            inputs.console.write('基座标签检测（复用共享解码缓存）', recording=inputs.name, step=(2, 3))
        else:
            base_tag_started = monotonic()
            inputs.console.write('基座标签检测（双手并行）', recording=inputs.name, step=(2, 3))
            base_tag_cache_dirs = dict(daemon_map(prepare_base_tag_cache, arms))
            inputs.console.write(
                f'基座标签检测耗时 {monotonic() - base_tag_started:.1f}s',
                recording=inputs.name, step=(2, 3))
    return owners_by_tag_id, base_tag_cache_dirs


def stage_observations(directory, snapshot, base_cache):
    """Keep the exact detector artifacts with the attempt and return their data."""
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(snapshot.directory / 'observations.npz', directory / 'observations.npz')
    base = None
    if base_cache is not None:
        frozen = directory / 'base_tag_observations.npz'
        shutil.copyfile(base_cache / 'observations.npz', frozen)
        base = detection.load_observations(frozen)
    return snapshot.observations, base


def freeze_inputs(inputs, request, solve_inputs, board, diagnostics, shared_gravity):
    artifacts = write_numerical_inputs(inputs, solve_inputs)
    write_json(inputs.directory / 'poster_vio' / 'inputs.json', dict(
        kind='umi_poster_vio_inputs', schema_version=1,
        board=board.record(), camera_assets=request.camera_assets, imu_assets=request.imu_assets,
        assets=artifacts, diagnostics=diagnostics, shared_gravity_m_s2=shared_gravity.tolist(),
        coordinate=request.coordinate_record, base_tag_specs=request.base_tag_specs,
        clock_offsets_s=request.clock_offsets_s,
        **(dict(front_natural_selection=request.front_natural_selection) if request.front_natural_selection else {}),
        scene_map_priors_used=False))


def write_numerical_inputs(inputs: VioTaskInput, solve_inputs) -> dict:
    """把每手冻结的数值输入写成 numerical_inputs.npz，返回各手输入文件的内容哈希。"""
    assets = {}
    for arm_input in solve_inputs:
        directory = inputs.directory / 'poster_vio' / arm_input.arm
        arrays = dict(times_s=arm_input.times_s, imu=arm_input.imu, seed_poses=arm_input.seed_poses,
                      T_cam_imu=arm_input.T_cam_imu, board_points_m=arm_input.board_points_m, pixels=arm_input.pixels,
                      tag_indices=arm_input.tag_indices, gravity_m_s2=arm_input.gravity_m_s2,
                      initial_acc_bias=arm_input.initial_acc_bias, seed_velocities=arm_input.seed_velocities,
                      initial_gyro_bias=arm_input.initial_gyro_bias, tag_holdout_mask=arm_input.tag_holdout_mask,
                      tag_initialization_mask=arm_input.tag_initialization_mask, single_tag_factor_mask=arm_input.single_tag_factor_mask,
                      base_tag_indices=arm_input.base_tag_indices,
                      base_tag_present=np.array(arm_input.T_imu_base_tag is not None),
                      base_tag_prior_source=np.array(arm_input.base_tag_prior_source),
                      T_imu_base_tag=arm_input.T_imu_base_tag if arm_input.T_imu_base_tag is not None else np.eye(4))
        observation = arm_input.observation
        arrays.update(base_tag_times_s=observation.base_tag_times_s,
                      base_tag_ids=observation.base_tag_ids,
                      base_tag_target_arms=np.asarray(observation.base_tag_target_arms, dtype='U5'),
                      base_tag_corners_px=observation.base_tag_corners_px)
        for lens in ('front', 'rear'):
            calibration = natural_camera(arm_input, lens)
            arrays[f'natural_{lens}_T_cam_imu'] = calibration.T_cam_imu
            arrays[f'natural_{lens}_intrinsics'] = np.array([
                getattr(calibration.model, name) for name in ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'k3', 'k4')])
        for track in arm_input.natural_tracks:
            for key in ('node_indices', 'pixels', 'initial_point_m'):
                arrays[f'track_{track["camera"]}_{track["track_id"]}_{key}'] = track[key]
            arrays[f'track_{track["camera"]}_{track["track_id"]}_revisit_count'] = track.get('revisit_count', 0)
            arrays[f'track_{track["camera"]}_{track["track_id"]}_holdout_mask'] = track.get(
                'holdout_mask', np.zeros(len(track['pixels']), dtype=bool))
        np.savez_compressed(directory / 'numerical_inputs.npz', **arrays)
        assets[arm_input.arm] = {name: file_hash(directory / name)
                            for name in ('observations.npz', 'numerical_inputs.npz')}
        if (directory / 'base_tag_observations.npz').is_file():
            assets[arm_input.arm]['base_tag_observations.npz'] = file_hash(directory / 'base_tag_observations.npz')
    return assets
