"""Poster VIO 盲区支持分析、伙伴惯性补救、光流按需升级与前视桥接策略。"""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from umi.config.parameter_models import PosterVioOptions, ReconstructionParameters
from umi.core.arms import arm_label
from umi.core.timing import video_to_imu_seconds
from umi.infra.files import write_json
from umi.perception.video.hwaccel import can_upgrade_flow_backend, resolve_flow_backend
from umi.reconstruction.backends.poster_vio import assets
from umi.reconstruction.backends.poster_vio.constants import FRONT_BASE_TAG_MASK_SCALE
from umi.reconstruction.backends.poster_vio.models import (
    ArmSolveInput,
    NaturalCamera,
    natural_training,
)
from umi.reconstruction.backends.poster_vio.observations.quality import natural_support_nodes
from umi.reconstruction.backends.poster_vio.observations.selection import select_keyframes
from umi.reconstruction.backends.poster_vio.track import FeatureCameraInput

if TYPE_CHECKING:
    from umi.reconstruction.backends.poster_vio.prepare import (
        PosterVioRequest,
        VioTaskInput,
        _PreparedArm,
    )


def effective_max_features(frontend) -> tuple[str, int]:
    backend = resolve_flow_backend(frontend.flow_backend)
    return backend, (int(frontend.cuda_maximum_features) if backend == 'dis_cuda' else int(frontend.maximum_features))


def arm_gpu_slot(arm: str, index: int = 0) -> int:
    if arm == 'left':
        return 0
    if arm == 'right':
        return 1
    return index


def merge_imu_windows(
    intervals: list[tuple[float, float]],
    t_min: float,
    t_max: float,
    margin_s: float,
) -> list[tuple[float, float]]:
    if not intervals:
        return []
    margin_s = max(0.0, float(margin_s))
    expanded = sorted(
        (max(t_min, float(a) - margin_s), min(t_max, float(b) + margin_s))
        for a, b in intervals
        if float(b) >= float(a)
    )
    merged: list[list[float]] = []
    for start, end in expanded:
        if end <= start:
            continue
        if not merged or start > merged[-1][1] + 1e-6:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(float(a), float(b)) for a, b in merged]


def windowed_front_track_budget(
    maximum_tracks: int,
    windows: list[tuple[float, float]],
    t_min: float,
    t_max: float,
) -> int:
    limit = max(0, int(maximum_tracks))
    if limit <= 0:
        return 0
    total_span = max(float(t_max - t_min), 1e-6)
    covered = sum(max(0.0, b - a) for a, b in windows)
    fraction = min(1.0, covered / total_span)
    return min(limit, max(32, int(round(limit * max(0.25, fraction)))))


def _allocate_window_budgets(windows: list[tuple[float, float]], total_budget: int) -> list[int]:
    """按窗口时长用最大余数法分配整数轨迹预算，保证总和严格不超过 total_budget。"""
    n = len(windows)
    budget = max(0, int(total_budget))
    if n == 0 or budget == 0:
        return [0] * n
    spans = [max(0.0, float(b - a)) for a, b in windows]
    total_span = sum(spans)
    weights = [1.0 / n] * n if total_span <= 1e-9 else [s / total_span for s in spans]
    if budget < n:
        alloc = [0] * n
        for idx in sorted(range(n), key=lambda i: (-weights[i], i))[:budget]:
            alloc[idx] = 1
        return alloc
    # 每个有效窗口至少保留 1 条基础配额，其余按时长比例用最大余数法分配。
    alloc = [1] * n
    rem_budget = budget - n
    exact = [rem_budget * w for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    for i, f in enumerate(floors):
        alloc[i] += f
    leftover = rem_budget - sum(floors)
    if leftover > 0:
        order = sorted(range(n), key=lambda i: (-(exact[i] - floors[i]), -weights[i], i))
        for i in order[:leftover]:
            alloc[i] += 1
    return alloc


def _merge_front_diagnostics(target: dict[str, Any], segment_diag: dict[str, Any]) -> None:
    """累计多段前视桥接窗口的诊断计数，避免后一段覆盖前一段。"""
    for camera, payload in segment_diag.items():
        if not isinstance(payload, dict):
            target[camera] = payload
            continue
        existing = target.get(camera)
        if not isinstance(existing, dict):
            entry = dict(payload)
            entry['window_segments'] = [dict(payload)]
            target[camera] = entry
            continue
        segments = list(existing.get('window_segments') or [dict(existing)])
        segments.append(dict(payload))
        merged = dict(existing)
        for key, value in payload.items():
            if key == 'window_segments':
                continue
            if isinstance(value, bool):
                merged[key] = bool(existing.get(key, False) or value)
            elif isinstance(value, (int, float)) and isinstance(existing.get(key), (int, float)) and not isinstance(existing.get(key), bool):
                merged[key] = existing[key] + value
            else:
                merged[key] = value
        merged['window_segments'] = segments
        target[camera] = merged


def _track_front_windows(
    inputs: VioTaskInput,
    arm: str,
    arm_index: int,
    recording,
    output_times: np.ndarray,
    node_times: np.ndarray,
    seed: np.ndarray,
    front: NaturalCamera,
    base_polygons: dict,
    windows: list[tuple[float, float]],
    *,
    arm_options,
    eff_max_features: int,
    budget: int,
    mask_path,
    diagnostics: dict[str, Any],
) -> tuple[dict[str, Any], ...]:
    """对互不相交的桥接窗口分段跟踪前镜头自然特征，避免把相隔数秒的两帧作为连续光流输入。"""
    frontend = inputs.options.frontend
    if not windows or budget <= 0:
        return ()
    valid_segments: list[tuple[tuple[float, float], FeatureCameraInput]] = []
    for w0, w1 in windows:
        front_stream = build_front_stream(
            inputs,
            arm,
            inputs.frame_step,
            recording,
            output_times,
            node_times,
            seed,
            front,
            base_polygons,
            inputs.parameters,
            imu_windows=[(w0, w1)],
        )
        if front_stream is not None:
            valid_segments.append(((w0, w1), front_stream))
    if not valid_segments:
        return ()
    seg_budgets = _allocate_window_budgets([seg[0] for seg in valid_segments], budget)
    combined: list[dict[str, Any]] = []
    next_track_id = 0
    for (_, front_stream), seg_budget in zip(valid_segments, seg_budgets):
        if seg_budget <= 0:
            continue
        seg_diag: dict[str, Any] = {}
        seg_tracks = assets.track_cameras(
            inputs.videos[arm],
            (front_stream,),
            masks={'front': mask_path},
            max_features=eff_max_features,
            maximum_tracks=seg_budget,
            minimum_track_length=frontend.minimum_track_length,
            maximum_track_length=frontend.maximum_track_length,
            maximum_observations_per_track=frontend.maximum_observations_per_track,
            parameters=arm_options,
            diagnostics=seg_diag,
            device_index=arm_gpu_slot(arm, arm_index),
        ).get('front', ())
        if len(valid_segments) == 1:
            diagnostics.update(seg_diag)
        else:
            _merge_front_diagnostics(diagnostics, seg_diag)
        if not seg_tracks:
            continue
        if len(valid_segments) == 1:
            combined.extend(seg_tracks)
        else:
            for track in seg_tracks:
                reassigned = dict(track, track_id=next_track_id)
                next_track_id += 1
                combined.append(reassigned)
    return tuple(combined)


def build_front_stream(
    inputs: VioTaskInput,
    arm: str,
    frame_step: int,
    recording,
    output_times: np.ndarray,
    node_times: np.ndarray,
    seed: np.ndarray,
    front: NaturalCamera,
    base_polygons: dict,
    parameters: ReconstructionParameters,
    *,
    imu_windows: list[tuple[float, float]] | None = None,
) -> FeatureCameraInput | None:
    front_nodes_all = np.searchsorted(node_times, np.round(output_times, 9))
    front_selection = select_keyframes(output_times, seed[front_nodes_all], parameters)
    frontend_cfg = parameters.poster_vio.frontend
    min_len = int(frontend_cfg.minimum_track_length)
    if imu_windows is not None:
        selected_imu = output_times[front_selection]
        keep = np.zeros(len(front_selection), dtype=bool)
        for w0, w1 in imu_windows:
            keep |= (selected_imu >= w0 - 1e-9) & (selected_imu <= w1 + 1e-9)
        front_selection = front_selection[keep]
        if len(front_selection) < min_len:
            return None
    elif not len(front_selection):
        return None

    excluded = assets.inflate_polygons(base_polygons, FRONT_BASE_TAG_MASK_SCALE)
    jaw_polys = assets.gripper_jaw_polygons(inputs, arm, recording, frame_step, front_selection)
    for frame_idx, polys in jaw_polys.items():
        excluded.setdefault(int(frame_idx), []).extend(polys)

    return FeatureCameraInput(
        'front',
        recording.source_frame_start + front_selection * frame_step,
        np.asarray(recording.video_times_s)[front_selection],
        front_nodes_all[front_selection],
        seed,
        front.T_cam_imu,
        front.model,
        excluded_polygons=excluded,
        minimum_track_length=min_len if imu_windows is not None else None,
        should_purify_front=True,
    )


def support_events(
    arm_input: _PreparedArm,
    tracks_by_camera: dict,
    *,
    prepared_arms=(),
    clock_offsets=None,
) -> np.ndarray:
    """Sorted unique IMU timestamps with direct training visual or cross base_tag support."""
    tags = arm_input.initial.tags
    training = ~tags.holdout & (tags.initialized | tags.single_tag)
    events = [arm_input.initial.node_times[[0, -1]], tags.times[training]]
    for tracks in tracks_by_camera.values():
        if tracks:
            nodes = np.concatenate([np.asarray(t['node_indices'])[natural_training(t)] for t in tracks])
            events.append(arm_input.initial.node_times[natural_support_nodes(nodes)])
    own_base = getattr(arm_input, 'base', None)
    if own_base is not None and len(own_base.times):
        cross_own = np.array([target != arm_input.arm for target in own_base.target_arms], dtype=bool)
        if np.any(cross_own):
            events.append(own_base.times[cross_own])
    if clock_offsets and len(prepared_arms) > 1:
        t0, t1 = float(arm_input.initial.node_times[0]), float(arm_input.initial.node_times[-1])
        for peer in prepared_arms:
            peer_base = getattr(peer, 'base', None)
            if getattr(peer, 'arm', None) == getattr(arm_input, 'arm', None) or peer_base is None or not len(peer_base.times):
                continue
            sees_item = np.array([target == arm_input.arm for target in peer_base.target_arms], dtype=bool)
            if np.any(sees_item):
                mapped = np.round(
                    peer_base.times[sees_item] + clock_offsets[peer.arm] - clock_offsets[arm_input.arm], 9
                )
                in_span = mapped[(mapped >= t0) & (mapped <= t1)]
                if len(in_span):
                    events.append(in_span)
    return np.unique(np.concatenate(events))


def potential_support_gap(
    arm_input: _PreparedArm,
    tracks_by_camera: dict,
    *,
    prepared_arms=(),
    clock_offsets=None,
) -> float:
    """Lower bound on the final support gap, counting training tags, natural tracks, and cross base_tag sightings."""
    events = support_events(arm_input, tracks_by_camera, prepared_arms=prepared_arms, clock_offsets=clock_offsets)
    return float(np.diff(events).max())


def recover_partner_coverage(
    inputs: VioTaskInput,
    prepared_arms: list[_PreparedArm],
    tracked: list,
    *,
    retry_arm: Callable[[int, float], tuple[_PreparedArm, tuple[dict, dict]]],
) -> None:
    """Retry an uncovered partner once, selecting on training observations alone."""
    if not any('recovery_trigger' in arm_input.initial.inertial for arm_input in prepared_arms):
        return
    maximum_gap = inputs.options.maximum_position_support_gap_s
    clock_offsets = assets.clock_offsets(inputs, tuple(inputs.arms)) if len(prepared_arms) > 1 else {}
    for index, (arm_input, (tracks, _)) in enumerate(zip(prepared_arms, tracked)):
        if 'recovery_trigger' in arm_input.initial.inertial:
            continue
        gap = potential_support_gap(arm_input, tracks, prepared_arms=prepared_arms, clock_offsets=clock_offsets)
        if gap <= maximum_gap:
            continue
        # Even perfect reprojections cannot fill this training gap. Try the
        # other seed once and retain it only if its training coverage suffices.
        inputs.console.write(
            f'{arm_label(arm_input.arm)} 训练位置支持缺口至少 {gap:.3f}s，尝试备用惯性初值',
            recording=inputs.name,
            step=(2, 3),
        )
        attempt = dict(original_gap_s=gap)
        arm_input.initial.inertial['partner_coverage_recovery'] = attempt
        try:
            candidate, candidate_tracks = retry_arm(index, gap)
        except ValueError as error:
            attempt.update(accepted=False, reason=str(error))
            continue
        candidate_arms = list(prepared_arms)
        candidate_arms[index] = candidate
        candidate_gap = potential_support_gap(
            candidate, candidate_tracks[0], prepared_arms=candidate_arms, clock_offsets=clock_offsets
        )
        attempt.update(candidate_gap_s=candidate_gap, accepted=candidate_gap <= maximum_gap)
        if attempt['accepted']:
            candidate.initial.inertial['partner_coverage_recovery'] = attempt
            prepared_arms[index], tracked[index] = candidate, candidate_tracks


def upgrade_pre_solve_flow_gaps(
    inputs: VioTaskInput,
    prepared_arms: list[_PreparedArm],
    tracked: list,
    tracking: PosterVioOptions,
) -> set[str]:
    """Tier 1.5：auto 模式下若首轮稀疏 lk_cpu 已暴露超限位置盲区且机器有可用 GPU，按需升级该手至 dis_cuda。"""
    frontend = tracking.frontend
    maximum_gap = float(inputs.options.maximum_position_support_gap_s)
    clock_offsets = assets.clock_offsets(inputs, tuple(inputs.arms)) if len(prepared_arms) > 1 else {}
    gap_arms: list[tuple[int, _PreparedArm, float]] = []
    for index, (arm_input, (tracks_by_camera, _)) in enumerate(zip(prepared_arms, tracked)):
        events = support_events(arm_input, tracks_by_camera, prepared_arms=prepared_arms, clock_offsets=clock_offsets)
        if len(events) < 2:
            continue
        max_gap = float(np.diff(events).max())
        if max_gap > maximum_gap:
            gap_arms.append((index, arm_input, max_gap))

    if not gap_arms or not can_upgrade_flow_backend(frontend.flow_backend):
        return set()

    gpu_tracking = replace(tracking, frontend=replace(frontend, flow_backend='dis_cuda'))
    upgraded: set[str] = set()
    for index, arm_input, max_gap in gap_arms:
        inputs.console.write(
            f'{arm_label(arm_input.arm)} 稀疏光流存在 {max_gap:.2f}s 盲区，按需升级 GPU 稠密光流（dis_cuda）重提特征',
            recording=inputs.name,
            step=(2, 3),
        )
        frontend_diagnostics: dict[str, Any] = {}
        masks = (
            {'front': arm_input.recording.camera.files['mask']}
            if any(stream.camera == 'front' for stream in arm_input.streams)
            else None
        )
        raw_tracks = assets.track_cameras(
            inputs.videos[arm_input.arm],
            arm_input.streams,
            masks=masks,
            max_features=int(frontend.cuda_maximum_features),
            maximum_tracks=frontend.maximum_tracks,
            minimum_track_length=frontend.minimum_track_length,
            maximum_track_length=frontend.maximum_track_length,
            maximum_observations_per_track=frontend.maximum_observations_per_track,
            parameters=gpu_tracking,
            diagnostics=frontend_diagnostics,
            device_index=arm_gpu_slot(arm_input.arm, index),
        )
        tracks_by_camera = {'front': (), 'rear': (), **raw_tracks}
        tracked[index] = (tracks_by_camera, frontend_diagnostics)
        upgraded.add(arm_input.arm)
    return upgraded


def _rewrite_inputs_after_fallback(
    inputs: VioTaskInput,
    updated_arms: tuple[ArmSolveInput, ...],
    *,
    extra_fields: dict[str, Any],
    new_frontend_diag: dict[str, dict[str, Any]] | None = None,
) -> None:
    """刷新冻结数值输入与 inputs.json 中的特征轨迹统计与兜底审计记录。"""
    directory = inputs.directory / 'poster_vio'
    new_hashes = assets.write_numerical_inputs(inputs, updated_arms)
    inputs_json_path = directory / 'inputs.json'
    if not inputs_json_path.is_file():
        return
    saved_inputs = json.loads(inputs_json_path.read_text(encoding='utf-8'))
    saved_inputs['assets'] = new_hashes
    saved_inputs.update(extra_fields)
    for arm_input in updated_arms:
        arm_d = (saved_inputs.get('diagnostics') or {}).get(arm_input.arm)
        if isinstance(arm_d, dict):
            if new_frontend_diag and arm_input.arm in new_frontend_diag:
                arm_d['frontend'] = {**(arm_d.get('frontend') or {}), **new_frontend_diag[arm_input.arm]}
            arm_d['feature_tracks'] = len(arm_input.natural_tracks)
            arm_d['feature_tracks_by_camera'] = {
                lens: sum(1 for t in arm_input.natural_tracks if t.get('camera', 'rear') == lens)
                for lens in ('front', 'rear')
            }
    write_json(inputs_json_path, saved_inputs)


def upgrade_flow_backend_on_rejection(
    inputs: VioTaskInput,
    request: PosterVioRequest,
    arms: tuple[ArmSolveInput, ...],
    *,
    initial_error: str,
    rejection_quality: dict[str, Any] | None = None,
) -> tuple[PosterVioRequest, tuple[ArmSolveInput, ...]] | None:
    """求解后兜底：当 auto 模式首轮 lk_cpu 未通过质量/支撑缺口验收且机器有显卡时，按需升级 dis_cuda 重算。"""
    frontend = inputs.options.frontend
    if not request.feature_streams or not can_upgrade_flow_backend(frontend.flow_backend):
        return None

    candidate_indices: list[int] = []
    min_gap_s = float(frontend.front_bridge_minimum_gap_s)
    margin_s = float(frontend.front_bridge_margin_s)
    for index, arm_input in enumerate(arms):
        arm = arm_input.arm
        if arm in request.flow_upgraded_arms or arm not in request.feature_streams:
            continue
        if len(arms) == 1 or initial_error.startswith(f'{arm} ') or arm_label(arm) in initial_error:
            candidate_indices.append(index)
            continue
        if rejection_quality is not None:
            arm_q = (rejection_quality.get('arms') or {}).get(arm)
            recording = inputs.recordings[arm]
            front_offset = float(recording.camera.measurements['front']['cam_time_offset_ns']) * 1e-9
            if arm_bridge_windows(arm_input, front_offset, arm_q, None, min_gap_s=min_gap_s, margin_s=margin_s):
                candidate_indices.append(index)
                continue
            for key in ('holdout', 'natural_holdout'):
                if ((arm_q or {}).get(key) or {}).get('status') == 'rejected':
                    candidate_indices.append(index)
                    break

    if not candidate_indices:
        candidate_indices = [
            i for i, a in enumerate(arms) if a.arm not in request.flow_upgraded_arms and a.arm in request.feature_streams
        ]
    if not candidate_indices:
        return None

    gpu_tracking = replace(inputs.options, frontend=replace(frontend, flow_backend='dis_cuda'))
    updated_arms = list(arms)
    new_diag_by_arm: dict[str, dict[str, Any]] = {}
    newly_upgraded: set[str] = set()

    for index in candidate_indices:
        arm_input = arms[index]
        arm = arm_input.arm
        orig_node_times, streams = request.feature_streams[arm]
        source_times = np.round(orig_node_times, 9)
        recording = inputs.recordings[arm]
        masks = (
            {'front': recording.camera.files['mask']}
            if any(stream.camera == 'front' for stream in streams) and 'mask' in recording.camera.files
            else None
        )
        inputs.console.write(
            f'{arm_label(arm)} 稀疏光流未通过验收，按需升级 GPU 稠密光流（dis_cuda）重提特征',
            recording=inputs.name,
            step=(2, 3),
        )
        started = time.monotonic()
        diag: dict[str, Any] = {}
        raw_tracks = assets.track_cameras(
            inputs.videos[arm],
            streams,
            masks=masks,
            max_features=int(frontend.cuda_maximum_features),
            maximum_tracks=frontend.maximum_tracks,
            minimum_track_length=frontend.minimum_track_length,
            maximum_track_length=frontend.maximum_track_length,
            maximum_observations_per_track=frontend.maximum_observations_per_track,
            parameters=gpu_tracking,
            diagnostics=diag,
            device_index=arm_gpu_slot(arm, index),
        )
        tracks_by_camera = {'front': (), 'rear': (), **raw_tracks}
        needs_node_remap = not np.array_equal(arm_input.times_s, source_times)
        if needs_node_remap:
            tracks_by_camera = {
                lens: tuple(
                    dict(track, node_indices=np.searchsorted(arm_input.times_s, source_times[track['node_indices']]))
                    for track in lens_tracks
                )
                for lens, lens_tracks in tracks_by_camera.items()
            }
        existing_front = tuple(t for t in arm_input.natural_tracks if t.get('camera', 'rear') == 'front')
        merged_front = tracks_by_camera['front'] or existing_front
        natural_tracks = tuple(merged_front) + tuple(tracks_by_camera['rear'])
        inputs.console.write(
            f'{arm_label(arm)} GPU 稠密光流保留特征轨迹 {len(natural_tracks)} 条 · {time.monotonic() - started:.1f}s',
            recording=inputs.name,
            step=(2, 3),
        )
        updated_arms[index] = replace(
            arm_input, observation=replace(arm_input.observation, natural_tracks=natural_tracks)
        )
        new_diag_by_arm[arm] = diag
        newly_upgraded.add(arm)

    directory = inputs.directory / 'poster_vio'
    quality_path = directory / 'quality.json'
    if quality_path.is_file():
        quality_path.replace(directory / 'lk_cpu_attempt.json')

    updated_arms_tuple = tuple(updated_arms)
    updated_request = replace(
        request,
        observations=tuple(arm_input.observation for arm_input in updated_arms_tuple),
        flow_upgraded_arms=request.flow_upgraded_arms | frozenset(newly_upgraded),
    )
    _rewrite_inputs_after_fallback(
        inputs,
        updated_arms_tuple,
        extra_fields=dict(
            flow_backend_upgrade=dict(
                stage='post_solve_fallback',
                initial_rejection=initial_error,
                upgraded_arms=sorted(newly_upgraded),
            )
        ),
        new_frontend_diag=new_diag_by_arm,
    )
    return updated_request, updated_arms_tuple


def bridge_pre_solve_front_gaps(
    inputs: VioTaskInput,
    prepared_arms: list[_PreparedArm],
    tracked: list,
    tracking: PosterVioOptions,
    *,
    upgraded_arms: set[str] | frozenset[str] = frozenset(),
) -> dict | None:
    """Tier 2A：若求解前已确认 rear 存在超出上限的位置盲区，仅在盲区外扩窗口提取净化版 front 特征。"""
    frontend = tracking.frontend
    if frontend.use_front_natural or not frontend.front_natural_fallback:
        return None
    maximum_gap = float(inputs.options.maximum_position_support_gap_s)
    margin_s = float(frontend.front_bridge_margin_s)
    clock_offsets = assets.clock_offsets(inputs, tuple(inputs.arms)) if len(prepared_arms) > 1 else {}
    arm_records = {}
    for index, (arm_input, (tracks_by_camera, frontend_diag)) in enumerate(zip(prepared_arms, tracked)):
        camera_files = arm_input.recording.camera.files
        if 'mask' not in camera_files:
            continue
        events = support_events(arm_input, tracks_by_camera, prepared_arms=prepared_arms, clock_offsets=clock_offsets)
        if len(events) < 2:
            continue
        diffs = np.diff(events)
        bad_idx = np.flatnonzero(diffs > maximum_gap)
        if not len(bad_idx):
            continue
        t_min, t_max = float(arm_input.initial.node_times[0]), float(arm_input.initial.node_times[-1])
        raw_gaps = [(float(events[i]), float(events[i + 1])) for i in bad_idx]
        windows = merge_imu_windows(raw_gaps, t_min, t_max, margin_s)
        if not windows:
            continue
        front_offset_ns = arm_input.recording.camera.measurements['front']['cam_time_offset_ns']
        output_times = video_to_imu_seconds(arm_input.recording.video_times_s, front_offset_ns)
        inputs.console.write(
            f'{arm_label(arm_input.arm)} 环境镜头存在 {float(diffs[bad_idx].max()):.2f}s 盲区，启用工作镜头局部桥接（{len(windows)} 段）',
            recording=inputs.name,
            step=(2, 3),
        )
        front_diag: dict[str, Any] = {}
        arm_tracking = (
            replace(tracking, frontend=replace(frontend, flow_backend='dis_cuda'))
            if arm_input.arm in upgraded_arms
            else tracking
        )
        _, eff_max_features = effective_max_features(arm_tracking.frontend)
        budget = windowed_front_track_budget(frontend.maximum_tracks, windows, t_min, t_max)
        raw_front = _track_front_windows(
            inputs,
            arm_input.arm,
            index,
            arm_input.recording,
            output_times,
            arm_input.initial.node_times,
            arm_input.initial.poses,
            arm_input.natural_cameras['front'],
            arm_input.base.frame_polygons,
            windows,
            arm_options=arm_tracking,
            eff_max_features=eff_max_features,
            budget=budget,
            mask_path=camera_files['mask'],
            diagnostics=front_diag,
        )
        if not raw_front:
            continue
        merged_tracks = dict(tracks_by_camera, front=raw_front)
        merged_diag = dict(frontend_diag, **front_diag)
        tracked[index] = (merged_tracks, merged_diag)
        arm_records[arm_input.arm] = dict(
            trigger='pre_solve_gap',
            max_gap_s=float(diffs[bad_idx].max()),
            raw_intervals_s=[[round(a, 4), round(b, 4)] for a, b in raw_gaps],
            imu_windows_s=[[round(a, 4), round(b, 4)] for a, b in windows],
            retained_tracks=len(raw_front),
        )
    if not arm_records:
        return None
    return dict(selected='window_bridge', stage='pre_solve', arms=arm_records)


def _localized_holdout_anomaly_times(arm_input: ArmSolveInput, holdout_q: dict[str, Any]) -> list[float]:
    """仅根据逐帧异常证据定位标签留出失败时刻，不把全部正常留出帧铺满窗口。"""
    times_s = np.asarray(arm_input.times_s, dtype=float)
    anomaly_times: list[float] = []
    for detail in holdout_q.get('invalid_depth_details') or ():
        t_val = detail.get('imu_time_s')
        if t_val is not None and np.isfinite(float(t_val)):
            anomaly_times.append(float(t_val))
    max_rms = float(holdout_q.get('maximum_rms_px') or 5.0)
    frame_peaks = holdout_q.get('frame_peak_whitened_px') or {}
    for node_key, peak_px in frame_peaks.items():
        node = int(node_key)
        if 0 <= node < len(times_s) and (not np.isfinite(float(peak_px)) or float(peak_px) > max_rms):
            anomaly_times.append(float(times_s[node]))
    for row in holdout_q.get('blur_cull_evidence') or ():
        if row.get('whole_frame_shift') or not row.get('corroborated', True):
            t_val = row.get('imu_time_s')
            if t_val is not None and np.isfinite(float(t_val)):
                anomaly_times.append(float(t_val))
            elif row.get('node') is not None:
                node = int(row['node'])
                if 0 <= node < len(times_s):
                    anomaly_times.append(float(times_s[node]))
    return anomaly_times


def _localized_natural_holdout_anomaly_times(
    arm_input: ArmSolveInput,
    natural_q: dict[str, Any],
    *,
    default_threshold_px: float = 5.0,
) -> list[float]:
    """从被拒的自然点留出观测中提取异常节点对应的 IMU 时刻。"""
    times_s = np.asarray(arm_input.times_s, dtype=float)
    threshold_px = float(natural_q.get('maximum_rms_px') or default_threshold_px)
    anomaly_times: list[float] = []
    for row in natural_q.get('observations') or ():
        err = row.get('error_px')
        is_bad = bool(row.get('invalid')) or err is None or not np.isfinite(float(err)) or float(err) > threshold_px
        if not is_bad:
            continue
        node = row.get('node')
        if node is None:
            continue
        node_idx = int(node)
        if 0 <= node_idx < len(times_s):
            anomaly_times.append(float(times_s[node_idx]))
    return anomaly_times


def _arm_raw_bridge_intervals(
    arm_input: ArmSolveInput,
    front_offset: float,
    arm_q: dict[str, Any] | None,
    *,
    min_gap_s: float,
) -> list[tuple[float, float]]:
    t_min, t_max = float(arm_input.times_s[0]), float(arm_input.times_s[-1])
    raw_intervals: list[tuple[float, float]] = []
    if arm_q is not None:
        pos_frames = (arm_q.get('position_support') or {}).get('frames') or []
        time_ref = arm_q.get('position_support_time_reference')
        if time_ref == 'video_time_s':
            shift = front_offset
        elif time_ref == 'imu_time_s':
            shift = 0.0
        else:
            shift = front_offset if 'maximum_position_support_gap_s' in arm_q else 0.0
        poster_sup = np.array(
            [float(f['video_time_s']) + shift for f in pos_frames if f.get('position_supported')],
            dtype=float,
        )
        rear_sup = np.asarray(
            ((arm_q.get('natural_by_camera') or {}).get('rear') or {}).get('support_imu_times_s', []),
            dtype=float,
        )
        cross_vid = arm_q.get('cross_base_tag_support_video_times_s')
        cross_sup = (
            (np.asarray(cross_vid, dtype=float) + front_offset)
            if cross_vid is not None
            else np.empty(0, dtype=float)
        )
        events = np.unique(np.clip(np.r_[t_min, t_max, poster_sup, rear_sup, cross_sup], t_min, t_max))
        if len(events) >= 2:
            for gap_i in np.flatnonzero(np.diff(events) >= min_gap_s):
                raw_intervals.append((float(events[gap_i]), float(events[gap_i + 1])))
        holdout_q = arm_q.get('holdout') or {}
        if holdout_q.get('status') == 'rejected':
            for t_ho in _localized_holdout_anomaly_times(arm_input, holdout_q):
                raw_intervals.append((t_ho, t_ho))
        natural_q = arm_q.get('natural_holdout') or {}
        if natural_q.get('status') == 'rejected':
            default_thresh = float(holdout_q.get('maximum_rms_px') or 5.0)
            for t_nat in _localized_natural_holdout_anomaly_times(
                arm_input, natural_q, default_threshold_px=default_thresh,
            ):
                raw_intervals.append((t_nat, t_nat))
    else:
        held = (
            np.zeros(len(arm_input.pixels), dtype=bool)
            if arm_input.tag_holdout_mask is None
            else np.asarray(arm_input.tag_holdout_mask, dtype=bool)
        )
        tag_sup = arm_input.times_s[arm_input.tag_indices[~held]]
        rear_tracks = [t for t in arm_input.natural_tracks if t.get('camera', 'rear') == 'rear']
        rear_nodes = (
            natural_support_nodes(
                np.concatenate([np.asarray(t['node_indices'])[natural_training(t)] for t in rear_tracks])
            )
            if rear_tracks
            else np.empty(0, dtype=int)
        )
        events = np.unique(np.clip(np.r_[t_min, t_max, tag_sup, arm_input.times_s[rear_nodes]], t_min, t_max))
        if len(events) >= 2:
            for gap_i in np.flatnonzero(np.diff(events) >= min_gap_s):
                raw_intervals.append((float(events[gap_i]), float(events[gap_i + 1])))
    return raw_intervals


def arm_bridge_windows(
    arm_input: ArmSolveInput,
    front_offset: float,
    arm_q: dict[str, Any] | None,
    prev_record: dict[str, Any] | None,
    *,
    min_gap_s: float,
    margin_s: float,
) -> list[tuple[float, float]]:
    t_min, t_max = float(arm_input.times_s[0]), float(arm_input.times_s[-1])
    raw_intervals = _arm_raw_bridge_intervals(arm_input, front_offset, arm_q, min_gap_s=min_gap_s)
    new_expanded = merge_imu_windows(raw_intervals, t_min, t_max, margin_s)
    if not new_expanded:
        return []
    prev_windows = [
        (float(w0), float(w1))
        for w0, w1 in ((prev_record or {}).get('imu_windows_s') or ())
    ]
    # 仅对本轮新增的原始异常区间外扩，再与上轮已外扩窗口取零边距并集，避免重复外扩。
    windows = merge_imu_windows(new_expanded + prev_windows, t_min, t_max, 0.0)
    if not windows:
        return []
    if prev_windows:
        prev_merged = merge_imu_windows(prev_windows, t_min, t_max, 0.0)
        if [[round(a, 4), round(b, 4)] for a, b in prev_merged] == [
            [round(a, 4), round(b, 4)] for a, b in windows
        ]:
            return []
    return windows


def _front_track_support_nodes(tracks: tuple[dict[str, Any], ...]) -> set[int]:
    if not tracks:
        return set()
    nodes = np.concatenate([np.asarray(t['node_indices'])[natural_training(t)] for t in tracks])
    return {int(n) for n in natural_support_nodes(nodes)}


def _front_candidate_improves(
    arm_input: ArmSolveInput,
    existing_rear: tuple[dict[str, Any], ...],
    existing_front: tuple[dict[str, Any], ...],
    candidate_front: tuple[dict[str, Any], ...],
) -> bool:
    """按字典序比较候选前视轨迹：先比最大位置支持缺口，再比有效支持节点数，最后比轨迹条数。"""
    if not candidate_front:
        return False
    if not existing_front:
        return True
    old_nodes = _front_track_support_nodes(existing_front)
    new_nodes = _front_track_support_nodes(candidate_front)
    t_min, t_max = float(arm_input.times_s[0]), float(arm_input.times_s[-1])
    held = (
        np.zeros(len(arm_input.pixels), dtype=bool)
        if arm_input.tag_holdout_mask is None
        else np.asarray(arm_input.tag_holdout_mask, dtype=bool)
    )
    tag_sup = arm_input.times_s[arm_input.tag_indices[~held]]
    rear_nodes = _front_track_support_nodes(existing_rear)
    base_times = np.r_[t_min, t_max, tag_sup, arm_input.times_s[sorted(rear_nodes)]]

    def max_gap(extra_nodes: set[int]) -> float:
        extra_t = arm_input.times_s[sorted(extra_nodes)] if extra_nodes else np.empty(0, dtype=float)
        events = np.unique(np.clip(np.r_[base_times, extra_t], t_min, t_max))
        return float(np.max(np.diff(events))) if len(events) >= 2 else 0.0

    old_gap = max_gap(old_nodes)
    new_gap = max_gap(new_nodes)
    if new_gap > old_gap + 1e-3:
        return False
    if new_gap < old_gap - 1e-3:
        return True
    if len(new_nodes) < len(old_nodes):
        return False
    if len(new_nodes) > len(old_nodes):
        return True
    return len(candidate_front) > len(existing_front)


def _persist_front_bridge_selection(
    inputs: VioTaskInput,
    request: PosterVioRequest,
    updated_arms: tuple[ArmSolveInput, ...],
    arm_records: dict[str, dict[str, Any]],
    *,
    initial_error: str,
) -> tuple[PosterVioRequest, tuple[ArmSolveInput, ...]]:
    directory = inputs.directory / 'poster_vio'
    quality_path = directory / 'quality.json'
    rejected_name = None
    if quality_path.is_file():
        rejected_path = directory / 'rear_only_attempt.json'
        quality_path.replace(rejected_path)
        rejected_name = rejected_path.name

    selection = dict(
        selected='window_bridge',
        stage='post_solve_fallback',
        initial_rejection=initial_error,
        **(dict(rejected_evidence=rejected_name) if rejected_name else {}),
        arms=arm_records,
    )
    updated_request = replace(
        request,
        observations=tuple(arm_input.observation for arm_input in updated_arms),
        front_natural_selection=selection,
    )
    _rewrite_inputs_after_fallback(
        inputs,
        updated_arms,
        extra_fields=dict(front_natural_selection=selection),
    )
    write_json(directory / 'front_natural_selection.json', selection)
    return updated_request, updated_arms


def augment_front_bridge(
    inputs: VioTaskInput,
    request: PosterVioRequest,
    arms: tuple[ArmSolveInput, ...],
    *,
    initial_error: str,
    rejection_quality: dict[str, Any] | None = None,
):
    """Tier 2B：当纯 rear 求解因位置支持缺口或盲区邻域留出漂移被拒时，按需增量提取净化版 front 特征桥接重算。"""
    frontend = inputs.options.frontend
    if frontend.use_front_natural or not frontend.front_natural_fallback:
        return None
    min_gap_s = float(frontend.front_bridge_minimum_gap_s)
    margin_s = float(frontend.front_bridge_margin_s)
    updated_arms = list(arms)
    arm_records = dict((request.front_natural_selection or {}).get('arms') or {})
    added_any = False

    for index, arm_input in enumerate(arms):
        recording = inputs.recordings[arm_input.arm]
        camera_files = recording.camera.files
        if 'mask' not in camera_files:
            continue
        t_min, t_max = float(arm_input.times_s[0]), float(arm_input.times_s[-1])
        front_offset = float(recording.camera.measurements['front']['cam_time_offset_ns']) * 1e-9
        arm_q = (rejection_quality or {}).get('arms', {}).get(arm_input.arm)
        prev_record = arm_records.get(arm_input.arm)
        raw_intervals = _arm_raw_bridge_intervals(arm_input, front_offset, arm_q, min_gap_s=min_gap_s)
        windows = arm_bridge_windows(
            arm_input,
            front_offset,
            arm_q,
            prev_record,
            min_gap_s=min_gap_s,
            margin_s=margin_s,
        )
        if not windows:
            continue
        output_times = video_to_imu_seconds(
            recording.video_times_s, recording.camera.measurements['front']['cam_time_offset_ns']
        )
        inputs.console.write(
            f'{arm_label(arm_input.arm)} 纯环境镜头未通过验收，启用工作镜头局部桥接重算（{len(windows)} 段）',
            recording=inputs.name,
            step=(2, 3),
        )
        arm_options = (
            replace(inputs.options, frontend=replace(frontend, flow_backend='dis_cuda'))
            if arm_input.arm in request.flow_upgraded_arms
            else inputs.options
        )
        _, eff_max_features = effective_max_features(arm_options.frontend)
        budget = windowed_front_track_budget(frontend.maximum_tracks, windows, t_min, t_max)
        raw_front = _track_front_windows(
            inputs,
            arm_input.arm,
            index,
            recording,
            output_times,
            arm_input.times_s,
            arm_input.seed_poses,
            arm_input.natural_cameras['front'],
            request.base_tag_polygons.get(arm_input.arm, {}),
            windows,
            arm_options=arm_options,
            eff_max_features=eff_max_features,
            budget=budget,
            mask_path=camera_files['mask'],
            diagnostics={},
        )
        existing_rear = tuple(t for t in arm_input.natural_tracks if t.get('camera', 'rear') == 'rear')
        existing_front = tuple(t for t in arm_input.natural_tracks if t.get('camera', 'rear') == 'front')
        if not _front_candidate_improves(arm_input, existing_rear, existing_front, raw_front):
            continue
        updated_arms[index] = replace(
            arm_input, observation=replace(arm_input.observation, natural_tracks=tuple(raw_front) + existing_rear)
        )
        prev_raw = list((prev_record or {}).get('raw_intervals_s') or ())
        arm_records[arm_input.arm] = dict(
            trigger='post_solve_fallback',
            raw_intervals_s=prev_raw + [[round(a, 4), round(b, 4)] for a, b in raw_intervals],
            imu_windows_s=[[round(a, 4), round(b, 4)] for a, b in windows],
            retained_tracks=len(raw_front),
        )
        added_any = True

    if not added_any:
        return None
    return _persist_front_bridge_selection(
        inputs,
        request,
        tuple(updated_arms),
        arm_records,
        initial_error=initial_error,
    )
