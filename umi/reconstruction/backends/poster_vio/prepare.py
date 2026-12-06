"""Poster VIO 每手初始化、视觉观测与求解输入准备。"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from umi.config.parameter_models import FusionParameters, PosterVioOptions, ReconstructionParameters
from umi.core.arms import arm_label
from umi.core.frame import MAX_FISHEYE_RADIUS_HALF_PX
from umi.core.geometry import imu_from_camera
from umi.core.timing import video_to_imu_seconds
from umi.infra.execution import cancellation_scope, daemon_map
from umi.infra.files import write_json
from umi.perception.poster.geometry import camera_model
from umi.perception.video.hwaccel import can_upgrade_flow_backend, resolve_flow_backend
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.backends.poster_vio.constraints import base_tag
from umi.reconstruction.backends.poster_vio.initialize import ArmSeed
from umi.reconstruction.backends.poster_vio.initialize import seed_arm
from umi.reconstruction.backends.poster_vio.models import (
    ArmSolveInput,
    NaturalCamera,
    PosterVioObservation,
    PosterVioProblem,
    natural_training,
)
from umi.reconstruction.backends.poster_vio.observations.quality import natural_support_nodes
from umi.reconstruction.backends.poster_vio.observations.selection import select_keyframes
from umi.reconstruction.backends.poster_vio.track import FeatureCameraInput
from umi.reconstruction.backends.poster_vio import assets
from umi.reconstruction.prepare_recording import PreparedRecording
from umi.store.coordinates import task_poster_frame


if TYPE_CHECKING:
    from umi.infra.terminal import Console
    from umi.perception.poster.detection import DetectionSnapshot
    from umi.store.cache import CacheAudit


@dataclass(frozen=True)
class VioTaskInput:
    name: str
    scene_name: str
    session_name: str
    requested_mode: str
    arms: tuple[str, ...]
    recordings: dict[str, PreparedRecording]
    videos: dict[str, Path]
    recording_hashes: dict[str, str]
    offsets_s: dict[str, float]
    tag_layout: Path
    base_tag_enabled: bool
    parameters: ReconstructionParameters
    fusion: FusionParameters
    frame_step: int
    directory: Path
    base_tag_cache: Path
    console: Console
    parallel_arms: bool
    cache_audit: CacheAudit | None = None
    poster_pnp_candidates: dict[str, Callable] = field(default_factory=dict)
    detections: dict[str, DetectionSnapshot | None] = field(default_factory=dict)
    gripper_tag_cache: Path | None = None

    @property
    def options(self) -> PosterVioOptions:
        return self.parameters.poster_vio


@dataclass(frozen=True)
class PosterVioRequest:
    """Frozen inputs shared by all arms in a task-local solve."""

    arms: tuple[str, ...]
    board_asset_hash: str
    observations: tuple[PosterVioObservation, ...]
    camera_assets: dict[str, dict[str, Any]]
    imu_assets: dict[str, dict[str, Any]]
    coordinate_record: dict[str, Any]
    base_tag_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    clock_offsets_s: dict[str, float] = field(default_factory=dict)
    front_natural_selection: dict | None = None
    base_tag_polygons: dict[str, dict] = field(default_factory=dict)
    feature_streams: dict[str, tuple[np.ndarray, tuple[FeatureCameraInput, ...]]] = field(default_factory=dict)
    flow_upgraded_arms: frozenset[str] = field(default_factory=frozenset)

    def problem(self) -> PosterVioProblem:
        return PosterVioProblem(self.arms, self.observations, self.base_tag_specs, self.clock_offsets_s)

    def validate_assets(self) -> None:
        if not self.board_asset_hash:
            raise ValueError('poster_vio 必须固定海报布局身份')
        if set(self.camera_assets) != set(self.arms) or set(self.imu_assets) != set(self.arms):
            raise ValueError('poster_vio 相机和 IMU 资产必须覆盖全部使用手')
        record = self.coordinate_record
        if record.get('scope') != 'task_poster' or not str(record.get('frame_id', '')).startswith('poster:'):
            raise ValueError('poster_vio 必须声明 task_poster 坐标系')


@dataclass
class _PreparedArm:
    """一只手完成初始化、等待特征跟踪的全部中间量。"""

    arm: str
    recording: PreparedRecording
    streams: tuple[FeatureCameraInput, ...]
    base: base_tag.BaseTagRows
    natural_cameras: dict[str, NaturalCamera]
    initial: ArmSeed


def prepare_task_inputs(inputs: VioTaskInput, *, jobs=None):
    """Prepare per-arm seeds, assemble observations and freeze the solver inputs."""
    parameters = inputs.parameters
    tracking = inputs.options
    arms = tuple(inputs.arms)
    if set(inputs.recordings) != set(arms):
        raise ValueError('poster_vio 需要所有预期使用手的录像')
    base_tag_specs = assets.specifications(inputs, arms)

    with (preparation_jobs(inputs) if jobs is None else nullcontext(jobs)) as jobs:
        _report_stage(inputs, '准备每手初值')
        observations, board, owners_by_tag_id = _stage_observations(inputs, arms, base_tag_specs)
        prepared_arms = _prepare_arms(inputs, arms, observations, board, parameters, owners_by_tag_id, base_tag_specs)
        jobs.start_deferred_front_videos()

        _report_stage(inputs, '组装视觉观测')
        tracked = _track_features(inputs, prepared_arms, tracking)
        _recover_partner_coverage(inputs, prepared_arms, tracked, observations, board, parameters, tracking,
                                  owners_by_tag_id, base_tag_specs)
        pre_upgraded = _upgrade_pre_solve_flow_gaps(inputs, prepared_arms, tracked, tracking)
        front_natural_selection = _bridge_pre_solve_front_gaps(
            inputs, prepared_arms, tracked, tracking, upgraded_arms=pre_upgraded
        )
        request, solve_inputs, diagnostics, shared_gravity = _assemble_solver_inputs(
            inputs, arms, prepared_arms, tracked, parameters, board, base_tag_specs)
        request = replace(
            request,
            feature_streams={
                arm_input.arm: (arm_input.initial.node_times, arm_input.streams)
                for arm_input in prepared_arms
            },
            flow_upgraded_arms=frozenset(pre_upgraded),
        )
        if front_natural_selection is not None:
            request = replace(request, front_natural_selection=front_natural_selection)
        jobs.wait_for_front_videos()

    _report_stage(inputs, '冻结求解输入')
    assets.freeze_inputs(inputs, request, solve_inputs, board, diagnostics, shared_gravity)
    return request, solve_inputs, np.eye(4)


def _report_stage(inputs: VioTaskInput, message: str) -> None:
    inputs.console.write(f'VIO 阶段 · {message}', recording=inputs.name, step=(2, 3), visible=False)


def _prepare_arms(inputs, arms, observations, board, parameters, owners_by_tag_id, base_tag_specs):
    parallel_init = len(arms) > 1
    init_started = time.monotonic()
    inputs.console.write(
        '海报姿态初始化与 IMU 对齐' + ('（双手并行）' if parallel_init else ''),
        recording=inputs.name, step=(2, 3))

    def prepare_one_arm(pair):
        arm, (poster, base) = pair
        return _prepare_arm(inputs, arm, poster, board, parameters,
                            base_detections=base, owners_by_tag_id=owners_by_tag_id,
                            base_tag_specs=base_tag_specs)

    arm_pairs = list(zip(arms, observations))
    prepared_arms = (list(daemon_map(prepare_one_arm, arm_pairs)) if parallel_init
                     else [prepare_one_arm(pair) for pair in arm_pairs])
    inputs.console.write(
        f'海报姿态初始化与 IMU 对齐完成 · {time.monotonic() - init_started:.1f}s',
        recording=inputs.name, step=(2, 3))
    return prepared_arms


def _assemble_solver_inputs(inputs, arms, prepared_arms, tracked, parameters, board, base_tag_specs):
    solve_inputs, camera_assets, imu_assets, diagnostics = _assemble(
        inputs, prepared_arms, tracked, parameters)
    solve_inputs, shared_gravity, difference = _share_gravity(solve_inputs, inputs)
    coordinate = dict(name=inputs.scene_name, session=inputs.session_name, version=None,
                      **task_poster_frame(inputs.recording_hashes, board.asset_hash), gravity_difference_deg=difference)
    # Native IMU -> common task clock. Remove the lens calibration offset before the video-clock shift.
    clock_offsets = assets.clock_offsets(inputs, arms)
    request = PosterVioRequest(arms, board.asset_hash, tuple(arm_input.observation for arm_input in solve_inputs),
                               camera_assets, imu_assets,
                               coordinate, base_tag_specs=base_tag_specs, clock_offsets_s=clock_offsets,
                               base_tag_polygons={arm_input.arm: arm_input.base.frame_polygons for arm_input in prepared_arms})
    problem = request.problem()
    try:
        solve_inputs, mount_evidence = base_tag.fit_mounts(problem, solve_inputs)
    except base_tag.BaseTagMountError as error:
        _record_mount_evidence(diagnostics, error.evidence)
        write_json(inputs.directory / 'poster_vio' / 'inputs_failure.json', dict(
            status='failed', stage='base_tag_mount', arm=error.arm, diagnostics=diagnostics,
            base_tag_specs=base_tag_specs, reason=error.reason))
        raise PosterVioQualityError(str(error)) from error.__cause__
    _record_mount_evidence(diagnostics, mount_evidence)
    solve_inputs = base_tag.expand_nodes(problem, solve_inputs)
    request = replace(request, observations=tuple(arm_input.observation for arm_input in solve_inputs))
    return request, solve_inputs, diagnostics, shared_gravity


def _record_mount_evidence(diagnostics, fits):
    for arm, evidence in fits.items():
        diagnostics[arm]['base_tag_mount_status'] = 'no_cross_camera_observations' if evidence is None else 'enabled'
        diagnostics[arm]['base_tag_mount_evidence'] = evidence


class _PreparationJobs:
    """Render deferred front videos in the background during numerical preparation."""

    def __init__(self, inputs: VioTaskInput, arms: tuple[str, ...], stack: ExitStack):
        self.inputs, self.arms, self.stack = inputs, arms, stack
        self.cancel_event = threading.Event()
        self.can_background = bool(inputs.parallel_arms) or (len(arms) == 1 and (os.cpu_count() or 1) >= 8)
        self.front_video_futures = {}

    def start_deferred_front_videos(self):
        if self.front_video_futures or not self.can_background:
            return
        recordings = self.inputs.recordings
        deferred_arms = [
            arm for arm in self.arms
            if getattr(recordings[arm], 'render_lens', None) is not None
            and not any(v.lens == 'front' for v in getattr(recordings[arm], 'lens_videos', ()))]
        if not deferred_arms:
            return
        pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=len(deferred_arms)))

        def prerender_front(arm):
            with cancellation_scope(self.cancel_event):
                return recordings[arm].lens_video('front')

        self.front_video_futures = {arm: pool.submit(copy_context().run, prerender_front, arm) for arm in deferred_arms}

    def wait_for_front_videos(self):
        for future in self.front_video_futures.values():
            future.result()


@contextmanager
def preparation_jobs(inputs: VioTaskInput):
    with ExitStack() as stack:
        jobs = _PreparationJobs(inputs, inputs.arms, stack)
        try:
            jobs.start_deferred_front_videos()
            yield jobs
        except BaseException:
            jobs.cancel_event.set()
            raise


def _stage_observations(inputs: VioTaskInput, arms: tuple[str, ...], base_tag_specs: dict):
    snapshots = [inputs.detections.get(arm) for arm in arms]
    for arm, snapshot in zip(arms, snapshots):
        if snapshot is None:
            raise ValueError(f'{arm} poster_vio 缺少环境标签检测结果')
    board = snapshots[0].layout
    owners, caches = assets.detect_base_tags(inputs, arms, board, base_tag_specs)
    root = inputs.directory / 'poster_vio'
    observations = [assets.stage_observations(root / arm, snapshot, caches.get(arm))
                    for arm, snapshot in zip(arms, snapshots, strict=True)]
    return observations, board, owners


def _prepare_arm(inputs: VioTaskInput, arm: str, detections, board, parameters: ReconstructionParameters, *,
                 base_detections, owners_by_tag_id: dict, base_tag_specs: dict | None = None,
                 coverage_gap=None) -> _PreparedArm:
    """一只手：选取海报观测 → 留出与鲁棒初值 → 惯性对齐 → 求解采样 → 节点种子 → 特征流。"""
    recording = inputs.recordings[arm]
    camera = recording.camera
    if not {'front', 'rear'} <= camera.measurements.keys():
        raise ValueError(f'{arm} poster_vio 缺少 front/rear 相机标定')
    if inputs.options.frontend.use_front_natural and 'mask' not in camera.files:
        raise ValueError(f'{arm} poster_vio front 自然特征缺少冻结遮手图')
    natural_cameras = {
        lens: NaturalCamera(np.linalg.inv(imu_from_camera(camera.measurements[lens])),
                            camera_model(camera.measurements[lens]))
        for lens in ('front', 'rear')
    }
    front_offset_ns = camera.measurements['front']['cam_time_offset_ns']
    output_times = video_to_imu_seconds(recording.video_times_s, front_offset_ns)
    initial = seed_arm(arm, detections, board, recording.imu, output_times, natural_cameras['rear'], parameters,
                       inputs.fusion, rear_offset_ns=camera.measurements['rear']['cam_time_offset_ns'],
                       keyframe_maximum_dt_s=inputs.options.keyframes.maximum_dt_s,
                       solve_candidates=inputs.poster_pnp_candidates.get(arm), coverage_gap=coverage_gap)
    det_cfg = parameters.poster.detection
    bt_cfg = parameters.base_tag
    tag_sizes_m = ({owner: float(spec['size_m']) for owner, spec in base_tag_specs.items()}
                   if base_tag_specs else None)
    base = base_tag.observation_rows(
        base_detections, front_offset_ns, output_times, owners_by_tag_id,
        maximum_dt_s=inputs.options.keyframes.maximum_dt_s,
        cross_maximum_dt_s=bt_cfg.cross_maximum_dt_s,
        minimum_cross_frames=bt_cfg.minimum_cross_frames,
        observer_arm=arm, model=natural_cameras['front'].model,
        max_radius_px=MAX_FISHEYE_RADIUS_HALF_PX,
        minimum_side_px=det_cfg.minimum_side_px,
        tag_sizes_m=tag_sizes_m,
        maximum_single_tag_rms_px=bt_cfg.maximum_single_tag_rms_px,
        cross_maximum_grazing_deg=bt_cfg.cross_maximum_grazing_deg)
    streams = _feature_streams(inputs, arm, inputs.frame_step, recording, detections, initial.rear_feature_mask,
                               initial.rear_imu_times, output_times, initial.node_times, initial.poses,
                               natural_cameras, base, parameters)
    return _PreparedArm(arm, recording, streams, base, natural_cameras, initial)


def _merge_imu_windows(intervals: list[tuple[float, float]], t_min: float, t_max: float,
                       margin_s: float) -> list[tuple[float, float]]:
    if not intervals:
        return []
    margin_s = max(0.0, float(margin_s))
    expanded = sorted((max(t_min, float(a) - margin_s), min(t_max, float(b) + margin_s))
                      for a, b in intervals if float(b) >= float(a))
    merged: list[list[float]] = []
    for start, end in expanded:
        if end <= start:
            continue
        if not merged or start > merged[-1][1] + 1e-6:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(float(a), float(b)) for a, b in merged]


def _build_front_stream(inputs: VioTaskInput, arm: str, frame_step: int, recording, output_times: np.ndarray,
                        node_times: np.ndarray, seed: np.ndarray, front: NaturalCamera,
                        base_polygons: dict, parameters: ReconstructionParameters, *,
                        imu_windows: list[tuple[float, float]] | None = None) -> FeatureCameraInput | None:
    front_nodes_all = np.searchsorted(node_times, np.round(output_times, 9))
    front_selection = select_keyframes(output_times, seed[front_nodes_all], parameters)
    frontend_cfg = parameters.poster_vio.frontend
    if imu_windows is not None:
        selected_imu = output_times[front_selection]
        keep = np.zeros(len(front_selection), dtype=bool)
        for w0, w1 in imu_windows:
            keep |= (selected_imu >= w0 - 1e-9) & (selected_imu <= w1 + 1e-9)
        front_selection = front_selection[keep]
        min_len = int(frontend_cfg.front_minimum_track_length)
        if len(front_selection) < min_len:
            return None
    else:
        if not len(front_selection):
            return None
        min_len = min(
            int(frontend_cfg.front_minimum_track_length),
            max(int(frontend_cfg.minimum_track_length), min(len(front_selection), 5)),
        )
        if len(front_selection) < int(frontend_cfg.minimum_track_length):
            min_len = max(2, len(front_selection))

    scale = float(frontend_cfg.front_base_tag_mask_scale)
    excluded = assets.inflate_polygons(base_polygons, scale)
    jaw_polys = assets.gripper_jaw_polygons(inputs, arm, recording, frame_step, front_selection)
    for frame_idx, polys in jaw_polys.items():
        excluded.setdefault(int(frame_idx), []).extend(polys)

    return FeatureCameraInput(
        'front', recording.source_frame_start + front_selection * frame_step,
        np.asarray(recording.video_times_s)[front_selection],
        front_nodes_all[front_selection],
        seed, front.T_cam_imu, front.model,
        excluded_polygons=excluded,
        minimum_track_length=min_len if imu_windows is not None else None,
        should_purify_front=True,
    )


def _feature_streams(inputs: VioTaskInput, arm: str, frame_step, recording, detections, feature_selected,
                     all_rear_times, output_times, node_times, seed, natural_cameras,
                     base: base_tag.BaseTagRows, parameters):
    """工作镜头与环境镜头各一路关键帧特征流；标签与双指夹持区域从自然特征中排除。"""
    frame_polygons = {}
    for sample, corners in zip(detections.sample_indices, detections.corners_px):
        if feature_selected[sample]:
            frame_polygons.setdefault(int(detections.source_frame_indices[sample]), []).append(corners)
    rear_samples = np.flatnonzero(feature_selected)
    rear_nodes = np.searchsorted(node_times, np.round(all_rear_times[rear_samples], 9))
    rear_selection = select_keyframes(all_rear_times[rear_samples], seed[rear_nodes], parameters)
    rear_samples = rear_samples[rear_selection]
    front, rear = natural_cameras['front'], natural_cameras['rear']
    rear_stream = FeatureCameraInput(
        'rear', detections.source_frame_indices[rear_samples],
        detections.video_times_s[rear_samples], rear_nodes[rear_selection],
        seed, rear.T_cam_imu, rear.model, excluded_polygons=frame_polygons,
    )
    if not parameters.poster_vio.frontend.use_front_natural:
        return (rear_stream,)
    front_stream = _build_front_stream(
        inputs, arm, frame_step, recording, output_times, node_times, seed, front,
        base.frame_polygons, parameters, imu_windows=None)
    if front_stream is None:
        return (rear_stream,)
    return (front_stream, rear_stream)


def _recover_partner_coverage(inputs, prepared_arms, tracked, observations, board, parameters, tracking,
                              owners_by_tag_id, base_tag_specs=None):
    """Retry an uncovered partner once, selecting on training observations alone."""
    if not any('recovery_trigger' in arm_input.initial.inertial for arm_input in prepared_arms):
        return
    maximum_gap = inputs.options.maximum_position_support_gap_s
    clock_offsets = assets.clock_offsets(inputs, tuple(inputs.arms)) if len(prepared_arms) > 1 else {}
    for index, (arm_input, (tracks, _)) in enumerate(zip(prepared_arms, tracked)):
        if 'recovery_trigger' in arm_input.initial.inertial:
            continue
        gap = _potential_support_gap(arm_input, tracks, prepared_arms=prepared_arms, clock_offsets=clock_offsets)
        if gap <= maximum_gap:
            continue
        # Even perfect reprojections cannot fill this training gap. Try the
        # other seed once and retain it only if its training coverage suffices.
        inputs.console.write(f'{arm_label(arm_input.arm)} 训练位置支持缺口至少 {gap:.3f}s，尝试备用惯性初值',
                             recording=inputs.name, step=(2, 3))
        attempt = dict(original_gap_s=gap)
        arm_input.initial.inertial['partner_coverage_recovery'] = attempt
        try:
            poster, base = observations[index]
            candidate = _prepare_arm(inputs, arm_input.arm, poster, board, parameters,
                base_detections=base, owners_by_tag_id=owners_by_tag_id,
                base_tag_specs=base_tag_specs, coverage_gap=gap)
            candidate_tracks = _track_features(inputs, [candidate], tracking)[0]
        except ValueError as error:
            attempt.update(accepted=False, reason=str(error))
            continue
        candidate_arms = list(prepared_arms)
        candidate_arms[index] = candidate
        candidate_gap = _potential_support_gap(
            candidate, candidate_tracks[0], prepared_arms=candidate_arms, clock_offsets=clock_offsets
        )
        attempt.update(candidate_gap_s=candidate_gap,
                       accepted=candidate_gap <= maximum_gap)
        if attempt['accepted']:
            candidate.initial.inertial['partner_coverage_recovery'] = attempt
            prepared_arms[index], tracked[index] = candidate, candidate_tracks


def _potential_support_gap(arm_input, tracks_by_camera, *, prepared_arms=(), clock_offsets=None):
    """Lower bound on the final support gap, counting training tags, natural tracks, and cross base_tag sightings."""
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
    return float(np.diff(np.unique(np.concatenate(events))).max())


def _support_events(arm_input: _PreparedArm, tracks_by_camera: dict, *, prepared_arms=(), clock_offsets=None) -> np.ndarray:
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


def _effective_max_features(frontend) -> tuple[str, int]:
    backend = resolve_flow_backend(frontend.flow_backend)
    return backend, (int(frontend.cuda_maximum_features) if backend == 'dis_cuda' else int(frontend.maximum_features))


def _arm_gpu_slot(arm: str, index: int = 0) -> int:
    if arm == 'left':
        return 0
    if arm == 'right':
        return 1
    return index


def _windowed_front_track_budget(maximum_tracks: int, windows: list[tuple[float, float]],
                                 t_min: float, t_max: float) -> int:
    total_span = max(float(t_max - t_min), 1e-6)
    covered = sum(max(0.0, b - a) for a, b in windows)
    fraction = min(1.0, covered / total_span)
    return max(32, min(int(maximum_tracks), int(round(maximum_tracks * max(0.25, fraction)))))


def _upgrade_pre_solve_flow_gaps(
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
        events = _support_events(arm_input, tracks_by_camera, prepared_arms=prepared_arms, clock_offsets=clock_offsets)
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
            device_index=_arm_gpu_slot(arm_input.arm, index),
        )
        tracks_by_camera = {'front': (), 'rear': (), **raw_tracks}
        tracked[index] = (tracks_by_camera, frontend_diagnostics)
        upgraded.add(arm_input.arm)
    return upgraded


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
            if _arm_bridge_windows(arm_input, front_offset, arm_q, None, min_gap_s=min_gap_s, margin_s=margin_s):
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
            device_index=_arm_gpu_slot(arm, index),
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
    new_hashes = assets.write_numerical_inputs(inputs, updated_arms_tuple)
    inputs_json_path = directory / 'inputs.json'
    if inputs_json_path.is_file():
        saved_inputs = json.loads(inputs_json_path.read_text(encoding='utf-8'))
        saved_inputs['assets'] = new_hashes
        saved_inputs['flow_backend_upgrade'] = dict(
            stage='post_solve_fallback',
            initial_rejection=initial_error,
            upgraded_arms=sorted(newly_upgraded),
        )
        for arm_input in updated_arms_tuple:
            arm_d = (saved_inputs.get('diagnostics') or {}).get(arm_input.arm)
            if isinstance(arm_d, dict):
                if arm_input.arm in new_diag_by_arm:
                    arm_d['frontend'] = {**(arm_d.get('frontend') or {}), **new_diag_by_arm[arm_input.arm]}
                arm_d['feature_tracks'] = len(arm_input.natural_tracks)
                arm_d['feature_tracks_by_camera'] = {
                    lens: sum(1 for t in arm_input.natural_tracks if t.get('camera', 'rear') == lens)
                    for lens in ('front', 'rear')
                }
        write_json(inputs_json_path, saved_inputs)
    return updated_request, updated_arms_tuple


def _bridge_pre_solve_front_gaps(inputs: VioTaskInput, prepared_arms: list[_PreparedArm],
                                 tracked: list, tracking: PosterVioOptions, *,
                                 upgraded_arms: set[str] | frozenset[str] = frozenset()) -> dict | None:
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
        events = _support_events(arm_input, tracks_by_camera, prepared_arms=prepared_arms, clock_offsets=clock_offsets)
        if len(events) < 2:
            continue
        diffs = np.diff(events)
        bad_idx = np.flatnonzero(diffs > maximum_gap)
        if not len(bad_idx):
            continue
        t_min, t_max = float(arm_input.initial.node_times[0]), float(arm_input.initial.node_times[-1])
        raw_gaps = [(float(events[i]), float(events[i + 1])) for i in bad_idx]
        windows = _merge_imu_windows(raw_gaps, t_min, t_max, margin_s)
        if not windows:
            continue
        front_offset_ns = arm_input.recording.camera.measurements['front']['cam_time_offset_ns']
        output_times = video_to_imu_seconds(arm_input.recording.video_times_s, front_offset_ns)
        front_stream = _build_front_stream(
            inputs, arm_input.arm, inputs.frame_step, arm_input.recording, output_times,
            arm_input.initial.node_times, arm_input.initial.poses, arm_input.natural_cameras['front'],
            arm_input.base.frame_polygons, inputs.parameters, imu_windows=windows)
        if front_stream is None:
            continue
        inputs.console.write(
            f'{arm_label(arm_input.arm)} 环境镜头存在 {float(diffs[bad_idx].max()):.2f}s 盲区，启用工作镜头局部桥接（{len(windows)} 段）',
            recording=inputs.name, step=(2, 3))
        front_diag = {}
        arm_tracking = (
            replace(tracking, frontend=replace(frontend, flow_backend='dis_cuda'))
            if arm_input.arm in upgraded_arms
            else tracking
        )
        _, eff_max_features = _effective_max_features(arm_tracking.frontend)
        budget = _windowed_front_track_budget(frontend.maximum_tracks, windows, t_min, t_max)
        raw_front = assets.track_cameras(
            inputs.videos[arm_input.arm], (front_stream,), masks={'front': camera_files['mask']},
            max_features=eff_max_features,
            maximum_tracks=budget,
            minimum_track_length=frontend.minimum_track_length,
            maximum_track_length=frontend.maximum_track_length,
            maximum_observations_per_track=frontend.maximum_observations_per_track,
            parameters=arm_tracking, diagnostics=front_diag,
            device_index=_arm_gpu_slot(arm_input.arm, index)).get('front', ())
        if not raw_front:
            continue
        merged_tracks = dict(tracks_by_camera, front=raw_front)
        merged_diag = dict(frontend_diag, **front_diag)
        tracked[index] = (merged_tracks, merged_diag)
        arm_records[arm_input.arm] = dict(
            trigger='pre_solve_gap',
            max_gap_s=float(diffs[bad_idx].max()),
            imu_windows_s=[[round(a, 4), round(b, 4)] for a, b in windows],
            retained_tracks=len(raw_front),
        )
    if not arm_records:
        return None
    return dict(selected='window_bridge', stage='pre_solve', arms=arm_records)


def _arm_bridge_windows(
    arm_input: ArmSolveInput,
    front_offset: float,
    arm_q: dict[str, Any] | None,
    prev_record: dict[str, Any] | None,
    *,
    min_gap_s: float,
    margin_s: float,
) -> list[tuple[float, float]]:
    t_min, t_max = float(arm_input.times_s[0]), float(arm_input.times_s[-1])
    raw_intervals: list[tuple[float, float]] = []
    if arm_q is not None:
        pos_frames = (arm_q.get('position_support') or {}).get('frames') or []
        shift = front_offset if 'maximum_position_support_gap_s' in arm_q else 0.0
        poster_sup = np.array([float(f['video_time_s']) + shift for f in pos_frames if f.get('position_supported')], dtype=float)
        rear_sup = np.asarray(((arm_q.get('natural_by_camera') or {}).get('rear') or {}).get('support_imu_times_s', []), dtype=float)
        cross_vid = arm_q.get('cross_base_tag_support_video_times_s')
        cross_sup = (np.asarray(cross_vid, dtype=float) + front_offset) if cross_vid is not None else np.empty(0, dtype=float)
        events = np.unique(np.clip(np.r_[t_min, t_max, poster_sup, rear_sup, cross_sup], t_min, t_max))
        if len(events) >= 2:
            for gap_i in np.flatnonzero(np.diff(events) >= min_gap_s):
                raw_intervals.append((float(events[gap_i]), float(events[gap_i + 1])))
        holdout_q = arm_q.get('holdout') or {}
        if holdout_q.get('status') == 'rejected':
            raw_intervals.extend((float(t_ho), float(t_ho)) for t_ho in (holdout_q.get('imu_times_s') or ()))
    else:
        held = np.zeros(len(arm_input.pixels), dtype=bool) if arm_input.tag_holdout_mask is None else np.asarray(arm_input.tag_holdout_mask, dtype=bool)
        tag_sup = arm_input.times_s[arm_input.tag_indices[~held]]
        rear_tracks = [t for t in arm_input.natural_tracks if t.get('camera', 'rear') == 'rear']
        rear_nodes = (natural_support_nodes(np.concatenate([np.asarray(t['node_indices'])[natural_training(t)] for t in rear_tracks]))
                      if rear_tracks else np.empty(0, dtype=int))
        events = np.unique(np.clip(np.r_[t_min, t_max, tag_sup, arm_input.times_s[rear_nodes]], t_min, t_max))
        if len(events) >= 2:
            for gap_i in np.flatnonzero(np.diff(events) >= min_gap_s):
                raw_intervals.append((float(events[gap_i]), float(events[gap_i + 1])))

    if prev_record and prev_record.get('imu_windows_s'):
        raw_intervals.extend((float(w0), float(w1)) for w0, w1 in prev_record['imu_windows_s'])
    windows = _merge_imu_windows(raw_intervals, t_min, t_max, margin_s)
    if not windows:
        return []
    if prev_record and prev_record.get('imu_windows_s') == [[round(a, 4), round(b, 4)] for a, b in windows]:
        return []
    return windows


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
    new_hashes = assets.write_numerical_inputs(inputs, updated_arms)
    inputs_json_path = directory / 'inputs.json'
    if inputs_json_path.is_file():
        saved_inputs = json.loads(inputs_json_path.read_text(encoding='utf-8'))
        saved_inputs['assets'] = new_hashes
        saved_inputs['front_natural_selection'] = selection
        for arm_input in updated_arms:
            arm_d = (saved_inputs.get('diagnostics') or {}).get(arm_input.arm)
            if isinstance(arm_d, dict):
                arm_d['feature_tracks'] = len(arm_input.natural_tracks)
                arm_d['feature_tracks_by_camera'] = {
                    lens: sum(1 for t in arm_input.natural_tracks if t.get('camera', 'rear') == lens)
                    for lens in ('front', 'rear')
                }
        write_json(inputs_json_path, saved_inputs)
    write_json(directory / 'front_natural_selection.json', selection)
    return updated_request, updated_arms


def augment_front_bridge(inputs: VioTaskInput, request: PosterVioRequest,
                         arms: tuple[ArmSolveInput, ...], *, initial_error: str,
                         rejection_quality: dict[str, Any] | None = None):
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
        windows = _arm_bridge_windows(
            arm_input, front_offset, (rejection_quality or {}).get('arms', {}).get(arm_input.arm),
            arm_records.get(arm_input.arm), min_gap_s=min_gap_s, margin_s=margin_s,
        )
        if not windows:
            continue
        output_times = video_to_imu_seconds(recording.video_times_s, recording.camera.measurements['front']['cam_time_offset_ns'])
        front_stream = _build_front_stream(
            inputs, arm_input.arm, inputs.frame_step, recording, output_times,
            arm_input.times_s, arm_input.seed_poses, arm_input.natural_cameras['front'],
            request.base_tag_polygons.get(arm_input.arm, {}), inputs.parameters, imu_windows=windows)
        if front_stream is None:
            continue
        inputs.console.write(
            f'{arm_label(arm_input.arm)} 纯环境镜头未通过验收，启用工作镜头局部桥接重算（{len(windows)} 段）',
            recording=inputs.name, step=(2, 3))
        arm_options = (
            replace(inputs.options, frontend=replace(frontend, flow_backend='dis_cuda'))
            if arm_input.arm in request.flow_upgraded_arms
            else inputs.options
        )
        _, eff_max_features = _effective_max_features(arm_options.frontend)
        budget = _windowed_front_track_budget(frontend.maximum_tracks, windows, t_min, t_max)
        raw_front = assets.track_cameras(
            inputs.videos[arm_input.arm], (front_stream,), masks={'front': camera_files['mask']},
            max_features=eff_max_features, maximum_tracks=budget,
            minimum_track_length=frontend.minimum_track_length,
            maximum_track_length=frontend.maximum_track_length,
            maximum_observations_per_track=frontend.maximum_observations_per_track,
            parameters=arm_options, diagnostics={},
            device_index=_arm_gpu_slot(arm_input.arm, index)).get('front', ())
        existing_rear = tuple(t for t in arm_input.natural_tracks if t.get('camera', 'rear') == 'rear')
        existing_front = tuple(t for t in arm_input.natural_tracks if t.get('camera', 'rear') == 'front')
        if not raw_front or len(raw_front) <= len(existing_front):
            continue
        updated_arms[index] = replace(
            arm_input, observation=replace(arm_input.observation, natural_tracks=tuple(raw_front) + existing_rear)
        )
        arm_records[arm_input.arm] = dict(
            trigger='post_solve_fallback',
            imu_windows_s=[[round(a, 4), round(b, 4)] for a, b in windows],
            retained_tracks=len(raw_front),
        )
        added_any = True

    if not added_any:
        return None
    return _persist_front_bridge_selection(
        inputs, request, tuple(updated_arms), arm_records, initial_error=initial_error,
    )


def _track_features(inputs: VioTaskInput, prepared_arms: list[_PreparedArm], tracking) -> list:
    """各手自然特征跟踪（双手并行）；返回每手 (按镜头的轨迹, 前端诊断)。"""
    frontend = inputs.options.frontend
    eff_backend, eff_max_features = _effective_max_features(frontend)

    def track_arm(pair):
        index, arm_input = pair
        frontend_diagnostics = {}
        masks = ({'front': arm_input.recording.camera.files['mask']}
                 if any(stream.camera == 'front' for stream in arm_input.streams) else None)
        raw_tracks = assets.track_cameras(
            inputs.videos[arm_input.arm], arm_input.streams, masks=masks,
            max_features=eff_max_features,
            maximum_tracks=frontend.maximum_tracks,
            minimum_track_length=frontend.minimum_track_length,
            maximum_track_length=frontend.maximum_track_length,
            maximum_observations_per_track=frontend.maximum_observations_per_track,
            parameters=tracking, diagnostics=frontend_diagnostics,
            device_index=_arm_gpu_slot(arm_input.arm, index))
        tracks_by_camera = {'front': (), 'rear': (), **raw_tracks}
        return tracks_by_camera, frontend_diagnostics

    tracking_started = time.monotonic()
    label = f'自然特征跟踪 · {eff_backend}' + ('（双手并行）' if len(prepared_arms) > 1 else '')
    inputs.console.write(label, recording=inputs.name, step=(2, 3))
    indexed_arms = list(enumerate(prepared_arms))
    tracked = (daemon_map(track_arm, indexed_arms) if len(prepared_arms) > 1
               else [track_arm(indexed_arms[0])])
    track_count = sum(sum(len(value) for value in result[0].values()) for result in tracked)
    inputs.console.write(
        f'保留特征轨迹 {track_count} 条 · {time.monotonic() - tracking_started:.1f}s',
        recording=inputs.name, step=(2, 3))
    return tracked


def _assemble(inputs: VioTaskInput, prepared_arms: list[_PreparedArm], tracked: list, parameters):
    """每手的观测、求解输入、资产记录与诊断。"""
    fusion = inputs.fusion
    solve_inputs = []
    camera_assets, imu_assets, diagnostics = {}, {}, {}
    for arm_input, (tracks_by_camera, frontend_diagnostics) in zip(prepared_arms, tracked):
        tags = arm_input.initial.tags
        natural_tracks = tuple(track for lens in ('front', 'rear') for track in tracks_by_camera[lens])
        observation = PosterVioObservation(
            arm_input.arm, arm_input.initial.node_times[arm_input.initial.tag_indices], tags.ids, tags.pixels, natural_tracks,
            arm_input.base.target_arms, arm_input.base.times, arm_input.base.ids, arm_input.base.pixels)
        rear = arm_input.natural_cameras['rear']
        solve_inputs.append(ArmSolveInput(
            observation, arm_input.initial.node_times, arm_input.recording.imu, arm_input.initial.poses, rear.T_cam_imu, rear.model,
            tags.points, arm_input.initial.tag_indices, fusion, parameters,
            gravity_m_s2=arm_input.initial.gravity, initial_acc_bias=arm_input.initial.acc_bias,
            seed_velocities=arm_input.initial.velocities, initial_gyro_bias=arm_input.initial.gyro_bias,
            natural_cameras={'front': arm_input.natural_cameras['front']}, tag_holdout_mask=tags.holdout,
            tag_initialization_mask=tags.initialized, single_tag_factor_mask=tags.single_tag,
            has_recovered_inertial_seed='recovery_trigger' in arm_input.initial.inertial))
        camera_assets[arm_input.arm] = dict(asset_hashes=arm_input.recording.camera.asset_hashes)
        imu = arm_input.recording.imu
        imu_assets[arm_input.arm] = dict(sample_count=len(imu), time_start=float(imu[0, 0]), time_end=float(imu[-1, 0]))
        diagnostics[arm_input.arm] = dict(arm_input.initial.inertial, pnp_frame_rms_px=arm_input.initial.pnp_rms.tolist(),
            initialization=arm_input.initial.evidence, frontend=frontend_diagnostics,
            single_tag_factors=int(tags.single_tag.sum()),
            feature_tracks=len(natural_tracks), tag_frames=len(np.unique(tags.times)),
            base_tag_observations=len(arm_input.base.times), base_tag_mount_evidence=None,
            initialization_tag_frames=len(arm_input.initial.training_times),
            holdout_tag_frames=len(np.unique(tags.times[tags.holdout])),
            feature_tracks_by_camera={lens: len(tracks) for lens, tracks in tracks_by_camera.items()})
    return solve_inputs, camera_assets, imu_assets, diagnostics


def _share_gravity(solve_inputs: list[ArmSolveInput], inputs: VioTaskInput):
    """双手各自的初始化重力须方向一致；求解统一使用其平均方向、标称模长。"""
    gravity_vectors = np.array([arm_input.gravity_m_s2 for arm_input in solve_inputs])
    directions = gravity_vectors / np.linalg.norm(gravity_vectors, axis=1)[:, None]
    difference = float(np.degrees(np.arccos(np.clip(np.min(directions @ directions.T), -1, 1))))
    if difference > inputs.options.maximum_gravity_difference_deg:
        raise PosterVioQualityError(f'poster_vio 双手海报坐标重力方向不一致：{difference:.3f} deg')
    shared_gravity = np.mean(gravity_vectors, axis=0)
    shared_gravity *= inputs.fusion.gravity_m_s2 / np.linalg.norm(shared_gravity)
    return [replace(arm_input, gravity_m_s2=shared_gravity) for arm_input in solve_inputs], shared_gravity, difference
