"""Poster VIO 每手初始化、视觉观测与求解输入准备。"""

from __future__ import annotations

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
from umi.core.geometry import imu_from_camera
from umi.core.timing import video_to_imu_seconds
from umi.infra.execution import cancellation_scope, daemon_map
from umi.infra.files import write_json
from umi.perception.orb.slam import OrbUnavailable
from umi.perception.poster.geometry import camera_model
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
from umi.reconstruction.backends.poster_vio.inputs import assets
from umi.reconstruction.prepare_recording import PreparedRecording
from umi.store.task_results import task_poster_frame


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

    @property
    def options(self) -> PosterVioOptions:
        return self.parameters.backends.poster_vio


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
    front_map_selection: dict | None = None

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
        prepared_arms = _prepare_arms(inputs, arms, observations, board, parameters, owners_by_tag_id)
        jobs.start_deferred_front_videos()

        _report_stage(inputs, '组装视觉观测')
        tracked = _track_features(inputs, prepared_arms, tracking)
        _recover_partner_coverage(inputs, prepared_arms, tracked, observations, board, parameters, tracking,
                                  owners_by_tag_id)
        request, solve_inputs, diagnostics, shared_gravity = _assemble_solver_inputs(
            inputs, arms, prepared_arms, tracked, parameters, board, base_tag_specs)
        solve_inputs = jobs.attach_front_maps(solve_inputs)
        if jobs.front_map_selection is not None:
            request = replace(request, front_map_selection=jobs.front_map_selection)
        jobs.wait_for_front_videos()

    _report_stage(inputs, '冻结求解输入')
    assets.freeze_inputs(inputs, request, solve_inputs, board, diagnostics, shared_gravity)
    return request, solve_inputs, np.eye(4)


def _report_stage(inputs: VioTaskInput, message: str) -> None:
    inputs.console.write(f'VIO 阶段 · {message}', recording=inputs.name, step=(2, 3), visible=False)


def _prepare_arms(inputs, arms, observations, board, parameters, owners_by_tag_id):
    parallel_init = len(arms) > 1
    init_started = time.monotonic()
    inputs.console.write(
        '海报姿态初始化与 IMU 对齐' + ('（双手并行）' if parallel_init else ''),
        recording=inputs.name, step=(2, 3))

    def prepare_one_arm(pair):
        arm, (poster, base) = pair
        return _prepare_arm(inputs, arm, poster, board, parameters,
                            base_detections=base, owners_by_tag_id=owners_by_tag_id)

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
    request = PosterVioRequest(arms, board.asset_hash, tuple(item.observation for item in solve_inputs),
                               camera_assets, imu_assets,
                               coordinate, base_tag_specs=base_tag_specs, clock_offsets_s=clock_offsets)
    problem = request.problem()
    try:
        solve_inputs, mount_evidence = base_tag.fit_mounts(problem, solve_inputs,
            minimum_frames=inputs.options.base_tag.minimum_self_frames)
    except base_tag.BaseTagMountError as error:
        _record_mount_evidence(diagnostics, error.evidence)
        write_json(inputs.directory / 'poster_vio' / 'inputs_failure.json', dict(
            status='failed', stage='base_tag_mount', arm=error.arm, diagnostics=diagnostics,
            base_tag_specs=base_tag_specs, reason=error.reason))
        raise PosterVioQualityError(str(error)) from error.__cause__
    _record_mount_evidence(diagnostics, mount_evidence)
    solve_inputs = base_tag.expand_nodes(problem, solve_inputs)
    request = replace(request, observations=tuple(item.observation for item in solve_inputs))
    return request, solve_inputs, diagnostics, shared_gravity


def _record_mount_evidence(diagnostics, fits):
    for arm, evidence in fits.items():
        diagnostics[arm]['base_tag_mount_status'] = 'no_cross_camera_observations' if evidence is None else 'enabled'
        diagnostics[arm]['base_tag_self_evidence'] = evidence


class _PreparationJobs:
    """Manage the optional front videos and ORB maps around numerical preparation."""

    def __init__(self, inputs: VioTaskInput, arms: tuple[str, ...], stack: ExitStack):
        self.inputs, self.arms, self.stack = inputs, arms, stack
        self.cancel_event = threading.Event()
        self.front_map_enabled = inputs.options.front_map.enabled
        self.can_background = bool(inputs.parallel_arms) or (len(arms) == 1 and (os.cpu_count() or 1) >= 8)
        self.stride = inputs.fusion.node_stride
        self.front_map_started = None
        self.front_map_futures = {}
        self.front_video_futures = {}
        self.front_map_selection = None

    def start_front_maps(self):
        if not self.front_map_enabled or not self.can_background:
            return
        pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=len(self.arms)))
        self.front_map_started = time.monotonic()
        inputs = self.inputs
        inputs.console.write('工作镜头 ORB 地图定位与像素权重（后台并行）',
                             recording=inputs.name, step=(2, 3))
        self.front_map_futures = {
            arm: pool.submit(copy_context().run, _optional_front_map, assets.build_front_map, inputs.recordings[arm],
                             inputs.directory / 'poster_vio' / arm / 'front_map', self.stride,
                             cancel_event=self.cancel_event)
            for arm in self.arms}

    def start_deferred_front_videos(self):
        if self.front_video_futures or self.front_map_enabled or not self.can_background:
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

    def attach_front_maps(self, solve_inputs):
        if not self.front_map_enabled:
            return solve_inputs
        inputs = self.inputs
        recording = inputs.name
        started = time.monotonic()
        rejected_segments = []
        if self.front_map_started is not None:
            localizations = {arm: future.result() for arm, future in self.front_map_futures.items()}
            maps = {}
            for item in solve_inputs:
                localization = localizations[item.arm]
                if isinstance(localization, OrbUnavailable):
                    maps[item.arm] = localization
                else:
                    arm_rejections = []
                    maps[item.arm] = assets.align_front_map(
                        inputs.recordings[item.arm], item, localization, rejections=arm_rejections)
                    rejected_segments.extend(_format_rejected_segment(item.arm, row) for row in arm_rejections)
            message = (f'工作镜头地图准备完成（总耗时 {time.monotonic() - self.front_map_started:.1f}s，'
                       f'主线程等待 {time.monotonic() - started:.1f}s）')
        else:
            inputs.console.write('工作镜头 ORB 地图定位与像素权重', recording=recording, step=(2, 3))

            def prepare(item):
                arm_rejections = []
                aligned = _optional_front_map(
                    assets.prepare_front_map, inputs.recordings[item.arm], item,
                    inputs.directory / 'poster_vio' / item.arm / 'front_map', self.stride,
                    rejections=arm_rejections)
                return aligned, [_format_rejected_segment(item.arm, row) for row in arm_rejections]

            maps = {}
            for item in solve_inputs:
                maps[item.arm], arm_rejected = prepare(item)
                rejected_segments.extend(arm_rejected)
            message = f'工作镜头地图准备耗时 {time.monotonic() - started:.1f}s'

        failures = [dict(arm=arm, category=value.category, reason=str(value), return_code=value.return_code)
                    for arm, value in maps.items() if isinstance(value, OrbUnavailable)]
        if not failures and not any(maps.values()):
            failures = (rejected_segments if rejected_segments
                        else [dict(category='no_usable_map', reason='未发现可用的工作镜头地图段')])
        elif failures and rejected_segments:
            failures.extend(rejected_segments)
        if failures:
            retry_preparation = any(item.get('category') != 'inconsistent_map' for item in failures)
            self.front_map_selection = dict(
                selected='without_front_maps', preparation_failures=failures, retry_preparation=retry_preparation)
            write_json(inputs.directory / 'poster_vio' / 'front_map_selection.json', self.front_map_selection)
            inputs.console.write('工作镜头地图未通过前置检验，回到基础 VIO · '
                                 + '；'.join(item['reason'] for item in failures),
                                 recording=recording, step=(2, 3))
            return solve_inputs
        if rejected_segments:
            self.front_map_selection = dict(selected='with_front_maps', rejected_segments=rejected_segments)
            inputs.console.write(
                message + '（已过滤异常段：' + '；'.join(item['reason'] for item in rejected_segments) + '）',
                recording=recording, step=(2, 3))
        else:
            inputs.console.write(message, recording=recording, step=(2, 3))
        return tuple(replace(item, front_maps=maps[item.arm]) for item in solve_inputs)

    def wait_for_front_videos(self):
        for future in self.front_video_futures.values():
            future.result()


def _optional_front_map(prepare, *args, **kwargs):
    try:
        return prepare(*args, **kwargs)
    except OrbUnavailable as error:
        return error


def _format_rejected_segment(arm: str, record: dict) -> dict:
    scale_part = (f'，分段尺度比 {record["split_scale_ratio"]:.3f}'
                  if record.get('split_scale_ratio') is not None else '')
    reason = (f'{arm_label(arm)} 工作镜头地图 {record["map"]} 与初值不一致'
              f'（位置 RMS {record["position_rms_m"] * 1000:.1f}mm'
              f'，旋转 RMS {record["rotation_rms_deg"]:.2f}°{scale_part}）')
    return dict(arm=arm, category='inconsistent_map', reason=reason, **record)


@contextmanager
def preparation_jobs(inputs: VioTaskInput):
    with ExitStack() as stack:
        jobs = _PreparationJobs(inputs, inputs.arms, stack)
        try:
            jobs.start_front_maps()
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
                 base_detections, owners_by_tag_id: dict, coverage_gap=None) -> _PreparedArm:
    """一只手：选取海报观测 → 留出与鲁棒初值 → 惯性对齐 → 求解采样 → 节点种子 → 特征流。"""
    recording = inputs.recordings[arm]
    camera = recording.camera
    if not {'front', 'rear'} <= camera.measurements.keys():
        raise ValueError(f'{arm} poster_vio 缺少 front/rear 相机标定')
    if 'mask' not in camera.files:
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
    base = base_tag.observation_rows(
        base_detections, front_offset_ns, output_times, owners_by_tag_id,
        maximum_dt_s=inputs.options.keyframes.maximum_dt_s,
        minimum_self_frames=inputs.options.base_tag.minimum_self_frames, self_arm=arm)
    streams = _feature_streams(inputs.frame_step, recording, detections, initial.rear_feature_mask,
                               initial.rear_imu_times, output_times, initial.node_times, initial.poses,
                               natural_cameras, base, parameters)
    return _PreparedArm(arm, recording, streams, base, natural_cameras, initial)


def _feature_streams(frame_step, recording, detections, feature_selected, all_rear_times, output_times,
                     node_times, seed, natural_cameras, base: base_tag.BaseTagRows, parameters):
    """工作镜头与环境镜头各一路关键帧特征流；标签区域从自然特征中排除。"""
    frame_polygons = {}
    for sample, corners in zip(detections.sample_indices, detections.corners_px):
        if feature_selected[sample]:
            frame_polygons.setdefault(int(detections.source_frame_indices[sample]), []).append(corners)
    front_selection = select_keyframes(output_times, seed[np.searchsorted(node_times, np.round(output_times, 9))], parameters)
    rear_samples = np.flatnonzero(feature_selected)
    rear_nodes = np.searchsorted(node_times, np.round(all_rear_times[rear_samples], 9))
    rear_selection = select_keyframes(all_rear_times[rear_samples], seed[rear_nodes], parameters)
    rear_samples = rear_samples[rear_selection]
    front, rear = natural_cameras['front'], natural_cameras['rear']
    return (
        FeatureCameraInput('front', getattr(recording, 'source_frame_start', 0) + front_selection * frame_step,
            np.asarray(recording.video_times_s)[front_selection],
            np.searchsorted(node_times, np.round(output_times[front_selection], 9)),
            seed, front.T_cam_imu, front.model,
            excluded_polygons=base.frame_polygons),
        FeatureCameraInput('rear', detections.source_frame_indices[rear_samples],
            detections.video_times_s[rear_samples], rear_nodes[rear_selection],
            seed, rear.T_cam_imu, rear.model, excluded_polygons=frame_polygons),
    )


def _recover_partner_coverage(inputs, prepared_arms, tracked, observations, board, parameters, tracking,
                              owners_by_tag_id):
    """Retry an uncovered partner once, selecting on training observations alone."""
    if not any('recovery_trigger' in item.initial.inertial for item in prepared_arms):
        return
    maximum_gap = inputs.options.maximum_position_support_gap_s
    for index, (item, (tracks, _)) in enumerate(zip(prepared_arms, tracked)):
        if 'recovery_trigger' in item.initial.inertial:
            continue
        gap = _potential_support_gap(item, tracks)
        if gap <= maximum_gap:
            continue
        # Even perfect reprojections cannot fill this training gap. Try the
        # other seed once and retain it only if its training coverage suffices.
        inputs.console.write(f'{arm_label(item.arm)} 训练位置支持缺口至少 {gap:.3f}s，尝试备用惯性初值',
                             recording=inputs.name, step=(2, 3))
        attempt = dict(original_gap_s=gap)
        item.initial.inertial['partner_coverage_recovery'] = attempt
        try:
            poster, base = observations[index]
            candidate = _prepare_arm(inputs, item.arm, poster, board, parameters,
                base_detections=base, owners_by_tag_id=owners_by_tag_id, coverage_gap=gap)
            candidate_tracks = _track_features(inputs, [candidate], tracking)[0]
        except ValueError as error:
            attempt.update(accepted=False, reason=str(error))
            continue
        candidate_gap = _potential_support_gap(candidate, candidate_tracks[0])
        attempt.update(candidate_gap_s=candidate_gap,
                       accepted=candidate_gap <= maximum_gap)
        if attempt['accepted']:
            candidate.initial.inertial['partner_coverage_recovery'] = attempt
            prepared_arms[index], tracked[index] = candidate, candidate_tracks


def _potential_support_gap(item, tracks_by_camera):
    """Lower bound on the final support gap, counting every eligible training tag."""
    tags = item.initial.tags
    training = ~tags.holdout & (tags.initialized | tags.single_tag)
    events = [item.initial.node_times[[0, -1]], tags.times[training]]
    for tracks in tracks_by_camera.values():
        if tracks:
            nodes = np.concatenate([np.asarray(t['node_indices'])[natural_training(t)] for t in tracks])
            events.append(item.initial.node_times[natural_support_nodes(nodes)])
    return float(np.diff(np.unique(np.concatenate(events))).max())


def _track_features(inputs: VioTaskInput, prepared_arms: list[_PreparedArm], tracking) -> list:
    """各手自然特征跟踪（双手并行）；返回每手 (按镜头的轨迹, 前端诊断)。"""
    frontend = inputs.options.frontend

    def track_arm(item: _PreparedArm):
        frontend_diagnostics = {}
        tracks_by_camera = assets.track_cameras(
            inputs.videos[item.arm], item.streams, masks={'front': item.recording.camera.files['mask']},
            max_features=frontend.maximum_features,
            maximum_tracks=frontend.maximum_tracks,
            minimum_track_length=frontend.minimum_track_length,
            maximum_track_length=frontend.maximum_track_length,
            maximum_observations_per_track=frontend.maximum_observations_per_track,
            parameters=tracking, diagnostics=frontend_diagnostics)
        return tracks_by_camera, frontend_diagnostics

    tracking_started = time.monotonic()
    label = '自然特征跟踪' + ('（双手并行）' if len(prepared_arms) > 1 else '')
    inputs.console.write(label, recording=inputs.name, step=(2, 3))
    tracked = (daemon_map(track_arm, prepared_arms) if len(prepared_arms) > 1
               else [track_arm(prepared_arms[0])])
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
    for item, (tracks_by_camera, frontend_diagnostics) in zip(prepared_arms, tracked):
        tags = item.initial.tags
        natural_tracks = tuple(track for lens in ('front', 'rear') for track in tracks_by_camera[lens])
        observation = PosterVioObservation(
            item.arm, item.initial.node_times[item.initial.tag_indices], tags.ids, tags.pixels, natural_tracks,
            item.base.target_arms, item.base.times, item.base.ids, item.base.pixels)
        rear = item.natural_cameras['rear']
        solve_inputs.append(ArmSolveInput(
            observation, item.initial.node_times, item.recording.imu, item.initial.poses, rear.T_cam_imu, rear.model,
            tags.points, item.initial.tag_indices, fusion, parameters,
            gravity_m_s2=item.initial.gravity, initial_acc_bias=item.initial.acc_bias,
            seed_velocities=item.initial.velocities, initial_gyro_bias=item.initial.gyro_bias,
            natural_cameras={'front': item.natural_cameras['front']}, tag_holdout_mask=tags.holdout,
            tag_initialization_mask=tags.initialized, single_tag_factor_mask=tags.single_tag,
            recovered_inertial_seed='recovery_trigger' in item.initial.inertial))
        camera_assets[item.arm] = dict(asset_hashes=item.recording.camera.asset_hashes)
        imu = item.recording.imu
        imu_assets[item.arm] = dict(sample_count=len(imu), time_start=float(imu[0, 0]), time_end=float(imu[-1, 0]))
        diagnostics[item.arm] = dict(item.initial.inertial, pnp_frame_rms_px=item.initial.pnp_rms.tolist(),
            initialization=item.initial.evidence, frontend=frontend_diagnostics,
            single_tag_factors=int(tags.single_tag.sum()),
            feature_tracks=len(natural_tracks), tag_frames=len(np.unique(tags.times)),
            base_tag_observations=len(item.base.times), base_tag_self_evidence=None,
            initialization_tag_frames=len(item.initial.training_times),
            holdout_tag_frames=len(np.unique(tags.times[tags.holdout])),
            feature_tracks_by_camera={lens: len(tracks) for lens, tracks in tracks_by_camera.items()})
    return solve_inputs, camera_assets, imu_assets, diagnostics


def _share_gravity(solve_inputs: list[ArmSolveInput], inputs: VioTaskInput):
    """双手各自的初始化重力须方向一致；求解统一使用其平均方向、标称模长。"""
    gravity_vectors = np.array([item.gravity_m_s2 for item in solve_inputs])
    directions = gravity_vectors / np.linalg.norm(gravity_vectors, axis=1)[:, None]
    difference = float(np.degrees(np.arccos(np.clip(np.min(directions @ directions.T), -1, 1))))
    if difference > inputs.options.maximum_gravity_difference_deg:
        raise PosterVioQualityError(f'poster_vio 双手海报坐标重力方向不一致：{difference:.3f} deg')
    shared_gravity = np.mean(gravity_vectors, axis=0)
    shared_gravity *= inputs.fusion.gravity_m_s2 / np.linalg.norm(shared_gravity)
    return [replace(item, gravity_m_s2=shared_gravity) for item in solve_inputs], shared_gravity, difference
