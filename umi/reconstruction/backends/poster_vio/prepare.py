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
from umi.core.frame import MAX_FISHEYE_RADIUS_HALF_PX
from umi.core.geometry import imu_from_camera
from umi.core.timing import video_to_imu_seconds
from umi.infra.execution import cancellation_scope, daemon_map
from umi.infra.files import write_json
from umi.perception.poster.geometry import camera_model
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.backends.poster_vio import assets, recovery
from umi.reconstruction.backends.poster_vio.constraints import base_tag
from umi.reconstruction.backends.poster_vio.initialize import ArmSeed, seed_arm
from umi.reconstruction.backends.poster_vio.models import (
    ArmSolveInput,
    NaturalCamera,
    PosterVioObservation,
    PosterVioProblem,
)
from umi.reconstruction.backends.poster_vio.observations.selection import select_keyframes
from umi.reconstruction.backends.poster_vio.track import FeatureCameraInput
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

        def retry_arm(index: int, gap: float):
            poster, base = observations[index]
            candidate = _prepare_arm(
                inputs,
                prepared_arms[index].arm,
                poster,
                board,
                parameters,
                base_detections=base,
                owners_by_tag_id=owners_by_tag_id,
                base_tag_specs=base_tag_specs,
                coverage_gap=gap,
            )
            return candidate, _track_features(inputs, [candidate], tracking)[0]

        recovery.recover_partner_coverage(inputs, prepared_arms, tracked, retry_arm=retry_arm)
        pre_upgraded = recovery.upgrade_pre_solve_flow_gaps(inputs, prepared_arms, tracked, tracking)
        front_natural_selection = recovery.bridge_pre_solve_front_gaps(
            inputs, prepared_arms, tracked, tracking, upgraded_arms=pre_upgraded
        )
        request, solve_inputs, diagnostics, shared_gravity = _assemble_solver_inputs(
            inputs, arms, prepared_arms, tracked, parameters, board, base_tag_specs
        )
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
        recording=inputs.name,
        step=(2, 3),
    )

    def prepare_one_arm(pair):
        arm, (poster, base) = pair
        return _prepare_arm(
            inputs,
            arm,
            poster,
            board,
            parameters,
            base_detections=base,
            owners_by_tag_id=owners_by_tag_id,
            base_tag_specs=base_tag_specs,
        )

    arm_pairs = list(zip(arms, observations))
    prepared_arms = (
        list(daemon_map(prepare_one_arm, arm_pairs))
        if parallel_init
        else [prepare_one_arm(pair) for pair in arm_pairs]
    )
    inputs.console.write(
        f'海报姿态初始化与 IMU 对齐完成 · {time.monotonic() - init_started:.1f}s',
        recording=inputs.name,
        step=(2, 3),
    )
    return prepared_arms


def _assemble_solver_inputs(inputs, arms, prepared_arms, tracked, parameters, board, base_tag_specs):
    solve_inputs, camera_assets, imu_assets, diagnostics = _assemble(
        inputs, prepared_arms, tracked, parameters
    )
    solve_inputs, shared_gravity, difference = _share_gravity(solve_inputs, inputs)
    coordinate = dict(
        name=inputs.scene_name,
        session=inputs.session_name,
        version=None,
        **task_poster_frame(inputs.recording_hashes, board.asset_hash),
        gravity_difference_deg=difference,
    )
    # Native IMU -> common task clock. Remove the lens calibration offset before the video-clock shift.
    clock_offsets = assets.clock_offsets(inputs, arms)
    request = PosterVioRequest(
        arms,
        board.asset_hash,
        tuple(arm_input.observation for arm_input in solve_inputs),
        camera_assets,
        imu_assets,
        coordinate,
        base_tag_specs=base_tag_specs,
        clock_offsets_s=clock_offsets,
        base_tag_polygons={arm_input.arm: arm_input.base.frame_polygons for arm_input in prepared_arms},
    )
    problem = request.problem()
    try:
        solve_inputs, mount_evidence = base_tag.fit_mounts(problem, solve_inputs)
    except base_tag.BaseTagMountError as error:
        _record_mount_evidence(diagnostics, error.evidence)
        write_json(
            inputs.directory / 'poster_vio' / 'inputs_failure.json',
            dict(
                status='failed',
                stage='base_tag_mount',
                arm=error.arm,
                diagnostics=diagnostics,
                base_tag_specs=base_tag_specs,
                reason=error.reason,
            ),
        )
        raise PosterVioQualityError(str(error)) from error.__cause__
    _record_mount_evidence(diagnostics, mount_evidence)
    for arm, evidence in mount_evidence.items():
        if isinstance(evidence, dict) and evidence.get('status') == 'skipped':
            inputs.console.write(
                f'{arm} 无离线 base_tag 外参且在线拟合不足，跳过该手跨手约束（{evidence.get("reason", "")}）',
                recording=inputs.name,
                step=(2, 3),
            )
    request = replace(request, observations=tuple(arm_input.observation for arm_input in solve_inputs))
    solve_inputs = base_tag.expand_nodes(request.problem(), solve_inputs)
    request = replace(request, observations=tuple(arm_input.observation for arm_input in solve_inputs))
    return request, solve_inputs, diagnostics, shared_gravity


def _record_mount_evidence(diagnostics, fits):
    for arm, evidence in fits.items():
        if evidence is None:
            status = 'no_cross_camera_observations'
        elif evidence.get('status') == 'skipped':
            status = 'skipped'
        else:
            status = 'enabled'
        diagnostics[arm]['base_tag_mount_status'] = status
        diagnostics[arm]['base_tag_mount_evidence'] = evidence


class _PreparationJobs:
    """Render deferred front videos in the background during numerical preparation."""

    def __init__(self, inputs: VioTaskInput, arms: tuple[str, ...], stack: ExitStack):
        self.inputs, self.arms, self.stack = inputs, arms, stack
        self.cancel_event = threading.Event()
        self.can_background = bool(inputs.parallel_arms) or (os.cpu_count() or 1) >= 8
        self.front_video_futures = {}

    def start_deferred_front_videos(self):
        if self.front_video_futures or not self.can_background:
            return
        recordings = self.inputs.recordings
        deferred_arms = [
            arm
            for arm in self.arms
            if getattr(recordings[arm], 'render_lens', None) is not None
            and not any(v.lens == 'front' for v in getattr(recordings[arm], 'lens_videos', ()))
        ]
        if not deferred_arms:
            return
        pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=len(deferred_arms)))

        def prerender_front(arm):
            with cancellation_scope(self.cancel_event):
                return recordings[arm].lens_video('front')

        self.front_video_futures = {
            arm: pool.submit(copy_context().run, prerender_front, arm) for arm in deferred_arms
        }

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
    observations = [
        assets.stage_observations(root / arm, snapshot, caches.get(arm))
        for arm, snapshot in zip(arms, snapshots, strict=True)
    ]
    return observations, board, owners


def _prepare_arm(
    inputs: VioTaskInput,
    arm: str,
    detections,
    board,
    parameters: ReconstructionParameters,
    *,
    base_detections,
    owners_by_tag_id: dict,
    base_tag_specs: dict | None = None,
    coverage_gap=None,
) -> _PreparedArm:
    """一只手：选取海报观测 → 留出与鲁棒初值 → 惯性对齐 → 求解采样 → 节点种子 → 特征流。"""
    recording = inputs.recordings[arm]
    camera = recording.camera
    if not {'front', 'rear'} <= camera.measurements.keys():
        raise ValueError(f'{arm} poster_vio 缺少 front/rear 相机标定')
    if inputs.options.frontend.use_front_natural and 'mask' not in camera.files:
        raise ValueError(f'{arm} poster_vio front 自然特征缺少冻结遮手图')
    natural_cameras = {
        lens: NaturalCamera(
            np.linalg.inv(imu_from_camera(camera.measurements[lens])),
            camera_model(camera.measurements[lens]),
        )
        for lens in ('front', 'rear')
    }
    front_offset_ns = camera.measurements['front']['cam_time_offset_ns']
    output_times = video_to_imu_seconds(recording.video_times_s, front_offset_ns)
    initial = seed_arm(
        arm,
        detections,
        board,
        recording.imu,
        output_times,
        natural_cameras['rear'],
        parameters,
        inputs.fusion,
        rear_offset_ns=camera.measurements['rear']['cam_time_offset_ns'],
        keyframe_maximum_dt_s=inputs.options.keyframes.maximum_dt_s,
        solve_candidates=inputs.poster_pnp_candidates.get(arm),
        coverage_gap=coverage_gap,
    )
    det_cfg = parameters.poster.detection
    bt_cfg = parameters.base_tag
    tag_sizes_m = (
        {owner: float(spec['size_m']) for owner, spec in base_tag_specs.items()}
        if base_tag_specs
        else None
    )
    base = base_tag.observation_rows(
        base_detections,
        front_offset_ns,
        output_times,
        owners_by_tag_id,
        maximum_dt_s=inputs.options.keyframes.maximum_dt_s,
        cross_maximum_dt_s=bt_cfg.cross_maximum_dt_s,
        minimum_cross_frames=bt_cfg.minimum_cross_frames,
        observer_arm=arm,
        model=natural_cameras['front'].model,
        max_radius_px=MAX_FISHEYE_RADIUS_HALF_PX,
        minimum_side_px=det_cfg.minimum_side_px,
        tag_sizes_m=tag_sizes_m,
        maximum_single_tag_rms_px=bt_cfg.maximum_single_tag_rms_px,
        cross_maximum_grazing_deg=bt_cfg.cross_maximum_grazing_deg,
    )
    streams = _feature_streams(
        inputs,
        arm,
        inputs.frame_step,
        recording,
        detections,
        initial.rear_feature_mask,
        initial.rear_imu_times,
        output_times,
        initial.node_times,
        initial.poses,
        natural_cameras,
        base,
        parameters,
    )
    return _PreparedArm(arm, recording, streams, base, natural_cameras, initial)


def _feature_streams(
    inputs: VioTaskInput,
    arm: str,
    frame_step,
    recording,
    detections,
    feature_selected,
    all_rear_times,
    output_times,
    node_times,
    seed,
    natural_cameras,
    base: base_tag.BaseTagRows,
    parameters,
):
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
        'rear',
        detections.source_frame_indices[rear_samples],
        detections.video_times_s[rear_samples],
        rear_nodes[rear_selection],
        seed,
        rear.T_cam_imu,
        rear.model,
        excluded_polygons=frame_polygons,
    )
    if not parameters.poster_vio.frontend.use_front_natural:
        return (rear_stream,)
    front_stream = recovery.build_front_stream(
        inputs,
        arm,
        frame_step,
        recording,
        output_times,
        node_times,
        seed,
        front,
        base.frame_polygons,
        parameters,
        imu_windows=None,
    )
    if front_stream is None:
        return (rear_stream,)
    return (front_stream, rear_stream)


def _track_features(inputs: VioTaskInput, prepared_arms: list[_PreparedArm], tracking) -> list:
    """各手自然特征跟踪（双手并行）；返回每手 (按镜头的轨迹, 前端诊断)。"""
    frontend = inputs.options.frontend
    eff_backend, eff_max_features = recovery.effective_max_features(frontend)

    def track_arm(pair):
        index, arm_input = pair
        frontend_diagnostics = {}
        masks = (
            {'front': arm_input.recording.camera.files['mask']}
            if any(stream.camera == 'front' for stream in arm_input.streams)
            else None
        )
        raw_tracks = assets.track_cameras(
            inputs.videos[arm_input.arm],
            arm_input.streams,
            masks=masks,
            max_features=eff_max_features,
            maximum_tracks=frontend.maximum_tracks,
            minimum_track_length=frontend.minimum_track_length,
            maximum_track_length=frontend.maximum_track_length,
            maximum_observations_per_track=frontend.maximum_observations_per_track,
            parameters=tracking,
            diagnostics=frontend_diagnostics,
            device_index=recovery.arm_gpu_slot(arm_input.arm, index),
        )
        tracks_by_camera = {'front': (), 'rear': (), **raw_tracks}
        return tracks_by_camera, frontend_diagnostics

    tracking_started = time.monotonic()
    label = f'自然特征跟踪 · {eff_backend}' + ('（双手并行）' if len(prepared_arms) > 1 else '')
    inputs.console.write(label, recording=inputs.name, step=(2, 3))
    indexed_arms = list(enumerate(prepared_arms))
    tracked = (
        daemon_map(track_arm, indexed_arms) if len(prepared_arms) > 1 else [track_arm(indexed_arms[0])]
    )
    track_count = sum(sum(len(value) for value in result[0].values()) for result in tracked)
    inputs.console.write(
        f'保留特征轨迹 {track_count} 条 · {time.monotonic() - tracking_started:.1f}s',
        recording=inputs.name,
        step=(2, 3),
    )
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
            arm_input.arm,
            arm_input.initial.node_times[arm_input.initial.tag_indices],
            tags.ids,
            tags.pixels,
            natural_tracks,
            arm_input.base.target_arms,
            arm_input.base.times,
            arm_input.base.ids,
            arm_input.base.pixels,
        )
        rear = arm_input.natural_cameras['rear']
        solve_inputs.append(
            ArmSolveInput(
                observation,
                arm_input.initial.node_times,
                arm_input.recording.imu,
                arm_input.initial.poses,
                rear.T_cam_imu,
                rear.model,
                tags.points,
                arm_input.initial.tag_indices,
                fusion,
                parameters,
                gravity_m_s2=arm_input.initial.gravity,
                initial_acc_bias=arm_input.initial.acc_bias,
                seed_velocities=arm_input.initial.velocities,
                initial_gyro_bias=arm_input.initial.gyro_bias,
                natural_cameras={'front': arm_input.natural_cameras['front']},
                tag_holdout_mask=tags.holdout,
                tag_initialization_mask=tags.initialized,
                single_tag_factor_mask=tags.single_tag,
                has_recovered_inertial_seed='recovery_trigger' in arm_input.initial.inertial,
            )
        )
        camera_assets[arm_input.arm] = dict(asset_hashes=arm_input.recording.camera.asset_hashes)
        imu = arm_input.recording.imu
        imu_assets[arm_input.arm] = dict(
            sample_count=len(imu), time_start=float(imu[0, 0]), time_end=float(imu[-1, 0])
        )
        diagnostics[arm_input.arm] = dict(
            arm_input.initial.inertial,
            pnp_frame_rms_px=arm_input.initial.pnp_rms.tolist(),
            initialization=arm_input.initial.evidence,
            frontend=frontend_diagnostics,
            single_tag_factors=int(tags.single_tag.sum()),
            feature_tracks=len(natural_tracks),
            tag_frames=len(np.unique(tags.times)),
            base_tag_observations=len(arm_input.base.times),
            base_tag_mount_evidence=None,
            initialization_tag_frames=len(arm_input.initial.training_times),
            holdout_tag_frames=len(np.unique(tags.times[tags.holdout])),
            feature_tracks_by_camera={lens: len(tracks) for lens, tracks in tracks_by_camera.items()},
        )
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
