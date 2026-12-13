"""固定场景地图后端：手级重定位融合、单手局部回退与可选双手海报联合求解。

算法主线（`execute_task()` → `solve_arm()` → `finish_task()` 入口）：
1. 并行/逐手求解与部分结果保存（`execute_task()`）：按需使用 `daemon_map` 并行执行每手的 `solve_arm()`，
   无共享海报约束且单手失败时通过回调保留已完成手的部分结果。
2. 重定位与置入固定坐标（`localize_with_cache()`）：在共享 ORB 视觉地图版本上正向+反向补缺定位，
   再用建图阶段冻结的刚体缩放 `placement` 映射到唯一米制场景系 `scene`。
3. 固定场景系视觉惯性融合（`reconstruct_arm_in_scene()` → `fixed_map.fusion.fuse()`）：
   地图不再自由平移或重定尺度，仅联合 IMU 预积分与可选 ZUPT；单手且显式 `scene_map` 失败时可局部回退。
4. 可选叠加环境海报（`fixed_map/poster.py`）：`staged` / `joint` 方式估计 `T_scene_board`，
   并在 `finish_task()` 中（双手支持时联合细化 `refine_shared_poster_pose()`）把两手输出坐标统一变换至海报系。
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import types
from typing import TYPE_CHECKING

import numpy as np

from umi.config.parameter_models import (
    ReconstructionParameters,
    SceneMapOptions,
)
from umi.core.arms import arm_label
from umi.core.geometry import imu_from_camera, poster_plane_frame_transform, validate_transform
from umi.core.timing import video_to_imu_seconds
from umi.infra.execution import daemon_map
from umi.infra.files import write_json
from umi.perception.poster.layout import load as load_board
from umi.reconstruction import orb_mapping as slam
from umi.reconstruction.backend_result import BackendResult
from umi.reconstruction.backend_result import FusedTrajectory
from umi.reconstruction.backends.scene_map import localization as _localization
from umi.reconstruction.backends.scene_map.diagnostics import save_no_visual_slices, visual_gaps
from umi.reconstruction.estimation.fixed_map import base_tag_fusion, fusion
from umi.reconstruction.estimation.fixed_map.base_tag_fusion import FixedMapArmContext
from umi.reconstruction.prepare_recording import lock_measured_rear_rotation
from umi.reconstruction.estimation.fixed_map.fusion import SceneFusionQualityError
from umi.reconstruction.estimation.fixed_map.poster import FixedMapPosterInputs
from umi.reconstruction.local_orb import reconstruct as local_orb
from umi.store.coordinates import task_poster_frame

if TYPE_CHECKING:
    from umi.infra.terminal import Console
    from umi.perception.poster.detection import DetectionSnapshot
    from umi.reconstruction.prepare_recording import PreparedRecording
    from umi.store.cache import CacheAudit


__all__ = [
    'ArmReconstruction',
    'ArmSolveResult',
    'SceneFusionQualityError',
    'SceneMapInput',
    'execute_task',
    'finish_task',
    'localize_with_cache',
    'reconstruct_arm_in_scene',
    'reconstruct_local_fallback',
    'save_no_visual_slices',
    'solve_arm',
    'visual_gaps',
]


def localize_with_cache(inputs: SceneMapInput, arm, recording, lens, map_archive, map_index, map_manifest,
                        *, diagnostic_path=None):
    return _localization.localize_with_cache(
        inputs, arm, recording, lens, map_archive, map_index, map_manifest,
        diagnostic_path=diagnostic_path, localize_fn=slam.localize_with_recovery)


@dataclass(frozen=True)
class SceneMapInput:
    name: str
    scene_name: str
    session_name: str
    arms: tuple[str, ...]
    recordings: dict[str, PreparedRecording]
    videos: dict[str, Path]
    recording_hashes: dict[str, str]
    roles: dict[str, dict[str, str]]
    tag_layout: Path | None
    options: SceneMapOptions
    parameters: ReconstructionParameters
    directory: Path
    localization_cache: Path
    console: Console
    cache_audit: CacheAudit | None = None
    offsets_s: dict[str, float] = field(default_factory=dict)
    base_tag_enabled: bool = False
    frame_step: int = 2
    base_tag_cache: Path | None = None


@dataclass(frozen=True)
class ArmSolveResult:
    trajectory: FusedTrajectory
    coordinate_record: dict
    poster_inputs: FixedMapPosterInputs | None
    fixed_map_context: FixedMapArmContext | None = None


def execute_task(
    inputs: SceneMapInput,
    *,
    map_dir: Path,
    map_manifest: dict,
    allow_local_fallback: bool,
    prepare_detection: Callable[[str], DetectionSnapshot | None],
    parallel: bool = False,
    on_partial: Callable[[BackendResult, Exception], None] | None = None,
) -> BackendResult:
    """运行固定场景地图后端的完整任务求解（与 poster_vio / poster_independent 对称入口）。"""
    coordinate_record = dict(
        scope='shared_scene',
        name=inputs.scene_name,
        session=inputs.session_name,
        version=map_manifest['version'],
        frame_id=map_manifest['frame_id'],
    )
    arms = tuple(inputs.recordings)
    solved: dict[str, ArmSolveResult] = {}
    bg_pool: ThreadPoolExecutor | None = None
    bg_base_future = None

    if len(arms) > 1 and inputs.base_tag_enabled and inputs.tag_layout is None:
        specs = base_tag_fusion.base_tag_specifications(inputs.recordings, arms, enabled=True)
        if specs and all(arm in inputs.videos and Path(inputs.videos[arm]).is_file() for arm in arms):
            bg_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='scene-bt')
            bg_base_future = bg_pool.submit(
                base_tag_fusion.detect_scene_base_tags,
                videos=inputs.videos,
                arms=arms,
                base_tag_specs=specs,
                cache_root=inputs.base_tag_cache or (inputs.directory / 'base_tag_cache'),
                frame_step=inputs.frame_step,
                parameters=inputs.parameters,
                board_ids=(),
                console=inputs.console,
                recording_name=inputs.name,
                cache_audit=inputs.cache_audit,
            )

    def solve(arm: str) -> None:
        snapshot = prepare_detection(arm)
        solved[arm] = solve_arm(
            inputs,
            arm,
            map_dir=map_dir,
            map_manifest=map_manifest,
            coordinate_record=coordinate_record,
            allow_local_fallback=allow_local_fallback,
            snapshot=snapshot,
        )

    try:
        if parallel:
            inputs.console.write('左右手并行重建', recording=inputs.name, step=(2, 3))
            daemon_map(solve, arms)
        else:
            for arm in arms:
                solve(arm)
    except Exception as error:
        if bg_pool is not None:
            bg_pool.shutdown(wait=False, cancel_futures=True)
        # Either arm may finish before its peer fails in detection, localization or fusion.
        if solved and not inputs.options.poster.tag_fusion_enabled and on_partial is not None:
            trajectories = {arm: solved[arm].trajectory for arm in arms if arm in solved}
            partial = BackendResult.from_recordings(
                trajectories, inputs.recordings, coordinate_record, source_map=map_manifest
            )
            on_partial(partial, error)
        raise
    try:
        precomputed_bt = bg_base_future.result()[1] if bg_base_future is not None else None
    finally:
        if bg_pool is not None:
            bg_pool.shutdown(wait=True)
    return finish_task(inputs, solved, map_manifest, precomputed_base_detections=precomputed_bt)


def _share_poster(inputs: SceneMapInput) -> bool:
    return (len(inputs.recordings) > 1 and inputs.tag_layout is not None
            and inputs.options.poster.tag_fusion_enabled)


def solve_arm(inputs: SceneMapInput, arm: str, *, map_dir: Path, map_manifest: dict,
              coordinate_record: dict, allow_local_fallback: bool,
              snapshot: DetectionSnapshot | None) -> ArmSolveResult:
    console, run_dir = inputs.console, inputs.directory
    recording = inputs.recordings[arm]
    arm_coordinate_record = coordinate_record
    console.write(f'{arm_label(arm)} 已有场景地图定位 → 固定场景系融合', recording=inputs.name, step=(2, 3))
    poster_inputs = None
    fixed_map_context = None
    try:
        solved = reconstruct_arm_in_scene(
            inputs, arm, recording, map_dir, map_manifest, diagnostic_dir=run_dir / arm,
            defer_poster_fusion=_share_poster(inputs),
            poster_detection=snapshot)
        fusion_result, poster_inputs, fixed_map_context = (
            solved.trajectory, solved.poster_inputs, solved.fixed_map_context
        )
    except SceneFusionQualityError as shared_error:
        if not allow_local_fallback or len(inputs.arms) != 1 or len(inputs.recordings) != 1:
            raise
        console.write(f'{arm_label(arm)} {shared_error} · 自动回退到仅局部排障（不导出）',
                      recording=inputs.name, step=(2, 3), state='回退')
        write_json(run_dir / 'fallback.json',
                   dict(shared_failure=str(shared_error), shared_scene=coordinate_record))
        try:
            fusion_result = reconstruct_local_fallback(inputs, arm, recording, run_dir / arm / 'independent',
                                                       poster_detection=snapshot)
        except Exception as local_error:
            raise ValueError(
                f'共享场景失败：{shared_error}；独立回退失败：{local_error}'
            ) from local_error
        arm_coordinate_record = dict(
            name=inputs.scene_name,
            session=inputs.session_name,
            version=None,
            frame_id=f'local:{run_dir.name}:{arm}',
            scope='local',
            fallback=dict(
                shared_failure=str(shared_error),
                shared_frame_id=map_manifest['frame_id'],
            ),
        )

    return ArmSolveResult(fusion_result, arm_coordinate_record, poster_inputs, fixed_map_context)


def _augment_context_with_poster(
    ctx: FixedMapArmContext,
    poster_trajectory: FusedTrajectory,
) -> FixedMapArmContext:
    """Preserve environment-poster evidence and inject poster-supported gap poses into observations."""
    updated_obs = dict(ctx.observations)
    env_poster = poster_trajectory.evidence.get('environment_poster')
    if isinstance(env_poster, dict) and env_poster.get('status') == 'fused':
        support_video_times = np.asarray(env_poster.get('position_support_video_times_s', ()), dtype=float)
        if len(support_video_times):
            support_imu_times = support_video_times + ctx.front_offset_ns * 1e-9
            idx = np.searchsorted(ctx.times, support_imu_times)
            idx = np.clip(idx, 0, len(ctx.times) - 1)
            matched = idx[np.abs(ctx.times[idx] - support_imu_times) <= 1e-3]
            gap_nodes = np.unique(matched[~poster_trajectory.tracked[matched]])
            if len(gap_nodes) and 'rear' in ctx.T_cam_imu:
                from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations

                cam_key = 'rear_poster'
                rear_cam_imu = validate_transform(
                    env_poster.get('T_rear_camera_imu_optimized', ctx.T_cam_imu['rear'])
                )
                cam_poses = poster_trajectory.T_reference_imu[gap_nodes] @ np.linalg.inv(rear_cam_imu)
                updated_obs[cam_key] = VisualObservations(
                    ctx.times[gap_nodes], cam_poses, gap_nodes, 'scene'
                )
                ctx = replace(ctx, T_cam_imu={**ctx.T_cam_imu, cam_key: rear_cam_imu})
    return replace(ctx, baseline=poster_trajectory, observations=updated_obs)


def finish_task(
    inputs: SceneMapInput,
    solved_arms: dict[str, ArmSolveResult],
    map_manifest: dict,
    *,
    precomputed_base_detections: dict | None = None,
) -> BackendResult:
    arms = tuple(inputs.recordings)
    coordinate_record = solved_arms[arms[0]].coordinate_record
    trajectories = {arm: solved_arms[arm].trajectory for arm in arms}
    poster_active = bool(inputs.options.poster.tag_fusion_enabled and coordinate_record.get('scope') != 'local')
    T_output_board = None
    to_output = None

    if poster_active:
        if _share_poster(inputs):
            from umi.reconstruction.estimation.fixed_map import poster

            trajectories.update(poster.refine_shared_poster_pose(
                [solved_arms[arm].poster_inputs for arm in arms if solved_arms[arm].poster_inputs is not None]))

        posters = [result.evidence.get('environment_poster', {}) for result in trajectories.values()]
        fused = [p for p in posters if p.get('status') == 'fused']
        if not fused:
            raise SceneFusionQualityError('本次任务没有可用的海报位姿，无法发布海报坐标轨迹')
        board = validate_transform(fused[0]['T_scene_board'])
        layout_hash = fused[0]['layout']['asset_hash']
        for p in fused[1:]:
            if (p['layout']['asset_hash'] != layout_hash
                    or not np.allclose(validate_transform(p['T_scene_board']), board, rtol=0, atol=1e-8)):
                raise ValueError('双手海报位姿或布局不一致')
        if inputs.tag_layout is None:
            raise SceneFusionQualityError('启用环境海报坐标时需要提供海报布局文件')
        board_layout = load_board(inputs.tag_layout)
        to_board = np.linalg.inv(board)
        gravity_board = to_board[:3, :3] @ np.array([0., 0., -inputs.parameters.fusion.gravity_m_s2])
        T_output_board = poster_plane_frame_transform(
            board_layout.sheet_size_m, gravity_in_board=gravity_board)
        to_output = T_output_board @ to_board
        coordinate_record = dict(
            coordinate_record,
            **task_poster_frame(inputs.recording_hashes, layout_hash, T_output_board=T_output_board.tolist()),
            reconstruction_backend='scene_map',
            T_output_map=to_output.tolist(),
        )

    if (len(arms) > 1 and inputs.base_tag_enabled and coordinate_record.get('scope') != 'local'
            and all(solved_arms[arm].fixed_map_context is not None for arm in arms)):
        specs = base_tag_fusion.base_tag_specifications(inputs.recordings, arms, enabled=True)
        if specs:
            board_ids = load_board(inputs.tag_layout).ids if inputs.tag_layout is not None else ()
            if precomputed_base_detections is not None:
                raw_base_detections = precomputed_base_detections
            else:
                _, raw_base_detections = base_tag_fusion.detect_scene_base_tags(
                    videos=inputs.videos,
                    arms=arms,
                    base_tag_specs=specs,
                    cache_root=inputs.base_tag_cache or (inputs.directory / 'base_tag_cache'),
                    frame_step=inputs.frame_step,
                    parameters=inputs.parameters,
                    board_ids=board_ids,
                    console=inputs.console,
                    recording_name=inputs.name,
                    cache_audit=inputs.cache_audit,
                )
            contexts = {
                arm: _augment_context_with_poster(solved_arms[arm].fixed_map_context, trajectories[arm])
                for arm in arms
            }
            trajectories = base_tag_fusion.fuse_bimanual_with_base_tags(
                contexts,
                raw_detections=raw_base_detections,
                base_tag_specs=specs,
                offsets_s=inputs.offsets_s,
                parameters=inputs.parameters,
            )

    if poster_active and to_output is not None and T_output_board is not None:
        rotated = {}
        for arm, result in trajectories.items():
            evidence = dict(result.evidence)
            if isinstance(evidence.get('environment_poster'), dict):
                evidence['environment_poster'] = dict(
                    evidence['environment_poster'], T_output_board=T_output_board.tolist())
            rotated[arm] = replace(result, T_reference_imu=to_output @ result.T_reference_imu, evidence=evidence)
        trajectories = rotated
    return BackendResult.from_recordings(trajectories, inputs.recordings, coordinate_record, source_map=map_manifest)


def reconstruct_local_fallback(inputs: SceneMapInput, arm: str, recording: PreparedRecording, directory: Path,
                               *, poster_detection=None) -> FusedTrajectory:
    if len(inputs.arms) != 1 or set(inputs.videos) != {arm}:
        raise ValueError('独立回退只支持完整单手任务')
    tag_policy = inputs.options.poster
    if tag_policy.tag_fusion_enabled and tag_policy.tag_fusion_method != 'staged':
        raise ValueError('独立回退暂不支持 joint 环境标签方法；请先修复共享场景融合或改用 staged')
    result, _ = local_orb.reconstruct_prepared(inputs.videos[arm], recording, directory, inputs.parameters,
        poster_layout=inputs.tag_layout, poster_detection=poster_detection,
        tag_fusion_enabled=tag_policy.tag_fusion_enabled,
        maximum_position_support_gap_s=inputs.options.localization.maximum_visual_gap_s,
        progress_console=inputs.console)
    return result


def _frame_provenance(inputs: SceneMapInput, arm: str, observations: dict, imu_times, map_manifest: dict) -> list[dict]:
    """每个融合节点的视觉来源；多镜头按 localization_lenses 顺序取主来源，无视觉先验标为 imu。"""
    sampled_indices = {
        lens: set(fusion.sample_observations(observed, imu_times,
                                             inputs.options.mapping_alignment.maximum_gap_s).indices.tolist())
        for lens, observed in observations.items()
    }
    provenance = []
    for frame_index in range(len(imu_times)):
        lenses = [lens for lens in inputs.roles[arm] if frame_index in sampled_indices[lens]]
        primary = lenses[0] if lenses else None
        item = dict(frame=frame_index,
                    constraint='full' if primary is not None else 'imu',
                    visual_lens=primary,
                    visual_lenses=lenses,
                    map_role=None, map_index=None, map_epoch=None,
                    map_version=map_manifest.get('version'),
                    map_frame_id=map_manifest.get('frame_id'))
        if primary is not None:
            role = inputs.roles[arm][primary]
            item.update(map_role=role, map_index=map_manifest['maps'][role].get('index'),
                        map_epoch=map_manifest.get('map_epoch'))
        provenance.append(item)
    return provenance


@dataclass(frozen=True)
class ArmReconstruction:
    trajectory: FusedTrajectory
    # 仅 defer_poster_fusion=True 且本手可做海报融合时提供，由调用方联合求解后替换 trajectory。
    poster_inputs: FixedMapPosterInputs | None = None
    fixed_map_context: FixedMapArmContext | None = None


def reconstruct_arm_in_scene(inputs: SceneMapInput, arm: str, recording: PreparedRecording,
                             map_dir: Path, map_manifest: dict,
                             *, diagnostic_dir: Path | None = None,
                             defer_poster_fusion: bool = False, poster_detection=None) -> ArmReconstruction:
    """在已固定的场景系内求单手 T_reference_imu；不重新建图或重置原点。

    每个镜头先定位于自己的视觉地图，再用建图时冻结的尺度和刚体变换
    转为 T_scene_cam。融合使用相机–IMU 外参得到 T_reference_imu。
    此处只加本机 cam_time_offset；跨设备偏移仅在写输出时使用。
    defer_poster_fusion=True（双手共享海报）时不在此处融合海报：返回基线和
    PosterInputs，由调用方联合求解。
    """
    camera = recording.camera
    parameters = lock_measured_rear_rotation(inputs.parameters, camera)
    lenses = tuple(inputs.roles[arm])
    observations = {}

    def _localize_one(lens: str):
        item = map_manifest['maps'][inputs.roles[arm][lens]]
        visual = localize_with_cache(
            inputs, arm, recording, lens, map_dir / item['archive'], item['index'], map_manifest,
            diagnostic_path=diagnostic_dir / f'localization_{lens}.json' if diagnostic_dir else None,
        )
        return lens, visual.placed(item['placement'], reference_frame='scene')

    if (len(lenses) > 1
            and isinstance(localize_with_cache, types.FunctionType)
            and (os.cpu_count() or 1) >= 4):
        if getattr(recording, 'render_lens', None) is not None and callable(getattr(recording, 'lens_video', None)):
            for lens in lenses:
                recording.lens_video(lens)
        with ThreadPoolExecutor(max_workers=len(lenses), thread_name_prefix=f'loc-{arm}') as loc_pool:
            jobs = [loc_pool.submit(copy_context().run, _localize_one, lens) for lens in lenses]
            for job in jobs:
                lens, placed_obs = job.result()
                observations[lens] = placed_obs
    else:
        for lens in lenses:
            _, observations[lens] = _localize_one(lens)
    T_cam_imu = {lens: np.linalg.inv(imu_from_camera(measured)) for lens, measured in camera.measurements.items()}
    imu_times = video_to_imu_seconds(recording.video_times_s, camera.measurements['front']['cam_time_offset_ns'])
    try:
        baseline = fusion.fuse(imu_times, recording.imu, observations, T_cam_imu,
                               parameters.fusion, parameters.zupt, parameters)
        baseline = replace(baseline, evidence=dict(baseline.evidence, frame_provenance=_frame_provenance(
            inputs, arm, observations, imu_times, map_manifest)))
        front_measured = camera.measurements.get('front')
        fixed_ctx = (
            FixedMapArmContext(
                arm=arm,
                baseline=baseline,
                times=imu_times,
                imu=recording.imu,
                observations=observations,
                T_cam_imu=T_cam_imu,
                front_measured=front_measured,
                front_offset_ns=int(front_measured['cam_time_offset_ns']),
            )
            if front_measured is not None
            else None
        )
        if inputs.tag_layout is None:
            return ArmReconstruction(baseline, fixed_map_context=fixed_ctx)
        from umi.reconstruction.estimation.fixed_map import poster
        if poster_detection is None:
            raise ValueError('场景地图后端缺少已准备的海报观测')
        board = poster_detection.layout
        if diagnostic_dir is not None:
            write_json(diagnostic_dir / 'poster_detection.json', poster_detection.report)
        if 'rear' not in camera.measurements:
            if inputs.options.poster.tag_fusion_enabled:
                raise poster.PosterGeometryError('环境海报融合需要 rear 标定')
            return ArmReconstruction(replace(baseline, evidence=dict(baseline.evidence,
                environment_poster=dict(status='missing_rear_calibration', enabled=False,
                                        layout=board.record(), actual_error='not_measured'))),
                fixed_map_context=fixed_ctx)
        posterior = FixedMapPosterInputs(arm, baseline, imu_times, recording.imu, observations, T_cam_imu,
                              parameters.fusion, parameters.zupt,
                              parameters, poster_detection.observations, board,
                              camera.measurements['rear'],
                              front_time_offset_ns=camera.measurements['front']['cam_time_offset_ns'])
        if defer_poster_fusion:
            return ArmReconstruction(baseline, posterior, fixed_map_context=fixed_ctx)
        fused_poster = poster.fuse_poster(posterior)
        if fixed_ctx is not None:
            fixed_ctx = replace(fixed_ctx, baseline=fused_poster)
        return ArmReconstruction(fused_poster, fixed_map_context=fixed_ctx)
    except Exception:
        if diagnostic_dir is not None:
            try:
                indices = sorted({int(index) for visual in observations.values() for index in visual.indices})
                clips = save_no_visual_slices(
                    recording.lens_video('front').path,
                    recording.video_times_s,
                    indices,
                    diagnostic_dir / 'no_visual',
                    minimum_gap_s=inputs.options.mapping_alignment.maximum_gap_s,
                    context_s=0.5,
                )
                if clips:
                    write_json(diagnostic_dir / 'no_visual.json', dict(status='saved', clips=clips))
            except Exception as diagnostic_error:
                write_json(diagnostic_dir / 'no_visual.json', dict(status='failed', reason=str(diagnostic_error)))
        raise
