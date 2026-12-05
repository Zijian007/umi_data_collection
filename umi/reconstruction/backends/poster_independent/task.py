"""逐手独立单目 ORB 重建 + 持续海报联合对齐后端。

算法主线（`execute_task()` → `solve_task()` 入口）：
1. 并行/逐手调用 `reconstruct_with_poster()`，向下经由 `local_orb.reconstruct` 驱动
   `estimation/fusion/{alignment,graph,solver,poster*}`：
   - ORB-SLAM3 单目分段建图与定位 → 线性尺度/重力对齐 → 分段 GTSAM 图融合 → 叠加环境海报角点联合求解（无连续段或失败时自动回退海报 + IMU 初值）。
2. 逐手将局部分段坐标系反变至共享任务海报坐标 `T_board_imu`，校验双手海报布局哈希一致与重力方向夹角不超限。
3. 写出 `reconstruction.json`（可选 `fallback.json`），返回标准 `BackendResult`。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from umi.config.parameter_models import PosterIndependentOptions, ReconstructionParameters
from umi.core.geometry import poster_plane_frame_transform, validate_transform
from umi.infra.execution import daemon_map
from umi.infra.files import write_json
from umi.reconstruction.backends import PosterIndependentQualityError
from umi.reconstruction.backend_result import BackendResult
from umi.reconstruction.backend_result import FusedTrajectory
from umi.reconstruction.local_orb import reconstruct as local_orb
from umi.store.coordinates import task_poster_frame

if TYPE_CHECKING:
    from umi.infra.terminal import Console
    from umi.perception.poster.detection import DetectionSnapshot
    from umi.reconstruction.prepare_recording import PreparedRecording


@dataclass(frozen=True)
class IndependentTaskInput:
    scene_name: str
    session_name: str
    requested_mode: str
    arms: tuple[str, ...]
    recordings: dict[str, PreparedRecording]
    videos: dict[str, Path]
    recording_hashes: dict[str, str]
    tag_layout: Path
    parameters: ReconstructionParameters
    options: PosterIndependentOptions
    directory: Path
    detection_cache: Path
    detections: dict[str, DetectionSnapshot | None]
    parallel: bool
    console: Console | None = None


def solve_task(inputs: IndependentTaskInput):
    prepared_recordings = inputs.recordings
    if set(prepared_recordings) != set(inputs.arms):
        raise ValueError('海报独立后端需要全部预期使用手的完整录像')

    def solve(arm):
        return arm, reconstruct_with_poster(inputs, arm, inputs.directory / arm / 'independent',
                                            poster_detection=inputs.detections.get(arm))

    if inputs.parallel and len(prepared_recordings) > 1:
        trajectories = dict(daemon_map(solve, tuple(prepared_recordings)))
    else:
        trajectories = dict(solve(arm) for arm in prepared_recordings)

    gravity_directions = []
    gravity_vectors = []
    from umi.perception.poster.layout import load
    board = load(inputs.tag_layout)
    expected_layout = board.record()
    for arm, result in trajectories.items():
        if result.evidence.get('scene_map_priors_used') is not False:
            raise ValueError('海报独立后端不允许场景地图先验')
        poster = result.evidence.get('environment_poster', {})
        if poster.get('status') != 'fused':
            raise PosterIndependentQualityError(f'{arm} 未完成海报融合，不能建立共同坐标')
        if poster.get('layout', {}).get('asset_hash') != expected_layout['asset_hash']:
            raise ValueError('左右手使用的海报布局不一致')
        gravity = np.asarray(result.evidence['independent']['gravity_output_m_s2'], dtype=float)
        if gravity.shape != (3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity) < 1.:
            raise ValueError('海报坐标中的重力无效')
        gravity_vectors.append(gravity)
        gravity_directions.append(gravity / np.linalg.norm(gravity))
    gravity_difference_deg = (float(np.degrees(np.arccos(np.clip(
        gravity_directions[0] @ gravity_directions[1], -1., 1.)))) if len(gravity_directions) == 2 else 0.)
    if gravity_difference_deg > inputs.options.maximum_gravity_difference_deg:
        raise PosterIndependentQualityError(f'双手海报锚定的重力方向不一致：{gravity_difference_deg:.2f} deg')

    T_output_board = poster_plane_frame_transform(
        board.sheet_size_m, gravity_in_board=np.mean(gravity_vectors, axis=0))
    coordinate_record = dict(
        name=inputs.scene_name, session=inputs.session_name, version=None,
        **task_poster_frame(inputs.recording_hashes, expected_layout['asset_hash'], T_output_board=T_output_board.tolist()),
        gravity_difference_deg=gravity_difference_deg,
    )
    for arm, result in trajectories.items():
        arm_gravity = np.asarray(result.evidence['independent']['gravity_output_m_s2'], dtype=float)
        poster = dict(result.evidence['environment_poster'], T_output_board=T_output_board.tolist())
        if 'T_output_local_world' in poster:
            poster['T_output_local_world'] = (
                T_output_board @ validate_transform(poster['T_output_local_world'])).tolist()
        independent = dict(
            result.evidence['independent'],
            gravity_board_m_s2=arm_gravity.tolist(),
            gravity_output_m_s2=(T_output_board[:3, :3] @ arm_gravity).tolist(),
        )
        trajectories[arm] = replace(
            result,
            T_reference_imu=T_output_board @ result.T_reference_imu,
            evidence=dict(
                result.evidence,
                reconstruction_backend='poster_independent',
                gravity_difference_deg=gravity_difference_deg,
                independent=independent,
                environment_poster=poster,
            ),
        )
    return trajectories, coordinate_record


def execute_task(inputs: IndependentTaskInput, *, fallback=None) -> BackendResult:
    run_dir = inputs.directory
    results, coordinate_record = solve_task(inputs)
    if fallback:
        coordinate_record['fallback'] = dict(fallback)
        write_json(run_dir / 'fallback.json', dict(fallback,
            selected_backend='poster_independent', scope='whole_task'))
    write_json(run_dir / 'reconstruction.json', dict(
        requested_mode=inputs.requested_mode, selected_backend='poster_independent',
        scene_map_priors_used=False, coordinate=coordinate_record,
        arms={arm: dict(poster_status=result.evidence['environment_poster']['status'],
                         maximum_position_support_gap_s=result.evidence.get('independent', {}).get(
                             'maximum_position_support_gap_s')) for arm, result in results.items()}))
    return BackendResult.from_recordings(results, inputs.recordings, coordinate_record)


def reconstruct_with_poster(inputs: IndependentTaskInput, arm: str, directory: Path,
                            *, poster_detection=None) -> FusedTrajectory:
    """Solve a single arm of the poster backend and return poses in the task poster frame."""
    options = inputs.options
    parameters = inputs.parameters
    try:
        result, quality = local_orb.reconstruct_prepared(inputs.videos[arm], inputs.recordings[arm], directory, parameters,
            poster_layout=inputs.tag_layout, poster_detection=poster_detection, detection_cache=inputs.detection_cache / arm,
            require_poster_support=True, correct_poster_clock=True, confirm_zupt_visually=True,
            tag_fusion_enabled=True, maximum_position_support_gap_s=options.maximum_position_support_gap_s,
            progress_console=inputs.console)
    except local_orb.LocalReconstructionFailed as error:
        if error.is_quality_rejected:
            raise PosterIndependentQualityError(str(error)) from error
        raise
    poster = result.evidence['environment_poster']
    T_board_world = np.linalg.inv(validate_transform(poster.get('T_world_board')))
    poster = dict(poster, pose_scope='task_poster', T_output_board=np.eye(4).tolist(),
                  T_output_local_world=T_board_world.tolist(),
                  maximum_observation_gap_s=quality['maximum_poster_observation_gap_s'])
    evidence = dict(result.evidence['independent'],
                    gravity_output_m_s2=(T_board_world[:3, :3] @ [0., 0., -parameters.fusion.gravity_m_s2]).tolist(),
                    maximum_position_support_gap_s=quality['maximum_position_support_gap_s'])
    return replace(result, T_reference_imu=T_board_world @ result.T_reference_imu,
                   evidence=dict(result.evidence, mode='poster_independent', independent=evidence,
                                 environment_poster=poster))
