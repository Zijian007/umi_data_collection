"""Poster VIO 任务执行、回放与发布。"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, replace

import numpy as np

from umi.core.arms import arm_label
from umi.core.geometry import imu_from_camera, poster_plane_frame_transform
from umi.core.timing import video_to_imu_seconds
from umi.infra.execution import daemon_map
from umi.infra.files import write_json
from umi.perception.poster.geometry import camera_model
from umi.perception.poster.layout import load as load_board
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.backends.poster_vio.constraints import base_tag
from umi.reconstruction.backends.poster_vio.initialize import PosterInitializationQualityError
from umi.reconstruction.backends.poster_vio.models import (
    ArmSolveInput,
    PosterSolveQualityError,
    PosterVioPolicy,
    PosterVioProblem,
    assess_observations,
    natural_camera,
    validate_problem,
)
from umi.reconstruction.backends.poster_vio.solve import solve_joint_poster_imu
from umi.reconstruction.backends.poster_vio import assets
from umi.reconstruction.backends.poster_vio.prepare import (
    PosterVioRequest,
    VioTaskInput,
    prepare_task_inputs,
)
from umi.reconstruction.backends.poster_vio.recovery import (
    augment_front_bridge,
    upgrade_flow_backend_on_rejection,
)
from umi.reconstruction.estimation.constraint_quality import longest_gap, maximum_support_gap
from umi.reconstruction.backend_result import BackendResult
from umi.reconstruction.backend_result import FusedTrajectory
from umi.store.coordinates import task_poster_frame


def execute_task(inputs: VioTaskInput, *, fallback=None, jobs=None) -> BackendResult:
    """Prepare numerical inputs from the task recordings and solve."""
    try:
        request, arms, board_seed = prepare_task_inputs(inputs, jobs=jobs)
    except PosterInitializationQualityError as error:
        raise PosterVioQualityError(f'poster_vio 前端准备质量不足：{error}') from error
    attempt_failures: list[dict] = []
    try:
        return _solve_task(inputs, request, arms, board_seed, fallback=fallback)
    except PosterVioQualityError as initial_error:
        attempt_failures.append(dict(
            stage='initial',
            error=str(initial_error),
            rejection_quality=getattr(initial_error, 'rejection_quality', None),
        ))
        active_error: PosterVioQualityError = initial_error

    upgraded = upgrade_flow_backend_on_rejection(
        inputs,
        request,
        arms,
        initial_error=str(active_error),
        rejection_quality=getattr(active_error, 'rejection_quality', None),
    )
    if upgraded is not None:
        request, arms = upgraded
        try:
            return _solve_task(inputs, request, arms, board_seed, fallback=fallback)
        except PosterVioQualityError as upgraded_error:
            attempt_failures.append(dict(
                stage='flow_upgrade',
                error=str(upgraded_error),
                rejection_quality=getattr(upgraded_error, 'rejection_quality', None),
            ))
            upgraded_error.__cause__ = active_error
            active_error = upgraded_error

    bridged = augment_front_bridge(
        inputs,
        request,
        arms,
        initial_error=str(active_error),
        rejection_quality=getattr(active_error, 'rejection_quality', None),
    )
    if bridged is not None:
        request, arms = bridged
        try:
            return _solve_task(inputs, request, arms, board_seed, fallback=fallback)
        except PosterVioQualityError as second_error:
            attempt_failures.append(dict(
                stage='front_bridge',
                error=str(second_error),
                rejection_quality=getattr(second_error, 'rejection_quality', None),
            ))
            if request.front_natural_selection is not None:
                failed_sel = dict(request.front_natural_selection, selected=None,
                                  fallback_rejected_reason=str(second_error))
                write_json(inputs.directory / 'poster_vio' / 'front_natural_selection.json', failed_sel)
            second_error.__cause__ = active_error
            active_error = second_error

    active_error.attempt_failures = list(attempt_failures)
    raise active_error


def replay_task(inputs: VioTaskInput, *, request: PosterVioRequest, arms: tuple[ArmSolveInput, ...],
                board_seed: np.ndarray) -> BackendResult:
    """Replay against the already prepared recordings and their frozen time grids."""
    if request is None or arms is None or board_seed is None:
        raise ValueError('poster_vio 冻结请求、数值输入和海报初值必须一起提供')
    return _solve_task(inputs, request, _replay_arms(request.problem(), arms), board_seed, fallback=None)


def _replay_arms(problem: PosterVioProblem, arms: tuple[ArmSolveInput, ...]) -> tuple[ArmSolveInput, ...]:
    """Join separately supplied frozen observations and numeric states at the replay boundary."""
    validate_problem(problem)
    if tuple(arm_input.arm for arm_input in arms) != problem.arms:
        raise ValueError('poster_vio 数值输入顺序必须与 request.arms 一致')
    observations = {observation.arm: observation for observation in problem.observations}
    aligned = []
    for arm_input in arms:
        observation = observations[arm_input.arm]
        if arm_input.observation is not observation:
            if not np.array_equal(arm_input.pixels, observation.tag_corners_px):
                raise ValueError('poster_vio 冻结请求与数值标签观测不一致')
            observation = replace(observation, natural_tracks=arm_input.natural_tracks or observation.natural_tracks)
            arm_input = replace(arm_input, observation=observation)
        aligned.append(arm_input)
    return base_tag.expand_nodes(problem, aligned)


def _solve_task(inputs: VioTaskInput, request, arms, board_seed, *, fallback) -> BackendResult:
    """校验冻结请求，求解并交付已验收的轨迹。"""
    request.validate_assets()
    if (set(request.arms) != set(inputs.arms) or set(inputs.recordings) != set(request.arms)
            or tuple(arm_input.arm for arm_input in arms) != request.arms):
        raise ValueError('poster_vio 数值输入必须覆盖任务的全部预期使用手')
    board = _validate_frozen_request(inputs, request, arms)

    policy = PosterVioPolicy(inputs.options.minimum_training_observation_times,
                             inputs.options.maximum_observation_gap_s,
                             inputs.options.minimum_time_span_s)
    problem = PosterVioProblem.from_arms(arms, base_tag_specs=request.base_tag_specs,
                                         clock_offsets_s=request.clock_offsets_s)
    quality = assess_observations(problem, policy)
    if quality.status != 'ready':
        raise PosterVioQualityError(f'poster_vio 海报观测质量不足：{quality.status}')
    directory = inputs.directory / 'poster_vio'
    solved, results, T_output_board = _validated_solution(
        inputs, request, problem, arms, board_seed, directory / 'quality.json',
        sheet_size_m=board.sheet_size_m)
    coordinate = dict(
        request.coordinate_record,
        **task_poster_frame(inputs.recording_hashes, request.board_asset_hash, T_output_board=T_output_board.tolist()),
        reconstruction_backend='poster_vio',
        quality=asdict(solved.quality),
    )
    if fallback:
        coordinate['fallback'] = dict(fallback)
    if request.front_natural_selection is not None:
        coordinate['front_natural_selection'] = request.front_natural_selection
        write_json(directory / 'front_natural_selection.json', request.front_natural_selection)
    # Validate both arms before writing either arm into the isolated run directory.
    write_json(inputs.directory / 'reconstruction.json', dict(
        requested_mode=inputs.requested_mode, selected_backend='poster_vio',
        scene_map_priors_used=False, coordinate=coordinate, observation_policy=asdict(policy)))
    return BackendResult.from_recordings(results, inputs.recordings, coordinate)


def _holdout_validation_summary(arm_records: dict[str, dict]) -> dict:
    enabled_arms = []
    active_arms = []
    insufficient_arms = []
    for arm, record in arm_records.items():
        holdout = (record or {}).get('holdout') or {}
        if holdout.get('enabled'):
            enabled_arms.append(arm)
            if holdout.get('active'):
                active_arms.append(arm)
            elif holdout.get('status') == 'insufficient_evidence':
                insufficient_arms.append(arm)
    return dict(
        enabled_arms=enabled_arms,
        active_arms=active_arms,
        insufficient_arms=insufficient_arms,
        active_rate=(float(len(active_arms) / len(enabled_arms)) if enabled_arms else None),
    )


def _validated_solution(inputs, request, problem, arms, board_seed, quality_path, *, sheet_size_m):
    solved = _run_solver(inputs, problem, arms, board_seed)
    graph_status = solved.quality.status
    quality_record = dict(
        graph_status=graph_status,
        acceptance_status='rejected' if graph_status != 'solved' else 'pending',
        holdout_validation=_holdout_validation_summary(solved.arm_evidence),
        quality=dict(
            asdict(solved.quality),
            graph_status=graph_status,
            acceptance_status='rejected' if graph_status != 'solved' else 'pending',
        ),
        arms=solved.arm_evidence,
        scene_map_priors_used=False, actual_error='not_measured')
    write_json(quality_path, quality_record)
    if graph_status != 'solved':
        detail = _quality_rejection_detail(solved)
        raise PosterVioQualityError(f'poster_vio 联合图质量拒绝：{detail}', rejection_quality=quality_record)
    gravity_board = np.mean(
        [np.asarray(solved.arm_evidence[arm_input.arm]['gravity_output_m_s2'], dtype=float) for arm_input in arms],
        axis=0,
    )
    T_output_board = poster_plane_frame_transform(sheet_size_m, gravity_in_board=gravity_board)
    cross_support = _cross_position_support(arms, solved.arm_evidence)
    results = {}
    arm_records = {}
    rejection_messages = []
    for arm_input in arms:
        trajectory, arm_record, rejection = _evaluate_arm_trajectory(
            inputs, arm_input, solved, request, T_output_board, cross_support[arm_input.arm])
        arm_records[arm_input.arm] = arm_record
        if rejection is not None:
            rejection_messages.append(rejection)
        else:
            results[arm_input.arm] = trajectory
    if rejection_messages:
        rejected_record = dict(
            graph_status=graph_status,
            acceptance_status='rejected',
            holdout_validation=_holdout_validation_summary(arm_records),
            quality=dict(
                asdict(solved.quality),
                status='rejected',
                graph_status=graph_status,
                acceptance_status='rejected',
            ),
            arms=arm_records,
            scene_map_priors_used=False,
            actual_error='not_measured',
        )
        write_json(quality_path, rejected_record)
        raise PosterVioQualityError('；'.join(rejection_messages), rejection_quality=rejected_record)
    write_json(quality_path, dict(
        graph_status=graph_status,
        acceptance_status='accepted',
        holdout_validation=_holdout_validation_summary(arm_records),
        quality=dict(
            asdict(solved.quality),
            graph_status=graph_status,
            acceptance_status='accepted',
        ),
        arms=arm_records,
        scene_map_priors_used=False, actual_error='not_measured'))
    if solved.viz_landmarks:
        write_json(quality_path.parent / 'landmarks.json', dict(
            kind='umi_poster_vio_landmarks',
            schema_version=1,
            arms=solved.viz_landmarks,
        ))
    return solved, results, T_output_board


def _validate_frozen_request(inputs: VioTaskInput, request, arms):
    """冻结请求必须与本任务的布局、相机、IMU、基座标签和时钟完全一致（重放时尤其重要）。"""
    board = load_board(inputs.tag_layout)
    if request.board_asset_hash != board.asset_hash:
        raise ValueError('poster_vio 冻结请求的海报布局身份不匹配')
    expected_specs = assets.specifications(inputs, request.arms)
    expected_offsets = assets.clock_offsets(inputs, request.arms) if request.base_tag_specs else {}
    for arm_input in arms:
        observation = arm_input.observation
        recording = inputs.recordings[arm_input.arm]
        if (request.camera_assets[arm_input.arm].get('asset_hashes') != recording.camera.asset_hashes
                or not np.array_equal(arm_input.imu, recording.imu)):
            raise ValueError('poster_vio 冻结请求的相机或 IMU 与任务输入不一致')
        try:
            points = np.array([board.corners_m[int(tag)] for tag in observation.tag_ids])
        except KeyError as error:
            raise ValueError('poster_vio 标签 ID 不在冻结布局中') from error
        if not np.array_equal(arm_input.board_points_m, points):
            raise ValueError('poster_vio 数值角点与冻结布局或 ID 不一致')
        rear_measured = recording.camera.measurements['rear']
        expected_rear_model = camera_model(rear_measured)
        if (not np.allclose(arm_input.T_cam_imu, np.linalg.inv(imu_from_camera(rear_measured)), rtol=0, atol=1e-10)
                or arm_input.camera_model != expected_rear_model):
            raise ValueError('poster_vio rear 海报标定与冻结任务资产不一致')
        used_cameras = {track.get('camera', 'rear') for track in observation.natural_tracks}
        if len(observation.base_tag_times_s):
            used_cameras.add('front')
        if 'rear' in (arm_input.natural_cameras or {}):
            used_cameras.add('rear')
        if request.base_tag_specs.get(arm_input.arm) != expected_specs.get(arm_input.arm):
            raise ValueError('poster_vio base tag 配置与冻结任务资产不一致')
        if expected_offsets and not np.isclose(request.clock_offsets_s.get(arm_input.arm, np.nan),
                                               expected_offsets[arm_input.arm], rtol=0, atol=1e-9):
            raise ValueError('poster_vio base tag 时钟与冻结任务同步不一致')
        for lens in sorted(used_cameras):
            calibration = natural_camera(arm_input, lens)
            measured = recording.camera.measurements[lens]
            expected_model = camera_model(measured)
            if (not np.allclose(calibration.T_cam_imu, np.linalg.inv(imu_from_camera(measured)), rtol=0, atol=1e-10)
                    or calibration.model != expected_model):
                raise ValueError(f'poster_vio {lens} 自然特征标定与冻结任务资产不一致')
    return board


def _run_solver(inputs: VioTaskInput, problem: PosterVioProblem, arms, board_seed):
    try:
        started = time.monotonic()
        inputs.console.write('联合优化', recording=inputs.name, step=(2, 3))

        def solve(_):
            return solve_joint_poster_imu(
                problem, arms, np.asarray(board_seed, dtype=float),
                progress=lambda event, **details: inputs.console.write(
                    _solver_message(event, details), recording=inputs.name, step=(2, 3),
                    visible=event not in ('iteration', 'solve', 'recover', 'validate', 'graph_size', 'round_started')))

        # GTSAM may stay in native code for a long LM iteration and cannot
        # observe Python's SIGINT handler.  Keep the worker daemonized so the
        # outer run boundary can record an interrupted attempt immediately.
        solved = daemon_map(solve, (None,))[0]
        inputs.console.write(f'联合优化完成 · {time.monotonic() - started:.1f}s',
                             recording=inputs.name, step=(2, 3))
    except PosterSolveQualityError as error:
        raise PosterVioQualityError(f'poster_vio 联合求解质量不足：{error}') from error
    return solved


_SOLVER_MESSAGES = {
    'solve': 'VIO 阶段 · 联合求解',
    'recover': 'VIO 阶段 · 恢复全帧轨迹',
    'validate': 'VIO 阶段 · 最终验收',
    'iteration': 'LM 迭代 {iteration} · 误差 {error_before:.3e} → {error_after:.3e} · {elapsed_s:.1f}s',
    'round_started': '联合优化第 {round_number}/{total} 轮 · {stage}（最大迭代 {maximum_iterations}）',
    'round_finished': '联合优化第 {round_number} 轮 · 迭代 {iterations} 次 · 残差 {rms_px:.3f}px · {elapsed_s:.1f}s',
    'round_extended': '仅剩一条自然特征轨迹需剔除，追加一轮联合优化',
    'natural_pruned': '{arm}/{camera} 自然点：剔除 {count} 个无效训练投影后重求解',
}


def _solver_message(event, details):
    if event == 'graph_size':
        return '联合图规模 · ' + '；'.join(
            f'{arm_label(arm)} 节点={nodes}，标签观测={tags}，自然轨迹={tracks}'
            for arm, (nodes, tags, tracks) in details['arms'].items())
    if event == 'round_started':
        details = dict(details, stage={'precull': '首轮预优化', 'full': '完整优化'}[details['stage']])
    return _SOLVER_MESSAGES[event].format(**details)


def _fmt_float(value, *, digits: int = 2, suffix: str = '') -> str:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f'{float(value):.{digits}f}{suffix}'
    return '—'


def _holdout_rejection_detail(hand: str, label: str, evidence: dict) -> str:
    invalid_depth = int(evidence.get('invalid_depth_observations') or 0)
    metrics = evidence.get('metrics') or {}
    rms_text = _fmt_float(metrics.get('whitened_rms_px', metrics.get('rms_px')), digits=2, suffix='px')
    if invalid_depth == 0:
        median = metrics.get('median_px')
        median_part = f'，中位 {_fmt_float(median, digits=2, suffix="px")}' if median is not None else ''
        return f'{hand} {label}留出重投影误差超限（RMS {rms_text}{median_part}）'

    details = [f'{invalid_depth} 个观测']
    if label == '标签':
        affected_times = {detail['imu_time_s'] for detail in evidence.get('invalid_depth_details') or []
                          if detail.get('imu_time_s') is not None}
        details.append(f'受影响时刻 {len(affected_times)}')
    details.append(f'RMS {rms_text}')
    depth_summary = evidence.get('depth_summary') or {}
    if label == '标签' and depth_summary.get('min_m') is not None:
        details.append(f'最小深度 {_fmt_float(depth_summary["min_m"], digits=3, suffix="m")}')
        details.append(f'P01 {_fmt_float(depth_summary.get("p01_m"), digits=3, suffix="m")}')
    return f'{hand} {label}留出存在非正深度（{"，".join(details)}）'


def _quality_rejection_detail(solved) -> str:
    """把各手留出验证的拒绝原因汇总成一行，便于终端直接定位。"""
    diagnostics = []
    for arm, evidence in solved.arm_evidence.items():
        hand = arm_label(arm)
        for step in evidence.get('refinement', {}).get('rounds', []):
            if step.get('status') != 'rejected':
                continue
            reasons = step.get('reasons', [])
            if 'round_limit' in reasons:
                diagnostics.append(f"{hand} 第 {step['round'] + 1} 轮达到剔除上限，仍有 {len(step['removed'])} 个待剔除观测")
            base_reasons = [reason for reason in reasons if 'base_tag' in reason]
            if base_reasons:
                diagnostics.append(f"{hand} 第 {step['round'] + 1} 轮基座标签剔除拒绝（{', '.join(base_reasons)}）")
        base = evidence.get('base_tag') or {}
        corrections = base.get('corrections') or {}
        if corrections.get('status') == 'rejected':
            diagnostics.append(
                f"{hand} 基座标签安装修正超限（旋转 {_fmt_float(corrections.get('rotation_deg'), digits=2, suffix='°')}"
                f", 平移 {_fmt_float(corrections.get('translation_m'), digits=3, suffix='m')}）")
        cross_metrics = base.get('cross') or {}
        if cross_metrics.get('status') == 'rejected':
            if cross_metrics.get('geometry_valid') is False:
                diagnostics.append(f'{hand} 基座标签跨手观测存在非正深度或无效投影')
            else:
                rms_text = _fmt_float(cross_metrics.get('whitened_rms_px', cross_metrics.get('rms_px')),
                                      digits=2, suffix='px')
                diagnostics.append(f'{hand} 基座标签跨手残差超限（RMS {rms_text}）')
        for key, label in (('holdout', '标签'), ('natural_holdout', '自然点')):
            holdout = evidence.get(key) or {}
            if holdout.get('status') == 'rejected':
                diagnostics.append(_holdout_rejection_detail(hand, label, holdout))
    return '；'.join(diagnostics) if diagnostics else '详见 poster_vio/quality.json'


def _cross_position_support(arms, evidence, *, max_partner_dt_s: float = .5):
    """Transfer position support from directly anchored partner exposures in native IMU clocks."""
    direct = {}
    cross = {arm_input.arm: [] for arm_input in arms}
    thresholds = {arm_input.arm: arm_input.parameters.poster.acceptance.maximum_reprojection_rms_px
                  for arm_input in arms}
    maximum_gaps = {arm_input.arm: arm_input.parameters.poster_vio.maximum_position_support_gap_s
                    for arm_input in arms}
    for arm, record in evidence.items():
        poster_times = [frame['video_time_s'] for frame in record['position_support']['frames']
                        if frame['position_supported']]
        direct[arm] = np.unique(np.r_[poster_times, record['natural_support_imu_times_s']])

    def has_direct_support(arm, time):
        times = direct[arm]
        index = np.searchsorted(times, time)
        if index < len(times) and abs(times[index] - time) <= 1e-9:
            return True
        # The synchronization tolerance must not extend direct support into a
        # partner's own overlong outage, which could hide a simultaneous gap.
        if 0 < index < len(times) and times[index] - times[index - 1] > maximum_gaps[arm]:
            return False
        return np.any(np.abs(times[max(0, index - 1):index + 1] - time) <= max_partner_dt_s)

    for record in evidence.values():
        for observation in (record.get('base_tag') or {}).get('observations', []):
            if (observation['kind'] != 'cross' or observation['status'] != 'used'
                    or not observation.get('geometry_valid')):
                continue
            observer, owner = observation['observer'], observation['owner']
            rms = observation.get('whitened_rms_px', observation.get('rms_px'))
            if rms is None or not np.isfinite(rms) or rms > thresholds[observer]:
                continue
            observer_time = observation['imu_time_s']
            owner_time = observation['owner_imu_time_s']
            if has_direct_support(owner, owner_time):
                cross[observer].append(observer_time)
            if has_direct_support(observer, observer_time):
                cross[owner].append(owner_time)
    return {arm: np.unique(times) for arm, times in cross.items()}


def _longest_gap_interval(times: np.ndarray, support_times: np.ndarray) -> list[float]:
    t0, t1 = float(times[0]), float(times[-1])
    if len(support_times):
        clipped = np.unique(np.clip(np.asarray(support_times, dtype=float), t0, t1))
        events = np.unique(np.r_[t0, clipped, t1])
    else:
        events = np.array([t0, t1], dtype=float)
    if len(events) < 2:
        return [t0, t1]
    diffs = np.diff(events)
    idx = int(np.argmax(diffs))
    return [float(events[idx]), float(events[idx + 1])]


def _evaluate_arm_trajectory(inputs: VioTaskInput, arm_input, solved, request, T_output_board: np.ndarray,
                             cross_support_imu_times: np.ndarray) -> tuple[FusedTrajectory | None, dict, str | None]:
    """评估单只手的轨迹输出与位置支持验收；无论通过或拒绝都返回完整证据。"""
    arm = arm_input.arm
    recording = inputs.recordings[arm]
    output_imu_times = video_to_imu_seconds(recording.video_times_s,
        recording.camera.measurements['front']['cam_time_offset_ns'])
    # Output rows are actual optimized states, never a linear fill across keyframes.
    indices = np.searchsorted(arm_input.times_s, np.round(output_imu_times, 9))
    if (np.any(indices >= len(arm_input.times_s))
            or not np.allclose(arm_input.times_s[indices], output_imu_times, rtol=0, atol=1e-9)):
        raise PosterVioQualityError(f'{arm} poster_vio 缺少工作镜头曝光时刻的优化状态')
    arm_evidence = solved.arm_evidence[arm]
    front_offset = float(recording.camera.measurements['front']['cam_time_offset_ns']) * 1e-9
    observation_times = np.asarray(arm_evidence['observation_imu_times_s']) - front_offset
    support = arm_evidence['position_support']
    frames = [dict(frame, video_time_s=float(frame['video_time_s'] - front_offset))
              for frame in support['frames']]
    supported_times = np.array([frame['video_time_s'] for frame in frames if frame['position_supported']])
    by_camera = arm_evidence['natural_by_camera']
    boundaries = (recording.video_times_s[:-1] + recording.video_times_s[1:]) / 2
    camera_masks = {}
    camera_counts = {}
    camera_spreads = {}
    for lens, camera_evidence in by_camera.items():
        times = np.asarray(camera_evidence['support_imu_times_s'], dtype=float) - front_offset
        mask = np.zeros(len(output_imu_times), dtype=bool)
        if len(times):
            mask[np.searchsorted(boundaries, times, side='right')] = True
        camera_masks[lens] = mask
        counts_arr = np.zeros(len(output_imu_times), dtype=int)
        spread_arr = np.zeros(len(output_imu_times), dtype=float)
        obs_times = np.asarray(camera_evidence.get('observed_imu_times_s') or [], dtype=float) - front_offset
        obs_counts = np.asarray(camera_evidence.get('observed_landmark_counts') or [], dtype=int)
        obs_spreads = np.asarray(camera_evidence.get('observed_spatial_spread') or [], dtype=float)
        if len(obs_times) and len(obs_counts) == len(obs_times):
            cells = np.searchsorted(boundaries, obs_times, side='right')
            np.maximum.at(counts_arr, cells, obs_counts)
            if len(obs_spreads) == len(obs_times):
                np.maximum.at(spread_arr, cells, obs_spreads)
        camera_counts[lens] = counts_arr
        camera_spreads[lens] = spread_arr
    tracked = camera_masks['front'] | camera_masks['rear']
    natural_times = np.asarray(arm_evidence['natural_support_imu_times_s']) - front_offset
    cross_times = cross_support_imu_times - front_offset
    combined_support_video_times = np.r_[natural_times, supported_times, cross_times]
    # Reporting uses nearest output cells; acceptance keeps exact exposure times.
    gap = maximum_support_gap(recording.video_times_s, np.zeros(len(tracked), dtype=bool),
                              combined_support_video_times)
    gap_video_interval = _longest_gap_interval(recording.video_times_s, combined_support_video_times)
    gap_imu_interval = [float(gap_video_interval[0] + front_offset), float(gap_video_interval[1] + front_offset)]
    min_supported_frames = int(inputs.parameters.poster.detection.minimum_pose_observation_times)
    gap_limit_s = float(inputs.options.maximum_position_support_gap_s)
    reasons = []
    if support['supported_frames'] < min_supported_frames:
        reasons.append(f"海报几何支持帧不足（{support['supported_frames']} < {min_supported_frames}）")
    if gap > gap_limit_s:
        reasons.append(f'共同位置支持缺口过长（{gap:.3f} s > {gap_limit_s:.3f} s）')
    rejection_reason = '；'.join(reasons) if reasons else None
    gravity_board = np.asarray(arm_evidence['gravity_output_m_s2'], dtype=float)
    poster_vio_evidence = dict(
        arm_evidence,
        position_support=dict(support, frames=frames),
        position_support_time_reference='video_time_s',
        front_time_offset_s=front_offset,
        cross_base_tag_support_video_times_s=cross_times.tolist(),
        maximum_position_support_gap_s=gap,
        effective_maximum_position_support_gap_s=gap_limit_s,
        longest_gap_video_interval_s=gap_video_interval,
        longest_gap_imu_interval_s=gap_imu_interval,
        acceptance_status='rejected' if rejection_reason else 'accepted',
        acceptance_rejection_reason=rejection_reason,
        gravity_board_m_s2=gravity_board.tolist(),
        gravity_output_m_s2=(T_output_board[:3, :3] @ gravity_board).tolist(),
    )
    if rejection_reason is not None:
        return None, poster_vio_evidence, f'{arm} poster_vio 海报几何支持不足或共同位置支持缺口过长：{gap:.3f} s（{rejection_reason}）'
    poster = dict(status='fused', layout=dict(asset_hash=request.board_asset_hash),
                   T_output_board=T_output_board.tolist(),
                   final_reprojection_rms_px=arm_evidence['tag_metrics']['rms_px'],
                   final_whitened_reprojection_rms_px=arm_evidence['tag_metrics'].get('whitened_rms_px'),
                   final_reprojection_metrics=arm_evidence['tag_metrics'],
                   effective_maximum_reprojection_rms_px=float(
                       inputs.parameters.poster.acceptance.maximum_reprojection_rms_px),
                   effective_maximum_position_support_gap_s=gap_limit_s,
                   observation_video_times_s=observation_times.tolist(),
                   position_support_video_times_s=supported_times.tolist(),
                   cross_position_support_video_times_s=cross_times.tolist(),
                   natural_support_video_times_s=natural_times.tolist(),
                   position_support=dict(support, frames=frames), actual_error='not_measured')
    front_counts = camera_counts.get('front', np.zeros(len(output_imu_times), dtype=int))
    rear_counts = camera_counts.get('rear', np.zeros(len(output_imu_times), dtype=int))
    combined_spread = np.maximum(
        camera_spreads.get('front', np.zeros(len(output_imu_times), dtype=float)),
        camera_spreads.get('rear', np.zeros(len(output_imu_times), dtype=float)),
    )
    trajectory = FusedTrajectory(T_output_board @ solved.trajectories[arm][indices], tracked,
        camera_masks['front'], dict(
            mode='poster_vio', reconstruction_backend='poster_vio', scene_map_priors_used=False,
            actual_error='not_measured', poster_vio_quality=asdict(solved.quality),
            poster_vio=poster_vio_evidence, environment_poster=poster,
            maximum_position_support_gap_s=gap,
            effective_maximum_position_support_gap_s=gap_limit_s,
            maximum_visual_gap_s=longest_gap(recording.video_times_s, tracked),
            frame_provenance=[dict(
                constraint='full' if observed else 'imu',
                visual_lens='front' if camera_masks['front'][index] else 'rear' if observed else None,
                visual_lenses=[lens for lens in ('front', 'rear') if camera_masks[lens][index]],
                natural_front_count=int(front_counts[index]),
                natural_rear_count=int(rear_counts[index]),
                natural_spatial_spread=round(float(combined_spread[index]), 4),
            ) for index, observed in enumerate(tracked)]))
    return trajectory, poster_vio_evidence, None


def _arm_trajectory(inputs: VioTaskInput, arm_input, solved, request, T_output_board: np.ndarray,
                    cross_support_imu_times: np.ndarray) -> FusedTrajectory:
    """一只手：取工作镜头曝光时刻的优化状态，验收位置支持并整理证据。"""
    trajectory, poster_vio_evidence, rejection = _evaluate_arm_trajectory(
        inputs, arm_input, solved, request, T_output_board, cross_support_imu_times)
    if rejection is not None:
        graph_status = solved.quality.status
        rejection_quality = dict(
            graph_status=graph_status,
            acceptance_status='rejected',
            quality=dict(
                asdict(solved.quality),
                status='rejected',
                graph_status=graph_status,
                acceptance_status='rejected',
            ),
            arms={arm_input.arm: poster_vio_evidence},
            scene_map_priors_used=False,
            actual_error='not_measured',
        )
        raise PosterVioQualityError(rejection, rejection_quality=rejection_quality)
    assert trajectory is not None
    return trajectory
