"""联合优化求解、关键帧间条件惯性恢复与留出验收。

算法主线（`solve_joint_poster_imu()` 入口）：
1. 固定节点与规范先验：锁定节点时间网格（`graph_indices()`），决定海报全固定或仅释放倾角（`board_pose_prior()`）。
2. 有限轮剔除与热启动求解（`_refine()` → `_solve_once()`）：首轮可短迭代预剔除，每轮在固定累计预算内剔除
   外点观测单元后热启动重解；`_evaluate_solve_nodes()` 汇总训练残差、偏置检查与诊断证据。
3. 关键帧间条件恢复（`_recover_final_states()` → `recover_states()`）：固定相邻已求解关键帧端点，
   在局部子图内仅用 IMU 与零偏随机游走恢复中间输出帧。
4. 终验与前图检验（`_evaluate_final_result()`）：评估未参与拟合的留出集及可选工作镜头前图支持。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import gtsam
import numpy as np
from scipy.spatial.transform import Rotation

from umi.core.geometry import validate_transform
from umi.reconstruction.backends.poster_vio.constraints import base_tag
from umi.reconstruction.backends.poster_vio.constraints.schema import VioKeySpace
from umi.reconstruction.backends.poster_vio.constraints.graph import (
    JointGraph,
    board_pose_prior,
    build_arm_inertial,
    graph_indices,
    lm_parameters,
    optimize_graph,
)
from umi.reconstruction.backends.poster_vio.models import (
    ArmSolveInput,
    PosterSolveQualityError,
    PosterVioProblem,
    PosterVioQuality,
    PosterVioResult,
    SolverProgress,
    training_tags,
    validate_arm_input,
    validate_result,
)
from umi.reconstruction.backends.poster_vio.observations.quality import (
    evaluate_natural_holdout,
    evaluate_natural_training,
    evaluate_tag_holdout,
    evaluate_tag_training,
)
from umi.reconstruction.backends.poster_vio.observations.selection import (
    initial_selection,
    propose_cull,
    training_subset,
)
from umi.reconstruction.estimation.conditional_inertial import (
    ConditionalInertialError,
    InertialState,
    solve_fixed_endpoints,
)
from umi.reconstruction.estimation.constraint_quality import residual_summary
from umi.reconstruction.estimation.inertial import InertialGraphKeys, integrate_samples, preintegrate_samples


def _landmark_lookup(values, arm_index):
    def landmark(camera, track_id):
        key = VioKeySpace.natural_point(arm_index, camera, track_id)
        return values.atPoint3(key) if values.exists(key) else None

    return landmark


def _evaluate_arm_nodes(arm_index, arm_input, nodes, keys, optimized, board_pose, *,
                        graph, optimizer, initial_error, final_error, warm_started, base_record):
    """Extract one arm's node states, check physical/residual gates, and build diagnostics."""
    poses, biases, recovery = _graph_node_states(arm_input, nodes, optimized, keys)
    if not np.isfinite(poses).all():
        raise PosterSolveQualityError('poster_vio 优化后位姿非有限')
    tag = evaluate_tag_training(arm_input, poses, board_pose)
    natural = evaluate_natural_training(
        arm_input, poses, lambda camera, track_id: optimized.atPoint3(VioKeySpace.natural_point(arm_index, camera, track_id)))
    max_acc_bias = max(float(np.linalg.norm(bias.accelerometer())) for bias in biases)
    rejected = bool(tag.rejected or natural.rejected
                    or max_acc_bias > arm_input.fusion_parameters.maximum_acc_bias_m_s2)
    support = tag.position_support
    support_fraction = support['supported_frames'] / len(support['frames'])
    observation_count = len(arm_input.pixels) + natural.observations
    trajectory = np.linalg.inv(board_pose) @ poses
    gravity = (np.array([0., 0., -arm_input.fusion_parameters.gravity_m_s2])
               if arm_input.gravity_m_s2 is None else arm_input.gravity_m_s2)
    evidence = dict(
        keyframes=recovery, warm_started=warm_started, optimizer_iterations=optimizer.iterations(),
        initial_error=initial_error, final_error=final_error, factor_count=graph.graph.size(),
        tag_metrics=tag.metrics, natural_reprojection_rms_px=natural.rms_px,
        tag_depth=tag.depth, tag_observation_rms_px=tag.observation_rms_px,
        tag_observation_whitened_rms_px=tag.observation_whitened_rms_px,
        natural_residuals=natural.residuals,
        natural_tracks=len(arm_input.natural_tracks), natural_observations=natural.observations,
        natural_by_camera=natural.by_camera,
        natural_support_imu_times_s=arm_input.times_s[natural.supported_nodes].tolist(),
        position_support=support, maximum_acc_bias_m_s2=max_acc_bias,
        observation_imu_times_s=np.unique(arm_input.times_s[arm_input.tag_indices]).tolist(),
        gravity_output_m_s2=(board_pose[:3, :3].T @ gravity).tolist(),
        extrinsics_fixed=True, base_tag_extrinsics_optimized=arm_input.arm in graph.base_tag_keys,
        actual_error='not_measured', base_tag=base_record)
    arm_rms = [tag.metrics['whitened_rms_px'], *natural.camera_rms_values]
    return trajectory, evidence, observation_count, support_fraction, arm_rms, rejected


def _evaluate_solve_nodes(arms, graph_nodes, graph, optimized, optimizer, *,
                          initial_error, final_error, warm_started):
    """Assess retained training observations and assemble per-arm diagnostic evidence."""
    board_pose = optimized.atPose3(graph.board_key).matrix()
    trajectories, evidence, counts, support_fraction, rms_values = {}, {}, {}, {}, []
    base_evidence, base_rejected = base_tag.evaluate(arms, graph.base_tag_keys, graph.base_records, optimized)
    rejected = base_rejected or not np.isfinite(final_error) or final_error > initial_error + 1e-5
    for record in base_evidence.values():
        rms = record['cross']['whitened_rms_px']
        if rms is not None:
            rms_values.append(rms)
    for arm_index, arm_input in enumerate(arms):
        trajectory, arm_evidence, count, fraction, arm_rms, arm_rejected = _evaluate_arm_nodes(
            arm_index, arm_input, graph_nodes[arm_input.arm], graph.keys_by_arm[arm_input.arm], optimized, board_pose,
            graph=graph, optimizer=optimizer, initial_error=initial_error, final_error=final_error,
            warm_started=warm_started, base_record=base_evidence[arm_input.arm])
        trajectories[arm_input.arm] = trajectory
        evidence[arm_input.arm] = arm_evidence
        counts[arm_input.arm] = count
        support_fraction[arm_input.arm] = fraction
        rms_values.extend(arm_rms)
        rejected |= arm_rejected
    return trajectories, evidence, counts, support_fraction, rms_values, rejected


def _solve_once(request, arms, board_seed, *, board_prior, graph_nodes, warm=None, initial_lambda=None,
                maximum_iterations=None, progress: SolverProgress | None = None,
                inertial_cache: dict[str, tuple] | None = None):
    """Build the joint factor graph, run LM optimization, and assess training residuals."""
    graph = JointGraph.build(request, arms, board_seed, graph_nodes, board_prior,
                              inertial_cache=inertial_cache)
    solver = lm_parameters(graph, warm=warm, initial_lambda=initial_lambda,
                            maximum_iterations=maximum_iterations)
    initial_error = float(graph.graph.error(graph.values))
    if not np.isfinite(initial_error):
        raise PosterSolveQualityError('poster_vio 初始图残差非有限')
    optimized, optimizer = optimize_graph(graph.graph, graph.values, solver, progress)
    final_error = float(graph.graph.error(optimized))
    trajectories, evidence, counts, support_fraction, rms_values, rejected = _evaluate_solve_nodes(
        arms, graph_nodes, graph, optimized, optimizer,
        initial_error=initial_error, final_error=final_error, warm_started=warm is not None)
    quality = PosterVioQuality('rejected' if rejected else 'solved', counts,
                               float(max(rms_values)), support_fraction)
    result = PosterVioResult(trajectories, quality, arm_evidence=evidence)
    validate_result(result, request.arms)
    return result, optimized, optimizer.lambda_(), graph


@dataclass(frozen=True)
class _RefinementResult:
    solved: PosterVioResult
    optimized: gtsam.Values
    graph: JointGraph
    graph_nodes: dict[str, np.ndarray]
    selections: dict[str, dict]
    records: dict[str, list[dict]]
    budget_rejected: bool


def solve_joint_poster_imu(problem: PosterVioProblem, arms: tuple[ArmSolveInput, ...], board_seed: np.ndarray, *,
                           progress: SolverProgress | None = None) -> PosterVioResult:
    """Refine with fixed cumulative budgets, then assess untouched tag frames."""
    board_seed = validate_transform(board_seed)
    for arm_input in arms:
        validate_arm_input(arm_input)
        if not np.allclose(arm_input.times_s[arm_input.tag_indices], arm_input.observation.times_s, rtol=0, atol=1e-9):
            raise ValueError('poster_vio 冻结请求与数值标签观测不一致')
    # Freeze the gap decision before holdout and culling thin the observation grid.
    # A single shared board must stay fixed if any arm has continuous coverage.
    gaps = {arm_input.arm: float(np.diff(np.unique(arm_input.times_s[arm_input.tag_indices])).max()) for arm_input in arms}
    refine_tilt = all(0 < arm_input.parameters.poster_vio.board_tilt_minimum_gap_s <= gaps[arm_input.arm]
                      for arm_input in arms)
    gravity = arms[0].gravity_m_s2 if arms[0].gravity_m_s2 is not None else np.array([0., 0., -1.])
    board_prior = board_pose_prior(board_seed, gravity, refine_tilt)
    max_rounds = min(arm_input.parameters.poster_vio.culling.maximum_rounds for arm_input in arms)
    if progress is not None:
        progress('solve')
    refinement = _refine(
        problem, arms, board_seed, board_prior=board_prior, max_rounds=max_rounds, progress=progress)
    if progress is not None:
        progress('recover')
    solved = _recover_final_states(arms, refinement.graph_nodes, refinement.optimized, refinement.graph,
                                   refinement.solved)
    if progress is not None:
        progress('validate')
    return _evaluate_final_result(problem, arms, board_seed, refinement, solved,
                                  gravity=gravity, gaps=gaps, refine_tilt=refine_tilt, max_rounds=max_rounds)


def _extract_arm_viz_landmarks(arm_input, evidence: dict, lookup, board_from_world: np.ndarray) -> dict[str, list[list[float]]]:
    """Collect post-optimization retained and culled 3D natural landmarks in board coordinates."""
    retained_keys = {
        (str(item['key'][0]), int(item['key'][1]))
        for item in evidence.get('natural_residuals', ())
        if isinstance(item.get('key'), (list, tuple)) and len(item['key']) == 2
    }
    retained: list[list[float]] = []
    culled: list[list[float]] = []
    rot = board_from_world[:3, :3]
    trans = board_from_world[:3, 3]
    for track in arm_input.natural_tracks:
        camera = str(track.get('camera', 'rear'))
        track_id = int(track['track_id'])
        is_retained = (camera, track_id) in retained_keys
        pt_board = None
        if is_retained:
            pt_world = lookup(camera, track_id)
            if pt_world is not None:
                arr = np.asarray(pt_world, dtype=float)
                if arr.shape == (3,) and np.isfinite(arr).all():
                    pt_board = rot @ arr + trans
        if pt_board is None and 'initial_point_m' in track:
            init_pt = np.asarray(track['initial_point_m'], dtype=float)
            if init_pt.shape == (3,) and np.isfinite(init_pt).all():
                pt_board = init_pt
        if pt_board is not None and np.isfinite(pt_board).all():
            coords = [round(float(v), 5) for v in pt_board]
            (retained if is_retained else culled).append(coords)
    return dict(retained_board_m=retained, culled_board_m=culled)


def _evaluate_final_result(request, arms, board_seed, refinement: _RefinementResult,
                           solved: PosterVioResult, *, gravity, gaps, refine_tilt, max_rounds) -> PosterVioResult:
    """Evaluate held-out observations on the recovered solution."""
    world_from_board = refinement.optimized.atPose3(refinement.graph.board_key).matrix()
    board_from_world = np.linalg.inv(world_from_board)
    vertical_before = board_seed[:3, :3].T @ gravity
    vertical_after = world_from_board[:3, :3].T @ gravity
    tilt_deg = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(vertical_before, vertical_after)),
                                          vertical_before @ vertical_after)))
    rejected = refinement.budget_rejected or solved.quality.status != 'solved'
    rms_values = [solved.quality.reprojection_rms_px]
    viz_landmarks: dict[str, dict] = {}
    for arm_input in arms:
        arm_index = request.arms.index(arm_input.arm)
        lookup = _landmark_lookup(refinement.optimized, arm_index)
        evidence = solved.arm_evidence[arm_input.arm]
        evidence['board_tilt'] = dict(applied=refine_tilt, correction_deg=tilt_deg,
            observation_gap_s=gaps[arm_input.arm], minimum_gap_s=arm_input.parameters.poster_vio.board_tilt_minimum_gap_s)
        evidence['refinement'] = _refinement_summary(arm_input, refinement.selections[arm_input.arm],
                                                     refinement.records[arm_input.arm], max_rounds)
        evidence['holdout'], failed, rms = evaluate_tag_holdout(arm_input, solved)
        rejected |= failed
        if rms is not None:
            rms_values.append(rms)
        evidence['natural_holdout'], failed, rms = evaluate_natural_holdout(
            arm_input, solved, lookup, world_from_board)
        rejected |= failed
        if rms is not None:
            rms_values.append(rms)
        viz_landmarks[arm_input.arm] = _extract_arm_viz_landmarks(arm_input, evidence, lookup, board_from_world)
    result = replace(solved, quality=replace(solved.quality, status='rejected' if rejected else 'solved',
                                            reprojection_rms_px=float(max(rms_values))),
                     viz_landmarks=viz_landmarks)
    validate_result(result, request.arms)
    return result


def _refine(request, arms, board_seed, *, board_prior, max_rounds: int, progress) -> _RefinementResult:
    """按累计预算逐轮剔除训练观测并重求解；首轮可先短求解，必要时再完整求解。"""
    selections = {arm_input.arm: initial_selection(arm_input) for arm_input in arms}
    records = {arm_input.arm: [] for arm_input in arms}
    budget_rejected = False
    graph_nodes = {arm_input.arm: graph_indices(arm_input) for arm_input in arms}
    inertial_cache = {
        arm_input.arm: build_arm_inertial(
            replace(arm_input, times_s=arm_input.times_s[graph_nodes[arm_input.arm]],
                    seed_poses=arm_input.seed_poses[graph_nodes[arm_input.arm]],
                    seed_velocities=None if arm_input.seed_velocities is None else arm_input.seed_velocities[graph_nodes[arm_input.arm]]),
            VioKeySpace.arm_inertial(arm_index))
        for arm_index, arm_input in enumerate(arms)}
    warm, damping = None, None
    full_iterations = arms[0].fusion_parameters.lm_iterations
    # A recovered inertial seed or any active cross-hand base-tag graph can start
    # far from the joint pixel optimum. Judge culling budgets after a full initial LM solve.
    needs_full_initial = any(
        arm_input.has_recovered_inertial_seed or arm_input.T_imu_base_tag is not None
        for arm_input in arms)
    initial_iterations = (full_iterations if needs_full_initial
                          else min(full_iterations, arms[0].parameters.poster_vio.culling.precull_iterations))
    if progress is not None:
        progress('graph_size', arms={arm_input.arm: (len(graph_nodes[arm_input.arm]), len(arm_input.pixels), len(arm_input.natural_tracks))
                                     for arm_input in arms})
    round_limit = max_rounds
    for round_index in range(max_rounds + 2):
        training = tuple(training_subset(arm_input, selections[arm_input.arm]) for arm_input in arms)
        limit = initial_iterations if round_index == 0 else full_iterations
        while True:
            stage = 'precull' if limit < full_iterations else 'full'
            started = time.monotonic()
            if progress is not None:
                progress('round_started', round_number=round_index + 1, total=round_limit + 1,
                         stage=stage, maximum_iterations=limit)
            solved, warm, damping, final_graph = _solve_once(request, training, board_seed,
                board_prior=board_prior, graph_nodes=graph_nodes, warm=warm, initial_lambda=damping, maximum_iterations=limit,
                progress=progress, inertial_cache=inertial_cache)
            if progress is not None:
                iterations = max(int(evidence['optimizer_iterations'])
                                 for evidence in solved.arm_evidence.values())
                progress('round_finished', round_number=round_index + 1, elapsed_s=time.monotonic() - started,
                         iterations=iterations, rms_px=solved.quality.reprojection_rms_px)
            proposals, decisions = {}, {}
            for arm_input in arms:
                evidence = solved.arm_evidence[arm_input.arm]
                proposal, decision = propose_cull(arm_input, selections[arm_input.arm], evidence,
                                                  poses=solved.trajectories[arm_input.arm])
                decision.update(round=round_index, stage=stage,
                    warm_started=evidence['warm_started'], optimizer_iterations=evidence['optimizer_iterations'],
                    initial_error=evidence['initial_error'], final_error=evidence['final_error'],
                    tag_metrics=evidence['tag_metrics'], natural_metrics=residual_summary(
                        [error for track in evidence['natural_residuals'] for error in track['errors_px']]))
                proposals[arm_input.arm] = proposal
                decisions[arm_input.arm] = decision
            pending = [decision for decision in decisions.values() if decision['status'] == 'refine']
            if pending and round_index == round_limit:
                if max_rounds > 0 and round_limit == max_rounds and _can_extend_natural_culling(decisions):
                    round_limit += 1
                    for decision in pending:
                        decision['round_limit_extended'] = True
                    if progress is not None:
                        progress('round_extended')
                else:
                    for decision in pending:
                        decision.update(status='rejected', reasons=['round_limit'])
                    pending.clear()
            changed = bool(pending)
            budget_rejected = any(decision['status'] == 'rejected' for decision in decisions.values())
            for arm, decision in decisions.items():
                records[arm].append(decision)
                decision['applied'] = bool(changed and not budget_rejected and decision['status'] == 'refine')
                if progress is not None and decision['applied']:
                    for camera in decision['natural_recovery_cameras']:
                        budget = decision['natural_budgets'][camera]
                        progress('natural_pruned', arm=arm, camera=camera, count=budget['invalid_projections_removed'])
            hit_limit = (limit < full_iterations
                         and max(int(evidence['optimizer_iterations'])
                                 for evidence in solved.arm_evidence.values()) >= limit)
            rejected_decisions = [decision for decision in decisions.values() if decision['status'] == 'rejected']
            count_budget_only = (
                budget_rejected
                and any(decision.get('reasons') for decision in rejected_decisions)
                and all(reason.endswith(('_natural_count_budget', '_base_tag_count_budget'))
                        for decision in rejected_decisions
                        for reason in (decision.get('reasons') or ())))
            if hit_limit and ((not budget_rejected and not changed) or count_budget_only):
                limit = full_iterations
                continue
            break
        if budget_rejected or not changed:
            break
        selections = proposals
    return _RefinementResult(solved, warm, final_graph, graph_nodes, selections, records, budget_rejected)


def _can_extend_natural_culling(decisions: dict[str, dict]) -> bool:
    """At the round limit, allow a final fit for a single track inside the ordinary budgets."""
    tracks = set()
    for arm, decision in decisions.items():
        if decision['status'] == 'rejected' or decision.get('natural_recovery_cameras'):
            return False
        for observation in decision['removed']:
            if observation['kind'] != 'natural':
                return False
            tracks.add((arm, observation['camera'], observation['track_id']))
    return len(tracks) == 1


def _graph_node_states(arm_input, indices, values, keys):
    """提取图节点位姿与偏置用于中间剔除轮；非图节点保留有效种子位姿。"""
    poses = np.array(arm_input.seed_poses, dtype=float, copy=True)
    biases = []
    for index, node in enumerate(indices):
        poses[node] = values.atPose3(keys.pose(index)).matrix()
        biases.append(values.atConstantBias(keys.bias(index)))
    return poses, biases, dict(global_nodes=len(indices), output_nodes=len(arm_input.times_s),
                               recovered_nodes=0, recovery='deferred',
                               zero_residual_intervals=0, maximum_interval_final_error=0.,
                               independent_physical_accuracy=False)


def _recover_final_states(arms, graph_nodes, optimized, final_graph, solved: PosterVioResult) -> PosterVioResult:
    """对最终收敛图执行一次完整的非关键帧条件惯性恢复并刷新轨迹与偏置校验。"""
    board_pose = optimized.atPose3(final_graph.board_key).matrix()
    board_inverse = np.linalg.inv(board_pose)
    trajectories = dict(solved.trajectories)
    rejected = solved.quality.status != 'solved'
    for arm_input in arms:
        poses, _, biases, recovery = recover_states(
            arm_input, graph_nodes[arm_input.arm], optimized, final_graph.keys_by_arm[arm_input.arm])
        if not np.isfinite(poses).all():
            raise PosterSolveQualityError('poster_vio 优化后位姿非有限')
        max_acc_bias = max(float(np.linalg.norm(bias.accelerometer())) for bias in biases)
        rejected |= max_acc_bias > arm_input.fusion_parameters.maximum_acc_bias_m_s2
        trajectories[arm_input.arm] = board_inverse @ poses
        evidence = solved.arm_evidence[arm_input.arm]
        evidence['keyframes'] = recovery
        evidence['maximum_acc_bias_m_s2'] = max_acc_bias
    quality = replace(solved.quality, status='rejected' if rejected else 'solved')
    result = replace(solved, trajectories=trajectories, quality=quality)
    validate_result(result, tuple(arm_input.arm for arm_input in arms))
    return result


def _refinement_summary(arm_input, selection, records, max_rounds) -> dict:
    return dict(maximum_rounds=max_rounds, solves=len(records),
        rounds=records, cumulative_tag_removed=int(np.count_nonzero(
            training_tags(arm_input) & ~selection['tags'])),
        initialization_removed=(0 if arm_input.tag_initialization_mask is None else
            int(np.count_nonzero(training_tags(arm_input) & ~arm_input.tag_initialization_mask))),
        single_tag_factors_retained=(0 if arm_input.single_tag_factor_mask is None else
            int(np.count_nonzero(arm_input.single_tag_factor_mask & selection['tags']))),
        original_training_tag_observations=int(np.count_nonzero(training_tags(arm_input))),
        original_base_tag_observations=len(arm_input.observation.base_tag_times_s),
        cumulative_base_tag_removed=int(np.count_nonzero(~selection['base_tags'])))


def recover_states(arm_input, indices, values, keys):
    """Recover X/V/B at exact times using the specialist keyframe split (see NOTICE.md)."""
    count = len(arm_input.times_s)
    poses = np.empty((count, 4, 4))
    velocities = np.empty((count, 3))
    biases = [None] * count
    for index, node in enumerate(indices):
        poses[node] = values.atPose3(keys.pose(index)).matrix()
        velocities[node] = values.atVector(keys.velocity(index))
        biases[node] = values.atConstantBias(keys.bias(index))
    recovered, maximum_error, zero_residual_intervals = 0, 0., 0
    parameters = arm_input.fusion_parameters
    gravity = np.array([0., 0., -parameters.gravity_m_s2]) if arm_input.gravity_m_s2 is None else np.asarray(arm_input.gravity_m_s2, dtype=float)
    preintegration_parameters = gtsam.PreintegrationParams(gravity)
    preintegration_parameters.setAccelerometerCovariance(np.eye(3) * parameters.acc_noise ** 2)
    preintegration_parameters.setGyroscopeCovariance(np.eye(3) * parameters.gyro_noise ** 2)
    preintegration_parameters.setIntegrationCovariance(np.eye(3) * parameters.integration_covariance)
    bias_random_walk = np.r_[np.repeat(parameters.acc_bias_rw, 3), np.repeat(parameters.gyro_bias_rw, 3)]
    local_keys = InertialGraphKeys(0)
    settings = gtsam.LevenbergMarquardtParams()
    settings.setMaxIterations(parameters.lm_iterations)
    for start, end in zip(indices[:-1], indices[1:]):
        if end == start + 1:
            continue
        times = arm_input.times_s[start:end + 1]
        initial_poses, initial_velocities = [poses[start].copy()], [velocities[start].copy()]
        bias = biases[start]
        for before, after in zip(times[:-1], times[1:]):
            rotation, velocity, position, _, _, dt = preintegrate_samples(
                arm_input.imu[:, 0], arm_input.imu[:, 1:4], arm_input.imu[:, 4:7], before, after,
                bias.gyroscope(), bias.accelerometer())
            previous_pose, previous_velocity = initial_poses[-1], initial_velocities[-1]
            pose = previous_pose.copy()
            pose[:3, :3] = previous_pose[:3, :3] @ rotation
            pose[:3, 3] += previous_velocity * dt + .5 * gravity * dt ** 2 + previous_pose[:3, :3] @ position
            initial_poses.append(pose)
            initial_velocities.append(previous_velocity + gravity * dt + previous_pose[:3, :3] @ velocity)
        initial_poses, initial_velocities = np.asarray(initial_poses), np.asarray(initial_velocities)
        duration = float(times[-1] - times[0])
        position_error = np.linalg.norm(initial_poses[-1, :3, 3] - poses[end, :3, 3])
        rotation_error = Rotation.from_matrix(initial_poses[-1, :3, :3].T @ poses[end, :3, :3]).magnitude()
        velocity_error = np.linalg.norm(initial_velocities[-1] - velocities[end])
        bias_error = np.linalg.norm(bias.vector() - biases[end].vector())
        normalized_error = max(position_error / max(parameters.acc_noise * duration ** 1.5, 1e-30),
            rotation_error / max(parameters.gyro_noise * np.sqrt(duration), 1e-30),
            velocity_error / max(parameters.acc_noise * np.sqrt(duration), 1e-30),
            bias_error / max(min(parameters.acc_bias_rw, parameters.gyro_bias_rw) * np.sqrt(duration), 1e-30))
        if normalized_error <= 1e-8:
            # This propagation already satisfies both boundary states and the
            # inertial model to numerical precision: no correction to distribute.
            poses[start + 1:end] = initial_poses[1:-1]
            velocities[start + 1:end] = initial_velocities[1:-1]
            biases[start + 1:end] = [bias] * (end - start - 1)
            recovered += int(end - start - 1)
            zero_residual_intervals += 1
            continue
        # Initial V/B priors belong to the global graph. The local conditional
        # problem uses only IMU/random-walk factors and fixed endpoint states.
        initial_bias = gtsam.imuBias.ConstantBias(bias.accelerometer(), bias.gyroscope())
        conditional = gtsam.NonlinearFactorGraph()
        initial_states = [InertialState(gtsam.Pose3(poses[start]), velocities[start], biases[start])]
        for pose, velocity in zip(initial_poses[1:-1], initial_velocities[1:-1]):
            initial_states.append(InertialState(
                gtsam.Pose3(gtsam.Rot3(pose[:3, :3]), pose[:3, 3]), velocity, initial_bias))
        initial_states.append(InertialState(gtsam.Pose3(poses[end]), velocities[end], biases[end]))
        for local_index, (before, after) in enumerate(zip(times[:-1], times[1:])):
            integrated = gtsam.PreintegratedImuMeasurements(preintegration_parameters, initial_bias)
            for frame_duration_s, gyro, acc in integrate_samples(arm_input.imu, before, after):
                integrated.integrateMeasurement(acc, gyro, frame_duration_s)
            conditional.add(gtsam.ImuFactor(
                local_keys.pose(local_index), local_keys.velocity(local_index),
                local_keys.pose(local_index + 1), local_keys.velocity(local_index + 1),
                local_keys.bias(local_index), integrated))
            conditional.add(gtsam.BetweenFactorConstantBias(
                local_keys.bias(local_index), local_keys.bias(local_index + 1),
                gtsam.imuBias.ConstantBias(),
                gtsam.noiseModel.Diagonal.Sigmas(bias_random_walk * np.sqrt(after - before))))
        try:
            interval_states, final_error = solve_fixed_endpoints(
                conditional, initial_states, settings, error_increase_tolerance=1e-5)
        except ConditionalInertialError as error:
            raise PosterSolveQualityError('poster_vio 关键帧间条件惯性恢复失败') from error
        maximum_error = max(maximum_error, final_error)
        for node, state in enumerate(interval_states, start + 1):
            poses[node], velocities[node], biases[node] = state.pose.matrix(), state.velocity, state.bias
        recovered += len(interval_states)
    if not np.isfinite(poses).all() or not np.isfinite(velocities).all():
        raise PosterSolveQualityError('poster_vio 关键帧恢复产生非有限状态')
    return poses, velocities, biases, dict(global_nodes=len(indices), output_nodes=count,
        recovered_nodes=recovered, recovery=('conditional_inertial_optimization_fixed_endpoints' if recovered
                                             else 'direct_optimized_states'),
        zero_residual_intervals=zero_residual_intervals,
        maximum_interval_final_error=maximum_error, independent_physical_accuracy=False)
