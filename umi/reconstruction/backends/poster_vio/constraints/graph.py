"""在冻结节点网格上构筑并优化单次联合 GTSAM 因子图。

算法主线：
1. `JointGraph.build()`：固定或半自由（倾角释放）挂载共享海报板位姿先验（`board_pose_prior()`），
   按手调用 `_add_arm()` 加入预积分 IMU 链、海报角点、深度屏障、可选前图、留出先验与自然点因子，
   最后由 `base_tag.add_graph()` 连接跨手刚性基座标签。
2. 稀疏消元顺序（`lm_parameters()`）：使用 GTSAM 内置 `METIS` 嵌套剖分，
   自动在双手惯性链、自然点与跨手 `base_tag` 约束间最小化 Cholesky 填充。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import gtsam
import numpy as np
from scipy.spatial.transform import Rotation

from umi.reconstruction.backends.poster_vio.constraints import base_tag
from umi.reconstruction.backends.poster_vio.constraints.schema import VioKeySpace
from umi.reconstruction.backends.poster_vio.observations.selection import select_keyframes
from umi.reconstruction.backends.poster_vio.models import ArmSolveInput, SolverProgress, natural_camera
from umi.reconstruction.estimation import poster_factors as factors
from umi.reconstruction.estimation.inertial import InertialGraphKeys, build_inertial_graph

_BOARD_KEY = VioKeySpace.BOARD_KEY
_point_key = VioKeySpace.natural_point
_LM_RELATIVE_ERROR_TOL = 1e-4
_HOLDOUT_POSE_PRIOR_ROTATION_SIGMA_RAD = float(np.deg2rad(5.0))
_HOLDOUT_POSE_PRIOR_TRANSLATION_SIGMA_M = 0.05


def _add_holdout_pose_priors(graph, keys, arm_input):
    """Keep tag-holdout nodes near their training-only inertial seed.

    A held tag time has no pixel factor by design.  Its state can therefore
    drift through the IMU chain until it crosses the poster plane.  The seed
    was built from training observations before the holdout split, so this
    weak prior stabilizes the state without adding held pixels to the graph.
    """
    if arm_input.holdout_prior_nodes is None:
        return 0
    nodes = np.asarray(arm_input.holdout_prior_nodes, dtype=int)
    poses = np.asarray(arm_input.holdout_prior_poses, dtype=float)
    if not len(nodes):
        return 0
    noise = gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Huber.Create(2.0),
        gtsam.noiseModel.Diagonal.Sigmas(np.array(
            [_HOLDOUT_POSE_PRIOR_ROTATION_SIGMA_RAD] * 3
            + [_HOLDOUT_POSE_PRIOR_TRANSLATION_SIGMA_M] * 3)))
    for node, seed_pose in zip(nodes, poses):
        graph.add(gtsam.PriorFactorPose3(
            keys.pose(int(node)), gtsam.Pose3(seed_pose), noise))
    return int(len(nodes))


@dataclass
class JointGraph:
    """海报位姿（规范固定）+ 各手惯性链、标签因子、深度屏障、留出先验、自然点与基座标签。"""

    graph: gtsam.NonlinearFactorGraph
    values: gtsam.Values
    board_key: int
    keys_by_arm: dict[str, InertialGraphKeys]
    arms: tuple[ArmSolveInput, ...]  # graph-node views of the arms
    base_tag_keys: dict[str, int]
    base_records: list[dict[str, Any]]
    clock_offsets: dict[str, float]

    @classmethod
    def build(cls, request, arms, board_seed, graph_nodes, board_prior,
              *, inertial_cache: dict[str, tuple[gtsam.NonlinearFactorGraph, gtsam.Values]] | None = None) -> 'JointGraph':
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        board_key = _BOARD_KEY
        board_pose = gtsam.Pose3(board_seed)
        values.insert(board_key, board_pose)
        graph.add(board_prior)
        keys_by_arm = {}
        arms = tuple(graph_input(arm_input, graph_nodes[arm_input.arm]) for arm_input in arms)
        for arm_index, arm_input in enumerate(arms):
            keys = VioKeySpace.arm_inertial(arm_index)
            keys_by_arm[arm_input.arm] = keys
            _add_arm(graph, values, arm_input, arm_index, keys, board_key, inertial_cache=inertial_cache)
        base_tag_keys, base_records = base_tag.add_graph(
            request, arms, graph, values, keys_by_arm, natural_camera)
        return cls(graph, values, board_key, keys_by_arm, arms, base_tag_keys, base_records,
                   dict(request.clock_offsets_s))


def vio_inertial_parameters(arm_input: ArmSolveInput):
    """Apply poster_vio's handheld dynamic IMU noise scales without mutating shared calibration defaults."""
    imu_cfg = arm_input.parameters.poster_vio.imu
    base = arm_input.fusion_parameters
    if imu_cfg.acc_noise_scale == 1.0 and imu_cfg.gyro_noise_scale == 1.0:
        return base
    return replace(
        base,
        acc_noise=float(base.acc_noise) * float(imu_cfg.acc_noise_scale),
        gyro_noise=float(base.gyro_noise) * float(imu_cfg.gyro_noise_scale),
    )


def build_arm_inertial(arm_input: ArmSolveInput, keys: InertialGraphKeys) -> tuple[gtsam.NonlinearFactorGraph, gtsam.Values]:
    """为冻结图节点网格构造单手惯性因子图与初始 Values，供跨剔除轮复用。"""
    positions = arm_input.seed_poses[:, :3, 3]
    velocities = (np.gradient(positions, arm_input.times_s, axis=0)
                  if arm_input.seed_velocities is None else arm_input.seed_velocities)
    return build_inertial_graph(
        arm_input.times_s, arm_input.imu, Rotation.from_matrix(arm_input.seed_poses[:, :3, :3]), positions,
        velocities, vio_inertial_parameters(arm_input), pose_key_fn=keys.pose,
        velocity_key_fn=keys.velocity, bias_key_fn=keys.bias,
        gravity_m_s2=arm_input.gravity_m_s2, initial_acc_bias=arm_input.initial_acc_bias,
        initial_gyro_bias=arm_input.initial_gyro_bias)


def _add_arm(graph, values, arm_input, arm_index: int, keys: InertialGraphKeys, board_key,
             *, inertial_cache: dict[str, tuple] | None = None) -> None:
    if inertial_cache is not None and arm_input.arm in inertial_cache:
        arm_graph, arm_values = inertial_cache[arm_input.arm]
    else:
        arm_graph, arm_values = build_arm_inertial(arm_input, keys)
    graph.push_back(arm_graph)
    values.insert(arm_values)
    # Quiet IMU measurements also occur during constant-velocity motion.
    # VIO has no independently confirmed stationary intervals yet.
    # VIO's first version fixes measured extrinsics for both pixel factor types.
    native = factors.native_factors()
    poster = arm_input.parameters.poster
    fixed_parameters = replace(
        poster, rear_rotation_refinement=replace(poster.rear_rotation_refinement, enabled=False))
    factors.add_tag_factors(
        graph, pose_key=keys.pose, board_key=board_key, rear_key=None,
        base_ext=arm_input.T_cam_imu, model=arm_input.camera_model, points=arm_input.board_points_m,
        pixels=arm_input.pixels, tag_indices=arm_input.tag_indices, parameters=fixed_parameters, native=native)
    barrier_points = (arm_input.board_points_m if arm_input.depth_barrier_points_m is None
                      else arm_input.depth_barrier_points_m)
    barrier_indices = (arm_input.tag_indices if arm_input.depth_barrier_indices is None
                       else arm_input.depth_barrier_indices)
    if len(barrier_points):
        factors.add_tag_depth_barrier_factors(
            graph, pose_key=keys.pose, board_key=board_key, base_ext=arm_input.T_cam_imu,
            points=barrier_points, tag_indices=barrier_indices, native=native)
    _add_holdout_pose_priors(graph, keys, arm_input)
    frontend_cfg = arm_input.parameters.poster_vio.frontend
    for camera_name in ('rear', 'front'):
        tracks = tuple(track for track in arm_input.natural_tracks if track.get('camera', 'rear') == camera_name)
        if not tracks:
            continue
        camera = natural_camera(arm_input, camera_name)
        if camera_name == 'front':
            cauchy_scale = float(frontend_cfg.front_cauchy_scale)
            factors.add_natural_track_factors(
                graph, values, pose_key_fn=keys.pose,
                point_key_fn=lambda track_id, arm_index=arm_index, camera_name=camera_name:
                    _point_key(arm_index, camera_name, track_id),
                T_camera_imu=camera.T_cam_imu, model=camera.model, tracks=tracks,
                sigma_px=float(frontend_cfg.front_sigma_px),
                cauchy=cauchy_scale if cauchy_scale > 0.0 else None,
                sigma_per_radius_px=poster.corners.sigma_per_radius_px)
        else:
            factors.add_natural_track_factors(
                graph, values, pose_key_fn=keys.pose,
                point_key_fn=lambda track_id, arm_index=arm_index, camera_name=camera_name:
                    _point_key(arm_index, camera_name, track_id),
                T_camera_imu=camera.T_cam_imu, model=camera.model, tracks=tracks,
                sigma_px=float(frontend_cfg.rear_sigma_px),
                sigma_per_radius_px=poster.corners.sigma_per_radius_px)


def lm_parameters(joint: JointGraph, *, warm: gtsam.Values | None, initial_lambda: float | None, maximum_iterations: int | None) -> gtsam.LevenbergMarquardtParams:
    """LM 设置、热启动初值（就地写入 values）与保持稀疏的消元顺序。"""
    values = joint.values
    solver = gtsam.LevenbergMarquardtParams()
    solver.setMaxIterations(maximum_iterations or joint.arms[0].fusion_parameters.lm_iterations)
    # Match specialist's accepted-step stopping rule. Once the joint graph
    # improves by less than this fraction, further native LM iterations add
    # cost without changing the accepted state materially.
    solver.setRelativeErrorTol(_LM_RELATIVE_ERROR_TOL)
    if initial_lambda is not None:
        solver.setlambdaInitial(max(solver.getlambdaLowerBound(), min(solver.getlambdaUpperBound(), initial_lambda)))
    if warm is not None:
        for key in values.keys():
            if warm.exists(key):
                kind = chr(gtsam.Symbol(key).chr())
                value = (warm.atPose3(key) if kind in ('x', 'l', 't') else warm.atConstantBias(key) if kind == 'b'
                         else warm.atPoint3(key) if kind == 'p' else warm.atVector(key))
                values.update(key, value)
    solver.setOrderingType('METIS')
    return solver


def optimize_graph(graph: gtsam.NonlinearFactorGraph, values: gtsam.Values, solver: gtsam.LevenbergMarquardtParams, progress: SolverProgress | None):
    if progress is not None:
        started = time.monotonic()

        def iteration_hook(iteration, error_before, error_after):
            progress('iteration', iteration=int(iteration) + 1, error_before=float(error_before),
                     error_after=float(error_after), elapsed_s=time.monotonic() - started)

        solver.iterationHook = iteration_hook
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, values, solver)
    return optimizer.optimize(), optimizer


def board_pose_prior(board_seed: np.ndarray, gravity: np.ndarray, refine_tilt: bool):
    pose = gtsam.Pose3(board_seed)
    if not refine_tilt:
        return gtsam.NonlinearEqualityPose3(_BOARD_KEY, pose)
    # Specialist's reference-anchor gauge. PriorFactorPose3 uses local rotation
    # coordinates, so express the world vertical in the seed board frame.
    vertical = pose.rotation().matrix().T @ gravity
    vertical /= np.linalg.norm(vertical)
    yaw = np.outer(vertical, vertical)
    covariance = np.zeros((6, 6))
    # Standard deviations of 1000 rad for tilt, 0.0001 rad for yaw and 0.0001 m for translation.
    covariance[:3, :3] = 1e6 * (np.eye(3) - yaw) + 1e-8 * yaw
    covariance[3:, 3:] = 1e-8 * np.eye(3)
    return gtsam.PriorFactorPose3(_BOARD_KEY, pose, gtsam.noiseModel.Gaussian.Covariance(covariance))


def graph_indices(arm_input):
    # Freeze this set BEFORE culling so an X/V/B key keeps its physical time
    # through every warm-started solve, even when observations are removed.
    nodes = [select_keyframes(arm_input.times_s, arm_input.seed_poses, arm_input.parameters),
             arm_input.tag_indices, arm_input.base_tag_indices]
    nodes += [np.asarray(track['node_indices']) for track in arm_input.natural_tracks]
    return np.unique(np.concatenate(nodes)).astype(int)


def graph_input(arm_input, indices):
    holdout_nodes = (None if arm_input.holdout_prior_nodes is None else
                     np.searchsorted(indices, arm_input.holdout_prior_nodes))
    barrier_indices = (None if arm_input.depth_barrier_indices is None else
                       np.searchsorted(indices, arm_input.depth_barrier_indices))
    return replace(arm_input, times_s=arm_input.times_s[indices], seed_poses=arm_input.seed_poses[indices],
        seed_velocities=None if arm_input.seed_velocities is None else arm_input.seed_velocities[indices],
        tag_indices=np.searchsorted(indices, arm_input.tag_indices),
        base_tag_indices=np.searchsorted(indices, arm_input.base_tag_indices),
        holdout_prior_nodes=holdout_nodes,
        depth_barrier_indices=barrier_indices,
        observation=replace(arm_input.observation, natural_tracks=tuple(
            dict(track, node_indices=np.searchsorted(indices, track['node_indices']))
            for track in arm_input.natural_tracks)))
