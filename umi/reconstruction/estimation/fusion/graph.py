"""构建并优化独立录像分段融合 GTSAM 图，提供视觉因子与 Jacobian 自检。

算法主线（`optimize_fused_trajectory()` 入口）：
1. 初始化视觉段变量（`_VisualFactors`）：按 `SEGMENT_SYMBOLS`（rear: `m/n/o/u`，front: `p/q/r/w`，分别对应
   对数尺度 $\\ln s$、旋转 $R$、平移 $t$、纯旋转段姿态 $R_{\\text{rot}}$）与杠杆臂先验插入图节点。
2. 挂载惯性链与视觉因子：连续观测挂载带尺度或纯旋转视觉因子，跨分段挂载连续性因子。
3. 可选零速约束（`_detect_zero_velocity_frames()` + `_confirm_visual_stationarity()`）：IMU 静止窗口须经前镜头确认。
4. 分阶段 LM 优化（`_run_lm_optimizer()`）与可选数值 Jacobian 校验。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable

import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, V, X
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation as Rot

from umi.config import parameter_models
from umi.core.frame import output_frame_rate
from umi.reconstruction.estimation.fusion.alignment import AlignmentResult
from umi.reconstruction.estimation.fusion.models import MapAnchor, MapPlacements, PoseAnchor
from umi.reconstruction.estimation.fusion.factors import (
    make_lens_map_residual_factor,
    make_rotation_only_factor,
    verify_factor_jacobians,
)
from umi.reconstruction.estimation.map_information import map_factor_covariance

class FusionSymbolSpace:
    """独立录像融合 GTSAM 变量前缀唯一定义：分段放置、纯旋转段与镜头杠杆臂。"""

    SEGMENT_SYMBOLS = {"rear": ("m", "n", "o", "u"), "front": ("p", "q", "r", "w")}
    REAR_LEVER_KEY = gtsam.symbol("l", 0)
    FRONT_LEVER_KEY = gtsam.symbol("k", 0)

    @classmethod
    def segment_keys(cls, lens: str, segment_id: int) -> tuple[int, int, int]:
        """返回 (log_scale_key, rotation_key, translation_key)。"""
        symbols = cls.SEGMENT_SYMBOLS[lens]
        return tuple(gtsam.symbol(symbol, segment_id) for symbol in symbols[:3])

    @classmethod
    def rotation_chain_key(cls, lens: str, chain_id: int) -> int:
        return gtsam.symbol(cls.SEGMENT_SYMBOLS[lens][3], chain_id)

    @classmethod
    def lever_key(cls, lens: str) -> int:
        return cls.FRONT_LEVER_KEY if lens == "front" else cls.REAR_LEVER_KEY


SEGMENT_SYMBOLS = FusionSymbolSpace.SEGMENT_SYMBOLS
REAR_LEVER_KEY = FusionSymbolSpace.REAR_LEVER_KEY
FRONT_LEVER_KEY = FusionSymbolSpace.FRONT_LEVER_KEY
_ZUPT_MAXIMUM_VISUAL_DISPLACEMENT_M = .004
_ZUPT_MAXIMUM_VISUAL_ROTATION_DEG = .5
_LM_RELATIVE_ERROR_TOL = 1e-4


def segment_variable_keys(lens: str, segment_id: int):
    return FusionSymbolSpace.segment_keys(lens, segment_id)


def _detect_zero_velocity_frames(video_times_s: np.ndarray, imu_video_times_s: np.ndarray,
                                 gyro: np.ndarray, acc: np.ndarray, initial_gyro_bias: np.ndarray,
                                 parameters) -> np.ndarray:
    """Detect video frames whose surrounding IMU window is static."""
    stationary = np.zeros(len(video_times_s), dtype=bool)
    gyro_norm = np.linalg.norm(gyro - initial_gyro_bias, axis=1)
    acc_norm = np.linalg.norm(acc, axis=1)
    for frame_index, video_time_s in enumerate(video_times_s):
        start = np.searchsorted(imu_video_times_s, video_time_s - parameters.half_window_s)
        end = np.searchsorted(imu_video_times_s, video_time_s + parameters.half_window_s)
        if (end - start > parameters.minimum_samples
                and gyro_norm[start:end].max() < parameters.maximum_gyro_rad_s
                and acc_norm[start:end].std() < parameters.maximum_acc_norm_std_m_s2):
            stationary[frame_index] = True
    return stationary


def _confirm_visual_stationarity(aligned: AlignmentResult, placements: MapPlacements,
                                 candidates: np.ndarray, half_window_s: float,
                                 frame_rate_hz: float) -> tuple[np.ndarray, int]:
    """Confirm IMU candidates with observed motion inside one metric front ORB chain."""
    times = aligned.video_times_s
    confirmed = np.zeros(len(times), dtype=bool)
    candidate_frames = np.flatnonzero(candidates)
    if not len(candidate_frames):
        return confirmed, 0

    lens = aligned.lenses['front']
    chain_for_frame = np.full(len(times), -1, dtype=int)
    positions = np.empty((len(times), 3))
    quaternions = np.empty((len(times), 4))
    for chain_id, placement in placements.chains['front'].items():
        if placement['kind'] != 'full':
            continue
        start, end = lens['chains'][chain_id]
        observations = [lens['obs'][k] for k in range(start, end + 1)]
        centers, rotations = (np.stack(values) for values in zip(*observations))
        frames = slice(start, end + 1)
        # Convert camera centers to metric IMU origins in the map axes.
        # A constant world rotation and translation cannot change the window motion.
        positions[frames] = placement['s'] * centers + rotations @ lens['lever']
        quaternions[frames] = Rot.from_matrix(rotations).as_quat()
        chain_for_frame[frames] = chain_id

    first = np.searchsorted(times, times[candidate_frames] - half_window_s + 1e-9, side='right') - 1
    last = np.searchsorted(times, times[candidate_frames] + half_window_s - 1e-9)
    timestamp_gaps = np.r_[0, np.cumsum(np.diff(times) > 1.5 / frame_rate_hz + 1e-9)]
    min_rotation_dot = np.cos(np.radians(_ZUPT_MAXIMUM_VISUAL_ROTATION_DEG * .5))
    covered = 0
    for frame, start, end in zip(candidate_frames, first, last):
        if (start < 0 or end >= len(times) or start >= end
                or chain_for_frame[start] < 0 or chain_for_frame[start] != chain_for_frame[end]
                or timestamp_gaps[start] != timestamp_gaps[end]):
            continue
        if (times[frame] - half_window_s < aligned.imu_video_times_s[0] - 1e-9
                or times[frame] + half_window_s > aligned.imu_video_times_s[-1] + 1e-9):
            continue
        covered += 1
        window = slice(start, end + 1)
        q = quaternions[window]
        confirmed[frame] = (np.all(pdist(positions[window]) <= _ZUPT_MAXIMUM_VISUAL_DISPLACEMENT_M)
                            and np.all(np.abs(q @ q.T) >= min_rotation_dot))
    return confirmed, covered


def _preintegrate_between(imu_video_times_s: np.ndarray, acc: np.ndarray, gyro: np.ndarray,
                          preintegration_parameters, start_time_s: float, end_time_s: float,
                          bias: gtsam.imuBias.ConstantBias):
    """Integrate IMU samples over one graph edge's time interval."""
    preintegrated = gtsam.PreintegratedCombinedMeasurements(preintegration_parameters, bias)
    start_index = np.searchsorted(imu_video_times_s, start_time_s)
    end_index = np.searchsorted(imu_video_times_s, end_time_s)
    previous_time_s = start_time_s
    for sample_index in range(max(start_index - 1, 0), min(end_index + 1, len(imu_video_times_s))):
        next_time_s = min(imu_video_times_s[sample_index + 1], end_time_s) \
            if sample_index + 1 < len(imu_video_times_s) else end_time_s
        duration_s = next_time_s - max(previous_time_s, imu_video_times_s[sample_index])
        if duration_s > 0:
            preintegrated.integrateMeasurement(acc[sample_index], gyro[sample_index], duration_s)
        previous_time_s = next_time_s
        if next_time_s >= end_time_s:
            break
    return preintegrated


def _initialize_segment_factors(graph, initial_values, lenses, chain_placements, chain_groups,
                                segments, fusion_parameters, world_anchor):
    """Insert segment variables, priors, and rotation-chain seeds."""
    segment_for_frame = {lens: {} for lens in lenses}
    for lens in lenses:
        for segment in segments[lens]:
            placement = chain_placements[lens][segment['chain']]
            scale_key, rotation_key, translation_key = segment_variable_keys(lens, segment['sid'])
            log_scale = np.array([np.log(placement['s'])])
            rotation = gtsam.Rot3(placement['R'])
            translation = np.array(placement['t'], float)
            initial_values.insert(scale_key, log_scale)
            initial_values.insert(rotation_key, rotation)
            initial_values.insert(translation_key, translation)
            for frame_index in range(segment['k0'], segment['k1'] + 1):
                segment_for_frame[lens][frame_index] = segment['sid']

            is_gauge_segment = (isinstance(world_anchor, MapAnchor)
                                and lens == world_anchor.lens and segment['chain'] == world_anchor.chain)
            rotation_sigma = (fusion_parameters.gauge_rotation_sigma_rad
                              if is_gauge_segment else fusion_parameters.rotation_prior_sigma_rad)
            translation_sigma = (fusion_parameters.gauge_position_sigma_m
                                 if is_gauge_segment else fusion_parameters.position_prior_sigma_m)
            graph.add(gtsam.PriorFactorVector(
                scale_key,
                log_scale,
                gtsam.noiseModel.Isotropic.Sigma(1, fusion_parameters.scale_prior_sigma),
            ))
            graph.add(gtsam.PriorFactorRot3(
                rotation_key,
                rotation,
                gtsam.noiseModel.Isotropic.Sigma(3, rotation_sigma),
            ))
            graph.add(gtsam.PriorFactorVector(
                translation_key,
                translation,
                gtsam.noiseModel.Isotropic.Sigma(3, translation_sigma),
            ))

        for chain_id, placement in chain_placements[lens].items():
            if placement['kind'] == 'rot':
                initial_values.insert(
                    FusionSymbolSpace.rotation_chain_key(lens, chain_id),
                    gtsam.Rot3(placement['R']),
                )
        for member_chain, leader_chain in chain_groups[lens].items():
            leader_start = lenses[lens]['chains'][leader_chain][0]
            leader_segment_id = segment_for_frame[lens][leader_start]
            chain_start, chain_end = lenses[lens]['chains'][member_chain]
            for frame_index in range(chain_start, chain_end + 1):
                segment_for_frame[lens][frame_index] = leader_segment_id
    return segment_for_frame


class _VisualFactors:
    """Own map variables, per-lens noise and the visual factors added at each node."""

    def __init__(self, graph, values, aligned, placements, parameters, log):
        self.graph = graph
        self.lenses = aligned.lenses
        self.placements = placements
        self.parameters = parameters
        self.hub = gtsam.noiseModel.mEstimator.Huber.Create(parameters.huber)
        self.map_noise = {}
        self.position_sigmas = _lens_position_sigmas(self.lenses, placements.chains, aligned.estimates, parameters)
        log('lens_pos_sigma_mm', {lens: round(1e3 * sigma, 2) for lens, sigma in self.position_sigmas.items()}, flush=True)
        self.rotation_sigma = np.radians(parameters.visual_rotation_sigma_deg)
        self.rotation_noise = gtsam.noiseModel.Robust.Create(
            self.hub, gtsam.noiseModel.Isotropic.Sigma(3, self.rotation_sigma))
        self.segment_for_frame = _initialize_segment_factors(
            graph, values, self.lenses, placements.chains, placements.groups,
            placements.segments, parameters, placements.world_anchor)
        self.use_rear_lever = _add_lever_priors(graph, values, self.lenses, placements.segments, parameters.lever_sigma_m)
        self.observation_counts = dict.fromkeys(self.lenses, 0)
        self.rotation_counts = dict.fromkeys(self.lenses, 0)

    def index_chains(self):
        self.chain_for_frame = {
            lens: {frame: chain for chain, (start, end) in enumerate(config['chains'])
                   for frame in range(start, end + 1)}
            for lens, config in self.lenses.items()
        }

    def add_frame(self, frame_index: int) -> None:
        for lens, configuration in self.lenses.items():
            observation = configuration['obs'].get(frame_index)
            if observation is not None:
                self._add_observation(lens, configuration, frame_index, observation)

    def _add_observation(self, lens, lens_configuration, frame_index, observation):
        segment_id = self.segment_for_frame[lens].get(frame_index)
        pixel_position, camera_rotation = observation
        body_rotation = camera_rotation @ lens_configuration['R_CI']
        if segment_id is not None:
            scale_key, rotation_key, translation_key = segment_variable_keys(lens, segment_id)
            lever_key = REAR_LEVER_KEY if lens == 'rear' else None
            covariance = lens_configuration.get('pixel_covariances', {}).get(frame_index)
            chain_name = self.placements.segments[lens][segment_id]['chain']
            initial_scale = self.placements.chains[lens][chain_name]['s']
            noise_key = (lens, segment_id)
            if noise_key not in self.map_noise:
                self.map_noise[noise_key] = gtsam.noiseModel.Robust.Create(
                    self.hub,
                    gtsam.noiseModel.Diagonal.Sigmas(np.array(
                        [self.rotation_sigma] * 3
                        + [self.position_sigmas[lens] / initial_scale] * 3
                    )),
                )
            noise = self.map_noise[noise_key]
            if covariance is not None:
                transported = map_factor_covariance(covariance, camera_rotation, lens_configuration['R_CI'],
                                                    lens_configuration['lever'], initial_scale)
                noise = gtsam.noiseModel.Robust.Create(self.hub, gtsam.noiseModel.Gaussian.Covariance(transported))
            self.graph.add(make_lens_map_residual_factor(
                noise,
                X(frame_index),
                scale_key,
                rotation_key,
                translation_key,
                lever_key,
                pixel_position,
                body_rotation,
                camera_rotation,
                lens_configuration['lever'],
            ))
            self.observation_counts[lens] += 1
            return
        chain_index = self.chain_for_frame[lens].get(frame_index)
        lens_chain_placements = self.placements.chains[lens]
        if (chain_index is not None
                and chain_index in lens_chain_placements
                and lens_chain_placements[chain_index]['kind'] == 'rot'):
            self.graph.add(make_rotation_only_factor(
                self.rotation_noise,
                X(frame_index),
                FusionSymbolSpace.rotation_chain_key(lens, chain_index),
                body_rotation,
            ))
            self.rotation_counts[lens] += 1


def _run_lm_optimizer(graph, initial_values, nodes, maximum_iterations, *, log, stage):
    """Eliminate consecutive inertial states before shared map and board variables."""
    optimization_started_s = time.time()
    optimizer_parameters = gtsam.LevenbergMarquardtParams()
    optimizer_parameters.setMaxIterations(maximum_iterations)
    optimizer_parameters.setRelativeErrorTol(_LM_RELATIVE_ERROR_TOL)
    ordering = gtsam.Ordering()
    inertial_keys = [key for node in nodes for key in (X(node), V(node), B(node))]
    inertial_key_set = set(inertial_keys)
    for key in inertial_keys:
        ordering.push_back(key)
    for key in initial_values.keys():
        if key not in inertial_key_set:
            ordering.push_back(key)
    optimizer_parameters.setOrdering(ordering)

    def log_iteration(iteration, before, after):
        log('fusion_lm_iteration', dict(stage=stage, iteration=iteration, error_before=before, error_after=after,
                                       elapsed_s=round(time.time() - optimization_started_s, 3)), flush=True)

    optimizer_parameters.iterationHook = log_iteration
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial_values, optimizer_parameters)
    initial_error = optimizer.error()
    optimized_values = optimizer.optimize()
    optimization_finished_s = time.time()
    return dict(
        values=optimized_values,
        started_s=optimization_started_s,
        finished_s=optimization_finished_s,
        initial_error=initial_error,
        final_error=optimizer.error(),
        iterations=optimizer.iterations(),
    )


def _build_optimization_evidence(optimization, nodes, observation_counts, rotation_counts,
                                 zupt_frame_count, lenses, rear_lever_enabled,
                                 effective_parameters, factor_parameters):
    """Build the stable evidence schema emitted with an optimized graph."""
    optimized_values = optimization['values']
    evidence = dict(
        obs=observation_counts,
        rot_only_obs=rotation_counts,
        cont_factors=dict.fromkeys(lenses, 0),
        zupt_frames=zupt_frame_count,
        nodes=len(nodes),
        rear_lever_final=(optimized_values.atVector(REAR_LEVER_KEY).round(4).tolist()
                          if rear_lever_enabled else None),
        front_lever_prior=lenses['front']['lever'].round(4).tolist(),
        front_lever_final=None,
        ba_final=optimized_values.atConstantBias(B(nodes[-1])).accelerometer().round(4).tolist(),
        graph_error_init=optimization['initial_error'],
        graph_error_final=optimization['final_error'],
        optimizer=dict(elimination_order='temporal_inertial_then_shared', relative_error_tol=_LM_RELATIVE_ERROR_TOL),
        effective_parameters=effective_parameters,
        params=factor_parameters,
    )
    return evidence


@dataclass(frozen=True)
class TrajectoryOptimizationResult:
    values: gtsam.Values
    nodes: list[int]
    integrate_between: Callable
    evidence: dict
    timing_s: dict
    optimization_finished_s: float
    node_times: dict | None = None


def optimize_fused_trajectory(aligned: AlignmentResult, placements: MapPlacements,
                              parameters: parameter_models.ReconstructionParameters, *, log=print, poster=None,
                              warm_start=None, confirm_zupt_visually=False) -> TrajectoryOptimizationResult:
    """按时间构建惯性链并联合优化地图和海报约束。"""
    fusion, zupt_parameters = parameters.fusion, parameters.shared.zupt
    frame_step = parameters.recording.video.frame_step
    frame_rate = float(output_frame_rate(frame_step))
    frame_count = len(aligned.video_times_s)
    graph = gtsam.NonlinearFactorGraph()
    initial = gtsam.Values()
    bias = gtsam.imuBias.ConstantBias(aligned.estimates[aligned.initial_lens]['ba'], aligned.initial_gyro_bias)
    _add_pose_anchor(graph, placements.world_anchor, fusion)
    visual = _VisualFactors(graph, initial, aligned, placements, fusion, log)
    graph.add(gtsam.PriorFactorConstantBias(
        B(0), bias, gtsam.noiseModel.Diagonal.Sigmas(np.array(
            [fusion.acc_bias_prior_sigma] * 3 + [fusion.gyro_bias_prior_sigma] * 3))))

    nodes = list(range(0, frame_count, fusion.node_stride))
    if nodes[-1] != frame_count - 1:
        nodes.append(frame_count - 1)
    build_started_s = time.time()
    velocities = placements.initial_velocities
    if velocities is None:
        positions = np.array([placements.initial_imu_poses[frame][1] for frame in range(frame_count)])
        velocities = np.gradient(positions, 1.0 / frame_rate, axis=0)
    graph.add(gtsam.PriorFactorVector(
        V(0), velocities[0], gtsam.noiseModel.Isotropic.Sigma(3, fusion.velocity_prior_sigma_m_s)))
    stationary, zupt_evidence = _add_zupt_factors(
        graph, aligned, placements, nodes, zupt_parameters, frame_rate, confirm_zupt_visually, log)
    if poster is None and zupt_parameters.enabled:
        velocities[stationary] = 0.0

    visual.index_chains()
    preintegration = _preintegration_parameters(fusion)

    def integrate_between(start_time_s, end_time_s, bias):
        return _preintegrate_between(aligned.imu_video_times_s, aligned.acc, aligned.gyro,
                                     preintegration, start_time_s, end_time_s, bias)

    node_times, poster_seeds = None, None
    if poster is not None:
        nodes, node_times, poster_seeds = _poster_seeds(poster, nodes, aligned.video_times_s)
    _add_temporal_factors(graph, initial, nodes, aligned.video_times_s if node_times is None else node_times,
                          visual, placements.initial_imu_poses, velocities, poster_seeds, bias, integrate_between)
    if poster is not None:
        poster.add_factors(graph, initial)
        if warm_start is not None:
            warm_start.apply(initial, node_times)

    stationary_count = int(stationary.sum())
    log('graph', dict(factors=graph.size(), lens=visual.observation_counts, rot_only=visual.rotation_counts,
                      zupt_frames=stationary_count), flush=True)
    optimization = _run_lm_optimizer(graph, initial, nodes, fusion.lm_iterations,
                                     log=log, stage='poster' if poster is not None else 'baseline')
    evidence = _build_optimization_evidence(
        optimization, nodes, visual.observation_counts, visual.rotation_counts,
        stationary_count, visual.lenses, visual.use_rear_lever,
        effective_parameters=dict(video=dict(frame_step=frame_step),
                                  fusion=asdict(fusion), zupt=asdict(zupt_parameters)),
        factor_parameters=_factor_evidence(parameters, visual, nodes))
    if zupt_evidence is not None:
        evidence['zupt_confirmation'] = zupt_evidence
    if poster is not None:
        evidence['environment_poster'] = _measure_poster(poster, optimization, node_times, warm_start, log)
    return TrajectoryOptimizationResult(
        optimization['values'], nodes, integrate_between, evidence,
        dict(build=round(optimization['started_s'] - build_started_s, 1),
             optimise=round(optimization['finished_s'] - optimization['started_s'], 1),
             lm_iterations=optimization['iterations']),
        optimization['finished_s'], node_times)


def _add_pose_anchor(graph, world_anchor, fusion):
    if isinstance(world_anchor, PoseAnchor):
        pose = world_anchor.T_world_imu_at_start
        graph.add(gtsam.PriorFactorPose3(
            X(0), gtsam.Pose3(gtsam.Rot3(pose[:3, :3]), pose[:3, 3]),
            gtsam.noiseModel.Diagonal.Sigmas(np.r_[
                np.repeat(fusion.gauge_rotation_sigma_rad, 3), np.repeat(fusion.gauge_position_sigma_m, 3)])))


def _add_zupt_factors(graph, aligned, placements, nodes, parameters, frame_rate, confirm_visually, log):
    if not parameters.enabled:
        return np.zeros(len(aligned.video_times_s), bool), None
    stationary = _detect_zero_velocity_frames(aligned.video_times_s, aligned.imu_video_times_s,
                                              aligned.gyro, aligned.acc, aligned.initial_gyro_bias, parameters)
    evidence = None
    if confirm_visually:
        imu_candidates = int(stationary.sum())
        stationary, covered = _confirm_visual_stationarity(
            aligned, placements, stationary, parameters.half_window_s, frame_rate)
        evidence = dict(policy='imu_and_front_orb', imu_candidate_frames=imu_candidates,
                        visual_covered_frames=covered, confirmed_frames=int(stationary.sum()),
                        factor_nodes=int(stationary[nodes].sum()),
                        maximum_visual_displacement_m=_ZUPT_MAXIMUM_VISUAL_DISPLACEMENT_M,
                        maximum_visual_rotation_deg=_ZUPT_MAXIMUM_VISUAL_ROTATION_DEG)
        log('zupt_confirmation', evidence, flush=True)
    for frame in nodes:
        if stationary[frame]:
            graph.add(gtsam.PriorFactorVector(V(frame), np.zeros(3),
                                              gtsam.noiseModel.Isotropic.Sigma(3, parameters.velocity_sigma_m_s)))
    return stationary, evidence


def _add_temporal_factors(graph, initial, nodes, times, visual, initial_poses, velocities, poster_seeds, bias,
                          integrate_between):
    for index, frame in enumerate(nodes):
        visual.add_frame(frame)
        if poster_seeds is None:
            rotation, position = initial_poses[frame]
            pose = gtsam.Pose3(gtsam.Rot3(rotation), gtsam.Point3(*position))
            velocity = velocities[frame]
        else:
            pose, velocity = poster_seeds[frame]
        initial.insert(X(frame), pose)
        initial.insert(V(frame), velocity)
        initial.insert(B(frame), bias)
        if index + 1 < len(nodes):
            following = nodes[index + 1]
            integrated = integrate_between(times[frame], times[following], bias)
            graph.add(gtsam.CombinedImuFactor(X(frame), V(frame), X(following), V(following), B(frame), B(following),
                                              integrated))


def _factor_evidence(parameters, visual, nodes):
    fusion = parameters.fusion
    covariance_frames = visual.lenses['front'].get('pixel_covariances', {})
    return dict(
        node_stride=fusion.node_stride,
        front_pixel_weighted_factors=sum(
            frame in visual.segment_for_frame['front'] and frame in covariance_frames for frame in nodes),
        acc_noise=fusion.acc_noise, gyro_noise=fusion.gyro_noise, acc_rw=fusion.acc_bias_rw,
        pos_sigma=fusion.position_sigma_m, lens_pos_sigma=visual.position_sigmas,
        zupt=parameters.shared.zupt.enabled, lever_sigma=fusion.lever_sigma_m)


def _measure_poster(poster, optimization, node_times, warm_start, log):
    from umi.reconstruction.estimation.fusion.poster import PosterCullRequest, PosterWarmStart

    log('poster_lm', dict(warm_started=warm_start is not None, iterations=optimization['iterations'],
                         elapsed_s=round(optimization['finished_s'] - optimization['started_s'], 2)), flush=True)
    try:
        return poster.measure(optimization['values'], optimization['initial_error'], optimization['final_error'])
    except PosterCullRequest as request:
        request.warm_start = PosterWarmStart(optimization['values'], node_times)
        raise


def _preintegration_parameters(fusion_parameters):
    """GTSAM 组合预积分参数：重力向下，噪声与零偏随机游走按配置取平方作协方差。"""
    parameters = gtsam.PreintegrationCombinedParams.MakeSharedU(fusion_parameters.gravity_m_s2)
    parameters.setAccelerometerCovariance(np.eye(3) * fusion_parameters.acc_noise ** 2)
    parameters.setGyroscopeCovariance(np.eye(3) * fusion_parameters.gyro_noise ** 2)
    parameters.setIntegrationCovariance(np.eye(3) * fusion_parameters.integration_covariance)
    parameters.setBiasAccCovariance(np.eye(3) * fusion_parameters.acc_bias_rw ** 2)
    parameters.setBiasOmegaCovariance(np.eye(3) * fusion_parameters.gyro_bias_rw ** 2)
    return parameters


def _lens_position_sigmas(lenses, chain_placements, alignment_estimates, fusion_parameters) -> dict:
    """按各镜头对齐 RMS 相对最小者放大位置标准差。"""
    position_sigma_m = fusion_parameters.position_sigma_m
    full_lenses = [lens_name for lens_name in lenses if any(placement["kind"] == "full" for placement in chain_placements[lens_name].values()) and alignment_estimates[lens_name] is not None]
    rms_min = min(alignment_estimates[lens_name]["pos_rms"] for lens_name in full_lenses) if full_lenses else 1.0
    return {
        lens: (position_sigma_m * max(1.0, alignment_estimates[lens]["pos_rms"] / rms_min)
               if lens in full_lenses else position_sigma_m)
        for lens in lenses
    }


def _add_lever_priors(graph, init, lenses, segments, lever_sigma_m: float) -> bool:
    """环境镜头参与位置融合时优化其杆臂并加入初值先验。"""
    use_rear_lever = any(segments["rear"])
    if use_rear_lever:
        lever = lenses["rear"]["lever"].astype(float)
        init.insert(REAR_LEVER_KEY, lever)
        graph.add(gtsam.PriorFactorVector(REAR_LEVER_KEY, lever, gtsam.noiseModel.Isotropic.Sigma(3, lever_sigma_m)))
    return use_rear_lever


def _poster_seeds(poster, nodes, video_times_s):
    """海报约束：补充观测时刻节点，并以基线轨迹在节点时刻的位姿与速度作初值。"""
    from umi.core.geometry import resample_pose_series
    nodes, node_times = poster.augment_nodes(nodes, video_times_s)
    query = np.array([node_times[frame_index] for frame_index in nodes])
    seed = poster.trajectory_seed
    poses = resample_pose_series(seed.video_times_s, seed.T_world_imu, query)
    velocities = np.column_stack([np.interp(query, seed.video_times_s, seed.velocities[:, axis_index])
                                   for axis_index in range(3)])
    seeds = {frame_index: (gtsam.Pose3(pose), velocity)
             for frame_index, pose, velocity in zip(nodes, poses, velocities)}
    return nodes, node_times, seeds


__all__ = [
    'FRONT_LEVER_KEY',
    'FusionSymbolSpace',
    'REAR_LEVER_KEY',
    'SEGMENT_SYMBOLS',
    'TrajectoryOptimizationResult',
    'make_lens_map_residual_factor',
    'make_rotation_only_factor',
    'optimize_fused_trajectory',
    'segment_variable_keys',
    'verify_factor_jacobians',
]
