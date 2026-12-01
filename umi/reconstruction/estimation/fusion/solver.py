"""独立录像融合入口：对齐 → 地图段放置 → 优化 → 全帧率恢复。

阶段间显式传递 AlignmentResult、MapPlacements、TrajectoryOptimizationResult。
算法内部只使用视频秒；文件时间与序列化由 data.py 处理。
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, V, X
from scipy.spatial.transform import Rotation as Rot

from umi.config import parameter_models
from umi.perception.poster.geometry import PosterGeometryError
from umi.reconstruction.estimation.conditional_inertial import (
    ConditionalInertialError,
    InertialState,
    solve_fixed_endpoints,
)
from umi.reconstruction.estimation.constraint_quality import (
    assess_required_poster_support,
    frame_constraints,
    scale_consistency,
)
from umi.reconstruction.estimation.fixed_map.geometry import gravity_rotation
from umi.reconstruction.estimation.fusion.alignment import (
    AlignmentError,
    AlignmentResult,
    align_recording,
)
from umi.reconstruction.estimation.fusion.models import (
    FusionInputs,
    FusionSolution,
    LensView,
    MapAnchor,
    MapPlacements,
    PoseAnchor,
    TrajectorySeed,
    retime_rear,
)
from umi.reconstruction.estimation.fusion.graph import (
    FusionSymbolSpace,
    TrajectoryOptimizationResult,
    optimize_fused_trajectory,
)
from umi.reconstruction.estimation.fusion.poster_solve import solve_poster_graph
from umi.reconstruction.estimation.so3 import rotation_log


def solve(inputs: FusionInputs, parameters: parameter_models.ReconstructionParameters, *, log=print,
          use_rear: bool = False, tag_fusion_enabled: bool = False,
          maximum_position_support_gap_s: float | None = None,
          refine_initialization=False, confirm_zupt_visually=False,
          progress: Callable[[str], None] | None = None) -> FusionSolution:
    if progress is None:
        progress = lambda message: None
    if tag_fusion_enabled and inputs.poster is None:
        raise ValueError('启用独立海报融合需要布局、原始角点和完整 rear 标定')
    rear = inputs.rear_camera or (inputs.poster.measured if inputs.poster is not None else None)
    if inputs.rear_camera is not None and inputs.poster is not None:
        from umi.infra.provenance import canonical_hash
        fields = ('fx', 'fy', 'cx', 'cy', 'k', 'p', 'q_xyzw', 'cam_time_offset_ns', 'resolution', 'camera_type')
        if canonical_hash({k: rear[k] for k in fields}) != canonical_hash({k: inputs.poster.measured[k] for k in fields}):
            raise ValueError('海报与地图定位的 rear 标定不一致')
    if rear is not None:
        inputs = retime_rear(inputs, rear)
    allow_poster_seed = tag_fusion_enabled and not use_rear and inputs.video_times_s is not None
    progress('融合阶段 · 尺度、重力与初值')
    aligned = align_recording(inputs, parameters, log=log, use_rear=use_rear,
                              refine_initialization=refine_initialization,
                              require_usable=not allow_poster_seed)
    return _solve_aligned(inputs, aligned, parameters, log=log, progress=progress,
                          tag_fusion_enabled=tag_fusion_enabled,
                          maximum_position_support_gap_s=maximum_position_support_gap_s,
                          confirm_zupt_visually=confirm_zupt_visually)


@dataclass(frozen=True)
class _FusionInitialization:
    aligned: AlignmentResult
    placements: MapPlacements
    seed: TrajectorySeed
    baseline: FusionSolution | None = None


def _solve_aligned(inputs, aligned, parameters, *, log, progress, tag_fusion_enabled,
                   maximum_position_support_gap_s, confirm_zupt_visually):
    initial = _initialize_fusion(inputs, aligned, parameters, log=log, progress=progress,
                                 maximum_position_support_gap_s=maximum_position_support_gap_s,
                                 confirm_zupt_visually=confirm_zupt_visually)
    if inputs.poster is None and initial.baseline is not None:
        return initial.baseline

    progress('融合阶段 · 海报联合求解')
    poster = solve_poster_graph(inputs, initial.aligned, initial.placements, initial.seed, parameters, log=log,
                                tag_fusion_enabled=tag_fusion_enabled, confirm_zupt_visually=confirm_zupt_visually)
    if poster.optimized is None:
        if initial.baseline is None:
            raise PosterGeometryError('海报初始化后，联合图可用观测不足', metrics=poster.evidence)
        progress('融合阶段 · 恢复与验收（使用 ORB + IMU 基线）')
        return replace(initial.baseline, evidence=dict(initial.baseline.evidence, environment_poster=poster.evidence))

    progress('融合阶段 · 恢复与验收')
    return _recover_poster_solution(initial, poster.optimized, parameters,
                                    maximum_position_support_gap_s=maximum_position_support_gap_s)


def _initialize_fusion(inputs, aligned, parameters, *, log, progress,
                        maximum_position_support_gap_s, confirm_zupt_visually) -> _FusionInitialization:
    if aligned.initial_lens is None:
        from umi.reconstruction.estimation.fusion.poster_initialization import estimate_poster_seed, use_poster_seed

        progress('融合初值 · 海报 + IMU')
        audit = {}
        try:
            poster_seed = estimate_poster_seed(inputs, parameters, audit, video_times_s=aligned.video_times_s,
                                               maximum_position_support_gap_s=maximum_position_support_gap_s)
        except ValueError as error:
            audit.update(status='rejected', reason=str(error))
            log('poster_initialization', audit, flush=True)
            raise AlignmentError(dict(aligned.diagnostics, poster_initialization=audit)) from error
        aligned = use_poster_seed(aligned, poster_seed)
        log('poster_initialization', poster_seed.diagnostics, flush=True)
        placements = _place_maps_from_poster(aligned, poster_seed, parameters, log=log)
        return _FusionInitialization(aligned, placements, poster_seed.trajectory)

    progress('融合初值 · ORB + IMU 基线')
    placements = place_maps(aligned, parameters, log=log)
    optimized = optimize_fused_trajectory(aligned, placements, parameters, log=log,
                                          confirm_zupt_visually=confirm_zupt_visually)
    if inputs.poster is None:
        progress('融合阶段 · 恢复与验收')
    baseline = recover_trajectory(aligned, placements, optimized, parameters)
    seed = TrajectorySeed(baseline.video_times_s, baseline.T_world_imu, baseline.velocities)
    return _FusionInitialization(aligned, placements, seed, baseline)


def _recover_poster_solution(initial, optimized, parameters, *, maximum_position_support_gap_s=None) -> FusionSolution:
    result = recover_trajectory(initial.aligned, initial.placements, optimized, parameters)
    if not np.isfinite(result.T_world_imu).all():
        raise ValueError('独立海报融合输出非有限位姿')
    if initial.aligned.initial_lens == 'poster':
        natural_visual = frame_constraints(result.evidence, len(result.video_times_s)) == 'full'
        poster = parameters.shared.poster
        max_gap_s = (poster.acceptance.maximum_position_support_gap_s
                     if maximum_position_support_gap_s is None else maximum_position_support_gap_s)
        support, failure = assess_required_poster_support(
            result.video_times_s, natural_visual, result.evidence['environment_poster'],
            minimum_frames=poster.detection.minimum_pose_observation_times,
            maximum_gap_s=max_gap_s)
        if failure:
            raise PosterGeometryError(f'海报初始化后的联合图位置支持不足：{failure}', metrics=support)
    return result


def _place_maps_from_poster(aligned, poster_seed, parameters, *, log) -> MapPlacements:
    from umi.reconstruction.estimation.fusion.poster_initialization import front_map_placements

    front, groups, gates = front_map_placements(aligned, poster_seed, parameters.fusion)
    chain_placements = {'front': front, 'rear': {}}
    chain_groups = {'front': groups, 'rear': {}}
    segments = _map_segments(aligned.lenses, chain_placements, chain_groups)
    trajectory = poster_seed.trajectory
    init_pose = {k: (pose[:3, :3], pose[:3, 3]) for k, pose in enumerate(trajectory.T_world_imu)}
    dropped = [gate for gate in gates if gate['kind'] == 'dropped']
    log('poster_map_placements', dict(full=sum(value['kind'] == 'full' for value in front.values()),
                                     grouped=len(groups), dropped=len(dropped)), flush=True)
    return MapPlacements(chain_placements, chain_groups, segments, init_pose, PoseAnchor(trajectory.T_world_imu[0]),
                         dropped, gates, initial_velocities=trajectory.velocities)


def _placed_imu_pose(lens: LensView, frame_index: int, placement: dict) -> tuple[np.ndarray, np.ndarray]:
    """将单目相机观测通过段放置与物理杆臂换算为世界系 IMU 旋转与位置（杆臂不乘尺度）。"""
    position, camera_rotation = lens.observations[frame_index]
    return (
        placement["R"] @ camera_rotation @ lens.R_cam_imu,
        placement["s"] * (placement["R"] @ position) + placement["t"] + placement["R"] @ camera_rotation @ lens.lever_m,
    )


def _place_secondary_lens_chains(lens_name: str, lens: LensView, chain_estimates: list[dict],
                                 cover: dict[int, tuple[np.ndarray, np.ndarray]],
                                 fusion_parameters: parameter_models.FusionParameters):
    """对齐非初始镜头运动段到初始镜头覆盖帧集合，按旋转与最小二乘残差门限决定 full / rot / dropped。"""
    placements, dropped, gates = {}, [], []
    other_lens_rms_m = fusion_parameters.other_lens_rms_m
    other_lens_rotation_deg = fusion_parameters.other_lens_rotation_deg
    for chain_index, (chain_start, chain_end) in enumerate(lens.chains):
        common = [frame for frame in range(chain_start, chain_end + 1) if frame in cover]
        if len(common) < fusion_parameters.minimum_common_frames:
            dropped.append({"lens": lens_name, "chain": [chain_start, chain_end],
                            "why": "fewer than 10 frames shared with the init lens"})
            continue
        relative_rotations = [cover[frame][0] @ (lens.observations[frame][1] @ lens.R_cam_imu).T for frame in common]
        R_world_map = Rot.from_matrix(np.array(relative_rotations)).mean().as_matrix()
        chain_estimate = chain_estimates[chain_index]
        position_span_m = np.linalg.norm(np.ptp(np.array([cover[frame][1] for frame in common]), axis=0))
        median_rotation_deg = float(np.median([
            np.degrees(np.linalg.norm(Rot.from_matrix(R_world_map.T @ rot).as_rotvec()))
            for rot in relative_rotations
        ]))
        gate = {"lens": lens_name, "chain": [chain_start, chain_end], "n_common": len(common),
                "good_stage1": chain_estimate["good"], "ext_mm": round(1e3 * position_span_m, 1),
                "rot_med_deg": round(median_rotation_deg, 3)}
        if median_rotation_deg > other_lens_rotation_deg:
            dropped.append(dict(gate, why="rotation median %.2f deg > %.2f" % (
                median_rotation_deg, other_lens_rotation_deg)))
            gates.append(dict(gate, kind="dropped"))
            continue
        if chain_estimate["good"]:
            design = np.zeros((3 * len(common), 4))
            target = np.zeros(3 * len(common))
            for row, frame in enumerate(common):
                map_pos, R_map_cam = lens.observations[frame]
                design[3 * row:3 * row + 3, 0] = R_world_map @ map_pos
                design[3 * row:3 * row + 3, 1:4] = np.eye(3)
                target[3 * row:3 * row + 3] = cover[frame][1] - R_world_map @ R_map_cam @ lens.lever_m
            solution = np.linalg.lstsq(design, target, rcond=None)[0]
            rms_m = float(np.sqrt(((design @ solution - target) ** 2).reshape(-1, 3).sum(1).mean()))
            gate["ls_scale"] = round(float(solution[0]), 5)
            gate["ls_rms_mm"] = round(1e3 * rms_m, 2)
            if solution[0] > 0 and rms_m <= other_lens_rms_m:
                placements[chain_index] = {"s": float(solution[0]), "R": R_world_map, "t": solution[1:4], "kind": "full"}
                gates.append(dict(gate, kind="full"))
                continue
        placements[chain_index] = {"R": R_world_map, "kind": "rot"}
        gates.append(dict(gate, kind="rot"))
    return placements, dropped, gates


def place_maps(aligned: AlignmentResult, parameters: parameter_models.ReconstructionParameters, *, log=print) -> MapPlacements:
    """冻结初始化镜头的参考段，再放置其它跟踪段和镜头。"""
    fusion_parameters = parameters.fusion
    lenses, alignment_estimates, initial_lens = aligned.lenses, aligned.estimates, aligned.initial_lens
    lens_views = {lens_name: LensView.from_dict(lens) for lens_name, lens in lenses.items()}
    init_view = lens_views[initial_lens]
    frame_count = len(aligned.video_times_s)

    chain_placements = {lens_name: {} for lens_name in lenses}
    dropped, gates = [], []
    init_chains = init_view.chains
    init_estimates = alignment_estimates[initial_lens]["chains"]
    valid_init_chains = [idx for idx, est in enumerate(init_estimates) if est["good"]]
    gauge = max(valid_init_chains, key=lambda idx: init_chains[idx][1] - init_chains[idx][0])
    chain_placements[initial_lens][gauge] = {
        "s": init_estimates[gauge]["scale"],
        "R": gravity_rotation(init_estimates[gauge]["g_map"]),
        "t": np.zeros(3),
        "kind": "full",
    }
    remaining = sorted([idx for idx in valid_init_chains if idx != gauge], key=lambda idx: abs(idx - gauge))
    for chain_idx in remaining:
        neighbor_idx = min(chain_placements[initial_lens], key=lambda placed_idx: abs(placed_idx - chain_idx))
        placement = {
            "s": init_estimates[chain_idx]["scale"],
            "R": gravity_rotation(init_estimates[chain_idx]["g_map"]),
            "t": np.zeros(3),
            "kind": "full",
        }
        anchor_frame, target_frame = (
            (init_chains[neighbor_idx][1], init_chains[chain_idx][0]) if neighbor_idx < chain_idx
            else (init_chains[neighbor_idx][0], init_chains[chain_idx][1])
        )
        anchor_position = _placed_imu_pose(init_view, anchor_frame, chain_placements[initial_lens][neighbor_idx])[1]
        target_position = _placed_imu_pose(init_view, target_frame, placement)[1]
        placement["t"] = anchor_position - target_position
        chain_placements[initial_lens][chain_idx] = placement
    group_scale_ratio = fusion_parameters.group_scale_ratio
    chain_groups = {lens_name: {} for lens_name in lenses}

    def chain_map(lens_name, chain_idx):
        view = lens_views[lens_name]
        return view.map_ids.get(view.chains[chain_idx][0])

    def group_full_chains(lens_name, scale_of):
        view = lens_views[lens_name]
        full = sorted(
            [idx for idx, placement in chain_placements[lens_name].items() if placement["kind"] == "full"],
            key=lambda idx: -(view.chains[idx][1] - view.chains[idx][0]),
        )
        leaders = []
        for chain_idx in full:
            for leader_idx in leaders:
                if (chain_map(lens_name, chain_idx) == chain_map(lens_name, leader_idx)
                        and abs(np.log(scale_of(chain_idx) / scale_of(leader_idx))) < np.log(group_scale_ratio)):
                    chain_groups[lens_name][chain_idx] = leader_idx
                    break
            else:
                leaders.append(chain_idx)
        for member_idx, leader_idx in chain_groups[lens_name].items():
            chain_placements[lens_name][member_idx] = chain_placements[lens_name][leader_idx]

    if group_scale_ratio > 1.0:
        group_full_chains(initial_lens, lambda idx: init_estimates[idx]["scale"])
    for chain_idx in range(len(init_chains)):
        if chain_idx not in chain_placements[initial_lens]:
            nearest_good = min(valid_init_chains, key=lambda placed_idx: abs(placed_idx - chain_idx))
            chain_placements[initial_lens][chain_idx] = {
                "R": chain_placements[initial_lens][nearest_good]["R"],
                "kind": "rot",
            }
    cover = {}
    for chain_idx, placement in chain_placements[initial_lens].items():
        if placement["kind"] == "full":
            for frame in range(init_chains[chain_idx][0], init_chains[chain_idx][1] + 1):
                cover[frame] = _placed_imu_pose(init_view, frame, placement)
    covered_frames = np.array(sorted(cover))
    frames = np.arange(frame_count)
    right = np.searchsorted(covered_frames, frames)
    before = covered_frames[np.maximum(0, right - 1)]
    after = covered_frames[np.minimum(right, len(covered_frames) - 1)]
    # Match argmin's preference for the earlier frame when distances tie.
    nearest = np.where(np.abs(frames - before) <= np.abs(after - frames), before, after)
    init_pose = {frame: cover[source] for frame, source in enumerate(nearest)}
    for lens_name in lenses:
        if lens_name == initial_lens or alignment_estimates[lens_name] is None:
            continue
        sec_placements, sec_dropped, sec_gates = _place_secondary_lens_chains(
            lens_name, lens_views[lens_name], alignment_estimates[lens_name]["chains"], cover, fusion_parameters)
        chain_placements[lens_name].update(sec_placements)
        dropped.extend(sec_dropped)
        gates.extend(sec_gates)

    if group_scale_ratio > 1.0:
        for lens_name in lenses:
            if lens_name != initial_lens:
                group_full_chains(lens_name, lambda idx, ln=lens_name: chain_placements[ln][idx]["s"])
    log("chain_groups", json.dumps({
        lens_name: {str(lens_views[lens_name].chains[member_idx]): str(lens_views[lens_name].chains[leader_idx])
                    for member_idx, leader_idx in group.items()}
        for lens_name, group in chain_groups.items()
    }), flush=True)

    segments = _map_segments(lenses, chain_placements, chain_groups)
    log("chains", json.dumps({
        lens_name: [[list(lens_views[lens_name].chains[idx]), placement["kind"]]
                    for idx, placement in sorted(chain_placements[lens_name].items())]
        for lens_name in lenses
    }), "segments", {lens_name: len(segments[lens_name]) for lens_name in lenses}, "gates", json.dumps(gates), flush=True)

    return MapPlacements(chain_placements, chain_groups, segments, init_pose, MapAnchor(initial_lens, gauge), dropped, gates)


def _map_segments(lenses, chain_placements, chain_groups):
    segments = {lens_name: [] for lens_name in lenses}  # list of dicts: chain, k0, k1, sid
    for lens_name in lenses:
        for chain_idx, placement in sorted(chain_placements[lens_name].items()):
            if placement["kind"] != "full" or chain_idx in chain_groups[lens_name]:
                continue
            chain_start, chain_end = lenses[lens_name]["chains"][chain_idx]
            segments[lens_name].append({"chain": chain_idx, "k0": chain_start, "k1": chain_end, "sid": len(segments[lens_name])})
    return segments


def _recover_interval(times_s, start, end, integrate_between, settings):
    """Optimize the conditional inertial chain with pose, velocity and bias fixed at both ends."""
    graph = gtsam.NonlinearFactorGraph()
    last = len(times_s) - 1
    prediction = gtsam.NavState(start.pose, start.velocity)
    initial_states = [start]
    for node, (before, after) in enumerate(zip(times_s[:-1], times_s[1:])):
        preintegrated = integrate_between(before, after, start.bias)
        if preintegrated.deltaTij() <= 0:
            raise ValueError(f'条件惯性恢复缺少 IMU 测量（{before:.9f}–{after:.9f} s）')
        graph.add(gtsam.CombinedImuFactor(X(node), V(node), X(node + 1), V(node + 1),
                                          B(node), B(node + 1), preintegrated))
        if node + 1 < last:
            prediction = preintegrated.predict(prediction, start.bias)
            initial_states.append(InertialState(prediction.pose(), prediction.velocity(), start.bias))
    initial_states.append(end)
    try:
        recovered, _ = solve_fixed_endpoints(graph, initial_states, settings)
    except ConditionalInertialError as error:
        raise ValueError(f'条件惯性恢复未收敛（{times_s[0]:.9f}–{times_s[-1]:.9f} s）') from error
    except RuntimeError as error:
        raise ValueError(f'条件惯性恢复求解失败（{times_s[0]:.9f}–{times_s[-1]:.9f} s）：{error}') from error
    return recovered


def _recover_states(video_times_s: np.ndarray, optimized: TrajectoryOptimizationResult,
                    maximum_iterations: int) -> dict[int, InertialState]:
    """Recover each output frame between adjacent optimized nodes, including off-grid rear exposures."""
    nodes = optimized.nodes
    times = (video_times_s[nodes] if optimized.node_times is None
             else np.array([optimized.node_times[node] for node in nodes]))
    endpoints = [InertialState.from_values(optimized.values, node) for node in nodes]
    states, intervals = {}, {}
    for frame, (query, right) in enumerate(zip(video_times_s, np.searchsorted(times, video_times_s))):
        if right < len(times) and abs(times[right] - query) <= 1e-9:
            states[frame] = endpoints[right]
        elif right > 0 and abs(times[right - 1] - query) <= 1e-9:
            states[frame] = endpoints[right - 1]
        elif 0 < right < len(times):
            intervals.setdefault(right, []).append(frame)
        else:
            raise ValueError('条件惯性恢复禁止外推')
    settings = gtsam.LevenbergMarquardtParams()
    settings.setMaxIterations(maximum_iterations)
    settings.setLinearSolverType('MULTIFRONTAL_QR')
    for right, frames in intervals.items():
        interval_times = np.r_[times[right - 1], video_times_s[frames], times[right]]
        recovered = _recover_interval(interval_times, endpoints[right - 1], endpoints[right],
                                      optimized.integrate_between, settings)
        states.update(zip(frames, recovered))
    return states


def _map_center_difference(frames, observations, world_from_imu, imu_to_camera_in_imu, scale, rotation, translation):
    """Compare both optical centers in the optimized world, without fitting another transform."""
    indices = [k for k in frames if k in observations]
    if not indices:
        return dict(frames=0)
    map_positions = np.array([observations[k][0] for k in indices])
    placed = scale * (map_positions @ rotation.T) + translation
    bodies = world_from_imu[indices]
    fused = bodies[:, :3, 3] + bodies[:, :3, :3] @ imu_to_camera_in_imu
    distance_mm = 1000 * np.linalg.norm(fused - placed, axis=1)
    return dict(frames=len(indices), rms_mm=float(np.sqrt(np.mean(distance_mm**2))),
                p95_mm=float(np.percentile(distance_mm, 95)))


def _describe_segments(placements: MapPlacements, values: gtsam.Values, aligned: AlignmentResult,
                       poses: np.ndarray) -> tuple[list[tuple], list[dict], dict[str, list[float]]]:
    """保留段 CSV 的列顺序，同时提供尺度一致性与各镜头范围的证据。"""
    segment_rows, scale_segments = [], []
    final_scales = {lens_name: [] for lens_name in placements.segments}
    video_times_s = aligned.video_times_s
    for lens_name, segments in placements.segments.items():
        lens = LensView.from_dict(aligned.lenses[lens_name])
        lever_key = FusionSymbolSpace.lever_key(lens_name)
        lever = values.atVector(lever_key) if values.exists(lever_key) else lens.lever_m
        imu_to_camera_in_imu = -lens.R_cam_imu.T @ lever
        for segment in segments:
            scale_key, rotation_key, translation_key = FusionSymbolSpace.segment_keys(lens_name, segment['sid'])
            placement = placements.chains[lens_name][segment['chain']]
            rotation = values.atRot3(rotation_key).matrix()
            rotation_change_deg = np.degrees(np.linalg.norm(rotation_log(placement['R'].T @ rotation)))
            translation = values.atVector(translation_key)
            scale = float(np.exp(values.atVector(scale_key)[0]))
            final_scales[lens_name].append(scale)
            if placement['kind'] == 'full':
                scale_segments.append(dict(lens=lens_name, chain=segment['chain'], sid=segment['sid'],
                    scale_initial=float(placement['s']), scale_final=scale,
                    R_world_map=rotation.tolist(), translation_world_m=translation.tolist(),
                    k0=segment['k0'], k1=segment['k1'],
                    map_to_fused_optical_center=_map_center_difference(
                        range(segment['k0'], segment['k1'] + 1), lens.observations, poses, imu_to_camera_in_imu,
                        scale, rotation, translation)))
            segment_rows.append((lens_name, segment['chain'], segment['sid'], segment['k0'], segment['k1'],
                video_times_s[segment['k0']], video_times_s[segment['k1']], placement['s'], scale,
                rotation_change_deg, translation[0], translation[1], translation[2]))
    return segment_rows, scale_segments, final_scales


def recover_trajectory(aligned: AlignmentResult, placements: MapPlacements,
                       optimized: TrajectoryOptimizationResult, parameters: parameter_models.ReconstructionParameters) -> FusionSolution:
    fusion_parameters = parameters.fusion
    frame_count = len(aligned.video_times_s)
    recovered = _recover_states(aligned.video_times_s, optimized, fusion_parameters.lm_iterations)
    recovery_finished_s = time.time()
    states = [recovered[k] for k in range(frame_count)]
    poses = np.stack([state.pose.matrix() for state in states])
    segment_rows, scale_segments, final_scales = _describe_segments(placements, optimized.values, aligned, poses)
    parameter_evidence = dict(group_chains=fusion_parameters.group_scale_ratio,
        chain_groups={lens_name: {str(aligned.lenses[lens_name]['chains'][chain_index]):
                                 str(aligned.lenses[lens_name]['chains'][group_index])
                                 for chain_index, group_index in groups.items()}
                      for lens_name, groups in placements.groups.items()},
        split_rot_deg=fusion_parameters.split_rotation_deg, chain_splits=aligned.diagnostics['chain_splits'],
        refine_chains=fusion_parameters.refine_chain_pairs, refined=aligned.diagnostics['refined'],
        step=fusion_parameters.step, max_rel_std=fusion_parameters.maximum_relative_scale_std,
        accept_rms=fusion_parameters.other_lens_rms_m, accept_rot_deg=fusion_parameters.other_lens_rotation_deg,
        **optimized.evidence['params'])
    chain_diagnostics = dict(optimized.evidence, version='kiwi_fuse3s', init_lens=aligned.initial_lens, frames=frame_count,
        recovery='conditional_inertial_optimization_fixed_endpoints',
        dropped=placements.dropped, gates=placements.gates, scale_consistency=scale_consistency(scale_segments),
        chains={lens_name: [[list(aligned.lenses[lens_name]['chains'][chain_index]), placement['kind']]
                           for chain_index, placement in sorted(placements.chains[lens_name].items())]
                for lens_name in aligned.lenses},
        stage1=aligned.diagnostics['stage1'],
        sampling_stability=aligned.diagnostics.get('sampling_stability', {}),
        initialization_refinement=aligned.diagnostics.get('initialization_refinement', {}),
        linear_stage1=aligned.diagnostics.get('linear_stage1', {}),
        segments={lens_name: len(segments) for lens_name, segments in placements.segments.items()},
        seg_scale_range={lens_name: ([round(min(scales), 5), round(float(np.median(scales)), 5), round(max(scales), 5)]
                                    if scales else None) for lens_name, scales in final_scales.items()},
        timing_s=dict(optimized.timing_s, fill=round(recovery_finished_s - optimized.optimization_finished_s, 1)),
        params=parameter_evidence)
    if 'poster_initialization' in aligned.diagnostics:
        chain_diagnostics['poster_initialization'] = aligned.diagnostics['poster_initialization']
    return FusionSolution(aligned.video_times_s, poses, np.asarray([state.velocity for state in states]),
                          np.asarray([state.bias.gyroscope() for state in states]),
                          np.asarray([state.bias.accelerometer() for state in states]),
                          tuple(segment_rows), chain_diagnostics)
