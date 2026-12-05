"""Metric initialization from rear poster observations and the recording IMU."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from umi.core.geometry import imu_from_camera, resample_pose_series
from umi.perception.poster.geometry import camera_model
from umi.perception.poster.pnp import solve_frame
from umi.perception.poster.quality import position_support_metrics
from umi.reconstruction.estimation.fixed_map.geometry import gravity_rotation
from umi.reconstruction.estimation.fusion.models import TrajectorySeed
from umi.reconstruction.estimation.fusion.poster import eligible_sightings
from umi.reconstruction.estimation.metric_initialization import INERTIAL_KEYFRAME_S, fit_training_seed


@dataclass(frozen=True)
class PosterSeed:
    trajectory: TrajectorySeed
    supported_times_s: np.ndarray
    gyro_bias: np.ndarray
    acc_bias: np.ndarray
    diagnostics: dict
    covers_recording: bool = True

    def supported_frames(self) -> np.ndarray:
        """Exclude extrapolation and interpolation across long gaps in rear observations."""
        times, supported = self.trajectory.video_times_s, self.supported_times_s
        right = np.searchsorted(supported, times)
        before = np.maximum(right - 1, 0)
        after = np.minimum(right, len(supported) - 1)
        bracketed = ((right > 0) & (right < len(supported))
                     & (supported[after] - supported[before] <= INERTIAL_KEYFRAME_S))
        return bracketed | (np.abs(supported[after] - times) <= 1e-9)


def _poster_poses(inputs, video, parameters, audit):
    tag_parameters = parameters.shared.poster
    tags = inputs.poster
    observations = tags.observations
    observations.validate()
    rows, times = eligible_sightings(inputs, video, tag_parameters)
    order = np.argsort(times, kind='stable')
    rows, times = rows[order], times[order]
    unique_times, starts, counts = np.unique(times, return_index=True, return_counts=True)
    model = camera_model(tags.measured)
    camera_from_imu = np.linalg.inv(imu_from_camera(tags.measured))
    pixels = observations.corners_px
    accepted_times, accepted_poses, accepted_rms = [], [], []
    for time, start, count in zip(unique_times, starts, counts):
        indices = rows[start:start + count]
        ids = observations.tag_ids[indices]
        # Metric seeding requires multiple distinct markers and a well-conditioned pose.
        if len(np.unique(ids)) < 3 or any(int(tag) not in tags.board.corners_m for tag in ids):
            continue
        points = np.array([tags.board.corners_m[int(tag)] for tag in ids])
        corners = pixels[indices]
        try:
            camera_from_board, rms = solve_frame(points.reshape(-1, 3), corners.reshape(-1, 2), model,
                                                 tag_parameters.acceptance.maximum_reprojection_rms_px)
        except ValueError:
            continue
        body = np.linalg.inv(camera_from_board) @ camera_from_imu
        geometry = position_support_metrics(np.broadcast_to(body, (count, 4, 4)), np.eye(4), camera_from_imu,
                                            points, corners, model, times[start:start + count], tag_parameters)
        if geometry['supported_frames']:
            accepted_times.append(time)
            accepted_poses.append(body)
            accepted_rms.append(rms)
    times = np.asarray(accepted_times, dtype=float)
    maximum_gap = float(np.diff(np.r_[video[0], times, video[-1]]).max())
    audit.update(eligible_exposures=len(unique_times), supported_exposures=len(times), maximum_pnp_gap_s=maximum_gap,
                 median_pnp_rms_px=float(np.median(accepted_rms)) if accepted_rms else None)
    if len(times) < max(3, tag_parameters.detection.minimum_pose_observation_times):
        raise ValueError('多标签海报位置观测不足')
    return times, np.asarray(accepted_poses)


def estimate_poster_seed(inputs, parameters, audit, *, video_times_s=None, require_full_coverage=True,
                         maximum_position_support_gap_s: float | None = None) -> PosterSeed:
    """Initialize gravity and metric states using exact rear timestamps and the measured lever arm."""
    video = inputs.video_times_s if video_times_s is None else video_times_s
    imu = inputs.imu_video_clock
    if video is None or len(video) < 2 or not np.isfinite(video).all() or np.any(np.diff(video) <= 0):
        raise ValueError('海报初始化需要完整且严格递增的原片时间轴')
    if len(imu) < 2 or video[0] < imu[0, 0] - 1e-9 or video[-1] > imu[-1, 0] + 1e-9:
        raise ValueError('IMU 未覆盖海报初始化的输出时间轴')
    gap = (imu[1:, 0] > video[0]) & (imu[:-1, 0] < video[-1])
    if np.any(np.diff(imu[:, 0])[gap] >= INERTIAL_KEYFRAME_S):
        raise ValueError('海报初始化区间出现整关键帧长度的 IMU 缺口')
    times, body = _poster_poses(inputs, video, parameters, audit)
    max_gap_s = (parameters.shared.poster.acceptance.maximum_position_support_gap_s
                 if maximum_position_support_gap_s is None else maximum_position_support_gap_s)
    covers_recording = audit['maximum_pnp_gap_s'] <= max_gap_s
    if require_full_coverage and not covers_recording:
        raise ValueError('多标签海报位置观测缺口过长')
    body, gravity, acc_bias, velocities, inertial = fit_training_seed(times, body, imu, parameters.fusion)
    world_from_board = np.eye(4)
    world_from_board[:3, :3] = gravity_rotation(gravity)
    query = np.clip(video, times[0], times[-1])
    poses = world_from_board @ resample_pose_series(times, body, query)
    speeds = np.column_stack([np.interp(query, times, axis) for axis in velocities.T]) @ world_from_board[:3, :3].T
    audit.update(status='accepted', covers_recording=covers_recording, inertial=inertial)
    return PosterSeed(TrajectorySeed(video, poses, speeds), times, np.asarray(inertial['initial_gyro_bias_rad_s']),
                      acc_bias, dict(audit), covers_recording)


def use_poster_seed(aligned, seed):
    return replace(aligned, initial_lens='poster', initial_gyro_bias=seed.gyro_bias,
                   estimates=dict(aligned.estimates, poster={'ba': seed.acc_bias}),
                   diagnostics=dict(aligned.diagnostics, poster_initialization=seed.diagnostics))


def fit_front_placement(centers, rotations, reference, camera_rotation, lever, parameters):
    relative_rotations = reference[:, :3, :3] @ (rotations @ camera_rotation).transpose(0, 2, 1)
    rotation = Rotation.from_matrix(relative_rotations).mean().as_matrix()
    angle = np.degrees(Rotation.from_matrix(rotation.T @ relative_rotations).magnitude())
    source = centers @ rotation.T
    target = reference[:, :3, 3] - (rotation @ rotations) @ lever
    centered = source - source.mean(axis=0)
    spread = float(np.sum(centered**2))
    scale = float(np.sum(centered * (target - target.mean(axis=0))) / spread) if spread > 1e-12 else 0.
    translation = np.mean(target - scale * source, axis=0)
    error = np.linalg.norm(scale * source + translation - target, axis=1)
    relative_std = None
    if scale > 0. and np.linalg.norm(np.ptp(target, axis=0)) >= 2 * parameters.position_sigma_m:
        relative_std = float(np.sqrt(np.sum(error**2) / ((3 * len(centers) - 4) * spread)) / scale)
    placement = {'s': scale, 'R': rotation, 't': translation, 'kind': 'full'}
    return placement, relative_std, angle, error


def front_map_placements(aligned, seed, parameters):
    """Fit per-chain metric placements first, then merge scale- and pose-consistent same-map chains."""
    front = aligned.lenses['front']
    times = seed.trajectory.video_times_s
    usable = seed.supported_frames()
    placements, groups, gates_by_chain = {}, {}, {}

    def fit_chains(chain_frames: dict[int, np.ndarray]):
        ordered_chains = sorted(chain_frames)
        combined = np.concatenate([chain_frames[c] for c in ordered_chains])
        centers, rotations = map(np.stack, zip(*(front['obs'][k] for k in combined)))
        placement, rel_std, angles, errors = fit_front_placement(
            centers, rotations, seed.trajectory.T_world_imu[combined], front['R_CI'], front['lever'], parameters)
        local_stats = {}
        offset = 0
        for c in ordered_chains:
            count = len(chain_frames[c])
            sl = slice(offset, offset + count)
            offset += count
            local_stats[c] = (
                float(np.median(angles[sl])),
                float(np.sqrt(np.mean(errors[sl] ** 2))),
            )
        return placement, rel_std, len(combined), local_stats

    full_candidates: dict[tuple, dict[int, tuple]] = {}
    for i, (start, end) in enumerate(front['chains']):
        frames = np.flatnonzero(usable[start:end + 1]) + start
        map_id = front['mapid'].get(start)
        first_node = start + (-start % parameters.node_stride)
        has_graph_node = first_node <= end or end == len(times) - 1
        if len(frames) < 3 or not has_graph_node:
            gates_by_chain[i] = dict(
                lens='front', chain=[start, end], kind='dropped', n_common=len(frames),
                why='insufficient_poster_overlap' if has_graph_node else 'no_graph_node')
            continue
        placement, rel_std, _, local_stats = fit_chains({i: frames})
        angle, rms = local_stats[i]
        enough_frames = len(frames) >= parameters.minimum_common_frames
        scale_ok = (placement['s'] > 0. and (
            not enough_frames or (rel_std is not None and rel_std <= parameters.maximum_relative_scale_std)))
        if angle <= parameters.other_lens_rotation_deg and scale_ok and rms <= parameters.other_lens_rms_m:
            identity = ('map', map_id) if map_id is not None and parameters.group_scale_ratio > 1 else ('chain', i)
            full_candidates.setdefault(identity, {})[i] = (frames, placement, rel_std, local_stats)
        elif not enough_frames:
            gates_by_chain[i] = dict(
                lens='front', chain=[start, end], kind='dropped', n_common=len(frames),
                why='insufficient_poster_overlap')
        else:
            kind = 'rot' if angle <= parameters.other_lens_rotation_deg else 'dropped'
            if kind == 'rot':
                placements[i] = {'R': placement['R'], 'kind': 'rot'}
            gates_by_chain[i] = dict(
                lens='front', chain=[start, end], kind=kind, n_common=len(frames),
                ls_scale=placement['s'], scale_rel_std=rel_std, ls_rms_mm=1000 * rms, rot_med_deg=angle)

    log_ratio_limit = float(np.log(parameters.group_scale_ratio)) if parameters.group_scale_ratio > 1 else 0.
    for bucket in full_candidates.values():
        ordered = sorted(bucket, key=lambda c: (-len(bucket[c][0]), c))
        clusters: list[tuple[dict[int, np.ndarray], dict, float | None, int, dict[int, tuple[float, float]]]] = []
        for c in ordered:
            c_frames, c_placement, c_rel_std, c_stats = bucket[c]
            merged = False
            for idx, (cl_frames, _, _, _, _) in enumerate(clusters):
                leader = max(cl_frames, key=lambda m: (len(cl_frames[m]), -m))
                leader_scale = bucket[leader][1]['s']
                if abs(np.log(c_placement['s'] / leader_scale)) >= log_ratio_limit:
                    continue
                trial_frames = {**cl_frames, c: c_frames}
                j_placement, j_rel_std, j_total, j_stats = fit_chains(trial_frames)
                j_enough = j_total >= parameters.minimum_common_frames
                j_scale_ok = j_placement['s'] > 0. and (
                    not j_enough or (j_rel_std is not None and j_rel_std <= parameters.maximum_relative_scale_std))
                if j_scale_ok and all(
                    ang <= parameters.other_lens_rotation_deg and r <= parameters.other_lens_rms_m
                    for ang, r in j_stats.values()
                ):
                    clusters[idx] = (trial_frames, j_placement, j_rel_std, j_total, j_stats)
                    merged = True
                    break
            if not merged:
                clusters.append(({c: c_frames}, c_placement, c_rel_std, len(c_frames), c_stats))

        for cl_frames, cl_placement, cl_rel_std, cl_total, cl_stats in clusters:
            if cl_total < parameters.minimum_common_frames:
                for m, m_frames in cl_frames.items():
                    gates_by_chain[m] = dict(
                        lens='front', chain=list(front['chains'][m]), kind='dropped',
                        n_common=len(m_frames), why='insufficient_poster_overlap')
                continue
            metric = cl_rel_std is not None and cl_rel_std <= parameters.maximum_relative_scale_std
            leader = max(cl_frames, key=lambda m: (len(cl_frames[m]), -m))
            for m, m_frames in sorted(cl_frames.items()):
                angle, rms = cl_stats[m]
                if metric:
                    placements[m] = cl_placement
                    if m != leader:
                        groups[m] = leader
                    kind = 'full'
                else:
                    placements[m] = {'R': cl_placement['R'], 'kind': 'rot'}
                    kind = 'rot'
                gates_by_chain[m] = dict(
                    lens='front', chain=list(front['chains'][m]), kind=kind, n_common=len(m_frames),
                    ls_scale=cl_placement['s'], scale_rel_std=cl_rel_std,
                    ls_rms_mm=1000 * rms, rot_med_deg=angle)

    gates = [gates_by_chain[i] for i in sorted(gates_by_chain)]
    return placements, groups, gates
