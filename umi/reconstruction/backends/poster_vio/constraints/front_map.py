"""Task-local monocular maps with a free metric placement for each map and arm."""

from __future__ import annotations

from dataclasses import dataclass

import gtsam
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from umi.core.geometry import skew
from umi.reconstruction.backends.poster_vio.constraints.schema import VioKeySpace
from umi.reconstruction.estimation.poster_factors import native_factors
from umi.reconstruction.estimation.so3 import right_jacobian_inverse, rotation_log

_FRONT_MAP_CAUCHY_SCALE = 8.0
_MAX_ALIGNMENT_POSITION_RMS_M = 0.045
_MAX_ALIGNMENT_ROTATION_RMS_DEG = 3.0
_MAX_SEGMENT_SCALE_RATIO = 1.15
_MIN_SPLIT_SCALE_OBSERVATIONS = 12
_MIN_SUBSEGMENT_SPREAD = 1e-3
_MIN_POSTERIOR_SUPPORTED_FRACTION = 0.85
_MAX_POSTERIOR_SCALE_RATIO = 1.15


@dataclass(frozen=True)
class FrontMap:
    label: str
    times_s: np.ndarray
    positions: np.ndarray
    body_rotations: np.ndarray
    covariances: np.ndarray
    initial_scale: float
    initial_pose: np.ndarray

    def nodes(self, times):
        indices = np.searchsorted(times, self.times_s)
        if np.any(indices >= len(times)) or not np.array_equal(times[indices], self.times_s):
            raise ValueError('工作镜头地图时刻未对齐到 IMU 图节点')
        return indices


def _subsegment_scales(positions: np.ndarray, target: np.ndarray, rotation: np.ndarray) -> tuple[list[float], bool]:
    slices = [slice(None, len(positions) // 2), slice(len(positions) // 2, None)]
    if len(positions) >= 18:
        third = len(positions) // 3
        slices.extend((slice(None, third), slice(third, 2 * third), slice(2 * third, None)))
    scales, non_positive = [], False
    for window in slices:
        sub_positions = positions[window]
        sub_target = target[window]
        centered = (sub_positions - sub_positions.mean(axis=0)) @ rotation.T
        spread = float(np.sum(centered**2))
        target_spread = float(np.sum((sub_target - sub_target.mean(axis=0))**2))
        if spread <= _MIN_SUBSEGMENT_SPREAD or target_spread <= 1e-4:
            continue
        sub_scale = float(np.sum(centered * (sub_target - sub_target.mean(axis=0))) / spread)
        if not np.isfinite(sub_scale) or sub_scale <= 0:
            non_positive = True
            continue
        scales.append(sub_scale)
    return scales, non_positive


def _assess_alignment_consistency(positions: np.ndarray, body_rotations: np.ndarray, seed: np.ndarray,
                                  target: np.ndarray, rotation: np.ndarray, scale: float,
                                  translation: np.ndarray) -> dict:
    """在入图前检查单目 ORB 地图段与 VIO 初值的刚体位姿残差及分段尺度一致性。"""
    predicted = scale * (positions @ rotation.T) + translation
    position_rms_m = float(np.sqrt(np.mean(np.sum((predicted - target)**2, axis=1))))
    rotation_errors_deg = np.degrees(
        Rotation.from_matrix(seed[:, :3, :3].transpose(0, 2, 1) @ (rotation @ body_rotations)).magnitude())
    rotation_rms_deg = float(np.sqrt(np.mean(rotation_errors_deg**2)))
    reasons = []
    split_scale_ratio = None
    if len(positions) >= _MIN_SPLIT_SCALE_OBSERVATIONS:
        sub_scales, non_positive = _subsegment_scales(positions, target, rotation)
        if non_positive:
            reasons.append('non_positive_subsegment_scale')
        elif len(sub_scales) >= 2:
            split_scale_ratio = float(max(sub_scales) / min(sub_scales))
            if split_scale_ratio > _MAX_SEGMENT_SCALE_RATIO:
                reasons.append('scale_drift')
    if position_rms_m > _MAX_ALIGNMENT_POSITION_RMS_M:
        reasons.append('position_rms')
    if rotation_rms_deg > _MAX_ALIGNMENT_ROTATION_RMS_DEG:
        reasons.append('rotation_rms')
    return dict(accepted=not reasons, reasons=reasons, position_rms_m=position_rms_m,
                rotation_rms_deg=rotation_rms_deg, split_scale_ratio=split_scale_ratio)


def align_observations(groups, node_times, seed_poses, mount, *, rejections: list[dict] | None = None):
    """Place map observations on the IMU grid using the seed and camera mount."""
    camera_from_imu = np.linalg.inv(mount)
    maps = []
    for label, rows in groups.items():
        if len(rows) < 3:
            continue
        t, positions, rotations, covariances = map(np.asarray, zip(*rows))
        nodes = np.searchsorted(node_times, t)
        if np.any(nodes >= len(node_times)) or not np.array_equal(node_times[nodes], t):
            raise ValueError('工作镜头地图定位与输出帧时间不一致')
        seed = seed_poses[nodes]
        body_rotations = rotations @ camera_from_imu[:3, :3]
        rotation = Rotation.from_matrix(seed[:, :3, :3] @ body_rotations.transpose(0, 2, 1)).mean().as_matrix()
        target = (seed @ mount)[:, :3, 3]
        centered = (positions - positions.mean(axis=0)) @ rotation.T
        spread = np.sum(centered**2)
        if spread <= 1e-12:
            continue
        scale = float(np.sum(centered * (target - target.mean(axis=0))) / spread)
        if not np.isfinite(scale) or scale <= 0:
            continue
        placement = np.eye(4)
        placement[:3, :3] = rotation
        placement[:3, 3] = np.median(target - scale * positions @ rotation.T, axis=0)
        consistency = _assess_alignment_consistency(
            positions, body_rotations, seed, target, rotation, scale, placement[:3, 3])
        if not consistency['accepted']:
            if rejections is not None:
                rejections.append(dict(map=label, observations=len(rows), initial_scale=scale, **consistency))
            continue
        # This residual uses the optical center directly. Only the rotation residual
        # changes from camera axes to IMU axes; position stays in unscaled map units.
        basis = np.zeros((len(rows), 6, 6))
        basis[:, :3, :3] = mount[:3, :3]
        basis[:, 3:, 3:] = rotations
        transported = basis @ covariances @ basis.transpose(0, 2, 1)
        maps.append(FrontMap(label, t, positions, body_rotations, transported, scale, placement))
    return tuple(maps)


def map_factor(noise, body_key, map_key, scale_key, measured_rotation, measured_position, lever, *, native=None):
    """Rotation in body coordinates and optical-center displacement in unscaled map units."""
    native_factor = getattr(native_factors() if native is None else native, 'FrontMapFactor', None)
    if native_factor is not None:
        return native_factor(noise, [body_key, map_key, scale_key], measured_rotation, measured_position, lever)

    def residual(this, values, jacobians):
        body = values.atPose3(body_key)
        placement = values.atPose3(map_key)
        rotation = placement.rotation().matrix()
        body_rotation = body.rotation().matrix()
        scale = np.exp(values.atVector(scale_key)[0])
        relative = (rotation @ measured_rotation).T @ body_rotation
        angle = rotation_log(relative)
        center = body.translation() + body_rotation @ lever
        position = rotation.T @ (center - placement.translation()) / scale
        if jacobians is not None:
            angular = right_jacobian_inverse(angle)
            linear = rotation.T @ body_rotation / scale
            body_jac = np.zeros((6, 6))
            body_jac[:3, :3] = angular
            body_jac[3:, :3] = -linear @ skew(lever)
            body_jac[3:, 3:] = linear
            map_jac = np.zeros((6, 6))
            map_jac[:3, :3] = -angular @ relative.T @ measured_rotation.T
            map_jac[3:, :3] = skew(position)
            map_jac[3:, 3:] = -np.eye(3) / scale
            jacobians[0], jacobians[1] = body_jac, map_jac
            jacobians[2] = np.r_[np.zeros(3), -position][:, None]
        return np.r_[angle, position - measured_position]

    return gtsam.CustomFactor(noise, [body_key, map_key, scale_key], residual)


def placement_keys(arm_index, map_index):
    return VioKeySpace.front_map(arm_index, map_index)


def effective_covariance(covariance, scale, fusion_parameters):
    """Combine per-frame ORB pixel covariance with the monocular map drift floor."""
    rot_deg = getattr(fusion_parameters, 'visual_rotation_sigma_deg', 0.)
    pos_m = getattr(fusion_parameters, 'position_sigma_m', 0.)
    if not (rot_deg > 0. or pos_m > 0.):
        return covariance
    rot_var = np.deg2rad(rot_deg) ** 2
    pos_var = (pos_m / scale) ** 2
    floor = np.diag([rot_var, rot_var, rot_var, pos_var, pos_var, pos_var])
    return covariance + floor


def add_factors(graph, values, item, arm_index, keys):
    lever = np.linalg.inv(item.natural_cameras['front'].T_cam_imu)[:3, 3]
    # Redescending Cauchy preserves raw pixel-information weighting for inlier
    # map frames while letting locally drifted monocular map regions release
    # instead of pulling poster tags into a culling cascade.
    cauchy_scale = float(item.parameters.backends.poster_vio.front_map.cauchy_scale)
    robust = gtsam.noiseModel.mEstimator.Cauchy.Create(cauchy_scale)
    native = native_factors()
    for i, front_map in enumerate(item.front_maps):
        map_key, scale_key = placement_keys(arm_index, i)
        values.insert(map_key, gtsam.Pose3(front_map.initial_pose))
        values.insert(scale_key, np.array([np.log(front_map.initial_scale)]))
        for n, node in enumerate(front_map.nodes(item.times_s)):
            gaussian = gtsam.noiseModel.Gaussian.Covariance(front_map.covariances[n])
            graph.add(map_factor(gtsam.noiseModel.Robust.Create(robust, gaussian), keys.pose(int(node)),
                                 map_key, scale_key, front_map.body_rotations[n], front_map.positions[n], lever,
                                 native=native))


# Six-dimensional unrobustified pose innovation. A downweighted gross outlier
# must not establish coverage merely because it remains in the robust graph.
_INNOVATION_LIMIT = float(chi2.ppf(.99, 6))


def placement_jacobian(board_from_map, map_point_m, map_from_body):
    """Board-frame center and local body angle vs right-local board/map/log-scale."""
    R = board_from_map[:3, :3]
    center = R @ map_point_m + board_from_map[:3, 3]
    J = np.zeros((6, 13))
    J[:3, :3] = -(R @ map_from_body).T
    J[:3, 6:9] = map_from_body.T
    J[3:, :3] = skew(center)
    J[3:, 3:6] = -np.eye(3)
    J[3:, 6:9] = -R @ skew(map_point_m)
    J[3:, 9:12] = R
    J[3:, 12] = R @ map_point_m
    return J


def _worst_axis_std(cov):
    return np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[-1], 0.))


def assess_segment(segment, board_from_map, scale, joint_cov, board_from_bodies, lever, item):
    """Screen each actual ORB exposure, with shared placement uncertainty retained."""
    std_log_scale = float(np.sqrt(joint_cov[-1, -1]))
    acceptance = item.parameters.shared.poster.acceptance
    report = dict(status='evaluated', relative_scale_std=std_log_scale,
                  maximum_relative_scale_std=item.fusion_parameters.maximum_relative_scale_std,
                  maximum_position_std_m=acceptance.maximum_position_std_m,
                  maximum_rotation_std_deg=acceptance.maximum_rotation_std_deg,
                  maximum_innovation_squared=_INNOVATION_LIMIT,
                  supported_imu_times_s=[], frames=[])
    if std_log_scale > item.fusion_parameters.maximum_relative_scale_std:
        report['status'] = 'uncertain_scale'
        return report
    R = board_from_map[:3, :3]
    local_translation = scale * R
    for t, p, M, C, body in zip(segment.times_s, segment.positions, segment.body_rotations,
                                segment.covariances, board_from_bodies):
        C_eff = effective_covariance(C, scale, item.fusion_parameters)
        J = placement_jacobian(board_from_map, scale * p, M)
        shared = J @ joint_cov @ J.T
        # Worst-axis standard deviations add conservatively when the map
        # placement and the measured pose may be correlated.
        pos_std = _worst_axis_std(shared[3:, 3:]) + _worst_axis_std(local_translation @ C_eff[3:, 3:] @ local_translation.T)
        rot_std = np.degrees(_worst_axis_std(shared[:3, :3]) + _worst_axis_std(C_eff[:3, :3]))
        angle = rotation_log((R @ M).T @ body[:3, :3])
        center = body[:3, 3] + body[:3, :3] @ lever
        displacement = R.T @ (center - board_from_map[:3, 3]) / scale - p
        innovation = np.r_[angle, displacement]
        squared = float(innovation @ np.linalg.solve(C_eff, innovation))
        accepted = bool(pos_std <= acceptance.maximum_position_std_m
                        and rot_std <= acceptance.maximum_rotation_std_deg
                        and squared <= _INNOVATION_LIMIT)
        report['frames'].append(dict(imu_time_s=float(t), position_std_bound_m=float(pos_std),
                                     rotation_std_bound_deg=float(rot_std), innovation_squared=squared,
                                     position_supported=accepted))
        if accepted:
            report['supported_imu_times_s'].append(float(t))
    return report


def evaluate_support(graph, optimized, solved):
    """Bound map uncertainty at the final estimate without credit from natural landmarks."""
    # ORB and natural tracks can use the same image texture. Dropping the
    # natural factors for this diagnostic also removes their nuisance depths,
    # including landmarks with unobservable depth. The fitted trajectory is untouched.
    certificate = gtsam.NonlinearFactorGraph()
    fixed_board = False
    for i in range(graph.graph.size()):
        factor = graph.graph.at(i)
        if isinstance(factor, gtsam.NonlinearEqualityPose3) and list(factor.keys()) == [graph.board_key]:
            fixed_board = True
            # A hard gauge has no Gaussian variance. Use an auxiliary unit
            # prior, then condition on its value exactly in the joint marginal.
            certificate.add(gtsam.PriorFactorPose3(graph.board_key, optimized.atPose3(graph.board_key),
                                                   gtsam.noiseModel.Unit.Create(6)))
        elif not any(chr(gtsam.Symbol(k).chr()) == 'p' for k in factor.keys()):
            certificate.add(factor)
    try:
        marginals = gtsam.Marginals(certificate, optimized)
    except RuntimeError:
        marginals = None
    board = optimized.atPose3(graph.board_key)
    for arm_index, item in enumerate(graph.arms):
        for i, segment in enumerate(item.front_maps):
            evidence = solved.arm_evidence[item.arm]['front_maps'][i]
            map_key, scale_key = placement_keys(arm_index, i)
            keys = [graph.board_key, map_key, scale_key]
            support = dict(status='marginal_unavailable', supported_imu_times_s=[])
            evidence['position_support'] = support
            if marginals is None:
                continue
            try:
                joint = marginals.jointMarginalCovariance(keys)
                covariance = np.block([[joint.at(a, b) for b in keys] for a in keys])
                covariance = (covariance + covariance.T) * .5
                if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance)[0] <= 0:
                    continue
                if fixed_board:
                    cross = covariance[6:, :6]
                    covariance[6:, 6:] -= cross @ np.linalg.solve(covariance[:6, :6], cross.T)
                    covariance[:6, :] = 0.
                    covariance[:, :6] = 0.
                    if np.linalg.eigvalsh(covariance[6:, 6:])[0] <= 0:
                        continue
                placement = board.between(optimized.atPose3(map_key)).matrix()
                nodes = segment.nodes(item.times_s)
                pose_key = graph.keys_by_arm[item.arm].pose
                bodies = [board.between(optimized.atPose3(pose_key(int(n)))).matrix() for n in nodes]
                lever = np.linalg.inv(item.natural_cameras['front'].T_cam_imu)[:3, 3]
                evidence['position_support'] = assess_segment(segment, placement, evidence['final_scale'],
                                                             covariance, bodies, lever, item)
            except (RuntimeError, np.linalg.LinAlgError):
                continue


def validate_posterior_support(arms, solved) -> bool:
    """检查联合优化后每张前图的支持率与尺度漂移，返回是否有地图未通过验收。"""
    rejected = False
    for item in arms:
        for evidence in solved.arm_evidence[item.arm].get('front_maps', ()):
            observations = int(evidence.get('observations', 0))
            support = evidence.get('position_support') or {}
            supported_count = len(support.get('supported_imu_times_s') or ())
            supported_fraction = supported_count / observations if observations > 0 else 0.0
            initial_scale = float(evidence.get('initial_scale', 0.0))
            final_scale = float(evidence.get('final_scale', 0.0))
            if (initial_scale > 0 and final_scale > 0
                    and np.isfinite(initial_scale) and np.isfinite(final_scale)):
                scale_ratio = float(max(final_scale, initial_scale) / min(final_scale, initial_scale))
            else:
                scale_ratio = float('inf')
            reasons = []
            if support.get('status') != 'evaluated':
                reasons.append('support_not_evaluated')
            if supported_fraction < _MIN_POSTERIOR_SUPPORTED_FRACTION:
                reasons.append('low_supported_fraction')
            if scale_ratio > _MAX_POSTERIOR_SCALE_RATIO:
                reasons.append('scale_drift')
            evidence['quality'] = dict(
                status='rejected' if reasons else 'accepted',
                reasons=reasons,
                supported_count=supported_count,
                observations=observations,
                supported_fraction=float(supported_fraction),
                minimum_supported_fraction=_MIN_POSTERIOR_SUPPORTED_FRACTION,
                scale_ratio=scale_ratio,
                maximum_scale_ratio=_MAX_POSTERIOR_SCALE_RATIO,
            )
            rejected |= bool(reasons)
    return rejected
