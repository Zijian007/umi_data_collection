"""独立录像分段视觉惯性融合的自定义 GTSAM 因子与解析 Jacobian。

包含四类核心因子，均按 GTSAM Pose3 / Rot3 右乘扰动约定求导（可通过 `verify_factor_jacobians()` 验证）：
1. `make_lens_pose_factor()`：世界坐标系米制位置/旋转残差，优化 IMU 位姿、段对数尺度、段旋转、段平移及可选杠杆臂。
2. `make_lens_map_residual_factor()`：地图坐标系（未缩放地图单位）位置残差，与像素信息协方差传输配套使用。
3. `make_rotation_only_factor()`：尺度退化段的纯旋转约束，不引入位置或尺度约束。
4. `make_segment_continuity_factor()`：相邻分段在切割帧处的一阶位置/旋转/对数尺度连续性约束。
"""

from __future__ import annotations

import gtsam
import numpy as np
from gtsam.symbol_shorthand import X
from scipy.spatial.transform import Rotation as Rot

from umi.core.geometry import skew
from umi.reconstruction.estimation.so3 import right_jacobian_inverse, rotation_log


def make_lens_pose_factor(
    noise,
    pose_key: int,
    log_scale_key: int,
    rotation_key: int,
    translation_key: int,
    lever_key: int | None,
    map_position: np.ndarray,
    map_body_rotation: np.ndarray,
    map_camera_rotation: np.ndarray,
    fixed_lever: np.ndarray | None,
):
    """完整镜头观测因子（世界坐标残差）；`lever_key=None` 时使用固定杠杆臂。"""
    keys = [pose_key, log_scale_key, rotation_key, translation_key] + (
        [lever_key] if lever_key is not None else []
    )

    def error(_factor, values, jacobians):
        factor_keys = _factor.keys()
        body_pose = values.atPose3(factor_keys[0])
        scale = float(np.exp(values.atVector(factor_keys[1])[0]))
        R_world_map = values.atRot3(factor_keys[2]).matrix()
        translation_world = values.atVector(factor_keys[3])
        lever = values.atVector(factor_keys[4]) if lever_key is not None else fixed_lever

        R_world_body = body_pose.rotation().matrix()
        position_world = body_pose.translation()
        expected_rotation = R_world_map @ map_body_rotation
        rotation_error = rotation_log(expected_rotation.T @ R_world_body)
        scaled_offset = scale * map_position + map_camera_rotation @ lever
        position_error = position_world - R_world_map @ scaled_offset - translation_world

        if jacobians is not None:
            right_jac_inv = right_jacobian_inverse(rotation_error)
            relative_rotation = expected_rotation.T @ R_world_body

            body_jac = np.zeros((6, 6))
            body_jac[:3, :3] = right_jac_inv
            body_jac[3:, 3:] = R_world_body

            scale_jac = np.zeros((6, 1))
            scale_jac[3:, 0] = -R_world_map @ map_position * scale

            rot_jac = np.zeros((6, 3))
            rot_jac[:3, :] = -right_jac_inv @ relative_rotation.T @ map_body_rotation.T
            rot_jac[3:, :] = R_world_map @ skew(scaled_offset)

            trans_jac = np.zeros((6, 3))
            trans_jac[3:, :] = -np.eye(3)

            jacobians[0], jacobians[1], jacobians[2], jacobians[3] = body_jac, scale_jac, rot_jac, trans_jac
            if lever_key is not None:
                lever_jac = np.zeros((6, 3))
                lever_jac[3:, :] = -R_world_map @ map_camera_rotation
                jacobians[4] = lever_jac

        return np.concatenate([rotation_error, position_error])

    return gtsam.CustomFactor(noise, keys, error)


def make_lens_map_residual_factor(
    noise,
    pose_key: int,
    log_scale_key: int,
    rotation_key: int,
    translation_key: int,
    lever_key: int | None,
    map_position: np.ndarray,
    map_body_rotation: np.ndarray,
    map_camera_rotation: np.ndarray,
    fixed_lever: np.ndarray | None,
):
    """完整镜头观测因子（未缩放地图单位位置残差）：`e_pos = (R^T (p_X - t) - R_m l)/s - p_m`。"""
    keys = [pose_key, log_scale_key, rotation_key, translation_key] + (
        [lever_key] if lever_key is not None else []
    )

    def error(_factor, values, jacobians):
        factor_keys = _factor.keys()
        body_pose = values.atPose3(factor_keys[0])
        scale = float(np.exp(values.atVector(factor_keys[1])[0]))
        R_world_map = values.atRot3(factor_keys[2]).matrix()
        translation_world = values.atVector(factor_keys[3])
        lever = values.atVector(factor_keys[4]) if lever_key is not None else fixed_lever

        R_world_body = body_pose.rotation().matrix()
        position_world = body_pose.translation()
        expected_rotation = R_world_map @ map_body_rotation
        rotation_error = rotation_log(expected_rotation.T @ R_world_body)
        in_map = R_world_map.T @ (position_world - translation_world)
        optical_center_map = in_map - map_camera_rotation @ lever
        position_error = optical_center_map / scale - map_position

        if jacobians is not None:
            right_jac_inv = right_jacobian_inverse(rotation_error)
            relative_rotation = expected_rotation.T @ R_world_body

            body_jac = np.zeros((6, 6))
            body_jac[:3, :3] = right_jac_inv
            body_jac[3:, 3:] = R_world_map.T @ R_world_body / scale

            scale_jac = np.zeros((6, 1))
            scale_jac[3:, 0] = -optical_center_map / scale

            rot_jac = np.zeros((6, 3))
            rot_jac[:3, :] = -right_jac_inv @ relative_rotation.T @ map_body_rotation.T
            rot_jac[3:, :] = skew(in_map) / scale

            trans_jac = np.zeros((6, 3))
            trans_jac[3:, :] = -R_world_map.T / scale

            jacobians[0], jacobians[1], jacobians[2], jacobians[3] = body_jac, scale_jac, rot_jac, trans_jac
            if lever_key is not None:
                lever_jac = np.zeros((6, 3))
                lever_jac[3:, :] = -map_camera_rotation / scale
                jacobians[4] = lever_jac

        return np.concatenate([rotation_error, position_error])

    return gtsam.CustomFactor(noise, keys, error)


def make_rotation_only_factor(noise, pose_key: int, rotation_key: int, map_body_rotation: np.ndarray):
    """纯旋转观测因子（用于尺度退化段，不贡献平移或尺度约束）。"""

    def error(_factor, values, jacobians):
        factor_keys = _factor.keys()
        R_world_body = values.atPose3(factor_keys[0]).rotation().matrix()
        R_world_map = values.atRot3(factor_keys[1]).matrix()
        expected_rotation = R_world_map @ map_body_rotation
        rotation_error = rotation_log(expected_rotation.T @ R_world_body)

        if jacobians is not None:
            right_jac_inv = right_jacobian_inverse(rotation_error)
            relative_rotation = expected_rotation.T @ R_world_body
            body_jac = np.zeros((3, 6))
            body_jac[:, :3] = right_jac_inv
            jacobians[0] = body_jac
            jacobians[1] = -right_jac_inv @ relative_rotation.T @ map_body_rotation.T

        return rotation_error

    return gtsam.CustomFactor(noise, [pose_key, rotation_key], error)


def make_segment_continuity_factor(
    noise,
    previous_segment_keys: tuple[int, int, int],
    next_segment_keys: tuple[int, int, int],
    anchor_map_position: np.ndarray,
):
    """相邻两段放置 `(log_scale, rotation, translation)` 在交界帧处的一致性约束。"""

    def error(_factor, values, jacobians):
        factor_keys = _factor.keys()
        log_scale_a = values.atVector(factor_keys[0])[0]
        R_a = values.atRot3(factor_keys[1]).matrix()
        t_a = values.atVector(factor_keys[2])
        log_scale_b = values.atVector(factor_keys[3])[0]
        R_b = values.atRot3(factor_keys[4]).matrix()
        t_b = values.atVector(factor_keys[5])

        scale_a = float(np.exp(log_scale_a))
        scale_b = float(np.exp(log_scale_b))
        rotation_error = rotation_log(R_a.T @ R_b)
        position_error = scale_b * R_b @ anchor_map_position + t_b - scale_a * R_a @ anchor_map_position - t_a

        if jacobians is not None:
            right_jac_inv = right_jacobian_inverse(rotation_error)

            jac_log_scale_a = np.zeros((7, 1))
            jac_log_scale_a[0, 0] = -1.0
            jac_log_scale_a[4:, 0] = -scale_a * R_a @ anchor_map_position

            jac_rot_a = np.zeros((7, 3))
            jac_rot_a[1:4, :] = -right_jac_inv @ R_b.T @ R_a
            jac_rot_a[4:, :] = scale_a * R_a @ skew(anchor_map_position)

            jac_trans_a = np.zeros((7, 3))
            jac_trans_a[4:, :] = -np.eye(3)

            jac_log_scale_b = np.zeros((7, 1))
            jac_log_scale_b[0, 0] = 1.0
            jac_log_scale_b[4:, 0] = scale_b * R_b @ anchor_map_position

            jac_rot_b = np.zeros((7, 3))
            jac_rot_b[1:4, :] = right_jac_inv
            jac_rot_b[4:, :] = -scale_b * R_b @ skew(anchor_map_position)

            jac_trans_b = np.zeros((7, 3))
            jac_trans_b[4:, :] = np.eye(3)

            jacobians[0], jacobians[1], jacobians[2] = jac_log_scale_a, jac_rot_a, jac_trans_a
            jacobians[3], jacobians[4], jacobians[5] = jac_log_scale_b, jac_rot_b, jac_trans_b

        return np.concatenate([[log_scale_b - log_scale_a], rotation_error, position_error])

    return gtsam.CustomFactor(noise, list(previous_segment_keys) + list(next_segment_keys), error)


def verify_factor_jacobians() -> bool:
    """用数值差分校验本模块全部视觉与连续性因子的解析 Jacobian。"""
    rng = np.random.default_rng(0)
    values = gtsam.Values()
    pose_key = X(0)
    log_scale_a, rot_a, trans_a = gtsam.symbol('p', 0), gtsam.symbol('q', 0), gtsam.symbol('r', 0)
    lever_key = gtsam.symbol('l', 0)
    log_scale_b, rot_b, trans_b = gtsam.symbol('p', 1), gtsam.symbol('q', 1), gtsam.symbol('r', 1)

    values.insert(pose_key, gtsam.Pose3(gtsam.Rot3.Expmap(rng.normal(size=3)), gtsam.Point3(*rng.normal(size=3))))
    values.insert(log_scale_a, np.array([0.3]))
    values.insert(rot_a, gtsam.Rot3.Expmap(rng.normal(size=3)))
    values.insert(trans_a, rng.normal(size=3))
    values.insert(lever_key, rng.normal(size=3) * 0.02)
    values.insert(log_scale_b, np.array([0.35]))
    values.insert(rot_b, gtsam.Rot3.Expmap(rng.normal(size=3) * 0.05) * values.atRot3(rot_a))
    values.insert(trans_b, rng.normal(size=3))

    map_camera_rotation = Rot.from_rotvec(rng.normal(size=3)).as_matrix()
    map_body_rotation = map_camera_rotation @ Rot.from_rotvec(rng.normal(size=3)).as_matrix()
    map_position = rng.normal(size=3)
    noise_6d, noise_3d, noise_7d = (gtsam.noiseModel.Unit.Create(dim) for dim in (6, 3, 7))
    fixed_lever = rng.normal(size=3) * 0.02

    factors = {
        'lens_rear': make_lens_pose_factor(
            noise_6d, pose_key, log_scale_a, rot_a, trans_a, lever_key,
            map_position, map_body_rotation, map_camera_rotation, None),
        'lens_front': make_lens_pose_factor(
            noise_6d, pose_key, log_scale_a, rot_a, trans_a, None,
            map_position, map_body_rotation, map_camera_rotation, fixed_lever),
        'lens_map_rear': make_lens_map_residual_factor(
            noise_6d, pose_key, log_scale_a, rot_a, trans_a, lever_key,
            map_position, map_body_rotation, map_camera_rotation, None),
        'lens_map_front': make_lens_map_residual_factor(
            noise_6d, pose_key, log_scale_a, rot_a, trans_a, None,
            map_position, map_body_rotation, map_camera_rotation, fixed_lever),
        'rot': make_rotation_only_factor(noise_3d, pose_key, rot_a, map_body_rotation),
        'cont': make_segment_continuity_factor(
            noise_7d, (log_scale_a, rot_a, trans_a), (log_scale_b, rot_b, trans_b), map_position),
    }

    worst_error = 0.0
    step = 1e-6
    for name, factor in factors.items():
        analytic_jacobian = factor.linearize(values).jacobian()[0]
        base_error = factor.unwhitenedError(values)
        column = 0
        for key in factor.keys():
            symbol_char = gtsam.Symbol(key).chr()
            if symbol_char == ord('x'):
                dim = 6
            elif symbol_char == ord('q'):
                dim = 3
            else:
                dim = len(np.atleast_1d(values.atVector(key)))
            for index in range(dim):
                delta = np.zeros(dim)
                delta[index] = step
                perturbed = gtsam.Values(values)
                if symbol_char == ord('x'):
                    perturbed.update(key, values.atPose3(key).retract(delta))
                elif symbol_char == ord('q'):
                    perturbed.update(key, values.atRot3(key).retract(delta))
                else:
                    perturbed.update(key, values.atVector(key) + delta)
                numeric_col = (factor.unwhitenedError(perturbed) - base_error) / step
                worst_error = max(worst_error, float(np.abs(numeric_col - analytic_jacobian[:, column]).max()))
                column += 1
        print('selftest', name, 'max |analytic - numeric| so far', f'{worst_error:.2e}')
    print('SELFTEST', 'PASS' if worst_error < 1e-4 else 'FAIL', f'{worst_error:.2e}')
    return worst_error < 1e-4
