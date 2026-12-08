"""相机、IMU 与法兰共用的位姿几何；不读取文件或选择设备资产。

T_a_b 将 b 系坐标映射到 a 系。长度使用米，四元数使用 xyzw。
地图尺度与坐标放置属于各自业务流程，不在这里处理。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def fit_point_similarity(source, target, *, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit target ≈ scale · rotation · source + translation to matched 3D points."""
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    a, b = source - source_center, target - target_center
    u, singular, vt = np.linalg.svd(b.T @ a / len(a))
    signs = np.array([1., 1., 1. if np.linalg.det(u @ vt) >= 0 else -1.])
    rotation = (u * signs) @ vt
    scale = 1.0
    if with_scale:
        variance = np.mean(np.sum(a * a, axis=1))
        scale = float(singular @ signs / variance) if variance > 0 else float('nan')
    return scale, rotation, target_center - scale * rotation @ source_center, singular


def skew(vector) -> np.ndarray:
    """Return the cross-product matrix of a three-vector."""
    x, y, z = vector
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def transform(rotation, translation) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, translation
    return result


def validate_transform(value) -> np.ndarray:
    matrix = np.asarray(value, float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6)):
        raise ValueError('需要有限、右手、正交的 SE(3) 变换')
    return matrix


def validate_transforms(value) -> np.ndarray:
    """向量化校验一批 [N,4,4] 的有限、右手、正交 SE(3) 变换。"""
    matrices = np.asarray(value, float)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4) or not np.isfinite(matrices).all():
        raise ValueError('需要有限、右手、正交的 SE(3) 变换')
    if len(matrices) == 0:
        return matrices
    rotations = matrices[:, :3, :3]
    gram = np.einsum('nji,njk->nik', rotations, rotations)
    if (not np.allclose(matrices[:, 3, :], [0., 0., 0., 1.], atol=1e-8)
            or not np.allclose(gram, np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(rotations), 1., atol=1e-6)):
        raise ValueError('需要有限、右手、正交的 SE(3) 变换')
    return matrices


def imu_from_camera(measured: dict) -> np.ndarray:
    """读取 T_imu_camera：相机坐标 → IMU 坐标。"""
    return transform(Rotation.from_quat(measured['q_xyzw']).as_matrix(), measured['p'])


def camera_from_flange(geometry: dict) -> np.ndarray:
    """读取 T_camera_flange：法兰坐标 → 相机坐标（T_world_flange = T_world_camera @ T_camera_flange）。"""
    flange = geometry['T_camera_flange']
    return transform(flange['R_rows'], flange['t_m'])


def flange_frame_definition(geometry: dict) -> dict:
    """记录实际手眼外参资产的法兰元数据。"""
    frame: dict = {}
    for key in ('flange_link', 'arm', 'status', 'camera_serial'):
        if geometry.get(key):
            frame[key] = geometry[key]
    description = geometry.get('T_camera_flange', {}).get('description')
    if description:
        frame['description'] = description
    return frame or dict(description='Flange axes are defined by T_camera_flange.')


def describe_flange_frame(frame: dict) -> str:
    """展示法兰坐标系元数据。"""
    parts = []
    if frame.get('flange_link'):
        parts.append('法兰：' + str(frame['flange_link']))
    if frame.get('arm'):
        parts.append('手臂：' + str(frame['arm']))
    if frame.get('status'):
        parts.append('来源：' + str(frame['status']))
    if parts:
        return ' · '.join(parts)
    return frame.get('description') or '未记录法兰外参信息'


def compose_pose_series(p, q, T_right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐帧 T_world_body 右乘固定外参，返回位置及 xyzw 四元数。"""
    rotation = Rotation.from_quat(q).as_matrix()
    positions = p + np.einsum('kij,j->ki', rotation, T_right[:3, 3])
    orientations = Rotation.from_matrix(rotation @ T_right[:3, :3]).as_quat()
    orientations[orientations[:, 3] < 0] *= -1
    return positions, orientations


def resample_pose_series(times_s: np.ndarray, poses: np.ndarray, query_s: np.ndarray) -> np.ndarray:
    """同一参考系下，平移线性插值、旋转球面插值；禁止外推。"""
    if query_s[0] < times_s[0]-1e-9 or query_s[-1] > times_s[-1]+1e-9:
        raise ValueError('轨迹重采样不能外推')
    result = np.tile(np.eye(4), (len(query_s), 1, 1))
    result[:, :3, :3] = Slerp(times_s, Rotation.from_matrix(poses[:, :3, :3]))(query_s).as_matrix()
    result[:, :3, 3] = np.column_stack([np.interp(query_s, times_s, poses[:, k, 3]) for k in range(3)])
    return result


def select_pose_keyframes(times, poses, *, maximum_dt_s, minimum_translation_m, minimum_rotation_deg):
    """Keep endpoints and sample poses by elapsed time, translation, and rotation."""
    times, poses = np.asarray(times), np.asarray(poses)
    if not maximum_dt_s or len(times) < 2:
        return np.arange(len(times))
    selected = [0]
    for index in range(1, len(times) - 1):
        previous = selected[-1]
        angle = Rotation.from_matrix(poses[previous, :3, :3].T @ poses[index, :3, :3]).magnitude()
        # Take the preceding sample before the interval would exceed its limit.
        if (times[index + 1] - times[previous] > maximum_dt_s + 1e-9
                or np.linalg.norm(poses[index, :3, 3] - poses[previous, :3, 3]) >= minimum_translation_m
                or np.degrees(angle) >= minimum_rotation_deg):
            selected.append(index)
    selected.append(len(times) - 1)
    return np.asarray(selected, dtype=int)


def relative_pose_series(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """同一时刻、同一参考系的 T_world_first/second → T_first_second。"""
    if first.shape != second.shape or first.ndim != 3 or first.shape[1:] != (4, 4):
        raise ValueError('相对位姿需要相同形状的 N×4×4 轨迹')
    return np.linalg.inv(first) @ second


def poster_plane_frame_transform(
    sheet_size_m: tuple[float, float],
    *,
    gravity_in_board: np.ndarray | None = None,
    origin_in_board: np.ndarray | None = None,
) -> np.ndarray:
    """构建以海报几何中心为原点的右手 4×4 变换（+Z 严格沿重力反方向竖直向上，+X 为海报正面朝外法向的水平投影，+Y = +Z × +X 指向操作者左侧，与机器人 base_link 对齐）。"""
    if len(sheet_size_m) != 2:
        raise ValueError('海报尺寸无效，无法构建海报平面坐标系')
    width, height = float(sheet_size_m[0]), float(sheet_size_m[1])
    if not (np.isfinite(width) and np.isfinite(height) and width > 0 and height > 0):
        raise ValueError('海报尺寸无效，无法构建海报平面坐标系')
    u_short = np.array([1.0, 0.0, 0.0]) if width <= height else np.array([0.0, 1.0, 0.0])
    front_normal = np.array([0.0, 0.0, -1.0])
    if gravity_in_board is None:
        z = u_short
        x = front_normal
    else:
        gravity = np.asarray(gravity_in_board, dtype=float)
        if gravity.ndim != 1 or gravity.shape != (3,) or not np.isfinite(gravity).all() or float(np.linalg.norm(gravity)) < 1.0:
            raise ValueError('重力向量无效，无法确定海报 +Z 朝向')
        z = -gravity / float(np.linalg.norm(gravity))
        x_proj = front_normal - float(front_normal @ z) * z
        x_norm = float(np.linalg.norm(x_proj))
        if x_norm > 1e-3:
            x = x_proj / x_norm
        else:
            # 退化情形：海报几乎完全水平（平放桌面/天花板），退回海报短边的水平投影作为 +X
            fallback = u_short - float(u_short @ z) * z
            if float(np.linalg.norm(fallback)) <= 1e-3:
                alt = np.array([0.0, 1.0, 0.0]) if width <= height else np.array([1.0, 0.0, 0.0])
                fallback = alt - float(alt @ z) * z
            x = fallback / float(np.linalg.norm(fallback))
    y = np.cross(z, x)
    y /= float(np.linalg.norm(y))
    rotation = np.vstack((x, y, z))
    if origin_in_board is None:
        origin = np.array([width * 0.5, height * 0.5, 0.0])
    else:
        origin = np.asarray(origin_in_board, dtype=float)
        if origin.ndim != 1 or origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('原点坐标无效，无法构建海报平面坐标系')
    return transform(rotation, -rotation @ origin)


def rotation_log(rotation: np.ndarray) -> np.ndarray:
    """Right-local SO(3) rotation vector (log map) matching GTSAM Rot3.Logmap."""
    return Rotation.from_matrix(rotation).as_rotvec()


def right_jacobian_inverse(rotvec: np.ndarray) -> np.ndarray:
    """Inverse right Jacobian Jr^{-1}(rotvec) on SO(3)."""
    angle = np.linalg.norm(rotvec)
    cross = skew(rotvec)
    linear = np.eye(3) + 0.5 * cross
    if angle < 1e-6:
        return linear
    coefficient = 1.0 / angle ** 2 - (1 + np.cos(angle)) / (2 * angle * np.sin(angle))
    return linear + coefficient * cross @ cross
