"""导出阶段位姿参考系对齐（TCP → 真机左右末端法兰）。"""

from __future__ import annotations

import numpy as np

from umi.config.operational_settings import (
    DEFAULT_EXPORT_POSE_TARGET as DEFAULT_POSE_TARGET,
    EXPORT_POSE_TARGETS as POSE_TARGETS,
)
from umi.core.arms import ARMS

POSE_FRAME = 'world'
G2_OMNIPICKER_TCP_CONVENTION = 'genie_omnipicker_axes_v1'
G2_END_TO_TCP_Z_M = 0.14918
_URDF_REFERENCE = 'genie_robot_description/urdf/G2_t2_crs/G2_t2_crs_omnipicker.urdf'
IDENTITY_ARM_POSE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)

TARGET_LINKS = {
    'tcp': {'left': 'gripper_l_center_link', 'right': 'gripper_r_center_link'},
    'g2_flange': {'left': 'arm_l_end_link', 'right': 'arm_r_end_link'},
}


def _tcp_to_flange(*, flip_xy: bool) -> np.ndarray:
    matrix = np.eye(4, dtype=float)
    if flip_xy:
        matrix[0, 0] = -1.0
        matrix[1, 1] = -1.0
    matrix[2, 3] = -G2_END_TO_TCP_Z_M
    return matrix


T_TCP_TO_G2_FLANGE = {
    'left': _tcp_to_flange(flip_xy=False),
    'right': _tcp_to_flange(flip_xy=True),
}


def resolve_pose_transforms(
    pose_target: str, tcp_frames: dict, *, arms: tuple[str, ...] = ARMS
) -> tuple[dict[str, np.ndarray], dict]:
    """按导出目标解析各手右乘刚体变换矩阵及审计元数据。"""
    if pose_target not in POSE_TARGETS:
        raise ValueError(f'不支持的导出位姿目标：{pose_target}')
    selected_arms = tuple(arm for arm in ARMS if arm in arms)
    if not selected_arms or set(arms) - set(ARMS):
        raise ValueError(f'无效的导出手集合：{arms!r}')
    if pose_target == 'tcp':
        transforms = {arm: np.eye(4, dtype=float) for arm in selected_arms}
        alignment = dict(
            pose_target='tcp',
            target_links={arm: TARGET_LINKS['tcp'][arm] for arm in selected_arms},
            T_tcp_to_target={arm: matrix.tolist() for arm, matrix in transforms.items()},
        )
        return transforms, alignment
    if not isinstance(tcp_frames, dict):
        raise ValueError(
            f'导出 g2_flange 要求 {selected_arms[0]} 的 tcp_frames.convention 为 {G2_OMNIPICKER_TCP_CONVENTION}'
        )
    for arm in selected_arms:
        frame = tcp_frames.get(arm)
        convention = frame.get('convention') if isinstance(frame, dict) else None
        if convention != G2_OMNIPICKER_TCP_CONVENTION:
            raise ValueError(
                f'导出 g2_flange 要求 {arm} 的 tcp_frames.convention 为 {G2_OMNIPICKER_TCP_CONVENTION}'
            )
    transforms = {arm: T_TCP_TO_G2_FLANGE[arm].copy() for arm in selected_arms}
    alignment = dict(
        pose_target='g2_flange',
        source_tcp_convention=G2_OMNIPICKER_TCP_CONVENTION,
        urdf_reference=_URDF_REFERENCE,
        target_links={arm: TARGET_LINKS['g2_flange'][arm] for arm in selected_arms},
        T_tcp_to_target={arm: matrix.tolist() for arm, matrix in transforms.items()},
    )
    return transforms, alignment


def matrix_to_rot6d(matrices: np.ndarray) -> np.ndarray:
    """将 (..., 3, 3) 旋转矩阵转为 G2 rot6d（前两列按列拼接）。"""
    matrices = np.asarray(matrices, dtype=float)
    return np.concatenate((matrices[..., :, 0], matrices[..., :, 1]), axis=-1)
