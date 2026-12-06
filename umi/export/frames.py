"""导出阶段位姿编码（重建已直接发布实测法兰位姿，不再做 TCP 二次换算）。"""

from __future__ import annotations

import numpy as np

POSE_FRAME = 'world'
IDENTITY_ARM_POSE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)


def matrix_to_rot6d(matrices: np.ndarray) -> np.ndarray:
    """将 (..., 3, 3) 旋转矩阵转为 G2 rot6d（前两列按列拼接）。"""
    matrices = np.asarray(matrices, dtype=float)
    return np.concatenate((matrices[..., :, 0], matrices[..., :, 1]), axis=-1)
