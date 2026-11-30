"""poster_vio 联合因子图唯一键空间与稀疏消元顺序契约。

集中管理全图的全部 GTSAM 变量前缀与命名空间偏移：
- `x / v / b`：每手关键帧 IMU 位姿、速度、零偏（步长 `1_000_000`，由 `InertialGraphKeys` 管理）；
- `p`：稀疏自然特征点 `Point3`（按 `arm_index * 2 + camera_idx` 百万级偏移隔离）；
- `l0`：共享环境海报板位姿 `Pose3`；
- `t<arm>`：跨手基座标签刚性安装 `Pose3`；
- `m<k> / s<k>`：工作镜头局部前图放置 `Pose3` 与对数尺度。
"""

from __future__ import annotations

import gtsam

from umi.reconstruction.estimation.inertial import InertialGraphKeys


class VioKeySpace:
    """Declared GTSAM symbol namespaces and sparsity-preserving elimination ordering."""

    ARM_STRIDE = 1_000_000
    BOARD_KEY = gtsam.symbol('l', 0)

    @classmethod
    def arm_inertial(cls, arm_index: int) -> InertialGraphKeys:
        return InertialGraphKeys(arm_index * cls.ARM_STRIDE)

    @classmethod
    def natural_point(cls, arm_index: int, camera: str, track_id: int) -> int:
        # X/V/B keep one namespace per arm; P keeps one per arm AND camera.
        return gtsam.symbol('p', (arm_index * 2 + ('rear', 'front').index(camera)) * cls.ARM_STRIDE + track_id)

    @staticmethod
    def base_tag(arm_index: int) -> int:
        return gtsam.symbol('t', arm_index)

    @staticmethod
    def front_map(arm_index: int, map_index: int) -> tuple[int, int]:
        # The joint solver supports up to two arms.
        index = 2 * map_index + arm_index
        return gtsam.symbol('m', index), gtsam.symbol('s', index)

    @classmethod
    def elimination_ordering(cls, values, arms, keys_by_arm, board_key, base_tag_keys) -> gtsam.Ordering:
        """Eliminate landmarks first, then interleaved arm states, then global separators."""
        ordering = gtsam.Ordering()
        for key in list(values.keys()):
            if chr(gtsam.Symbol(key).chr()) == 'p':
                ordering.push_back(key)
        # Preserve temporal locality after landmark elimination. Sorting all B
        # then all V then all X can create a dense state clique across the IMU chain.
        for item in arms:
            keys = keys_by_arm[item.arm]
            for index in range(len(item.times_s)):
                for key in (keys.pose(index), keys.velocity(index), keys.bias(index)):
                    ordering.push_back(key)
        # Global separators (board pose, base-tag mounts, front-map placements)
        # stay last so sparse elimination does not couple both arms densely.
        ordering.push_back(board_key)
        for key in base_tag_keys.values():
            ordering.push_back(key)
        for arm_index, item in enumerate(arms):
            for index in range(len(item.front_maps)):
                for key in cls.front_map(arm_index, index):
                    ordering.push_back(key)
        return ordering
