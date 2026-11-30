"""各轨迹后端共用的帧网格、位姿和验收证据。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from umi.store.coordinates import OutputCoordinates

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class FusedTrajectory:
    """IMU 位姿位于调用方声明的参考系；可为固定场景或单次局部坐标。"""
    T_reference_imu: np.ndarray
    tracked: np.ndarray
    front_tracked: np.ndarray
    evidence: dict


@dataclass(frozen=True)
class BackendResult:
    """Validated IMU tracks on each recording's exposure grid."""

    trajectories: dict[str, FusedTrajectory]
    video_times_s: dict[str, np.ndarray]
    coordinates: OutputCoordinates
    evidence: dict = field(default_factory=dict)

    @classmethod
    def from_recordings(cls, trajectories, recordings, record, *, source_map=None):
        return cls(trajectories, {arm: recordings[arm].video_times_s for arm in trajectories},
                   OutputCoordinates.from_record(record, source_map=source_map),
                   OutputCoordinates.evidence_from_record(record))
