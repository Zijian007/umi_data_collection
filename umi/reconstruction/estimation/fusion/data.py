"""独立融合的观测、状态和坐标约定。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from umi.core.geometry import imu_from_camera
from umi.core.timing import canonical_to_video_seconds


@dataclass(frozen=True)
class LensView:
    """只读视图：封装独立融合每镜头字典键（R_CI / lever / obs / mapid / chains）。"""

    R_cam_imu: np.ndarray
    lever_m: np.ndarray
    observations: dict[int, tuple[np.ndarray, np.ndarray]]
    map_ids: dict[int, int]
    chains: list[tuple[int, int]]

    @classmethod
    def from_dict(cls, lens: dict) -> LensView:
        return cls(
            R_cam_imu=lens['R_CI'],
            lever_m=lens['lever'],
            observations=lens['obs'],
            map_ids=lens.get('mapid', {}),
            chains=lens['chains'],
        )


@dataclass(frozen=True)
class FusionInputs:
    observations: dict
    map_ids: dict
    imu_video_clock: np.ndarray  # t_video_s, gyro xyz, acc xyz
    video_times_s: np.ndarray | None
    camera: dict
    rear_rotation: np.ndarray
    rear_lever: np.ndarray
    poster: object | None = None
    rear_camera: dict | None = None
    front_covariances: dict = field(default_factory=dict)


@dataclass(frozen=True)
class TrajectorySeed:
    """Pose and velocity guesses on the video timeline for the poster graph."""

    video_times_s: np.ndarray
    T_world_imu: np.ndarray
    velocities: np.ndarray


@dataclass(frozen=True)
class FusionSolution:
    video_times_s: np.ndarray
    T_world_imu: np.ndarray
    velocities: np.ndarray
    gyro_biases: np.ndarray
    acc_biases: np.ndarray
    segments: tuple
    evidence: dict


@dataclass(frozen=True)
class FusionOutput:
    tum: np.ndarray
    evidence: dict

    @property
    def video_times_s(self) -> np.ndarray:
        return canonical_to_video_seconds(self.tum[:, 0])


def retime_rear(inputs, measured):
    """dual 地图定位也换到工作镜头视频时钟，不跨丢帧或地图切换插值。"""
    transform = imu_from_camera(measured)
    observations, maps = inputs.observations['rear'], inputs.map_ids['rear']
    offset = (measured['cam_time_offset_ns']-inputs.camera['cam_time_offset_ns'])/1e9
    if inputs.video_times_s is None:
        raise ValueError('正式 rear 时差修正必须提供真实视频时间轴')
    indices = sorted(observations)
    times = inputs.video_times_s[indices]+offset
    result, result_maps = {}, {}
    insertion_points = np.searchsorted(times, inputs.video_times_s) if indices else ()
    for k, right in enumerate(insertion_points):
        query = inputs.video_times_s[k]
        exact = next((i for i in (right,right-1) if 0 <= i < len(times) and abs(times[i]-query) <= 1e-9), None)
        if exact is not None:
            source = indices[exact]
            result[k] = observations[source]
            if source in maps:
                result_maps[k] = maps[source]
        elif 0 < right < len(times):
            a, b = indices[right - 1:right + 1]
            if b != a + 1 or maps.get(a) != maps.get(b):
                continue
            fraction = (query - times[right - 1]) / (times[right] - times[right - 1])
            pa, ra = observations[a]
            pb, rb = observations[b]
            rotation = Slerp(times[right - 1:right + 1], Rot.from_matrix([ra, rb]))([query]).as_matrix()[0]
            result[k] = ((1 - fraction) * pa + fraction * pb, rotation)
            if a in maps:
                result_maps[k] = maps[a]
    return replace(inputs, observations=dict(inputs.observations,rear=result), map_ids=dict(inputs.map_ids,rear=result_maps),
                   rear_rotation=transform[:3,:3], rear_lever=np.linalg.inv(transform)[:3,3])


@dataclass(frozen=True)
class MapAnchor:
    lens: str
    chain: int


@dataclass(frozen=True)
class PoseAnchor:
    T_world_imu_at_start: np.ndarray


@dataclass(frozen=True)
class MapPlacements:
    chains: dict
    groups: dict
    segments: dict
    initial_imu_poses: dict
    world_anchor: MapAnchor | PoseAnchor
    dropped: list
    gates: list
    initial_velocities: np.ndarray | None = None
