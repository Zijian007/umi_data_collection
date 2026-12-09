"""Immutable data boundary for task-local poster visual-inertial estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from umi.config.parameter_models import FusionParameters, ReconstructionParameters
from umi.core.geometry import validate_transform, validate_transforms
from umi.devices.x3.factory_geometry import Kb4Model
from umi.perception.poster.quality import cull_decision

class SolverProgress(Protocol):
    def __call__(self, event: str, /, **details: Any) -> None: ...


@dataclass(frozen=True)
class NaturalCamera:
    """Fixed calibration used by one camera's natural pixel factors."""

    T_cam_imu: np.ndarray
    model: Kb4Model


class PosterSolveQualityError(ValueError):
    """The joint graph failed a numerical or observation quality check."""


def natural_camera(arm_input, camera):
    if camera in arm_input.natural_cameras:
        return arm_input.natural_cameras[camera]
    if camera == 'rear':
        return NaturalCamera(arm_input.T_cam_imu, arm_input.camera_model)
    raise ValueError(f'{arm_input.arm} poster_vio 缺少 {camera} 自然特征标定')


@dataclass(frozen=True)
class PosterVioObservation:
    """One arm's time-aligned poster and natural-feature evidence."""

    arm: str
    times_s: np.ndarray  # One native-IMU timestamp per tag sighting; same-frame IDs repeat the timestamp.
    tag_ids: np.ndarray
    tag_corners_px: np.ndarray
    natural_tracks: tuple[dict[str, Any], ...] = ()
    base_tag_target_arms: tuple[str, ...] = ()
    base_tag_times_s: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    base_tag_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    base_tag_corners_px: np.ndarray = field(default_factory=lambda: np.empty((0, 4, 2), dtype=float))


@dataclass(frozen=True)
class ArmSolveInput:
    """Numerical evidence; all times are in this arm's native IMU clock."""

    observation: PosterVioObservation
    times_s: np.ndarray
    imu: np.ndarray
    seed_poses: np.ndarray
    T_cam_imu: np.ndarray
    camera_model: Kb4Model
    board_points_m: np.ndarray
    tag_indices: np.ndarray
    fusion_parameters: FusionParameters
    parameters: ReconstructionParameters
    gravity_m_s2: np.ndarray | None = None
    initial_acc_bias: np.ndarray | None = None
    seed_velocities: np.ndarray | None = None
    initial_gyro_bias: np.ndarray | None = None
    natural_cameras: dict[str, NaturalCamera] = field(default_factory=dict)
    tag_holdout_mask: np.ndarray | None = None
    tag_initialization_mask: np.ndarray | None = None
    T_imu_base_tag: np.ndarray | None = None  # Tag -> native IMU; initial rigid mount seed.
    base_tag_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    holdout_prior_nodes: np.ndarray | None = None
    holdout_prior_poses: np.ndarray | None = None
    depth_barrier_points_m: np.ndarray | None = None
    depth_barrier_indices: np.ndarray | None = None
    single_tag_factor_mask: np.ndarray | None = None
    has_recovered_inertial_seed: bool = False
    base_tag_prior_source: str = 'cross_observation_seed'

    @property
    def arm(self) -> str:
        return self.observation.arm

    @property
    def pixels(self) -> np.ndarray:
        return self.observation.tag_corners_px

    @property
    def natural_tracks(self) -> tuple[dict[str, Any], ...]:
        return self.observation.natural_tracks


@dataclass(frozen=True)
class PosterVioProblem:
    """Observation topology and clock relationships needed by the solver."""

    arms: tuple[str, ...]
    observations: tuple[PosterVioObservation, ...]
    base_tag_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    clock_offsets_s: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_arms(cls, arms: tuple[ArmSolveInput, ...], *, base_tag_specs, clock_offsets_s):
        return cls(tuple(arm_input.arm for arm_input in arms), tuple(arm_input.observation for arm_input in arms),
                   base_tag_specs, clock_offsets_s)


@dataclass(frozen=True)
class PosterVioQuality:
    """Quality evidence; convergence alone is never a publish decision."""

    status: str
    observations_per_arm: dict[str, int]
    reprojection_rms_px: float | None
    position_support_fraction: dict[str, float]
    actual_error: str = 'not_measured'


@dataclass(frozen=True)
class PosterVioResult:
    """A solver result in one task-local poster coordinate frame."""

    trajectories: dict[str, np.ndarray]
    quality: PosterVioQuality
    arm_evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    viz_landmarks: dict[str, dict[str, Any]] = field(default_factory=dict)


def track_key(track):
    return track.get('camera', 'rear'), track['track_id']


def natural_training(track):
    return (~np.asarray(track['holdout_mask']) if 'holdout_mask' in track
            else np.ones(len(track['pixels']), dtype=bool))


def training_tags(arm_input):
    return (np.ones(len(arm_input.pixels), dtype=bool) if arm_input.tag_holdout_mask is None
            else ~np.asarray(arm_input.tag_holdout_mask))


def _training_spans_time(times: np.ndarray, parameters: ReconstructionParameters) -> bool:
    vio = parameters.poster_vio
    return (np.ptp(times) >= vio.minimum_time_span_s
            and np.max(np.diff(times)) <= vio.maximum_observation_gap_s)


def _validate_core_arrays(arm_input: ArmSolveInput, times: np.ndarray, poses: np.ndarray,
                          imu: np.ndarray, points: np.ndarray, pixels: np.ndarray, indices: np.ndarray) -> None:
    if (times.ndim != 1 or len(times) < 3 or len(times) >= 1_000_000
            or not np.isfinite(times).all() or not np.all(np.diff(times) > 0)):
        raise ValueError(f'{arm_input.arm} poster_vio 时间轴必须有限、严格递增且至少有三个节点')
    if poses.shape != (len(times), 4, 4):
        raise ValueError(f'{arm_input.arm} poster_vio 初始位姿必须是 [N,4,4]')
    validate_transforms(poses)
    validate_transform(arm_input.T_cam_imu)
    if (imu.ndim != 2 or imu.shape[1] < 7 or len(imu) < 2 or not np.isfinite(imu).all()
            or not np.all(np.diff(imu[:, 0]) > 0)
            or imu[0, 0] > times[0] or imu[-1, 0] < times[-1]):
        raise ValueError(f'{arm_input.arm} poster_vio IMU 必须完整覆盖节点时间且有限、严格递增')
    if (points.ndim != 3 or points.shape[1:] != (4, 3) or not len(points)
            or not np.isfinite(points).all()):
        raise ValueError(f'{arm_input.arm} 海报板角点必须是有限 [M,4,3]')
    if pixels.shape != (len(points), 4, 2) or not np.isfinite(pixels).all():
        raise ValueError(f'{arm_input.arm} 海报像素角点形状或数值无效')
    if (indices.shape != (len(points),) or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= len(times))
            or len(np.unique(indices)) < 3):
        raise ValueError(f'{arm_input.arm} 海报观测节点索引无效或时刻不足')


def _validate_optional_priors_and_barriers(arm_input: ArmSolveInput, node_count: int) -> None:
    if (arm_input.holdout_prior_nodes is None) != (arm_input.holdout_prior_poses is None):
        raise ValueError(f'{arm_input.arm} 留出位姿先验输入必须成对提供')
    if arm_input.holdout_prior_nodes is not None:
        prior_nodes = np.asarray(arm_input.holdout_prior_nodes)
        prior_poses = np.asarray(arm_input.holdout_prior_poses)
        if (prior_nodes.ndim != 1 or not np.issubdtype(prior_nodes.dtype, np.integer)
                or prior_poses.shape != (len(prior_nodes), 4, 4)
                or np.any(prior_nodes < 0) or np.any(prior_nodes >= node_count)):
            raise ValueError(f'{arm_input.arm} 留出位姿先验形状或节点无效')
        validate_transforms(prior_poses)
    if (arm_input.depth_barrier_points_m is None) != (arm_input.depth_barrier_indices is None):
        raise ValueError(f'{arm_input.arm} 正深度屏障输入必须成对提供')
    if arm_input.depth_barrier_points_m is not None:
        barrier_points = np.asarray(arm_input.depth_barrier_points_m)
        barrier_indices = np.asarray(arm_input.depth_barrier_indices)
        if (barrier_points.ndim != 3 or barrier_points.shape[1:] != (4, 3)
                or not len(barrier_points) or not np.isfinite(barrier_points).all()
                or barrier_indices.shape != (len(barrier_points),)
                or not np.issubdtype(barrier_indices.dtype, np.integer)
                or np.any(barrier_indices < 0) or np.any(barrier_indices >= node_count)):
            raise ValueError(f'{arm_input.arm} 正深度屏障输入形状或数值无效')


def _validate_tag_masks(arm_input: ArmSolveInput, times: np.ndarray, points: np.ndarray, indices: np.ndarray) -> None:
    vio = arm_input.parameters.poster_vio
    if arm_input.tag_holdout_mask is not None:
        held = np.asarray(arm_input.tag_holdout_mask)
        if held.shape != (len(points),) or held.dtype != np.bool_:
            raise ValueError(f'{arm_input.arm} poster_vio 留出掩膜必须是逐标签布尔数组')
        for node in np.unique(indices):
            if len(np.unique(held[indices == node])) != 1:
                raise ValueError(f'{arm_input.arm} poster_vio 必须按完整标签时刻留出')
        training_times = np.unique(times[indices[~held]])
        if len(training_times) < vio.minimum_training_observation_times:
            raise PosterSolveQualityError(f'{arm_input.arm} poster_vio 留出后训练标签时刻不足')
        if np.any(held[indices == np.min(indices)]) or np.any(held[indices == np.max(indices)]):
            raise ValueError(f'{arm_input.arm} poster_vio 留出必须保留首尾标签时刻用于训练')
        if not _training_spans_time(training_times, arm_input.parameters):
            raise PosterSolveQualityError(f'{arm_input.arm} poster_vio 留出后训练标签时间覆盖不足')
    if arm_input.tag_initialization_mask is not None:
        kept = np.asarray(arm_input.tag_initialization_mask)
        if kept.shape != (len(points),) or kept.dtype != np.bool_:
            raise ValueError('poster_vio 初始化选择必须是逐标签布尔数组')
        training = training_tags(arm_input)
        decision = cull_decision(~kept[training], indices[training], times[indices[training]],
                                 arm_input.parameters.poster, vio.minimum_training_observation_times)
        if np.any(~kept[training]) and not decision['allowed']:
            raise PosterSolveQualityError('poster_vio 初始化选择超过原始训练预算或时间覆盖不足')
        remaining_times = np.unique(times[indices[kept & training]])
        if (len(remaining_times) < vio.minimum_training_observation_times
                or not _training_spans_time(remaining_times, arm_input.parameters)):
            raise PosterSolveQualityError('poster_vio 初始化选择的剩余训练时间覆盖不足')
    if arm_input.single_tag_factor_mask is not None:
        single = np.asarray(arm_input.single_tag_factor_mask)
        if (single.shape != (len(points),) or single.dtype != np.bool_
                or arm_input.tag_initialization_mask is None
                or np.any(single & (arm_input.tag_initialization_mask | ~training_tags(arm_input)))):
            raise ValueError('poster_vio 单标签补充因子必须来自未用于初始化的训练角点')


def _validate_initial_states_and_cameras(arm_input: ArmSolveInput, node_count: int) -> None:
    for name, value, shape in (('gravity', arm_input.gravity_m_s2, (3,)),
                               ('acc_bias', arm_input.initial_acc_bias, (3,)),
                               ('gyro_bias', arm_input.initial_gyro_bias, (3,)),
                               ('velocities', arm_input.seed_velocities, (node_count, 3))):
        if value is not None and (np.asarray(value).shape != shape or not np.isfinite(value).all()):
            raise ValueError(f'{arm_input.arm} poster_vio {name} 初值无效')
    if arm_input.T_imu_base_tag is not None:
        validate_transform(arm_input.T_imu_base_tag)
        if arm_input.base_tag_prior_source not in (
            'cross_observation_seed',
            'kit_calibrated_extrinsic',
        ):
            raise ValueError(f'{arm_input.arm} base tag 安装种子来源无效')
    base_indices = np.asarray(arm_input.base_tag_indices)
    if (base_indices.ndim != 1 or not np.issubdtype(base_indices.dtype, np.integer)
            or np.any(base_indices < 0) or np.any(base_indices >= node_count)):
        raise ValueError(f'{arm_input.arm} poster_vio base tag 节点索引无效')
    if arm_input.gravity_m_s2 is not None and not np.isclose(
            np.linalg.norm(arm_input.gravity_m_s2), arm_input.fusion_parameters.gravity_m_s2, atol=1e-6):
        raise ValueError(f'{arm_input.arm} poster_vio 重力模长不符合配置')
    if set(arm_input.natural_cameras) - {'front', 'rear'}:
        raise ValueError('poster_vio 自然特征标定只允许 front/rear')
    for camera in arm_input.natural_cameras.values():
        validate_transform(camera.T_cam_imu)


def validate_arm_input(arm_input: ArmSolveInput) -> None:
    """Check numeric states and observation alignment before building the graph."""
    times, poses, imu = map(np.asarray, (arm_input.times_s, arm_input.seed_poses, arm_input.imu))
    points, pixels, indices = map(np.asarray, (arm_input.board_points_m, arm_input.pixels, arm_input.tag_indices))
    _validate_core_arrays(arm_input, times, poses, imu, points, pixels, indices)
    _validate_optional_priors_and_barriers(arm_input, len(times))
    _validate_tag_masks(arm_input, times, points, indices)
    _validate_initial_states_and_cameras(arm_input, len(times))
    _validate_natural_tracks(arm_input, len(times))


def _validate_natural_tracks(arm_input: ArmSolveInput, node_count: int) -> None:
    track_ids = set()
    for track in arm_input.natural_tracks:
        if not isinstance(track, dict):
            raise ValueError(f'{arm_input.arm} 自然特征轨迹必须是字典')
        try:
            track_id = track['track_id']
            nodes = np.asarray(track['node_indices'])
            track_pixels = np.asarray(track['pixels'], dtype=float)
            initial_point = np.asarray(track['initial_point_m'], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'{arm_input.arm} 自然特征轨迹字段不完整') from error
        camera = track.get('camera', 'rear')
        if camera not in ('front', 'rear'):
            raise ValueError('poster_vio 自然特征相机必须是 front/rear')
        if type(track_id) is not int or not 0 <= track_id < 1_000_000 or (camera, track_id) in track_ids:
            raise ValueError(f'{arm_input.arm} 自然特征轨迹 ID 必须唯一且在命名空间内')
        track_ids.add((camera, track_id))
        if (nodes.ndim != 1 or len(nodes) < 2 or not np.issubdtype(nodes.dtype, np.integer)
                or np.any(np.diff(nodes) <= 0) or np.any(nodes < 0) or np.any(nodes >= node_count)):
            raise ValueError(f'{arm_input.arm} 自然特征轨迹节点索引无效')
        if track_pixels.shape != (len(nodes), 2) or not np.isfinite(track_pixels).all():
            raise ValueError(f'{arm_input.arm} 自然特征轨迹像素形状或数值无效')
        if 'holdout_mask' in track:
            held = np.asarray(track['holdout_mask'])
            if held.shape != (len(nodes),) or held.dtype != np.bool_ or np.count_nonzero(~held) < 2:
                raise ValueError(f'{arm_input.arm} 自然点留出掩膜无效或训练观测不足')
        if initial_point.shape != (3,) or not np.isfinite(initial_point).all():
            raise ValueError(f'{arm_input.arm} 自然特征初始三维点无效')
        natural_camera(arm_input, camera)


def _validate_observation(observation, arms: tuple[str, ...]) -> None:
    if observation.arm not in arms:
        raise ValueError(f'观测手不在任务 arms 中：{observation.arm}')
    times = np.asarray(observation.times_s)
    tag_ids = np.asarray(observation.tag_ids)
    corners = np.asarray(observation.tag_corners_px)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or not np.all(np.diff(times) >= 0) or len(np.unique(times)) < 2):
        raise ValueError('poster_vio 观测时间必须有限、不下降且至少包含两个时刻')
    if tag_ids.ndim != 1 or corners.ndim != 3 or corners.shape[1:] != (4, 2):
        raise ValueError('poster_vio 标签观测形状必须是 ids[N] 和 corners[N,4,2]')
    if (len(tag_ids) != len(corners) or len(times) != len(tag_ids)
            or not np.issubdtype(tag_ids.dtype, np.integer)):
        raise ValueError('poster_vio 标签 id 与角点数量或类型不一致')
    if not np.isfinite(corners).all():
        raise ValueError('poster_vio 标签角点不能包含非有限值')
    if (np.any(tag_ids < 0) or np.any(tag_ids >= 100)
            or len(set(zip(times.tolist(), tag_ids.tolist()))) != len(tag_ids)):
        raise ValueError('poster_vio 标签 ID 越界或同帧重复')
    targets = tuple(observation.base_tag_target_arms)
    base_times = np.asarray(observation.base_tag_times_s)
    base_ids = np.asarray(observation.base_tag_ids)
    base_corners = np.asarray(observation.base_tag_corners_px)
    if (base_times.ndim != 1 or len(targets) != len(base_times) or base_ids.shape != (len(targets),)
            or base_corners.shape != (len(targets), 4, 2)
            or any(target not in arms for target in targets)
            or not np.isfinite(base_times).all() or not np.all(np.diff(base_times) >= 0)
            or not np.issubdtype(base_ids.dtype, np.integer)
            or np.any(base_ids < 0) or np.any(base_ids >= 100)
            or not np.isfinite(base_corners).all()):
        raise ValueError('poster_vio 夹爪 base tag 观测契约无效')
    if len(targets) and len(set(zip(base_times.tolist(), base_ids.tolist(), targets))) != len(targets):
        raise ValueError('poster_vio 夹爪 base tag 同一时刻重复观测')


def validate_problem(request: PosterVioProblem) -> None:
    """Reject ambiguous task-local inputs before any numerical backend starts."""
    if not request.arms or len(set(request.arms)) != len(request.arms):
        raise ValueError('poster_vio 必须声明不重复的使用手')
    if set(request.arms) - {'left', 'right'}:
        raise ValueError('poster_vio 只支持 left/right 使用手')
    if (len(request.observations) != len(request.arms)
            or {arm_input.arm for arm_input in request.observations} != set(request.arms)):
        raise ValueError('poster_vio 每只使用手都必须提供观测对象')
    if set(request.base_tag_specs) - set(request.arms):
        raise ValueError('poster_vio base tag 配置包含未知手')
    ids = []
    for arm, spec in request.base_tag_specs.items():
        if (type(spec.get('id')) is not int or not 0 <= spec['id'] < 100
                or type(spec.get('size_m')) not in (int, float) or not math.isfinite(spec['size_m'])
                or spec['size_m'] <= 0):
            raise ValueError(f'{arm} poster_vio base tag 配置无效')
        if spec['id'] in ids:
            raise ValueError('poster_vio 左右手 base tag ID 必须不同')
        if spec.get('dictionary', 'DICT_4X4_100') != 'DICT_4X4_100':
            raise ValueError('base tag 字典必须为 DICT_4X4_100')
        if spec.get('T_camera_base_tag') is not None:
            validate_transform(np.asarray(spec['T_camera_base_tag'], dtype=float))
        ids.append(spec['id'])
    if request.clock_offsets_s and (
            set(request.clock_offsets_s) != set(request.arms)
            or any(not math.isfinite(float(value)) for value in request.clock_offsets_s.values())):
        raise ValueError('poster_vio 双手时钟偏移必须覆盖全部手且为有限数')
    for observation in request.observations:
        _validate_observation(observation, request.arms)
        if len(observation.base_tag_times_s) and set(request.clock_offsets_s) != set(request.arms):
            raise ValueError('base tag 跨手观测需要完整的本机 IMU 到任务时钟偏移')
        for owner, tag_id in zip(observation.base_tag_target_arms, observation.base_tag_ids):
            if owner not in request.base_tag_specs or request.base_tag_specs[owner]['id'] != int(tag_id):
                raise ValueError('base tag 观测 ID 与所有手归属不匹配')


@dataclass(frozen=True)
class PosterVioPolicy:
    minimum_tag_frames: int = 8
    maximum_observation_gap_s: float = 0.5
    minimum_time_span_s: float = 1.0

    def __post_init__(self):
        if (type(self.minimum_tag_frames) is not int or self.minimum_tag_frames < 2
                or not np.isfinite(self.maximum_observation_gap_s) or self.maximum_observation_gap_s <= 0
                or not np.isfinite(self.minimum_time_span_s) or self.minimum_time_span_s <= 0):
            raise ValueError('poster_vio 观测质量门槛无效')


def assess_observations(request: PosterVioProblem, policy: PosterVioPolicy = PosterVioPolicy()) -> PosterVioQuality:
    """Return a conservative quality result before any optimizer is invoked."""
    validate_problem(request)
    observations = {observation.arm: observation for observation in request.observations}
    counts: dict[str, int] = {}
    support: dict[str, float] = {}
    rejected = False
    for arm in request.arms:
        observation: PosterVioObservation = observations[arm]
        times = np.unique(np.asarray(observation.times_s, dtype=float))
        counts[arm] = int(len(observation.times_s))
        span = float(times[-1] - times[0])
        gaps = np.diff(times)
        support[arm] = float(np.mean(gaps <= policy.maximum_observation_gap_s)) if len(gaps) else 0.0
        rejected |= len(times) < policy.minimum_tag_frames or span < policy.minimum_time_span_s
        rejected |= bool(len(gaps) and np.max(gaps) > policy.maximum_observation_gap_s)
    return PosterVioQuality(
        status='insufficient_observations' if rejected else 'ready',
        observations_per_arm=counts,
        reprojection_rms_px=None,
        position_support_fraction=support,
    )


def validate_result(result: PosterVioResult, arms: tuple[str, ...]) -> None:
    """Validate the numerical result shape and finite quality metrics."""
    if set(result.trajectories) != set(arms):
        raise ValueError('poster_vio 轨迹必须覆盖全部使用手')
    quality = result.quality
    if quality.status not in {'ready', 'solved', 'rejected', 'insufficient_observations'}:
        raise ValueError(f'未知 poster_vio 质量状态：{quality.status}')
    if set(quality.observations_per_arm) != set(arms):
        raise ValueError('poster_vio 质量证据必须覆盖全部使用手')
    if (set(quality.position_support_fraction) != set(arms)
            or any(not math.isfinite(value) or not 0 <= value <= 1
                   for value in quality.position_support_fraction.values())):
        raise ValueError('poster_vio 位置支持比例必须覆盖全部手且位于 [0,1]')
    if quality.reprojection_rms_px is not None and (
            not math.isfinite(quality.reprojection_rms_px) or quality.reprojection_rms_px < 0):
        raise ValueError('poster_vio 重投影 RMS 必须为有限非负数')
    for arm, trajectory in result.trajectories.items():
        array = np.asarray(trajectory)
        if array.ndim != 3 or array.shape[1:] != (4, 4) or len(array) < 2 or not np.isfinite(array).all():
            raise ValueError(f'poster_vio {arm} 轨迹必须是有限的 [N,4,4]')
        validate_transforms(array)
