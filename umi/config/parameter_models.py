"""相机、轨迹和标定算法的不可变参数模型；不读取文件或执行计算。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from functools import cache, cached_property
from types import MappingProxyType
from typing import Any, get_type_hints


@dataclass(frozen=True)
class VideoCropParameters:
    size_px: int
    offset_x_px: int
    offset_y_px: int


@dataclass(frozen=True)
class VideoParameters:
    crop: VideoCropParameters
    frame_step: int
    size_px: int
    codec: str
    pixel_format: str
    resize_filter: str
    crf: int
    preset: str
    keep_audio: bool
    audio_bitrate_kbps: int


@dataclass(frozen=True)
class ImuParameters:
    gyro_noise: float
    acc_noise: float
    gyro_bias_rw: float
    acc_bias_rw: float


@dataclass(frozen=True)
class FusionParameters:
    gravity_m_s2: float
    step: int
    node_stride: int
    position_sigma_m: float
    maximum_relative_scale_std: float
    other_lens_rms_m: float
    other_lens_rotation_deg: float
    lever_sigma_m: float
    split_rotation_deg: float
    refine_chain_pairs: int
    group_scale_ratio: float
    acc_noise: float
    gyro_noise: float
    acc_bias_rw: float
    gyro_bias_rw: float
    integration_covariance: float
    huber: float
    visual_rotation_sigma_deg: float
    scale_prior_sigma: float
    gauge_rotation_sigma_rad: float
    rotation_prior_sigma_rad: float
    gauge_position_sigma_m: float
    position_prior_sigma_m: float
    acc_bias_prior_sigma: float
    gyro_bias_prior_sigma: float
    velocity_prior_sigma_m_s: float
    initial_static_gyro_rad_s: float
    initial_bias_max_samples: int
    initial_bias_min_samples: int
    minimum_alignment_pairs: int
    minimum_chain_pairs: int
    gravity_tolerance_m_s2: float
    maximum_acc_bias_m_s2: float
    minimum_common_frames: int
    lm_iterations: int
    linear_iterations: int
    linear_tolerance: float


@dataclass(frozen=True)
class ZuptParameters:
    enabled: bool
    half_window_s: float
    minimum_samples: int
    maximum_gyro_rad_s: float
    maximum_acc_norm_std_m_s2: float
    velocity_sigma_m_s: float


@dataclass(frozen=True)
class BoardParameters:
    tag_size_mm: float
    intrinsics_step: int
    validation_step: int
    detection_upscale: float
    minimum_pnp_tags: int
    minimum_reference_tags: int
    normalized_inlier_threshold: float
    minimum_bearing_z: float
    refinement_iterations: int
    minimum_comparison_frames: int
    coverage_reach: float
    coverage_percentile: float
    minimum_direction_frames: int


@dataclass(frozen=True)
class GravityParameters:
    window_s: float
    maximum_gyro_deg_s: float
    maximum_acc_norm_std_m_s2: float
    minimum_samples: int
    gravity_m_s2: float
    distinct_direction_cosine: float
    minimum_window_span_fraction: float


@dataclass(frozen=True)
class TrajectoryValidationParameters:
    config: str


@dataclass(frozen=True)
class CheckParameters:
    ate_fail_mm: float
    ate_warn_mm: float
    scale_warn: float
    scale_fail: float
    minimum_board_frames: int
    minimum_board_extent_m: float
    intrinsics_minimum_corners: int
    intrinsics_minimum_reach: float
    intrinsics_mean_reprojection_px: float
    camera_imu_minimum_corners: int
    minimum_gyro_p95_rad_s: float
    minimum_accel_std_m_s2: float
    maximum_board_gap_s: float
    camera_imu_mean_reprojection_px: float
    cross_lens_axial_baseline_min_mm: float
    cross_lens_axial_baseline_max_mm: float
    cross_lens_lateral_offset_max_mm: float
    cross_lens_optical_tilt_max_deg: float
    cross_lens_total_rotation_max_deg: float
    cross_lens_time_offset_diff_max_ms: float
    cross_lens_time_offset_diff_fail_ms: float
    gravity_residual_m_s2: float
    minimum_gravity_directions: int


@dataclass(frozen=True)
class FactoryParameters:
    maximum_fit_rms_px: float
    maximum_fit_p99_px: float
    maximum_recording_ray_difference_deg: float
    minimum_holdout_frames: int
    holdout_warn_rms_px: float


@dataclass(frozen=True)
class IntrinsicsSelectionParameters:
    enabled: bool
    screen_step: int
    min_tags: int
    blur_sharpness_ratio: float
    target_frames: int
    center_radius: float
    outer_radius: float
    max_center_frames: int
    max_mid_frames_per_quadrant: int
    max_outer_frames_per_sector: int
    outlier_refinement_enabled: bool
    outlier_frame_rms_px: float
    minimum_frames_after_prune: int


@dataclass(frozen=True)
class CameraImuSelectionParameters:
    enabled: bool
    min_tags: int
    max_pnp_reproj_deg: float
    blur_sharpness_ratio: float
    max_blur_drop_gap_s: float
    imu_margin_s: float
    minimum_kept_frames: int
    coarse_toff_prealign_enabled: bool
    coarse_toff_min_corr: float
    coarse_toff_min_apply_ms: float


@dataclass(frozen=True)
class CalibrationParameters:
    schema_version: int
    imu: ImuParameters
    board: BoardParameters
    intrinsics_selection: IntrinsicsSelectionParameters
    camera_imu_selection: CameraImuSelectionParameters
    gravity: GravityParameters
    trajectory_validation: TrajectoryValidationParameters
    checks: CheckParameters
    factory: FactoryParameters

@dataclass(frozen=True)
class RecordingPairingParameters:
    start_tolerance_s: float
    duration_tolerance_s: float


@dataclass(frozen=True)
class RecordingPreflightParameters:
    minimum_duration_s: float
    static_window_s: float
    maximum_static_gyro_rad_s: float
    maximum_static_gravity_deviation_m_s2: float
    maximum_static_acc_std_m_s2: float
    maximum_shutter_s: float
    maximum_shutter_variation: float


@dataclass(frozen=True)
class RecordingParameters:
    pairing: RecordingPairingParameters
    preflight: RecordingPreflightParameters
    video: VideoParameters


@dataclass(frozen=True)
class InitialTagParameters:
    dictionary: int
    id: int
    size_m: float


@dataclass(frozen=True)
class SharedOrbParameters:
    features: int
    scale_factor: float
    levels: int
    initial_fast: int
    minimum_fast: int
    far_points_map_units: float
    initial_tag: InitialTagParameters


@dataclass(frozen=True)
class ImuNoiseParameters:
    acc_noise: float
    gyro_noise: float
    acc_bias_rw: float
    gyro_bias_rw: float
    integration_covariance: float


@dataclass(frozen=True)
class InitialGyroBiasParameters:
    static_gyro_rad_s: float
    minimum_samples: int
    maximum_samples: int


@dataclass(frozen=True)
class ImuPriorParameters:
    velocity_sigma_m_s: float
    acc_bias_sigma: float
    gyro_bias_sigma: float


@dataclass(frozen=True)
class SharedImuParameters:
    gravity_m_s2: float
    noise: ImuNoiseParameters
    initial_gyro_bias: InitialGyroBiasParameters
    priors: ImuPriorParameters


@dataclass(frozen=True)
class AlignmentChainParameters:
    split_rotation_deg: float
    refine_pairs: int
    minimum_pairs: int


@dataclass(frozen=True)
class SharedAlignmentParameters:
    step_frames: int
    minimum_pairs: int
    maximum_relative_scale_std: float
    gravity_tolerance_m_s2: float
    maximum_acc_bias_m_s2: float
    chains: AlignmentChainParameters


@dataclass(frozen=True)
class SharedMapPoseParameters:
    rear_position_sigma_m: float
    rotation_sigma_deg: float
    huber: float


@dataclass(frozen=True)
class SharedVisualParameters:
    position_sigma_m: float
    rotation_sigma_deg: float
    map_pose: SharedMapPoseParameters


@dataclass(frozen=True)
class SharedSolverParameters:
    node_stride: int
    linear_iterations: int
    linear_tolerance: float
    lm_iterations: int


@dataclass(frozen=True)
class PosterDetectionParameters:
    minimum_side_px: float
    minimum_pose_observation_times: int
    max_radius_half_px: float = 880.0
    minimum_decision_margin: float = 8.0


@dataclass(frozen=True)
class PosterCornerParameters:
    sigma_px: float
    sigma_per_radius_px: float
    huber: float


@dataclass(frozen=True)
class PosterAcceptanceParameters:
    maximum_reprojection_rms_px: float
    maximum_position_std_m: float
    maximum_rotation_std_deg: float
    maximum_position_support_gap_s: float


@dataclass(frozen=True)
class PosterCullingParameters:
    maximum_fraction: float
    minimum_retained_time_fraction: float


@dataclass(frozen=True)
class PosterRearRotationRefinementParameters:
    enabled: bool
    prior_sigma_rad: float
    maximum_correction_deg: float


@dataclass(frozen=True)
class SharedPosterParameters:
    detection: PosterDetectionParameters
    corners: PosterCornerParameters
    acceptance: PosterAcceptanceParameters
    culling: PosterCullingParameters
    rear_rotation_refinement: PosterRearRotationRefinementParameters


@dataclass(frozen=True)
class SharedReconstructionParameters:
    orb: SharedOrbParameters
    imu: SharedImuParameters
    alignment: SharedAlignmentParameters
    visual: SharedVisualParameters
    solver: SharedSolverParameters
    zupt: ZuptParameters
    poster: SharedPosterParameters


@dataclass(frozen=True)
class SegmentEngineChainsParameters:
    group_scale_ratio: float


@dataclass(frozen=True)
class SegmentEngineDualLensParameters:
    minimum_common_frames: int
    maximum_rms_m: float
    maximum_rotation_deg: float


@dataclass(frozen=True)
class SegmentEngineVisualParameters:
    huber: float


@dataclass(frozen=True)
class SegmentEngineLeverParameters:
    sigma_m: float


@dataclass(frozen=True)
class SegmentEnginePlacementPriorsParameters:
    scale_sigma: float
    gauge_rotation_sigma_rad: float
    gauge_position_sigma_m: float
    rotation_sigma_rad: float
    position_sigma_m: float


@dataclass(frozen=True)
class SegmentEngineRetryParameters:
    maximum_tries: int
    target_localized_fraction: float
    use_poster_position_support: bool
    maximum_placements: int
    maximum_scale_change_ratio: float


@dataclass(frozen=True)
class SegmentEngineWarningParameters:
    minimum_localized_fraction: float
    maximum_leading_imu_s: float
    minimum_mapping_fraction: float


@dataclass(frozen=True)
class SegmentEngineReportingParameters:
    warnings: SegmentEngineWarningParameters


@dataclass(frozen=True)
class SegmentEngineParameters:
    chains: SegmentEngineChainsParameters
    dual_lens: SegmentEngineDualLensParameters
    visual: SegmentEngineVisualParameters
    lever: SegmentEngineLeverParameters
    placement_priors: SegmentEnginePlacementPriorsParameters
    retry: SegmentEngineRetryParameters
    reporting: SegmentEngineReportingParameters


@dataclass(frozen=True)
class SceneMapAlignmentOptions:
    node_interval_s: float
    maximum_gap_s: float
    minimum_nodes: int
    maximum_condition: float
    maximum_scale_relative_std: float
    gravity_tolerance_m_s2: float
    maximum_rms_m: float
    maximum_acc_bias_m_s2: float


@dataclass(frozen=True)
class SceneMapPlacementOptions:
    minimum_pose_pairs: int
    position_sigma_m: float
    rotation_sigma_deg: float
    maximum_rms_m: float
    maximum_rotation_deg: float


@dataclass(frozen=True)
class SceneMapPosterScaleOptions:
    minimum_observation_times: int
    minimum_motion_m: float
    minimum_board_extent_m: float
    maximum_relative_std: float
    imu_std_floor: float
    poster_std_floor: float
    compatibility_sigma: float
    maximum_scale_difference: float


@dataclass(frozen=True)
class SceneMapMappingOptions:
    alignment: SceneMapAlignmentOptions
    placement: SceneMapPlacementOptions
    poster_scale: SceneMapPosterScaleOptions


@dataclass(frozen=True)
class SceneMapReverseFillOptions:
    enabled: bool
    context_s: float
    minimum_overlap_frames: int
    maximum_position_difference_m: float
    maximum_rotation_difference_deg: float


@dataclass(frozen=True)
class SceneMapLocalizationOptions:
    minimum_localized_fraction: float
    maximum_visual_gap_s: float
    reverse_fill: SceneMapReverseFillOptions


@dataclass(frozen=True)
class SceneMapFusionOptions:
    front_position_sigma_m: float
    visual_factor_period_s: float = 0.0
    base_tag_enabled: bool = True


@dataclass(frozen=True)
class MapPosterPolicy:
    tag_fusion_enabled: bool
    tag_fusion_method: str
    tag_mapping_enabled: bool
    tag_mapping_scale_enabled: bool


@dataclass(frozen=True)
class PosterVioBaseTagOptions:
    minimum_cross_frames: int = 5
    cross_reproj_sigma_px: float = 3.5
    cross_prior_rotation_sigma_rad: float = 0.5
    cross_prior_translation_sigma_m: float = 0.15
    cross_maximum_rotation_correction_deg: float = 35.0
    cross_maximum_translation_correction_m: float = 0.08
    anchor_support_max_dt_s: float = 0.25
    cross_maximum_dt_s: float = 0.0
    calibrated_prior_rotation_sigma_rad: float = 0.0175
    calibrated_prior_translation_sigma_m: float = 0.002
    calibrated_maximum_rotation_correction_deg: float = 5.0
    calibrated_maximum_translation_correction_m: float = 0.01
    maximum_single_tag_rms_px: float = 4.0
    cross_maximum_grazing_deg: float = 80.0
    cross_gyro_sigma_px_per_rad_s: float = 1.2


@dataclass(frozen=True)
class PosterVioInitializationOptions:
    maximum_hypotheses: int


@dataclass(frozen=True)
class PosterVioKeyframeOptions:
    maximum_dt_s: float
    minimum_translation_m: float
    minimum_rotation_deg: float


@dataclass(frozen=True)
class PosterVioRevisitOptions:
    enabled: bool
    maximum_bank: int
    maximum_gap_s: float
    match_ratio: float
    maximum_reprojection_px: float


@dataclass(frozen=True)
class PosterVioFrontendOptions:
    maximum_features: int
    maximum_tracks: int
    minimum_track_length: int
    maximum_track_length: int
    maximum_observations_per_track: int
    geometric_threshold_px: float
    revisit: PosterVioRevisitOptions
    use_front_natural: bool = False
    front_natural_fallback: bool = True
    front_bridge_margin_s: float = 1.5
    front_bridge_minimum_gap_s: float = 0.8
    front_minimum_track_length: int = 3
    front_cauchy_scale: float = 4.0
    front_sigma_px: float = 2.0
    front_base_tag_mask_scale: float = 3.5
    feature_max_half_angle_deg: float = 75.0
    minimum_parallax_deg: float = 0.5
    minimum_landmark_depth_m: float = 0.15
    maximum_landmark_depth_m: float = 6.0


@dataclass(frozen=True)
class PosterVioCullingOptions:
    maximum_rounds: int
    precull_iterations: int
    maximum_natural_fraction: float
    natural_threshold_px: float


@dataclass(frozen=True)
class PosterVioHoldoutOptions:
    stride: int
    natural_stride: int
    maximum_rms_px: float


@dataclass(frozen=True)
class PosterIndependentOptions:
    maximum_gravity_difference_deg: float
    maximum_position_support_gap_s: float


@dataclass(frozen=True)
class GripperTagMeasurementParameters:
    verified_gap_recovery: bool
    roi_px: list[int]
    full_search_interval: int
    candidate_limit: int
    recovery_candidate_limit: int
    recovery_batch_size: int
    maximum_reprojection_error_px: float
    maximum_center_ambiguity_mm: float
    minimum_valid_fraction: float
    maximum_missing_frames: int


@dataclass(frozen=True)
class MeasurementParameters:
    gripper_tags: GripperTagMeasurementParameters


@dataclass(frozen=True)
class BackendsParameters:
    scene_map: SceneMapOptions
    poster_vio: PosterVioOptions
    poster_independent: PosterIndependentOptions


@cache
def reconstruction_leaf_paths() -> MappingProxyType[str, tuple[str, ...]]:
    """Map dotted canonical ReconstructionParameters paths to field-name tuples."""
    paths = {}

    def visit(group, prefix=()):
        hints = get_type_hints(group)
        for item in fields(group):
            path = (*prefix, item.name)
            if is_dataclass(hints[item.name]):
                visit(hints[item.name], path)
            else:
                paths['.'.join(path)] = path

    visit(ReconstructionParameters)
    return MappingProxyType(paths)


@cache
def _reconstruction_branch_paths() -> frozenset[tuple[str, ...]]:
    return frozenset(path[:i] for path in reconstruction_leaf_paths().values() for i in range(1, len(path)))


def reconstruction_path_tree(record: Mapping[str, Any]) -> dict:
    """Validate and normalize a dotted or nested ReconstructionParameters mapping."""
    if not isinstance(record, Mapping):
        raise ValueError('重建参数覆盖必须为映射')
    paths = reconstruction_leaf_paths()
    branches = _reconstruction_branch_paths()
    tree: dict[str, Any] = {}

    def assign(prefix: tuple[str, ...], mapping: Mapping[str, Any]) -> None:
        for key, value in mapping.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f'重建参数路径无效：{key!r}')
            parts = (*prefix, *key.split('.'))
            dotted = '.'.join(parts)
            if isinstance(value, Mapping):
                if parts not in branches:
                    if dotted in paths:
                        raise ValueError(f'重建参数 {dotted} 不能设为映射')
                    raise ValueError(f'重建参数含未知字段：{dotted}')
                target = tree
                for part in parts:
                    existing = target.get(part)
                    if existing is not None and not isinstance(existing, dict):
                        raise ValueError(f'重建参数路径冲突：{dotted}')
                    target = target.setdefault(part, {})
                assign(parts, value)
            else:
                if dotted not in paths:
                    raise ValueError(f'重建参数含未知字段：{dotted}')
                target = tree
                for part in parts[:-1]:
                    existing = target.get(part)
                    if existing is not None and not isinstance(existing, dict):
                        raise ValueError(f'重建参数路径冲突：{dotted}')
                    target = target.setdefault(part, {})
                if isinstance(target.get(parts[-1]), dict):
                    raise ValueError(f'重建参数路径冲突：{dotted}')
                target[parts[-1]] = value

    assign((), record)
    return tree


def has_reconstruction_path(tree: Mapping[str, Any], path: str) -> bool:
    parts = reconstruction_leaf_paths()[path]
    for key in parts[:-1]:
        tree = tree.get(key, {})
        if not isinstance(tree, Mapping):
            return False
    return parts[-1] in tree


@dataclass(frozen=True)
class ReconstructionParameters:
    schema_version: int
    recording: RecordingParameters
    shared: SharedReconstructionParameters
    segment_engine: SegmentEngineParameters
    measurements: MeasurementParameters
    backends: BackendsParameters

    def record(self) -> dict:
        """Serialize the complete canonical parameter tree."""
        return asdict(self)

    def public_dict(self, *, for_scene: bool = False) -> dict:
        """Return canonical public YAML dictionary (without internal runtime policy)."""
        del for_scene
        document = asdict(self)
        document.pop('schema_version', None)
        backends = document.get('backends', {})
        scene_map = backends.get('scene_map')
        if isinstance(scene_map, dict):
            scene_map.pop('poster', None)
        return document

    def with_overrides(self, overrides: Mapping[str, Any] | None = None, /, **nested: Any) -> ReconstructionParameters:
        merged: dict[str, Any] = {}
        if overrides:
            merged.update(overrides)
        for key, value in nested.items():
            if key in merged:
                raise ValueError(f'重建参数重复覆盖：{key}')
            merged[key] = value

        def replace_groups(group, values):
            return replace(group, **{
                key: replace_groups(getattr(group, key), value) if isinstance(value, dict) else value
                for key, value in values.items()
            })

        return replace_groups(self, reconstruction_path_tree(merged))

    @cached_property
    def fusion(self) -> FusionParameters:
        shared = self.shared
        engine = self.segment_engine
        return FusionParameters(
            gravity_m_s2=shared.imu.gravity_m_s2,
            step=shared.alignment.step_frames,
            node_stride=shared.solver.node_stride,
            position_sigma_m=shared.visual.position_sigma_m,
            maximum_relative_scale_std=shared.alignment.maximum_relative_scale_std,
            other_lens_rms_m=engine.dual_lens.maximum_rms_m,
            other_lens_rotation_deg=engine.dual_lens.maximum_rotation_deg,
            lever_sigma_m=engine.lever.sigma_m,
            split_rotation_deg=shared.alignment.chains.split_rotation_deg,
            refine_chain_pairs=shared.alignment.chains.refine_pairs,
            group_scale_ratio=engine.chains.group_scale_ratio,
            acc_noise=shared.imu.noise.acc_noise,
            gyro_noise=shared.imu.noise.gyro_noise,
            acc_bias_rw=shared.imu.noise.acc_bias_rw,
            gyro_bias_rw=shared.imu.noise.gyro_bias_rw,
            integration_covariance=shared.imu.noise.integration_covariance,
            huber=engine.visual.huber,
            visual_rotation_sigma_deg=shared.visual.rotation_sigma_deg,
            scale_prior_sigma=engine.placement_priors.scale_sigma,
            gauge_rotation_sigma_rad=engine.placement_priors.gauge_rotation_sigma_rad,
            rotation_prior_sigma_rad=engine.placement_priors.rotation_sigma_rad,
            gauge_position_sigma_m=engine.placement_priors.gauge_position_sigma_m,
            position_prior_sigma_m=engine.placement_priors.position_sigma_m,
            acc_bias_prior_sigma=shared.imu.priors.acc_bias_sigma,
            gyro_bias_prior_sigma=shared.imu.priors.gyro_bias_sigma,
            velocity_prior_sigma_m_s=shared.imu.priors.velocity_sigma_m_s,
            initial_static_gyro_rad_s=shared.imu.initial_gyro_bias.static_gyro_rad_s,
            initial_bias_max_samples=shared.imu.initial_gyro_bias.maximum_samples,
            initial_bias_min_samples=shared.imu.initial_gyro_bias.minimum_samples,
            minimum_alignment_pairs=shared.alignment.minimum_pairs,
            minimum_chain_pairs=shared.alignment.chains.minimum_pairs,
            gravity_tolerance_m_s2=shared.alignment.gravity_tolerance_m_s2,
            maximum_acc_bias_m_s2=shared.alignment.maximum_acc_bias_m_s2,
            minimum_common_frames=engine.dual_lens.minimum_common_frames,
            lm_iterations=shared.solver.lm_iterations,
            linear_iterations=shared.solver.linear_iterations,
            linear_tolerance=shared.solver.linear_tolerance,
        )


@dataclass(frozen=True)
class SceneMapOptions:
    mapping: SceneMapMappingOptions
    localization: SceneMapLocalizationOptions
    fusion: SceneMapFusionOptions
    poster: MapPosterPolicy


@dataclass(frozen=True)
class PosterVioOptions:
    board_tilt_minimum_gap_s: float
    minimum_training_observation_times: int
    maximum_observation_gap_s: float
    minimum_time_span_s: float
    maximum_gravity_difference_deg: float
    maximum_position_support_gap_s: float
    base_tag: PosterVioBaseTagOptions
    initialization: PosterVioInitializationOptions
    keyframes: PosterVioKeyframeOptions
    frontend: PosterVioFrontendOptions
    culling: PosterVioCullingOptions
    holdout: PosterVioHoldoutOptions
