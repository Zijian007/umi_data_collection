"""重建算法默认配置加载、专家覆盖校验与统一参数模型解码。

默认值文件（common.yaml 及 backends/*.yaml）与 --expert-config 共用同一套规范配置树，
统一解码与校验为单个不可变 ReconstructionParameters 对象。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import MISSING, asdict, fields
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from ruamel.yaml.error import YAMLError

from umi.config.parameter_models import (
    PosterDetectionParameters, PosterVioBaseTagOptions, PosterVioFrontendOptions,
    ReconstructionParameters, SceneMapFusionOptions, reconstruction_leaf_paths,
)
from umi.core.frame import validate_roi, validate_video_parameters
from umi.infra.files import read_yaml
from umi.infra.paths import CONFIG_ROOT

DEFAULT_DIRECTORY = CONFIG_ROOT / 'algorithms/reconstruction'
COMMON_PATH = DEFAULT_DIRECTORY / 'common.yaml'
BACKEND_PATHS = {
    name: DEFAULT_DIRECTORY / f'{name}.yaml'
    for name in ('scene_map', 'poster_vio', 'poster_independent')
}
DEFAULT_PATHS = (COMMON_PATH, *BACKEND_PATHS.values())
SCHEMA_VERSION = 4
POSTER_FUSION_METHODS = ('staged', 'joint')
DEFAULT_POSTER_FUSION_METHOD = POSTER_FUSION_METHODS[0]
POSTER_POLICY_DEFAULTS = {
    'tag_mapping_enabled': False,
    'tag_mapping_scale_enabled': False,
    'tag_fusion_enabled': False,
    'tag_fusion_method': DEFAULT_POSTER_FUSION_METHOD,
}

# 用户 YAML 可填写的规范叶子路径；排除顶层 schema_version 与运行时内部填充的 backends.scene_map.poster。
YAML_LEAF_PATHS = frozenset(
    path
    for path in reconstruction_leaf_paths().values()
    if path != ('schema_version',) and path[:3] != ('backends', 'scene_map', 'poster')
)
YAML_GROUPS = frozenset(path[:index] for path in YAML_LEAF_PATHS for index in range(1, len(path)))

_TRAJECTORY_BRANCHES = frozenset({'orb', 'imu', 'alignment', 'solver', 'zupt', 'poster'})
_TRAJECTORY_PATHS = frozenset(
    path
    for path in YAML_LEAF_PATHS
    if (
        path[:2] == ('recording', 'video')
        or (path[0] == 'shared' and path[1] in _TRAJECTORY_BRANCHES)
        or (path[:2] == ('shared', 'visual') and path[2] in ('position_sigma_m', 'rotation_sigma_deg'))
        or path[0] == 'segment_engine'
    )
)
_SCENE_ONLY = YAML_LEAF_PATHS - _TRAJECTORY_PATHS

_DATACLASS_DEFAULTS = {
    (*prefix, field.name): field.default
    for prefix, cls in (
        (('shared', 'poster', 'detection'), PosterDetectionParameters),
        (('backends', 'poster_vio', 'base_tag'), PosterVioBaseTagOptions),
        (('backends', 'poster_vio', 'frontend'), PosterVioFrontendOptions),
        (('backends', 'scene_map', 'fusion'), SceneMapFusionOptions),
    )
    for field in fields(cls) if field.default is not MISSING
}
# 这两个字段省略时继承 shared.poster.acceptance.maximum_position_support_gap_s。
OPTIONAL = frozenset({
    ('backends', 'poster_independent', 'maximum_position_support_gap_s'),
    ('backends', 'poster_vio', 'maximum_position_support_gap_s'),
})
_SHARED_POSITION_GAP = ('shared', 'poster', 'acceptance', 'maximum_position_support_gap_s')
_POSITION_GAP_TARGETS = {
    ('backends', 'poster_independent', 'maximum_position_support_gap_s'): 'backends.poster_independent.maximum_position_support_gap_s',
    ('backends', 'poster_vio', 'maximum_position_support_gap_s'): 'backends.poster_vio.maximum_position_support_gap_s',
}
# 运行报告中需要记录来源的位置支持门槛。
GAP_SOURCE_FIELDS = frozenset({
    'backends.poster_independent.maximum_position_support_gap_s',
    'backends.poster_vio.maximum_position_support_gap_s',
    'backends.scene_map.localization.maximum_visual_gap_s',
})
_SCENE_GAP_SOURCE_KEY = 'backends.scene_map.localization.maximum_visual_gap_s'

_ZERO_ALLOWED = frozenset({
    'recording.video.crf',
    'shared.orb.initial_tag.dictionary',
    'shared.orb.initial_tag.id',
    'shared.alignment.chains.split_rotation_deg',
    'shared.alignment.chains.refine_pairs',
    'shared.poster.corners.sigma_per_radius_px',
    'shared.poster.detection.minimum_decision_margin',
    'shared.poster.culling.maximum_fraction',
    'segment_engine.chains.group_scale_ratio',
    'segment_engine.reporting.warnings.minimum_localized_fraction',
    'segment_engine.reporting.warnings.maximum_leading_imu_s',
    'segment_engine.reporting.warnings.minimum_mapping_fraction',
    'measurements.gripper_tags.maximum_missing_frames',
    'backends.poster_vio.culling.maximum_rounds',
    'backends.poster_vio.culling.maximum_natural_fraction',
    'backends.poster_vio.holdout.stride',
    'backends.poster_vio.keyframes.maximum_dt_s',
    'backends.poster_vio.base_tag.cross_maximum_dt_s',
    'backends.poster_vio.holdout.natural_stride',
    'backends.poster_vio.board_tilt_minimum_gap_s',
    'backends.poster_vio.frontend.minimum_parallax_deg',
    'backends.poster_vio.frontend.minimum_landmark_depth_m',
    'backends.poster_vio.frontend.maximum_landmark_depth_m',
    'backends.poster_vio.frontend.front_bridge_margin_s',
    'backends.poster_vio.frontend.front_cauchy_scale',
    'backends.poster_vio.base_tag.maximum_single_tag_rms_px',
    'backends.poster_vio.base_tag.cross_gyro_sigma_px_per_rad_s',
    'backends.scene_map.fusion.visual_factor_period_s',
})
_SIGNED_ALLOWED = frozenset({
    'recording.video.crop.offset_x_px',
    'recording.video.crop.offset_y_px',
})


def validate_fusion_method(value, label: str) -> None:
    if not isinstance(value, str) or value not in POSTER_FUSION_METHODS:
        raise ValueError(f'{label} 必须为 {" / ".join(POSTER_FUSION_METHODS)} 之一')


def _assign(target: dict, path: tuple[str, ...], value) -> None:
    for key in path[:-1]:
        target = target.setdefault(key, {})
    target[path[-1]] = value


def _leaves(
    document,
    label: str,
    *,
    prefix: tuple[str, ...] = (),
    require_version: bool = False,
) -> dict[tuple[str, ...], object]:
    if not isinstance(document, dict):
        raise ValueError(f'{label} 必须是配置表')
    if not prefix and (require_version or 'schema_version' in document):
        version = document.get('schema_version')
        if type(version) is not int or version != SCHEMA_VERSION:
            raise ValueError(f'{label} 需要 schema_version: {SCHEMA_VERSION}')
    leaves = {}

    def walk(node, current_prefix):
        for key, value in node.items():
            if not isinstance(key, str):
                raise ValueError(f'{label} 的配置项名称必须是字符串')
            path = (*current_prefix, key)
            if path in YAML_LEAF_PATHS:
                leaves[path] = value
            elif path in YAML_GROUPS:
                if not isinstance(value, dict):
                    raise ValueError(f'{label}: {".".join(path)} 必须是配置表')
                walk(value, path)
            else:
                raise ValueError(f'{label}: {".".join(path)} 是未知字段；字段见 config/README.md')

    walk(document if prefix else {key: value for key, value in document.items() if key != 'schema_version'}, prefix)
    return leaves


def _build_tree(
    leaves: dict[tuple[str, ...], object],
    *,
    origins: dict[tuple[str, ...], str] | None = None,
    gap_sources: dict[str, str] | None = None,
) -> dict:
    tree: dict = {}
    for path, value in leaves.items():
        _assign(tree, path, value)
        if gap_sources is not None and origins is not None:
            dotted = '.'.join(path)
            if dotted in GAP_SOURCE_FIELDS:
                gap_sources[dotted] = origins[path]
    if _SHARED_POSITION_GAP in leaves:
        shared_gap = leaves[_SHARED_POSITION_GAP]
        shared_origin = origins[_SHARED_POSITION_GAP] if origins is not None else None
        for target_path, dotted in _POSITION_GAP_TARGETS.items():
            if target_path not in leaves:
                _assign(tree, target_path, shared_gap)
                if gap_sources is not None and shared_origin is not None:
                    gap_sources[dotted] = shared_origin
    return tree


def validate_overlay(
    document: dict,
    *,
    label: str,
    scene_overrides: bool = False,
    trajectory_only: bool = False,
    gap_sources: dict[str, str] | None = None,
) -> dict:
    """校验公开重构配置覆盖表，按入口检查作用域并展开共享默认值字段。"""
    leaves = _leaves(document, label)
    del scene_overrides
    if trajectory_only:
        scene_paths = sorted('.'.join(path) for path in _SCENE_ONLY & leaves.keys())
        if scene_paths:
            raise ValueError(f'{label}: {"、".join(scene_paths)} 只用于场景流程，内部逐段引擎和标定 C 不读取')
    origins = {path: f'{label}:{".".join(path)}' for path in leaves} if gap_sources is not None else None
    return _build_tree(leaves, origins=origins, gap_sources=gap_sources)


def _read_default_fields(path: Path, expected_fields, *, prefix=()) -> dict:
    leaves = _leaves(read_yaml(path), str(path), prefix=prefix, require_version=not prefix)
    if unexpected := sorted('.'.join(key) for key in leaves.keys() - expected_fields):
        raise ValueError(f'{path} 含不属于此文件的字段：{"、".join(unexpected)}')
    required = expected_fields - OPTIONAL - _DATACLASS_DEFAULTS.keys()
    if missing := sorted('.'.join(key) for key in required - leaves.keys()):
        raise ValueError(f'{path} 缺少字段：{"、".join(missing)}')
    return leaves


@lru_cache(maxsize=1)
def _common_document() -> dict:
    leaves = _leaves(read_yaml(COMMON_PATH), str(COMMON_PATH), require_version=True)
    common_keys = {key for key in YAML_LEAF_PATHS if key[0] != 'backends'}
    if unexpected := sorted('.'.join(key) for key in leaves.keys() - common_keys):
        raise ValueError(f'{COMMON_PATH} 含不属于此文件的字段：{"、".join(unexpected)}')
    required = common_keys - _DATACLASS_DEFAULTS.keys()
    if missing := sorted('.'.join(key) for key in required - leaves.keys()):
        raise ValueError(f'{COMMON_PATH} 缺少字段：{"、".join(missing)}')
    return leaves


@lru_cache(maxsize=1)
def _common_fields() -> MappingProxyType:
    return MappingProxyType(dict(_common_document()))


@lru_cache(maxsize=1)
def gripper_tag_detection_defaults() -> MappingProxyType:
    """从 reconstruction/common.yaml 读取并校验夹爪标签检测默认值。"""
    common = _common_fields()
    values = {
        'roi_px': tuple(validate_roi(common[('measurements', 'gripper_tags', 'roi_px')])),
    }
    for key in ('full_search_interval', 'candidate_limit', 'recovery_candidate_limit', 'recovery_batch_size'):
        value = common[('measurements', 'gripper_tags', key)]
        if type(value) is not int or value < 1:
            raise ValueError(f'measurements.gripper_tags.{key} 必须是正整数：{value!r}')
        values[key] = value
    return MappingProxyType(values)


@lru_cache(maxsize=1)
def _default_tree_cached() -> tuple[dict, MappingProxyType]:
    leaves = dict(_common_document())
    origins = {key: f'{COMMON_PATH}:{".".join(key)}' for key in leaves}
    for name, file in BACKEND_PATHS.items():
        prefix = ('backends', name)
        backend_fields = {key for key in YAML_LEAF_PATHS if key[:2] == prefix}
        backend = _read_default_fields(file, backend_fields, prefix=prefix)
        leaves.update(backend)
        origins.update({key: f'{file}:{".".join(key[2:])}' for key in backend})
    sources: dict[str, str] = {}
    tree = _build_tree({**_DATACLASS_DEFAULTS, **leaves}, origins=origins, gap_sources=sources)
    tree['schema_version'] = SCHEMA_VERSION
    tree['backends']['scene_map']['poster'] = dict(POSTER_POLICY_DEFAULTS)
    return tree, MappingProxyType(sources)


def clear_caches() -> None:
    """清理重建默认配置的进程内缓存（供测试隔离使用）。"""
    for cached in (_common_document, _common_fields, gripper_tag_detection_defaults, _default_tree_cached):
        cached.cache_clear()


def validate_environment_tags(parameters) -> None:
    """场景与独立轨迹共用的海报参数关系检查。标量类型在各入口解码。"""
    if parameters.detection.minimum_pose_observation_times < 3:
        raise ValueError('shared.poster.detection.minimum_pose_observation_times 至少为 3')
    if not 0 <= parameters.culling.maximum_fraction < 1:
        raise ValueError('shared.poster.culling.maximum_fraction 必须在 [0, 1) 内')
    if not 0 < parameters.culling.minimum_retained_time_fraction <= 1:
        raise ValueError('shared.poster.culling.minimum_retained_time_fraction 必须在 (0, 1] 内')
    if not 0 < parameters.rear_rotation_refinement.maximum_correction_deg <= 180:
        raise ValueError('shared.poster.rear_rotation_refinement.maximum_correction_deg 必须在 (0, 180] 内')


def validate_reconstruction(parameters: ReconstructionParameters) -> ReconstructionParameters:
    if parameters.schema_version != SCHEMA_VERSION:
        raise ValueError(f'不支持配置版本 {parameters.schema_version}；需要 {SCHEMA_VERSION}')
    for name, path in reconstruction_leaf_paths().items():
        if name in _SIGNED_ALLOWED:
            continue
        value = parameters
        for part in path:
            value = getattr(value, part)
        if type(value) in (int, float) and (value < 0 or (value == 0 and name not in _ZERO_ALLOWED)):
            bound = '非负' if name in _ZERO_ALLOWED else '正的'
            raise ValueError(f'{name} 必须为{bound} {type(value).__name__}')

    video = parameters.recording.video
    validate_video_parameters(video)
    if not 0 <= video.crf <= 51:
        raise ValueError('recording.video.crf 必须在 0–51 之间')
    if video.preset not in ('ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium', 'slow', 'slower', 'veryslow'):
        raise ValueError('recording.video.preset 不是有效的 x264 preset')

    orb = parameters.shared.orb
    if orb.scale_factor <= 1 or orb.minimum_fast > orb.initial_fast:
        raise ValueError('shared.orb.scale_factor 必须 > 1；minimum_fast 不能大于 initial_fast')
    if orb.initial_tag.dictionary > 20:
        raise ValueError('shared.orb.initial_tag.dictionary 必须在 0–20 之间（当前 OpenCV 引擎）')

    bias = parameters.shared.imu.initial_gyro_bias
    if bias.minimum_samples > bias.maximum_samples:
        raise ValueError('shared.imu.initial_gyro_bias.minimum_samples 不能大于 maximum_samples')

    engine = parameters.segment_engine
    if 0 < engine.chains.group_scale_ratio < 1:
        raise ValueError('segment_engine.chains.group_scale_ratio 必须为 0（关闭）或 >= 1')
    if engine.retry.maximum_scale_change_ratio <= 1:
        raise ValueError('segment_engine.retry.maximum_scale_change_ratio 必须 > 1')
    for key, value in (
        ('segment_engine.retry.target_localized_fraction', engine.retry.target_localized_fraction),
        ('segment_engine.reporting.warnings.minimum_localized_fraction', engine.reporting.warnings.minimum_localized_fraction),
        ('segment_engine.reporting.warnings.minimum_mapping_fraction', engine.reporting.warnings.minimum_mapping_fraction),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f'{key} 必须在 0–1 之间')

    validate_environment_tags(parameters.shared.poster)

    vio = parameters.backends.poster_vio
    if vio.base_tag.minimum_cross_frames < 3:
        raise ValueError('backends.poster_vio.base_tag.minimum_cross_frames 至少为 3')
    for name in (
        'cross_maximum_rotation_correction_deg',
        'calibrated_maximum_rotation_correction_deg',
    ):
        if getattr(vio.base_tag, name) > 180:
            raise ValueError(f'backends.poster_vio.base_tag.{name} 不能超过 180')
    if vio.base_tag.cross_maximum_grazing_deg >= 90:
        raise ValueError('backends.poster_vio.base_tag.cross_maximum_grazing_deg 必须小于 90')
    if vio.minimum_training_observation_times < 3:
        raise ValueError('backends.poster_vio.minimum_training_observation_times 至少为 3')
    if vio.maximum_gravity_difference_deg > 180:
        raise ValueError('backends.poster_vio.maximum_gravity_difference_deg 不能超过 180')
    if not 2 <= vio.frontend.minimum_track_length <= vio.frontend.maximum_track_length:
        raise ValueError('backends.poster_vio.frontend 轨迹长度必须满足 2 <= minimum <= maximum')
    if not 2 <= vio.frontend.front_minimum_track_length <= vio.frontend.maximum_track_length:
        raise ValueError('backends.poster_vio.frontend 工作镜头轨迹长度必须满足 2 <= front_minimum_track_length <= maximum')
    if vio.frontend.maximum_observations_per_track < max(
            vio.frontend.minimum_track_length, vio.frontend.front_minimum_track_length):
        raise ValueError('backends.poster_vio.frontend.maximum_observations_per_track 不能少于最短轨迹长度')
    if vio.frontend.front_base_tag_mask_scale < 1.0:
        raise ValueError('backends.poster_vio.frontend.front_base_tag_mask_scale 不能小于 1.0')
    if vio.frontend.minimum_parallax_deg >= 180:
        raise ValueError('backends.poster_vio.frontend.minimum_parallax_deg 必须小于 180')
    if (vio.frontend.maximum_landmark_depth_m > 0
            and vio.frontend.minimum_landmark_depth_m >= vio.frontend.maximum_landmark_depth_m):
        raise ValueError('backends.poster_vio.frontend.minimum_landmark_depth_m 必须小于 maximum_landmark_depth_m')
    if not 0 <= vio.culling.maximum_natural_fraction < 1:
        raise ValueError('backends.poster_vio.culling.maximum_natural_fraction 必须在 [0, 1) 内')
    if vio.holdout.stride == 1:
        raise ValueError('backends.poster_vio.holdout.stride 必须为 0 或至少为 2')
    if vio.holdout.natural_stride == 1:
        raise ValueError('backends.poster_vio.holdout.natural_stride 必须为 0 或至少为 2')
    if not 0 < vio.frontend.revisit.match_ratio < 1:
        raise ValueError('backends.poster_vio.frontend.revisit.match_ratio 必须在 (0, 1) 内')
    if vio.initialization.maximum_hypotheses < 3:
        raise ValueError('backends.poster_vio.initialization.maximum_hypotheses 至少为 3')

    scene_map = parameters.backends.scene_map
    validate_fusion_method(scene_map.poster.tag_fusion_method, 'tag_fusion_method')
    if scene_map.poster.tag_mapping_scale_enabled and not scene_map.poster.tag_mapping_enabled:
        raise ValueError('海报尺度修正需要先开启 tag_mapping_enabled')
    if scene_map.mapping.alignment.minimum_nodes < 5 or scene_map.mapping.placement.minimum_pose_pairs < 3:
        raise ValueError('最少对齐节点或位姿对不足')
    if not 0 < scene_map.localization.minimum_localized_fraction <= 1 or scene_map.mapping.alignment.maximum_condition <= 1:
        raise ValueError('定位比例必须在 (0, 1] 内，最大条件数必须大于 1')
    if (
        scene_map.localization.reverse_fill.minimum_overlap_frames < 3
        or scene_map.localization.reverse_fill.maximum_rotation_difference_deg > 180
    ):
        raise ValueError('双向定位至少需要 3 个重叠帧，旋转差上限不能超过 180 度')
    if scene_map.mapping.poster_scale.minimum_observation_times < 3:
        raise ValueError('海报尺度估计至少需要 3 个有效时刻')

    if not 0 < parameters.measurements.gripper_tags.minimum_valid_fraction <= 1:
        raise ValueError('标签中心距最低有效比例必须在 (0, 1] 内')
    if parameters.backends.poster_independent.maximum_gravity_difference_deg > 180:
        raise ValueError('backends.poster_independent.maximum_gravity_difference_deg 不能超过 180 度')
    return parameters


def _decode(values: dict) -> ReconstructionParameters:
    from umi.config import loader

    measurements = values['measurements']
    gripper_tags = measurements['gripper_tags']
    roi = list(validate_roi(gripper_tags['roi_px']))
    normalized = dict(values, measurements=dict(measurements, gripper_tags=dict(gripper_tags, roi_px=roi)))
    normalized = loader.merge_dict_trees(_build_tree(_DATACLASS_DEFAULTS), normalized)
    parameters = loader.decode_dataclass(ReconstructionParameters, normalized)
    return validate_reconstruction(parameters)


def decode_reconstruction(values: dict) -> ReconstructionParameters:
    """解码完整 ReconstructionParameters 字典并执行校验。"""
    if not isinstance(values, dict):
        raise ValueError('ReconstructionParameters 必须是配置表')
    measurements = values.get('measurements')
    if not isinstance(measurements, dict) or not isinstance(measurements.get('gripper_tags'), dict):
        raise ValueError('ReconstructionParameters 缺少 measurements.gripper_tags')
    if 'roi_px' not in measurements['gripper_tags']:
        raise ValueError('ReconstructionParameters 缺少 measurements.gripper_tags.roi_px')
    return _decode(values)


def load_reconstruction(
    path: Path | None = None,
    *,
    overrides: dict | None = None,
    scene_overrides: bool = False,
    trajectory_only: bool = False,
    gap_sources: dict[str, str] | None = None,
) -> ReconstructionParameters:
    """加载并合并默认重建配置与可选覆盖，返回单一规范 ReconstructionParameters。"""
    from umi.config import loader

    base, default_sources = _default_tree_cached()
    values = deepcopy(base)
    if gap_sources is not None:
        gap_sources.update(default_sources)
    try:
        if path is not None:
            overlay = validate_overlay(
                read_yaml(path),
                label=str(path),
                scene_overrides=scene_overrides,
                trajectory_only=trajectory_only,
                gap_sources=gap_sources,
            )
            values = loader.merge_overrides(values, overlay, 'parameters.')
        if overrides is not None:
            normalized_override = validate_overlay(
                overrides,
                label='parameters',
                scene_overrides=scene_overrides,
                trajectory_only=trajectory_only,
                gap_sources=gap_sources,
            )
            values = loader.merge_overrides(values, normalized_override, 'parameters.')
        return _decode(values)
    except (OSError, YAMLError) as error:
        raise ValueError(f'读取重建配置失败：{error}') from error


def apply_overlay(parameters: ReconstructionParameters, overlay: dict) -> ReconstructionParameters:
    """将已校验的规范覆盖字典合并到现有 ReconstructionParameters 并重新校验。"""
    from umi.config import loader

    return _decode(loader.merge_overrides(asdict(parameters), overlay, 'parameters.'))
