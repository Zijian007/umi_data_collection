"""Typed algorithm settings: explicit overlays, validation and reproducible records.

Numerical defaults live under config/algorithms/. Load once at a workflow boundary and
pass the immutable stage settings down. This module has no numerical dependencies
and never creates output directories or changes environment variables.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

from ruamel.yaml.error import YAMLError

from umi.config.parameter_models import CalibrationParameters, ReconstructionParameters
from umi.infra import provenance as artifact_identity
from umi.infra.files import read_yaml
from umi.infra.files import write_yaml as write_mapping
from umi.infra.paths import CONFIG_ROOT

ALGORITHM_DIRECTORY = CONFIG_ROOT / 'algorithms'
SCHEMA_VERSION = 1
# 标定 B 段的 IMU 噪声先验与融合共用 reconstruction/common.yaml 的 imu.noise。
CALIBRATION_IMU_FIELDS = ('gyro_noise', 'acc_noise', 'gyro_bias_rw', 'acc_bias_rw')


def merge_overrides(base: dict, overlay: dict, prefix: str = '') -> dict:
    result = dict(base)
    for name, value in overlay.items():
        if not isinstance(name, str):
            raise ValueError(f'{prefix or "顶层"} 配置项名称必须是字符串')
        key = prefix + name
        if name not in base:
            raise ValueError(f'未知配置项：{key}')
        if isinstance(base[name], dict):
            if not isinstance(value, dict):
                raise ValueError(f'{key} 必须是配置表')
            result[name] = merge_overrides(base[name], value, key + '.')
        else:
            result[name] = value
    return result


def merge_dict_trees(base: dict, extra: dict) -> dict:
    """递归合并两个嵌套配置字典，同名标量或列表以后者为准。"""
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_dict_trees(merged[key], value)
        else:
            merged[key] = value
    return merged


def decode_dataclass(cls, configuration_values: dict, prefix: str = ''):
    if not isinstance(configuration_values, dict):
        raise ValueError(f"{prefix or cls.__name__} 必须是配置表")
    hints = get_type_hints(cls)
    result = {}
    if configuration_values.keys() != hints.keys():
        raise ValueError(f'{prefix or cls.__name__} 配置字段不完整或含未知项')
    for field in fields(cls):
        name, typ = field.name, hints[field.name]
        value, key = configuration_values[name], prefix + name
        if is_dataclass(typ):
            if not isinstance(value, dict):
                raise ValueError(f'{key} 必须是配置表')
            result[name] = decode_dataclass(typ, value, key + '.')
            continue
        if get_origin(typ) is tuple:
            item_types = get_args(typ)
            if (not isinstance(value, (list, tuple)) or len(value) != len(item_types)
                    or any(type(item) is not item_type for item, item_type in zip(value, item_types))):
                raise ValueError(f'{key} 必须包含 {len(item_types)} 个指定类型的值')
            value = tuple(value)
        elif get_origin(typ) is list:
            (item_type,) = get_args(typ)
            if not isinstance(value, list) or any(type(item) is not item_type for item in value):
                raise ValueError(f'{key} 必须是 {item_type.__name__} 列表')
            value = value.copy()
        elif typ is float and type(value) in (float, int):
            value = float(value)
        elif type(value) is not typ:
            raise ValueError(f'{key} 类型错误：需要 {typ.__name__}')
        if typ in (float, int) and not math.isfinite(value):
            raise ValueError(f'{key} 必须是有限数值')
        result[name] = value
    return cls(**result)


def _validate_parameters(values: CalibrationParameters) -> None:
    if values.schema_version != SCHEMA_VERSION:
        raise ValueError(f'不支持配置版本 {values.schema_version}；需要 {SCHEMA_VERSION}')

    def walk(parameter_group, prefix=''):
        for f in fields(parameter_group):
            v, key = getattr(parameter_group, f.name), prefix + f.name
            if is_dataclass(v):
                walk(v, key + '.')
            elif type(v) in (int, float) and v <= 0:
                raise ValueError(f'{key} 必须为正数')

    walk(values)
    for warn, fail in [('ate_warn_mm', 'ate_fail_mm'), ('scale_warn', 'scale_fail'),
                       ('cross_lens_axial_baseline_min_mm', 'cross_lens_axial_baseline_max_mm'),
                       ('cross_lens_optical_tilt_max_deg', 'cross_lens_total_rotation_max_deg'),
                       ('cross_lens_time_offset_diff_max_ms', 'cross_lens_time_offset_diff_fail_ms')]:
        if getattr(values.checks, warn) > getattr(values.checks, fail):
            raise ValueError(f'checks.{warn} 不能大于 {fail}')
    if not 0 < values.gravity.distinct_direction_cosine < 1:
        raise ValueError('gravity.distinct_direction_cosine 必须在 0–1 之间')
    if not 0 < values.gravity.minimum_window_span_fraction <= 1:
        raise ValueError('gravity.minimum_window_span_fraction 必须在 0–1 之间')
    if not 0 < values.board.minimum_bearing_z < 1 or not 0 < values.board.coverage_percentile <= 100:
        raise ValueError('board.minimum_bearing_z 或 coverage_percentile 超出范围')
    if values.board.minimum_reference_tags < values.board.minimum_pnp_tags or values.board.minimum_pnp_tags < 4:
        raise ValueError('board 需要 minimum_reference_tags >= minimum_pnp_tags >= 4')
    if values.checks.minimum_comparison_acceptance_frames < values.board.minimum_comparison_frames:
        raise ValueError('checks.minimum_comparison_acceptance_frames 不能小于 board.minimum_comparison_frames')
    if not 0 < values.checks.minimum_comparison_coverage_fraction <= 1:
        raise ValueError('checks.minimum_comparison_coverage_fraction 必须在 (0, 1] 之间')
    a_sel = values.intrinsics_selection
    if a_sel.min_tags < 4:
        raise ValueError('intrinsics_selection.min_tags 必须 >= 4')
    if not 0 < a_sel.blur_sharpness_ratio < 1:
        raise ValueError('intrinsics_selection.blur_sharpness_ratio 必须在 0–1 之间')
    if not 0 < a_sel.center_radius < a_sel.outer_radius < 1:
        raise ValueError('intrinsics_selection 需要 0 < center_radius < outer_radius < 1')
    if a_sel.minimum_frames_after_prune > a_sel.target_frames:
        raise ValueError('intrinsics_selection.minimum_frames_after_prune 不能大于 target_frames')
    b_sel = values.camera_imu_selection
    if b_sel.min_tags < 4:
        raise ValueError('camera_imu_selection.min_tags 必须 >= 4')
    if not 0 < b_sel.blur_sharpness_ratio < 1:
        raise ValueError('camera_imu_selection.blur_sharpness_ratio 必须在 0–1 之间')
    if not 0 < b_sel.coarse_toff_min_corr < 1:
        raise ValueError('camera_imu_selection.coarse_toff_min_corr 必须在 0–1 之间')


def decode_parameters(kind: str, configuration_values: dict):
    """Decode a complete snapshot; no defaults."""
    if kind != 'calibration':
        raise ValueError(f'仅支持标定参数解码：{kind!r}（重建参数请使用 umi.config.reconstruction）')
    values = decode_dataclass(CalibrationParameters, configuration_values)
    _validate_parameters(values)
    return values


def computation_values(kind: str, values: dict) -> dict:
    configuration_values = json.loads(json.dumps(values))
    if kind == 'trajectory':
        # Calibration C uses local ORB or fixed-map fusion. Poster VIO cannot
        # influence either engine's observations or metric trajectory.
        configuration_values.pop('poster_vio', None)
        return configuration_values
    configuration_values.pop('checks', None)
    configuration_values.pop('trajectory_validation', None)
    if 'factory' in configuration_values:
        for field in ('minimum_holdout_frames', 'holdout_warn_rms_px'):
            configuration_values['factory'].pop(field, None)
    return configuration_values


@dataclass(frozen=True)
class Configuration:
    kind: str
    values: CalibrationParameters | ReconstructionParameters
    sources: tuple[str, ...]
    overrides_json: str
    cli_overrides_json: str = "{}"
    trajectory_validation_source: Path | None = None

    @property
    def computation_hash(self) -> str:
        return artifact_identity.canonical_hash(computation_values(self.kind, asdict(self.values)))

    @property
    def evaluation_hash(self) -> str:
        if self.kind == 'trajectory':
            return artifact_identity.canonical_hash({})
        return artifact_identity.canonical_hash(dict(checks=asdict(self.values.checks), factory=dict(
            minimum_holdout_frames=self.values.factory.minimum_holdout_frames,
            holdout_warn_rms_px=self.values.factory.holdout_warn_rms_px)))

    def snapshot(self) -> dict:
        return dict(kind=self.kind, schema_version=self.values.schema_version, values=asdict(self.values),
                    sources=list(self.sources), overrides=json.loads(self.overrides_json),
                    cli_overrides=json.loads(self.cli_overrides_json),
                    computation_hash=self.computation_hash, evaluation_hash=self.evaluation_hash)

    def load_trajectory_validation(self, *, tag_size_m: float | None = None) -> Configuration:
        """Resolve C's config; its initialization tag shares the measured board size."""
        from umi.config import reconstruction

        path = self.values.trajectory_validation.config
        target = Path(path).expanduser() if path else None
        if target is not None and not target.is_absolute():
            source_path = self.trajectory_validation_source or Path(self.sources[0])
            target = source_path.parent / target
        # C validates one candidate camera independently; pass canonical tag size override.
        overrides = ({'orb': {'initial_tag': {'size_m': tag_size_m}}}
                     if tag_size_m is not None else {})
        sources = [str(reconstruction.COMMON_PATH)]
        resolved_target = target.resolve() if target is not None else None
        if resolved_target is not None:
            sources.append(str(resolved_target))
        values = reconstruction.load_reconstruction(
            resolved_target, overrides=overrides or None, trajectory_only=resolved_target is not None)
        changed = _changed_values(asdict(reconstruction.load_reconstruction()), asdict(values))
        return Configuration('trajectory', values, tuple(sources), json.dumps(changed, sort_keys=True),
                             json.dumps(overrides, sort_keys=True))


def _project_defaults() -> tuple[dict, list[str]]:
    from umi.config import reconstruction

    default_path = ALGORITHM_DIRECTORY / 'calibration.yaml'
    defaults = read_yaml(default_path)
    if 'imu' in defaults:
        raise ValueError(f'{default_path}: IMU 默认值由 reconstruction/common.yaml 的 imu.noise 提供')
    noise = reconstruction.load_reconstruction().imu.noise
    defaults['imu'] = {name: getattr(noise, name) for name in CALIBRATION_IMU_FIELDS}
    return defaults, [str(default_path), str(reconstruction.COMMON_PATH)]


def load(kind: str, path: Path | None = None, overrides: dict | None = None, *, inline: dict | None = None) -> Configuration:
    """加载标定配置（重建配置请使用 umi.config.reconstruction.load_reconstruction）。"""
    if kind != 'calibration':
        raise ValueError(f'仅支持加载标定配置：{kind!r}（重建参数请使用 umi.config.reconstruction.load_reconstruction）')
    try:
        defaults, sources = _project_defaults()
        overlay = {}
        if path is not None:
            path = Path(path).expanduser().resolve()
            overlay = read_yaml(path)
            configuration_values = merge_overrides(defaults, overlay)
            sources.append(str(path))
        else:
            configuration_values = defaults
        configuration_values = merge_overrides(configuration_values, inline or {})
        configuration_values = merge_overrides(configuration_values, overrides or {})
        effective = decode_parameters(kind, configuration_values)
        changed = _changed_values(defaults, asdict(effective))
        validation_source = path if 'config' in overlay.get('trajectory_validation', {}) else Path(sources[0])
        return Configuration(kind, effective, tuple(sources), json.dumps(changed, sort_keys=True),
                             json.dumps(overrides or {}, sort_keys=True), trajectory_validation_source=validation_source)
    except (OSError, YAMLError) as error:
        raise ValueError(f'读取 {kind} 配置失败：{error}') from error


def _changed_values(defaults: dict, effective: dict) -> dict:
    return {name: (_changed_values(defaults[name], value) if isinstance(value, dict) else value)
            for name, value in effective.items() if defaults[name] != value}


def write_yaml(path: Path, values) -> None:
    """Emit the complete resolved parameters for a child process or portable YAML."""
    document = values.public_dict() if isinstance(values, ReconstructionParameters) else asdict(values)
    write_mapping(path, document)

