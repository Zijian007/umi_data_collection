"""Read capture declarations and processing policies from collection.yaml."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from pathlib import Path

from umi.config.audio_sync import validate_algorithm
from umi.config.reconstruction import DEFAULT_POSTER_FUSION_METHOD
from umi.core.arms import ARMS, read_arms
from umi.infra.files import read_yaml
from umi.infra.paths import CONFIG_ROOT, ENVIRONMENT_POSTER_LAYOUT, PROJECT_ROOT

DEFAULT_COLLECTION_PATH = CONFIG_ROOT / 'collection_defaults.yaml'
COLLECTION_SCHEMA_VERSION = 3

SYNC_MODES = ('audio_auto', 'assumed_simultaneous', 'manual')
BATCH_SYNC_MODES = ('audio_auto', 'assumed_simultaneous')
POSTER_SCALES = ('off', 'diagnose', 'correct')
POSTER_CONSTRAINTS = ('staged', 'joint', 'off')
POSTER_BACKENDS = ('poster_independent', 'poster_vio')
BACKENDS = ('scene_map', *POSTER_BACKENDS)
MODES = (*BACKENDS, 'auto')

_DOCUMENT_FIELDS = {'schema_version', 'capture', 'processing'}
_CAPTURE_FIELDS = {'kit', 'arms', 'description', 'instruction', 'mapping', 'takes'}
_CAPTURE_TAKE_FIELDS = {'sequence', 'recordings'}
_PROCESSING_FIELDS = {'sync', 'poster', 'map', 'edge_trim', 'backend', 'takes'}
_PROCESSING_TAKE_FIELDS = {'instruction', 'arms', 'sync', 'map', 'edge_trim', 'backend'}


@dataclass(frozen=True)
class EdgeTrimPatch:
    """Partial or complete edge-trim override at batch or task scope."""

    enabled: bool | None = None
    minimum_missing_duration_s: float | None = None

    def to_dict(self) -> dict[str, bool | float]:
        result: dict[str, bool | float] = {}
        if self.enabled is not None:
            result['enabled'] = self.enabled
        if self.minimum_missing_duration_s is not None:
            result['minimum_missing_duration_s'] = self.minimum_missing_duration_s
        return result


@dataclass(frozen=True)
class EdgeTrimPolicy:
    """Resolved edge-trim policy with all fields populated."""

    enabled: bool
    minimum_missing_duration_s: float

    def apply(self, patch: EdgeTrimPatch | None) -> EdgeTrimPolicy:
        """Apply partial overrides field-by-field without losing inherited siblings."""
        if patch is None:
            return self
        return EdgeTrimPolicy(
            enabled=self.enabled if patch.enabled is None else patch.enabled,
            minimum_missing_duration_s=(
                self.minimum_missing_duration_s
                if patch.minimum_missing_duration_s is None
                else patch.minimum_missing_duration_s
            ),
        )

    def to_dict(self) -> dict[str, bool | float]:
        return {
            'enabled': self.enabled,
            'minimum_missing_duration_s': self.minimum_missing_duration_s,
        }

    def to_reuse_dict(self) -> dict[str, bool | float]:
        """Collapse disabled state to {} so omitted vs enabled:false share one cache hash."""
        return self.to_dict() if self.enabled else {}


@dataclass(frozen=True)
class SyncPolicy:
    """Resolved batch audio-synchronization policy."""

    mode: str | None
    algorithm: str

    @property
    def audio_enabled(self) -> bool | None:
        return None if self.mode is None else self.mode == 'audio_auto'

    def to_dict(self) -> dict[str, str]:
        result = {'algorithm': self.algorithm}
        if self.mode is not None:
            result['mode'] = self.mode
        return result


@dataclass(frozen=True)
class MapPolicy:
    """Map layout, reference arm, scale policy, and optional batch map version."""

    layout: str
    reference_arm: str
    poster_scale: str = 'off'
    version: str | None = None
    policy: str = 'latest_prior'

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            'layout': self.layout,
            'reference_arm': self.reference_arm,
            'poster_scale': self.poster_scale,
            'policy': self.policy,
        }
        if self.version is not None:
            result['version'] = self.version
        return result


@dataclass(frozen=True)
class PosterPolicy:
    """Environment poster layout path and explicit detection switch."""

    layout: str | None = None
    detection: bool | None = None

    def to_scene_tags(self, poster_scale: str) -> dict | None:
        """Project poster declaration and map poster_scale into Scene._read_tags format."""
        if self.layout is None:
            return None
        mapping_enabled = poster_scale in ('diagnose', 'correct')
        return {
            'enabled': mapping_enabled if self.detection is None else self.detection,
            'layout': self.layout,
            'mapping': {'enabled': mapping_enabled, 'scale': {'enabled': poster_scale == 'correct'}},
            'fusion': {'enabled': False, 'method': DEFAULT_POSTER_FUSION_METHOD},
        }

    def to_dict(self) -> dict[str, object] | None:
        if self.layout is None:
            return None
        result: dict[str, object] = {'layout': self.layout}
        if self.detection is not None:
            result['detection'] = self.detection
        return result


@dataclass(frozen=True)
class BackendPolicy:
    """Batch or task reconstruction backend policy overrides."""

    mode: str | None = None
    auto_order: tuple[str, ...] | None = None
    scene_map_poster_constraint: str | None = None  # 'staged' | 'joint' | 'off' | None
    scene_map_poster_constraint_enabled: bool | None = None
    poster_vio_base_tag: bool | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {}
        if self.mode is not None:
            result['mode'] = self.mode
        if self.auto_order is not None:
            result['auto_order'] = list(self.auto_order)
        if self.scene_map_poster_constraint is not None:
            result['scene_map'] = {'poster_constraint': self.scene_map_poster_constraint}
        elif self.scene_map_poster_constraint_enabled is not None:
            result['scene_map_poster_constraint_enabled'] = self.scene_map_poster_constraint_enabled
        if self.poster_vio_base_tag is not None:
            result['poster_vio'] = {'base_tag': self.poster_vio_base_tag}
        return result


@dataclass(frozen=True)
class TakePolicy:
    """Per-take overrides resolved against batch defaults."""

    arms: tuple[str, ...] | None = None
    instruction: str | None = None
    synchronization: str | Mapping[str, object] | None = None
    map_version: str | None = None
    map_epoch: str | None = None
    edge_trim: EdgeTrimPatch | None = None
    backend: BackendPolicy | None = None

    def to_fingerprint_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-serializable task configuration dict for hashing."""
        result: dict[str, object] = {}
        if self.instruction is not None:
            result['instruction'] = self.instruction
        if self.arms is not None:
            result['expected_arms'] = list(self.arms)
        if self.synchronization is not None:
            result['synchronization'] = (
                dict(self.synchronization) if isinstance(self.synchronization, Mapping) else self.synchronization
            )
        if self.map_epoch is not None:
            result['map_epoch'] = self.map_epoch
        if self.map_version is not None:
            result['map_version'] = self.map_version
        if self.edge_trim is not None:
            result['edge_trim'] = self.edge_trim.to_dict()
        if self.backend is not None:
            result['backend'] = self.backend.to_dict()
        return result


@dataclass(frozen=True)
class CollectionDefaults:
    """Validated project-wide defaults loaded from config/collection_defaults.yaml."""

    path: Path
    sync: SyncPolicy
    map: MapPolicy
    poster: PosterPolicy
    edge_trim: EdgeTrimPolicy
    backend: BackendPolicy

    def report(self) -> dict[str, object]:
        return {
            'path': str(self.path),
            'values': {
                'sync': self.sync.to_dict(),
                'map': {'layout': self.map.layout, 'reference_arm': self.map.reference_arm},
                'poster': {'layout': self.poster.layout},
                'edge_trim': self.edge_trim.to_dict(),
                'backend': self.backend.to_dict(),
            },
        }


@dataclass(frozen=True)
class CollectionSpec:
    """Validated, typed representation of a schema_version 3 collection.yaml."""

    kit: str
    arms: tuple[str, ...]
    description: str
    instruction: str
    sync: SyncPolicy
    map: MapPolicy
    poster: PosterPolicy
    edge_trim: EdgeTrimPolicy
    backend: BackendPolicy
    takes: Mapping[str, TakePolicy]
    disabled_poster_switches: tuple[str, ...]
    capture: Mapping[str, object]

    def to_fingerprint_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-serializable representation for batch config hashing."""
        return {
            'kit': self.kit,
            'arms': list(self.arms),
            'description': self.description,
            'instruction': self.instruction,
            'sync': self.sync.to_dict(),
            'map': self.map.to_dict(),
            'poster': self.poster.to_dict(),
            'edge_trim': self.edge_trim.to_dict(),
            'backend': self.backend.to_dict(),
            'takes': {name: take.to_fingerprint_dict() for name, take in self.takes.items()},
            'disabled_poster_switches': list(self.disabled_poster_switches),
        }


def _mapping(value, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f'{label} 必须是配置表')
    return value


def _fields(record, label: str, allowed: set[str]) -> dict:
    record = _mapping(record, label)
    unknown = set(record) - allowed
    if unknown:
        raise ValueError(f'{label} 含未知字段 {sorted(unknown, key=str)}；允许 {"、".join(sorted(allowed))}')
    return record


def _positive(value, label: str, *, maximum: float | None = None) -> float:
    if (type(value) not in (int, float) or value <= 0
            or (maximum is not None and value > maximum)
            or (type(value) is float and not math.isfinite(value))):
        bound = f'(0, {maximum}]' if maximum is not None else '有限正数'
        raise ValueError(f'{label} 必须为{bound}')
    return float(value)


def _text(document: dict, key: str) -> str:
    value = document.get(key, '')
    if not isinstance(value, str):
        raise ValueError(f'{key} 必须为文本')
    return value


def _arms(value, label: str, available=ARMS) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f'{label} 必须为 left、right 或两者的非空列表')
    return read_arms(value, available, label=label)


def _parse_edge_trim(record, label: str, *, require_all: bool = False) -> EdgeTrimPatch:
    trim = _fields(record, label, {'enabled', 'minimum_missing_duration_s'})
    if require_all:
        for key in ('enabled', 'minimum_missing_duration_s'):
            if key not in trim:
                raise ValueError(f'{label}.{key} 必须填写')
    elif not trim:
        raise ValueError(f'{label} 至少填写 enabled 或 minimum_missing_duration_s')
    enabled = None
    if 'enabled' in trim:
        if type(trim['enabled']) is not bool:
            raise ValueError(f'{label}.enabled 必须为 true 或 false')
        enabled = trim['enabled']
    duration = None
    if 'minimum_missing_duration_s' in trim:
        duration = _positive(trim['minimum_missing_duration_s'], f'{label}.minimum_missing_duration_s')
    return EdgeTrimPatch(enabled=enabled, minimum_missing_duration_s=duration)


def _parse_backend(record, label: str, *, batch: bool = False) -> BackendPolicy:
    record = _fields(record, label, {'mode', 'auto_order', 'scene_map', 'poster_vio'})
    mode = None
    if batch or 'mode' in record:
        mode = record.get('mode')
        if mode not in MODES:
            raise ValueError(f'{label}.mode 必须为 {"、".join(MODES)}')
    auto_order_value = None
    if 'auto_order' in record:
        order = record['auto_order']
        if (not isinstance(order, list) or not order or any(name not in BACKENDS for name in order)
                or len(set(order)) != len(order)):
            raise ValueError(f'{label}.auto_order 必须是非空列表，只允许不重复的 {"、".join(BACKENDS)}')
        auto_order_value = tuple(order)
    scene_map = _fields(record.get('scene_map', {}), f'{label}.scene_map', {'poster_constraint'})
    poster_constraint = None
    constraint_enabled = None
    if 'poster_constraint' in scene_map:
        constraint = scene_map['poster_constraint']
        if constraint not in POSTER_CONSTRAINTS:
            raise ValueError(f'{label}.scene_map.poster_constraint 必须为 staged、joint 或 off')
        poster_constraint = constraint
        constraint_enabled = constraint != 'off'
    vio_label = f'{label}.poster_vio'
    vio = _fields(record.get('poster_vio', {}), vio_label, {'base_tag'})
    base_tag = None
    if 'base_tag' in vio:
        if type(vio['base_tag']) is not bool:
            raise ValueError(f'{vio_label}.base_tag 必须为 true 或 false')
        base_tag = vio['base_tag']
    return BackendPolicy(
        mode=mode,
        auto_order=auto_order_value,
        scene_map_poster_constraint=poster_constraint,
        scene_map_poster_constraint_enabled=constraint_enabled,
        poster_vio_base_tag=base_tag,
    )


def _parse_sync_policy(record, label: str, *, require_all: bool = False) -> tuple[str | None, str | None]:
    """Parse batch sync section (manual offsets belong exclusively at task scope)."""
    record = _fields(record, label, {'mode', 'algorithm'})
    if require_all:
        for key in ('mode', 'algorithm'):
            if key not in record:
                raise ValueError(f'{label}.{key} 必须填写')
    mode = None
    if 'mode' in record:
        if record['mode'] not in BATCH_SYNC_MODES:
            raise ValueError(f'{label}.mode 必须为 audio_auto 或 assumed_simultaneous；manual 偏移写在 takes.<take>.sync')
        mode = record['mode']
    algorithm = validate_algorithm(record['algorithm'], f'{label}.algorithm') if 'algorithm' in record else None
    return mode, algorithm


def _parse_map_policy(record, *, label: str = 'map', allow_optional: bool = True) -> MapPolicy:
    allowed = {'layout', 'reference_arm', 'version', 'poster_scale'} if allow_optional else {'layout', 'reference_arm'}
    map_record = _fields(record, label, allowed)
    layout = map_record.get('layout')
    if layout not in ('auto', 'shared', 'per_arm'):
        raise ValueError(f'{label}.layout 必须为 auto、shared 或 per_arm')
    reference_arm = map_record.get('reference_arm')
    if reference_arm not in ARMS:
        raise ValueError(f'{label}.reference_arm 必须为 left 或 right')
    version = map_record.get('version')
    if version is not None and (not isinstance(version, str) or not version.strip()):
        raise ValueError(f'{label}.version 必须为地图版本字符串或 null')
    poster_scale = map_record.get('poster_scale', 'off')
    if poster_scale not in POSTER_SCALES:
        raise ValueError(f'{label}.poster_scale 必须为 off、diagnose 或 correct')
    return MapPolicy(layout=layout, reference_arm=reference_arm, poster_scale=poster_scale, version=version)


def _parse_poster(poster, poster_scale: str) -> tuple[PosterPolicy, tuple[str, ...]]:
    mapping_enabled = poster_scale in ('diagnose', 'correct')
    if poster is None:
        if mapping_enabled:
            raise ValueError('map.poster_scale 需要 poster.layout')
        return PosterPolicy(), ()
    poster = _fields(poster, 'poster', {'layout', 'detection'})
    if 'layout' not in poster or not isinstance(poster['layout'], str) or not poster['layout'].strip():
        raise ValueError('poster.layout 是必需字段')
    detection = poster.get('detection')
    if detection is not None and type(detection) is not bool:
        raise ValueError('poster.detection 必须为 true 或 false')
    if detection is False and mapping_enabled:
        raise ValueError('poster.detection: false 与 map.poster_scale 冲突')
    disabled = ('detection',) if detection is False else ()
    return PosterPolicy(layout=poster['layout'], detection=detection), disabled


def _parse_task_sync(record, arms: tuple[str, ...], label: str):
    if record is None or isinstance(record, str):
        if record not in SYNC_MODES:
            raise ValueError(f'{label} 必须为 audio_auto、assumed_simultaneous 或 manual')
        if record == 'manual':
            raise ValueError(f'{label}=manual 必须使用配置表并提供 offsets_s、confirmed')
        return record
    record = dict(_mapping(record, label))
    mode = record.get('mode')
    if mode not in SYNC_MODES:
        raise ValueError(f'{label}.mode 必须为 audio_auto、assumed_simultaneous 或 manual')
    allowed = {'mode', 'offsets_s', 'confirmed', 'note'}
    if set(record) - allowed:
        raise ValueError(f'{label} 含未知字段')
    if mode == 'manual' and not {'offsets_s', 'confirmed'} <= set(record):
        raise ValueError(f'{label}=manual 必须提供 offsets_s、confirmed')
    if mode != 'manual' and 'offsets_s' not in record:
        record['offsets_s'] = {arm: 0.0 for arm in arms}
    if 'confirmed' not in record:
        record['confirmed'] = False
    record.setdefault('note', '')
    return record


def _parse_take(name: str, capture_take: dict, processing_take: dict, arms: tuple[str, ...],
                batch_instruction: str) -> TakePolicy:
    instruction: str | None = None
    if 'instruction' in processing_take:
        if not isinstance(processing_take['instruction'], str):
            raise ValueError(f'takes.{name}.instruction 必须为文本')
        instruction = processing_take['instruction']
    elif batch_instruction:
        instruction = batch_instruction

    expected_arms: tuple[str, ...] | None = None
    if 'recordings' in capture_take:
        recordings = _mapping(capture_take['recordings'], f'takes.{name}.recordings')
        expected_arms = _arms(list(recordings), f'takes.{name}.recordings', arms)
        if 'arms' in processing_take and set(_arms(processing_take['arms'], f'takes.{name}.arms', arms)) != set(expected_arms):
            raise ValueError(f'takes.{name}.arms 与 recordings 的侧别不一致')
    elif 'arms' in processing_take:
        expected_arms = _arms(processing_take['arms'], f'takes.{name}.arms', arms)

    synchronization = None
    if 'sync' in processing_take:
        synchronization = _parse_task_sync(
            processing_take['sync'],
            expected_arms if expected_arms is not None else arms,
            f'takes.{name}.sync',
        )

    take_map = _mapping(processing_take.get('map', {}), f'takes.{name}.map')
    if set(take_map) - {'epoch', 'version'}:
        raise ValueError(f'takes.{name}.map 只允许 epoch、version')
    map_epoch = take_map.get('epoch')
    map_version = take_map.get('version')
    for key, value in (('epoch', map_epoch), ('version', map_version)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f'takes.{name}.map.{key} 必须为非空字符串')
    if map_epoch is not None and map_version is not None:
        raise ValueError(f'takes.{name}.map.epoch 与 map.version 不能同时填写')

    edge_trim = (
        _parse_edge_trim(processing_take['edge_trim'], f'takes.{name}.edge_trim')
        if 'edge_trim' in processing_take else None
    )
    backend = (
        _parse_backend(processing_take['backend'], f'takes.{name}.backend')
        if 'backend' in processing_take else None
    )
    return TakePolicy(
        arms=expected_arms,
        instruction=instruction,
        synchronization=synchronization,
        map_version=map_version,
        map_epoch=map_epoch,
        edge_trim=edge_trim,
        backend=backend,
    )


def _uses_default_poster(batch_backend: BackendPolicy, takes: Mapping[str, TakePolicy],
                         default_order: tuple[str, ...]) -> bool:
    policies = [batch_backend, *(take.backend for take in takes.values() if take.backend is not None)]
    for policy in policies:
        mode = policy.mode or batch_backend.mode
        order = policy.auto_order or batch_backend.auto_order or default_order
        candidates = order if mode == 'auto' else (mode,)
        if any(name in POSTER_BACKENDS for name in candidates):
            return True
        constraint = (
            policy.scene_map_poster_constraint_enabled
            if policy.scene_map_poster_constraint_enabled is not None
            else batch_backend.scene_map_poster_constraint_enabled
        )
        if 'scene_map' in candidates and constraint:
            return True
    return False


def validate_collection_defaults(document) -> CollectionDefaults:
    """Validate config/collection_defaults.yaml with every default field required."""
    label = 'collection_defaults.yaml'
    document = _fields(document, label, {'sync', 'map', 'poster', 'edge_trim', 'backend'})
    sync_mode, sync_algorithm = _parse_sync_policy(document.get('sync'), f'{label}.sync', require_all=True)
    assert sync_algorithm is not None
    map_policy = _parse_map_policy(document.get('map'), label=f'{label}.map', allow_optional=False)
    poster_doc = _fields(document.get('poster'), f'{label}.poster', {'layout'})
    poster_layout = poster_doc.get('layout')
    if not isinstance(poster_layout, str) or not poster_layout.strip():
        raise ValueError(f'{label}.poster.layout 必须为非空路径')
    poster_policy = PosterPolicy(layout=poster_layout)
    trim_patch = _parse_edge_trim(document.get('edge_trim'), f'{label}.edge_trim', require_all=True)
    assert trim_patch.enabled is not None and trim_patch.minimum_missing_duration_s is not None
    edge_trim = EdgeTrimPolicy(enabled=trim_patch.enabled, minimum_missing_duration_s=trim_patch.minimum_missing_duration_s)

    backend_label = f'{label}.backend'
    backend_doc = _fields(document.get('backend'), backend_label, {'mode', 'auto_order', 'poster_vio'})
    if 'auto_order' not in backend_doc:
        raise ValueError(f'{backend_label}.auto_order 必须填写')
    vio_label = f'{backend_label}.poster_vio'
    vio = _fields(backend_doc.get('poster_vio'), vio_label, {'base_tag'})
    if type(vio.get('base_tag')) is not bool:
        raise ValueError(f'{vio_label}.base_tag 必须为 true 或 false')
    backend_policy = _parse_backend(backend_doc, backend_label, batch=True)
    return CollectionDefaults(
        path=DEFAULT_COLLECTION_PATH,
        sync=SyncPolicy(mode=sync_mode, algorithm=sync_algorithm),
        map=map_policy,
        poster=poster_policy,
        edge_trim=edge_trim,
        backend=backend_policy,
    )


def load_defaults(path: Path | None = None) -> CollectionDefaults:
    path = (path or DEFAULT_COLLECTION_PATH).expanduser().resolve()
    validated = validate_collection_defaults(read_yaml(path))
    return replace(validated, path=path)


@lru_cache(maxsize=None)
def current_defaults() -> CollectionDefaults:
    return load_defaults()


def audio_sync_enabled() -> bool:
    enabled = current_defaults().sync.audio_enabled
    assert enabled is not None
    return enabled


def audio_sync_algorithm() -> str:
    return current_defaults().sync.algorithm


def poster_vio_base_tag_enabled() -> bool:
    assert current_defaults().backend.poster_vio_base_tag is not None
    return current_defaults().backend.poster_vio_base_tag


def auto_order() -> tuple[str, ...]:
    assert current_defaults().backend.auto_order is not None
    return current_defaults().backend.auto_order


def edge_trim_defaults() -> EdgeTrimPolicy:
    return current_defaults().edge_trim


def default_poster_layout() -> Path:
    """返回项目默认环境海报路径（支持 .pdf 或 .json，相对路径按项目根目录解析）。"""
    layout = current_defaults().poster.layout
    if not layout:
        return ENVIRONMENT_POSTER_LAYOUT.expanduser().resolve()
    candidate = Path(layout).expanduser()
    return (candidate if candidate.is_absolute() else PROJECT_ROOT / candidate).resolve()


def validate_v3_document(document) -> tuple[dict, dict]:
    """Validate strict schema_version: 3 collection.yaml layout and return (capture, processing)."""
    document = _mapping(document, 'collection.yaml')
    if 'schema_version' not in document:
        raise ValueError(
            'collection.yaml 必须声明 schema_version: 3，并将采集字段放在 capture: 下'
        )
    _fields(document, 'collection.yaml', _DOCUMENT_FIELDS)
    if type(document['schema_version']) is not int or document['schema_version'] != COLLECTION_SCHEMA_VERSION:
        raise ValueError(
            f"collection.yaml 不支持 schema_version={document['schema_version']}，"
            f"仅支持 {COLLECTION_SCHEMA_VERSION}；旧批次请运行 python tools/migrate_v3.py 迁移"
        )
    if 'capture' not in document:
        raise ValueError('collection.yaml 需要 capture')
    capture = _fields(document.get('capture'), 'capture', _CAPTURE_FIELDS)
    processing_raw = document['processing'] if 'processing' in document else {}
    processing = _fields(processing_raw, 'processing', _PROCESSING_FIELDS)
    captured_takes = _mapping(capture.get('takes', {}), 'capture.takes')
    for name, take in captured_takes.items():
        fields = _fields(take, f'capture.takes.{name}', _CAPTURE_TAKE_FIELDS)
        if fields.keys() != _CAPTURE_TAKE_FIELDS:
            raise ValueError(f'capture.takes.{name} 需要 sequence 和 recordings')
    take_policies = _mapping(processing.get('takes', {}), 'processing.takes')
    for name, take in take_policies.items():
        _fields(take, f'processing.takes.{name}', _PROCESSING_TAKE_FIELDS)
        if 'mapping' in capture and name not in captured_takes:
            raise ValueError(f'processing.takes.{name} 缺少对应的 capture.takes 条目')
    return capture, processing


def collection_capture(document: dict) -> dict:
    """Validate v3 collection.yaml and return the capture mapping."""
    capture, _ = validate_v3_document(document)
    return capture


def normalize_collection(document: dict) -> CollectionSpec:
    """Validate schema_version 3 collection.yaml and return typed CollectionSpec."""
    capture, processing = validate_v3_document(document)
    for key in ('kit', 'arms'):
        if key not in capture:
            raise ValueError(f'capture 需要 {key}')
    defaults = current_defaults()
    arms = _arms(capture['arms'], 'arms')
    description = _text(capture, 'description')
    instruction = _text(capture, 'instruction')

    if 'mapping' in capture:
        _mapping(capture['mapping'], 'mapping')
    captured_takes = _mapping(capture.get('takes', {}), 'capture.takes')
    if 'mapping' not in capture and captured_takes:
        raise ValueError('take 提供 sequence 或 recordings 时，capture 需要 mapping（无建图时填 {}）')
    take_policies = _mapping(processing.get('takes', {}), 'processing.takes')

    sync_mode, sync_algorithm = _parse_sync_policy(processing.get('sync', {}), 'sync')
    sync = SyncPolicy(
        mode=sync_mode,
        algorithm=defaults.sync.algorithm if sync_algorithm is None else sync_algorithm,
    )

    map_raw = _mapping(processing.get('map', {}), 'map')
    map_policy = _parse_map_policy({'layout': defaults.map.layout, 'reference_arm': defaults.map.reference_arm, **map_raw})

    batch_edge_trim = defaults.edge_trim
    if 'edge_trim' in processing:
        batch_edge_trim = batch_edge_trim.apply(_parse_edge_trim(processing['edge_trim'], 'edge_trim'))

    backend_raw = _mapping(processing.get('backend', {}), 'backend')
    parsed_backend = _parse_backend({'mode': defaults.backend.mode, **backend_raw}, 'backend', batch=True)
    default_base_tag = bool(defaults.backend.poster_vio_base_tag) and len(arms) > 1
    base_tag = default_base_tag if parsed_backend.poster_vio_base_tag is None else parsed_backend.poster_vio_base_tag

    take_names = tuple(dict.fromkeys([*captured_takes, *take_policies]))
    normalized_takes = {
        name: _parse_take(
            name,
            captured_takes.get(name, {}),
            take_policies.get(name, {}),
            arms,
            instruction,
        )
        for name in take_names
    }

    batch_backend = replace(parsed_backend, poster_vio_base_tag=base_tag)
    if 'poster' in processing:
        poster_raw = processing['poster']
    elif _uses_default_poster(batch_backend, normalized_takes, defaults.backend.auto_order or ()):
        poster_raw = {'layout': str(default_poster_layout())}
    else:
        poster_raw = None
    poster, disabled_switches = _parse_poster(poster_raw, map_policy.poster_scale)

    constraint_enabled = parsed_backend.scene_map_poster_constraint_enabled
    if constraint_enabled is None:
        constraint_enabled = poster.layout is not None and not disabled_switches
    batch_backend = replace(batch_backend, scene_map_poster_constraint_enabled=constraint_enabled)

    return CollectionSpec(
        kit=capture['kit'],
        arms=arms,
        description=description,
        instruction=instruction,
        sync=sync,
        map=map_policy,
        poster=poster,
        edge_trim=batch_edge_trim,
        backend=batch_backend,
        takes=normalized_takes,
        disabled_poster_switches=disabled_switches,
        capture=capture,
    )


def require_poster(scene) -> None:
    if not scene.environment_tag_detection or not scene.parameters.scene_map.poster.tag_fusion_enabled:
        raise ValueError('海报重建需要有效的 poster.layout、环境标签检测和海报融合')


def apply_backend_options(scene, backend: BackendPolicy | None, *,
                          edge_trim: EdgeTrimPatch | None = None):
    """Apply one typed batch or task layer, inheriting omitted options."""
    if backend is None and edge_trim is None:
        return scene
    parameters: dict[str, object] = {}
    mode = scene.reconstruction_mode
    order = scene.auto_order
    base_tag = scene.poster_vio_base_tag_enabled
    constraint_enabled = scene.scene_map_poster_constraint_enabled
    if backend is not None:
        if backend.mode is not None:
            mode = backend.mode
        if backend.auto_order is not None:
            order = backend.auto_order
        if backend.poster_vio_base_tag is not None:
            base_tag = backend.poster_vio_base_tag
        if backend.scene_map_poster_constraint_enabled is not None:
            constraint_enabled = backend.scene_map_poster_constraint_enabled
        if backend.scene_map_poster_constraint in ('staged', 'joint'):
            parameters['scene_map.poster.tag_fusion_method'] = backend.scene_map_poster_constraint
    trim = scene.edge_trim.apply(edge_trim)
    return replace(
        scene,
        reconstruction_mode=mode,
        auto_order=order,
        poster_vio_base_tag_enabled=base_tag,
        scene_map_poster_constraint_enabled=constraint_enabled,
        edge_trim=trim,
        parameters=scene.parameters.with_overrides(parameters) if parameters else scene.parameters,
    )


def apply_scene_map_poster_policy(scene):
    enabled = scene.scene_map_poster_constraint_enabled
    detection = scene.scene_map_tag_detection_enabled
    if detection is None:
        detection = scene.poster_detection_enabled
    if enabled == scene.parameters.scene_map.poster.tag_fusion_enabled and detection == scene.poster_detection_enabled:
        return scene
    return replace(
        scene,
        poster_detection_enabled=detection,
        parameters=scene.parameters.with_overrides({'scene_map.poster.tag_fusion_enabled': enabled}),
    )


def uses_edge_trim(scene, backend: str) -> bool:
    if not scene.edge_trim.enabled:
        return False
    if backend == 'scene_map':
        return scene.scene_map_poster_constraint_enabled
    return backend in POSTER_BACKENDS


def apply_task_backend(scene, disabled_poster_switches: tuple[str, ...] = ()):
    """Derive required poster capabilities for this task from the selected backend."""
    mode = scene.reconstruction_mode
    map_constraint = scene.scene_map_poster_constraint_enabled
    if not map_constraint and (mode == 'scene_map' or (mode == 'auto' and scene.auto_order == ('scene_map',))):
        return apply_scene_map_poster_policy(scene)
    if scene.tag_layout is None:
        raise ValueError(f'{mode} 需要 poster.layout')
    for field in disabled_poster_switches:
        raise ValueError(f'{mode} 与 poster.{field}: false 冲突；省略开关即可')
    # Auto needs poster capabilities only after a map candidate without its own poster constraint.
    map_detection = scene.poster_detection_enabled if mode == 'auto' and map_constraint is False else None
    return replace(
        scene,
        poster_detection_enabled=True,
        scene_map_tag_detection_enabled=map_detection,
        mode='shared_front' if mode in ('poster_independent', 'poster_vio') else scene.mode,
        parameters=scene.parameters.with_overrides({'scene_map.poster.tag_fusion_enabled': True}),
    )


def task_modes(collection: CollectionSpec) -> tuple[str, dict[str, str]]:
    """Read backend modes from the normalized collection."""
    default = collection.backend.mode
    assert default is not None
    modes = {
        name: (take.backend.mode if take.backend is not None and take.backend.mode is not None else default)
        for name, take in collection.takes.items()
    }
    return default, modes
