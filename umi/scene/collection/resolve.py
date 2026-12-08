"""批次声明、任务有效配置与专家覆盖。"""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import dataclass, field as dataclass_field, replace
from pathlib import Path

from umi.config import collection_schema, reconstruction
from umi.config.collection_schema import (
    BackendPolicy,
    CollectionSpec,
    MODES,
    POSTER_BACKENDS,
    TaskPolicy,
    apply_backend_options,
    apply_task_backend,
    normalize_collection,
)
from umi.config.parameter_models import ReconstructionParameters
from umi.config.reconstruction import apply_overlay, load_reconstruction, validate_fusion_method
from umi.core.arms import ARMS, read_arms, resolve_arms
from umi.devices import registry
from umi.infra import provenance
from umi.infra import provenance as artifact_identity
from umi.infra.files import read_yaml
from umi.infra.paths import ENVIRONMENT_POSTER_LAYOUT, PROJECT_ROOT
from umi.scene.maps import epochs as epoch_selection
from umi.store import layout
from umi.scene.models import Scene

ROOT = PROJECT_ROOT
BATCH_FIELDS = {'kit', 'arms', 'map_version', 'map_policy'}


def require_keys(document: dict, allowed: set, required: set, label: str) -> None:
    if not isinstance(document, dict) or document.keys() - allowed or required - document.keys():
        raise ValueError(f'{label} 字段缺失或含未知项；允许 {sorted(allowed)}，必需 {sorted(required)}')


def resolve_path(base: Path, value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError('文件路径必须为非空字符串')
    return (base / Path(value).expanduser()).resolve()


def validate_name(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r'[\w-]+', value, re.UNICODE):
        raise ValueError('场景和任务名称只允许字母、数字、中文、下划线和连字符')
    return value


def validate_episode_name(value: str) -> str:
    value = validate_name(value)
    if value in layout.INTERNAL_DIRECTORIES:
        raise ValueError(f'任务名不能使用内部目录名称：{value}')
    return value


def validate_batch_name(value: str) -> str:
    value = validate_name(value)
    if value in layout.INTERNAL_DIRECTORIES | {'kits', 'sessions'}:
        raise ValueError(f'批次名不能使用内部目录名称：{value}')
    return value


def scene_definition(scene_document: dict, name: str, *, default_mode: str = 'shared_front') -> dict:
    """在内存中补齐场景默认值，目录是场景身份的来源。"""
    version = scene_document.get('schema_version', 3)
    if type(version) is not int or version != 3:
        raise ValueError('场景配置需要 schema_version: 3')
    if any(key in scene_document for key in ('trajectory', 'parameters')):
        raise ValueError('collection.yaml 的 scene 不承载算法参数；请用 --expert-config，格式见 config/README.md')
    require_keys(scene_document, {'schema_version', 'mode', 'layout', 'reference_arm', 'map_reference_arm', 'description', 'tags'}, set(), 'scene')
    scene_document = dict(scene_document)
    layout = scene_document.pop('layout', None)
    if layout is not None:
        if 'mode' in scene_document:
            raise ValueError('scene 不能同时填写 layout 和 mode')
        layout_modes = {'auto': 'auto', 'shared': 'shared_front', 'per_arm': 'dual'}
        if layout not in layout_modes:
            raise ValueError('scene.layout 必须是 auto、shared 或 per_arm')
        scene_document['mode'] = layout_modes[layout]
    map_reference_arm = scene_document.pop('map_reference_arm', None)
    if map_reference_arm is not None:
        if 'reference_arm' in scene_document:
            raise ValueError('scene 不能同时填写 map_reference_arm 和 reference_arm')
        scene_document['reference_arm'] = map_reference_arm
    normalized = dict(schema_version=3, name=validate_name(name), mode=default_mode, reference_arm='left',
                      description='', trajectory={}, parameters={})
    normalized.update(scene_document)
    if not isinstance(normalized['description'], str):
        raise ValueError('场景 description 必须为字符串')
    return normalized


def _resolve_poster_layout_path(base: Path, value: str) -> Path:
    resolved = resolve_path(base, value)
    if resolved.exists():
        return resolved
    raw = Path(value).expanduser()
    if not raw.is_absolute():
        project_candidate = (PROJECT_ROOT / raw).resolve()
        if project_candidate.exists():
            return project_candidate
    return resolved


def _read_tags(tags, base: Path, parameters: ReconstructionParameters) -> tuple[ReconstructionParameters, Path, bool]:
    """解析 scene.tags：布局、检测总开关、建图/尺度/融合开关和融合方法。"""
    from umi.perception.poster.layout import load
    if not isinstance(tags, dict):
        raise ValueError('scene.tags 必须是配置表')
    require_keys(tags, {'enabled', 'layout', 'mapping', 'fusion'}, {'enabled', 'layout'}, 'scene.tags')
    mapping = tags.get('mapping', {})
    fusion = tags.get('fusion', {})
    if not isinstance(mapping, dict) or not isinstance(fusion, dict):
        raise ValueError('scene.tags.mapping 和 scene.tags.fusion 必须是配置表')
    require_keys(mapping, {'enabled', 'scale'}, set(), 'scene.tags.mapping')
    require_keys(fusion, {'enabled', 'method'}, set(), 'scene.tags.fusion')
    scale = mapping.get('scale', {})
    if not isinstance(scale, dict):
        raise ValueError('scene.tags.mapping.scale 必须是配置表')
    require_keys(scale, {'enabled'}, set(), 'scene.tags.mapping.scale')
    method = fusion.get('method', parameters.scene_map.poster.tag_fusion_method)
    validate_fusion_method(method, 'scene.tags.fusion.method')
    values = {
        'enabled': tags['enabled'],
        'mapping': mapping.get('enabled', False),
        'scale': scale.get('enabled', False),
        'fusion': fusion.get('enabled', False),
    }
    if any(type(value) is not bool for value in values.values()):
        raise ValueError('scene.tags.enabled、mapping.enabled、mapping.scale.enabled、fusion.enabled 必须为布尔值')
    if (values['mapping'] or values['scale'] or values['fusion']) and not values['enabled']:
        raise ValueError('启用 scene.tags.mapping 或 scene.tags.fusion 前必须开启 scene.tags.enabled')
    if values['scale'] and not values['mapping']:
        raise ValueError('启用 scene.tags.mapping.scale.enabled 前必须开启 scene.tags.mapping.enabled')
    parameters = parameters.with_overrides({
        'scene_map.poster.tag_mapping_enabled': values['mapping'],
        'scene_map.poster.tag_mapping_scale_enabled': values['scale'],
        'scene_map.poster.tag_fusion_enabled': values['fusion'],
        'scene_map.poster.tag_fusion_method': method,
    })
    tag_layout = _resolve_poster_layout_path(base, tags['layout'])
    load(tag_layout)  # 在创建运行目录或清理旧结果之前验证几何资产。
    return parameters, tag_layout, values['enabled']


def read_scene(path: Path, *, overrides: SceneOverrides | None = None,
               collection: CollectionSpec | None = None) -> Scene:
    path = path.expanduser().resolve()
    if path.is_dir():
        path /= 'collection.yaml'
    layout.reject_legacy_user_file(path)
    if path.name != 'collection.yaml':
        raise ValueError('场景配置必须是批次根目录的 collection.yaml')
    if not path.is_file():
        raise ValueError(f'缺少批次配置 collection.yaml：{path}')
    base = path.parent.parent
    if collection is None:
        collection = normalize_collection(read_yaml(path))
    raw_scene = {
        'layout': collection.map.layout,
        'map_reference_arm': collection.map.reference_arm,
        'description': collection.description,
    }
    tags = collection.poster.to_scene_tags(collection.map.poster_scale)
    if tags is not None:
        raw_scene['tags'] = tags
    # scene_definition 拒绝 scene 内的 trajectory / parameters，算法参数只来自默认值和 overrides。
    scene_document = scene_definition(raw_scene, base.name, default_mode='auto')
    if scene_document['mode'] not in ('shared_front', 'dual', 'auto'):
        raise ValueError('场景 mode 必须为 shared_front、dual 或 auto')
    if scene_document['reference_arm'] not in ARMS:
        raise ValueError('map_reference_arm 必须为 left 或 right')
    # 用途开关来自 collection，--expert-config / --backend 覆盖算法与后端参数。
    gap_sources: dict[str, str] = {}
    parameters = load_reconstruction(gap_sources=gap_sources)
    tag_layout = None
    poster_detection_enabled = False
    if 'tags' in scene_document:
        parameters, tag_layout, poster_detection_enabled = _read_tags(scene_document['tags'], base, parameters)
    parameters = apply_overrides(parameters, overrides, gap_sources=gap_sources)
    if parameters.scene_map.poster.tag_fusion_enabled or parameters.scene_map.poster.tag_mapping_enabled:
        if tag_layout is None:
            raise ValueError('启用环境标签需要 collection.yaml 的 scene.tags.layout')
        if not poster_detection_enabled:
            raise ValueError('启用环境标签建图或融合前必须开启 scene.tags.enabled')
    parameter_sources = tuple(map(str, reconstruction.DEFAULT_PATHS))
    if overrides is not None:
        parameter_sources = (*parameter_sources, '<cli>' if overrides.path is None else str(overrides.path))
    scene = Scene(path, scene_document['name'], scene_document['mode'], scene_document['reference_arm'],
                  recordings={}, rear_calibrations={}, parameters=parameters,
                  tag_layout=tag_layout, overrides=overrides, parameter_sources=parameter_sources,
                  poster_detection_enabled=poster_detection_enabled,
                  edge_trim=collection.edge_trim,
                  position_support_gap_sources=gap_sources)
    scene = apply_backend_options(scene, collection.backend)
    if overrides is not None and overrides.backend is not None:
        if overrides.backend in POSTER_BACKENDS and scene.tag_layout is None:
            from umi.perception.poster.layout import load as load_poster_layout

            default_layout = collection_schema.default_poster_layout()
            load_poster_layout(default_layout)
            scene = replace(scene, tag_layout=default_layout, poster_detection_enabled=True)
        scene = apply_backend_options(scene, BackendPolicy(mode=overrides.backend))
    return scene


@dataclass(frozen=True)
class SceneOverrides:
    """本次场景使用的专家配置与命令行后端覆盖（--expert-config / --backend）。"""
    path: Path | None
    sha256: str
    _values: dict = dataclass_field(repr=False, compare=False)
    _overlay: dict = dataclass_field(repr=False, compare=False)
    _gap_sources: dict[str, str] = dataclass_field(repr=False, compare=False)
    backend: str | None = None

    @classmethod
    def load(cls, path: Path) -> SceneOverrides:
        path = path.expanduser().resolve()
        declaration = read_yaml(path)
        return cls.from_snapshot(dict(path=str(path), sha256=provenance.file_hash(path), values=declaration))

    @classmethod
    def compose(cls, path: Path | None = None, *, backend: str | None = None) -> SceneOverrides | None:
        """组合 --expert-config 文件与 --backend 覆盖，两者皆空返回 None。"""
        if path is None and backend is None:
            return None
        if backend is not None and backend not in MODES:
            raise ValueError(f'--backend 必须为 {"、".join(MODES)}')
        declaration: dict = {}
        resolved_path: Path | None = None
        file_sha: str | None = None
        if path is not None:
            resolved_path = path.expanduser().resolve()
            declaration = read_yaml(resolved_path)
            if not isinstance(declaration, dict):
                raise ValueError('场景 --expert-config 必须是配置表')
            file_sha = provenance.file_hash(resolved_path)
        if path is not None and backend is None:
            assert file_sha is not None
            digest = file_sha
        else:
            digest = provenance.canonical_hash(dict(file_sha256=file_sha, values=declaration, backend=backend))
        return cls._build(resolved_path, digest, declaration, backend=backend)

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> SceneOverrides:
        """验证并还原结果中冻结的算法覆盖。"""
        require_keys(snapshot, {'path', 'sha256', 'values', 'backend'}, {'path', 'sha256', 'values'}, '场景覆盖记录')
        declaration = snapshot['values']
        if not isinstance(declaration, dict):
            raise ValueError('场景 --expert-config 必须是配置表')
        backend = snapshot.get('backend')
        if backend is not None and backend not in MODES:
            raise ValueError(f'--backend 必须为 {"、".join(MODES)}')
        raw_path = snapshot['path']
        path = None if raw_path in (None, '<cli>') else Path(raw_path)
        return cls._build(path, snapshot['sha256'], declaration, backend=backend)

    @classmethod
    def _build(cls, path: Path | None, digest: str, declaration: dict, *, backend: str | None = None) -> SceneOverrides:
        label = '<cli>' if path is None else str(path)
        gap_sources: dict[str, str] = {}
        overlay = reconstruction.validate_overlay(declaration, label=label, gap_sources=gap_sources)
        return cls(path, digest, deepcopy(declaration), overlay, gap_sources, backend=backend)

    @property
    def values(self) -> dict:
        return deepcopy(self._values)

    def overlay(self, *, gap_sources: dict[str, str] | None = None) -> dict:
        """返回规范覆盖字典，可选同步位置支持来源。"""
        if gap_sources is not None:
            gap_sources.update(self._gap_sources)
        return deepcopy(self._overlay)

    def snapshot(self) -> dict:
        record = dict(path=str(self.path) if self.path is not None else '<cli>', sha256=self.sha256, values=self.values)
        if self.backend is not None:
            record['backend'] = self.backend
        return record


def apply_overrides(parameters: ReconstructionParameters, overrides: SceneOverrides | None, *,
                    gap_sources: dict[str, str] | None = None) -> ReconstructionParameters:
    if overrides is None:
        return parameters
    return apply_overlay(parameters, overrides.overlay(gap_sources=gap_sources))


def default_audio_sync_enabled(batch_setting: bool | None) -> bool:
    if batch_setting is not None:
        return batch_setting
    return collection_schema.audio_sync_enabled()


def read_synchronization(synchronization_record: dict | str | None, arms: tuple[str, ...], *,
                         audio_sync_enabled: bool | None = None,
                         audio_sync_algorithm: str | None = None) -> dict:
    """任务视频时钟：t_episode = t_video + offset；首只手为零偏移参考。"""
    if synchronization_record is None:
        synchronization_record = dict(offsets_s={arm: 0. for arm in arms}, confirmed=False, note='')
        if len(arms) == 2 and default_audio_sync_enabled(audio_sync_enabled):
            synchronization_record['mode'] = 'audio_auto'
    elif isinstance(synchronization_record, str):
        # The user-facing shorthand is intentionally small; normalize it to
        # the full internal record before validation and hashing.
        if synchronization_record not in ('audio_auto', 'manual', 'assumed_simultaneous'):
            raise ValueError('synchronization 只能填写 audio_auto、manual 或 assumed_simultaneous')
        synchronization_record = dict(
            mode=synchronization_record,
            offsets_s={arm: 0. for arm in arms},
            confirmed=False,
            note='',
        )
        if synchronization_record['mode'] == 'manual':
            raise ValueError('manual 同步需要填写 offsets_s 和 confirmed')
    elif not isinstance(synchronization_record, dict):
        raise ValueError('synchronization 必须是简写字符串或配置表')
    # ``audio_auto`` is a request for the offline sync stage.  The task file
    # carries placeholder offsets; the session-clock
    # offsets are filled from the input-fingerprinted sync record at run time.
    mode = synchronization_record.get('mode')
    allowed = {'offsets_s', 'confirmed', 'note', 'mode'}
    required = {'confirmed'} if mode == 'audio_auto' else {'offsets_s', 'confirmed'}
    require_keys(synchronization_record, allowed, required, 'synchronization')
    if mode is not None and mode not in ('audio_auto', 'manual', 'assumed_simultaneous'):
        raise ValueError('synchronization.mode 必须是 audio_auto、manual 或 assumed_simultaneous')
    if mode == 'audio_auto' and len(arms) != 2:
        raise ValueError('audio_auto 需要左右两路录像')
    if mode == 'audio_auto' and 'offsets_s' not in synchronization_record:
        synchronization_record = dict(synchronization_record,
                                      offsets_s={arm: 0. for arm in arms})
    offsets = synchronization_record['offsets_s']
    if not isinstance(offsets, dict) or set(offsets) != set(arms):
        raise ValueError('synchronization.offsets_s 必须包含全部预期使用手')
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in offsets.values()):
        raise ValueError('同步偏移必须为有限秒数')
    if offsets[arms[0]] != 0:
        raise ValueError(f'参考手 {arms[0]} 的同步偏移必须为零')
    if mode == 'audio_auto' and any(float(value) != 0. for value in offsets.values()):
        raise ValueError('audio_auto 不接受手工 offsets_s；请由音频同步阶段生成')
    confirmed, note = synchronization_record['confirmed'], synchronization_record.get('note', '')
    if type(confirmed) is not bool or not isinstance(note, str):
        raise ValueError('同步 confirmed 必须为布尔值，note 必须为文本')
    if len(arms) == 1:
        return dict(method='single_camera', offsets_s={arms[0]: 0.}, confirmed=True, note=note)
    if mode == 'audio_auto':
        algorithm = collection_schema.audio_sync_algorithm() if audio_sync_algorithm is None else audio_sync_algorithm
        return dict(method='audio_auto', mode='audio_auto', offsets_s={arm: float(offsets[arm]) for arm in arms},
                    confirmed=False, note=note, algorithm=algorithm)
    if confirmed and not note.strip():
        raise ValueError('确认双手同步时需要填写 note，说明核验依据')
    method = 'manual' if mode == 'manual' or confirmed or any(offsets.values()) else 'assumed_simultaneous'
    return dict(method=method, offsets_s={arm: float(offsets[arm]) for arm in arms}, confirmed=confirmed, note=note)


@dataclass(frozen=True)
class ResolvedTaskConfiguration:
    scene: Scene
    expected_arms: tuple[str, ...]
    instruction: str
    synchronization: dict
    map_selection: dict | None
    map_request: dict

    @property
    def map_version(self) -> str | None:
        return self.map_selection['map_version'] if self.map_selection else None

    def require_ready_map(self, *, allow_pending: bool = False) -> None:
        allowed_statuses = ('ready', 'pending') if allow_pending else ('ready',)
        if (self.scene.reconstruction_mode != 'auto' and self.map_selection
                and self.map_selection['status'] not in allowed_statuses):
            raise epoch_selection.MapEpochError(self.map_selection['reason'])


def resolve_task_configuration(root: Path, scene: Scene, batch_arms: tuple[str, ...],
                               batch_map_version: str | None = None, *,
                               map_epoch_override: str | None = None,
                               collection: CollectionSpec | None = None,
                               epoch_plan: epoch_selection.EpochPlan | None = None) -> ResolvedTaskConfiguration:
    """Read declarations and the epoch plan, never recordings or map assets."""
    if (root / 'task.yaml').is_file():
        layout.reject_legacy_user_file(root / 'task.yaml')
    validate_episode_name(root.name)
    if collection is None:
        collection = normalize_collection(read_yaml(scene.path))
    declaration = collection.tasks.get(root.name, TaskPolicy())
    scene = apply_backend_options(scene, declaration.backend, edge_trim=declaration.edge_trim)
    if scene.overrides is not None and scene.overrides.backend is not None:
        scene = apply_backend_options(scene, BackendPolicy(mode=scene.overrides.backend))
    mode = scene.reconstruction_mode
    scene = apply_task_backend(scene, collection.disabled_poster_switches)
    arms = read_arms(declaration.arms, batch_arms) if declaration.arms is not None else read_arms(batch_arms, batch_arms)
    if len(arms) < 2 and (declaration.backend is None or declaration.backend.poster_vio_base_tag is None):
        scene = replace(scene, poster_vio_base_tag_enabled=False)
    synchronization = read_synchronization(
        declaration.synchronization,
        arms,
        audio_sync_enabled=collection.sync.audio_enabled,
        audio_sync_algorithm=collection.sync.algorithm,
    )
    map_request: dict[str, str] = {}
    if declaration.map_version is not None:
        map_request['map_version'] = declaration.map_version
    if declaration.map_epoch is not None:
        map_request['map_epoch'] = declaration.map_epoch
    if map_epoch_override is not None:
        if not isinstance(map_epoch_override, str) or not map_epoch_override.strip():
            raise ValueError('命令行 map_epoch 必须为非空字符串')
        if 'map_epoch' in map_request and map_request['map_epoch'] != map_epoch_override:
            raise ValueError('命令行 map_epoch 与 collection.yaml.tasks 的 map_epoch 不一致')
        if 'map_version' in map_request:
            raise ValueError('命令行 map_epoch 不能与任务 map.version 同时指定')
        map_request['map_epoch'] = map_epoch_override
    selection = None
    if mode == 'scene_map' or (mode == 'auto' and 'scene_map' in scene.auto_order):
        plan_path = layout.metadata(root.parent, 'map_epochs.yaml')
        try:
            if epoch_plan is None and plan_path.is_file():
                epoch_plan = epoch_selection.read_plan(plan_path)
            selection = epoch_selection.resolve_task_map(epoch_plan, root.name,
                task_map_version=map_request.get('map_version'), task_map_epoch=map_request.get('map_epoch'),
                batch_map_version=collection.map.version or batch_map_version)
            if selection and selection['status'] == 'pending':
                selection = dict(selection, reason=f'任务 {root.name} 选择的地图 epoch 尚未构建：{selection["epoch"]}')
        except epoch_selection.MapEpochError as error:
            selection = dict(status='unavailable', map_version=None, reason=str(error))
        if selection and selection['map_version'] is not None:
            registry.validate_id(selection['map_version'])
    instruction = declaration.instruction if declaration.instruction is not None else collection.instruction
    return ResolvedTaskConfiguration(scene, arms, instruction, synchronization, selection, map_request)


def read_collection(batch: Path) -> tuple[Path, dict, CollectionSpec]:
    """Read the raw declaration and its validated values together."""
    collection = batch / 'collection.yaml'
    retired = batch / 'batch.yaml'
    if retired.is_file():
        layout.reject_legacy_user_file(retired)
    if collection.is_file():
        document = read_yaml(collection)
        return collection, document, normalize_collection(document)
    raise ValueError(f'批次缺少 collection.yaml：{batch}')


def batch_declaration(collection: CollectionSpec) -> dict:
    declaration = {
        'kit': collection.kit,
        'arms': list(collection.arms),
        'map_policy': collection.map.policy,
    }
    if collection.map.version is not None:
        declaration['map_version'] = collection.map.version
    return declaration


def configuration_identity(batch_root: Path, *, collection: CollectionSpec | None = None) -> str | None:
    from umi.scene.collection import kit as kit_inputs

    legacy = batch_root / 'batch.yaml'
    if legacy.is_file():
        layout.reject_legacy_user_file(legacy)
    if collection is None:
        path = batch_root / 'collection.yaml'
        if not path.is_file():
            return None
        collection = normalize_collection(read_yaml(path))
    kit_paths = kit_inputs.kit_declaration_paths(collection.kit)
    kit = read_yaml(kit_paths[0])
    payload = dict(batch=collection.to_fingerprint_dict(), kit=kit)
    if len(kit_paths) > 1:
        payload['gripper'] = read_yaml(kit_paths[1])
    return artifact_identity.canonical_hash(payload)
