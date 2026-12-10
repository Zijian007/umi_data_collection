"""只读场景结果适配；当前结果统一从任务清单取值。"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from umi.infra import provenance as artifact_identity
from umi.store.coordinates import (
    DEFAULT_AXES,
    POSTER_PLANE_AXES,
    MapReference,
    OutputCoordinates,
    validate_poster_placement,
    validate_poster_plane_board_transform,
)


POSE_COLUMNS = ('t_episode_s', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
SCENE_RESULT_VERSION = 9
_ROUTING_FIELDS = ('attempts', 'fallback', 'front_natural_selection', 'recording_trim')


@dataclass(frozen=True)
class ResultPaths:
    run: Path
    published: Path
    evidence: Path

    @property
    def manifest(self) -> Path:
        return self.published / 'episode.json'


def _internal_run(run: Path) -> bool:
    return (run.parent.name == 'runs' and run.parent.parent.parent.name == 'tasks'
            and run.parent.parent.parent.parent.name == '.pipeline')


def result_paths(directory: Path) -> ResultPaths:
    """Resolve a run directory or its published result."""
    directory = directory.resolve()
    if directory.name == 'published' and _internal_run(directory.parent):
        run, published = directory.parent, directory
    elif _internal_run(directory) or (directory / 'published' / 'episode.json').is_file():
        run, published = directory, directory / 'published'
    else:
        run = published = directory
    return ResultPaths(run, published, run / 'evidence')


def is_published_arm(directory: Path) -> bool:
    parent = directory.resolve().parent
    return (parent / 'episode.json').is_file()


def published_arm_run(directory: Path) -> Path:
    """Find the run that owns a published arm."""
    return result_paths(directory.resolve().parent).run


def published_arm_batch(directory: Path) -> tuple[Path, str] | None:
    """Return (batch_root, task_name) for a published arm inside a batch pipeline."""
    run = published_arm_run(directory)
    if not _internal_run(run):
        return None
    return run.parents[4], run.parents[1].name


def arm_evidence(directory: Path, name: str) -> Path:
    """Locate a per-arm diagnostic in the same run."""
    return result_paths(directory.resolve().parent).evidence / directory.name / 'details' / name


def read_result(paths: ResultPaths) -> dict:
    published = paths.published.resolve()
    if not paths.evidence.resolve().is_relative_to(paths.run):
        raise ValueError('诊断目录超出运行目录')
    if not published.is_relative_to(paths.run) or not paths.manifest.resolve().is_relative_to(published):
        raise ValueError('结果清单超出发布目录')
    manifest = json.loads(paths.manifest.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict):
        raise ValueError('任务清单必须是 JSON 对象')
    return manifest


def validate_result(paths: ResultPaths, manifest: dict) -> OutputCoordinates:
    coordinates = read_coordinates(manifest)
    artifact_identity.validate_assets(paths.published, manifest['assets'])
    artifact_identity.validate_assets(paths.evidence, manifest['evidence_assets'])
    return coordinates


def scene_map_identity(map_manifest: dict) -> str:
    """固定地图的坐标身份和全部资产共同参与任务复用。"""
    return artifact_identity.canonical_hash({key: map_manifest[key]
        for key in ('version', 'frame_id', 'mode', 'assets')})


def scene_result_fields(coordinates: OutputCoordinates, evidence: dict, *, scene_name: str, requested_mode: str,
                        map_record: dict | None) -> dict:
    """Serialize the canonical coordinate and routing records for a new scene result."""
    coordinate_record = asdict(coordinates)
    if map_record is not None:
        coordinate_record['source_map'].update(map_record)
    routing = {key: evidence[key] for key in _ROUTING_FIELDS if key in evidence}
    selected = 'scene_map' if coordinates.scope == 'local' else coordinates.backend
    routing.setdefault('attempts', [dict(backend=selected, status='succeeded')])
    estimate = {key: value for key, value in evidence.items() if key not in (*_ROUTING_FIELDS, 'name', 'session')}
    return dict(kind='umi_scene_episode', schema_version=SCENE_RESULT_VERSION, scene_name=scene_name,
                coordinates=coordinate_record, routing=dict(requested_mode=requested_mode, **routing),
                estimate=estimate)


def result_map(manifest: dict) -> dict | None:
    """Return map asset provenance from explicit coordinates."""
    return (manifest.get('coordinates') or {}).get('source_map')


def result_routing(manifest: dict) -> dict:
    return manifest['routing']


def _read_explicit_coordinates(manifest: dict) -> OutputCoordinates:
    record = manifest.get('coordinates')
    if manifest.get('kind') != 'umi_scene_episode' or not isinstance(record, dict):
        raise ValueError('场景结果缺少坐标声明')
    if (not isinstance(manifest.get('routing'), dict) or not isinstance(manifest.get('scene_name'), str)
            or not isinstance(manifest.get('estimate', {}), dict)):
        raise ValueError('场景结果缺少有效的场景身份或后端证据')
    scope, frame_id, backend = (record.get(key) for key in ('scope', 'frame_id', 'backend'))
    if (scope not in ('shared_scene', 'task_poster', 'local') or not isinstance(frame_id, str) or not frame_id
            or backend not in ('scene_map', 'independent', 'poster_vio', 'poster_independent')
            or record.get('units') != 'metres'):
        raise ValueError('场景结果坐标声明无效')
    source = result_map(manifest)
    transform = record.get('T_output_map')
    board_transform = record.get('T_output_board')
    axes = record.get('axes')
    if source is not None:
        if (not isinstance(source, dict) or not isinstance(source.get('version'), str)
                or not isinstance(source.get('frame_id'), str) or not isinstance(source.get('path'), str)
                or Path(source['path']).is_absolute() or backend != 'scene_map'):
            raise ValueError('场景地图来源无效')
        inputs = manifest['inputs']
        identity = scene_map_identity(dict(version=source['version'], frame_id=source['frame_id'],
                                           mode=inputs['map_mode'], assets=inputs['scene_assets']))
        if (identity != inputs['scene_map_sha256'] or source.get('sha256') != inputs['scene_assets'].get('map.json')
                or (inputs.get('scene_map_reference') or {}).get('frame_id') != source['frame_id']):
            raise ValueError('任务声明的场景坐标或地图资产与输入摘要不一致')
    if scope == 'shared_scene':
        if (source is None or source['frame_id'] != frame_id or transform is not None
                or board_transform is not None or axes not in (None, DEFAULT_AXES)):
            raise ValueError('固定地图输出坐标与来源地图不一致')
        axes = DEFAULT_AXES
    elif scope == 'local':
        if (not frame_id.startswith('local:') or len(manifest['arms']) != 1 or source is not None
                or transform is not None or board_transform is not None
                or backend != 'independent' or axes not in (None, DEFAULT_AXES)):
            raise ValueError('独立局部结果的坐标声明无效')
        axes = DEFAULT_AXES
    else:
        if not frame_id.startswith('poster:') or axes != POSTER_PLANE_AXES:
            raise ValueError('任务海报坐标声明无效')
        if board_transform is None:
            raise ValueError('任务海报坐标声明无效')
        validate_poster_plane_board_transform(board_transform)
        arms = [manifest['arm_results'][arm]['fusion'] for arm in manifest['arms']]
        fused = [record.get('environment_poster', {}).get('status') == 'fused' for record in arms]
        if source is not None:
            validate_poster_placement(transform)
            if not any(fused):
                raise ValueError('地图定位的任务海报坐标缺少实际融合')
        elif (transform is not None or backend not in ('poster_vio', 'poster_independent') or not all(fused)
              or any(arm.get('scene_map_priors_used') is not False for arm in arms)):
            raise ValueError('任务海报结果缺少实际融合或含场景地图先验')
    if manifest.get('status') != ('local_ok' if scope == 'local' else 'ok'):
        raise ValueError('任务状态与输出坐标不一致')
    reference = MapReference(source['version'], source['frame_id']) if source is not None else None
    return OutputCoordinates(frame_id, scope, backend, reference, transform, axes, record['units'], board_transform)


def read_coordinates(manifest: dict) -> OutputCoordinates:
    """读取唯一的场景坐标声明，并核对它与输入摘要中的地图身份一致。"""
    if manifest.get('schema_version') != SCENE_RESULT_VERSION:
        raise ValueError('任务清单需要受支持的结果版本')
    return _read_explicit_coordinates(manifest)


def scene_reference(manifest: dict) -> dict:
    """Adapt validated coordinates to the scene dictionary used by existing readers."""
    return _scene_record(manifest, read_coordinates(manifest))


def _scene_record(manifest: dict, coordinates: OutputCoordinates) -> dict:
    routing = result_routing(manifest)
    explicit = routing.get('requested_mode') != 'auto'
    evidence = {key: routing[key] for key in _ROUTING_FIELDS if key in routing and (key != 'attempts' or not explicit)}
    return {**manifest.get('estimate', {}), **evidence, **coordinates.to_record(), 'name': manifest['scene_name']}


def _manifest(directory: Path, manifest: dict | None) -> dict:
    if manifest is None:
        path = directory.parent / 'episode.json'
        if not is_published_arm(directory):
            raise ValueError(f'缺少当前格式任务清单：{path}')
        manifest = json.loads(path.read_text(encoding='utf-8'))
    if (manifest.get('kind') != 'umi_scene_episode'
            or manifest.get('schema_version') != SCENE_RESULT_VERSION):
        raise ValueError('任务清单需要受支持的场景结果版本')
    arm = directory.name
    if manifest['arms'].get(arm) != arm or arm not in manifest['arm_results']:
        raise ValueError('任务结果缺少对应的手或运行元数据')
    return manifest


def read_arm_summary(directory: Path, manifest: dict | None = None) -> dict:
    """返回查看器使用的摘要，不在磁盘生成重复副本。"""
    directory = directory.resolve()
    manifest = _manifest(directory, manifest)
    arm = directory.name
    arm_metadata = manifest['arm_results'][arm]
    coordinates = read_coordinates(manifest)
    summary = {key: arm_metadata[key] for key in ('rows', 'duration_s', 'path_length_m',
        'constraint_fraction', 'calibration_used', 'notes', 'fusion')}
    if 'position_support' in arm_metadata:
        summary['position_support'] = arm_metadata['position_support']
    summary.update(status=manifest['status'], arm=arm, scene=_scene_record(manifest, coordinates),
        video=manifest['inputs']['cameras'][arm]['serial'], flange_frame=manifest['flange_frames'][arm],
        video_time_offset_s=arm_metadata.get('video_time_offset_s', manifest['synchronization']['offsets_s'][arm]))
    if coordinates.scope == 'local':
        summary.update(mode='local', notes=[*summary['notes'], '独立回退：局部坐标，不与场景共享。'])
        return summary
    if not coordinates.uses_map:
        summary.update(mode='poster', notes=[*summary['notes'], '任务海报坐标；无预建场景地图，不跨任务共享。'])
        return summary
    reference = result_map(manifest)
    if not isinstance(reference.get('path'), str) or Path(reference['path']).is_absolute():
        raise ValueError('场景地图引用必须为相对路径')
    # 清单中的地图路径相对于任务运行目录。
    map_frame = manifest['inputs'].get('scene_map_reference') or summary['scene']
    summary.update(mode='scene', map=dict(path=os.path.relpath(published_arm_run(directory) / reference['path'], directory),
                                          sha256=reference['sha256'], frame_id=reference.get('frame_id', map_frame['frame_id'])))
    return summary


def read_arm_settings(directory: Path, manifest: dict | None = None) -> dict:
    """读取本次实际测量与视频配置。"""
    directory = directory.resolve()
    manifest = _manifest(directory, manifest)
    arm = directory.name
    arm_metadata = manifest['arm_results'][arm]
    inputs = manifest['inputs']
    recon_parameters = inputs['reconstruction_parameters']
    video_parameters = (
        recon_parameters['video']
        if 'video' in recon_parameters
        else recon_parameters['recording']['video']
    )
    return dict(scene=scene_reference(manifest), camera=inputs['cameras'][arm],
        measurements=arm_metadata['measurements'], extrinsic_status=arm_metadata.get('extrinsic_status'),
        T_camera_flange=arm_metadata['T_camera_flange'], flange_frame=manifest['flange_frames'][arm],
        video_time_offset_s=arm_metadata.get('video_time_offset_s', manifest['synchronization']['offsets_s'][arm]),
        video_parameters=video_parameters, frame_geometry=arm_metadata['frame_geometry'])


def pose_rows(path: Path) -> Iterator[list[str]]:
    """按相同顺序提供法兰位姿数值列；无需为查看器引入数值计算依赖。"""
    with path.open(encoding='utf-8', newline='') as stream:
        if path.suffix == '.csv':
            for row in csv.DictReader(stream):
                yield [row[column] for column in POSE_COLUMNS]
        else:
            for line in stream:
                if line.strip() and not line.lstrip().startswith('#'):
                    yield line.split()


def quality_summary(arm_results: dict, coordinates: OutputCoordinates, common_interval_s: list[float]) -> dict:
    """Return the compact, raw quality evidence used by terminal and JSON output.

    These values describe what the pipeline verified; they are not an independent
    accuracy score or a substitute for reviewing the trajectory against video.
    """
    arms = {}
    for arm, metadata in arm_results.items():
        constraints = metadata.get('constraint_fraction', {})
        fusion = metadata.get('fusion', {})
        poster = fusion.get('environment_poster')
        support_gap = fusion.get('maximum_position_support_gap_s')
        if support_gap is None:
            support_gap = fusion.get('independent', {}).get('maximum_position_support_gap_s')
        arms[arm] = dict(
            rows=metadata.get('rows'),
            duration_s=metadata.get('duration_s'),
            path_length_m=metadata.get('path_length_m'),
            visual_constraint_fraction=constraints.get('full'),
            imu_constraint_fraction=constraints.get('imu'),
            longest_visual_gap_s=fusion.get('maximum_visual_gap_s'),
            longest_position_support_gap_s=support_gap,
            position_support=metadata.get('position_support'),
            poster_geometry_support=({key: value for key, value in poster.get('position_support', {}).items()
                                      if key != 'frames'} if isinstance(poster, dict) else None),
            visual_consistency_rms_m=fusion.get('visual_consistency_rms_m'),
            environment_poster_status=(poster.get('status')
                                        if isinstance(poster, dict) else None),
            environment_poster_rms_px=(poster.get('final_reprojection_rms_px')
                                        if isinstance(poster, dict) else None),
        )
        if 'tag_distance' in metadata:
            arms[arm]['tag_distance'] = metadata['tag_distance']
    return dict(
        schema_version=1,
        scope=coordinates.scope,
        frame_id=coordinates.frame_id,
        backend=coordinates.backend,
        common_interval_s=list(common_interval_s),
        arms=arms,
        accuracy='not_measured',
    )


def recording_identity(path: Path, *, relative_to: Path | None = None) -> dict:
    """不读内容的原片身份（路径、大小、修改时间），用于运行期间的变化检测。

    传入 ``relative_to``（通常为批次根目录）时，批次内的原片优先记录相对 POSIX 路径，
    使整个场景/批次目录可自由搬移而不受绝对路径变化影响；外部原片回退为绝对路径。
    """
    resolved = path.resolve()
    stat = resolved.stat()
    stored_path = str(path)
    if relative_to is not None:
        base = relative_to.resolve()
        try:
            stored_path = resolved.relative_to(base).as_posix()
        except ValueError:
            stored_path = str(resolved)
    return dict(path=stored_path, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def resolve_recording_path(
    stored: str,
    *,
    batch_root: Path | None = None,
    task_name: str | None = None,
    arm: str | None = None,
) -> Path | None:
    """Resolve a stored recording path (relative to batch root, or legacy absolute)."""
    if not isinstance(stored, str) or not stored:
        return None
    raw = Path(stored)
    if not raw.is_absolute():
        if batch_root is None:
            return None
        base = batch_root.resolve()
        candidate = (base / raw).resolve()
        if not candidate.is_relative_to(base):
            return None
        return candidate
    if raw.is_file():
        return raw.resolve()
    if batch_root is not None and task_name and arm and len(raw.parts) >= 3:
        if raw.parts[-3:] == (task_name, arm, raw.name):
            arm_dir = (batch_root / task_name / arm).resolve()
            candidate = (arm_dir / raw.name).resolve()
            if candidate.is_relative_to(arm_dir) and candidate.is_file():
                return candidate
    return None


def published_episode_arms(paths: ResultPaths, manifest: dict) -> dict[str, Path]:
    """Validate a published scene manifest and locate its arm trajectories."""
    local = manifest.get('status') == 'local_ok'
    if (manifest.get('kind') != 'umi_scene_episode'
            or manifest.get('schema_version') != SCENE_RESULT_VERSION
            or manifest.get('status') != ('local_ok' if local else 'ok')
            or not isinstance(manifest.get('arms'), dict) or not manifest['arms']
            or manifest['arms'].keys() - {'left', 'right'}):
        raise ValueError('共享场景任务清单无效')
    scene_reference(manifest)
    arms = {}
    for arm, relative in manifest['arms'].items():
        if relative != arm:
            raise ValueError('共享场景手路径无效')
        path = (paths.published / relative).resolve()
        pose_path = path / 'trajectory.csv'
        if not path.is_relative_to(paths.published) or not pose_path.is_file():
            raise ValueError('共享场景手路径缺失或越界')
        arms[arm] = path
    return arms
