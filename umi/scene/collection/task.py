"""Read and write registered task manifests and validate their recording references."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from umi.config.collection_schema import CollectionSpec, normalize_collection
from umi.core.arms import ARMS
from umi.devices import registry
from umi.infra.files import read_yaml, write_yaml
from umi.scene.collection.resolve import SceneOverrides
from umi.scene.collection.resolve import require_keys
from umi.scene.collection.resolve import resolve_path
from umi.scene.collection.resolve import resolve_task_configuration
from umi.store import layout, runs
from umi.scene.collection.recordings import validate_original
from umi.scene.models import Episode
from umi.scene.models import Session


def read_recordings(
    base: Path, recording_references: dict, *, verify: bool = True
) -> tuple[dict[str, Path], dict[str, str]]:
    require_keys(recording_references, set(ARMS), set(), 'recordings')
    if not recording_references:
        raise ValueError('至少需要一只手的录像')
    recording_paths, serials = {}, {}
    for arm, item in recording_references.items():
        require_keys(
            item,
            {'serial', 'path', 'sha256', 'started_at_unix_s', 'duration_s'},
            {'serial', 'path', 'sha256'},
            '录像引用',
        )
        serials[arm] = registry.validate_id(item['serial'])
        path = resolve_path(base, item['path'])
        validate_original(path, item['sha256'], verify=verify)
        recording_paths[arm] = path
    if len(set(recording_paths.values())) != len(recording_paths) or len(set(serials.values())) != len(serials):
        raise ValueError('左右手必须使用不同设备的不同录像')
    return recording_paths, serials


def read_episode_document(path: Path) -> dict:
    root = layout.owner(path)
    document = read_yaml(path)
    require_keys(document, {'schema_version', 'session', 'recordings'}, {'schema_version', 'recordings'}, 'episode')
    if type(document['schema_version']) is not int or document['schema_version'] != 5:
        raise ValueError('任务清单需要 schema_version: 5；旧任务请重新运行 ./umi-scene.sh run 登记')
    session_path = layout.manifest(root.parent, 'manifest.yaml')
    if (
        'session' in document
        and layout.manifest(resolve_path(root, document['session']), 'manifest.yaml') != session_path
    ):
        raise ValueError('任务必须直接位于所属采集批次目录下')
    return document


def read_episode(
    path: Path,
    *,
    verify: bool = True,
    overrides: SceneOverrides | None = None,
    map_epoch_override: str | None = None,
    allow_pending_map: bool = False,
) -> Episode:
    path = layout.manifest(path, 'episode.yaml')
    root = layout.owner(path)
    episode_document = read_episode_document(path)
    session_path = layout.manifest(root.parent, 'manifest.yaml')
    collection_path = root.parent / 'collection.yaml'
    collection = normalize_collection(read_yaml(collection_path)) if collection_path.is_file() else None
    from umi.scene.collection.batch import read_batch

    session = read_batch(session_path, overrides=overrides, collection=collection)
    return episode_from_recordings(
        path,
        session,
        episode_document['recordings'],
        verify=verify,
        map_epoch_override=map_epoch_override,
        allow_pending_map=allow_pending_map,
        collection=collection,
    )


def episode_from_recordings(
    path: Path,
    session: Session,
    raw_recording_references: dict,
    *,
    verify: bool = True,
    map_epoch_override: str | None = None,
    allow_pending_map: bool = False,
    collection: CollectionSpec | None = None,
    epoch_plan=None,
) -> Episode:
    root = layout.owner(path)
    if root.parent != session.root:
        raise ValueError('任务必须直接位于采集批次的 <任务>/ 目录')
    resolved = resolve_task_configuration(
        root,
        session.scene,
        session.expected_arms,
        session.map_version,
        map_epoch_override=map_epoch_override,
        collection=collection,
        epoch_plan=epoch_plan,
    )
    resolved.require_ready_map(allow_pending=allow_pending_map)
    session = replace(session, scene=resolved.scene)
    expected = resolved.expected_arms
    # collection.yaml 的 arms（以及任务级 arms 子集）定义本次任务
    # 实际消费的手。旧清单可能是在双手配置下生成的，即使后来把批次改成
    # 单手，磁盘上的另一侧原片也不应阻断当前任务；过滤后再校验设备身份。
    # 任务声明扩展批次手臂的情况已经由 resolve_task_configuration 拒绝，
    # 因而这里的额外引用只能是历史清单中的未使用手臂。
    require_keys(raw_recording_references, {'left', 'right'}, set(), 'recordings')
    recording_references = {arm: item for arm, item in raw_recording_references.items() if arm in expected}
    recording_paths, serials = read_recordings(root, recording_references, verify=verify)
    if any(serial != session.arm_serials[arm] for arm, serial in serials.items()):
        raise ValueError('录像清单的设备身份与套件的左右手配置不一致')
    return Episode(
        path,
        session,
        recording_paths,
        serials,
        expected,
        recording_references,
        resolved.instruction,
        resolved.synchronization,
        resolved.map_version,
        resolved.map_selection,
    )


def write_episode(path: Path, recording_refs: dict) -> None:
    """保存自动登记结果；原片引用变化时使旧运行失效。"""
    previous_record = read_yaml(path) if path.exists() else {}
    task_record = dict(schema_version=5, recordings=recording_refs)
    if task_record != previous_record:
        write_yaml(path, task_record)
        episode = read_episode(path, verify=False, allow_pending_map=True)
        runs.invalidate_task_state(episode.root)
