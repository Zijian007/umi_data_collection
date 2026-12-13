#!/usr/bin/env python3
"""将 v2 磁盘格式（collection.yaml v2 / .pipeline/tasks/ / episode.yaml / episode.json）无损迁移到 v3。

特性：
- 幂等：重复执行零改动；
- 无损：同步升级 state.json、take.json（含 reuse_identity v12）、summary.json 与 datasets/*/meta/umi_export.json 的
  manifest 路径与 manifest_digest，迁移后 umi-solve 100% 复用、umi-export 100% 复用历史 MP4；
- 支持 --dry-run 预览全部计划变更，不改动磁盘。

用法：
  .deps/env/bin/python tools/migrate_v3.py --dry-run
  .deps/env/bin/python tools/migrate_v3.py
  .deps/env/bin/python tools/migrate_v3.py --data-root /path/to/umi_data
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ruamel.yaml import YAML

from umi.config.operational_settings import resolve_data_root
from umi.infra import provenance
from umi.infra.files import atomic_file, write_json


@dataclass
class MigrationReport:
    batches_scanned: int = 0
    batches_changed: int = 0
    collections_upgraded: int = 0
    manifests_upgraded: int = 0
    epoch_plans_upgraded: int = 0
    pipeline_dirs_renamed: int = 0
    take_yamls_renamed: int = 0
    symlinks_rewritten: int = 0
    take_jsons_upgraded: int = 0
    states_upgraded: int = 0
    summaries_upgraded: int = 0
    datasets_scanned: int = 0
    datasets_upgraded: int = 0
    actions: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)

    def record(self, message: str) -> None:
        self.actions.append(message)

    def conflict(self, message: str) -> None:
        self.conflicts.append(message)


def _yaml_roundtrip() -> YAML:
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    return yaml


def _dump_yaml_text(doc: Any) -> str:
    buffer = io.StringIO()
    _yaml_roundtrip().dump(doc, buffer)
    return buffer.getvalue()


def _write_text_atomic(path: Path, content: str) -> None:
    with atomic_file(path) as tmp:
        tmp.write_text(content, encoding='utf-8')


def _write_yaml_atomic(path: Path, doc: Any) -> None:
    _write_text_atomic(path, _dump_yaml_text(doc))


def _rename_mapping_key(mapping: Any, old_key: str, new_key: str) -> bool:
    """在保持 ruamel.yaml CommentedMap 顺序的前提下重命名键。"""
    if not isinstance(mapping, dict) or old_key not in mapping:
        return False
    if new_key in mapping:
        raise ValueError(f'配置同时存在 {old_key} 与 {new_key}，请先人工核对')
    items = list(mapping.items())
    mapping.clear()
    for key, value in items:
        mapping[new_key if key == old_key else key] = value
    return True


def _rewrite_tasks_path(value: str) -> str:
    return value.replace('/.pipeline/tasks/', '/.pipeline/takes/').replace('.pipeline/tasks/', '.pipeline/takes/')


def _migrate_collection(batch: Path, *, dry_run: bool, report: MigrationReport) -> bool:
    path = batch / 'collection.yaml'
    if not path.is_file():
        return False
    yaml = _yaml_roundtrip()
    doc = yaml.load(path.read_text(encoding='utf-8'))
    if not isinstance(doc, dict):
        return False
    changed = False
    version = doc.get('schema_version')
    if version == 2:
        doc['schema_version'] = 3
        changed = True
    elif version not in (3, None):
        raise ValueError(f'{path} 的 schema_version={version} 无法迁移')
    capture = doc.get('capture')
    if isinstance(capture, dict) and _rename_mapping_key(capture, 'tasks', 'takes'):
        changed = True
    processing = doc.get('processing')
    if isinstance(processing, dict) and _rename_mapping_key(processing, 'tasks', 'takes'):
        changed = True
    if changed:
        report.collections_upgraded += 1
        report.record(f'[collection] {path}: v2 → v3')
        if not dry_run:
            _write_yaml_atomic(path, doc)
    return changed


def _migrate_batch_manifest(batch: Path, *, dry_run: bool, report: MigrationReport) -> tuple[bool, tuple[str, str] | None]:
    path = batch / '.pipeline' / 'manifest.yaml'
    if not path.is_file():
        return False, None, None
    orig_bytes = path.read_bytes()
    old_sha = hashlib.sha256(orig_bytes).hexdigest()
    yaml = _yaml_roundtrip()
    doc = yaml.load(orig_bytes.decode('utf-8'))
    if not isinstance(doc, dict):
        return False, None, old_sha
    changed = False
    if doc.get('schema_version') == 5:
        doc['schema_version'] = 6
        changed = True
    if _rename_mapping_key(doc, 'scene', 'collection'):
        changed = True
    if changed:
        new_text = _dump_yaml_text(doc)
        new_sha = hashlib.sha256(new_text.encode('utf-8')).hexdigest()
        report.manifests_upgraded += 1
        report.record(f'[manifest]   {path}: v5 → v6 (scene → collection)')
        if not dry_run:
            _write_text_atomic(path, new_text)
        return True, (old_sha, new_sha), new_sha
    return False, None, old_sha


def _migrate_map_epochs(batch: Path, *, dry_run: bool, report: MigrationReport) -> bool:
    path = batch / '.pipeline' / 'map_epochs.yaml'
    if not path.is_file():
        return False
    yaml = _yaml_roundtrip()
    doc = yaml.load(path.read_text(encoding='utf-8'))
    if not isinstance(doc, dict):
        return False
    changed = False
    if doc.get('schema_version') == 1:
        doc['schema_version'] = 2
        changed = True
    if _rename_mapping_key(doc, 'tasks', 'takes'):
        changed = True
    for item in doc.get('takes') or ():
        if isinstance(item, dict) and _rename_mapping_key(item, 'task', 'take'):
            changed = True
    if changed:
        report.epoch_plans_upgraded += 1
        report.record(f'[map_epochs] {path}: v1 → v2')
        if not dry_run:
            _write_yaml_atomic(path, doc)
    return changed


def _upgrade_take_json_dict(doc: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    changed = False
    out = dict(doc)
    if out.get('kind') == 'umi_scene_episode':
        out['kind'] = 'umi_take'
        changed = True
    if out.get('schema_version') == 9:
        out['schema_version'] = 10
        changed = True
    if 'scene_name' in out and 'task_name' not in out:
        out['task_name'] = out.pop('scene_name')
        changed = True
    inputs = out.get('inputs')
    if isinstance(inputs, dict):
        new_inputs = dict(inputs)
        for old_key, new_key in (
            ('episode_manifest_sha256', 'take_manifest_sha256'),
            ('task_configuration_sha256', 'take_configuration_sha256'),
            ('scene_manifest_sha256', 'task_manifest_sha256'),
        ):
            if old_key in new_inputs and new_key not in new_inputs:
                new_inputs[new_key] = new_inputs.pop(old_key)
                changed = True
        reuse = new_inputs.get('reuse_identity')
        if isinstance(reuse, dict):
            new_reuse = dict(reuse)
            if new_reuse.get('version') == 11:
                new_reuse['version'] = 12
                changed = True
            common = new_reuse.get('common')
            if isinstance(common, dict):
                new_common = dict(common)
                for old_key, new_key in (
                    ('episode_manifest_sha256', 'take_manifest_sha256'),
                    ('scene_manifest_sha256', 'task_manifest_sha256'),
                ):
                    if old_key in new_common and new_key not in new_common:
                        new_common[new_key] = new_common.pop(old_key)
                        changed = True
                new_reuse['common'] = new_common
            new_inputs['reuse_identity'] = new_reuse
        out['inputs'] = new_inputs
    return out, changed


def _migrate_symlinks(batch: Path, take_name: str, *, dry_run: bool, report: MigrationReport) -> bool:
    take_dir = batch / take_name
    if not take_dir.is_dir():
        return False
    changed = False
    for name in ('results', 'local_results', 'run.log'):
        link = take_dir / name
        if not link.is_symlink():
            continue
        target = os.readlink(link)
        new_target = _rewrite_tasks_path(target)
        if new_target != target:
            changed = True
            report.symlinks_rewritten += 1
            report.record(f'[symlink]    {link}: {target} → {new_target}')
            if not dry_run:
                tmp = link.with_name(f'.{name}.migrate_tmp')
                tmp.unlink(missing_ok=True)
                os.symlink(new_target, tmp)
                os.replace(tmp, link)
    return changed


def _migrate_take_dir(
    batch: Path,
    take_record_dir: Path,
    *,
    manifest_conversion: tuple[str, str] | None,
    current_manifest_sha: str | None,
    upgraded_take_digests: dict[str, tuple[str, str]],
    dry_run: bool,
    report: MigrationReport,
) -> bool:
    changed = False
    take_name = take_record_dir.name

    old_yaml = take_record_dir / 'episode.yaml'
    new_yaml = take_record_dir / 'take.yaml'
    if old_yaml.is_file():
        if new_yaml.exists():
            raise ValueError(f'同时存在 {old_yaml} 与 {new_yaml}')
        changed = True
        report.take_yamls_renamed += 1
        report.record(f'[take.yaml]  {old_yaml} → {new_yaml.name}')
        if not dry_run:
            old_yaml.rename(new_yaml)

    if _migrate_symlinks(batch, take_name, dry_run=dry_run, report=report):
        changed = True

    runs_dir = take_record_dir / 'runs'
    if runs_dir.is_dir():
        for run_dir in sorted(runs_dir.iterdir()):
            published = run_dir / 'published'
            if not published.is_dir():
                continue
            old_json = published / 'episode.json'
            new_json = published / 'take.json'
            source_json = old_json if old_json.is_file() else (new_json if new_json.is_file() else None)
            if source_json is None:
                continue
            doc = json.loads(source_json.read_text(encoding='utf-8'))
            old_digest = provenance.canonical_hash(doc)
            upgraded, json_changed = _upgrade_take_json_dict(doc)
            if source_json == old_json or json_changed:
                new_digest = provenance.canonical_hash(upgraded)
                canonical_new_json = _rewrite_tasks_path(str(new_json.resolve()))
                upgraded_take_digests[canonical_new_json] = (old_digest, new_digest)
                changed = True
                report.take_jsons_upgraded += 1
                report.record(f'[take.json]  {source_json} → {new_json.name} (v10)')
                if not dry_run:
                    write_json(new_json, upgraded)
                    if old_json.is_file():
                        old_json.unlink()

    state_path = take_record_dir / 'state.json'
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        state_changed = False
        if isinstance(state, dict):
            published_run = state.get('published_run')
            if isinstance(published_run, str):
                rewritten = _rewrite_tasks_path(published_run)
                if rewritten != published_run:
                    state['published_run'] = rewritten
                    state_changed = True
            attempt = state.get('attempt')
            if isinstance(attempt, dict):
                for key in ('run', 'preflight_report'):
                    if isinstance(attempt.get(key), str):
                        rewritten = _rewrite_tasks_path(attempt[key])
                        if rewritten != attempt[key]:
                            attempt[key] = rewritten
                            state_changed = True
                if 'session_sha256' in attempt:
                    old_sha = attempt.pop('session_sha256')
                    if manifest_conversion is not None and old_sha == manifest_conversion[0]:
                        attempt['batch_sha256'] = manifest_conversion[1]
                    else:
                        attempt['batch_sha256'] = old_sha
                        report.conflict(
                            f'[conflict]   {state_path}: session_sha256 与迁移前 manifest.yaml 不一致，保留原摘要'
                        )
                    state_changed = True
                elif manifest_conversion is not None and 'batch_sha256' in attempt:
                    if attempt['batch_sha256'] == manifest_conversion[0]:
                        attempt['batch_sha256'] = manifest_conversion[1]
                        state_changed = True
                    elif attempt['batch_sha256'] != manifest_conversion[1]:
                        report.conflict(
                            f'[conflict]   {state_path}: batch_sha256 与迁移前 manifest.yaml 不一致，保留原摘要'
                        )
                elif manifest_conversion is None and current_manifest_sha is not None and 'batch_sha256' in attempt:
                    if attempt['batch_sha256'] != current_manifest_sha:
                        report.conflict(
                            f'[conflict]   {state_path}: manifest.yaml 本次未转换但 batch_sha256 与当前文件不一致，保留原摘要'
                        )
                if 'task_configuration_sha256' in attempt:
                    attempt['take_configuration_sha256'] = attempt.pop('task_configuration_sha256')
                    state_changed = True
        if state_changed:
            changed = True
            report.states_upgraded += 1
            report.record(f'[state.json] {state_path}: updated hashes & paths')
            if not dry_run:
                write_json(state_path, state)

    return changed


def _migrate_summary(batch: Path, *, dry_run: bool, report: MigrationReport) -> bool:
    path = batch / '.pipeline' / 'summary.json'
    if not path.is_file():
        return False
    doc = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(doc, dict):
        return False
    changed = False
    if doc.get('kind') == 'umi_scene_batch_summary':
        doc['kind'] = 'umi_batch_summary'
        changed = True
    if doc.get('schema_version') == 1:
        doc['schema_version'] = 2
        changed = True
    if 'scene' in doc and 'task' not in doc:
        doc['task'] = doc.pop('scene')
        changed = True
    if 'tasks' in doc and 'takes' not in doc:
        doc['takes'] = doc.pop('tasks')
        changed = True
    for item in doc.get('takes') or ():
        if isinstance(item, dict) and isinstance(item.get('path'), str):
            new_path = _rewrite_tasks_path(item['path']).replace('/episode.yaml', '/take.yaml')
            if new_path != item['path']:
                item['path'] = new_path
                changed = True
    if changed:
        report.summaries_upgraded += 1
        report.record(f'[summary]    {path}: v1 → v2')
        if not dry_run:
            write_json(path, doc)
    return changed


def _migrate_batch(
    batch: Path,
    *,
    upgraded_take_digests: dict[str, tuple[str, str]],
    dry_run: bool,
    report: MigrationReport,
) -> None:
    report.batches_scanned += 1
    changed = False
    if _migrate_collection(batch, dry_run=dry_run, report=report):
        changed = True
    manifest_changed, manifest_conversion, current_manifest_sha = _migrate_batch_manifest(
        batch, dry_run=dry_run, report=report,
    )
    if manifest_changed:
        changed = True
    if _migrate_map_epochs(batch, dry_run=dry_run, report=report):
        changed = True

    old_tasks_dir = batch / '.pipeline' / 'tasks'
    new_takes_dir = batch / '.pipeline' / 'takes'
    active_takes_dir = new_takes_dir
    if old_tasks_dir.is_dir():
        if new_takes_dir.exists():
            raise ValueError(f'同时存在 {old_tasks_dir} 与 {new_takes_dir}，请先人工核对')
        changed = True
        report.pipeline_dirs_renamed += 1
        report.record(f'[dir]        {old_tasks_dir} → takes/')
        if not dry_run:
            old_tasks_dir.rename(new_takes_dir)
            active_takes_dir = new_takes_dir
        else:
            active_takes_dir = old_tasks_dir

    if active_takes_dir.is_dir():
        for take_record_dir in sorted(active_takes_dir.iterdir()):
            if take_record_dir.is_dir():
                if _migrate_take_dir(
                    batch,
                    take_record_dir,
                    manifest_conversion=manifest_conversion,
                    current_manifest_sha=current_manifest_sha,
                    upgraded_take_digests=upgraded_take_digests,
                    dry_run=dry_run,
                    report=report,
                ):
                    changed = True

    if _migrate_summary(batch, dry_run=dry_run, report=report):
        changed = True

    if changed:
        report.batches_changed += 1


def _canonical_take_manifest_key(manifest: str, new_manifest: str) -> str:
    for candidate in (Path(new_manifest), Path(manifest)):
        if candidate.is_file():
            resolved = _rewrite_tasks_path(str(candidate.resolve()))
            if resolved.endswith('/episode.json'):
                resolved = resolved[: -len('/episode.json')] + '/take.json'
            return resolved
    return str(Path(new_manifest))


def _migrate_dataset_export(
    meta_path: Path,
    *,
    upgraded_take_digests: dict[str, tuple[str, str]],
    dry_run: bool,
    report: MigrationReport,
) -> None:
    report.datasets_scanned += 1
    doc = json.loads(meta_path.read_text(encoding='utf-8'))
    if not isinstance(doc, dict):
        return
    changed = False
    for ep in doc.get('episodes') or ():
        if not isinstance(ep, dict):
            continue
        manifest = ep.get('manifest')
        if not isinstance(manifest, str):
            continue
        new_manifest = _rewrite_tasks_path(manifest)
        if new_manifest.endswith('/episode.json'):
            new_manifest = new_manifest[: -len('/episode.json')] + '/take.json'
        if new_manifest != manifest:
            ep['manifest'] = new_manifest
            changed = True
        canonical_key = _canonical_take_manifest_key(manifest, new_manifest)
        conversion = upgraded_take_digests.get(canonical_key)
        if conversion is not None:
            old_digest, new_digest = conversion
            current_ep_digest = ep.get('manifest_digest')
            if current_ep_digest == old_digest:
                if current_ep_digest != new_digest:
                    ep['manifest_digest'] = new_digest
                    changed = True
            elif current_ep_digest != new_digest:
                report.conflict(
                    f'[conflict]   {meta_path}: episode {ep.get("episode_index")} 的 manifest_digest '
                    '与转换前原结果不一致，保留原摘要（不激活旧视频缓存）'
                )
        else:
            target = Path(canonical_key)
            if target.is_file():
                try:
                    disk_digest = provenance.canonical_hash(json.loads(target.read_text(encoding='utf-8')))
                except (OSError, ValueError):
                    disk_digest = None
                if disk_digest is not None and ep.get('manifest_digest') != disk_digest:
                    report.conflict(
                        f'[conflict]   {meta_path}: episode {ep.get("episode_index")} 的 take.json '
                        '本次未转换但与已导出摘要不一致，保留原摘要（缓存保持失效）'
                    )
    if changed:
        report.datasets_upgraded += 1
        report.record(f'[dataset]    {meta_path}: updated episode manifests & digests')
        if not dry_run:
            write_json(meta_path, doc)


def migrate_data_root(data_root: Path, *, dry_run: bool = False) -> MigrationReport:
    root = data_root.expanduser().resolve()
    report = MigrationReport()
    upgraded_take_digests: dict[str, tuple[str, str]] = {}
    tasks_root = root / 'tasks'
    if tasks_root.is_dir():
        for task_dir in sorted(tasks_root.iterdir()):
            if not task_dir.is_dir() or task_dir.name.startswith('.'):
                continue
            for batch_dir in sorted(task_dir.iterdir()):
                if not batch_dir.is_dir() or batch_dir.name.startswith('.'):
                    continue
                if (batch_dir / 'collection.yaml').is_file() or (batch_dir / '.pipeline').is_dir():
                    _migrate_batch(
                        batch_dir,
                        upgraded_take_digests=upgraded_take_digests,
                        dry_run=dry_run,
                        report=report,
                    )
    datasets_root = root / 'datasets'
    if datasets_root.is_dir():
        for dataset_dir in sorted(datasets_root.iterdir()):
            meta_path = dataset_dir / 'meta' / 'umi_export.json'
            if meta_path.is_file():
                _migrate_dataset_export(
                    meta_path,
                    upgraded_take_digests=upgraded_take_digests,
                    dry_run=dry_run,
                    report=report,
                )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='将 UMI 数据目录从 v2 格式无损迁移到 v3 格式')
    parser.add_argument('--data-root', type=Path, default=None,
                        help='数据根目录（默认读取 config/operations/storage.yaml 的 data_root）')
    parser.add_argument('--dry-run', action='store_true', help='仅预览计划变更，不修改磁盘文件')
    parser.add_argument('--verbose', '-v', action='store_true', help='打印每条详细变更')
    args = parser.parse_args(argv)

    data_root = args.data_root or resolve_data_root()
    if not data_root.is_dir():
        print(f'错误：数据根目录不存在：{data_root}', file=sys.stderr)
        return 1

    report = migrate_data_root(data_root, dry_run=args.dry_run)
    mode = '[DRY-RUN 预览]' if args.dry_run else '[迁移完成]'
    print(f'{mode} 数据根目录：{data_root}')
    print(
        f'  批次：扫描 {report.batches_scanned} · 变更 {report.batches_changed} '
        f'(collection={report.collections_upgraded}, manifest={report.manifests_upgraded}, '
        f'map_epochs={report.epoch_plans_upgraded}, dirs={report.pipeline_dirs_renamed}, '
        f'take.yaml={report.take_yamls_renamed}, symlinks={report.symlinks_rewritten}, '
        f'take.json={report.take_jsons_upgraded}, state={report.states_upgraded}, '
        f'summary={report.summaries_upgraded})'
    )
    print(f'  数据集：扫描 {report.datasets_scanned} · 变更 {report.datasets_upgraded}')
    if report.conflicts:
        print(f'  冲突/保留原摘要：{len(report.conflicts)} 项')
        for item in report.conflicts:
            print(' ', item)
    if args.verbose:
        for line in report.actions:
            print(' ', line)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
