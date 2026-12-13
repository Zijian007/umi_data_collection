"""只读磁盘扫描：raw/ → tasks/ → datasets/ 三层目录是唯一事实来源，工作台不另存任务状态。

仪表盘只读清单文件（collection.yaml、.pipeline/summary.json、excluded_takes.json、
datasets/<任务>/meta/umi_export.json），不解码视频、不调用 ffprobe。
- 单个文件按 (mtime, 大小) 缓存解析结果；
- 整个任务的汇总按“相关文件签名”缓存：签名不变且未超过 TASK_CACHE_TTL_S 时直接复用，
  作业结束时整体失效（覆盖求解中途取消等不改写 summary.json 的情况）。
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from insv_organizer.recordings.scanner import discover_invs
from umi.config import operational_settings
from umi.export.episode import discover_results_detailed
from umi.store.exclusions import read_excluded_takes
from umi.viewer.recordings import recording_key

SUCCESS_STATUSES = frozenset({'ok', 'skipped'})
LOCAL_STATUSES = frozenset({'local_ok', 'local_skipped'})
PENDING_STATUSES = frozenset({'pending', 'planned', 'excluded'})
ARM_LABELS = {('right',): '右手', ('left',): '左手', ('left', 'right'): '双手'}
COUNT_KEYS = ('total', 'succeeded', 'local', 'failed', 'pending', 'excluded', 'attention')
TASK_CACHE_TTL_S = 120.0


@dataclass(frozen=True)
class DataRoots:
    data: Path
    raw: Path
    tasks: Path
    datasets: Path

    @classmethod
    def from_data_root(cls, data_root: Path) -> DataRoots:
        root = data_root.expanduser().resolve()
        return cls(root, root / 'raw', root / 'tasks', root / 'datasets')


def validate_name(value: str, label: str) -> str:
    """任务/批次/take 名称只能是单级目录名：阻止路径穿越，也不能以 - 开头被命令行当成选项。"""
    if (not isinstance(value, str) or not value or value != value.strip() or value[0] in '.-'
            or '/' in value or '\\' in value or '\x00' in value):
        raise ValueError(f'非法{label}名称：{value!r}')
    return value


def is_valid_name(value: str) -> bool:
    try:
        validate_name(value, '')
    except ValueError:
        return False
    return True


def _iso(timestamp: float | None) -> str | None:
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec='seconds') if timestamp else None


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _stat_key(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def _finite(value: Any) -> Any:
    """summary.json 由 json.dump 写出，可能含 NaN/Infinity；响应 JSON 不允许，统一转为 None。"""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class _FileCache:
    """按 (路径, mtime_ns, 大小) 记忆解析结果；文件改动后自动失效。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], tuple[tuple[int, int], Any]] = {}

    def get(self, kind: str, path: Path, parse) -> Any:
        try:
            stat = path.stat()
        except OSError:
            return None
        identity = (stat.st_mtime_ns, stat.st_size)
        key = (kind, str(path))
        with self._lock:
            cached = self._entries.get(key)
        if cached is not None and cached[0] == identity:
            return cached[1]
        try:
            value = parse(path)
        except (OSError, ValueError, YAMLError):
            value = None
        with self._lock:
            self._entries[key] = (identity, value)
        return value


def _read_yaml(path: Path) -> Any:
    return YAML(typ='safe').load(path.read_text(encoding='utf-8'))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _capture(document: Any) -> dict[str, Any]:
    if not isinstance(document, dict):
        return {}
    capture = document.get('capture') if 'schema_version' in document else document
    return capture if isinstance(capture, dict) else {}


def _quality(row: dict[str, Any]) -> dict[str, Any]:
    arms = ((row.get('quality') or {}).get('arms')) or {}
    result: dict[str, Any] = {}
    for arm, metrics in sorted(arms.items()):
        if not isinstance(metrics, dict):
            continue
        result[arm] = {
            'gap_s': _finite(metrics.get('longest_position_support_gap_s')),
            'poster_rms_px': _finite(metrics.get('poster_rms_px')),
            'poster_status': metrics.get('poster_status'),
            'tag_distance_passed': metrics.get('tag_distance_passed'),
            'tag_valid_fraction': _finite(metrics.get('tag_distance_valid_fraction')),
            'tag_longest_missing_frames': metrics.get('tag_distance_longest_missing_frames'),
            'gripper_span': _finite(metrics.get('gripper_closure_span')),
            'gripper_crossing_gaps': list(metrics.get('gripper_crossing_gaps') or ()),
        }
    return result


def _export_param_diffs(meta: dict[str, Any]) -> list[dict[str, Any]]:
    preset = operational_settings.values('export')
    retiming = meta.get('retiming') if isinstance(meta.get('retiming'), dict) else {}
    schema_v = meta.get('schema_version')
    has_v2_fields = isinstance(schema_v, int) and schema_v >= 2
    checks = (
        ('fps', '采样帧率', meta.get('fps'), preset['fps'], 'fps'),
        ('action_shift_frames', '动作前移', meta.get('action_shift_frames'), preset['action_shift_frames'], '帧'),
        ('gripper_action_close_threshold', '夹爪阈值', meta.get('gripper_action_close_threshold'),
         preset['gripper_action_close_threshold'], ''),
        ('image_size_px', '图像尺寸', meta.get('image_size_px'), preset['image_size_px'], 'px'),
        ('max_linear_speed_m_s', '线速度上限', retiming.get('max_linear_speed_m_s'),
         preset['max_linear_speed_m_s'], 'm/s'),
        ('max_angular_speed_deg_s', '角速度上限', retiming.get('max_angular_speed_deg_s'),
         preset['max_angular_speed_deg_s'], 'deg/s'),
    )
    diffs: list[dict[str, Any]] = []
    for key, label, actual, expected, unit in checks:
        if key in ('action_shift_frames', 'gripper_action_close_threshold') and key not in meta and not has_v2_fields:
            actual_val = None
        else:
            actual_val = actual
        if isinstance(expected, float) and isinstance(actual_val, (int, float)):
            same = abs(float(actual_val) - float(expected)) <= 1e-9
        else:
            same = actual_val == expected
        if not same:
            diffs.append({
                'key': key,
                'label': label,
                'exported': actual_val,
                'preset': expected,
                'unit': unit,
            })
    return diffs


def _category(status: str, excluded: bool) -> str:
    if excluded:
        return 'excluded'
    if status in SUCCESS_STATUSES:
        return 'succeeded'
    if status in LOCAL_STATUSES:
        return 'local'
    if status in PENDING_STATUSES:
        return 'pending'
    return 'failed'


class WorkspaceScanner:
    def __init__(self, roots: DataRoots) -> None:
        self.roots = roots
        self._files = _FileCache()
        self._lock = threading.Lock()
        self._tasks: dict[tuple[str, bool], tuple[tuple, int, float, dict[str, Any]]] = {}
        self._generation = 0

    def invalidate(self) -> None:
        """作业结束后调用：下一次请求重新汇总所有任务。"""
        with self._lock:
            self._generation += 1

    # ------------------------------------------------------------------ 发现
    def task_ids(self) -> list[str]:
        names: set[str] = set()
        for root in (self.roots.raw, self.roots.tasks, self.roots.datasets):
            try:
                with os.scandir(root) as entries:
                    names.update(entry.name for entry in entries if entry.is_dir() and is_valid_name(entry.name))
            except OSError:
                continue
        return sorted(names)

    def _batch_dirs(self, task_id: str) -> list[Path]:
        try:
            with os.scandir(self.roots.tasks / task_id) as entries:
                children = sorted(Path(entry.path) for entry in entries if entry.is_dir() and is_valid_name(entry.name))
        except OSError:
            return []
        return [child for child in children if (child / 'collection.yaml').is_file()]

    @staticmethod
    def _raw_dir_signature(raw_dir: Path) -> tuple:
        if not raw_dir.is_dir():
            return ()
        entries: list[tuple[str, tuple[int, int, int] | None, tuple[str, ...]]] = []
        try:
            for current, dirnames, filenames in os.walk(raw_dir):
                dirnames[:] = sorted(name for name in dirnames if not name.startswith('.'))
                current_path = Path(current)
                rel = '' if current_path == raw_dir else current_path.relative_to(raw_dir).as_posix()
                insvs = tuple(sorted(name for name in filenames if not name.startswith('.') and name.lower().endswith('.insv')))
                entries.append((rel, _stat_key(current_path), insvs))
        except OSError:
            return ()
        return tuple(entries)

    def _signature(self, task_id: str, batch_dirs: list[Path]) -> tuple:
        return (
            self._raw_dir_signature(self.roots.raw / task_id),
            _stat_key(self.roots.tasks / task_id),
            _stat_key(self.roots.datasets / task_id / 'meta' / 'umi_export.json'),
            _stat_key(operational_settings.DIRECTORY / 'export.yaml'),
            tuple((path.name, _stat_key(path / 'collection.yaml'), _stat_key(path / '.pipeline' / 'summary.json'),
                   _stat_key(path / 'excluded_takes.json')) for path in batch_dirs),
        )

    # ------------------------------------------------------------------ raw/
    def _raw_summary(self, task_id: str, archived_names: set[str]) -> dict[str, Any]:
        raw_dir = self.roots.raw / task_id
        if not raw_dir.is_dir():
            return {'exists': False, 'path': str(raw_dir), 'files': 0, 'unarchived': 0, 'modified_at': None}
        try:
            files = [
                path.name
                for path in discover_invs(raw_dir, recursive=True, extensions=['.insv'], ignore_hidden=True)
            ]
        except OSError:
            return {'exists': False, 'path': str(raw_dir), 'files': 0, 'unarchived': 0, 'modified_at': None}
        unarchived = sum(1 for name in files if name not in archived_names)
        return {'exists': True, 'path': str(raw_dir), 'files': len(files), 'unarchived': unarchived,
                'modified_at': _iso(_mtime(raw_dir))}

    # ------------------------------------------------------------------ tasks/
    def _batch(self, batch_dir: Path) -> tuple[dict[str, Any], set[str], str | None]:
        capture = _capture(self._files.get('yaml', batch_dir / 'collection.yaml', _read_yaml))
        summary = self._files.get('json', batch_dir / '.pipeline' / 'summary.json', _read_json)
        summary = summary if isinstance(summary, dict) else {}
        exclusion_error: str | None = None
        try:
            exclusions = read_excluded_takes(batch_dir)
        except ValueError as error:
            exclusions = {}
            exclusion_error = f'{batch_dir.name}/excluded_takes.json 无效：{error}'
        suspicious = {item.get('name'): list(item.get('reasons') or ())
                      for item in summary.get('suspicious_takes') or () if isinstance(item, dict)}
        archived_names: set[str] = set()
        for section in ('mapping', 'takes'):
            for item in (capture.get(section) or {}).values():
                for recording in ((item or {}).get('recordings') or {}).values():
                    if isinstance(recording, dict) and isinstance(recording.get('path'), str):
                        archived_names.add(Path(recording['path']).name)
        rows = {row.get('name'): row for row in summary.get('takes') or () if isinstance(row, dict)}
        names = sorted(name for name in set(rows) | set((capture.get('takes') or {}).keys()) if isinstance(name, str))
        takes = []
        for name in names:
            row = rows.get(name) or {}
            status = str(row.get('status') or 'pending')
            exclusion = exclusions.get(name)
            excluded = exclusion is not None
            if status == 'excluded' and not excluded:
                status = 'pending'  # 已恢复但尚未重新求解
            take_dir = batch_dir / name
            results = take_dir / 'results'
            published = (results / 'take.json').is_file()
            category = _category(status, excluded)
            quality = _quality(row)
            reasons = suspicious.get(name, [])
            takes.append({
                'name': name,
                'status': status,
                'category': category,
                'reason': row.get('reason') or '',
                'backend': row.get('backend'),
                'duration_s': _finite(row.get('duration_s')),
                'excluded': excluded,
                'excluded_reason': (exclusion or {}).get('reason', ''),
                'suspicious': reasons,
                'attention': bool(reasons) or category == 'failed' or any(
                    metrics.get('tag_distance_passed') is False or bool(metrics.get('gripper_crossing_gaps'))
                    for metrics in quality.values()),
                'quality': quality,
                'recording_id': recording_key(results) if published else None,
                'has_log': (take_dir / 'run.log').is_file(),
            })
        last_run = summary.get('last_run') or {}
        return {
            'id': batch_dir.name,
            'path': str(batch_dir),
            'kit': capture.get('kit') or summary.get('kit'),
            'arms': sorted(item for item in capture.get('arms') or () if item in ('left', 'right')),
            'instruction': capture.get('instruction') or '',
            'solved_at': last_run.get('generated_at'),
            'takes': takes,
        }, archived_names, exclusion_error

    # ------------------------------------------------------------------ datasets/
    def _dataset(self, task_id: str, batches: list[dict[str, Any]], *,
                 exclusion_errors: tuple[str, ...] = ()) -> dict[str, Any]:
        output = self.roots.datasets / task_id
        meta_path = output / 'meta' / 'umi_export.json'
        meta = self._files.get('json', meta_path, _read_json)
        base: dict[str, Any] = {'path': str(output), 'episodes': 0, 'exportable': 0, 'to_add': 0, 'to_remove': 0,
                                'exported_at': None, 'arms': [], 'fps': None, 'error': None,
                                'params_match': True, 'param_diffs': []}
        if isinstance(meta, dict):
            diffs = _export_param_diffs(meta)
            base.update(episodes=len(meta.get('episodes') or ()), exported_at=_iso(_mtime(meta_path)),
                        arms=list(meta.get('arms') or ()), fps=meta.get('fps'),
                        params_match=not diffs, param_diffs=diffs)
        if exclusion_errors:
            return {**base, 'state': 'error', 'error': '；'.join(exclusion_errors)}
        if not batches:
            return {**base, 'state': 'orphan' if isinstance(meta, dict) else 'empty'}
        local_takes = {(batch['id'], take['name']) for batch in batches for take in batch['takes']
                       if take['category'] == 'local'}
        published = sum(1 for batch in batches for take in batch['takes']
                        if take['recording_id'] and take['category'] == 'succeeded')
        current: set[str] = set()
        try:
            sources, _, _ = discover_results_detailed([self.roots.tasks / task_id])
        except (OSError, ValueError) as error:
            if published:  # 有已发布结果却无法枚举，说明发布目录异常，不能给出差异
                return {**base, 'state': 'error', 'error': str(error)}
            sources = []
        for publication, paths in sources:
            take_dir = publication.parent if publication.name == 'results' else publication
            if (take_dir.parent.name, take_dir.name) not in local_takes:
                current.add(str(paths.manifest))
        base['exportable'] = len(current)
        if not isinstance(meta, dict):
            return {**base, 'state': 'not_exported' if current else 'empty', 'to_add': len(current)}
        exported = {str(record.get('manifest')) for record in meta.get('episodes') or () if isinstance(record, dict)}
        if not current:
            return {**base, 'state': 'no_exportable', 'to_add': 0, 'to_remove': len(exported)}
        to_add, to_remove = len(current - exported), len(exported - current)
        return {**base, 'state': 'up_to_date' if not to_add and not to_remove else 'stale',
                'to_add': to_add, 'to_remove': to_remove}

    # ------------------------------------------------------------------ 汇总
    def task(self, task_id: str, *, include_takes: bool, refresh: bool = False) -> dict[str, Any]:
        validate_name(task_id, '任务')
        batch_dirs = self._batch_dirs(task_id)
        signature = self._signature(task_id, batch_dirs)
        key = (task_id, include_takes)
        with self._lock:
            generation = self._generation
            cached = None if refresh else self._tasks.get(key)
        if (cached is not None and cached[0] == signature and cached[1] == generation
                and time.monotonic() - cached[2] < TASK_CACHE_TTL_S):
            return cached[3]
        result = self._compute_task(task_id, batch_dirs, include_takes=include_takes)
        with self._lock:
            self._tasks[key] = (signature, generation, time.monotonic(), result)
        return result

    def _compute_task(self, task_id: str, batch_dirs: list[Path], *, include_takes: bool) -> dict[str, Any]:
        batches = []
        archived_names: set[str] = set()
        exclusion_errors: list[str] = []
        for path in batch_dirs:
            batch, names, exclusion_error = self._batch(path)
            batches.append(batch)
            archived_names |= names
            if exclusion_error:
                exclusion_errors.append(exclusion_error)
        raw = self._raw_summary(task_id, archived_names)
        counts = dict.fromkeys(COUNT_KEYS, 0)
        for batch in batches:
            for take in batch['takes']:
                counts['total'] += 1
                counts[take['category']] += 1
                counts['attention'] += int(take['attention'] and not take['excluded'])
        dataset = self._dataset(task_id, batches, exclusion_errors=tuple(exclusion_errors))
        arm_sets = {tuple(batch['arms']) for batch in batches if batch['arms']}
        arms = next(iter(arm_sets)) if len(arm_sets) == 1 else ()
        instruction = next((batch['instruction'] for batch in reversed(batches) if batch['instruction']), '')
        activity = [value for value in (_mtime(self.roots.tasks / task_id), _mtime(self.roots.raw / task_id),
                                        _mtime(self.roots.datasets / task_id)) if value]
        result: dict[str, Any] = {
            'id': task_id,
            'arms': list(arms),
            'arm_label': ARM_LABELS.get(arms, '混合' if len(arm_sets) > 1 else '—'),
            'kits': sorted({batch['kit'] for batch in batches if batch['kit']}),
            'instruction': instruction,
            'batch_count': len(batches),
            'raw': raw,
            'takes': counts,
            'dataset': dataset,
            'next_step': self._next_step(raw, counts, dataset),
            'last_activity': _iso(max(activity)) if activity else None,
        }
        if include_takes:
            result['batches'] = batches
            result['openpi_snippet'] = self._openpi_snippet(dataset, arms)
        return result

    @staticmethod
    def _next_step(raw: dict[str, Any], counts: dict[str, int], dataset: dict[str, Any]) -> str:
        if raw['unarchived']:
            return 'organize'
        if dataset['state'] == 'error':
            return 'error'
        if counts['pending'] or counts['failed']:
            return 'solve'
        if dataset['state'] in ('not_exported', 'stale'):
            return 'export'
        if dataset['state'] == 'no_exportable':
            return 'no_exportable'
        if dataset['state'] == 'orphan':
            return 'orphan'
        if counts['total']:
            return 'done'
        return 'empty'

    @staticmethod
    def _openpi_snippet(dataset: dict[str, Any], arms: tuple[str, ...]) -> str:
        if dataset['state'] not in ('up_to_date', 'stale'):
            return ''
        cameras = ', '.join(f'hand_{arm}_color' for arm in (dataset.get('arms') or arms))
        return f'data:\n  sources:\n    - {dataset["path"]}\n  cameras: [{cameras}]\n'

    def overview(self, *, refresh: bool = False) -> dict[str, Any]:
        if refresh:
            self.invalidate()
        tasks = [self.task(task_id, include_takes=False, refresh=refresh) for task_id in self.task_ids()]
        tasks.sort(key=lambda item: item['last_activity'] or '', reverse=True)
        active_tasks = [item for item in tasks if item['next_step'] not in ('orphan', 'empty')]
        other_tasks = len(tasks) - len(active_tasks)
        totals = {key: sum(item['takes'][key] for item in active_tasks) for key in COUNT_KEYS}
        totals['tasks'] = len(active_tasks)
        totals['other_tasks'] = other_tasks
        totals['raw_unarchived'] = sum(item['raw']['unarchived'] for item in active_tasks)
        totals['episodes'] = sum(item['dataset']['episodes'] for item in active_tasks)
        totals['stale_datasets'] = sum(item['dataset']['state'] in ('stale', 'not_exported') for item in active_tasks)
        return {
            'roots': {key: str(getattr(self.roots, key)) for key in ('data', 'raw', 'tasks', 'datasets')},
            'totals': totals,
            'tasks': tasks,
        }

    def take_log(self, task_id: str, batch_id: str, take_id: str, *, limit_bytes: int = 256 * 1024) -> dict[str, Any]:
        path = self.roots.tasks / validate_name(task_id, '任务') / validate_name(batch_id, '批次') / validate_name(
            take_id, 'take') / 'run.log'
        if not path.is_file():
            raise FileNotFoundError(f'没有运行日志：{path}')
        size = path.stat().st_size
        with path.open('rb') as stream:
            if size > limit_bytes:
                stream.seek(size - limit_bytes)
            content = stream.read().decode('utf-8', errors='replace')
        return {'path': str(path), 'size': size, 'truncated': size > limit_bytes, 'content': content}

    def batch_dir(self, task_id: str, batch_id: str) -> Path:
        path = self.roots.tasks / validate_name(task_id, '任务') / validate_name(batch_id, '批次')
        if not (path / 'collection.yaml').is_file():
            raise FileNotFoundError(f'批次不存在：{path}')
        return path
