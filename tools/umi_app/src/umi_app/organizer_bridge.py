"""归档预览桥接：复用 insv_organizer 的扫描、分批与校验逻辑，只读生成结构化计划，不写任何归档文件。

真正提交仍由作业队列调用 ./umi-organize.sh <任务> -y 完成，保证网页与命令行结果一致。
"""

from __future__ import annotations

import tempfile
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from insv_organizer.configuration.app import DEFAULT_CONFIG, REPO_ROOT, load_config
from insv_organizer.configuration.kit import (
    ARM_MODES,
    arm_label_zh,
    discover_kits_for_arm,
    discover_kits_for_serials,
    load_kits,
)
from insv_organizer.recordings.scanner import inbox_snapshot
from insv_organizer.recordings.store import RecordingStore
from insv_organizer.workflow.history import inspect_task_history
from insv_organizer.workflow.inbox import scan_inbox
from insv_organizer.workflow.pairing import batch_pairing, pairing_limits
from insv_organizer.workflow.planning import PlannedTask, plan_entry_signatures, prepare_task_plan
from umi_app.scanner import DataRoots, validate_name

KITS_ROOT = REPO_ROOT / 'hardware' / 'kits'
ORGANIZE_SCRIPT = REPO_ROOT / 'umi-organize.sh'


def yaml_defaults(config_path: Path) -> dict[str, Any]:
    try:
        document = YAML(typ='safe').load(config_path.read_text(encoding='utf-8'))
    except (OSError, YAMLError):
        return {}
    if not isinstance(document, dict):
        return {}
    task = document.get('task') if isinstance(document.get('task'), dict) else {}
    run = document.get('run') if isinstance(document.get('run'), dict) else {}
    return {'task_id': task.get('id'), 'arm': task.get('arm'), 'instruction': task.get('instruction'),
            'mode': run.get('mode', 'auto')}


def arm_options(kits_root: Path = KITS_ROOT) -> list[dict[str, Any]]:
    options = []
    for mode, arms in ARM_MODES.items():
        try:
            kits = [path.parent.name for path in discover_kits_for_arm(kits_root, mode)]
        except (OSError, ValueError):
            kits = []
        options.append({'value': mode, 'label': arm_label_zh(arms), 'kits': kits})
    return options


def organize_defaults(roots: DataRoots, task_id: str, *, config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    validate_name(task_id, '任务')
    history = inspect_task_history(roots.data, task_id)
    configured = yaml_defaults(config_path)
    inherited_arm = None
    if history.arms is not None:
        inherited_arm = next((mode for mode, arms in ARM_MODES.items() if arms == history.arms), None)
    same_as_yaml = configured.get('task_id') == task_id
    raw_dir = roots.raw / task_id
    return {
        'task_id': task_id,
        'raw_path': str(raw_dir),
        'raw_exists': raw_dir.is_dir(),
        'existing': history.has_batches,
        'history': {
            'arm': inherited_arm,
            'arm_label': arm_label_zh(history.arms) if history.arms else None,
            'mixed_arms': len(history.arms_by_batch) > 1,
            'instruction': history.latest_instruction,
            'latest_batch': history.latest_batch,
        },
        'suggested': {
            'arm': inherited_arm or (configured.get('arm') if same_as_yaml else None),
            'instruction': history.latest_instruction or (configured.get('instruction') if same_as_yaml else ''),
        },
        'run_mode': configured.get('mode', 'auto'),
        'config_path': str(config_path),
        'arm_options': arm_options(),
    }


def organize_command(
    task_id: str,
    *,
    arm: str | None,
    instruction: str | None,
    expected_plan: Path | None = None,
) -> list[str]:
    """选项值用 --name=value 形式，指令以 - 开头时也不会被 argparse 当成选项。"""
    command = [str(ORGANIZE_SCRIPT), task_id, '-y']
    if arm:
        command.append(f'--arm={arm}')
    if instruction:
        command.append(f'--instruction={instruction}')
    if expected_plan is not None:
        command.append(f'--expected-plan={expected_plan}')
    return command


def _overrides(task_id: str, arm: str | None, instruction: str | None) -> dict[str, Any]:
    task: dict[str, Any] = {'id': task_id}
    if arm:
        if arm not in ARM_MODES:
            raise ValueError(f'手别无效：{arm!r}，可选 left / right / dual')
        task['arm'] = arm
    if instruction:
        task['instruction'] = instruction.strip()
    return {'task': task}


def _describe_batch(planned: PlannedTask, group_kit, key: tuple[str, str], plan: dict[str, Any]) -> dict[str, Any]:
    _, batch_id = key
    kit_arms = set(group_kit.serial_to_arm.values()) if group_kit is not None else set()
    events: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in plan['entries']:
        event_key = ('map', entry['mapping_epoch']) if entry['role'] == 'mapping' else ('take', entry['take'])
        events.setdefault(event_key, []).append(entry)
    items = []
    single_arm = []
    for (kind, label), members in sorted(events.items(), key=lambda item: (
            min(entry['aligned_at'] or 0 for entry in item[1]), item[0][0] != 'map')):
        arms = sorted(entry.get('arm') or '' for entry in members)
        if kind == 'take' and len(kit_arms) == 2 and set(arms) != {'left', 'right'}:
            single_arm.append(label)
        items.append({
            'kind': kind,
            'label': label,
            'members': [{'arm': entry.get('arm'), 'file': Path(entry['source']).name,
                         'duration_s': entry.get('duration_seconds'), 'serial': entry.get('serial'),
                         'captured_at': entry.get('captured_at')}
                        for entry in sorted(members, key=lambda entry: entry.get('arm') or '')],
        })
    pairing_problem = None
    if plan['errors']:
        pairing = batch_pairing(planned.store, key[0], batch_id, **pairing_limits(planned.document))
        pairing_problem = pairing.problem
    decision = (plan.get('batches') or {}).get(f'{key[0]}/{batch_id}') or {}
    return {
        'batch_id': batch_id,
        'kit': group_kit.name if group_kit is not None else decision.get('kit'),
        'path': decision.get('path'),
        'ready': plan['ready'],
        'items': items,
        'take_count': sum(1 for item in items if item['kind'] == 'take'),
        'single_arm_takes': single_arm,
        'errors': [{'name': item['name'], 'errors': item['errors']} for item in plan['errors']],
        'pairing_problem': pairing_problem,
        'clock_offset_s': (plan.get('clock_offsets') or {}).get(f'{key[0]}/{batch_id}'),
    }


def _build_preview_bundle(
    roots: DataRoots,
    task_id: str,
    *,
    arm: str | None = None,
    instruction: str | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    config_path: Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_name(task_id, '任务')
    loaded = load_config(config_path, overrides=_overrides(task_id, arm, instruction))
    if loaded.output_root.resolve() != roots.data:
        raise ValueError(f'organize.yaml 的数据根目录 {loaded.output_root} 与工作台数据根目录 {roots.data} 不一致')
    if loaded.run['mode'] != 'auto':
        raise ValueError(f'{config_path} 的 run.mode 为 {loaded.run["mode"]}；工作台归档需要 auto 模式，请改回 auto 后重试')
    kits = load_kits(loaded.kit_yamls)
    with tempfile.TemporaryDirectory(prefix='umi-app-preview-') as temporary:
        store = RecordingStore(Path(temporary) / 'index.sqlite')
        scan = scan_inbox(store, loaded.resolved_document(), kits, progress=progress)
        planned = prepare_task_plan(loaded, store, scan)
        batches = [_describe_batch(planned, group_kit, key, plan)
                   for group_kit, key, _, plan in planned.planned_batches]
        entry_signatures = plan_entry_signatures(planned)
    other_kit = scan.get('skipped_other_kit') or {}
    suggestions = discover_kits_for_serials(loaded.kits_root, other_kit.keys())
    entries = sum(len(batch['items']) for batch in batches)
    errors = sum(len(batch['errors']) for batch in batches)
    explicit_arm = arm if 'arm' not in loaded.inherited_fields else None
    explicit_instruction = instruction.strip() if instruction and 'instruction' not in loaded.inherited_fields else None
    raw_snapshot = scan.get('inbox_snapshot')
    if raw_snapshot is None:
        raw_snapshot = inbox_snapshot(loaded.inbox)
    result = {
        'task': {
            'id': task_id,
            'arm': loaded.arm,
            'arm_label': arm_label_zh(ARM_MODES[loaded.arm]) if loaded.arm else None,
            'instruction': loaded.document['task'].get('instruction'),
            'inherited_from_batch': loaded.inherited_from_batch,
            'inherited_fields': list(loaded.inherited_fields),
            'kits': list(kits.names),
            'inbox': str(loaded.inbox),
        },
        'scan': {
            'discovered': scan.get('discovered', 0),
            'indexed': scan.get('indexed', 0),
            'archived': scan.get('archived', 0),
            'duplicates': len(scan.get('duplicates') or ()),
            'errors': [str(item) for item in scan.get('errors') or ()],
        },
        'warnings': {
            'invalid_format': [{'name': item.get('name'), 'serial': item.get('camera_serial'),
                                'reason': item.get('reason')} for item in scan.get('invalid_format') or ()],
            'other_kit': [{'serial': serial, 'count': count, 'suggested_kits': suggestions.get(serial) or []}
                          for serial, count in sorted(other_kit.items())],
        },
        'batches': batches,
        'can_commit': bool(batches) and errors == 0 and entries > 0,
        'blocked_reason': (f'有 {errors} 段视频无法自动整理，未允许提交（可改用 run.mode: web 手动处理）' if errors
                           else None if batches else '没有待归档的新原片'),
        'commit': {'arm': explicit_arm, 'instruction': explicit_instruction,
                   'command': organize_command(task_id, arm=explicit_arm, instruction=explicit_instruction)},
    }
    binding = {
        'task': task_id,
        'arm': explicit_arm,
        'instruction': explicit_instruction,
        'inbox': str(loaded.inbox),
        'raw_snapshot': raw_snapshot,
        'entries': entry_signatures,
    }
    return result, binding


def build_preview(
    roots: DataRoots,
    task_id: str,
    *,
    arm: str | None = None,
    instruction: str | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    config_path: Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    result, _ = _build_preview_bundle(
        roots, task_id, arm=arm, instruction=instruction, progress=progress, config_path=config_path,
    )
    return result


class PreviewManager:
    """后台线程生成归档预览，前端轮询进度；同一时刻只扫描一个任务（共享哈希缓存）。"""

    MAX_FINISHED_PREVIEWS = 16

    def __init__(self, roots: DataRoots, *, is_organize_running: Callable[[], bool],
                 config_path: Path = DEFAULT_CONFIG) -> None:
        self.roots = roots
        self.config_path = config_path
        self._is_organize_running = is_organize_running
        self._lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._previews: dict[str, dict[str, Any]] = {}
        self._bindings: dict[str, dict[str, Any]] = {}

    def start(self, task_id: str, *, arm: str | None, instruction: str | None) -> dict[str, Any]:
        validate_name(task_id, '任务')
        if self._is_organize_running():
            raise ValueError('已有归档作业正在运行，请等待完成后再预览')
        preview_id = uuid.uuid4().hex[:12]
        state = {'id': preview_id, 'task_id': task_id, 'status': 'running',
                 'progress': {'done': 0, 'total': 0, 'message': '正在读取配置…'}, 'result': None, 'error': None}
        with self._lock:
            running = {key: value for key, value in self._previews.items() if value['status'] == 'running'}
            finished = [(key, value) for key, value in self._previews.items() if value['status'] != 'running']
            kept_finished = dict(finished[-self.MAX_FINISHED_PREVIEWS:])
            self._previews = {**running, **kept_finished, preview_id: state}
            self._bindings = {key: self._bindings[key] for key in self._previews if key in self._bindings}

        def progress(done: int, total: int, message: str) -> None:
            state['progress'] = {'done': done, 'total': total, 'message': message}

        def run() -> None:
            try:
                with self._scan_lock:
                    result, binding = _build_preview_bundle(
                        self.roots, task_id, arm=arm, instruction=instruction,
                        progress=progress, config_path=self.config_path,
                    )
                with self._lock:
                    self._bindings[preview_id] = binding
                    state['result'] = {**result, 'preview_id': preview_id}
                    state['status'] = 'done'
            except Exception as error:
                with self._lock:
                    state['error'] = str(error) or error.__class__.__name__
                    state['status'] = 'failed'

        threading.Thread(target=run, name=f'preview-{task_id}', daemon=True).start()
        return self.get(preview_id)

    def get(self, preview_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._previews.get(preview_id)
        if state is None:
            raise KeyError(preview_id)
        return dict(state)

    def get_binding(self, preview_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._previews.get(preview_id)
            binding = self._bindings.get(preview_id)
        if state is None:
            raise ValueError('扫描预览已过期，请点击「重新扫描」')
        if state['status'] != 'done' or binding is None:
            raise ValueError('当前扫描预览尚未完成或已失败，请重新扫描预览')
        return dict(binding)
