"""场景批次的登记、调度与汇总。"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from threading import Lock

from umi.core.arms import arm_label
from umi.infra.cache import recompute_when_forced
from umi.infra.execution import daemon_map
from umi.infra.terminal import Console, display_path, format_duration, style, use_color
from umi.solve import summary as batch_summary
from umi.solve.collection import batch as batches
from umi.solve.collection.batch import batch_task_directories, read_batch
from umi.solve.collection.task import read_episode
from umi.solve.collection.resolve import SolveOverrides
from umi.solve.errors import ITEM_FAILURES
from umi.devices import camera_selection
from umi.solve.maps import binding, epochs
from umi.solve.take.run import backend_preview, preflight_recordings, run_episode as execute_episode
from umi.store import layout, retention, runs
from umi.store.exclusions import read_excluded_takes
from umi.solve.models import Take, TakeRunResult, SolveExecutionOptions

console = Console('求解')
_STATUS_LABELS = {'ok': '成功', 'skipped': '复用', 'local_ok': '局部成功', 'local_skipped': '局部复用', 'planned': '预览', 'excluded': '已排除'}
_STATUS_COLORS = {'ok': '32', 'skipped': '36', 'local_ok': '33', 'local_skipped': '33', 'planned': '36', 'excluded': '90'}
_SUCCESS_STATUSES = _STATUS_LABELS.keys() - {'planned', 'excluded'}


def _resolve_options(
    options: SolveExecutionOptions | None,
    *,
    jobs: int = 1,
    force: bool = False,
    cores: str = '',
    dry_run: bool = False,
    verbose: bool = False,
    check_recordings: bool = True,
    map_version: str | None = None,
    map_epoch: str | None = None,
    intrinsics_source: str | None = None,
    overrides: SolveOverrides | None = None,
) -> SolveExecutionOptions:
    if options is not None:
        return options
    return SolveExecutionOptions(
        jobs=jobs,
        force=force,
        cores=cores,
        dry_run=dry_run,
        verbose=verbose,
        check_recordings=check_recordings,
        map_version=map_version,
        map_epoch=map_epoch,
        intrinsics_source=intrinsics_source,
        overrides=overrides,
    )


@recompute_when_forced
def run_episode(path: Path, *, options: SolveExecutionOptions | None = None,
                force=False, cores='', dry_run=False, check_recordings=True, verbose: bool = False,
                map_version: str | None = None, overrides: SolveOverrides | None = None,
                parallel_arms: bool = True, batch_map: binding.BatchMap | None = None,
                map_epoch: str | None = None) -> TakeRunResult:
    """Resolve a task, reuse its published result or execute a new run."""
    opts = _resolve_options(options, force=force, cores=cores, dry_run=dry_run, verbose=verbose,
                            check_recordings=check_recordings, map_version=map_version,
                            map_epoch=map_epoch, overrides=overrides)
    episode = read_episode(path, overrides=opts.overrides, map_epoch_override=opts.map_epoch, allow_pending_map=True)
    requested = binding.requested_map_version(episode, opts.map_version)
    return execute_episode(episode, requested, batch_map, console=console, options=opts, parallel_arms=parallel_arms)



def _episode_owner(path: Path) -> Path:
    return layout.owner(path) if path.match('*/.pipeline/takes/*/take.yaml') else path


def _episode_display_label(path: Path, *, multi_task: bool) -> str:
    root = _episode_owner(path)
    if multi_task and len(root.parts) >= 3:
        return f'{root.parent.parent.name}/{root.parent.name}/{root.name}'
    if len(root.parts) >= 2:
        return f'{root.parent.name}/{root.name}'
    return root.name


@recompute_when_forced
def run_episodes(paths: list[Path], *, options: SolveExecutionOptions | None = None,
                 jobs: int = 1, force=False, cores='', dry_run=False, check_recordings=True, verbose: bool = False,
                 map_version: str | None = None, map_epoch: str | None = None,
                 overrides: SolveOverrides | None = None) -> list[dict]:
    """批量处理 take；支持多条并行调度与幂等断点续跑 (resume)。"""
    opts = _resolve_options(options, jobs=jobs, force=force, cores=cores, dry_run=dry_run, verbose=verbose,
                            check_recordings=check_recordings, map_version=map_version,
                            map_epoch=map_epoch, overrides=overrides)
    if opts.jobs < 1:
        raise ValueError('--jobs 必须 >= 1')
    resolved = [p.resolve() for p in paths]
    if not resolved:
        return []

    task_dirs = {_episode_owner(path).parent.parent for path in resolved if len(_episode_owner(path).parts) >= 3}
    multi_task = len(task_dirs) > 1
    total = len(resolved)
    compact_mode = total > 1 and not opts.verbose and not opts.dry_run
    console.write(f'{total} 条 take · 并行上限 {opts.jobs} · 原片预检{"开启" if opts.check_recordings else "跳过"}',
                  state='计划')
    completion_lock = Lock()
    completed = 0

    def report_completion(label: str, result: dict) -> None:
        nonlocal completed
        if total > 1:
            with completion_lock:
                completed += 1
                console.write(_format_completion_line(completed, total, label, result, color=use_color()), state='总进度')

    batch_maps = {}
    valid = []
    rejected = []
    for path in resolved:
        try:
            task_episode = read_episode(path, overrides=opts.overrides, map_epoch_override=opts.map_epoch,
                                        allow_pending_map=True)
            requested = binding.requested_map_version(task_episode, opts.map_version)
            batch_binding = None
            if (task_episode.scene.reconstruction_mode in ('auto', 'scene_map')
                    and (opts.force or not (task_episode.map_selection or {}).get('epoch'))):
                key = (task_episode.session.root, requested)
                if key not in batch_maps:
                    batch_maps[key] = binding.BatchMap(requested, opts.dry_run, cores=opts.cores, force=opts.force)
                batch_binding = batch_maps[key]
            valid.append((path, task_episode, requested, batch_binding))
        except ITEM_FAILURES as error:
            name = path.parent.name
            label = _episode_display_label(path, multi_task=multi_task)
            if not compact_mode:
                console.write(str(error), recording=label, state='失败')
            result = dict(path=str(path), name=name, status='failed', error=str(error))
            rejected.append(result)
            report_completion(label, result)

    def _execute(path: Path, task_episode: Take, requested: str | None,
                 batch_map: binding.BatchMap | None, *, task_index: tuple[int, int] | None = None) -> dict:
        root = layout.owner(path)
        name = root.name
        label = _episode_display_label(path, multi_task=multi_task)
        if task_index is not None and not compact_mode:
            hands = '双手' if len(task_episode.expected_arms) > 1 else arm_label(task_episode.expected_arms[0])
            idx, batch_total = task_index
            console.section(f'[{idx}/{batch_total}] {label} · {hands} · {task_episode.scene.reconstruction_mode}')
        try:
            task_console = console.child(quiet=True) if compact_mode else console
            episode_result = execute_episode(task_episode, requested, batch_map, console=task_console, options=opts,
                                      parallel_arms=opts.jobs == 1, show_header=not compact_mode and task_index is None)
            result = dict(path=str(path), name=name, **episode_result)
        except ITEM_FAILURES as error:
            if not opts.dry_run and path.is_file():
                try:
                    runs.record_unstarted_failure(task_episode, str(error))
                except ITEM_FAILURES:
                    pass
            if not compact_mode:
                console.write(str(error), recording=label, state='失败')
            result = dict(path=str(path), name=name, status='failed', error=str(error))
        report_completion(label, result)
        return result

    if opts.jobs == 1 or len(valid) == 1:
        return rejected + [
            _execute(*item, task_index=(idx, total) if opts.jobs == 1 else None)
            for idx, item in enumerate(valid, start=len(rejected) + 1)
        ]
    return rejected + daemon_map(lambda item: _execute(*item), valid, max_workers=opts.jobs)



def _arm_quality(item: dict):
    return ((item.get('quality') or {}).get('arms') or {}).values()


def _metric_values(arms: Sequence[dict], key: str) -> list[float]:
    return [value for arm in arms if (value := arm.get(key)) is not None and math.isfinite(value)]


def _distance_failed(arm: dict) -> bool:
    return (arm.get('tag_distance') or {}).get('passed') is False


def _backend_label(item: dict) -> str:
    backend = item.get('backend') or (item.get('quality') or {}).get('backend')
    if not backend:
        return ''
    label = '独立局部' if backend == 'independent' else backend
    return f'{label}（回退）' if item.get('fallback') else label


def _task_log_path(item: dict) -> str | None:
    if not item.get('path'):
        return None
    path = Path(item['path'])
    try:
        root = layout.owner(path) if path.name == 'take.yaml' else path
        log = root / 'run.log'
        if log.is_file() and not layout.is_batch(root):
            return display_path(log, follow_symlinks=False)
    except (OSError, ValueError):
        pass
    return None


def _format_completion_line(completed: int, total: int, label: str, result: dict, *, color: bool = False) -> str:
    status = result.get('status')
    tone = '33' if result.get('fallback') else _STATUS_COLORS.get(status, '31;1')
    parts = [f'{completed}/{total}', label, style(_STATUS_LABELS.get(status, '失败'), tone, enabled=color)]
    if status not in _STATUS_LABELS:
        reason = str(result.get('error') or result.get('reason') or '未知错误').splitlines()[0]
        parts.append(reason if len(reason) <= 120 else reason[:119] + '…')
        if log := _task_log_path(result):
            parts.append(f'日志 {log}')
        return ' · '.join(parts)

    if backend := _backend_label(result):
        parts.append(backend)
    arms = list(_arm_quality(result))
    if gaps := _metric_values(arms, 'longest_position_support_gap_s'):
        parts.append(f'定位缺口 {max(gaps):.2f}s')
    elif visual := _metric_values(arms, 'visual_constraint_fraction'):
        parts.append(f'视觉最低 {min(visual):.1%}')
    if rms := _metric_values(arms, 'environment_poster_rms_px'):
        parts.append(f'海报最大 {max(rms):.2f} px' if len(rms) > 1 else f'海报 {rms[0]:.2f} px')
    if any(map(_distance_failed, arms)):
        parts.append('夹爪测距未通过')
    if (elapsed := result.get('elapsed_s')) is not None and math.isfinite(elapsed):
        parts.append(format_duration(elapsed))
    return ' · '.join(parts)


def _needs_attention(item: dict) -> bool:
    return item.get('status') not in ('ok', 'skipped', 'excluded') or bool(item.get('fallback')) or any(
        map(_distance_failed, _arm_quality(item)))


def _quality_overview(items: list[dict]) -> list[str]:
    arms = [arm for item in items if item.get('status') in _SUCCESS_STATUSES for arm in _arm_quality(item)]
    limits = batch_summary.acceptance_limits()
    fields = []
    if gaps := _metric_values(arms, 'longest_position_support_gap_s'):
        fields.append(f'定位缺口 中位 {median(gaps):.2f}s / 最大 {max(gaps):.2f}s（上限 {limits["poster_gap_s"]:g}s）')
    if rms := _metric_values(arms, 'environment_poster_rms_px'):
        fields.append(f'海报误差 中位 {median(rms):.2f} px / 最大 {max(rms):.2f} px（上限 {limits["poster_rms_px"]:g} px）')
    distances = [distance for arm in arms if (distance := arm.get('tag_distance'))]
    if distances:
        passed = sum(distance.get('passed') is True for distance in distances)
        fields.append(f'夹爪测距通过 {passed}/{len(distances)}')
    return fields


def discover_batch_summary_paths(summaries: list[dict]) -> list[Path]:
    """查找本次涉及批次已有的文本报告入口。"""
    found = {}
    for item in summaries:
        if not (item_path := item.get('path')):
            continue
        try:
            path = Path(item_path).resolve()
            if path.name == 'take.yaml':
                path = layout.owner(path).parent
            elif path.name in ('collection.yaml', 'manifest.yaml'):
                path = layout.owner(path)
            if layout.is_batch(path) and (report := path / batch_summary.SUMMARY_TEXT_NAME).is_file():
                found[report] = None
        except (OSError, ValueError, RuntimeError):
            continue
    return list(found)


def format_batch_summary(
    summaries: list[dict], *, elapsed_s: float | None = None, color: bool = False, verbose: bool = False,
    compact_threshold: int = 15, summary_paths: Sequence[Path | str] = (),
) -> str:
    """按任务分行展示状态、质量和路径，长路径可以自然换行。"""
    counts = Counter(item.get('status') for item in summaries)
    failed = len(summaries) - sum(counts[status] for status in _STATUS_LABELS)
    totals = [
        f'共 {len(summaries)} 项',
        f'成功 {counts["ok"]}',
        f'复用 {counts["skipped"]}',
        style(f'失败 {failed}', '31;1', enabled=color and failed > 0),
    ]
    if local := counts['local_ok'] + counts['local_skipped']:
        totals.append(f'局部回退 {local}')
    if counts['planned']:
        totals.append(f'预览 {counts["planned"]}')
    if counts['excluded']:
        totals.append(f'已排除 {counts["excluded"]}')
    if elapsed_s is not None:
        totals.append(f'总耗时 {format_duration(elapsed_s)}')
    lines = ['', style('轨迹求解结果', '1', enabled=color), '  ' + ' · '.join(totals)]

    names = [item.get('name') or Path(item.get('path') or '.').parent.name or 'take' for item in summaries]
    name_counts = Counter(names)
    item_roots = [
        _episode_owner(Path(item['path']))
        for item in summaries
        if item.get('path')
    ]
    batch_dirs = {root.parent for root in item_roots if not layout.is_batch(root) and len(root.parts) >= 2}
    task_dirs = {batch.parent for batch in batch_dirs if len(batch.parts) >= 2}
    multi_task = len(task_dirs) > 1
    multi_batch = len(batch_dirs) > 1
    compact = len(summaries) > compact_threshold and not verbose and counts['planned'] != len(summaries)
    displayed = list(zip(names, summaries))
    if compact:
        if overview := _quality_overview(summaries):
            lines.append('  质量概览  ' + ' · '.join(overview))
        displayed = [(name, item) for name, item in displayed if _needs_attention(item)]
        if displayed:
            lines.extend(('', f'  需关注 take（{len(displayed)} 条）'))
        else:
            lines.append('  全部 take 正常，无失败、回退或测距异常。')
    for name, item in displayed:
        if item.get('path'):
            root = _episode_owner(Path(item['path']))
            if not layout.is_batch(root):
                if multi_task and len(root.parts) >= 3:
                    name = '/'.join(root.parts[-3:]).lstrip('/')
                elif multi_batch and len(root.parts) >= 2:
                    name = '/'.join(root.parts[-2:]).lstrip('/')
                elif name_counts[name] > 1:
                    name = '/'.join(root.parts[-3:]).lstrip('/')
        status = item.get('status')
        quality = item.get('quality') or {}
        interval = item.get('common_interval_s') or quality.get('common_interval_s')
        status_text = style(_STATUS_LABELS.get(status, '失败'), _STATUS_COLORS.get(status, '31;1'), enabled=color)
        title = [style(name, '1', enabled=color), status_text]
        if backend := _backend_label(item):
            title.append(backend)
        if interval:
            title.append(f'有效 {interval[1] - interval[0]:.2f}s')
        if (task_elapsed := item.get('elapsed_s')) is not None:
            title.append(f'耗时 {format_duration(task_elapsed)}')
        lines.extend(('', '  ' + ' · '.join(title)))

        if status == 'planned':
            if item.get('recompute'):
                lines.append('    重算本次执行的阶段')
            if order := item.get('auto_order'):
                lines.append('    后端顺序  ' + ' → '.join(order))
        elif status not in _STATUS_LABELS:
            if details := item.get('details'):
                source_states = {'missing_peer': '缺少配对原片', 'ambiguous': '配对不唯一',
                                 'ambiguous_task': '同一手有多段候选',
                                 'conflicting_tasks': '原片与已登记任务冲突'}
                for detail in details:
                    source_state = detail.get('status', '待确认')
                    reason = detail.get('reason') or source_states.get(source_state, source_state)
                    lines.append(f'    {detail["path"]} · {reason}')
            else:
                reason = item.get('error') or item.get('reason') or '未知错误'
                lines.extend(f'    {line}' for line in reason.splitlines())
            if compact and (log := _task_log_path(item)):
                lines.append(f'    日志  {log}')

        backend = item.get('backend') or quality.get('backend')
        for arm, metrics in quality.get('arms', {}).items():
            fields = []
            poster = metrics.get('environment_poster_status')
            poster_rms = metrics.get('environment_poster_rms_px')
            support_gap = metrics.get('longest_position_support_gap_s')
            if poster == 'fused' and support_gap is not None:
                fields.append(f'定位缺口 {support_gap:.2f}s')
                if backend != 'poster_vio' and (visual := metrics.get('visual_constraint_fraction')) is not None:
                    fields.append(f'视觉 {visual:.1%}')
            else:
                if (visual := metrics.get('visual_constraint_fraction')) is not None:
                    fields.append(f'视觉 {visual:.1%}')
                if (gap := metrics.get('longest_visual_gap_s')) is not None:
                    fields.append(f'定位缺口 {gap:.2f}s')
            if poster:
                poster_label = {'fused': '已融合', 'diagnostics_only': '仅诊断',
                                'not_observed': '未观测', 'disabled': '关闭'}.get(poster, poster)
                if poster == 'fused' and poster_rms is not None:
                    fields.append(f'海报 {poster_rms:.2f} px')
                else:
                    fields.append(f'海报 {poster_label}')
            if distance := metrics.get('tag_distance'):
                longest = distance.get('longest_missing_frames')
                if distance['passed'] and not longest:
                    fields.append(f'夹爪测距 通过（{distance["valid_fraction"]:.1%}）')
                else:
                    extra = f'，最长缺 {longest} 帧' if longest is not None else ''
                    fields.append(f'夹爪测距 {"通过" if distance["passed"] else "未通过"}（有效 {distance["valid_fraction"]:.1%}{extra}）')
            if fields:
                lines.append(f'    {arm_label(arm)}  ' + ' · '.join(fields))
        if status in ('local_ok', 'local_skipped'):
            lines.append('    坐标  本任务的独立局部坐标')
        if status in _SUCCESS_STATUSES and item.get('output'):
            lines.append(f'    结果  {display_path(item["output"])}')
    if compact and (folded := len(summaries) - len(displayed)):
        lines.extend(('', f'  已折叠 {folded} 条正常 take；传 -v/--verbose 可在终端展开全部明细'))
    for path in summary_paths:
        lines.append(f'  批次明细  {display_path(path, follow_symlinks=False)}')
    return '\n'.join(lines)



def _failed_item(path: Path, error: Exception, *, name: str | None = None) -> dict:
    result = dict(path=str(path), name=path.name if name is None else name, status='failed', error=str(error))
    if isinstance(error, batches.BatchInputError):
        result['details'] = error.problems
    return result



def _direct_episodes(paths: list[Path], batch_roots: list[Path]) -> list[Path]:
    direct = batches.episode_paths(paths, exclude=batch_roots)
    # A selected take can have raw recordings before its manifest is created.
    for target in paths:
        root = target.expanduser().resolve()
        if ((root.parent / 'collection.yaml').is_file() and root.parent not in batch_roots
                and root in batch_task_directories(root.parent)):
            manifest = layout.metadata(root, 'take.yaml')
            if manifest not in direct:
                direct.append(manifest)
    return direct


def _check_manifest_sources(paths, source, overrides):
    checked, failures = [], []
    source_errors: dict[Path, str | None] = {}
    for path in paths:
        root = layout.owner(path)
        batch = root.parent
        if batch not in source_errors:
            try:
                session = read_batch(batch, overrides=overrides)
                camera_selection.require_calibration_source(session.kit, source)
                source_errors[batch] = None
            except ITEM_FAILURES as error:
                source_errors[batch] = str(error)
        detail = source_errors[batch]
        if detail is None:
            checked.append(path)
        else:
            failures.append(dict(path=str(path), name=root.name, status='failed',
                error=f'{detail}；来源切换需要 collection.yaml 和套件中对应的完整标定配置'))
    return checked, failures


def _prepare_targets(paths, options: SolveExecutionOptions):
    batch_roots = layout.configured_batches(paths)
    direct = _direct_episodes(paths, batch_roots)
    tasks_by_batch: dict[Path, list[Path]] = {}
    for path in direct:
        tasks_by_batch.setdefault(layout.owner(path).parent, []).append(path)
    all_batches = {*batch_roots, *tasks_by_batch.keys()}
    multi_task = len({batch.parent for batch in all_batches}) > 1
    summaries, ready = [], []
    previews = {} if options.dry_run else None

    def register(batch, selected=None):
        batch_label = f'{batch.parent.name}/{batch.name}' if multi_task else batch.name
        try:
            imported = batches.prepare_for_run(batch, dry_run=options.dry_run,
                                               intrinsics_source=options.intrinsics_source,
                                               overrides=options.overrides, previews=previews,
                                               map_epoch=options.map_epoch)
            new = {Path(item['path']): item for item in imported['episodes']}
            excluded_takes = read_excluded_takes(batch)
            if selected is None:
                registered = batches.episode_paths([batch])
                all_targets = list(dict.fromkeys([*new, *registered]))
                active_targets = [path for path in all_targets if layout.owner(path).name not in excluded_takes]
                excluded_targets = [path for path in all_targets if layout.owner(path).name in excluded_takes]
                excl_part = f' · 已跳过排除 {len(excluded_targets)} 条' if excluded_targets else ''
                console.write(
                    f'原片 {imported.get("total_scanned", 0)} 段 · '
                    f'{"拟登记" if options.dry_run else "新登记"} {len(imported["episodes"])} 条 · '
                    f'共 {len(active_targets)} 条 take{excl_part}',
                    recording=batch_label, state='预览' if options.dry_run else '登记')
                if not all_targets:
                    raise ValueError(f'没有任务原片，请放入 {batch}/take_001/left/ 或 right/')
                for path in excluded_targets:
                    name = layout.owner(path).name
                    summaries.append(dict(
                        path=str(path),
                        name=name,
                        status='excluded',
                        reason=excluded_takes[name].get('reason', ''),
                    ))
                if not options.dry_run:
                    return [path for path in registered if layout.owner(path).name not in excluded_takes]
                targets = active_targets
            else:
                for path in selected:
                    name = layout.owner(path).name
                    if name in excluded_takes:
                        console.write(
                            f'{name} 当前在 excluded_takes.json 中标记为已排除，按显式指定继续运行',
                            recording=f'{batch.name}/{name}', state='提示',
                        )
                if not options.dry_run:
                    return selected
                targets = selected
            for path in targets:
                if selected is None or path in new or path.is_file():
                    summaries.append(_preview_item(path, previews, item=new.get(path),
                                                   check_recordings=options.check_recordings, force=options.force,
                                                   verbose=options.verbose, multi_task=multi_task))
                else:
                    summaries.append(_failed_item(path, ValueError('未找到可预览的任务原片'),
                                                  name=layout.owner(path).name))
        except ITEM_FAILURES as error:
            if selected is not None:
                summaries.extend(_failed_item(path, error, name=layout.owner(path).name) for path in selected)
            else:
                if isinstance(error, batches.BatchInputError):
                    console.write(f'原片存在 {len(error.problems)} 项问题，详见汇总', recording=batch_label, state='失败')
                summaries.append(_failed_item(batch, error))
        return []

    for batch in batch_roots:
        ready.extend(register(batch))
    selected_ready = set(direct)
    for batch, selected in sorted(tasks_by_batch.items()):
        if (batch / 'collection.yaml').is_file() and not register(batch, selected):
            selected_ready.difference_update(selected)
    direct = [path for path in direct if path in selected_ready]
    if options.intrinsics_source:
        direct, failures = _check_manifest_sources(direct, options.intrinsics_source, options.overrides)
        summaries.extend(failures)
    return summaries, ready + direct, batch_roots


def _write_batch_summaries(full_batches: list[Path], ready: list[Path], items: list[dict], elapsed_s: float) -> None:
    grouped = {batch: [] for batch in full_batches}
    for path in ready:
        grouped.setdefault(layout.owner(path).parent, [])
    for item in items:
        if not (item_path := item.get('path')):
            continue
        path = Path(item_path)
        if path in grouped:
            batch = path
        else:
            try:
                batch = layout.owner(path).parent
            except ValueError:
                continue
        grouped.setdefault(batch, []).append(item)

    multi_task = len({batch.parent for batch in grouped}) > 1
    for batch, batch_items in sorted(grouped.items()):
        batch_label = f'{batch.parent.name}/{batch.name}' if multi_task else batch.name
        batch_error = next((item.get('error') for item in batch_items if Path(item['path']) == batch), None)
        try:
            written = batch_summary.write_batch_summary(
                batch, run_items=batch_items, full_batch_requested=batch in full_batches,
                elapsed_s=elapsed_s, batch_error=batch_error)
        except ITEM_FAILURES as error:
            console.write(f'写入批次总结失败：{error}', recording=batch_label, state='提醒')
        else:
            if written is not None:
                console.write(display_path(written, follow_symlinks=False), recording=batch_label, state='总结')


@recompute_when_forced
def run(paths: list[Path], *, options: SolveExecutionOptions | None = None,
        jobs: int = 1, force: bool = False, cores: str = '', dry_run: bool = False, verbose: bool = False,
        check_recordings: bool = True, map_version: str | None = None,
        map_epoch: str | None = None,
        intrinsics_source: str | None = None, overrides: SolveOverrides | None = None) -> list[dict]:
    started = time.monotonic()
    opts = _resolve_options(options, jobs=jobs, force=force, cores=cores, dry_run=dry_run, verbose=verbose,
                            check_recordings=check_recordings, map_version=map_version,
                            map_epoch=map_epoch, intrinsics_source=intrinsics_source, overrides=overrides)
    if opts.jobs < 1:
        raise ValueError('jobs 必须至少为 1')
    summaries, ready, full_batches = _prepare_targets(paths, opts)
    ready = list(dict.fromkeys(ready))
    if ready:
        compact = len(ready) > 1 and not opts.verbose and not opts.dry_run
        with retention.batch_reporting() if compact else nullcontext():
            summaries.extend(run_episodes(ready, options=opts))
            if not opts.dry_run:
                # 任务运行已各自清理；全部结束后再删除不再被引用的地图版本。
                for batch in sorted({layout.owner(path).parent for path in ready}):
                    retention.after_batch(batch, protected_versions=epochs.referenced_versions)
    if not opts.dry_run:
        _write_batch_summaries(full_batches, ready, summaries, time.monotonic() - started)
    if not summaries:
        raise ValueError('没有找到批次配置或任务清单；请准备 collection.yaml 和 take_001/left/、right/ 原片')
    return summaries



def _preview_item(path: Path, previews: dict[Path, Take | Exception] | None, *, item: dict | None = None,
                  check_recordings=True, force=False, verbose: bool = False, multi_task: bool = False) -> dict:
    root = layout.owner(path)
    planned = dict(item) if item is not None else dict(path=str(path), name=root.name)
    planned['status'] = 'planned'
    if item is not None:
        planned['stages'] = ['登记原片', '选择轨迹估计后端', '抽取轨迹']
    if previews is not None:
        try:
            episode = previews.get(path)
            if isinstance(episode, Exception):
                raise episode
            if episode is None:
                raise ValueError('没有可预检的任务原片')
            planned.update(backend_preview(episode, force=force))
            if check_recordings:
                label = _episode_display_label(path, multi_task=multi_task)
                preflight_recordings(episode, console.child(recording=label),
                                              enabled=True, dry_run=True, verbose=verbose)
        except ITEM_FAILURES as error:
            return _failed_item(path, error, name=root.name)
    return planned
