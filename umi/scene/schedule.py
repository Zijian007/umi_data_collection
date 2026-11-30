"""场景批次的登记、调度与汇总。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from threading import Lock

from umi.core.arms import arm_label
from umi.infra.cache import recompute_when_forced
from umi.infra.execution import daemon_map
from umi.infra.terminal import Console, display_path, format_duration, style
from umi.scene.collection import batch as batches
from umi.scene.collection.batch import batch_task_directories, read_batch
from umi.scene.collection.task import read_episode
from umi.scene.collection.resolve import SceneOverrides
from umi.scene.errors import ITEM_FAILURES
from umi.devices import camera_selection
from umi.scene.maps import binding, epochs
from umi.scene.task.run import backend_preview, preflight_recordings, run_take
from umi.store import layout, retention, runs
from umi.scene.models import Episode, EpisodeRunResult, SceneExecutionOptions

console = Console('场景')


def _resolve_options(
    options: SceneExecutionOptions | None,
    *,
    jobs: int = 1,
    force: bool = False,
    cores: str = '',
    dry_run: bool = False,
    check_recordings: bool = True,
    map_version: str | None = None,
    map_epoch: str | None = None,
    intrinsics_source: str | None = None,
    overrides: SceneOverrides | None = None,
) -> SceneExecutionOptions:
    if options is not None:
        return options
    return SceneExecutionOptions(
        jobs=jobs,
        force=force,
        cores=cores,
        dry_run=dry_run,
        check_recordings=check_recordings,
        map_version=map_version,
        map_epoch=map_epoch,
        intrinsics_source=intrinsics_source,
        overrides=overrides,
    )


@recompute_when_forced
def run_episode(path: Path, *, options: SceneExecutionOptions | None = None,
                force=False, cores='', dry_run=False, check_recordings=True,
                map_version: str | None = None, overrides: SceneOverrides | None = None,
                parallel_arms: bool = True, batch_map: binding.BatchMap | None = None,
                map_epoch: str | None = None) -> EpisodeRunResult:
    """Resolve a task, reuse its published result or execute a new run."""
    opts = _resolve_options(options, force=force, cores=cores, dry_run=dry_run,
                            check_recordings=check_recordings, map_version=map_version,
                            map_epoch=map_epoch, overrides=overrides)
    episode = read_episode(path, overrides=opts.overrides, map_epoch_override=opts.map_epoch, allow_pending_map=True)
    requested = binding.requested_map_version(episode, opts.map_version)
    return run_take(episode, requested, batch_map, console=console, options=opts, parallel_arms=parallel_arms)



@recompute_when_forced
def run_episodes(paths: list[Path], *, options: SceneExecutionOptions | None = None,
                 jobs: int = 1, force=False, cores='', dry_run=False, check_recordings=True,
                 map_version: str | None = None, map_epoch: str | None = None,
                 overrides: SceneOverrides | None = None) -> list[dict]:
    """批量处理任务；支持多任务并发调度与幂等断点续跑 (resume)。"""
    opts = _resolve_options(options, jobs=jobs, force=force, cores=cores, dry_run=dry_run,
                            check_recordings=check_recordings, map_version=map_version,
                            map_epoch=map_epoch, overrides=overrides)
    if opts.jobs < 1:
        raise ValueError('--jobs 必须 >= 1')
    resolved = [p.resolve() for p in paths]
    if not resolved:
        return []

    total = len(resolved)
    console.write(f'{total} 个任务 · 并发上限 {opts.jobs} · 原片预检{"开启" if opts.check_recordings else "跳过"}',
                  state='计划')
    completion_lock = Lock()
    completed = 0

    def report_completion(name: str) -> None:
        nonlocal completed
        if total > 1:
            with completion_lock:
                completed += 1
                console.write(f'已结束 {completed}/{total} 个任务 · {name}', state='总进度')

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
            console.write(str(error), recording=name, state='失败')
            rejected.append(dict(path=str(path), name=name, status='failed', error=str(error)))
            report_completion(name)

    def _execute(path: Path, task_episode: Episode, requested: str | None,
                 batch_map: binding.BatchMap | None, *, task_index: tuple[int, int] | None = None) -> dict:
        root = layout.owner(path)
        name = root.name
        label = f'{root.parent.name}/{name}'
        if task_index is not None:
            hands = '双手' if len(task_episode.expected_arms) > 1 else arm_label(task_episode.expected_arms[0])
            idx, batch_total = task_index
            console.section(f'[{idx}/{batch_total}] {label} · {hands} · {task_episode.scene.reconstruction_mode}')
        try:
            episode_result = run_take(task_episode, requested, batch_map, console=console, options=opts,
                                      parallel_arms=opts.jobs == 1, show_header=task_index is None)
            result = dict(path=str(path), name=name, **episode_result)
        except ITEM_FAILURES as error:
            if not opts.dry_run and path.is_file():
                try:
                    runs.record_unstarted_failure(task_episode, str(error))
                except ITEM_FAILURES:
                    pass
            console.write(str(error), recording=label, state='失败')
            result = dict(path=str(path), name=name, status='failed', error=str(error))
        report_completion(label)
        return result

    if opts.jobs == 1 or len(valid) == 1:
        return rejected + [
            _execute(*item, task_index=(idx, total) if opts.jobs == 1 else None)
            for idx, item in enumerate(valid, start=len(rejected) + 1)
        ]
    return rejected + daemon_map(lambda item: _execute(*item), valid, max_workers=opts.jobs)



def format_batch_summary(summaries: list[dict], *, elapsed_s: float | None = None, color: bool = False) -> str:
    """按任务分行展示状态、质量和路径，长路径可以自然换行。"""
    status_labels = {
        'ok': '成功', 'skipped': '复用', 'local_ok': '局部成功', 'local_skipped': '局部复用', 'planned': '预览',
    }
    status_colors = {
        'ok': '32', 'skipped': '36', 'local_ok': '33', 'local_skipped': '33', 'planned': '36',
    }
    counts = Counter(item.get('status') for item in summaries)
    failed = len(summaries) - sum(counts[status] for status in status_labels)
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
    if elapsed_s is not None:
        totals.append(f'总耗时 {format_duration(elapsed_s)}')
    lines = ['', style('场景处理结果', '1', enabled=color), '  ' + ' · '.join(totals)]

    names = [item.get('name') or Path(item.get('path') or '.').parent.name or '任务' for item in summaries]
    name_counts = Counter(names)
    for name, item in zip(names, summaries):
        if name_counts[name] > 1 and item.get('path'):
            path = Path(item['path'])
            root = layout.owner(path) if path.match('*/.pipeline/tasks/*/episode.yaml') else path
            name = '/'.join(root.parts[-3:]).lstrip('/')
        status = item.get('status')
        quality = item.get('quality') or {}
        interval = item.get('common_interval_s') or quality.get('common_interval_s')
        status_text = style(status_labels.get(status, '失败'), status_colors.get(status, '31;1'), enabled=color)
        title = [style(name, '1', enabled=color), status_text]
        if backend := (item.get('backend') or quality.get('backend')):
            backend_label = {'independent': '独立局部'}.get(backend, backend)
            title.append(f'{backend_label}（回退）' if item.get('fallback') else backend_label)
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
        elif status not in status_labels:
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

        for arm, metrics in quality.get('arms', {}).items():
            fields = []
            poster = metrics.get('environment_poster_status')
            poster_rms = metrics.get('environment_poster_rms_px')
            support_fraction = ((metrics.get('position_support') or {}).get('fractions') or {}).get('position_supported')
            support_gap = metrics.get('longest_position_support_gap_s')
            if poster == 'fused' and (support_fraction is not None or support_gap is not None):
                if support_fraction is not None:
                    fields.append(f'位置约束 {support_fraction:.1%}')
                if support_gap is not None:
                    fields.append(f'最长无约束 {support_gap:.2f}s')
            else:
                if (visual := metrics.get('visual_constraint_fraction')) is not None:
                    fields.append(f'视觉 {visual:.1%}')
                if (gap := metrics.get('longest_visual_gap_s')) is not None:
                    fields.append(f'最长视觉缺口 {gap:.2f}s')
            if poster:
                poster_label = {'fused': '已融合', 'diagnostics_only': '仅诊断',
                                'not_observed': '未观测', 'disabled': '关闭'}.get(poster, poster)
                if poster == 'fused' and poster_rms is not None:
                    fields.append(f'海报 {poster_label}（{poster_rms:.2f}px）')
                else:
                    fields.append(f'海报 {poster_label}')
            if distance := metrics.get('tag_distance'):
                longest = distance.get('longest_missing_frames')
                extra = f'，最长缺 {longest} 帧' if longest is not None else ''
                fields.append(f'夹爪测距 {"通过" if distance["passed"] else "未通过"}（有效 {distance["valid_fraction"]:.1%}{extra}）')
            if fields:
                lines.append(f'    {arm_label(arm)}  ' + ' · '.join(fields))
        if status in ('local_ok', 'local_skipped'):
            lines.append('    坐标  本任务的独立局部坐标')
        if status in ('ok', 'skipped', 'local_ok', 'local_skipped') and item.get('output'):
            lines.append(f'    结果  {display_path(item["output"])}')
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
            manifest = layout.metadata(root, 'episode.yaml')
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


def _prepare_targets(paths, options: SceneExecutionOptions):
    batch_roots = layout.configured_batches(paths)
    summaries, ready = [], []
    previews = {} if options.dry_run else None

    def register(batch, selected=None):
        try:
            imported = batches.prepare_for_run(batch, dry_run=options.dry_run,
                                               intrinsics_source=options.intrinsics_source,
                                               overrides=options.overrides, previews=previews,
                                               map_epoch=options.map_epoch)
            new = {Path(item['path']): item for item in imported['episodes']}
            if selected is None:
                registered = batches.episode_paths([batch])
                targets = list(dict.fromkeys([*new, *registered]))
                console.write(
                    f'原片 {imported.get("total_scanned", 0)} 段 · '
                    f'{"拟登记" if options.dry_run else "新登记"} {len(imported["episodes"])} 个 · 共 {len(targets)} 个任务',
                    recording=batch.name, state='预览' if options.dry_run else '登记')
                if not targets:
                    raise ValueError(f'没有任务原片，请放入 {batch}/take_001/left/ 或 right/')
                if not options.dry_run:
                    return registered
            elif not options.dry_run:
                return selected
            else:
                targets = selected
            for path in targets:
                if selected is None or path in new or path.is_file():
                    summaries.append(_preview_item(path, previews, item=new.get(path),
                                                   check_recordings=options.check_recordings, force=options.force))
                else:
                    summaries.append(_failed_item(path, ValueError('未找到可预览的任务原片'),
                                                  name=layout.owner(path).name))
        except ITEM_FAILURES as error:
            if selected is not None:
                summaries.extend(_failed_item(path, error, name=layout.owner(path).name) for path in selected)
            else:
                if isinstance(error, batches.BatchInputError):
                    console.write(f'原片存在 {len(error.problems)} 项问题，详见汇总', recording=batch.name, state='失败')
                summaries.append(_failed_item(batch, error))
        return []

    for batch in batch_roots:
        ready.extend(register(batch))
    direct = _direct_episodes(paths, batch_roots)
    tasks_by_batch: dict[Path, list[Path]] = {}
    for path in direct:
        tasks_by_batch.setdefault(layout.owner(path).parent, []).append(path)
    selected_ready = set(direct)
    for batch, selected in sorted(tasks_by_batch.items()):
        if (batch / 'collection.yaml').is_file() and not register(batch, selected):
            selected_ready.difference_update(selected)
    direct = [path for path in direct if path in selected_ready]
    if options.intrinsics_source:
        direct, failures = _check_manifest_sources(direct, options.intrinsics_source, options.overrides)
        summaries.extend(failures)
    return summaries, ready + direct


@recompute_when_forced
def run(paths: list[Path], *, options: SceneExecutionOptions | None = None,
        jobs: int = 1, force: bool = False, cores: str = '', dry_run: bool = False,
        check_recordings: bool = True, map_version: str | None = None,
        map_epoch: str | None = None,
        intrinsics_source: str | None = None, overrides: SceneOverrides | None = None) -> list[dict]:
    opts = _resolve_options(options, jobs=jobs, force=force, cores=cores, dry_run=dry_run,
                            check_recordings=check_recordings, map_version=map_version,
                            map_epoch=map_epoch, intrinsics_source=intrinsics_source, overrides=overrides)
    if opts.jobs < 1:
        raise ValueError('jobs 必须至少为 1')
    summaries, ready = _prepare_targets(paths, opts)
    ready = list(dict.fromkeys(ready))
    if ready:
        summaries.extend(run_episodes(ready, options=opts))
        if not opts.dry_run:
            # 任务运行已各自清理；全部结束后再删除不再被引用的地图版本。
            for batch in sorted({layout.owner(path).parent for path in ready}):
                retention.after_batch(batch, protected_versions=epochs.referenced_versions)
    if not summaries:
        raise ValueError('没有找到批次配置或任务清单；请准备 collection.yaml 和 take_001/left/、right/ 原片')
    return summaries



def _preview_item(path: Path, previews: dict[Path, Episode | Exception] | None, *, item: dict | None = None,
                  check_recordings=True, force=False) -> dict:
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
                preflight_recordings(episode, console.child(recording=f'{root.parent.name}/{root.name}'),
                                              enabled=True, dry_run=True)
        except ITEM_FAILURES as error:
            return _failed_item(path, error, name=root.name)
    return planned
