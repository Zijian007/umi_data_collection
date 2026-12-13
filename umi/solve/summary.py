"""批次级最新任务状态、质量统计与报告发布。"""

from __future__ import annotations

import csv
import math
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

from umi.config import operational_settings as settings
from umi.config.reconstruction import load_reconstruction
from umi.core.arms import arm_label
from umi.infra.files import atomic_file, publish_link, write_json
from umi.infra.provenance import git_revision
from umi.infra.terminal import format_duration
from umi.perception.gripper.distance import detect_gripper_crossing_gaps
from umi.solve import status
from umi.solve.collection.batch import episode_paths, read_batch
from umi.solve.collection.resolve import read_collection
from umi.solve.collection.task import read_episode
from umi.solve.errors import ITEM_FAILURES
from umi.store import layout, runs, task_results
from umi.store.exclusions import read_excluded_takes

BATCH_SUMMARY_KIND = 'umi_batch_summary'
BATCH_SUMMARY_SCHEMA_VERSION = 2
SUMMARY_TEXT_NAME = 'summary.txt'
SUMMARY_JSON_NAME = 'summary.json'
PERCENTILE_MIN_SAMPLES = 20
SUSPICIOUS_MIN_DURATION_S = 4.0
SUSPICIOUS_MAX_DURATION_MULTIPLIER = 2.5
SUSPICIOUS_MAX_DURATION_EXTRA_S = 10.0
SUSPICIOUS_MIN_GRIPPER_SPAN = 0.25


@lru_cache(maxsize=1)
def acceptance_limits() -> dict[str, float]:
    """Return default quality acceptance thresholds for user-facing reports."""
    params = load_reconstruction()
    return dict(
        poster_gap_s=float(params.poster.acceptance.maximum_position_support_gap_s),
        poster_rms_px=float(params.poster.acceptance.maximum_reprojection_rms_px),
        tag_min_valid=float(params.gripper_tags.minimum_valid_fraction),
    )

SUCCESS_STATUSES = frozenset({'ok', 'skipped', 'local_ok', 'local_skipped'})
FAILED_STATUSES = frozenset({'failed', 'rejected_preflight'})
PENDING_STATUSES = frozenset({'pending', 'incomplete'})
_LOCAL_STATUSES = frozenset({'local_ok', 'local_skipped'})
_STATUS_LABELS = dict(ok='成功', skipped='复用', local_ok='局部成功', local_skipped='局部复用',
                      failed='失败', rejected_preflight='预检拒绝', pending='待处理', incomplete='原片不全',
                      invalid='无效', excluded='已排除')


def _finite(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _json_finite(value):
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    if isinstance(value, float):
        return _finite(value)
    return value


def _log_path(batch: Path, task: Path) -> str | None:
    public = task / 'run.log'
    try:
        log = public if public.is_file() else layout.last_run_log(task)
        return log.relative_to(batch).as_posix() if log is not None else None
    except ITEM_FAILURES:
        return None


def _gripper_closure_metrics(
    trajectory_csv: Path,
    *,
    close_threshold: float,
) -> tuple[float | None, float | None, float | None, list[dict]]:
    if not trajectory_csv.is_file():
        return None, None, None, []
    times: list[float] = []
    closures: list[float] = []
    valid_flags: list[bool] = []
    try:
        with trajectory_csv.open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                is_valid = row.get('tag_distance_valid') == '1'
                raw_closure = row.get('gripper_closure')
                raw_time = row.get('t_episode_s')
                t_val = float(raw_time) if raw_time else float(len(times))
                if is_valid and raw_closure:
                    val = float(raw_closure)
                    if math.isfinite(val):
                        times.append(t_val)
                        closures.append(val)
                        valid_flags.append(True)
                        continue
                times.append(t_val)
                closures.append(math.nan)
                valid_flags.append(False)
    except (OSError, ValueError, KeyError):
        return None, None, None, []
    valid_closures = [c for c, ok in zip(closures, valid_flags) if ok]
    if not valid_closures:
        return None, None, None, []
    low, high = min(valid_closures), max(valid_closures)
    crossing_gaps = detect_gripper_crossing_gaps(
        np.asarray(times, dtype=float),
        np.asarray(closures, dtype=float),
        np.asarray(valid_flags, dtype=bool),
        close_threshold=close_threshold,
    )
    return round(low, 4), round(high, 4), round(high - low, 4), crossing_gaps


def _published_metrics(output: str) -> dict:
    paths = task_results.result_paths(Path(output))
    manifest = task_results.read_result(paths)
    coordinates = task_results.read_coordinates(manifest)
    routing = task_results.result_routing(manifest)
    interval = manifest['common_interval_s']
    quality = task_results.quality_summary(manifest['arm_results'], coordinates, interval)
    interval = [_finite(value) for value in interval]
    duration = None
    if len(interval) == 2 and None not in interval and interval[1] >= interval[0]:
        duration = _finite(interval[1] - interval[0])

    close_th = float(settings.values('export')['gripper_action_close_threshold'])
    arms = {}
    for arm, metrics in quality['arms'].items():
        fractions = (metrics.get('position_support') or {}).get('fractions') or {}
        distance = metrics.get('tag_distance')
        g_min, g_max, g_span, crossing_gaps = _gripper_closure_metrics(
            paths.published / arm / 'trajectory.csv',
            close_threshold=close_th,
        )
        arms[arm] = dict(
            position_supported_fraction=_finite(fractions.get('position_supported')),
            longest_position_support_gap_s=_finite(metrics.get('longest_position_support_gap_s')),
            visual_constraint_fraction=_finite(metrics.get('visual_constraint_fraction')),
            longest_visual_gap_s=_finite(metrics.get('longest_visual_gap_s')),
            poster_status=metrics.get('environment_poster_status'),
            poster_rms_px=_finite(metrics.get('environment_poster_rms_px')),
            tag_distance_passed=distance.get('passed') if distance is not None else None,
            tag_distance_valid_fraction=_finite(distance.get('valid_fraction')) if distance is not None else None,
            tag_distance_longest_missing_frames=(
                _finite(distance.get('longest_missing_frames')) if distance is not None else None),
            gripper_closure_min=g_min,
            gripper_closure_max=g_max,
            gripper_closure_span=g_span,
            gripper_crossing_gaps=crossing_gaps,
        )
    return dict(backend=coordinates.backend, local_fallback=coordinates.scope == 'local',
                fallback=bool(routing.get('fallback')), trimmed=bool(routing.get('recording_trim')),
                common_interval_s=interval, duration_s=duration, quality=dict(arms=arms))


def _task_record(batch: Path, path: Path, run_item: dict | None,
                 exclusion: dict[str, str] | None = None) -> dict:
    task = layout.owner(path)
    row = dict(name=task.name, path=str(path), log_path=_log_path(batch, task), quality=None,
               touched_in_last_run=run_item is not None,
               excluded=exclusion is not None,
               excluded_reason=(exclusion or {}).get('reason', ''))
    if run_item is not None:
        row['elapsed_s'] = _finite(run_item.get('elapsed_s'))
    try:
        recorded = runs.task_status(read_episode(path, verify=False))
    except ITEM_FAILURES as error:
        return dict(row, status='invalid', reason=str(error))

    row.update(status=recorded['status'], reason=recorded['reason'] or '')
    if recorded['status'] in SUCCESS_STATUSES and recorded.get('current') and recorded.get('output'):
        try:
            row.update(_published_metrics(recorded['output']))
        except ITEM_FAILURES:
            pass
    return row


def _metric_stats(pairs: list[tuple[str, float]], *, extremum: Literal['max', 'min']) -> dict | None:
    finite = [(label, value) for label, value in pairs if _finite(value) is not None]
    if not finite:
        return None
    min_label, min_value = min(finite, key=lambda pair: pair[1])
    max_label, max_value = max(finite, key=lambda pair: pair[1])
    values = [value for _, value in finite]
    percentile = 95 if extremum == 'max' else 5
    return dict(count=len(values), median=float(np.median(values)),
                min=min_value, min_task=min_label, max=max_value, max_task=max_label,
                **{f'p{percentile:02}': float(np.percentile(values, percentile))})


def _arm_samples(tasks: list[dict]):
    for task in tasks:
        if task.get('excluded'):
            continue
        if task['status'] in SUCCESS_STATUSES and (quality := task['quality']):
            arms = quality['arms']
            for arm, values in arms.items():
                label = f'{task["name"]}/{arm}' if len(arms) > 1 else task['name']
                yield task, label, values


def collect_suspicious_takes(tasks: list[dict]) -> list[dict]:
    """筛出已发布但存在回退、时长偏离、定位盲区超限或夹爪无开合动作的可疑 take，供人工抽检。"""
    limits = acceptance_limits()
    published = [
        row for row in tasks
        if not row.get('excluded') and row['status'] in SUCCESS_STATUSES and row.get('quality') is not None
    ]
    durations = [row['duration_s'] for row in published if _finite(row.get('duration_s')) is not None]
    median_duration = float(np.median(durations)) if len(durations) >= 5 else None

    suspicious: list[dict] = []
    for row in published:
        reasons: list[str] = []
        if row.get('local_fallback'):
            reasons.append('仅局部排障（不导出）')
        elif row.get('fallback'):
            reasons.append(f'后端降级至 {row.get("backend") or "回退后端"}')
        duration = _finite(row.get('duration_s'))
        if duration is not None:
            if duration < SUSPICIOUS_MIN_DURATION_S:
                reasons.append(f'时长偏短 ({duration:.1f}s)')
            elif (
                median_duration is not None
                and median_duration > 0
                and duration > max(median_duration * SUSPICIOUS_MAX_DURATION_MULTIPLIER,
                                   median_duration + SUSPICIOUS_MAX_DURATION_EXTRA_S)
            ):
                reasons.append(f'时长异常偏长 ({duration:.1f}s，本批中位 {median_duration:.1f}s)')
        arms = (row.get('quality') or {}).get('arms') or {}
        dual = len(arms) > 1
        for arm, metrics in arms.items():
            prefix = f'{arm_label(arm)}' if dual else ''
            gap = _finite(metrics.get('longest_position_support_gap_s'))
            if gap is not None and gap > limits['poster_gap_s']:
                reasons.append(f'{prefix}定位缺口超限 ({gap:.2f}s > {limits["poster_gap_s"]:g}s)')
            rms = _finite(metrics.get('poster_rms_px'))
            if rms is not None and rms > limits['poster_rms_px']:
                reasons.append(f'{prefix}海报重投影偏高 ({rms:.2f} px > {limits["poster_rms_px"]:g} px)')
            if metrics.get('tag_distance_passed') is False:
                reasons.append(f'{prefix}夹爪测距未通过')
            crossing_gaps = metrics.get('gripper_crossing_gaps') or ()
            if crossing_gaps:
                worst = max(crossing_gaps, key=lambda gap: gap['missing_frames'])
                reasons.append(
                    f'{prefix}夹爪长缺口跨越开闭阈值（缺 {worst["missing_frames"]} 帧 / '
                    f'{worst["duration_s"]:.2f}s，插值切换时刻未知）'
                )
            span = _finite(metrics.get('gripper_closure_span'))
            if span is not None and span < SUSPICIOUS_MIN_GRIPPER_SPAN:
                reasons.append(f'{prefix}夹爪无明显开合 (幅度 {span:.2f})')
        if reasons:
            suspicious.append(dict(name=row['name'], reasons=reasons))
    return suspicious


def _aggregate(tasks: list[dict]) -> tuple[dict, dict]:
    excluded_count = sum(1 for row in tasks if row.get('excluded'))
    active_tasks = [row for row in tasks if not row.get('excluded')]
    counts = Counter(row['status'] for row in active_tasks)
    if excluded_count:
        counts['excluded'] = excluded_count
    successful = [row for row in active_tasks if row['status'] in SUCCESS_STATUSES]
    published = [row for row in successful if row['quality'] is not None]
    durations = [row['duration_s'] for row in published if row['duration_s'] is not None]
    total_duration = sum(durations, 0.)
    overview = dict(total=len(tasks), succeeded=len(successful), by_status=dict(counts),
                    excluded=excluded_count,
                    local_fallback=sum(counts[key] for key in _LOCAL_STATUSES),
                    failed=sum(counts[key] for key in FAILED_STATUSES),
                    pending=sum(counts[key] for key in PENDING_STATUSES), invalid=counts['invalid'],
                    by_backend=dict(Counter(row['backend'] for row in published)),
                    fallback_count=sum(row['fallback'] for row in published),
                    trimmed_count=sum(row['trimmed'] for row in published),
                    total_duration_s=total_duration,
                    mean_duration_s=total_duration / len(durations) if durations else None)

    samples = list(_arm_samples(tasks))
    metrics = dict(
        poster_rms_px=_metric_stats([(label, values['poster_rms_px']) for _, label, values in samples
                                     if values['poster_status'] == 'fused'], extremum='max'),
    )
    for key, extremum in (('longest_position_support_gap_s', 'max'), ('position_supported_fraction', 'min'),
                          ('visual_constraint_fraction', 'min')):
        metrics[key] = _metric_stats([(label, values[key]) for _, label, values in samples], extremum=extremum)
    distance = [(task['name'], label, values) for task, label, values in samples
                if values['tag_distance_passed'] is not None]
    metrics['tag_distance'] = None
    if distance:
        metrics['tag_distance'] = dict(
            total_arms=len(distance),
            passed_arms=sum(values['tag_distance_passed'] is True for _, _, values in distance),
            failed_tasks=list(dict.fromkeys(name for name, _, values in distance if not values['tag_distance_passed'])),
            valid_fraction=_metric_stats([(label, values['tag_distance_valid_fraction'])
                                           for _, label, values in distance], extremum='min'),
        )
    return overview, metrics


def build_batch_summary(
    batch: Path,
    *,
    run_items: list[dict] | None = None,
    full_batch_requested: bool = False,
    elapsed_s: float | None = None,
    batch_error: str | None = None,
) -> dict:
    batch = batch.expanduser().resolve()
    identity = dict(task=batch.parent.name, kit=None, arms=[], backend_mode=None, instruction='')
    if layout.metadata(batch, 'manifest.yaml').is_file():
        try:
            session = read_batch(layout.manifest(batch, 'manifest.yaml'))
            identity.update(task=session.scene.name, kit=session.kit['id'], arms=list(session.expected_arms),
                            backend_mode=session.scene.reconstruction_mode)
        except ITEM_FAILURES:
            pass
    try:
        identity['instruction'] = read_collection(batch)[2]['instruction']
    except ITEM_FAILURES:
        pass
    try:
        map_status = status.batch_maps(batch)
    except ITEM_FAILURES as error:
        map_status = dict(map_status='invalid', reason=str(error))

    items = run_items or []
    task_items = [item for item in items if item.get('path') and Path(item['path']).resolve() != batch]
    by_path = {Path(item['path']).resolve(): item for item in task_items}
    by_name = {item['name']: item for item in task_items if item.get('name')}
    try:
        excluded_takes = read_excluded_takes(batch)
    except ValueError:
        excluded_takes = {}
    paths = sorted(episode_paths([batch]), key=lambda path: layout.owner(path).name)
    tasks = [_task_record(batch, path, by_path.get(path.resolve(), by_name.get(layout.owner(path).name)),
                          exclusion=excluded_takes.get(layout.owner(path).name))
             for path in paths]
    overview, metrics = _aggregate(tasks)
    elapsed = _finite(elapsed_s)
    last_run = dict(generated_at=datetime.now().astimezone().isoformat(timespec='seconds'),
                    scope='full_batch' if full_batch_requested else 'partial',
                    elapsed_s=round(elapsed, 3) if elapsed is not None else None,
                    items_total=len(items), by_status=dict(Counter(item['status'] for item in items)),
                    batch_error=batch_error)
    if not full_batch_requested:
        last_run['touched_tasks'] = list(by_name)
    failures = [{key: row[key] for key in ('name', 'status', 'reason', 'log_path')}
                for row in tasks if not row.get('excluded') and row['status'] not in SUCCESS_STATUSES]
    suspicious_takes = collect_suspicious_takes(tasks)
    return _json_finite(dict(kind=BATCH_SUMMARY_KIND, schema_version=BATCH_SUMMARY_SCHEMA_VERSION,
                             batch=batch.name, batch_path=str(batch), **identity, code_revision=git_revision(),
                             map=map_status, last_run=last_run, overview=overview, metrics=metrics,
                             failures=failures, suspicious_takes=suspicious_takes, takes=tasks))


def _distribution(stats: dict, spec: str, unit: str, *, percentile: bool | None = None) -> str:
    def show(value):
        return '—' if value is None else f'{value:{spec}}{unit}'

    if stats.get('count', 0) == 1:
        if 'p95' in stats:
            return f'{show(stats["max"])}（{stats["max_task"]}）'
        return f'{show(stats["min"])}（{stats["min_task"]}）'

    show_percentile = (stats.get('count', 0) >= PERCENTILE_MIN_SAMPLES) if percentile is None else percentile
    parts = [f'中位 {show(stats["median"])}']
    if 'p95' in stats:
        if show_percentile:
            parts.append(f'P95 {show(stats["p95"])}')
        parts.append(f'最大 {show(stats["max"])}（{stats["max_task"]}）')
    else:
        if show_percentile:
            parts.append(f'P05 {show(stats["p05"])}')
        parts.append(f'最低 {show(stats["min"])}（{stats["min_task"]}）')
    return ' · '.join(parts)


def _localization_label(row: dict) -> str:
    match row.get('backend'):
        case 'poster_vio':
            return '自然特征定位'
        case 'poster_independent' | 'independent':
            return '本段 ORB 地图定位'
        case 'scene_map':
            return '场景地图定位'
        case _:
            return '视觉定位'


def _short_localization_label(row: dict) -> str:
    match row.get('backend'):
        case 'poster_independent' | 'independent':
            return 'ORB '
        case 'scene_map':
            return '场景地图'
        case _:
            return '视觉'


def _quality_lines(summary: dict) -> list[str]:
    metrics = summary['metrics']
    limits = acceptance_limits()
    lines = []
    samples = list(_arm_samples(summary['takes']))

    poster_gap_pairs = [(task_label, values['longest_position_support_gap_s'])
                        for _, task_label, values in samples if values['poster_status'] == 'fused']
    if poster_gap := _metric_stats(poster_gap_pairs, extremum='max'):
        lines.append(
            f'定位最长缺口（含海报）：{_distribution(poster_gap, ".2f", "s")}  [上限 {limits["poster_gap_s"]:g}s]'
        )
    if rms := metrics['poster_rms_px']:
        lines.append(
            f'海报重投影误差：{_distribution(rms, ".2f", " px")}  [上限 {limits["poster_rms_px"]:g} px]'
        )

    # 逐帧定位后端（ORB / 场景地图）展示定位覆盖率与最长缺口；
    # poster_vio 采用关键帧抽稀 + holdout，不以逐帧占比展示，以免误导。
    by_backend: dict[str, dict[str, list]] = {}
    for row, task_label, values in samples:
        if row.get('backend') == 'poster_vio':
            continue
        groups = by_backend.setdefault(row['backend'], {})
        groups.setdefault(_localization_label(row), []).append((task_label, values))
    for groups in by_backend.values():
        for source, pairs in groups.items():
            coverage = _metric_stats([(label, data['visual_constraint_fraction']) for label, data in pairs], extremum='min')
            gap = _metric_stats([(label, data['longest_visual_gap_s']) for label, data in pairs], extremum='max')
            if coverage:
                lines.append(f'{source}覆盖率：{_distribution(coverage, ".1%", "", percentile=False)}')
            if gap:
                lines.append(f'{source}最长缺口：{_distribution(gap, ".2f", "s", percentile=False)}')

    if distance := metrics['tag_distance']:
        label = f'夹爪测距：{distance["passed_arms"]}/{distance["total_arms"]} 手通过'
        if valid := distance['valid_fraction']:
            label += ' · 有效帧率 ' + _distribution(valid, '.1%', '')
        if distance.get('failed_tasks'):
            label += ' · 未通过 ' + '、'.join(distance['failed_tasks'])
        label += f'  [下限 {limits["tag_min_valid"]:.0%}]'
        lines.append(label)
    if summary['overview']['trimmed_count']:
        lines.append(f'首尾裁剪：{summary["overview"]["trimmed_count"]} 条任务触发裁剪')
    return lines or ['暂无可汇总的质量指标']


def _arm_values(arms: dict, key: str, spec: str, unit: str, *, dual: bool) -> str:
    return '/'.join(f'{arm_label(arm)[0] + " " if dual else ""}{value:{spec}}{unit}'
                    for arm, data in arms.items() if (value := data[key]) is not None)


def _task_lines(row: dict) -> list[str]:
    backend = row.get('backend') or '—'
    status_text = _STATUS_LABELS.get(row['status'], row['status'])
    if row.get('excluded'):
        status_text = f'已排除（原状态：{status_text}）' if row['status'] in SUCCESS_STATUSES else '已排除'
    fields = [row['name'], status_text, backend]
    if row.get('excluded'):
        if reason := ' '.join((row.get('excluded_reason') or '').split()):
            fields.append(reason if len(reason) <= 120 else reason[:119] + '…')
        return [' · '.join(fields)]
    if row['status'] not in SUCCESS_STATUSES:
        if row['log_path']:
            fields.append(f'日志 {row["log_path"]}')
        reason = ' '.join(row['reason'].split())
        if reason:
            fields.append(reason if len(reason) <= 120 else reason[:119] + '…')
        return [' · '.join(fields)]

    if row.get('fallback'):
        fields[-1] += '（回退）'
    if (duration := row.get('duration_s')) is not None:
        fields.append(f'{duration:.2f}s')
    if row.get('trimmed'):
        fields.append('已裁剪')
    arms = (row['quality'] or {}).get('arms', {})
    poster_arms = {arm: data for arm, data in arms.items() if data['poster_status'] == 'fused'}
    dual = len(arms) > 1
    if poster_arms:
        if gap := _arm_values(poster_arms, 'longest_position_support_gap_s', '.2f', 's', dual=dual):
            fields.append(f'定位缺口 {gap}')
        if row.get('backend') != 'poster_vio':
            if coverage := _arm_values(arms, 'visual_constraint_fraction', '.1%', '', dual=dual):
                fields.append(f'{_short_localization_label(row)}覆盖 {coverage}')
        if rms := _arm_values(poster_arms, 'poster_rms_px', '.2f', ' px', dual=dual):
            fields.append(f'海报 {rms}')
    else:
        if coverage := _arm_values(arms, 'visual_constraint_fraction', '.1%', '', dual=dual):
            fields.append(f'{_short_localization_label(row)}覆盖 {coverage}')
        if gap := _arm_values(arms, 'longest_visual_gap_s', '.2f', 's', dual=dual):
            fields.append(f'定位缺口 {gap}')
    if distance := _arm_values(arms, 'tag_distance_valid_fraction', '.1%', '', dual=dual):
        failed = any(data.get('tag_distance_passed') is False for data in arms.values())
        fields.append(f'夹爪 未通过（{distance}）' if failed else f'夹爪 {distance}')
    return [' · '.join(fields)]


def format_batch_report(summary: dict) -> str:
    last = summary['last_run']
    overview = summary['overview']
    hands = '、'.join(map(arm_label, summary['arms'])) or '—'
    scope = '整批运行' if last['scope'] == 'full_batch' else f'部分更新 {last["items_total"]} 项'
    run_counts = '、'.join(f'{_STATUS_LABELS.get(key, key)} {value}' for key, value in last['by_status'].items())
    elapsed = f' · 耗时 {format_duration(last["elapsed_s"])}' if last['elapsed_s'] is not None else ''
    touched = ' · 涉及 ' + '、'.join(last['touched_tasks']) if last.get('touched_tasks') else ''
    revision = summary['code_revision']
    code = (revision['commit'] or '—')[:7] + ('（dirty）' if revision['dirty'] else '')
    lines = [
        f'批次总结：{summary["task"]}/{summary["batch"]}',
        f'更新时间：{last["generated_at"]}',
        f'套件与手：{summary["kit"] or "—"} · {hands} · 默认后端 {summary["backend_mode"] or "—"}',
        f'指令：{summary["instruction"] or "—"}',
        f'本次运行：{scope}' + (f'（{run_counts}）' if run_counts else '') + elapsed + touched,
        f'代码版本：{code}',
    ]
    if last['batch_error']:
        lines.append(f'本次批次错误：{last["batch_error"]}')
    backends = '、'.join(f'{name} {count}' for name, count in overview['by_backend'].items()) or '—'
    excluded_summary = f' · 已排除 {overview["excluded"]}' if overview.get('excluded') else ''
    lines += [
        '', '[整体总览]',
        f'任务总数：{overview["total"]} · 成功 {overview["succeeded"]} · 失败 {overview["failed"]}'
        f' · 待处理 {overview["pending"]} · 无效 {overview["invalid"]}{excluded_summary}',
        f'后端分布：{backends}（回退 {overview["fallback_count"]}，局部 {overview["local_fallback"]}）',
    ]
    if overview['mean_duration_s'] is not None:
        lines.append(f'有效时长：合计 {overview["total_duration_s"]:.1f}s · 平均 {overview["mean_duration_s"]:.2f}s/条')
    maps = summary['map']
    if maps.get('version') or maps.get('map_epochs'):
        epoch_maps = (maps.get('map_epochs') or {}).get('map_status', [])
        epochs = '、'.join(f'{item["epoch"]} {item["map_version"] or "待建图"}' for item in epoch_maps)
        lines.append(f'场景地图：{maps.get("version") or "默认地图尚未绑定"}' + (f' · {epochs}' if epochs else ''))

    lines.extend(('', '[质量总览（已发布任务）]', *_quality_lines(summary)))

    failures = summary['failures']
    if failures:
        lines += ['', f'[失败与异常任务（{len(failures)}）]']
        for row in failures:
            lines.append(f'- {row["name"]} [{row["status"]}] {row["reason"]}'.rstrip())
            if row['log_path']:
                lines.append(f'  日志：{row["log_path"]}')
    suspicious = summary.get('suspicious_takes') or []
    if suspicious:
        lines += ['', f'[建议人工抽检（{len(suspicious)}）]']
        for item in suspicious:
            lines.append(f'- {item["name"]}：{"；".join(item["reasons"])}')
    tasks = summary['takes']
    lines.extend(('', f'[Take 明细（{len(tasks)}）]'))
    for task in tasks:
        lines.extend(_task_lines(task))
    lines.extend(('', '说明：以上为流水线内部自检指标（完整分项见 .pipeline/summary.json），物理绝对精度需另行实测。'))
    return '\n'.join(lines)


def write_batch_summary(
    batch: Path,
    *,
    run_items: list[dict] | None = None,
    full_batch_requested: bool = False,
    elapsed_s: float | None = None,
    batch_error: str | None = None,
) -> Path | None:
    batch = batch.expanduser().resolve()
    if not layout.is_batch(batch) or not layout.internal(batch).is_dir():
        return None
    with layout.locked(batch, blocking=True):
        summary = build_batch_summary(batch, run_items=run_items, full_batch_requested=full_batch_requested,
                                      elapsed_s=elapsed_s, batch_error=batch_error)
        text = format_batch_report(summary)
        write_json(layout.metadata(batch, SUMMARY_JSON_NAME), summary)
        text_path = layout.metadata(batch, SUMMARY_TEXT_NAME)
        with atomic_file(text_path) as temporary:
            temporary.write_text(text + '\n', encoding='utf-8')
        link = batch / SUMMARY_TEXT_NAME
        publish_link(text_path, link, target_is_directory=False)
    return link
