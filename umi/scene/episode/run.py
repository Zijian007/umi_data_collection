"""执行一次任务并保留该次运行的证据。"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from umi.core.arms import arm_label
from umi.devices import camera_selection
from umi.infra import provenance as artifact_identity
from umi.infra.execution import daemon_map
from umi.infra.files import write_json
from umi.infra.terminal import Console, display_path, format_duration
from umi.perception.orb.slam import validate_engines
from umi.reconstruction.backend_result import BackendResult, FusedTrajectory
from umi.scene.maps import binding, versions
from umi.scene.models import Episode, EpisodeRunResult, SceneExecutionOptions
from umi.scene.episode import measurements, routing
from umi.scene.episode import publish as output
from umi.scene.episode.inputs import preflight
from umi.scene.episode.inputs import prepare as recordings
from umi.scene.episode.inputs import sync as synchronization
from umi.scene.episode.inputs.prepare import ResolvedInputs, EpisodeInputs
from umi.scene.episode.reuse import (
    current_auto_identity,
    episode_inputs,
    publication_inputs,
    result_reuse_identity,
    reuse_episode,
)
from umi.store import layout, retention, runs
from umi.store.cache import CacheAudit
from umi.store.coordinates import OutputCoordinates
from umi.store.layout import locked


def run_episode(episode: Episode, requested_map: str | None, batch_map: binding.BatchMap | None, *,
                console: Console, options: SceneExecutionOptions,
                parallel_arms: bool = True, show_header: bool = True) -> EpisodeRunResult:
    force, cores, dry_run = options.force, options.cores, options.dry_run
    check_recordings, verbose = options.check_recordings, options.verbose
    task_started = time.monotonic()
    name = episode.root.name
    task_console = console.child(recording=f'{episode.session.root.name}/{name}')
    # 先记录准备阶段，只有实际创建运行时才把它写入本次审计日志。
    preparation_log: list[str] = []
    prepare_console = task_console.child(line_sink=preparation_log.append)
    hands = '双手' if len(episode.expected_arms) > 1 else arm_label(episode.expected_arms[0])
    prepare_console.write(f'{hands} · {episode.scene.reconstruction_mode}', state='开始', visible=show_header)
    episode, sync_cache_status, sync_cache_reason = resolve_synchronization(
        episode, prepare_console, force=force, dry_run=dry_run)
    video_offsets_s = episode.offsets()
    check_report = preflight_recordings(
        episode, prepare_console, enabled=check_recordings, dry_run=dry_run, verbose=verbose,
        preparation_log=preparation_log)

    with nullcontext() if dry_run else locked(episode.root):
        resolved = resolve_inputs(
            episode, prepare_console, map_version=requested_map, batch_map=batch_map, dry_run=dry_run,
            cores=cores, force=force, video_offsets_s=video_offsets_s, check_report=check_report,
            synchronization_audit=(sync_cache_status, sync_cache_reason),
        )
        episode = resolved.episode
        if dry_run:
            return dict(status='planned', inputs=resolved.identity, output=str(episode.output),
                        synchronization=episode.synchronization, **backend_preview(episode, force=force))

        identify_previous = (
            (lambda old: current_auto_identity(resolved, old))
            if episode.scene.reconstruction_mode == 'auto' else None
        )
        reused = reuse_episode(episode, resolved.identity, force=force, identify_previous=identify_previous)
        if reused is not None:
            backend = reused.get('backend')
            if backend:
                label = {'independent': '独立局部'}.get(backend, backend)
                suffix = '（回退）' if reused.get('fallback') else ''
                task_console.write(f'已复用匹配的轨迹结果 · {label}{suffix}', state='复用')
            else:
                task_console.write('已复用匹配的轨迹结果', state='复用')
            return reused

        if episode.scene.reconstruction_mode not in ('auto', 'poster_vio'):
            validate_engines(dict(os.environ))
        return _run_prepared_take(resolved, task_console, cores=cores,
                                  parallel_arms=parallel_arms, task_started=task_started, verbose=verbose,
                                  preparation_log=preparation_log)



def backend_preview(episode: Episode, *, force=False) -> dict:
    plan = {'recompute': True} if force else {}
    if episode.scene.reconstruction_mode != 'auto':
        plan['backend'] = episode.scene.reconstruction_mode
        if force and episode.scene.reconstruction_mode == 'scene_map':
            plan['scene_map'] = dict(preparation='first_candidate', selection=episode.map_selection)
        return plan
    order = episode.scene.auto_order
    return dict(**plan, auto_order=list(order), scene_map=dict(
        preparation=('disabled' if 'scene_map' not in order else
                     'first_candidate' if order[0] == 'scene_map' else 'on_fallback'),
        selection=episode.map_selection))



def resolve_synchronization(episode, task_console: Console, *, force: bool, dry_run: bool):
    """Resolve audio-auto offsets and return the cache audit status."""
    if episode.synchronization.get('method') != 'audio_auto':
        if len(episode.expected_arms) > 1:
            method = episode.synchronization['method']
            strategy = {'manual': '人工偏移', 'assumed_simultaneous': '假设同时开录'}.get(method, method)
            offsets = synchronization.format_offsets(episode.synchronization['offsets_s'])
            confirmed = '已确认' if episode.synchronization['confirmed'] else '待确认'
            task_console.write(f'{strategy} · {offsets} · {confirmed}', state='同步')
        return episode, 'not_applicable', '任务未启用 audio_auto'

    sync_path = layout.metadata(episode.root, 'sync.json')
    algorithm = episode.synchronization['algorithm']
    with nullcontext() if dry_run else locked(episode.root):
        resolved, reused = synchronization.resolve_audio_sync(
            episode.recordings, sync_path, algorithm=algorithm, force=force, dry_run=dry_run,
            on_estimate=lambda: task_console.write(f'{algorithm} 音频偏移', state='同步中'))
    task_console.write(
        f'{algorithm}{"（复用）" if reused else ""} · {synchronization.format_offsets(resolved["offsets_s"])} · '
        f'{synchronization.format_audio_evidence(resolved)}', state='同步',
    )
    status = 'reused' if reused else 'computed'
    reason = f'sync.json 的原片和 {algorithm} 算法匹配' if reused else f'已估计 {algorithm} 音频偏移'
    return replace(episode, synchronization=resolved), status, reason



def preflight_recordings(episode: Episode, task_console: Console, *, enabled: bool,
                         dry_run: bool, verbose: bool = False,
                         preparation_log: Sequence[str] = ()) -> preflight.EpisodeCheckReport | None:
    """Report recording warnings and reject hard failures before taking the run lock."""
    check_report = None
    if enabled:
        with task_console.heartbeat('检查原片与 IMU'):
            check_report = preflight.check_episode(episode)
        if not check_report.passed:
            _reject_preflight(episode, check_report, task_console, dry_run=dry_run, preparation_log=preparation_log)
        task_console.write('原片检查通过', state='预检')
        for arm, report in check_report.videos.items():
            for check in report.checks:
                if check.status in ('WARN', 'UNKNOWN'):
                    hand = arm_label(arm)
                    if check.name == 'initial_static' and check.status == 'WARN':
                        task_console.write(f'{hand} · 开头静止不足（仅记录，不影响 poster_vio 求解）',
                                           state='提醒', visible=verbose)
                    elif check.name == 'exposure' and check.status == 'WARN':
                        task_console.write(f'{hand} · {check.message}', state='提醒', force_visible=True)
                    else:
                        task_console.write(f'{hand} · {check.message}', state='提醒')
    else:
        task_console.write('已跳过原片预检', state='预检')
    return check_report



def _display_log_path(episode_root: Path, audit_log: Path) -> str:
    public = episode_root / 'run.log'
    try:
        if public.is_file() and public.resolve() == audit_log.resolve():
            return display_path(public, follow_symlinks=False)
    except (OSError, RuntimeError):
        pass
    return display_path(audit_log)


def _reject_preflight(episode: Episode, check_report, task_console: Console, *, dry_run: bool,
                      preparation_log: Sequence[str] = ()):
    """原片预检未通过：留下预检现场（非预览）后拒绝该任务。"""
    message = '原片检查未通过：' + '；'.join(check_report.reasons)
    if not dry_run:
        with locked(episode.root):
            run_dir = runs.new_directory(episode.root)
            write_json(run_dir / 'preflight_report.json', asdict(check_report))
            identity = dict(episode=artifact_identity.file_hash(episode.path),
                            session=artifact_identity.file_hash(episode.session.path),
                            preflight=asdict(check_report))
            audit = runs.RunAudit(episode.root, session=episode.session.root.name,
                             input_identity=identity, run_directory=run_dir)
            for line in preparation_log:
                audit.write_line(line)
            task_console.child(line_sink=audit.write_line).write(message, state='预检', visible=False)
            audit.event('preflight', status='rejected', reasons=check_report.reasons)
            retained = runs.record_failure(episode, run_dir, message, status='rejected_preflight',
                identity=identity)
            audit.finish('rejected_preflight', error=preflight.RecordingCheckError(message))
            retention.after_task(episode.root)
            task_console.write(
                f'日志 {_display_log_path(episode.root, audit.directory / "run.log")} · '
                f'预检报告 {display_path(retained / "evidence/preflight_report.json")}', state='诊断', force_visible=True)
    raise preflight.RecordingCheckError(message)



def resolve_inputs(episode: Episode, task_console: Console, *, map_version: str | None,
                   batch_map: binding.BatchMap | None, dry_run: bool, cores: str,
                   video_offsets_s: dict[str, float], check_report: preflight.EpisodeCheckReport | None,
                   synchronization_audit: tuple[str, str], force=False) -> ResolvedInputs:
    """Select task inputs. Auto only resolves a map when its candidate is reached."""
    if batch_map is not None and batch_map.requested != map_version:
        raise ValueError('批量运行中的任务需要不同地图版本，请按地图版本分组运行')
    mode = episode.scene.reconstruction_mode
    map_selection = binding.MapSelection.without_map()
    if mode == 'scene_map' and not (dry_run and (force or (episode.map_selection or {}).get('status') == 'pending')):
        episode, map_selection = binding.select_map(episode, map_version,
            batch_map=batch_map, dry_run=dry_run, cores=cores, force=force)
    map_manifest = map_selection.manifest
    scene = episode.scene
    camera_mode = 'shared_front' if mode == 'auto' and scene.auto_order[0] != 'scene_map' else scene.mode
    cameras = recordings.select_task_cameras(episode, camera_mode)
    if map_manifest is not None:
        versions.validate_map_calibrations(cameras, map_manifest)
        binding.require_map_views(scene, cameras, map_manifest)
    input_identity = episode_inputs(episode, cameras, map_manifest)
    if mode != 'auto':
        input_identity['reuse_identity'] = result_reuse_identity(episode, input_identity, (mode,))

    map_text = (f'地图 {map_manifest["frame_id"]}' if map_manifest is not None else
                '到达 scene_map 时准备地图' if mode == 'auto' and 'scene_map' in scene.auto_order else '无地图模式')
    camera_text = ' · '.join(f'{arm_label(arm)} {camera.serial}' for arm, camera in cameras.items())
    task_console.write(f'{map_text} · 相机 {camera_text}', state='输入就绪')
    return ResolvedInputs(episode=episode, cameras=cameras, map_selection=map_selection,
                          identity=input_identity, video_offsets_s=video_offsets_s,
                          check_report=check_report, synchronization_audit=synchronization_audit,
                          batch_map=batch_map, requested_map=map_version, force=force)



def _prepare_take_recordings(
    episode,
    cameras,
    video_offsets_s,
    *,
    work_dir: Path,
    cores: str,
    parallel_arms: bool,
    cache_audit,
    audit: runs.RunAudit,
    run_console: Console,
):
    audit.event('stage_started', stage='prepare_recordings')
    run_console.write('准备录像和时间轴', step=(1, 3))
    arm_cpu_sets = recordings.arm_cores(tuple(episode.recordings), cores, parallel=parallel_arms)
    with run_console.heartbeat('准备录像和时间轴', step=(1, 3)):
        prepared = recordings.prepare_episode_recordings(
            episode,
            cameras,
            video_offsets_s,
            work_dir=work_dir,
            cores=cores,
            arm_cores=arm_cpu_sets,
            cache_audit=cache_audit,
            console=run_console,
        )
    run_console.write(_recordings_summary(prepared, video_offsets_s), step=(1, 3), state='完成')
    audit.event('stage_finished', stage='prepare_recordings')
    return prepared, arm_cpu_sets


def _estimate_take_tracks(
    resolved: ResolvedInputs,
    episode,
    prepared_recordings,
    arm_cpu_sets,
    *,
    run_dir: Path,
    work_dir: Path,
    cores: str,
    cache_audit,
    audit: runs.RunAudit,
    run_console: Console,
):
    audit.event('stage_started', stage='estimate_tracks')
    task_inputs = EpisodeInputs(
        episode,
        prepared_recordings,
        resolved.video_offsets_s,
        run_dir,
        arm_cpu_sets,
        cache_audit,
        run_console,
        work_directory=work_dir,
    )
    partials: list[routing.PartialCandidate] = []
    with run_console.heartbeat('轨迹重建', step=(2, 3)):
        try:
            candidate = routing.choose(task_inputs, resolved, audit=audit, cores=cores, partials=partials)
            selected = publication_inputs(resolved, candidate)
        finally:
            for diagnostic in partials:
                try:
                    write_backend_result(
                        diagnostic.task, diagnostic.result, parallel=bool(diagnostic.task.arm_cpu_sets)
                    )
                except Exception as error:
                    diagnostic.error.add_note(f'保留已求解手的诊断轨迹失败：{error}')
        arm_execution = materialize_candidate(candidate, run_dir)
    audit.update_input_identity(selected.identity)
    run_console.write(_backend_summary(arm_execution, episode.scene.reconstruction_mode), step=(2, 3), state='完成')
    audit.event('stage_finished', stage='estimate_tracks')
    return selected, arm_execution


def _record_run_failure(
    failed: ResolvedInputs,
    run_dir: Path,
    *,
    status: str,
    reason: str,
    error: BaseException,
    audit: runs.RunAudit,
    audit_log: Path,
    run_console: Console,
    task_console: Console,
) -> None:
    run_console.write(f'{reason} · 日志 {display_path(audit_log)}', state='诊断', visible=False)
    runs.record_failure(failed.episode, run_dir, reason, identity=failed.identity, status=status, error=error)
    audit.finish(status, error=error)
    task_console.write(f'{reason} · 日志 {_display_log_path(failed.episode.root, audit_log)}',
                       state='诊断', force_visible=True)


def _run_prepared_take(resolved: ResolvedInputs, task_console: Console, *, cores: str,
                       parallel_arms: bool, task_started: float, verbose: bool = False,
                       preparation_log: Sequence[str] = ()) -> EpisodeRunResult:
    """Freeze assets and run reconstruction while the caller holds the task lock."""
    episode = resolved.episode
    mode = episode.scene.reconstruction_mode
    active = resolved
    sync_cache_status, sync_cache_reason = resolved.synchronization_audit
    check_record = asdict(resolved.check_report) if resolved.check_report is not None else None

    run_dir = runs.new_directory(episode.root)
    # 解码产物从缓存链接到运行期工作目录，结束即删；发布结果只保留自包含文件。
    work_dir = run_dir / 'work'
    started, started_at = time.monotonic(), time.time()
    published = selected = None
    cache_audit = _create_cache_audit(episode, resolved.cameras, sync_cache_status, sync_cache_reason)
    audit = runs.RunAudit(episode.root, session=episode.session.root.name,
                          input_identity=resolved.identity, run_directory=run_dir)
    for line in preparation_log:
        audit.write_line(line)
    audit_log = audit.directory / 'run.log'
    run_console = task_console.child(line_sink=audit.write_line, event_sink=audit.event)
    audit.event('stage_started', stage='isolated_run')
    audit.event(
        'inputs_resolved',
        mode=mode,
        map_directory=resolved.map_selection.directory,
        map_version=(resolved.map_selection.manifest or {}).get('version'),
        synchronization_status=sync_cache_status,
        synchronization_reason=sync_cache_reason,
        preflight=check_record,
    )

    try:
        if check_record is not None:
            write_json(run_dir / 'preflight_report.json', check_record)

        cameras = camera_selection.snapshot_cameras(resolved.cameras, run_dir, share_identical=True)
        episode = _freeze_tag_layout(episode, run_dir, resolved.identity)
        active = replace(active, episode=episode, cameras=cameras)

        prepared_recordings, arm_cpu_sets = _prepare_take_recordings(
            episode, cameras, resolved.video_offsets_s,
            work_dir=work_dir, cores=cores, parallel_arms=parallel_arms,
            cache_audit=cache_audit, audit=audit, run_console=run_console,
        )
        selected, arm_execution = _estimate_take_tracks(
            resolved, episode, prepared_recordings, arm_cpu_sets,
            run_dir=run_dir, work_dir=work_dir, cores=cores,
            cache_audit=cache_audit, audit=audit, run_console=run_console,
        )

        audit.event('stage_started', stage='publish')
        run_console.write('发布轨迹和报告', step=(3, 3))
        published = output.publish_episode(
            selected, result=arm_execution, run_dir=run_dir,
            cache_audit=cache_audit, preflight=check_record, started=started,
        )
        is_local = published.is_local
        result_path = published.output
        audit.event('stage_finished', stage='publish', output=result_path)
        elapsed_s = time.monotonic() - task_started
        selected_backend = 'independent' if is_local else arm_execution.coordinates.backend
        backend_note = ('独立局部' if is_local else selected_backend) + ('（回退）' if arm_execution.evidence.get('fallback') else '')
        run_console.write(
            f'{"局部轨迹已发布" if is_local else "轨迹已发布"} · {backend_note} · {format_duration(elapsed_s)}',
            step=(3, 3), state='完成')
        audit.finish('ok', output=result_path)
        if verbose or arm_execution.evidence.get('fallback'):
            task_console.write(_display_log_path(episode.root, audit_log), state='日志',
                               force_visible=bool(arm_execution.evidence.get('fallback')))
    except KeyboardInterrupt as error:
        _record_run_failure(
            selected if selected is not None else active, run_dir,
            status='interrupted', reason='处理被用户中断', error=error,
            audit=audit, audit_log=audit_log, run_console=run_console, task_console=task_console,
        )
        raise
    except Exception as error:
        _record_run_failure(
            selected if selected is not None else active, run_dir,
            status='failed', reason=str(error), error=error,
            audit=audit, audit_log=audit_log, run_console=run_console, task_console=task_console,
        )
        raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        retention.after_task(episode.root, used_since=started_at if published is not None else None)

    return dict(
        status='local_ok' if is_local else 'ok',
        output=str(result_path),
        frame_id=arm_execution.coordinates.frame_id,
        common_interval_s=published.common_interval_s,
        synchronization=selected.episode.synchronization,
        quality=published.quality,
        backend='independent' if is_local else arm_execution.coordinates.backend,
        fallback=bool(arm_execution.evidence.get('fallback')),
        elapsed_s=round(elapsed_s, 3),
    )



def materialize_candidate(candidate: routing.SelectedCandidate, run_dir: Path) -> output.EpisodeOutput:
    task = candidate.inputs.task
    try:
        written = write_backend_result(task, candidate.result, parallel=bool(task.arm_cpu_sets))
        interval = output.write_bimanual_trajectory(written.tracks, task.directory)
        if task.directory != run_dir:
            output.adopt_attempt(task.directory, run_dir)
        attempts = routing.record_materialization(candidate)
    except Exception as error:
        try:
            routing.record_materialization(candidate, error=error)
        except Exception as audit_error:
            error.add_note(f'保存后端失败诊断失败：{audit_error}')
        raise
    evidence = dict(written.evidence)
    if candidate.trim is not None:
        evidence['recording_trim'] = candidate.trim
    if attempts:
        evidence['attempts'] = attempts
        if candidate.fallback:
            evidence['fallback'] = dict(candidate.fallback, attempts=attempts)
    return replace(written, evidence=evidence, common_interval_s=interval)


def write_backend_result(inputs: EpisodeInputs, result: BackendResult, *, parallel=False) -> output.EpisodeOutput:
    for arm, trajectory in result.trajectories.items():
        times = result.video_times_s[arm]
        if (len(trajectory.T_reference_imu) != len(times)
                or not np.array_equal(times, inputs.recordings[arm].video_times_s)):
            raise ValueError(f'{arm} 重建结果与候选录像时间轴不一致')

    # Write arms after the backend has accepted their shared coordinate frame.
    def write(arm):
        return arm, write_arm_result(inputs, arm, result.trajectories[arm], result.coordinates)

    arms = tuple(result.trajectories)
    written = daemon_map(write, arms) if parallel else map(write, arms)
    tracks, tag_distance_reports = {}, {}
    for arm, (track, tag_distance) in written:
        tracks[arm] = track
        if tag_distance is not None:
            tag_distance_reports[arm] = tag_distance
    return output.EpisodeOutput(tracks, tag_distance_reports, result.coordinates, result.evidence)


def write_arm_result(inputs: EpisodeInputs, arm: str, fusion_result: FusedTrajectory, coordinates: OutputCoordinates):
    """Write one solved arm and return its track plus measurement reports."""
    episode = inputs.episode
    scene = episode.scene
    recording = inputs.recordings[arm]
    video_offset_s = inputs.offsets_s[arm]
    directory = inputs.directory / arm
    measured = measurements.measure(episode, arm, recording, video_offset_s, console=inputs.console)
    track = output.write_arm_trajectory(
        recording, fusion_result, video_offset_s, coordinates.frame_id, directory,
        tag_distance=measured.tag_distance,
        localization_lenses=scene.localization_lenses(arm) if coordinates.uses_map else ('front',),
    )
    return (
        track,
        measured.tag_distance.report if measured.tag_distance is not None else None,
    )


def _recordings_summary(prepared_recordings: dict, video_offsets_s: dict) -> str:
    common_start, common_end = recordings.shared_interval(prepared_recordings, video_offsets_s)
    return (' · '.join(
                f'{arm_label(arm)} {len(recording.video_times_s)} 帧（{recording.video_times_s[-1] - recording.video_times_s[0]:.2f}s）'
                for arm, recording in prepared_recordings.items())
            + f' · {"共同时间" if len(prepared_recordings) > 1 else "时间范围"} {common_start:.2f}–{common_end:.2f}s')



def _backend_summary(arm_execution, mode: str) -> str:
    """终端一行：实际使用的后端（auto 时为选中者）、输出坐标及是否回退。"""
    backend_names = sorted({
        track.metadata.get('fusion', {}).get('reconstruction_backend')
        for track in arm_execution.tracks.values()
        if track.metadata.get('fusion', {}).get('reconstruction_backend')
    })
    selected = arm_execution.coordinates.backend or mode
    backend_text = ('独立局部重建' if arm_execution.coordinates.scope == 'local'
                    else ', '.join(backend_names) or selected)
    fallback_text = ' · 已回退' if arm_execution.evidence.get('fallback') else ''
    return f'{backend_text}{fallback_text}'



def _create_cache_audit(episode: Episode, cameras: dict, sync_status: str, sync_reason: str) -> CacheAudit:
    """记录本次任务不经阶段缓存、但需要审计来源的输入：同步、标定与法兰外参。"""
    audit = CacheAudit()
    audit.record(stage='synchronization', key=artifact_identity.canonical_hash(episode.synchronization),
                  path=str(layout.metadata(episode.root, 'sync.json')),
                  status=sync_status, reason=sync_reason)
    for arm, camera in cameras.items():
        audit.record(stage='calibration',
                      key=artifact_identity.canonical_hash(camera.trajectory_identity()),
                      path=str(camera.selected.assets.camera_json), status='reused',
                      reason='registry 不可变标定版本已固定到本次任务快照')
        if 'flange_camera' not in camera.files:
            audit.record(stage='flange_camera', key=f'{arm}:none', path='', status='not_applicable',
                          reason='套件未配置相机–法兰外参资产')
    return audit



def _freeze_tag_layout(episode: Episode, run_dir: Path, input_identity: dict) -> Episode:
    """把海报布局冻结进运行目录并核对身份；之后的计算只引用这份 JSON 副本。"""
    if episode.scene.tag_layout is None:
        return episode
    from umi.perception.poster.layout import freeze as freeze_poster_layout
    frozen_layout = run_dir / 'devices/environment_poster.json'
    board = freeze_poster_layout(episode.scene.tag_layout, frozen_layout)
    if board.asset_hash != input_identity['environment_tags']['asset_hash']:
        raise ValueError('海报布局在预检后发生变化，请重新运行')
    return replace(episode, session=replace(episode.session,
                   scene=replace(episode.scene, tag_layout=frozen_layout)))

