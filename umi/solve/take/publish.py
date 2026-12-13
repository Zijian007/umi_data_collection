"""场景轨迹写入、结果发布与复用。"""

from __future__ import annotations

import csv
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from umi.core.arms import arm_label
from umi.core.frame import geometry_record
from umi.core.geometry import (
    camera_from_flange,
    flange_frame_definition,
    imu_from_camera,
    relative_pose_series,
    resample_pose_series,
)
from umi.infra import provenance as artifact_identity
from umi.infra.files import write_json
from umi.perception.gripper.distance import TagDistanceResult, normalize_gripper_closure
from umi.reconstruction.estimation.constraint_quality import position_support, support_timing_diagnostics
from umi.reconstruction.backend_result import FusedTrajectory
from umi.store import runs
from umi.store.coordinates import OutputCoordinates

from umi.solve.models import Take
from umi.reconstruction.prepare_recording import PreparedRecording
from umi.store.task_results import (
    quality_summary,
    read_coordinates,
    recording_identity,
    scene_result_fields,
)

if TYPE_CHECKING:
    from umi.solve.maps.binding import BatchMap, MapSelection


@dataclass(frozen=True)
class PublicationInputs:
    episode: Take
    identity: dict
    video_offsets_s: dict[str, float]
    map_selection: MapSelection
    batch_map: BatchMap | None
    map_attempt_episode: Take | None


@dataclass(frozen=True)
class EpisodeOutput:
    """各手发布轨迹、测量和实际输出坐标。"""
    tracks: dict[str, ArmTrajectory]
    tag_distance_reports: dict[str, dict]
    coordinates: OutputCoordinates
    evidence: dict = field(default_factory=dict)
    common_interval_s: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class PublicationResult:
    output: Path
    is_local: bool
    common_interval_s: list[float]
    quality: dict


@dataclass(frozen=True)
class ArmTrajectory:
    """可供双手对齐与元数据写入直接使用的单手结果。"""
    episode_times_s: np.ndarray
    T_reference_flange: np.ndarray
    frame_id: str
    flange_frame: dict
    metadata: dict = field(default_factory=dict)


def _verify_frozen_inputs(episode, input_identity: dict, *, batch_map, map_attempt_episode=None) -> None:
    """Reject publication if source inputs changed after reconstruction started."""
    current_recordings = {
        arm: recording_identity(video, relative_to=episode.session.root)
        for arm, video in episode.recordings.items()
    }
    if input_identity['recordings'] != current_recordings:
        raise ValueError('任务期间录像发生变化，拒绝发布')

    if episode.scene.reconstruction_mode == 'scene_map' or input_identity.get('auto_map_attempted'):
        from umi.solve.maps.epochs import map_epoch_identity

        current_epoch_plan = map_epoch_identity(map_attempt_episode or episode, selected_only='auto_order' in input_identity
                                               or input_identity.get('selected_epoch_identity', False))
        if input_identity.get('map_epoch_plan_sha256') != current_epoch_plan:
            raise ValueError('地图 epoch 清单在任务期间发生变化，拒绝发布')

    if batch_map is not None:
        batch_map.validate(check_configuration=False)


def _display_map(selection: MapSelection, coordinates: OutputCoordinates, mode: str) -> Path | None:
    if not coordinates.uses_map:
        return None
    if mode == 'auto':
        artifact_identity.validate_assets(selection.directory, selection.manifest['assets'])
    return selection.directory / 'map.json'


def publish_episode(resolved: PublicationInputs, *, result: EpisodeOutput,
                    run_dir: Path, cache_audit, preflight: dict | None,
                    started: float) -> PublicationResult:
    """Write reports, atomically publish the result, and record task state."""
    episode, input_identity = resolved.episode, resolved.identity
    common_interval_s = result.common_interval_s
    elapsed_s = time.monotonic() - started
    map_path = _display_map(resolved.map_selection, result.coordinates, episode.scene.reconstruction_mode)
    _verify_frozen_inputs(
        episode,
        input_identity,
        batch_map=resolved.batch_map,
        map_attempt_episode=resolved.map_attempt_episode,
    )
    quality = quality_summary({arm: track.metadata for arm, track in result.tracks.items()},
                              result.coordinates, common_interval_s)
    write_diagnostics(run_dir, result.tracks, cache_audit, resolved.map_selection.directory)
    write_episode_result(
        episode,
        result.tracks,
        run_dir,
        common_interval_s=common_interval_s,
        coordinates=result.coordinates,
        evidence=result.evidence,
        input_identity=input_identity,
        video_offsets_s=resolved.video_offsets_s,
        elapsed_s=elapsed_s,
        map_path=map_path,
        preflight=preflight,
        tag_distance=result.tag_distance_reports,
    )

    is_local = result.coordinates.scope == 'local'
    output = runs.commit_result(episode, run_dir, local=is_local)
    return PublicationResult(output=output, is_local=is_local, common_interval_s=common_interval_s, quality=quality)


def write_diagnostics(directory: Path, tracks: dict[str, ArmTrajectory],
                      cache_audit, map_directory: Path | None) -> None:
    """Write full solver evidence once, beside the published package."""
    poster_vio_quality = 'poster_vio/quality.json'
    has_poster_vio_quality = (directory / poster_vio_quality).is_file()
    duplicated = {'frame_provenance'}
    if has_poster_vio_quality:
        duplicated.update(('poster_vio', 'poster_vio_quality'))
    arms = {}
    for arm, track in tracks.items():
        metadata = track.metadata
        fusion = {key: value for key, value in metadata['fusion'].items() if key not in duplicated}
        if has_poster_vio_quality and 'environment_poster' in fusion:
            fusion['environment_poster'] = {
                key: value for key, value in fusion['environment_poster'].items() if key != 'final_reprojection_metrics'}
        arms[arm] = dict(fusion=fusion, localization=metadata.get('localization', {}),
                         frames=f'{arm}/details/frames.csv')
    write_json(directory / 'diagnostics.json', dict(
        schema_version=1, arms=arms,
        cache=dict(task=cache_audit.snapshot() if cache_audit is not None else [],
                   map_manifest=os.path.relpath(map_directory / 'manifest.json', directory / 'evidence')
                   if map_directory is not None else None),
        **({'poster_vio_quality': poster_vio_quality} if has_poster_vio_quality else {}),
    ))


def _published_arm_metadata(metadata: dict) -> dict:
    """Keep playback and quality evidence in the manifest as small summaries."""
    fusion = metadata['fusion']
    keys = ('reconstruction_backend', 'scene_map_priors_used', 'actual_error', 'maximum_visual_gap_s',
            'maximum_position_support_gap_s', 'visual_consistency_rms_m')
    summary = {key: fusion[key] for key in keys if key in fusion}
    if 'independent' in fusion:
        summary['independent'] = {key: fusion['independent'][key]
                                  for key in ('maximum_position_support_gap_s',) if key in fusion['independent']}
    poster = fusion.get('environment_poster')
    if isinstance(poster, dict):
        summary['environment_poster'] = {key: poster[key] for key in ('status', 'final_reprojection_rms_px')
                                         if key in poster}
        if 'position_support' in poster:
            summary['environment_poster']['position_support'] = {
                key: value for key, value in poster['position_support'].items() if key != 'frames'}
    return {**{key: value for key, value in metadata.items() if key not in ('fusion', 'localization')},
            'fusion': summary}


def _format_episode_report(episode: Take, tracks: dict[str, ArmTrajectory], *,
                           common_interval_s: list[float], coordinates: OutputCoordinates, evidence: dict,
                           video_offsets_s: dict[str, float], preflight: dict | None,
                           tag_distance: dict) -> str:
    """Summarize the evidence needed for human review of a published task."""
    local = coordinates.scope == 'local'
    poster_frame = coordinates.scope == 'task_poster'
    backend = '独立局部重建' if local else coordinates.backend
    if evidence.get('fallback'):
        backend = f'{backend}（回退）'
    scope = ('本录像局部米制坐标' if local else
             '任务海报米制坐标' if poster_frame else '共享场景米制坐标')
    scope += '（海报平面 +Z 垂直长边）' if poster_frame else '（+Z 朝上）'
    start, end = common_interval_s
    lines = [
        f'任务：{episode.session.name}/{episode.root.name}',
        f'重建：{backend} · {scope}',
        f'指令：{episode.instruction or "未填写"}',
        f'共同有效时间：{start:.2f}–{end:.2f} s',
    ]
    sync = episode.synchronization
    method = sync['method']
    if method != 'single_camera':
        strategy = {'audio_auto': '自动音频', 'manual': '人工偏移',
                    'assumed_simultaneous': '假设同时开录'}[method]
        if method == 'audio_auto' and sync.get('algorithm'):
            algorithm = sync['algorithm']
            if fallback := sync.get('fallback'):
                algorithm += f' → {fallback["algorithm"]}'
            strategy += f'（{algorithm}）'
        status = '已确认' if sync['confirmed'] else '待确认'
        offsets = '，'.join(f'{arm_label(arm)} {value:+.3f} s' for arm, value in video_offsets_s.items())
        lines.append(f'同步：{strategy} · {status} · {offsets}')
    if method != 'audio_auto' and sync['note'].strip():
        lines.append(f'同步依据：{sync["note"]}')
    if local:
        lines.append(f'共享场景失败原因：{evidence["fallback"]["shared_failure"]}')

    checks = '跳过' if preflight is None else 'PASS' if preflight['passed'] else 'FAIL'
    lines.append(f'原片检查：{checks}')
    if preflight is not None:
        for arm, video in preflight.get('videos', {}).items():
            lines.extend(f'{arm_label(arm)} [{check["status"]}] {check["message"]}'
                         for check in video['checks'] if check['status'] != 'PASS')
    trim = evidence.get('recording_trim')
    if trim is not None:
        intervals = []
        for arm, item in trim['arms'].items():
            first, last = item['kept_video_interval_s']
            intervals.append(f'{arm_label(arm)} {first:.3f}–{last:.3f} s')
        lines.append('首尾裁剪后保留：' + '，'.join(intervals))

    params = episode.scene.parameters
    is_poster_vio = coordinates.backend == 'poster_vio'
    default_gap_limit_s = (
        params.poster_vio.maximum_position_support_gap_s
        if is_poster_vio
        else params.poster_independent.maximum_position_support_gap_s
        if coordinates.backend == 'poster_independent'
        else params.poster.acceptance.maximum_position_support_gap_s
    )
    default_rms_limit_px = params.poster.acceptance.maximum_reprojection_rms_px
    for arm, track in tracks.items():
        metadata = track.metadata
        fusion = metadata['fusion']
        lines.extend([
            '',
            f'{arm_label(arm)}：{metadata["duration_s"]:.2f} s · 法兰路程 {metadata["path_length_m"]:.3f} m',
        ])
        if not is_poster_vio:
            visual = '场景地图定位' if coordinates.uses_map else '本录像视觉定位'
            lines.append(
                f'{visual} {metadata["constraint_fraction"]["full"]:.1%} · '
                f'最长定位缺口 {fusion["maximum_visual_gap_s"]:.3f} s'
            )
            if coordinates.uses_map:
                lines.append(f'视觉一致性 RMS {fusion["visual_consistency_rms_m"] * 1000:.2f} mm（内部指标）')
        poster = fusion.get('environment_poster')
        if poster is not None:
            arm_gap_limit_s = poster.get('effective_maximum_position_support_gap_s')
            if arm_gap_limit_s is None:
                arm_gap_limit_s = fusion.get('effective_maximum_position_support_gap_s', default_gap_limit_s)
            arm_rms_limit_px = poster.get('effective_maximum_reprojection_rms_px')
            if arm_rms_limit_px is None:
                arm_rms_limit_px = default_rms_limit_px
            if poster['status'] == 'fused':
                support_gap = fusion.get('maximum_position_support_gap_s')
                if support_gap is None:
                    support_gap = fusion.get('independent', {}).get('maximum_position_support_gap_s')
                if support_gap is not None:
                    lines.append(f'定位缺口（含海报）：最长 {support_gap:.3f} s（上限 {arm_gap_limit_s:g} s）')
                rms = poster.get('final_reprojection_rms_px')
                whitened_rms = poster.get('final_whitened_reprojection_rms_px')
                if whitened_rms is None:
                    whitened_rms = (poster.get('final_reprojection_metrics') or {}).get('whitened_rms_px')
                if rms is not None and whitened_rms is not None:
                    detail = f' · 重投影误差 {rms:.3f} px（白化 {whitened_rms:.3f} px，上限 {arm_rms_limit_px:g} px）'
                elif rms is not None:
                    detail = f' · 重投影误差 {rms:.3f} px（上限 {arm_rms_limit_px:g} px）'
                else:
                    detail = ''
                lines.append(f'环境海报：已融合{detail}')
            else:
                rms = poster.get('final_reprojection_rms_px')
                detail = f' · 重投影误差 {rms:.3f} px' if rms is not None else ''
                lines.append(f'环境海报：{poster["status"]}{detail}')
            if 'reason' in poster:
                lines.append(f'海报诊断：{poster["reason"]}')
        for lens, recovery in metadata.get('localization', {}).items():
            if recovery['added_frames']:
                lines.append(f'{lens} 反向定位补入 {recovery["added_frames"]} 帧')
        measurements = []
        if arm in tag_distance:
            distance = tag_distance[arm]
            text = f'有效帧 {distance["valid_fraction"]:.1%}'
            if not distance.get('acceptance', {}).get('passed', True):
                longest = distance['acceptance']['longest_missing_frames']
                text += f'（未通过测距验收，最长缺失 {longest} 帧）'
            measurements.append(text)
        if measurements:
            lines.append('夹爪测距：' + ' · '.join(measurements))
    lines.extend(['', '轨迹实际误差：未测量。', '结果清单见 take.json。'])
    return '\n'.join(lines) + '\n'


def write_episode_result(episode: Take, tracks: dict[str, ArmTrajectory], directory: Path, *,
                  common_interval_s: list[float], coordinates: OutputCoordinates, evidence: dict, input_identity: dict,
                  video_offsets_s: dict[str, float], elapsed_s: float, map_path: Path | None, preflight: dict | None,
                  tag_distance: dict | None = None) -> None:
    """写任务报告与资产清单，供发布阶段更新结果指针。"""
    local = coordinates.scope == 'local'
    if local and len(tracks) != 1:
        raise ValueError('局部回退只允许单手')
    if coordinates.uses_map != (map_path is not None):
        raise ValueError('轨迹坐标与地图来源不一致')
    report = _format_episode_report(
        episode, tracks, common_interval_s=common_interval_s, coordinates=coordinates, evidence=evidence,
        video_offsets_s=video_offsets_s, preflight=preflight,
        tag_distance=tag_distance or {},
    )
    published = runs.stage_result(directory, tuple(tracks), report)
    assets = artifact_identity.artifact_hashes(published, ('report.txt', *tracks, 'bimanual.csv'))
    evidence_root = directory / 'evidence'
    evidence_assets = artifact_identity.artifact_hashes(evidence_root, tuple(p.name for p in evidence_root.iterdir()))
    primary_times = tracks.get('left', next(iter(tracks.values()))).episode_times_s
    map_record = None if map_path is None else dict(
        path=os.path.relpath(map_path, directory), sha256=artifact_identity.file_hash(map_path),
        selection=episode.map_selection)
    metadata = dict(**scene_result_fields(coordinates, evidence, task_name=episode.scene.name,
                                         requested_mode=episode.scene.reconstruction_mode, map_record=map_record),
        code_revision=artifact_identity.git_revision(),
        status='local_ok' if local else 'ok', name=episode.root.name, session=episode.session.name,
        kit=dict(id=episode.session.kit['id'], arms={arm: episode.session.kit['arms'][arm] for arm in tracks}),
        arms={arm: arm for arm in tracks}, common_interval_s=common_interval_s,
        rows=int(np.count_nonzero((primary_times >= common_interval_s[0]) & (primary_times <= common_interval_s[1]))),
        instruction=episode.instruction, synchronization=episode.synchronization,
        inputs=input_identity, assets=assets, elapsed_s=elapsed_s, actual_error='not_measured',
        flange_frames={arm: track.flange_frame for arm, track in tracks.items()},
        arm_results={arm: _published_arm_metadata(track.metadata) for arm, track in tracks.items()},
        evidence_assets=evidence_assets, diagnostics='diagnostics.json', preflight=preflight)
    if tag_distance:
        metadata['tag_distance'] = tag_distance
    if episode.scene.overrides is not None:
        metadata['runtime_overrides'] = episode.scene.overrides.snapshot()
    read_coordinates(metadata)
    write_json(published / 'take.json', metadata)
    (directory / 'preflight_report.json').unlink(missing_ok=True)


def adopt_attempt(attempt: Path, run_dir: Path) -> None:
    """Move a materialized automatic candidate into the isolated task run."""
    for entry in attempt.iterdir():
        target = run_dir / entry.name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        entry.rename(target)
    attempt.rmdir()


def write_arm_trajectory(recording: PreparedRecording, result: FusedTrajectory,
              offset_s: float, frame_id: str, directory: Path,
              *, tag_distance: TagDistanceResult | None = None,
              localization_lenses: tuple[str, ...] = ('front',)) -> ArmTrajectory:
    directory.mkdir(parents=True, exist_ok=True)
    details = directory / 'details'
    details.mkdir(exist_ok=True)
    camera = recording.camera
    geometry = camera.selected.geometry
    if geometry is None:
        raise ValueError(f'相机 {camera.serial} 缺少实测法兰外参（flange_camera.json）')
    flange_frame = flange_frame_definition(geometry)
    flange_poses = result.T_reference_imu @ imu_from_camera(camera.measurements['front']) @ camera_from_flange(geometry)
    # The file uses the common video clock. The solve already handled the camera/IMU offset.
    times = recording.video_times_s + offset_s
    _write_pose_csv(directory / 'trajectory.csv', recording.video_times_s, times, flange_poses, tag_distance)
    support = position_support(recording.video_times_s, result.tracked,
                               result.evidence.get('environment_poster'))
    _write_frame_provenance(details / 'frames.csv', recording, result, times, support)
    front = recording.lens_video('front').path
    try:
        os.link(front, directory / 'front.mp4')
    except OSError:
        shutil.copy2(front, directory / 'front.mp4')
    metadata = _arm_metadata(directory, recording, result, times, flange_poses, support, tag_distance, localization_lenses)
    return ArmTrajectory(times, flange_poses, frame_id, flange_frame, metadata)


def _write_pose_csv(path, video_times, times, flange_poses, tag_distance):
    if tag_distance is not None and (len(tag_distance.samples.times_s) != len(times)
            or not np.allclose(tag_distance.samples.times_s, times, rtol=0, atol=1e-8)):
        raise ValueError('标签间距与轨迹时间轴不一致')
    distance_valid = tag_distance.samples.valid if tag_distance is not None else None
    closure = None
    if tag_distance is not None:
        closure = tag_distance.samples.closure
        if closure is None and 'closed_mm' in tag_distance.report and 'open_mm' in tag_distance.report:
            closure = np.where(
                distance_valid,
                normalize_gripper_closure(
                    tag_distance.samples.distance_mm,
                    closed_mm=tag_distance.report['closed_mm'],
                    open_mm=tag_distance.report['open_mm'],
                ),
                np.nan,
            )
    quaternions = Rotation.from_matrix(flange_poses[:, :3, :3]).as_quat()
    extra_headers = []
    if tag_distance is not None:
        extra_headers = ['tag_distance_mm', 'tag_distance_valid', 'tag_distance_source']
        if closure is not None:
            extra_headers.append('gripper_closure')
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['row', 't_video_s', 't_episode_s', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'] + extra_headers)
        for index, timestamp in enumerate(times):
            distance_columns = []
            if tag_distance is not None:
                valid = bool(distance_valid[index])
                distance_columns = [f'{tag_distance.samples.distance_mm[index]:.6f}' if valid else '',
                                    int(valid), str(tag_distance.samples.source[index])]
                if closure is not None:
                    distance_columns.append(f'{closure[index]:.6f}' if valid else '')
            writer.writerow([index, f'{video_times[index]:.9f}', f'{timestamp:.9f}',
                *[f'{value:.6f}' for value in flange_poses[index, :3, 3]],
                *[f'{value:.9f}' for value in quaternions[index]], *distance_columns])


def _write_frame_provenance(path, recording, result, times, support):
    frame_step = recording.parameters.video.frame_step
    support_fields = tuple(support)
    diag_fields = (
        'natural_front_count',
        'natural_rear_count',
        'natural_spatial_spread',
        'time_since_direct_support_s',
        'time_since_position_support_s',
        'position_support_gap_s',
        'quality_tier',
    )
    frame_fields = ('row', 'video_frame', 'source_video_frame', 't_video_s', 't_episode_s',
                    'constraint', 'visual_lens', 'visual_lenses', 'map_role', 'map_index',
                    'map_epoch', 'map_version', 'map_frame_id', 'front_lens_tracked',
                    *support_fields, 'position_source', *diag_fields)
    poster = result.evidence.get('environment_poster')
    timing = support_timing_diagnostics(recording.video_times_s, result.tracked, poster, support)
    since_direct = timing['time_since_direct_support_s']
    since_pos = timing['time_since_position_support_s']
    gap_pos = timing['position_support_gap_s']
    tiers = timing['quality_tier']
    with path.open('w') as stream:
        stream.write(','.join(frame_fields) + '\n')
        provenance = result.evidence.get('frame_provenance', [])
        for k, time in enumerate(times):
            source_frame = recording.source_frame_start + frame_step * k
            item = provenance[k] if k < len(provenance) else dict(
                constraint='full' if result.tracked[k] else 'imu', visual_lens=None,
                visual_lenses=[], map_role=None, map_index=None, map_epoch=None,
                map_version=None, map_frame_id=None)
            values = [item.get('constraint', 'full' if result.tracked[k] else 'imu'),
                      item.get('visual_lens') or '', '|'.join(item.get('visual_lenses') or []),
                      item.get('map_role') or '', item.get('map_index') if item.get('map_index') is not None else '',
                      item.get('map_epoch') or '', item.get('map_version') or '', item.get('map_frame_id') or '',
                      int(result.front_tracked[k])]
            flags = [int(support[field][k]) if support[field] is not None else '' for field in support_fields]
            visual = bool(result.tracked[k])
            tag = bool(support['poster_position_supported'][k]) if support['poster_position_supported'] is not None else None
            cross = bool(support['cross_position_supported'][k]) if support.get('cross_position_supported') is not None else False
            if tag is None:
                source = 'unknown'
            else:
                parts = []
                if visual:
                    parts.append('visual')
                if tag:
                    parts.append('poster')
                if cross:
                    parts.append('cross_arm')
                source = 'imu' if not parts else ('visual_and_poster' if parts == ['visual', 'poster'] else '_and_'.join(parts))
            nat_front = '' if item.get('natural_front_count') is None else str(int(item['natural_front_count']))
            nat_rear = '' if item.get('natural_rear_count') is None else str(int(item['natural_rear_count']))
            nat_spread = '' if item.get('natural_spatial_spread') is None else f'{float(item["natural_spatial_spread"]):.4f}'
            t_dir = '' if since_direct is None else f'{float(since_direct[k]):.4f}'
            t_pos = '' if since_pos is None else f'{float(since_pos[k]):.4f}'
            g_pos = '' if gap_pos is None else f'{float(gap_pos[k]):.4f}'
            tier = tiers[k] if k < len(tiers) else 'unknown'
            columns = [str(k), str(k), str(source_frame), f'{recording.video_times_s[k]:.9f}',
                       f'{time:.9f}', *map(str, values), *map(str, flags), source,
                       nat_front, nat_rear, nat_spread, t_dir, t_pos, g_pos, tier]
            stream.write(','.join(columns) + '\n')


def _arm_metadata(directory, recording, result, times, flange_poses, support, tag_distance, localization_lenses):
    camera = recording.camera
    geometry = camera.selected.geometry
    video_parameters = recording.parameters.video
    length = float(np.linalg.norm(np.diff(flange_poses[:, :3, 3], axis=0), axis=1).sum())
    metadata = dict(
        rows=len(times), duration_s=float(times[-1] - times[0]), path_length_m=length,
        constraint_fraction=dict(full=float(result.tracked.mean()), imu=float((~result.tracked).mean()), rot=0.),
        calibration_used=camera.selected.summary(),
        notes=[], fusion=result.evidence,
        measurements=camera.measurements, extrinsic_status=geometry.get('status'),
        T_camera_flange=geometry['T_camera_flange'],
        frame_geometry=geometry_record(video_parameters.size_px,
            mode='dual' if 'rear' in localization_lenses else 'shared_front', video=video_parameters))
    if tag_distance is not None and (assessment := tag_distance.report.get('acceptance')):
        metadata['tag_distance'] = dict(valid_fraction=tag_distance.report['valid_fraction'],
            **{name: assessment[name] for name in ('passed', 'longest_missing_frames', 'maximum_missing_frames')})
    if recording.source_frame_start:
        metadata['video_time_offset_s'] = float(times[0])
    poster = result.evidence.get('environment_poster')
    exact_events_s: dict[str, list[float]] = {}
    if isinstance(poster, dict) and poster.get('status') == 'fused':
        if poster.get('position_support_video_times_s') is not None:
            exact_events_s['poster_video_times_s'] = list(poster['position_support_video_times_s'])
        if poster.get('cross_position_support_video_times_s') is not None:
            exact_events_s['cross_video_times_s'] = list(poster['cross_position_support_video_times_s'])
    metadata['position_support'] = dict(
        association='nearest_output_time_cell_for_reporting_only',
        fractions={field: float(mask.mean()) if mask is not None else None for field, mask in support.items()},
        exact_events_s=exact_events_s,
        actual_error='not_measured')
    if poster is not None:
        rear = metadata['frame_geometry']['rear_lens']
        rear['used_for_localization'] = 'rear' in localization_lenses
        rear['used_for_poster_fusion'] = poster['status'] == 'fused'
        rear['used'] = rear['used_for_localization'] or rear['used_for_poster_fusion']
        rear['poster_coordinates'] = 'calibrated_1920'
    # Failed runs keep per-lens diagnostics; successful runs fold them into take.json.
    localization = {}
    for lens in camera.measurements:
        diagnostic = directory / f'localization_{lens}.json'
        if diagnostic.is_file():
            localization[lens] = json.loads(diagnostic.read_text())
            diagnostic.unlink()
    if localization:
        metadata['localization'] = localization
    return metadata


def write_bimanual_trajectory(tracks: dict[str, ArmTrajectory], directory: Path) -> list[float]:
    if len({track.frame_id for track in tracks.values()}) != 1:
        raise ValueError('双手轨迹必须使用同一个参考坐标系')
    start = max(track.episode_times_s[0] for track in tracks.values())
    end = min(track.episode_times_s[-1] for track in tracks.values())
    primary = tracks.get('left', next(iter(tracks.values()))).episode_times_s
    query = primary[(primary >= start) & (primary <= end)]
    if len(query) < 2:
        raise ValueError('任务录像没有足够共同有效时间，请检查原片完整性')
    if len(tracks) == 2:
        sampled = {arm: resample_pose_series(track.episode_times_s, track.T_reference_flange, query)
                   for arm, track in tracks.items()}
        with (directory / 'bimanual.csv').open('w') as stream:
            writer = csv.writer(stream)
            axes = ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
            writer.writerow(['t_episode_s'] + [f'{arm}_{axis}' for arm in ('left', 'right') for axis in axes]
                            + [f'left_flange_to_right_flange_{axis}' for axis in axes] + ['flange_distance_m'])
            quaternions = {arm: Rotation.from_matrix(poses[:, :3, :3]).as_quat() for arm, poses in sampled.items()}
            relative = relative_pose_series(sampled['left'], sampled['right'])
            relative_q = Rotation.from_matrix(relative[:, :3, :3]).as_quat()
            for k, time in enumerate(query):
                writer.writerow([f'{time:.9f}'] + [f'{v:.9f}' for arm in ('left', 'right')
                    for v in np.r_[sampled[arm][k, :3, 3], quaternions[arm][k]]]
                    + [f'{v:.9f}' for v in np.r_[relative[k, :3, 3], relative_q[k], np.linalg.norm(relative[k, :3, 3])]])
    return [float(query[0]), float(query[-1])]
