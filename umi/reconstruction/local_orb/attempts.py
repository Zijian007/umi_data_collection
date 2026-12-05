"""视觉与 IMU 重建的阅读入口。

镜头视频已准备好。每次尝试依次：建图 -> 在每张图中定位并合并 -> IMU 融合。
质量不理想时重做这一整轮；视频只读共用。算法命令与参数沿用原实现。
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from umi.config import parameter_models
from umi.core.geometry import imu_from_camera
from umi.devices.calibration_assets import read_basalt
from umi.infra.execution import ProcessingError, write_error_log
from umi.infra.files import write_json
from umi.infra.provenance import canonical_hash, file_hash
from umi.infra.terminal import Console, display_path
from umi.perception.orb import slam
from umi.perception.orb.install import orb_capabilities, orb_executable
from umi.perception.orb.settings import slam_settings_text
from umi.perception.orb.slam import LensLocalization
from umi.perception.video.lens import LensVideo, prepare_lens_settings
from umi.perception.video.recording import RecordingData
from umi.reconstruction.estimation.constraint_quality import assess_reconstruction
from umi.reconstruction.estimation.models import AttemptResult, FusionArtifacts, ReconstructionContext, ReconstructionSettings
from umi.reconstruction.local_orb import fusion_runner


class FusionQualityRejection(ProcessingError):
    """融合求解器已输出结构化的质量拒绝证据。"""

    def __init__(self, stage, reason, *, return_code=4, diagnostic=None):
        super().__init__(stage, reason, return_code=return_code)
        self.diagnostic = diagnostic


class RepeatedAlignmentFailure(FusionQualityRejection):
    """本次运行中，完全相同的融合输入已被确定性初始化拒绝。"""


class RepeatedUsableFusion(RuntimeError):
    def __init__(self, previous_attempt: int):
        super().__init__(f'融合输入与已通过验收的第 {previous_attempt} 次完全相同')
        self.previous_attempt = previous_attempt


def run_attempts(videos: tuple[LensVideo, ...], run_inputs: RecordingData,
                 context: ReconstructionContext, *, recording_name: str,
                 require_poster_support: bool = False, progress_console: Console | None = None) -> AttemptResult:
    """管理重试与选择；单轮具体阶段顺序见 run_attempt()。"""
    active = progress_console or console
    if any(video.lens == 'rear' for video in videos) and context.settings.rear_q_ic is None:
        raise ValueError('双镜头 ORB 重建需要环境镜头标定')
    tries, last_stage = [], None
    best: tuple[int, FusionArtifacts] | None = None
    quality_only = True
    alignment_failures = {}
    failure_signatures = set()
    usable_inputs = {} if require_poster_support else None
    front_gyro_rotations = _prepare_mapping_gyro(run_inputs, context)
    retry = context.parameters.segment_engine.retry
    for number in range(1, retry.maximum_tries + 1):
        directory = context.paths.attempt(number)
        directory.mkdir(parents=True, exist_ok=True)
        quality, return_code, reason = None, 0, None
        repeated, repeat_of_attempt, signature = False, None, None
        try:
            fusion = run_attempt(videos, run_inputs, context, directory, recording_name=recording_name, attempt=number,
                                 alignment_failures=alignment_failures,
                                 front_gyro_rotations=front_gyro_rotations, usable_inputs=usable_inputs,
                                 progress_console=active)
            quality = assess_try(fusion, retry, context.parameters.shared.poster,
                                 tag_fusion_enabled=context.tag_fusion_enabled,
                                 maximum_position_support_gap_s=context.maximum_position_support_gap_s,
                                 require_poster_support=require_poster_support)
        except RepeatedUsableFusion as duplicate:
            repeat_of_attempt = duplicate.previous_attempt
            active.write(f'{duplicate}，跳过融合并停止重试', recording=Path(recording_name).stem,
                          attempt=number, state='停止重试')
        except Exception as error:
            quality_only &= isinstance(error, FusionQualityRejection)
            last_stage = error.stage if isinstance(error, ProcessingError) else '轨迹重建'
            return_code = error.return_code if isinstance(error, ProcessingError) else 1
            reason = str(error)
            repeated = isinstance(error, RepeatedAlignmentFailure)
            diagnostic = getattr(error, 'diagnostic', None)
            signature = _failure_signature(diagnostic)
            if signature is not None:
                repeated |= signature in failure_signatures
                failure_signatures.add(signature)
            write_error_log(directory / 'stage_error.log', error)
        finally:
            # 每个命令保留独立原始日志；runner_tryN 汇总阶段进度及失败原因。
            log = directory / 'logs/run.txt'
            text = log.read_text(encoding='utf-8', errors='replace') if log.is_file() else ''
            (context.paths.logs / f'runner_try{number}.log').write_text(
                text + (f'{last_stage}: {reason}\n' if reason else ''), encoding='utf-8')
        try_entry = {'try': number, 'rc': return_code}
        if quality:
            try_entry.update(quality)
        if reason:
            try_entry.update({'failed_stage': last_stage, 'reason': reason})
        tries.append(try_entry)
        if repeat_of_attempt is not None:
            try_entry.update(status='skipped', repeat_of_attempt=repeat_of_attempt,
                             stop_reason='identical_usable_fusion_inputs')
            break
        if repeated:
            stop_reason = 'identical_poster_failure' if signature is not None else 'identical_alignment_inputs'
            try_entry['stop_reason'] = stop_reason
            active.write(
                f'{reason}；结构化诊断与上一轮完全一致，停止重试',
                recording=Path(recording_name).stem, attempt=number, state='停止重试')
            break
        if quality is not None and quality['usable']:
            if usable_inputs is not None and fusion.input_identity is not None:
                usable_inputs[fusion.input_identity] = number
            if best is None or try_key(quality) < try_key(tries[best[0] - 1]):
                best = number, fusion
        if quality is not None and not quality['suspicious']:
            break
        if number < retry.maximum_tries:
            retry_reason = f'{last_stage}: {reason}' if reason else quality.get('reason') or (
                f"{quality['placements']} 个独立地图放置，自然视觉位置覆盖 {100 * quality['full_fraction']:.0f}%"
                + (f"，共同位置支持最大缺口 {quality['maximum_position_support_gap_s']:.3f} s"
                   if quality.get('coverage_basis') == 'visual_and_poster' else '')
            )
            active.write(f'{retry_reason}；重新执行建图、定位与融合', recording=Path(recording_name).stem, attempt=number, state='重试')
    if best is None:
        last = tries[-1]
        reason = f'{len(tries)} 次重建均失败（最后退出码 {last["rc"]}）：{last.get("reason")}'
        return AttemptResult(tries, None, None, reason, last.get('failed_stage', last_stage) or '重建质量检查',
                             quality_rejected=quality_only)
    number, fusion = best
    return AttemptResult(tries, number, context.paths.attempt(number), fusion=fusion)


def _prepare_mapping_gyro(run_inputs: RecordingData, context: ReconstructionContext) -> Path | None:
    from umi.reconstruction.local_orb.fusion_io import read_imu_video_clock, read_video_times
    from umi.reconstruction.estimation.inertial import camera_gyro_rotations

    settings = context.settings
    audit = context.paths.logs / 'mapping_gyro.json'
    if run_inputs.times_csv is None:
        write_json(audit, dict(status='missing_exposure_times'))
        return None
    if not orb_capabilities(settings.engine.directory, settings.lens.environment).get('gyro_aided_mapping'):
        write_json(audit, dict(status='driver_unavailable'))
        return None
    try:
        times = read_video_times(run_inputs.times_csv)
        imu = read_imu_video_clock(run_inputs.imu_csv, int(settings.time_offset_ns))
        if len(times) != context.frame_count:
            raise ValueError('原片时间表和前镜头视频帧数不一致')
        calibration = read_basalt(settings.camera_json)
        rotations, bias = camera_gyro_rotations(times, imu, imu_from_camera(calibration)[:3, :3], context.parameters.fusion)
    except (OSError, ValueError, KeyError) as error:
        write_json(audit, dict(status='unavailable', reason=str(error)))
        return None
    path = context.paths.debug / 'front_mapping_gyro.txt'
    np.savetxt(path, rotations, fmt=['%d', '%d'] + ['%.10g'] * 4)
    write_json(audit, dict(status='prepared', frames=len(rotations), segments=int(rotations[-1, 1]) + 1,
                           gyro_bias_rad_s=bias.tolist()))
    return path


def run_attempt(videos: tuple[LensVideo, ...], run_inputs: RecordingData, context: ReconstructionContext,
                directory: Path, *, recording_name: str, attempt: int, alignment_failures=None,
                front_gyro_rotations: Path | None = None, usable_inputs=None,
                progress_console: Console | None = None) -> FusionArtifacts:
    """一轮完整重建。阶段产物显式传递，不从目录反推执行到了哪一步。"""
    _start_run(directory, context, recording_name)
    recording = Path(recording_name).stem
    active = progress_console or console

    def report(message: str) -> None:
        active.write(message, recording=recording, attempt=attempt)

    stage = '建图'
    status = 'failed'
    try:
        report(stage)
        orb_context = context.orb_context()
        maps = slam.build_maps(videos, orb_context, directory, front_gyro_rotations=front_gyro_rotations)

        stage = '逐图定位与合并'
        report(stage)
        localization = slam.relocalize_all_maps(maps, orb_context, directory)

        stage = 'IMU 融合'
        fusion = fuse_visual_imu(localization, run_inputs, context, directory, alignment_failures=alignment_failures,
                                 progress=report, usable_inputs=usable_inputs)
        status = 'ok'
        slam.append_run(directory, f'UMI_DONE {_utc_time()} trajectory={fusion.trajectory}')
        return fusion
    except RepeatedUsableFusion as duplicate:
        status = 'skipped'
        slam.append_run(directory, str(duplicate))
        raise
    except ProcessingError:
        raise
    except Exception as error:
        raise ProcessingError(stage, str(error)) from error
    finally:
        record = json.loads((directory / 'logs/run.json').read_text())
        record.update(status=status, finished_at=_utc_time())
        write_json(directory / 'logs/run.json', record)


def _failure_signature(diagnostic: dict | None) -> str | None:
    evidence = diagnostic or {}
    code = evidence.get('code')
    if code == 'NO_USABLE_LENS':
        # The poster seed uses the fixed IMU and tag observations. Ignore
        # the changing ORB segments when that same initialization fails again.
        if reason := (evidence.get('poster_initialization') or {}).get('reason'):
            return canonical_hash(dict(code=code, poster_initialization=reason))
        return canonical_hash(evidence)
    if code == 'POSTER_GEOMETRY_FAILURE':
        return canonical_hash(evidence)
    return None


def _format_alignment_cause(evidence: dict) -> str:
    cause = evidence.get('message') or (evidence.get('poster_initialization') or {}).get('reason')
    if cause:
        return str(cause)
    reasons = []
    for lens in (evidence.get('lenses') or {}).values():
        status = lens.get('status')
        if lens.get('usable') is True or status in ('usable', 'ok', 'accepted', 'available'):
            continue
        if reason := lens.get('reason') or status:
            reasons.append(str(reason))
    return '；'.join(dict.fromkeys(reasons))


def fuse_visual_imu(localization: tuple[LensLocalization, ...], run_inputs: RecordingData,
                    context: ReconstructionContext, directory: Path, *, alignment_failures=None,
                    progress: Callable[[str], None] | None = None,
                    usable_inputs: dict[str, int] | None = None) -> FusionArtifacts:
    """逐帧视觉定位 + 同一录像 IMU -> 米制、重力对齐的 IMU 世界位姿。"""
    settings = context.settings
    frames = {item.lens: item.frames_csv for item in localization}
    if 'rear' in frames and (settings.rear_q_ic is None or settings.rear_lever is None):
        raise ValueError('双镜头视觉惯性融合需要环境镜头标定')
    request = fusion_runner.FusionRequest(
        rear_frames=frames.get('rear', frames['front']), front_frames=frames['front'], imu_csv=run_inputs.imu_csv,
        offset_ns=int(settings.time_offset_ns),
        rear_quaternion_xyzw=settings.rear_q_ic or (0., 0., 0., 1.),
        rear_lever_m=settings.rear_lever or (0., 0., 0.),
        output=directory / 'fuse', calibration=settings.camera_json, parameters=settings.parameters_file,
        times=run_inputs.times_csv, poster=settings.poster_manifest,
        use_rear='rear' in frames,
        tag_fusion_enabled=context.tag_fusion_enabled,
        maximum_position_support_gap_s=context.maximum_position_support_gap_s,
        correct_poster_clock=context.correct_poster_clock,
        confirm_zupt_visually=context.confirm_zupt_visually)
    log = directory / 'logs/fuse.log'
    # Match inputs only within one run_attempts call. Worker timeouts or crashes do not populate either ledger.
    assets = dict(imu=run_inputs.imu_csv, calibration=settings.camera_json,
                  parameters=settings.parameters_file, **frames)
    if run_inputs.times_csv is not None:
        assets['times'] = run_inputs.times_csv
    if settings.poster_manifest is not None:
        assets['poster'] = settings.poster_manifest
    identity = canonical_hash(dict(assets={name: file_hash(path) for name, path in assets.items()},
                                   use_rear='rear' in frames,
                                   tag_fusion_enabled=context.tag_fusion_enabled,
                                   maximum_position_support_gap_s=context.maximum_position_support_gap_s,
                                   offset=settings.time_offset_ns, rear_q=settings.rear_q_ic, rear_lever=settings.rear_lever))
    if usable_inputs is not None and identity in usable_inputs:
        raise RepeatedUsableFusion(usable_inputs[identity])
    if alignment_failures is not None and identity in alignment_failures:
        previous = alignment_failures[identity]
        previous_path, cause = previous if isinstance(previous, tuple) else (previous, '')
        cause_suffix = f'：{cause}' if cause else ''
        reason = (f'尺度/重力初始化仍未通过（与前次输入相同，跳过重复求解{cause_suffix}）；'
                  f'诊断：{display_path(previous_path)}')
        log.write_text(reason + '\n', encoding='utf-8')
        raise RepeatedAlignmentFailure('IMU 融合', reason, return_code=4)
    try:
        if progress is not None:
            progress('IMU 融合')
        solved = fusion_runner.execute(request, log=log, environment=settings.lens.environment, cores=context.cores,
                                       progress=progress)
    except fusion_runner.FusionFailed as failure:
        evidence = failure.diagnostic or {}
        if evidence.get('code') == 'POSTER_GEOMETRY_FAILURE':
            raise FusionQualityRejection(
                'IMU 融合',
                f'{evidence.get("message", "海报几何检查失败")}；诊断：{failure.path}',
                diagnostic=evidence) from failure
        if evidence.get('code') == 'NO_USABLE_LENS':
            cause = _format_alignment_cause(evidence)
            if alignment_failures is not None:
                alignment_failures[identity] = (failure.path, cause)
            reason = cause if '尺度' in cause else '尺度/重力初始化未通过' + (f'（{cause}）' if cause else '')
            raise FusionQualityRejection('IMU 融合', f'{reason}；诊断：{display_path(failure.path)}',
                                         diagnostic=evidence) from failure
        raise ProcessingError('IMU 融合', f'{failure}；日志：{log}', return_code=4) from failure
    fusion = FusionArtifacts(directory / 'fuse/traj_tum.txt', directory / 'fuse/fuse_info.json', solved, identity)
    if not fusion.trajectory.is_file() or fusion.trajectory.stat().st_size == 0:
        raise ProcessingError('IMU 融合', f'未生成 IMU 轨迹；日志：{log}', return_code=4)
    slam.append_run(directory, 'fuse rc=0')
    return fusion


def _utc_time() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _asset_hash(path: Path) -> str:
    return file_hash(path)[:16] if path.is_file() else 'unknown'


def _start_run(directory: Path, context: ReconstructionContext, recording_name: str) -> None:
    logs = directory / 'logs'
    logs.mkdir()
    settings = context.settings
    mode, started_at = 'handheld', _utc_time()
    binaries = {'front_setting': _asset_hash(settings.lens.front_settings),
                'cam_imu_offset_ns': settings.time_offset_ns,
                'x3_mono_slam': _asset_hash(orb_executable(settings.engine.directory)),
                'libORB_SLAM3.so': _asset_hash(settings.engine.directory / 'lib/libORB_SLAM3.so')}
    lines = [f'UMI_START {started_at} insv={recording_name} frames={context.frame_count} mode={mode} cores={context.cores or "all"}',
             f'front_setting {binaries["front_setting"]} cam_imu_offset_ns {binaries["cam_imu_offset_ns"]}',
             f'x3_mono_slam {binaries["x3_mono_slam"]} lib {binaries["libORB_SLAM3.so"]}']
    (logs / 'run.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(logs / 'run.json', dict(kind='umi_reconstruction_run', schema_version=1,
        status='running', started_at=started_at, recording=recording_name, frames=context.frame_count,
        mode=mode, cores=context.cores, binaries=binaries))


def assess_try(fusion: FusionArtifacts, parameters: parameter_models.SegmentEngineRetryParameters,
               poster_parameters: parameter_models.SharedPosterParameters, *,
               tag_fusion_enabled: bool = False,
               maximum_position_support_gap_s: float | None = None,
               require_poster_support: bool = False) -> dict:
    """Associate rejected fusion evidence with the corresponding attempt artifact."""
    result = fusion.result
    try:
        return assess_reconstruction(result.evidence, result.video_times_s, parameters, poster_parameters,
                                     tag_fusion_enabled=tag_fusion_enabled,
                                     maximum_position_support_gap_s=maximum_position_support_gap_s,
                                     require_poster_support=require_poster_support)
    except Exception as error:
        raise ProcessingError('重建质量检查', f'无法读取融合质量指标：{error}；指标文件：{fusion.quality_report}') from error


def try_key(q: dict) -> tuple:
    fraction = (q.get('position_support_fraction', q['full_fraction'])
                if q.get('coverage_basis') == 'visual_and_poster' else q['full_fraction'])
    return (q['placements'], not q.get('position_coverage_passed', True), -fraction, -q['full_fraction'])


__all__ = [
    "console",
    "reconstruction_settings",
]

console = Console("轨迹")


def reconstruction_settings(environment: dict[str, str], *, camera_json: Path, front_mask: Path,
                            output: Path, parameters: parameter_models.ReconstructionParameters,
                            rear_measurement: dict | None = None) -> ReconstructionSettings:
    """Validate engines, then combine explicit measurements and algorithm settings."""
    camera = read_basalt(camera_json)
    engine = slam.validate_engines(environment)
    lens_settings = {'front': slam_settings_text(camera, parameters)}
    if rear_measurement is not None:
        lens_settings['rear'] = slam_settings_text(rear_measurement, parameters)
    lens = prepare_lens_settings(environment, lens_settings=lens_settings,
        front_mask=front_mask, output=output, video=parameters.recording.video)
    parameters_file = output / 'parameters.json'
    parameters_file.write_text(json.dumps(parameters.record()), encoding='utf-8')
    rear_q_ic, rear_lever = None, None
    if rear_measurement is not None:
        rear_q_ic = tuple(rear_measurement['q_xyzw'])
        rear_lever = tuple(np.linalg.inv(imu_from_camera(rear_measurement))[:3, 3])
    return ReconstructionSettings(
        lens=lens, engine=engine, parameters_file=parameters_file,
        camera_json=camera_json, time_offset_ns=str(camera['cam_time_offset_ns']),
        rear_q_ic=rear_q_ic, rear_lever=rear_lever,
    )
