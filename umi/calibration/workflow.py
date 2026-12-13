"""Shared orchestration: prepare → solve A/B → measure D/C → evaluate → publish.

Measurements, execution checkpoints, policy and device activation have separate owners.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ruamel.yaml.error import YAMLError

from umi.calibration import acceptance, base_tag, devices, reports, result_io, versions
from umi.calibration.models import (
    ROLE_STEPS,
    CalibrationRequest,
    Decision,
    ExecutionOptions,
    RunPaths,
    Step,
    VerificationRequest,
)
from umi.calibration.pipeline import board_detection, inputs, recordings, runtime
from umi.calibration.pipeline.steps import StageRunner
from umi.calibration.solve import basalt, board_pnp
from umi.calibration.solve import factory_intrinsics as factory_solver
from umi.calibration.validation import factory_comparison as factory
from umi.calibration.validation import gravity, trajectory
from umi.config import loader as config
from umi.devices import calibration_assets as assets
from umi.devices.calibration_assets import validate_intrinsics_source as validate_source
from umi.infra import provenance as artifact_identity
from umi.infra.execution import available_cpu_count
from umi.infra.files import atomic_file
from umi.infra.execution import write_error_log


_UNSET = object()


class _LazyDetection:
    """Thread-safe one-shot wrapper so concurrent C consumers never run detection twice."""

    def __init__(self, loader):
        self._loader = loader
        self._lock = threading.Lock()
        self._done = False
        self._value = None

    def result(self):
        with self._lock:
            if not self._done:
                self._value = self._loader()
                self._done = True
            return self._value


def parameter_record(configuration, trajectory_configuration):
    return dict(configuration=configuration.snapshot(), trajectory_validation=trajectory_configuration.snapshot())


def _has_failed_base_tag(doc) -> bool:
    bt_eval = (doc.get('evaluation') or {}).get('base_tag')
    return bt_eval is not None and not Decision(bt_eval['decision']).installable


def _reuse_completed(paths, previous, resources, *, install_serial=None, configuration=None, defer_install: bool = False):
    if not versions.is_finished(previous):
        return None
    if defer_install and configuration is not None and (previous.get('diagnostics') or {}).get('sibling_lens') is not None:
        code = _finish(paths, previous, configuration, cleanup_work=False, sibling_override=None, compact_on_pass=True)
        resources.close()
        return code
    camera_accepted = Decision(previous['evaluation']['decision']).installable
    base_tag_failed = _has_failed_base_tag(previous)
    resources.close()
    if camera_accepted and install_serial is not None and not defer_install:
        install_code = devices.install(paths.output, camera_serial=install_serial)
        return install_code if install_code != 0 else (1 if base_tag_failed else 0)
    return 0 if (camera_accepted and not base_tag_failed) else 1


def _document(paths, subject, sources, provenance, *, operation, previous):
    doc = previous or dict(measurements={}, execution=dict(steps={}), evaluation=None, evaluation_history=[])
    if previous and any(doc[k] != value for k, value in (('inputs', sources), ('computation', provenance), ('subject', subject))):
        result_io.archive_evaluation(doc)
    doc.update(operation=operation, subject=subject, inputs=sources, computation=provenance, output=str(paths.output),
               code_revision=artifact_identity.git_revision())
    doc['execution'].update(status='running', error=None, details={})
    result_io.write(paths.output, doc)
    return doc


def _prepare(role, video, execution, runner, identity, lens):
    directory = execution.paths.work / 'ds' / role
    def build():
        recordings.build(video, directory, with_images=role != 'D', lens=lens, workers=execution.workers)
        return dict(directory=str(directory.relative_to(execution.paths.output)), imu=recordings.imu_stats(directory))
    runner.run(ROLE_STEPS[role], dict(source=identity), build)
    prepared = runner.timings[ROLE_STEPS[role]]['status'] != 'reused'
    def ensure():
        # Work is disposable. Only a stage which actually needs it regenerates it.
        nonlocal prepared
        if not prepared:
            recordings.build(video, directory, with_images=role != 'D', lens=lens, workers=execution.workers)
            prepared = True
        return directory
    return ensure


def _detect_board(dataset, execution, board, role, source_identity, *, cancelled=None, background=False):
    if background:
        # Linux niceness is per thread; the detector pool inherits this lower priority.
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 15)
    step = {'A': board.intrinsics_step_frames, 'C': board.validation_step_frames}[role]
    timings = {}
    label = None if background else f'{role} 板检测'
    with runtime.timed(timings, 'detect', label=label):
        found = board_detection.detect_cached(dataset,
            cache=execution.paths.work/f'{role}_board.npz', source_identity=source_identity,
            step=step, workers=execution.workers, up=board.detection_upscale, cancelled=cancelled)
    return found, dict(timings['detect'], background=background, workers=execution.workers)


def _coverage(directory, path, execution, grid, board, *, role, source_identity, detection=None):
    with runtime.timed(execution.timings, role + '.detect_wait'):
        found, timing = (detection.result() if detection is not None else
                        _detect_board(directory, execution, board, role, source_identity))
    execution.timings[role + '.detect'] = timing
    with runtime.timed(execution.timings, role + '.pnp'):
        return board_pnp.measure_board_coverage(found, board_pnp.read_kb4(path), grid, parameters=board)


def _validation_detections(dataset, execution, board, identity, detection):
    found, timing = (detection.result() if detection is not None else
                     _detect_board(dataset, execution, board, 'C', identity))
    execution.timings.setdefault('C.detect', timing)
    return found


def _validate(video, dataset, execution, runner, identity, parameter_file, bundle, *,
              grid, board, trajectory_configuration, generator=None, detection=None):
    def measure():
        with runtime.timed(execution.timings, 'candidate.detect_wait'):
            found = _validation_detections(dataset, execution, board, identity['source'], detection)
        return trajectory.trajectory_check(video, found, execution, grid=grid, board=board,
            trajectory_configuration=trajectory_configuration, calibration_json=parameter_file,
            bundle=bundle, tag='candidate', generator=generator)

    return runner.run(Step.TRAJECTORY, identity, measure,
        reusable=lambda value: value.get('status') in ('ok', 'insufficient'))


def _format_elapsed(seconds: float) -> str:
    if seconds < 60.0:
        return f'{seconds:.1f} 秒'
    minutes, rem = divmod(int(round(seconds)), 60)
    return f'{minutes} 分 {rem} 秒'


def _calibration_plan(request: CalibrationRequest, source) -> tuple[Step, ...]:
    steps: list[Step] = [
        Step.PREPARE_INTRINSICS,
        Step.PREPARE_CAMERA_IMU,
        Step.PREPARE_VALIDATION,
        Step.PREPARE_GRAVITY,
        Step.INTRINSICS,
        Step.CAMERA_IMU,
    ]
    if request.lens == 'front' or request.intrinsics_source == 'factory':
        steps.append(Step.FACTORY)
    steps.extend((Step.GRAVITY, Step.TRAJECTORY))
    if source.base_tag is not None:
        steps.append(Step.BASE_TAG)
    return tuple(steps)


def _compact_lens_metrics(doc: dict) -> str:
    """One-line aligned metric summary for a single lens (used in paired cards and deferred pass)."""
    measurements = doc.get('measurements') or {}
    parts: list[str] = []
    a_data = (measurements.get(str(Step.INTRINSICS)) or {}).get('data')
    if isinstance(a_data, dict):
        mean_px = (a_data.get('solver') or {}).get('mean_reprojection_px')
        reach = (a_data.get('coverage') or {}).get('reach_radius_percentile')
        if mean_px is not None:
            cov = f' (覆盖 {reach:.3f})' if reach is not None else ''
            parts.append(f'A {mean_px:.3f} px{cov}')
    b_data = (measurements.get(str(Step.CAMERA_IMU)) or {}).get('data')
    if isinstance(b_data, dict):
        mean_px = (b_data.get('solver') or {}).get('mean_reprojection_px')
        gyro = ((measurements.get(str(Step.PREPARE_CAMERA_IMU)) or {}).get('data') or {}).get('imu', {}).get('gyro_norm_p95_rad_s')
        if mean_px is not None:
            exc = f' ({gyro:.2f} rad/s)' if gyro is not None else ''
            parts.append(f'B {mean_px:.3f} px{exc}')
    c_data = (measurements.get(str(Step.TRAJECTORY)) or {}).get('data')
    if isinstance(c_data, dict) and c_data.get('status') == 'ok':
        scale = c_data.get('scale_board_over_trajectory')
        scale_txt = f' (尺度 {(scale - 1.0) * 100:+.2f}%)' if scale is not None else ''
        frac = c_data.get('map_position_fraction')
        cov_txt = f' [覆盖 {frac * 100:.0f}%]' if isinstance(frac, (int, float)) and frac < 0.95 else ''
        parts.append(f"C ATE {c_data['ate_se3_rmse_mm']:.2f} mm{scale_txt}{cov_txt}")
    d_data = (measurements.get(str(Step.GRAVITY)) or {}).get('data')
    if isinstance(d_data, dict) and d_data.get('max_residual') is not None:
        parts.append(f"D {d_data['max_residual']:.3f} m/s²")
    return ' · '.join(parts)


def _write_terminal_summary(paths: RunPaths, doc: dict, assessment: dict, *, elapsed_s: float | None,
                            compact_on_pass: bool = False) -> None:
    camera_accepted = Decision(assessment['decision']).installable
    base_tag_failed = _has_failed_base_tag(doc)
    subject = doc.get('subject') or {}
    lens = subject.get('lens') or 'front'
    serial = subject.get('serial') or ''

    if compact_on_pass and camera_accepted and not base_tag_failed:
        elapsed_text = f' · 耗时 {_format_elapsed(elapsed_s)}' if elapsed_s is not None else ''
        runtime.console.write(
            f'{lens} 单侧通过{elapsed_text} · {_compact_lens_metrics(doc)}（等待成对联合验收）',
            state='完成',
        )
        return

    summary = (
        f"镜头标定 {Decision(assessment['decision']).label}，E 段 base_tag FAIL"
        if camera_accepted and base_tag_failed
        else Decision(assessment['decision']).label
    )
    elapsed_text = f' · 总耗时 {_format_elapsed(elapsed_s)}' if elapsed_s is not None else ''
    title_prefix = f'{serial} · {lens} · ' if serial else ''
    runtime.console.section(f'{title_prefix}{summary}{elapsed_text}')

    measurements = doc.get('measurements') or {}
    lines: list[str] = []

    a_data = (measurements.get(str(Step.INTRINSICS)) or {}).get('data')
    if isinstance(a_data, dict):
        parts: list[str] = []
        mean_px = (a_data.get('solver') or {}).get('mean_reprojection_px')
        if mean_px is not None:
            parts.append(f'重投影 {mean_px:.3f} px')
        coverage = a_data.get('coverage') or {}
        reach = coverage.get('reach_radius_percentile')
        if reach is not None:
            by_dir = coverage.get('frames_reaching_by_direction') or {}
            dir_text = (
                f"（右{by_dir['right']}/左{by_dir['left']}/下{by_dir['down']}/上{by_dir['up']}）"
                if all(k in by_dir for k in ('right', 'left', 'down', 'up'))
                else ''
            )
            parts.append(f'覆盖 {reach:.3f}{dir_text}')
        bands = coverage.get('reprojection_by_fov_band')
        if isinstance(bands, list):
            outer_bands = [b for b in bands if float(b.get('hi_deg', 0.0)) <= 85.0 and b.get('rms_px') is not None and (b.get('corners') or 0) > 0]
            if outer_bands:
                widest = outer_bands[-1]
                parts.append(f"{int(widest['lo_deg'])}–{int(widest['hi_deg'])}° RMS {widest['rms_px']:.2f} px")
        if parts:
            lines.append('  A 内参  │ ' + ' · '.join(parts))

    b_data = (measurements.get(str(Step.CAMERA_IMU)) or {}).get('data')
    if isinstance(b_data, dict):
        parts = []
        mean_px = (b_data.get('solver') or {}).get('mean_reprojection_px')
        if mean_px is not None:
            parts.append(f'重投影 {mean_px:.3f} px')
        gyro_p95 = ((measurements.get(str(Step.PREPARE_CAMERA_IMU)) or {}).get('data') or {}).get('imu', {}).get('gyro_norm_p95_rad_s')
        if gyro_p95 is not None:
            parts.append(f'旋转 {gyro_p95:.2f} rad/s')
        if parts:
            lines.append('  B 外参  │ ' + ' · '.join(parts))

    c_data = (measurements.get(str(Step.TRAJECTORY)) or {}).get('data')
    if isinstance(c_data, dict) and c_data.get('status') == 'ok':
        scale = c_data.get('scale_board_over_trajectory')
        scale_pct = f'（{(scale - 1.0) * 100:+.2f}%）' if scale is not None else ''
        frac = c_data.get('map_position_fraction')
        cov_text = f' · 视觉覆盖 {frac * 100:.0f}%' if isinstance(frac, (int, float)) and frac < 0.95 else ''
        lines.append(
            f"  C 轨迹  │ ATE {c_data['ate_se3_rmse_mm']:.2f} mm"
            f" · 尺度 {scale:.4f}{scale_pct} · 板帧 {c_data['board_frames']}{cov_text}"
        )

    d_data = (measurements.get(str(Step.GRAVITY)) or {}).get('data')
    if isinstance(d_data, dict) and d_data.get('directions') is not None and d_data.get('max_residual') is not None:
        lines.append(f"  D 重力  │ {d_data['directions']} 朝向 · 最大残差 {d_data['max_residual']:.3f} m/s²")

    e_data = (measurements.get(str(Step.BASE_TAG)) or {}).get('data')
    if isinstance(e_data, dict):
        if e_data.get('status') == 'PASS':
            lines.append(
                f"  E 标签  │ PASS · 内点 {e_data['inlier_frames']} 帧 · 张角 {e_data['viewpoint_span_deg']:.1f}°"
                f" · RMS {e_data['reprojection_rms_px']:.3f} px"
            )
        else:
            lines.append(f"  E 标签  │ FAIL · {e_data.get('reason') or '未通过验收'}")

    cross_lens = assessment.get('cross_lens')
    if isinstance(cross_lens, dict):
        origin_label = '同批' if cross_lens.get('sibling_origin') == 'batch' else '历史'
        lines.append(
            f"  双镜头  │ 基线 {cross_lens['axial_baseline_mm']:.2f} mm · 横偏 {cross_lens['lateral_offset_mm']:.2f} mm"
            f" · 光轴偏斜 {cross_lens['optical_tilt_deg']:.2f}° · 时差偏差 {cross_lens['time_offset_diff_ms']:.3f} ms"
            f"（对照{origin_label} {cross_lens.get('sibling_lens')}）"
        )

    flagged = [c for c in assessment.get('checks', []) if c.get('result') in ('FAIL', 'WARN', 'UNAVAILABLE')]
    if flagged:
        lines.append('')
        lines.append(f'  关注项 ({len(flagged)})')
        for check in flagged:
            lines.append('    ' + reports.format_terminal_check(check))

    tips = reports.actionable_suggestions(doc, assessment)
    if tips:
        lines.append('')
        lines.append('  重录建议')
        for tip in tips:
            lines.append(f'    • {tip}')

    error_info = (doc.get('execution') or {}).get('error') or {}
    if error_info.get('step') == str(Step.TRAJECTORY) and str(Step.CAMERA_IMU) in measurements:
        lines.append('')
        lines.append('  提示：A/B/D 已缓存，补录 25–35 s 平稳 C 段替换后重跑即可秒续跑。')

    lines.append('')
    lines.append(f"  报告：{paths.output / 'report.txt'}")
    runtime.console.block(lines)


def _write_paired_terminal_summary(front_output: Path, rear_output: Path, serial: str) -> None:
    """Render one unified, zero-duplication summary card for a paired front/rear session."""
    front_doc = result_io.read(front_output) or {}
    rear_doc = result_io.read(rear_output) or {}
    front_eval = front_doc.get('evaluation') or {}
    rear_eval = rear_doc.get('evaluation') or {}
    front_dec = Decision(front_eval.get('decision', Decision.INCOMPLETE.value))
    rear_dec = Decision(rear_eval.get('decision', Decision.INCOMPLETE.value))
    if not front_dec.installable or not rear_dec.installable:
        overall = 'FAIL（front 与 rear 均未安装）'
    elif front_dec == Decision.WARNINGS or rear_dec == Decision.WARNINGS:
        overall = 'PASS（有提醒）'
    else:
        overall = 'PASS'

    joint_ref = (front_doc.get('diagnostics') or {}).get('joint_refinement') or (
        (rear_doc.get('diagnostics') or {}).get('joint_refinement')
    )
    title_kind = '双镜头成对验收（双板精修）' if isinstance(joint_ref, dict) else '双镜头成对联合验收'
    runtime.console.section(f'{title_kind}：{serial} · {overall}')
    lines = [
        f'  front │ {_compact_lens_metrics(front_doc)}',
        f'  rear  │ {_compact_lens_metrics(rear_doc)}',
    ]
    cross = front_eval.get('cross_lens') or rear_eval.get('cross_lens')
    if isinstance(joint_ref, dict):
        before = joint_ref.get('before') or {}
        after = joint_ref.get('after') or {}
        dt_text = f" · 时差偏差 {cross['time_offset_diff_ms']:.3f} ms" if isinstance(cross, dict) else ''
        if before and after:
            lines.append(
                f"  双板  │ 基线 {before.get('axial_baseline_mm', 0.0):.2f} → {after.get('axial_baseline_mm', 0.0):.2f} mm"
                f" · 横偏 {before.get('lateral_offset_mm', 0.0):.2f} → {after.get('lateral_offset_mm', 0.0):.2f} mm"
                f" · 光轴 {before.get('optical_tilt_deg', 0.0):.2f}° → {after.get('optical_tilt_deg', 0.0):.2f}°{dt_text}"
            )
        elif isinstance(cross, dict):
            lines.append(
                f"  双板  │ 基线 {cross['axial_baseline_mm']:.2f} mm · 横偏 {cross['lateral_offset_mm']:.2f} mm"
                f" · 光轴偏斜 {cross['optical_tilt_deg']:.2f}°{dt_text}"
            )
        px = joint_ref.get('cross_pixel_rmse') or {}
        meas_px, cand_px = px.get('measured') or {}, px.get('candidate') or {}
        if 'front' in meas_px and 'front' in cand_px and 'rear' in meas_px and 'rear' in cand_px:
            lines.append(
                f"        │ 三折留出 front {meas_px['front']:.2f} → {cand_px['front']:.2f} px"
                f" · rear {meas_px['rear']:.2f} → {cand_px['rear']:.2f} px"
            )
    elif isinstance(cross, dict):
        lines.append(
            f"  交叉  │ 基线 {cross['axial_baseline_mm']:.2f} mm · 横偏 {cross['lateral_offset_mm']:.2f} mm"
            f" · 光轴偏斜 {cross['optical_tilt_deg']:.2f}° · 时差偏差 {cross['time_offset_diff_ms']:.3f} ms"
        )

    flagged_lines: list[str] = []
    for scope, evaluation in (('front', front_eval), ('rear', rear_eval)):
        for check in evaluation.get('checks', []):
            if check.get('result') not in ('FAIL', 'WARN', 'UNAVAILABLE'):
                continue
            if str(check.get('id') or '').startswith('cross_lens.'):
                continue
            flagged_lines.append('    ' + reports.format_terminal_check(check, scope=scope))
    for check in front_eval.get('checks', []):
        if check.get('result') in ('FAIL', 'WARN', 'UNAVAILABLE') and str(check.get('id') or '').startswith('cross_lens.'):
            flagged_lines.append('    ' + reports.format_terminal_check(check, scope='交叉'))
    if flagged_lines:
        lines.append('')
        lines.append(f'  关注项 ({len(flagged_lines)})')
        lines.extend(flagged_lines)

    tips: list[str] = []
    tips.extend(reports.actionable_suggestions(
        front_doc,
        front_eval,
        lens_prefix='front',
        include_cross_lens=True,
        peer_doc=rear_doc,
        peer_eval=rear_eval,
    ))
    tips.extend(reports.actionable_suggestions(rear_doc, rear_eval, lens_prefix='rear', include_cross_lens=False))
    if tips:
        lines.append('')
        lines.append('  重录建议')
        for tip in tips:
            lines.append(f'    • {tip}')

    lines.extend([
        '',
        f"  报告  │ front：{front_output / 'report.txt'}",
        f"        │ rear ：{rear_output / 'report.txt'}",
    ])
    runtime.console.block(lines)


def _finish(paths, doc, configuration, *, cleanup_work: bool = True, started_at: float | None = None,
            refresh_sibling: bool = True, sibling_override=_UNSET, emit_summary: bool = True,
            compact_on_pass: bool = False):
    parameters = (assets.read_basalt(paths.calibration) if doc['operation'] == 'calibrate'
                  and Step.CAMERA_IMU in doc['measurements'] and doc['subject'].get('parameter_sha256') else None)
    sibling = (doc.get('diagnostics') or {}).get('sibling_lens')
    if doc['operation'] == 'calibrate' and parameters is not None:
        if sibling_override is not _UNSET:
            sibling = sibling_override
            update_diagnostics = True
        elif refresh_sibling:
            sibling = devices.lookup_sibling_lens(
                doc['subject']['serial'],
                doc['subject']['lens'],
                intrinsics_source=doc['subject'].get('intrinsics_source', 'measured'),
            )
            update_diagnostics = True
        else:
            update_diagnostics = False
        if update_diagnostics:
            diagnostics = dict(doc.get('diagnostics') or {})
            if sibling is not None:
                diagnostics['sibling_lens'] = sibling
            else:
                diagnostics.pop('sibling_lens', None)
            if diagnostics:
                doc['diagnostics'] = diagnostics
            else:
                doc.pop('diagnostics', None)
    try:
        assessment = acceptance.evaluate(doc, configuration.values.checks, parameters,
                                        factory_parameters=configuration.values.factory,
                                        sibling_lens=sibling)
    except Exception as error:
        doc['execution'].update(status='failed', error=dict(step='evaluation', reason=str(error)))
        write_error_log(paths.logs/'stage_error.log', error)
        assessment = dict(decision=Decision.INCOMPLETE.value, checks=[], policy_version=acceptance.POLICY_VERSION)
    assessment.update(configuration=configuration.snapshot())
    doc['activation'] = devices.activation_status(doc)
    result_io.commit_evaluation(paths.output, doc, assessment)
    reports.write_report(paths.output, doc)
    camera_accepted = Decision(assessment['decision']).installable
    base_tag_failed = _has_failed_base_tag(doc)
    if doc['subject']['lens'] == 'rear':
        if camera_accepted:
            result_io.publish_rear(paths.output, doc)
        else:
            (paths.output/'rear_calibration.json').unlink(missing_ok=True)
    elapsed_s = (time.monotonic() - started_at) if started_at is not None else None
    if emit_summary:
        _write_terminal_summary(paths, doc, assessment, elapsed_s=elapsed_s, compact_on_pass=compact_on_pass)
    if camera_accepted and cleanup_work:
        shutil.rmtree(paths.work, ignore_errors=True)
    return 0 if (camera_accepted and not base_tag_failed) else 1


def _compare_factory(source, dataset, execution, runner, identity, board, detection, *, lens='front', intrinsics_source='measured'):
    """Optional evidence runs automatically; optical failures do not fail calibration."""
    def measure():
        native = None
        try:
            native = factory.sources(source.recordings, source.camera_serial)
            found = _validation_detections(dataset, execution, board, identity['recordings']['C'], detection)
            return factory.compare(source.recordings.c, native, execution.paths.calibration,
                found, source.grid, board, execution.paths.output, lens=lens, intrinsics_source=intrinsics_source)
        except Exception as error:
            write_error_log(execution.paths.logs/'factory_error.log', error)
            runtime.console.write(f'工厂镜头对照未完成：{error}；原因已写入报告', state='提醒')
            return dict(status='comparison_failed', reason=str(error), source='insv_factory',
                        method_version=factory.METHOD_VERSION, native=native)
    return runner.run(Step.FACTORY, identity, measure,
        reusable=lambda result: factory.is_reusable(execution.paths.output, result))


@contextmanager
def _record_execution(paths, doc, configuration):
    try:
        yield
    except BaseException as error:
        execution = doc['execution']
        execution['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        if not execution.get('error'):
            execution['error'] = dict(step='workflow', reason=str(error))
        write_error_log(paths.logs/'stage_error.log', error)
        if not isinstance(error, Exception):
            _finish(paths, doc, configuration, cleanup_work=False)
            raise
    else:
        doc['execution'].update(status='complete', error=None)


@dataclass
class _AbPrefetch:
    prepared_b_screen: object = None
    prepared_bag: object = None


class _CalibrationStages:
    """Run the recorded A/B/C/D stages without implicit cross-stage attribute mutation."""

    def __init__(self, request, source, parameters, execution, runner, resources):
        self.request = request
        self.source = source
        self.parameters = parameters
        self.execution = execution
        self.runner = runner
        self.resources = resources
        self.identities = {role: recordings.preparation_identity(video, role != 'D', request.lens)
                           for role, video in source.recordings.items()}
        self.datasets = {role: _prepare(role, video, execution, runner, self.identities[role], request.lens)
                         for role, video in source.recordings.items()}
        self.available = available_cpu_count()

    def _background_execution(self):
        return replace(self.execution, workers=min(self.execution.workers, self.available // 4, 8), timings={})

    def _start_c_detection(self, completed):
        # A C-only rerun can use the full detector allocation.
        if (self.available < 8 or self.execution.workers < 2 or Step.TRAJECTORY in completed
                or all(step in completed for step in (Step.INTRINSICS, Step.CAMERA_IMU))):
            return None
        cancelled = threading.Event()
        pool = self.resources.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix='calibration-C'))
        self.resources.callback(cancelled.set)
        return pool.submit(_detect_board, self.datasets['C'], self._background_execution(), self.parameters.board,
                           'C', self.identities['C'], cancelled=cancelled, background=True)

    def _start_ab_prefetch(self, directory) -> tuple[object | None, _AbPrefetch | None]:
        if self.available < 16 or self.execution.workers < 4:
            return None, None
        # A corners and the B bag share a background lane only during a cold A solve.
        cancelled = threading.Event()
        prefetch = ThreadPoolExecutor(max_workers=1, thread_name_prefix='calibration-AB')
        self.resources.callback(prefetch.shutdown, wait=True, cancel_futures=True)
        self.resources.callback(cancelled.set)
        background = self._background_execution()
        detection = prefetch.submit(_detect_board, directory, background, self.parameters.board,
                                    'A', self.identities['A'], cancelled=cancelled, background=True)
        b_dir = self.datasets['B']()
        b_prefetch = _AbPrefetch()
        if self.parameters.camera_imu_selection.enabled and (b_dir / 'mav0/cam0/data.csv').is_file():
            # Prefetch B's fast screening cache instead of building an uncleaned bag that M1 would discard.
            from umi.calibration.solve import frame_selection
            b_prefetch.prepared_b_screen = prefetch.submit(
                frame_selection.screen_euroc_frames,
                b_dir,
                step=1,
                workers=background.workers,
                cache=self.execution.paths.work / 'B_screen.npz',
                source_identity=self.identities['B'],
                cancelled=cancelled,
            )
            self.resources.callback(b_prefetch.prepared_b_screen.cancel)
        else:
            b_prefetch.prepared_bag = prefetch.submit(basalt.prepare_bag, b_dir, background,
                                                      name='camera_imu', log_name='camera_imu.log', cancelled=cancelled)
            self.resources.callback(b_prefetch.prepared_bag.cancel)
        return detection, b_prefetch

    def _solve_a(self, factory_native) -> tuple[dict, _AbPrefetch | None]:
        directory = self.datasets['A']()
        board = self.parameters.board
        grid = self.source.grid
        if self.request.intrinsics_source == 'factory':
            solved, origin = factory_solver.generate(self.source, self.request.lens, self.execution,
                self.parameters.imu, self.parameters.factory, native=factory_native)
            found, timing = _detect_board(directory, self.execution, board, 'A', self.identities['A'])
            self.execution.timings['A.detect'] = timing
            coverage = board_pnp.measure_board_coverage(found, solved.kb4, grid, parameters=board)
            validation = factory_solver.validate_images(found, solved.kb4, grid, self.parameters.factory)
            return dict(result_io.intrinsics_measurement(replace(solved, board_metrics=coverage)),
                        intrinsics_source='factory', factory=origin, image_validation=validation), None

        detection, b_prefetch = self._start_ab_prefetch(directory)
        solved = basalt.estimate_intrinsics(
            directory,
            grid,
            self.execution,
            self.parameters.intrinsics_selection,
            board,
            self.identities['A'],
        )
        coverage = _coverage(directory, solved.calibration_json, self.execution, grid, board,
                             role='A', source_identity=self.identities['A'], detection=detection)
        return result_io.intrinsics_measurement(replace(solved, board_metrics=coverage)), b_prefetch

    def _solve_b(self, intrinsics, b_prefetch: _AbPrefetch | None = None):
        initial = result_io.intrinsics_result(self.execution.paths.output, intrinsics)
        with atomic_file(initial.calibration_json) as snapshot:
            snapshot.write_text(intrinsics['calibration_snapshot'], encoding='utf-8')
        directory = self.datasets['B']()
        bag = None
        if b_prefetch is not None and b_prefetch.prepared_b_screen is not None:
            with runtime.timed(self.execution.timings, 'camera_imu.select_wait'):
                b_prefetch.prepared_b_screen.result()
        if b_prefetch is not None and b_prefetch.prepared_bag is not None:
            with runtime.timed(self.execution.timings, 'camera_imu.bag_wait'):
                bag = b_prefetch.prepared_bag.result()
        solved = basalt.estimate_camera_imu(
            directory,
            self.source.grid,
            initial,
            self.parameters.imu,
            self.execution,
            prepared_bag=bag,
            selection_parameters=self.parameters.camera_imu_selection,
            board_parameters=self.parameters.board,
            source_identity=self.identities['B'],
        )
        return dict(solver=solved.solver_metrics)

    def run(self, doc, recording_sources, backend, trajectory_configuration, generator, factory_native):
        request, source = self.request, self.source
        execution, runner, paths = self.execution, self.runner, self.execution.paths
        identities, datasets = self.identities, self.datasets
        board = self.parameters.board
        detection = self._start_c_detection(doc['execution']['steps'])
        common = dict(grid=source.grid, lens=request.lens, intrinsics_source=request.intrinsics_source)
        board_settings = asdict(board)
        board_shared = {key: value for key, value in board_settings.items() if not key.endswith('_step_frames')}

        a_identity = dict(common, source=identities['A'], board=dict(
            board_shared, intrinsics_step_frames=board_settings['intrinsics_step_frames']))
        if request.intrinsics_source == 'factory':
            a_identity.update(recordings=identities, factory=config.computation_values('calibration',
                {'factory': asdict(self.parameters.factory)})['factory'])
        else:
            a_identity['intrinsics_selection'] = asdict(self.parameters.intrinsics_selection)
        b_prefetch_holder: list[_AbPrefetch | None] = [None]

        def compute_a():
            measurement, b_prefetch_holder[0] = self._solve_a(factory_native)
            return measurement

        a = runner.run(Step.INTRINSICS, a_identity, compute_a)

        b = runner.run(Step.CAMERA_IMU,
            dict(common, source=identities['B'], intrinsics=artifact_identity.canonical_hash(a),
                 imu=asdict(self.parameters.imu),
                 camera_imu_selection=asdict(self.parameters.camera_imu_selection)),
            lambda: self._solve_b(a, b_prefetch_holder[0]), artifacts=(paths.calibration,))
        solved = result_io.camera_imu_result(paths.output, b)
        result_io.publish_candidate(paths.output, solved, source.camera_serial, request.lens, source.grid,
            recording_sources, intrinsics_source=request.intrinsics_source, factory=a.get('factory'))
        digest = artifact_identity.file_hash(paths.calibration)
        doc['subject']['parameter_sha256'] = digest

        validation_board = dict(board_shared, validation_step_frames=board_settings['validation_step_frames'])
        run_factory = request.lens == 'front' or request.intrinsics_source == 'factory'
        factory_identity = dict(common, recordings=identities, calibration=digest, board=validation_board,
                                method=factory.METHOD_VERSION)
        if run_factory and execution.workers >= 4:
            shared_detection = (
                detection
                if detection is not None
                else _LazyDetection(lambda: _detect_board(datasets['C'], execution, board, 'C', identities['C']))
            )
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='calib-factory') as factory_pool:
                factory_job = factory_pool.submit(
                    _compare_factory,
                    source,
                    datasets['C'],
                    execution,
                    runner,
                    factory_identity,
                    board,
                    shared_detection,
                    lens=request.lens,
                    intrinsics_source=request.intrinsics_source,
                )
                try:
                    runner.run(Step.GRAVITY, dict(common, source=identities['D'], calibration=digest,
                                                  gravity=asdict(self.parameters.gravity)),
                        lambda: asdict(gravity.validate_gravity(datasets['D'](), paths.calibration,
                                                                self.parameters.gravity, execution)))
                    self._validate_trajectories(common, digest, validation_board, backend, trajectory_configuration,
                                                generator, shared_detection)
                finally:
                    factory_job.result()
        else:
            if run_factory:
                _compare_factory(source, datasets['C'], execution, runner,
                    factory_identity,
                    board, detection, lens=request.lens, intrinsics_source=request.intrinsics_source)
            runner.run(Step.GRAVITY, dict(common, source=identities['D'], calibration=digest,
                                          gravity=asdict(self.parameters.gravity)),
                lambda: asdict(gravity.validate_gravity(datasets['D'](), paths.calibration,
                                                        self.parameters.gravity, execution)))
            self._validate_trajectories(common, digest, validation_board, backend, trajectory_configuration,
                                        generator, detection)
        if source.base_tag is not None:
            self._calibrate_base_tag(common, digest, validation_board, doc['inputs']['base_tag'])

    def _calibrate_base_tag(self, common, digest, validation_board, base_tag_source_identity):
        paths = self.execution.paths
        bt = self.source.base_tag
        identity = dict(
            common,
            calibration=digest,
            board=validation_board,
            base_tag=base_tag_source_identity,
        )

        def measure():
            try:
                _, report = base_tag.calibrate_from_paths(
                    target_video=bt['target_video'],
                    observer_video=bt['observer_video'],
                    tag_id=bt['tag_id'],
                    base_tag_size_mm=bt['base_tag_size_mm'],
                    grid_tag_size_mm=self.source.grid['tagSize'] * 1000.0,
                    target_calib_path=paths.calibration,
                    observer_calib_path=Path(bt['observer_calibration']),
                    output_path=paths.base_tag_extrinsic,
                    report_path=paths.base_tag_report,
                    workers=self.execution.workers,
                    board_params=self.parameters.board,
                )
                return dict(report, extrinsic_file=paths.base_tag_extrinsic.name, report_file=paths.base_tag_report.name)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                paths.base_tag_extrinsic.unlink(missing_ok=True)
                write_error_log(paths.logs / 'base_tag_error.log', error)
                runtime.console.write(f'E 段 base_tag 标定未通过：{error}', state='失败')
                return dict(
                    status='failed',
                    reason=str(error),
                    tag_id=bt['tag_id'],
                    tag_size_mm=bt['base_tag_size_mm'],
                    observer_serial=bt['observer_serial'],
                )

        self.runner.run(
            Step.BASE_TAG,
            identity,
            measure,
            artifacts=(paths.base_tag_extrinsic, paths.base_tag_report),
            reusable=lambda value: value.get('status') == 'PASS',
        )

    def _validate_trajectories(self, common, digest, validation_board, backend, trajectory_configuration,
                               generator, detection):
        paths = self.execution.paths
        identity = dict(common, source=self.identities['C'], calibration=digest, board=validation_board,
                        trajectory=trajectory_configuration.computation_hash, backend=backend)
        video, dataset = self.source.recordings.c, self.datasets['C']
        options = dict(grid=self.source.grid, board=self.parameters.board,
                       trajectory_configuration=trajectory_configuration, detection=detection)
        _validate(video, dataset, self.execution, self.runner, identity, paths.calibration, str(paths.output),
                  generator=generator, **options)


def _validate_distinct_recordings(recordings_info: dict[str, dict], base_tag_info: dict | None = None) -> None:
    seen: dict[str, tuple[str, str]] = {}
    for role, item in recordings_info.items():
        digest = str(item.get('sha256') or '')
        if not digest:
            continue
        if digest in seen:
            prev_role, prev_path = seen[digest]
            raise ValueError(
                f'标定片段角色 {prev_role} 与 {role} 内容完全一致（SHA-256 相同）：'
                f'{prev_path} 与 {item.get("path")}；训练片段与验证片段不能复用同一段录像'
            )
        seen[digest] = (role, str(item.get('path') or ''))
    if isinstance(base_tag_info, dict):
        c_digest = str((recordings_info.get('C') or {}).get('sha256') or '')
        c_path = str((recordings_info.get('C') or {}).get('path') or '')
        for key in ('target_video', 'observer_video'):
            entry = base_tag_info.get(key)
            if not isinstance(entry, dict):
                continue
            digest = str(entry.get('sha256') or '')
            if c_digest and digest == c_digest:
                raise ValueError(
                    f'验证片段 C 与 E 段 {key} 内容完全一致（SHA-256 相同）：'
                    f'{c_path} 与 {entry.get("path")}；训练/外参片段与验证片段不能复用'
                )


def run(request: CalibrationRequest, *, trajectory_generator=None, defer_install: bool = False) -> int:
    resources = ExitStack()
    try:
        if request.lens not in ('front', 'rear'):
            raise ValueError('标定镜头必须是 front 或 rear')
        validate_source(request.intrinsics_source)
        configuration = config.load('calibration', request.config)
        source = inputs.prepare_inputs(request)
        factory_native = None
        if request.intrinsics_source == 'factory':
            factory_native = factory.sources(source.recordings, source.camera_serial)
            from umi.perception.orb.install import require_forward_kb4
            require_forward_kb4()
        trajectory_configuration = configuration.load_trajectory_validation(tag_size_m=source.grid['tagSize'])
        protected_paths = [p for p in (request.folder, *(path for _, path in source.recordings.items())) if p is not None]
        if source.base_tag is not None:
            bt = source.base_tag
            protected_paths.extend([bt['target_video'], bt['observer_video']])
        raw_output = request.raw_output_path
        validated_output = versions.validate_output_target(
            request.output_directory,
            raw_path=raw_output,
            protected_paths=protected_paths,
            label='标定结果目录',
        )
        paths = RunPaths(validated_output)
        provenance = parameter_record(configuration, trajectory_configuration)
        provenance['intrinsics_source'] = request.intrinsics_source
        generator, backend_identity = trajectory.prepare_backend(
            lens=request.lens, serial=source.camera_serial, intrinsics_source=request.intrinsics_source)
        if trajectory_generator is None:
            trajectory_generator = generator
        provenance['backend'] = backend_identity
        sources = dict(grid=source.grid,
            recordings={role: dict(path=str(video.resolve()), sha256=artifact_identity.file_hash(video)) for role, video in source.recordings.items()})
        if source.base_tag is not None:
            bt = source.base_tag
            sources['base_tag'] = dict(
                tag_id=bt['tag_id'],
                base_tag_size_mm=bt['base_tag_size_mm'],
                target_video=dict(path=str(bt['target_video'].resolve()), sha256=artifact_identity.file_hash(bt['target_video'])),
                observer_video=dict(path=str(bt['observer_video'].resolve()), sha256=artifact_identity.file_hash(bt['observer_video'])),
                observer_serial=bt['observer_serial'],
                observer_calibration_id=bt['observer_calibration_id'],
                observer_calibration_path=str(Path(bt['observer_calibration']).resolve()),
                observer_calibration_sha256=artifact_identity.file_hash(Path(bt['observer_calibration'])),
            )
        _validate_distinct_recordings(sources['recordings'], sources.get('base_tag'))
        subject = dict(serial=source.camera_serial, lens=request.lens, parameter_file='calibration.json',
                       intrinsics_source=request.intrinsics_source)
        identity = dict(operation='calibrate', subject=subject.copy(), inputs=sources, computation=provenance)
        if request.dry_run:
            output = versions.output_plan(paths.output, identity, recompute=request.force)
            print(json.dumps(dict(serial=source.camera_serial, lens=request.lens, **output, inputs=sources,
                                 computation=provenance, automatic_factory_comparison=(
                                     dict(views=[1440, 1920], lens=request.lens, affects_acceptance=False)
                                     if request.lens == 'front' or request.intrinsics_source == 'factory' else None)),
                             ensure_ascii=False, indent=2))
            return 0
        if not runtime.prepare(request.cores, solve=True):
            return 2
        workers = recordings.n_workers(request.workers)
        paths, previous = resources.enter_context(versions.open_run(
            paths.output,
            identity,
            recompute=request.force,
            raw_path=raw_output,
            protected_paths=protected_paths,
        ))
        completed = _reuse_completed(
            paths,
            previous,
            resources,
            install_serial=(source.camera_serial if request.install and not defer_install else None),
            configuration=configuration,
            defer_install=defer_install,
        )
        if completed is not None:
            return completed
        subject['parameter_sha256'] = previous.get('subject', {}).get('parameter_sha256')
        doc = _document(paths, subject, sources, provenance, operation='calibrate', previous=previous)
        execution = ExecutionOptions(paths, request.cores, workers, doc['execution']['details'])
        runner = StageRunner(paths.output, doc, plan=_calibration_plan(request, source))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, YAMLError) as error:
        resources.close()
        runtime.console.write(f'准备标定失败：{error}', state='失败')
        return 2
    started_at = time.monotonic()
    try:
        with _record_execution(paths, doc, configuration):
            stages = _CalibrationStages(request, source, configuration.values, execution, runner, resources)
            stages.run(doc, sources['recordings'], provenance['backend'], trajectory_configuration,
                       trajectory_generator, factory_native)
        code = _finish(
            paths,
            doc,
            configuration,
            cleanup_work=not defer_install,
            started_at=started_at,
            sibling_override=(None if defer_install else _UNSET),
            compact_on_pass=defer_install,
        )
    finally:
        resources.close()
    camera_accepted = Decision(doc['evaluation']['decision']).installable
    if camera_accepted and request.install and not defer_install:
        install_code = devices.install(paths.output, camera_serial=source.camera_serial)
        return install_code if install_code != 0 else code
    return code


def verify(request: VerificationRequest) -> int:
    resources = ExitStack()
    try:
        configuration = config.load('calibration', request.config)
        source = inputs.prepare_verification(request)
        trajectory_configuration = configuration.load_trajectory_validation(tag_size_m=source.grid['tagSize'])
        raw_output = (request.output or source.video.parent / (source.video.stem + '_calibration_verification')).expanduser()
        protected_paths = (source.video, Path(source.calibration['json']))
        validated_output = versions.validate_output_target(
            raw_output,
            raw_path=raw_output,
            protected_paths=protected_paths,
            label='验证结果目录',
        )
        paths = RunPaths(validated_output)
        parameter_file = Path(source.calibration['json']).resolve()
        subject = dict(serial=source.camera_serial, lens='front', parameter_file=str(parameter_file),
                       parameter_sha256=artifact_identity.file_hash(parameter_file), name=source.calibration_name)
        provenance = parameter_record(configuration, trajectory_configuration)
        generator, backend = trajectory.prepare_backend(
            lens='front', serial=source.camera_serial, intrinsics_source=source.calibration.get('intrinsics_source', 'measured'),
            use_gripper_mask=request.use_gripper_mask)
        provenance['backend'] = backend
        sources = dict(grid=source.grid, recordings=dict(C=dict(path=str(source.video.resolve()), sha256=artifact_identity.file_hash(source.video))),
                       calibration=source.calibration)
        identity = dict(operation='verify', subject=subject, inputs=sources, computation=provenance)
        if request.dry_run:
            output = versions.output_plan(paths.output, identity, recompute=request.force)
            print(json.dumps(dict(subject=subject, inputs=sources, computation=provenance, **output), ensure_ascii=False, indent=2))
            return 0
        if not runtime.prepare(request.cores, solve=False):
            return 2
        workers = recordings.n_workers(request.workers)
        paths, previous = resources.enter_context(versions.open_run(
            paths.output,
            identity,
            recompute=request.force,
            raw_path=raw_output,
            protected_paths=protected_paths,
        ))
        completed = _reuse_completed(paths, previous, resources)
        if completed is not None:
            return completed
        doc = _document(paths, subject, sources, provenance, operation='verify', previous=previous)
        execution = ExecutionOptions(paths, request.cores, workers, doc['execution']['details'])
        runner = StageRunner(paths.output, doc)
    except (OSError, ValueError, RuntimeError) as error:
        resources.close()
        runtime.console.write(f'准备验证失败：{error}', state='失败')
        return 2
    try:
        with _record_execution(paths, doc, configuration):
            identity = recordings.preparation_identity(source.video, True, 'front')
            dataset = _prepare('C', source.video, execution, runner, identity, 'front')
            _validate(source.video, dataset, execution, runner, dict(source=identity, calibration=subject['parameter_sha256'],
                board=asdict(configuration.values.board), grid=source.grid, trajectory=trajectory_configuration.computation_hash,
                backend=backend), parameter_file, str(source.calibration['dir']), grid=source.grid, board=configuration.values.board,
                trajectory_configuration=trajectory_configuration, generator=generator)
        return _finish(paths, doc, configuration)
    finally:
        resources.close()


def _recheck_output(output: Path, config_path: Path | None, *, sibling_override=_UNSET,
                    cleanup_work: bool = False, emit_summary: bool = True) -> int:
    output = Path(output).expanduser().resolve()
    try:
        configuration = config.load('calibration', config_path)
        with versions.lock_output(output):
            doc = result_io.load_result(output, complete=True)
            trajectory_configuration = configuration.load_trajectory_validation(tag_size_m=doc['inputs']['grid']['tagSize'])
            provenance = doc['computation']
            previous_values = config.computation_values('calibration', provenance['configuration']['values'])
            if 'factory' not in previous_values and doc['subject'].get('intrinsics_source', 'measured') == 'measured':
                previous_values['factory'] = config.computation_values('calibration',
                    {'factory': asdict(configuration.values.factory)})['factory']
            previous_trajectory = config.computation_values('trajectory', provenance['trajectory_validation']['values'])
            if (artifact_identity.canonical_hash(previous_values) != configuration.computation_hash or
                artifact_identity.canonical_hash(previous_trajectory) != trajectory_configuration.computation_hash):
                raise ValueError('计算参数发生变化；recheck 只更新验收规则，请重新运行')
            return _finish(
                RunPaths(output),
                doc,
                configuration,
                cleanup_work=cleanup_work,
                refresh_sibling=False,
                sibling_override=sibling_override,
                emit_summary=emit_summary,
            )
    except (KeyError, TypeError, OSError, ValueError, RuntimeError) as error:
        runtime.console.write(f'无法重新验收：{error}', state='失败')
        return 2


def recheck(output: Path, config_path: Path | None) -> int:
    return _recheck_output(output, config_path)


def show_paired_summary(front_output: Path, rear_output: Path) -> None:
    """Render the paired terminal summary card for already-evaluated front/rear outputs."""
    front_output = Path(front_output).expanduser().resolve()
    rear_output = Path(rear_output).expanduser().resolve()
    front_doc = result_io.read(front_output) or {}
    serial = str((front_doc.get('subject') or {}).get('serial') or '')
    _write_paired_terminal_summary(front_output, rear_output, serial)


def evaluate_pair(
    front_output: Path,
    rear_output: Path,
    *,
    config_path: Path | None = None,
    emit_summary: bool = True,
) -> int:
    """Re-evaluate a same-batch front/rear pair against each other with strict cross-lens gating."""
    front_output = Path(front_output).expanduser().resolve()
    rear_output = Path(rear_output).expanduser().resolve()
    front_peer = devices.candidate_sibling_lens(front_output)
    rear_peer = devices.candidate_sibling_lens(rear_output)
    if front_peer is None or rear_peer is None or front_peer['lens'] != 'front' or rear_peer['lens'] != 'rear':
        runtime.console.write('双镜头成对联合验收失败：缺少完整的 front 或 rear 候选结果', state='失败')
        return 2
    if front_peer['serial'] != rear_peer['serial']:
        runtime.console.write(
            f"双镜头成对联合验收失败：front（{front_peer['serial']}）与 rear（{rear_peer['serial']}）不是同一台相机",
            state='失败',
        )
        return 2
    if front_peer['intrinsics_source'] != rear_peer['intrinsics_source']:
        runtime.console.write(
            f"双镜头成对联合验收失败：front（{front_peer['intrinsics_source']}）与 rear（{rear_peer['intrinsics_source']}）内参来源不同",
            state='失败',
        )
        return 2
    serial = front_peer['serial']
    front_code = _recheck_output(front_output, config_path, sibling_override=rear_peer, cleanup_work=False, emit_summary=False)
    rear_code = _recheck_output(rear_output, config_path, sibling_override=front_peer, cleanup_work=False, emit_summary=False)
    if emit_summary:
        _write_paired_terminal_summary(front_output, rear_output, serial)
    if front_code == 0 and rear_code == 0:
        shutil.rmtree(RunPaths(front_output).work, ignore_errors=True)
        shutil.rmtree(RunPaths(rear_output).work, ignore_errors=True)
        return 0
    return 1
