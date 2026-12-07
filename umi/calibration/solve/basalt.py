"""Basalt adapter: solver input, initialization, execution, caches and log interpretation."""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

from umi.calibration.models import CameraImuResult, IntrinsicsResult
from umi.calibration.pipeline import runtime
from umi.calibration.solve import board_pnp, frame_selection
from umi.config import operational_settings as settings
from umi.devices import calibration_assets as assets
from umi.infra.files import atomic_file

SOLVER_MARKER = '=== UMI_SOLVER_START '
_DEADLOCK_MIN_STALLED_ITERATIONS = 8


def _latest_solver_section(text: str) -> str:
    """Return only the latest Basalt invocation in an append-only log.

    B preparation and repeated resumed runs share one log file. Parsing
    the whole file can otherwise pair the newest reprojection value with an
    image count from an older invocation.
    """
    return text.rsplit(SOLVER_MARKER, 1)[-1] if SOLVER_MARKER in text else text


def _mark_solver_start(log: Path, name: str) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as stream:
        stream.write(f'\n{SOLVER_MARKER}{name}===\n')
        stream.flush()


def _solver_progress(log: Path, role: str, started_at: float | None = None) -> None:
    """Print a periodic heartbeat for a long-running Basalt optimisation."""
    try:
        text = _latest_solver_section(log.read_text(encoding='utf-8', errors='replace'))
        elapsed = f'（已耗时 {int(time.monotonic() - started_at)} s）' if started_at is not None else ''
        iterations = text.count('Current error:')
        if not iterations:
            if 'Started initial camera pose computation' in text:
                phase = '正在初始化相机姿态'
            elif 'Started detecting corners' in text:
                phase = '正在检测标定板角点'
            else:
                phase = '正在启动求解器'
            runtime.console.write(f'{role} 参数求解进行中{elapsed}：{phase}', state='进度')
            return
        values = re.findall(r'mean reprojection ([0-9.eE+-]+)', text)
        rejected = text.count('[REJECTED]')
        detail = f'第 {iterations} 轮，已拒绝 {rejected} 次'
        if values:
            detail += f'，最近重投影均值 {float(values[-1]):.3f} px'
        runtime.console.write(f'{role} 参数求解进行中{elapsed}：{detail}', state='进度')
    except (OSError, ValueError):
        return


def detect_lm_deadlock(text: str, *, min_stalled_iterations: int = _DEADLOCK_MIN_STALLED_ITERATIONS) -> dict | None:
    """Detect Basalt --no-gui LM infinite loop (consecutive zero-accept outer iterations at capped lambda)."""
    section = _latest_solver_section(text)
    if '[LINEARIZE]' not in section:
        return None
    completed = [blk for blk in section.split('[LINEARIZE]')[1:] if 'Current error:' in blk]
    if len(completed) < min_stalled_iterations:
        return None

    stalled_lambdas: list[float] = []
    latest_max_inc: float | None = None
    for blk in reversed(completed):
        if 'Optimization Converged' in blk or '[CONVERGED]' in blk or '[ACCEPTED]' in blk:
            break
        rej_lambdas = re.findall(r'\[REJECTED\]\s+lambda:\s*([0-9.eE+-]+)', blk)
        if not rej_lambdas:
            break
        try:
            stalled_lambdas.append(float(rej_lambdas[-1]))
        except ValueError:
            break
        if latest_max_inc is None:
            incs = re.findall(r'max_inc:\s*([0-9.eE+-]+)', blk)
            if incs:
                try:
                    latest_max_inc = float(incs[-1])
                except ValueError:
                    latest_max_inc = None

    if len(stalled_lambdas) < min_stalled_iterations:
        return None
    # Confirm lambda has hit its ceiling rather than still climbing across outer iterations.
    latest_lambda, prev_lambda = stalled_lambdas[0], stalled_lambdas[1]
    if latest_lambda > prev_lambda * 1.001:
        return None

    reproj_vals = re.findall(r'mean reprojection ([0-9.eE+-]+)', section)
    return dict(
        stalled_iterations=len(stalled_lambdas),
        total_iterations=section.count('Current error:'),
        rejected_total=section.count('[REJECTED]'),
        last_lambda=latest_lambda,
        last_max_inc=latest_max_inc,
        mean_reprojection_px=float(reproj_vals[-1]) if reproj_vals else None,
    )


def _solver_watchdog(log: Path, role: str) -> None:
    """Abort Basalt promptly if its LM loop gets stuck at capped lambda with zero accepted steps."""
    try:
        text = log.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return
    deadlock = detect_lm_deadlock(text)
    if deadlock is None:
        return
    inc_text = f"，步长 max_inc={deadlock['last_max_inc']:.4g}" if deadlock['last_max_inc'] is not None else ''
    reproj_text = (
        f"，重投影均值 {deadlock['mean_reprojection_px']:.3f} px"
        if deadlock['mean_reprojection_px'] is not None
        else ''
    )
    hint = (
        '建议缩短 B 段至 35–45 s 并增强平移激励后重录'
        if role == 'B'
        else '请检查 A 段图像质量与角点覆盖后重录'
    )
    raise RuntimeError(
        f"{role} 段 Basalt 求解器进入 LM 阻尼死循环"
        f"（连续 {deadlock['stalled_iterations']} 轮零接受，lambda 锁死在 {deadlock['last_lambda']:g}"
        f"{inc_text}{reproj_text}，已自动中止）；{hint}，详见 {log}"
    )


def write_board(path: Path, grid: dict) -> Path:
    """Write the AprilGrid description the Basalt solvers read; same content on every call."""
    from umi.infra.files import write_json
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, grid)
    return path


def last_reprojection(log: Path) -> dict:
    """Fit measurements from the final optimisation step in a Basalt calibrate log.

    * ``images``: Basalt prints the number of images as "Image size: N" (a count, not a resolution).
    * ``num_points``: corners in the final step. Basalt rejects no outliers here, so this is every detected corner.
    * ``corners_per_frame``: num_points / images; the denominator includes images in which no board was found.
    * ``mean_reprojection_px``: mean of the per-corner pixel error norms (acceptance thresholds use this).
    * ``rms_reprojection_px``: root mean square of the same errors, from the patched "RMS_REPROJ_EVIDENCE" lines;
      always >= the mean and recorded for information only.
    """
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    text = _latest_solver_section(text)
    reprojections = re.findall(r"num_points (\d+) .*?mean reprojection ([0-9.eE+-]+)", text)
    image_count = re.findall(r"Image size: (\d+)", text)
    rms = re.findall(r"RMS_REPROJ_EVIDENCE .*?eval=accepted .*?rms=([0-9.eE+-]+)", text)
    images = int(image_count[0]) if image_count else None
    num_points = int(reprojections[-1][0]) if reprojections else None
    return {"converged": text.count("Optimization Converged"), "images": images, "num_points": num_points,
            "mean_reprojection_px": float(reprojections[-1][1]) if reprojections else None,
            "rms_reprojection_px": float(rms[-1]) if rms else None,
            "corners_per_frame": round(num_points / images, 1) if num_points and images else None}


def parse_damping_diagnostics(log: Path) -> dict:
    """Inspect LM damping behaviour in the latest Basalt invocation to detect phase-2 lockup."""
    text = log.read_text(encoding='utf-8', errors='replace') if log.is_file() else ''
    text = _latest_solver_section(text)
    lambdas = re.findall(r'\[(?:ACCEPTED|REJECTED)\]\s+lambda:\s*([0-9.eE+-]+)', text)
    last_lambda = float(lambdas[-1]) if lambdas else None
    converged = text.count('Optimization Converged')
    sections = text.split('Optimization Converged')
    # When two phases converged, sections[1] holds phase-2 iterations before its convergence line.
    last_phase_text = sections[-2] if converged >= 2 else (sections[0] if sections else '')
    last_phase_iterations = last_phase_text.count('Current error:')
    lambda_locked = (
        converged >= 2
        and last_phase_iterations <= 2
        and last_lambda is not None
        and last_lambda >= 1e4
    )
    return dict(
        last_lambda=last_lambda,
        last_phase_iterations=last_phase_iterations,
        lambda_locked=lambda_locked,
    )


def prepare_bag(dataset, execution, *, name, log_name, cancelled=None,
                selected_timestamps_ns=None, imu_window_ns=None, cam_time_offset_ns: int = 0):
    """Convert once; return timing for the main workflow to commit, including when prefetched."""
    bag = execution.paths.work / (name + '.bag')
    bag.unlink(missing_ok=True)
    log = execution.paths.logs / log_name
    to_bag = [sys.executable, '-m', 'umi.calibration.euroc_to_bag', '--euroc', dataset, '--out', bag,
              '--workers', min(settings.values('runtime')['calibration_bag_threads'], execution.workers)]
    ts_file = None
    if selected_timestamps_ns is not None:
        ts_file = execution.paths.work / f'{name}_selected_timestamps.json'
        ts_file.parent.mkdir(parents=True, exist_ok=True)
        ts_file.write_text(json.dumps([int(t) for t in selected_timestamps_ns]), encoding='utf-8')
        to_bag.extend(['--selected-timestamps-file', ts_file])
    if imu_window_ns is not None:
        to_bag.extend(['--imu-start-ns', int(imu_window_ns[0]), '--imu-end-ns', int(imu_window_ns[1])])
    if cam_time_offset_ns:
        to_bag.extend(['--cam-time-offset-ns', int(cam_time_offset_ns)])
    role = 'A' if name == 'camera_intrinsics' else 'B'
    label = None if cancelled is not None else f'{role} 求解数据准备'
    timings = {}
    try:
        with runtime.timed(timings, 'bag', label=label):
            if runtime.run_calibration_command(to_bag, log, cancelled=cancelled, cwd=runtime.REPO) != 0:
                raise RuntimeError(f'转 bag 失败，见 {log}')
    finally:
        if ts_file is not None:
            ts_file.unlink(missing_ok=True)
    return bag, dict(timings['bag'], background=cancelled is not None)


def _run_solver(tool, dataset, grid, execution, *, name, cache_name, log_name,
                initial_calibration=None, extra_args=(), prepared_bag=None,
                selected_timestamps_ns=None, imu_window_ns=None, cam_time_offset_ns: int = 0):
    output = execution.paths.work / name
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    board = write_board(execution.paths.board, grid)
    if initial_calibration is not None:
        shutil.copyfile(initial_calibration, output / 'calibration.json')
    log = execution.paths.logs / log_name
    role = 'A' if name == 'camera_intrinsics' else 'B'
    if prepared_bag is None:
        bag, timing = prepare_bag(
            dataset,
            execution,
            name=name,
            log_name=log_name,
            selected_timestamps_ns=selected_timestamps_ns,
            imu_window_ns=imu_window_ns,
            cam_time_offset_ns=cam_time_offset_ns,
        )
    else:
        bag, timing = prepared_bag
    execution.timings[name + '.bag'] = timing
    command = ['nice', '-n', '10', *execution.cpu_prefix, *runtime.basalt_command(tool),
               '--dataset-path', bag, '--dataset-type', 'bag', '--aprilgrid', board,
               '--result-path', output, '--cache-name', cache_name, *extra_args, '--no-gui']
    _mark_solver_start(log, name)
    solve_started = time.monotonic()
    with runtime.timed(execution.timings, name + '.solve', label=f'{role} 参数求解'):
        try:
            code = runtime.run_calibration_command(
                command,
                log,
                append=True,
                progress=lambda: _solver_progress(log, role, solve_started),
                watchdog=lambda: _solver_watchdog(log, role),
            )
            if code != 0 or not (output / 'calibration.json').is_file():
                raise RuntimeError(f'Basalt 求解失败（退出码 {code}），见 {log}')
        finally:
            bag.unlink(missing_ok=True)
    for cache in output.glob('*.cereal'):
        cache.unlink()
    return output / 'calibration.json', last_reprojection(log)


def _accumulate_elapsed(timings: dict, key: str, previous_elapsed_s: float) -> None:
    if key in timings:
        timings[key] = dict(
            timings[key],
            elapsed_s=round(previous_elapsed_s + float(timings[key].get('elapsed_s', 0.0)), 3),
        )


def estimate_intrinsics(dataset, grid, execution, selection_parameters=None, board_parameters=None, source_identity=None):
    selected_ts = None
    selection = None
    if selection_parameters is not None and selection_parameters.enabled and dataset is not None:
        with runtime.timed(execution.timings, 'camera_intrinsics.select', label='A 空间均衡帧筛选'):
            selection = frame_selection.select_intrinsics_frames(
                dataset,
                selection_parameters,
                workers=execution.workers,
                cache=execution.paths.work / 'A_screen.npz',
                source_identity=source_identity,
            )
        if selection['active']:
            selected_ts = selection['selected_timestamps_ns']
            selection_stats = selection['stats']
            runtime.console.write(
                f"A 帧筛选：保留 {selection_stats['selected_frames']}/{selection_stats['total_frames']} 帧"
                f"（外圈 {selection_stats['outer_frames']} / 中环 {selection_stats['mid_frames']}"
                f" / 中心 {selection_stats['center_frames']}，糊帧剔除 {selection_stats['dropped_blur_frames']}）"
            )

    path, metrics = _run_solver('basalt_calibrate', dataset, grid, execution,
        name='camera_intrinsics', cache_name='cam-A', log_name='camera_intrinsics.log',
        selected_timestamps_ns=selected_ts,
        extra_args=['--cam-types', 'kb4'])
    kb4 = board_pnp.read_kb4(path)
    final_metrics = dict(metrics)

    should_refine = (
        selection is not None
        and selection['active']
        and selection_parameters.outlier_refinement_enabled
        and selected_ts is not None
    )
    if should_refine:
        pruned_ts, pruned_count = frame_selection.find_intrinsics_outlier_timestamps(
            selection['screened_by_ts'],
            selected_ts,
            kb4,
            grid,
            board_parameters=board_parameters,
            max_rms_px=selection_parameters.outlier_frame_rms_px,
            minimum_frames=selection_parameters.minimum_frames_after_prune,
            outer_radius=selection_parameters.outer_radius,
        )
        if pruned_count > 0:
            runtime.console.write(
                f'A 二轮去外点精修：剔除 {pruned_count} 个异常重投影帧（剩余 {len(pruned_ts)} 帧），重跑内参精修'
            )
            round1_bag_s = float((execution.timings.get('camera_intrinsics.bag') or {}).get('elapsed_s', 0.0))
            round1_solve_s = float((execution.timings.get('camera_intrinsics.solve') or {}).get('elapsed_s', 0.0))
            path, metrics = _run_solver('basalt_calibrate', dataset, grid, execution,
                name='camera_intrinsics', cache_name='cam-A-refined', log_name='camera_intrinsics.log',
                selected_timestamps_ns=pruned_ts,
                extra_args=['--cam-types', 'kb4'])
            _accumulate_elapsed(execution.timings, 'camera_intrinsics.bag', round1_bag_s)
            _accumulate_elapsed(execution.timings, 'camera_intrinsics.solve', round1_solve_s)
            kb4 = board_pnp.read_kb4(path)
            final_metrics = dict(metrics)
            selection['stats']['outlier_pruned_frames'] = pruned_count
            selection['stats']['selected_frames'] = len(pruned_ts)

    if selection is not None and selection['active']:
        final_metrics['selection'] = dict(selection['stats'])
    return IntrinsicsResult(path, kb4, final_metrics, {})


def _apply_prealign_offset(path: Path, prealign_toff_ns: int) -> None:
    raw = json.loads(path.read_text(encoding='utf-8'))
    body = raw.get('value0') or raw
    body['cam_time_offset_ns'] = int(body['cam_time_offset_ns']) + int(prealign_toff_ns)
    with atomic_file(path) as temporary:
        temporary.write_text(json.dumps(raw, indent=4, ensure_ascii=False) + '\n', encoding='utf-8')


def estimate_camera_imu(dataset, grid, intrinsics, parameters, execution, *, prepared_bag=None,
                        selection_parameters=None, board_parameters=None, source_identity=None):
    from umi.devices.calibration_assets import optical_hash
    selected_intrinsics = optical_hash(assets.read_basalt(intrinsics.calibration_json))
    selection = None
    selected_ts = None
    imu_window = None
    prealign_toff_ns = 0
    bag_for_solver = prepared_bag
    if selection_parameters is not None and selection_parameters.enabled and dataset is not None:
        with runtime.timed(execution.timings, 'camera_imu.select', label='B 帧预清洗与断板诊断'):
            selection = frame_selection.select_camera_imu_frames(
                dataset,
                intrinsics.kb4,
                grid,
                selection_parameters,
                board_parameters=board_parameters,
                workers=execution.workers,
                cache=execution.paths.work / 'B_screen.npz',
                source_identity=source_identity,
            )
        if selection['active']:
            selected_ts = selection['selected_timestamps_ns']
            imu_window = selection['imu_window_ns']
            prealign_toff_ns = int(selection['prealign_toff_ns'])
            stats = selection['stats']
            detail = (
                f"保留 {stats['kept_frames']}/{stats['total_frames']} 帧"
                f"（首尾裁 {stats['trimmed_head_frames']}/{stats['trimmed_tail_frames']}，"
                f"PnP/糊帧剔 {stats['dropped_pnp_frames']}/{stats['dropped_blur_frames']}，"
                f"最长断板 {stats['max_board_gap_s']:.2f} s）"
            )
            if prealign_toff_ns:
                detail += f"；粗时间差预对齐 {prealign_toff_ns / 1e6:+.2f} ms"
            runtime.console.write(f'B 帧清洗：{detail}')
            if bag_for_solver is not None:
                # Prefetched bag was built before A's KB4 and coarse toff were known; rebuild cleanly.
                Path(bag_for_solver[0]).unlink(missing_ok=True)
                bag_for_solver = None

    path, metrics = _run_solver('basalt_calibrate_imu', dataset, grid, execution,
        name='camera_imu', cache_name='cam-imu-B', log_name='camera_imu.log',
        initial_calibration=intrinsics.calibration_json, prepared_bag=bag_for_solver,
        selected_timestamps_ns=selected_ts, imu_window_ns=imu_window,
        cam_time_offset_ns=prealign_toff_ns,
        extra_args=['--gyro-noise-std', parameters.gyro_noise, '--accel-noise-std', parameters.acc_noise,
                    '--gyro-bias-std', parameters.gyro_bias_rw, '--accel-bias-std', parameters.acc_bias_rw,
                    '--fixed-scale-opt-offset'])
    values = assets.read_basalt(path)
    if optical_hash(values) != selected_intrinsics:
        raise ValueError('B 求解改动了所选内参，不能发布为配套的固定内参标定')
    log = execution.paths.logs / 'camera_imu.log'
    damping = parse_damping_diagnostics(log)
    residual_toff_ns = int(values['cam_time_offset_ns'])
    if damping['lambda_locked'] and residual_toff_ns == 0:
        raise ValueError(
            f"B 段 Basalt 阶段 2 阻尼锁死（lambda={damping['last_lambda']:.2e}，"
            f"阶段 2 仅 {damping['last_phase_iterations']} 步且时间差更新为 0 ns）；"
            f"请检查 B 段断板或运动模糊，详见 {log}"
        )
    if prealign_toff_ns:
        _apply_prealign_offset(path, prealign_toff_ns)
        values = assets.read_basalt(path)
        if optical_hash(values) != selected_intrinsics:
            raise ValueError('回写预对齐时间偏移后内参哈希发生变化')
    if values['cam_time_offset_ns'] == 0:
        raise ValueError('相机–IMU 时间差未求出，请检查 B 的运动和日志')
    metrics_out = dict(metrics)
    if selection is not None and selection['active']:
        metrics_out['selection'] = dict(
            selection['stats'],
            residual_toff_ns=residual_toff_ns,
            final_toff_ns=int(values['cam_time_offset_ns']),
        )
    if damping['last_lambda'] is not None:
        metrics_out['damping'] = damping
    destination = execution.paths.calibration
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), destination)
    return CameraImuResult(destination, values, metrics_out)
