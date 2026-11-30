"""同一视频时间轴上的轨迹验收、标定板参考比较和重建诊断。"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from umi.calibration.pipeline import runtime
from umi.calibration.solve import board_pnp
from umi.calibration.validation import trajectory_metrics
from umi.core.geometry import imu_from_camera
from umi.devices import calibration_assets as assets
from umi.devices import camera_selection as selection
from umi.devices import registry
from umi.devices.camera_selection import DEFAULT_FRONT_MASK, CalibratedCamera
from umi.infra import provenance as artifact_identity
from umi.infra.execution import ProcessingError
from umi.reconstruction.local_orb import reconstruct as local_orb
from umi.reconstruction.prepare_recording import prepare_recording
from umi.store.tum import write_tum


def trajectory_assets() -> dict:
    """相机验收只依赖相机测量和通用遮罩，无夹爪安装依赖。"""
    return dict(front_mask_sha256=artifact_identity.file_hash(DEFAULT_FRONT_MASK))


def _read_attempts_summary(output: Path) -> dict:
    path = output / 'attempts.json'
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def generate_trajectory(video: Path, execution, *, trajectory_configuration,
                        calibration_json: Path, bundle: str, tag: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """在当前进程准备原片并运行前摄 ORB-IMU 重建，返回相机位置与各轮诊断。"""
    front_json = Path(calibration_json)
    measured = assets.read_basalt(front_json)
    serial = registry.read_insv_serial(video)
    calib_assets = selection.CalibrationAssets(front_json, None, DEFAULT_FRONT_MASK)
    chosen = selection.SelectedCalibration(
        calib_assets,
        front_json.parent,
        artifact_identity.file_hash(front_json)[:12],
        serial,
        'user',
        bundle or 'calibration',
        tag,
        measured['cam_time_offset_ns'],
    )
    camera = CalibratedCamera(
        serial=serial,
        selected=chosen,
        measurements={'front': measured},
        files={'front': front_json, 'mask': DEFAULT_FRONT_MASK},
    )
    prep_dir = execution.paths.work / f'C_prep_{tag}'
    output = execution.paths.work / f'C_traj_{tag}'
    shutil.rmtree(prep_dir, ignore_errors=True)
    shutil.rmtree(output, ignore_errors=True)
    prepared = prepare_recording(
        video, camera, trajectory_configuration.values, prep_dir, cores=execution.cores or ''
    )
    calibration_used = dict(source=chosen.source, id=chosen.calibration_id, intrinsics_source=chosen.intrinsics_source)
    try:
        result, _ = local_orb.reconstruct_prepared(video, prepared, output, trajectory_configuration.values)
    except (local_orb.LocalReconstructionFailed, ProcessingError) as error:
        summary = _read_attempts_summary(output)
        return np.array([]), np.empty((0, 3)), dict(
            map_position_fraction=None,
            calibration_used=calibration_used,
            diagnostic_output=output,
            engine_summary=summary,
            engine_failure=str(error),
        )
    summary = _read_attempts_summary(output)
    poses = result.T_reference_imu @ imu_from_camera(measured)
    camera_file = execution.paths.output / ('C_sample_camera.txt' if tag == 'sample' else 'C_camera.txt')
    write_tum(
        camera_file,
        prepared.video_times_s,
        poses[:, :3, 3],
        Rotation.from_matrix(poses[:, :3, :3]).as_quat(),
        'front camera, calibration C validation; metric world, t_video in seconds',
    )
    fraction = (result.evidence.get('independent', {}).get('constraint_fraction', {}).get('full'))
    if fraction is None:
        fraction = result.evidence.get('localization_fraction')
    metadata = dict(
        map_position_fraction=fraction,
        calibration_used=calibration_used,
        diagnostic_output=output,
        engine_summary=summary,
    )
    return prepared.video_times_s, poses[:, :3, 3], metadata


def trajectory_check(video, detections, execution, *, grid, board, trajectory_configuration,
                     calibration_json, bundle, tag, generator=None):
    """Both lens backends return video-clock positions; board comparison is shared."""
    label = '样例' if tag == 'sample' else 'C'
    with runtime.timed(execution.timings, tag + '.trajectory', label=f'{label} 轨迹重建'):
        times, positions, metadata = (generator or generate_trajectory)(
            video, execution, trajectory_configuration=trajectory_configuration,
            calibration_json=calibration_json, bundle=bundle, tag=tag,
        )
    with runtime.timed(execution.timings, tag + '.reference', label=f'{label} 标定板参考计算'):
        reference = board_pnp.board_reference(detections, board_pnp.read_kb4(calibration_json),
                                              grid, parameters=board)
    output = metadata.pop('diagnostic_output', None)
    if output is not None:
        with runtime.timed(execution.timings, tag + '.diagnostics'):
            metadata['diagnostics'] = read_attempts(output, metadata.pop('engine_summary'), reference, board)
    if 'engine_failure' in metadata:
        return dict(metadata, status='trajectory_failed', validity='invalid', reason=metadata.pop('engine_failure'))
    return dict(metadata, frames=reference['n_frames'],
                **trajectory_metrics.compare(reference, times, positions, parameters=board))


def visual_comparisons(path, reference, parameters):
    """Different maps have independent coordinates; compare them separately."""
    with Path(path).open() as stream:
        rows = [row for row in csv.DictReader(stream) if row['ok'] == '1']
    groups = {}
    for row in rows:
        groups.setdefault(row['map'], []).append(row)
    return {name: trajectory_metrics.compare_visual(reference, np.array([float(r['t']) for r in group]),
                                                    np.array([[float(r[k]) for k in ('tx', 'ty', 'tz')] for r in group]),
                                                    parameters=parameters)
            for name, group in groups.items()}


def read_attempts(output, summary, reference, parameters):
    """Return durable numeric diagnostics, including rejected attempts; never persist debug paths."""
    output = Path(output)
    attempts = []
    chosen = summary.get('chosen')
    records = summary.get('attempts') or [{'try': chosen or 1}]
    for record in records:
        number = record['try']
        selected = number == chosen
        directory = output / 'debug/reconstruction' / f'try_{number}'
        info_path = directory / 'fuse/fuse_info.json'
        visual_path = directory / 'front/loc/frames.csv'
        evidence = dict(attempt=number, selected=selected, quality=record)
        try:
            attempt_diagnostics = json.loads(info_path.read_text())
            evidence['alignment'] = attempt_diagnostics.get('stage1', {})
            evidence['scale_consistency'] = attempt_diagnostics.get('scale_consistency')
            evidence['final_scale_range'] = attempt_diagnostics.get('seg_scale_range', {})
        except (OSError, ValueError, TypeError, AttributeError) as error:
            evidence['fusion_unavailable'] = str(error)
        try:
            evidence['visual_by_map'] = visual_comparisons(visual_path, reference, parameters)
        except (OSError, ValueError, KeyError, TypeError) as error:
            evidence['visual_unavailable'] = str(error)
        attempts.append(evidence)
    return attempts
