"""共用的单镜头 C 轨迹验证和标定板参考比较。"""

from __future__ import annotations

import shutil
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from umi.calibration.pipeline import runtime
from umi.calibration.pipeline.inputs import c_validation_parameters
from umi.calibration.solve import board_pnp
from umi.calibration.validation import trajectory_metrics
from umi.calibration.validation.joint_trajectory import save_visual_observations, visual_cache_identity
from umi.core.geometry import imu_from_camera
from umi.core.timing import video_to_imu_seconds
from umi.devices import calibration_assets as assets
from umi.devices import camera_selection as selection
from umi.devices import registry
from umi.infra import provenance as artifact_identity
from umi.infra.execution import ProcessingError
from umi.perception.video.lens import BARE_RING_RADIUS_PX, write_bare_ring_mask
from umi.reconstruction import orb_mapping as mapping
from umi.reconstruction.estimation.fixed_map import fusion
from umi.reconstruction.prepare_recording import prepare_recording
from umi.store.tum import write_tum


def prepare_backend(*, lens: str, serial: str, intrinsics_source: str = 'measured',
                    use_gripper_mask: bool = False):
    options = c_validation_parameters()
    mask = (dict(front_mask_sha256=artifact_identity.file_hash(selection.DEFAULT_FRONT_MASK))
            if use_gripper_mask else dict(mask_policy='bare_ring_mask_v1', ring_radius_px=BARE_RING_RADIUS_PX))
    generator = partial(generate_trajectory, lens=lens, serial=serial, intrinsics_source=intrinsics_source,
                        options=options, use_gripper_mask=use_gripper_mask)
    return generator, dict(kind=lens, engine='fixed_map', scene_parameters=options.record(), **mask)


def generate_trajectory(video: Path, execution, *, trajectory_configuration, calibration_json: Path,
                        bundle: str, tag: str, lens: str = 'front', serial: str | None = None,
                        intrinsics_source: str = 'measured', options=None, use_gripper_mask: bool = False
                        ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build the same visual observations as paired C replay, then fuse in metric coordinates."""
    if lens not in ('front', 'rear') or (use_gripper_mask and lens != 'front'):
        raise ValueError('C 轨迹验证仅支持 front/rear，夹爪遮罩仅支持 front')
    calibration_json = Path(calibration_json).expanduser().resolve()
    measured = assets.read_basalt(calibration_json)
    options = options if options is not None else c_validation_parameters()
    serial = serial if serial is not None else registry.read_insv_serial(video)
    paths = execution.paths
    work = paths.work / f'C_{lens}_{tag}'
    shutil.rmtree(work, ignore_errors=True)
    mask_path = (selection.DEFAULT_FRONT_MASK if use_gripper_mask
                 else write_bare_ring_mask(measured, work / 'ring_mask.png'))
    front_mask = mask_path if lens == 'front' else None
    chosen = selection.SelectedCalibration(
        selection.CalibrationAssets(calibration_json, None, front_mask),
        calibration_json.parent, artifact_identity.file_hash(calibration_json)[:12], serial,
        'user', bundle or 'calibration', tag, measured['cam_time_offset_ns'],
        intrinsics_source=intrinsics_source,
    )
    mask_key = 'mask' if lens == 'front' else 'rear_mask'
    camera = selection.CalibratedCamera(
        serial=serial, selected=chosen, measurements={lens: measured},
        files={lens: calibration_json, mask_key: mask_path},
    )
    values = trajectory_configuration.values
    metadata = dict(calibration_used=dict(source=chosen.source, id=chosen.calibration_id,
                                          intrinsics_source=chosen.intrinsics_source))
    try:
        prepared = prepare_recording(video, camera, values, work / 'recording',
                                     cores=execution.cores or '', defer_lens_videos=True)
        atlas = mapping.build(prepared, lens, work / 'map')
        selected, raw = mapping.choose_map(prepared, lens, atlas.archive, work / 'localize', options)
        metadata['map_selection'] = dict(index=selected['index'], rejected=selected['rejected'])
        identity = visual_cache_identity(artifact_identity.file_hash(video), lens, measured, values, options,
                                         mask_sha256=artifact_identity.file_hash(mask_path))
        try:
            save_visual_observations(paths.run_directory, identity, video_times_s=prepared.video_times_s,
                                     imu=prepared.imu, raw=raw)
        except OSError as error:
            runtime.console.write(f'{lens} C 纯视觉地图缓存写入失败：{error}', state='诊断')
        observations = raw.placed(selected['placement'], reference_frame='scene')
        T_imu_cam = imu_from_camera(measured)
        imu_times = video_to_imu_seconds(prepared.video_times_s, measured['cam_time_offset_ns'])
        solved = fusion.fuse(imu_times, prepared.imu, {lens: observations}, {lens: np.linalg.inv(T_imu_cam)},
                             values.fusion, values.shared.zupt, options)
    except mapping.MapAcceptanceError as error:
        metadata['map_selection'] = dict(index=None, rejected=error.rejected_maps)
        return np.empty(0), np.empty((0, 3)), dict(metadata, engine_failure=str(error))
    except (ProcessingError, fusion.SceneFusionQualityError) as error:
        return np.empty(0), np.empty((0, 3)), dict(metadata, engine_failure=str(error))

    poses = solved.T_reference_imu @ T_imu_cam
    output = paths.output / 'C_camera.txt'
    write_tum(output, prepared.video_times_s, poses[:, :3, 3],
              Rotation.from_matrix(poses[:, :3, :3]).as_quat(),
              f'{lens} camera, C validation; metric world, t_video in seconds')
    return prepared.video_times_s, poses[:, :3, 3], dict(
        metadata, map_position_fraction=solved.evidence['localization_fraction'])


def trajectory_check(video, detections, execution, *, grid, board, trajectory_configuration,
                     calibration_json, bundle, tag, generator=None):
    """Compare either lens with a board reference on the original video clock."""
    with runtime.timed(execution.timings, tag + '.trajectory', label='C 轨迹重建'):
        times, positions, metadata = (generator or generate_trajectory)(
            video, execution, trajectory_configuration=trajectory_configuration,
            calibration_json=calibration_json, bundle=bundle, tag=tag,
        )
    with runtime.timed(execution.timings, tag + '.reference', label='C 标定板参考计算'):
        reference = board_pnp.board_reference(detections, board_pnp.read_kb4(calibration_json),
                                              grid, parameters=board)
    if 'engine_failure' in metadata:
        return dict(metadata, status='trajectory_failed', validity='invalid', reason=metadata.pop('engine_failure'))
    return dict(metadata, frames=reference['n_frames'],
                **trajectory_metrics.compare(reference, times, positions, parameters=board))
