"""Rear trajectory backend; calibration lifecycle and board evaluation are shared."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
from scipy.spatial.transform import Rotation

from umi.core.geometry import imu_from_camera
from umi.core.timing import video_to_imu_seconds
from umi.devices import calibration_assets as assets
from umi.devices import registry
from umi.infra import provenance as artifact_identity
from umi.reconstruction import orb_mapping as mapping
from umi.reconstruction.estimation.fixed_map import fusion
from umi.reconstruction.prepare_recording import prepare_recording
from umi.devices import camera_selection
from umi.perception.orb.install import require_forward_kb4
from umi.store.tum import write_tum


def generate_trajectory(video, execution, *, trajectory_configuration, calibration_json, bundle, tag, front, options):
    parameters = assets.read_basalt(calibration_json)
    # The trajectory runtime always requires a front visual configuration for
    # masks/settings, even when this independent validation uses only rear for
    # SLAM and fusion. Keep the registered front measurement alongside the
    # candidate rear measurement; dropping it makes prepare_lens_settings() reject
    # the run before C can be evaluated.
    camera = replace(front, measurements=dict(front.measurements, rear=parameters),
                     files=dict(front.files, rear=calibration_json))
    paths = execution.paths
    prepared = prepare_recording(video, camera, trajectory_configuration.values, paths.work/'C_trajectory', cores=execution.cores or '')
    atlas = mapping.build(prepared, 'rear', paths.work/'C_map')
    selected, raw = mapping.choose_map(prepared, 'rear', atlas.archive, paths.work/'C_localize', options)
    obs = raw.placed(selected['placement'], reference_frame='scene')
    T_cam_imu = np.linalg.inv(imu_from_camera(parameters))
    solved = fusion.fuse(video_to_imu_seconds(prepared.video_times_s, parameters['cam_time_offset_ns']), prepared.imu,
        dict(rear=obs), dict(rear=T_cam_imu), trajectory_configuration.values.fusion,
        trajectory_configuration.values.shared.zupt, options)
    poses = solved.T_reference_imu @ imu_from_camera(parameters)
    write_tum(paths.output/'C_camera.txt', prepared.video_times_s, poses[:, :3, 3],
        Rotation.from_matrix(poses[:, :3, :3]).as_quat(), 'rear camera, independent C validation; metric world, t_video in seconds')
    return prepared.video_times_s, poses[:, :3, 3], dict(map_position_fraction=solved.evidence['localization_fraction'])


def prepare_backend(source, output, trajectory_configuration):
    from umi.calibration.pipeline.inputs import rear_validation_parameters

    devices = {source.camera_serial: registry.pin(source.camera_serial)}
    front = camera_selection.select_calibrated_camera(source.recordings.c, devices,
                                                      check_forward_kb4=require_forward_kb4)
    options = rear_validation_parameters()
    generator = partial(generate_trajectory, front=front, options=options)
    identity = dict(kind='rear', scene_parameters=options.record(), camera=devices,
        files={key: artifact_identity.file_hash(path) for key, path in front.files.items() if path is not None})
    return generator, identity
