"""Estimate and reconcile poster scale during map construction."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from umi.core.frame import MAX_FISHEYE_RADIUS_HALF_PX
from umi.core.geometry import imu_from_camera
from umi.perception.poster.geometry import (
    PosterGeometryError,
    camera_model,
    estimate_board,
    project_observations,
    sighting_rms_px,
)
from umi.perception.poster.quality import (
    corner_sigma_px,
    cull_threshold,
    culling_record,
    isolated_cull,
    without_sightings,
)
from umi.reconstruction.estimation.fixed_map import fusion
from umi.reconstruction.estimation.fixed_map.geometry import MapAlignmentError
from umi.config.parameter_models import ReconstructionParameters


class PosterScaleConflict(ValueError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def estimate_scale(observations, map_lens_measurement, rear_measurement, detections, board, initial_scale, parameters: ReconstructionParameters,
                   *, _allow_cull=True):
    """标签只使用连续地图段内的插值；镜头间米制杆臂不能跟地图一起缩放。"""
    scale_options = parameters.scene_map.mapping_poster_scale
    maximum_gap_s = parameters.scene_map.mapping_alignment.maximum_gap_s
    tags = parameters.poster
    detections.validate()
    if (isinstance(rear_measurement, dict) and 'cx' in rear_measurement and 'cy' in rear_measurement
            and hasattr(detections, 'with_principal_disc')):
        detections = detections.with_principal_disc(
            rear_measurement['cx'],
            rear_measurement['cy'],
            max_radius_px=MAX_FISHEYE_RADIUS_HALF_PX,
            minimum_side_px=tags.detection.minimum_side_px,
        )
    evidence = dict(status='insufficient_observations', layout=board.record(), actual_error='not_measured')
    all_times = detections.imu_times_s(rear_measurement['cam_time_offset_ns'])
    selected = np.flatnonzero(detections.usable & (detections.side_px >= tags.detection.minimum_side_px))
    requested_times = np.unique(all_times[selected])
    sampled = fusion.sample_observations(observations, requested_times, maximum_gap_s)
    selected = selected[np.isin(all_times[selected], sampled.imu_times_s)]
    evidence.update(frames=len(sampled.imu_times_s), observations=len(selected),
                    excluded_without_map_support=int(np.sum(detections.usable)-len(selected)))
    if len(sampled.imu_times_s) < scale_options.minimum_observation_times:
        return evidence
    points = np.array([board.corners_m[int(i)] for i in detections.tag_ids[selected]])
    board_extent = np.ptp(points.reshape(-1,3), axis=0)[:2]
    motion = float(np.linalg.norm(np.ptp(sampled.T_reference_camera[:, :3, 3], axis=0))*initial_scale)
    evidence.update(motion_extent_m=motion, board_extent_m=board_extent.tolist())
    if motion < scale_options.minimum_motion_m or np.min(board_extent) < scale_options.minimum_board_extent_m:
        return dict(evidence, status='insufficient_geometry')

    raw = sampled.T_reference_camera[np.searchsorted(sampled.imu_times_s, all_times[selected])].copy()
    origin = sampled.T_reference_camera[:, :3, 3].mean(axis=0)
    raw[:, :3, 3] -= origin  # 消除原始地图大平移造成的尺度/板平移数值相关性。
    map_camera_from_rear = np.linalg.inv(imu_from_camera(map_lens_measurement)) @ imu_from_camera(rear_measurement)

    def cameras(scale):
        metric = raw.copy()
        metric[:, :3, 3] *= scale
        return metric @ map_camera_from_rear

    model = camera_model(rear_measurement)
    pixels = detections.corners_px[selected]
    sigma = corner_sigma_px(pixels, model, tags)
    frame_ids = detections.sample_indices[selected]
    tag_ids = detections.tag_ids[selected]
    seed_cameras = cameras(initial_scale)
    try:
        seed, seed_rms, seed_metrics = estimate_board(
            seed_cameras, points, pixels, model, float('inf'),
            frame_ids=frame_ids, tag_ids=tag_ids, return_metrics=True)
    except PosterGeometryError as error:
        raise PosterScaleConflict(str(error), dict(evidence, status='conflict')) from error

    seed_prediction, _ = project_observations(seed, seed_cameras, points, model)
    cull_limit = cull_threshold(tags)
    cull_mask = sighting_rms_px(seed_prediction, pixels) > cull_limit
    if _allow_cull and isolated_cull(cull_mask, frame_ids, scale_options.minimum_observation_times,
                                    times=all_times[selected], parameters=tags):
        refined = estimate_scale(observations, map_lens_measurement, rear_measurement,
                                 without_sightings(detections, selected, cull_mask), board, initial_scale, parameters,
                                 _allow_cull=False)
        refined.update(**culling_record(cull_mask, selected, frame_ids, tag_ids, all_times[selected], tags,
                                        stage='initialization', minimum_frames=scale_options.minimum_observation_times),
                       pre_cull_reprojection_rms_px=float(seed_rms),
                       pre_cull_reprojection_metrics=seed_metrics)
        return refined

    def unpack(state):
        pose = np.eye(4)
        pose[:3,:3] = Rotation.from_rotvec(state[1:4]).as_matrix()
        pose[:3,3] = state[4:7]
        return float(np.exp(state[0])), pose

    def residual(state):
        scale, pose = unpack(state)
        prediction, _ = project_observations(pose, cameras(scale), points, model)
        return ((prediction-pixels)/sigma[:,:,None]).ravel()

    initial = np.r_[np.log(initial_scale), Rotation.from_matrix(seed[:3,:3]).as_rotvec(), seed[:3,3]]
    lower, upper = np.full(7, -np.inf), np.full(7, np.inf)
    lower[0], upper[0] = np.log(initial_scale)-np.log(10.), np.log(initial_scale)+np.log(10.)
    fit = least_squares(residual, initial, bounds=(lower, upper), loss='huber',
                        f_scale=tags.corners.huber, max_nfev=200)
    scale, pose = unpack(fit.x)
    prediction, camera_points = project_observations(pose, cameras(scale), points, model)
    rms = float(np.sqrt(np.mean(np.sum((prediction-pixels)**2, axis=2))))
    evidence.update(scale=scale, reprojection_rms_px=rms, map_origin_raw=origin.tolist(),
                    T_centered_metric_map_board=pose.tolist(),
                    first_imu_time_s=float(sampled.imu_times_s[0]), last_imu_time_s=float(sampled.imu_times_s[-1]))
    if (not fit.success or not np.isfinite(rms) or np.any(camera_points[:,:,2] <= 0)
            or rms > tags.acceptance.maximum_reprojection_rms_px or fit.active_mask[0]):
        raise PosterScaleConflict('海报尺度优化与静态刚性模型不一致或未收敛', dict(evidence, status='conflict'))
    _, singular, vt = np.linalg.svd(fit.jac, full_matrices=False)
    if singular[-1] <= singular[0]*1e-8:
        return dict(evidence, status='unobservable_scale')
    # 统计不确定度使用已声明像素噪声作下限；不能因无噪声合成输入而变成零。
    variance = max(1., float(np.sum(fit.fun**2)/max(len(fit.fun)-7, 1)))
    covariance = (vt.T / singular**2) @ vt * variance
    relative_std = float(np.sqrt(max(covariance[0,0], 0.)))  # log(scale) 的标准差
    evidence['relative_scale_std'] = relative_std
    if not np.isfinite(relative_std) or relative_std > scale_options.maximum_relative_std:
        return dict(evidence, status='uncertain_scale')
    return dict(evidence, status='estimated')


def combine_scales(imu_scale, imu_std, tag_scale, tag_std, parameters: ReconstructionParameters):
    scale_options = parameters.scene_map.mapping_poster_scale
    values = np.array([imu_scale, imu_std, tag_scale, tag_std])
    if not np.isfinite(values).all() or min(imu_scale, tag_scale) <= 0 or min(imu_std, tag_std) < 0:
        raise ValueError('尺度与统计不确定度必须有限且有效')
    std = np.hypot([imu_std, tag_std], [scale_options.imu_std_floor, scale_options.poster_std_floor])
    logs = np.log([imu_scale, tag_scale])
    difference = float(abs(logs[0]-logs[1]))
    normalized = float(difference/np.linalg.norm(std))
    compatible = (normalized <= scale_options.compatibility_sigma
                  and abs(tag_scale/imu_scale-1.) <= scale_options.maximum_scale_difference)
    weights = 1./std**2
    weights /= weights.sum()
    return dict(compatible=bool(compatible), imu_scale=float(imu_scale), tag_scale=float(tag_scale),
                imu_statistical_std=float(imu_std), tag_statistical_std=float(tag_std),
                imu_std_floor=scale_options.imu_std_floor, tag_std_floor=scale_options.poster_std_floor,
                effective_relative_std=std.tolist(), weights=weights.tolist(), normalized_log_difference=normalized,
                scale=float(np.exp(weights @ logs)), relative_scale_std=float(1./np.linalg.norm(1./std)))


def correct_map_scale(placement, observations, measured, rear_measured, poster_bundle,
                      parameters: ReconstructionParameters, *, apply_scale: bool, recheck_scale: Callable[[float], dict]):
    """Check the poster scale against the map scale, then optionally recheck the merged scale with IMU."""
    report = dict(status='missing_rear_calibration', applied=False, actual_error='not_measured')
    result = deepcopy(placement)
    try:
        if poster_bundle is not None:
            board, detections = poster_bundle
            report = estimate_scale(observations, measured, rear_measured, detections, board, placement['scale'], parameters)
            report['applied'] = False
            if report['status'] == 'estimated':
                merged = combine_scales(placement['scale'], placement['evidence']['relative_scale_std'],
                                        report['scale'], report['relative_scale_std'], parameters)
                report['combination'] = merged
                if not merged['compatible']:
                    raise PosterScaleConflict('海报与 IMU 地图尺度不相容，拒绝加权合并', dict(report, status='conflict'))
                report['status'] = 'diagnostics_only'
                if apply_scale:
                    try:
                        result = recheck_scale(merged['scale'])
                    except ValueError as error:
                        report['inertial_recheck'] = getattr(error, 'diagnostics', {})
                        raise PosterScaleConflict(f'合并尺度未通过惯性复核：{error}', dict(report, status='conflict')) from error
                    result['evidence']['relative_scale_std'] = merged['relative_scale_std']
                    report.update(status='corrected', applied=True)
    except PosterScaleConflict as error:
        report = dict(error.evidence, reason=str(error), applied=False)
        if apply_scale:
            raise MapAlignmentError(str(error), dict(environment_poster=report)) from error
    result['evidence']['environment_poster'] = report
    return result
