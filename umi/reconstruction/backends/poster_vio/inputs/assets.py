"""Prepare the recorded inputs used by Poster VIO."""
from __future__ import annotations

import csv
import os
import shutil
from contextlib import contextmanager
from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from umi.config import operational_settings as settings
from umi.core.frame import CROP, SRC_H, SRC_W
from umi.core.geometry import imu_from_camera
from umi.core.timing import video_to_imu_seconds
from umi.infra.execution import OperationCancelled, cancellation_scope, daemon_map
from umi.infra.files import write_json
from umi.infra.provenance import file_hash
from umi.perception.orb import slam
from umi.perception.poster import detection
from umi.perception.video.decode import configure_decoder
from umi.reconstruction import orb_mapping as mapping
from umi.reconstruction.backends.poster_vio.constraints import front_map
from umi.reconstruction.backends.poster_vio.models import natural_camera
from umi.reconstruction.backends.poster_vio.track import track_frames
from umi.reconstruction.estimation.map_information import camera_covariance


if TYPE_CHECKING:
    from umi.reconstruction.backends.poster_vio.inputs.prepare import VioTaskInput


def _read_feature_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError('poster_vio 自然特征遮手图必须是可读取的正方形图像')
    # X3 assets mark occlusion with nonzero pixels, the inverse of OpenCV's feature mask.
    return np.where(cv2.resize(mask, (CROP, CROP), interpolation=cv2.INTER_NEAREST) == 0,
                    255, 0).astype(np.uint8)


def _selected_exposures(frames, selected):
    import av

    reformatter = av.video.reformatter.VideoReformatter()
    threads = min(4, max(1, settings.values('runtime')['decode_threads']))
    max_index = max(selected)
    for index, frame in enumerate(frames):
        if index in selected:
            timestamp = float(frame.pts * frame.time_base) if frame.pts is not None and frame.time_base else None
            gray = (reformatter.reformat(frame, format='gray', threads=threads).to_ndarray()
                    if isinstance(frame, av.VideoFrame) else frame.to_ndarray(format='gray'))
            yield index, gray, timestamp
            if index == max_index:
                break


def track_cameras(video, cameras, *, masks=None, **options):
    """Decode X3 exposures once and feed both lens trackers."""
    import av

    masks = masks or {}
    cameras = tuple(replace(item, feature_mask=_read_feature_mask(masks[item.camera]))
                    if item.camera in masks else item for item in cameras)

    @contextmanager
    def read_frames(selected):
        with av.open(str(video)) as container:
            if len(container.streams.video) != 1:
                raise ValueError('poster_vio 自然特征需要单路 X3 原片')
            stream = container.streams.video[0]
            if (stream.codec_context.width, stream.codec_context.height) != (SRC_W, SRC_H):
                raise ValueError('poster_vio 自然特征需要原始 3840×1920 X3 录像')
            configure_decoder(stream)
            yield _selected_exposures(container.decode(stream), selected)

    return track_frames(cameras, read_frames, **options)


def specifications(inputs: VioTaskInput, arms: tuple[str, ...]) -> dict[str, dict]:
    """套件声明的各手夹爪基座标签；批次关闭基座标签时为空。"""
    specs = {}
    for arm in arms:
        spec = (getattr(inputs.recordings[arm].camera, 'base_tag', None)
                if inputs.base_tag_enabled else None)
        if spec is not None:
            specs[arm] = dict(id=int(spec['id']), size_m=float(spec['size_mm']) / 1000.,
                              dictionary=spec.get('dictionary', 'DICT_4X4_100'))
    return specs


def clock_offsets(inputs: VioTaskInput, arms: tuple[str, ...]) -> dict[str, float]:
    """Convert native IMU times to task time for cross-arm observations."""
    return {arm: float(inputs.offsets_s[arm])
            - inputs.recordings[arm].camera.measurements['front']['cam_time_offset_ns'] * 1e-9
            for arm in arms}


def detect_base_tags(inputs: VioTaskInput, arms: tuple[str, ...], board, base_tag_specs: dict):
    owners_by_tag_id = {spec['id']: arm for arm, spec in base_tag_specs.items()}
    if len(owners_by_tag_id) != len(base_tag_specs):
        raise ValueError('双手 base tag ID 必须唯一')
    if len(arms) > 1 and set(owners_by_tag_id) & set(board.ids):
        raise ValueError('base tag ID 不能与环境海报 ID 冲突')

    base_tag_cache_dirs = {}
    if len(arms) > 1 and base_tag_specs:
        def prepare_base_tag_cache(arm: str):
            cache_dir = inputs.base_tag_cache / arm
            detection.cached(
                inputs.videos[arm], cache_dir,
                detection.DetectionSettings(border_bits=1, frame_step=inputs.frame_step, full_frame_every=1,
                    ids=tuple(sorted(owners_by_tag_id)), lens='front',
                    minimum_side_px=inputs.parameters.shared.poster.detection.minimum_side_px),
                progress=inputs.console.write, cache_audit=inputs.cache_audit,
                stage='base_tags', label='基座标签')
            return arm, cache_dir

        base_tag_started = monotonic()
        inputs.console.write('基座标签检测（双手并行）', recording=inputs.name, step=(2, 3))
        base_tag_cache_dirs = dict(daemon_map(prepare_base_tag_cache, arms))
        inputs.console.write(
            f'基座标签检测耗时 {monotonic() - base_tag_started:.1f}s',
            recording=inputs.name, step=(2, 3))
    return owners_by_tag_id, base_tag_cache_dirs


def stage_observations(directory, snapshot, base_cache):
    """Keep the exact detector artifacts with the attempt and return their data."""
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(snapshot.directory / 'observations.npz', directory / 'observations.npz')
    base = None
    if base_cache is not None:
        frozen = directory / 'base_tag_observations.npz'
        shutil.copyfile(base_cache / 'observations.npz', frozen)
        base = detection.load_observations(frozen)
    return snapshot.observations, base


def build_front_map(recording, directory, stride, *, cancel_event=None):
    """Build the front monocular atlas and relocalize to extract frame information."""
    try:
        with cancellation_scope(cancel_event):
            if cancel_event is not None and cancel_event.is_set():
                raise OperationCancelled('工作镜头地图准备已取消')
            context = mapping.orb_context(recording)
            if stride > 0 and slam.supports_inprocess_localization(context):
                directory.mkdir(parents=True)
                (directory / 'logs').mkdir()
                _, (localization,) = slam.build_and_localize_maps(
                    (recording.lens_video('front'),), context, directory,
                    front_information_stride=stride,
                )
            else:
                atlas = mapping.build(recording, 'front', directory)
                if cancel_event is not None and cancel_event.is_set():
                    raise OperationCancelled('工作镜头地图准备已取消')
                (localization,) = slam.relocalize_all_maps((atlas,), context, directory,
                                                           front_information_stride=stride)
    finally:
        # 建图留下的软链接指向临时 work/；运行目录必须自包含，否则二次复用会报资产越界或缺失。
        if directory.exists():
            for linked in directory.rglob('*'):
                if linked.is_symlink():
                    target = linked.resolve()
                    linked.unlink()
                    if target.is_file():
                        try:
                            os.link(target, linked)
                        except OSError:
                            shutil.copy2(target, linked)
    return localization


def align_front_map(recording, item, localization, *, rejections: list[dict] | None = None):
    """Align localized front-map segments to the arm's IMU seed poses and time grid."""
    camera = recording.camera.measurements['front']
    mount = imu_from_camera(camera)
    times = np.round(video_to_imu_seconds(recording.video_times_s, camera['cam_time_offset_ns']), 9)
    groups = {}
    with localization.frames_csv.open() as stream:
        for row in csv.DictReader(stream):
            if row['ok'] != '1' or row['state'] != '2':
                continue
            covariance = camera_covariance(row['camera_information'])
            if covariance is None:
                continue
            frame = int(row['frame_idx'])
            rotation = Rotation.from_quat([float(row[k]) for k in ('qx', 'qy', 'qz', 'qw')]).as_matrix()
            position = [float(row[k]) for k in ('tx', 'ty', 'tz')]
            groups.setdefault(row['map'], []).append((times[frame], position, rotation, covariance))

    return front_map.align_observations(groups, item.times_s, item.seed_poses, mount, rejections=rejections)


def prepare_front_map(recording, item, directory, stride, *, cancel_event=None, rejections: list[dict] | None = None):
    return align_front_map(
        recording, item, build_front_map(recording, directory, stride, cancel_event=cancel_event),
        rejections=rejections)


def freeze_inputs(inputs, request, solve_inputs, board, diagnostics, shared_gravity):
    artifacts = _write_numerical_inputs(inputs, solve_inputs)
    write_json(inputs.directory / 'poster_vio' / 'inputs.json', dict(
        kind='umi_poster_vio_inputs', schema_version=1,
        board=board.record(), camera_assets=request.camera_assets, imu_assets=request.imu_assets,
        assets=artifacts, diagnostics=diagnostics, shared_gravity_m_s2=shared_gravity.tolist(),
        coordinate=request.coordinate_record, base_tag_specs=request.base_tag_specs,
        clock_offsets_s=request.clock_offsets_s,
        **(dict(front_map_selection=request.front_map_selection) if request.front_map_selection else {}),
        scene_map_priors_used=False))


def _write_numerical_inputs(inputs: VioTaskInput, solve_inputs) -> dict:
    """把每手冻结的数值输入写成 numerical_inputs.npz，返回各手输入文件的内容哈希。"""
    assets = {}
    for item in solve_inputs:
        directory = inputs.directory / 'poster_vio' / item.arm
        arrays = dict(times_s=item.times_s, imu=item.imu, seed_poses=item.seed_poses,
                      T_cam_imu=item.T_cam_imu, board_points_m=item.board_points_m, pixels=item.pixels,
                      tag_indices=item.tag_indices, gravity_m_s2=item.gravity_m_s2,
                      initial_acc_bias=item.initial_acc_bias, seed_velocities=item.seed_velocities,
                      initial_gyro_bias=item.initial_gyro_bias, tag_holdout_mask=item.tag_holdout_mask,
                      tag_initialization_mask=item.tag_initialization_mask, single_tag_factor_mask=item.single_tag_factor_mask,
                      base_tag_indices=item.base_tag_indices,
                      base_tag_present=np.array(item.T_imu_base_tag is not None),
                      T_imu_base_tag=item.T_imu_base_tag if item.T_imu_base_tag is not None else np.eye(4))
        observation = item.observation
        arrays.update(base_tag_times_s=observation.base_tag_times_s,
                      base_tag_ids=observation.base_tag_ids,
                      base_tag_target_arms=np.asarray(observation.base_tag_target_arms, dtype='U5'),
                      base_tag_corners_px=observation.base_tag_corners_px)
        for lens in ('front', 'rear'):
            calibration = natural_camera(item, lens)
            arrays[f'natural_{lens}_T_cam_imu'] = calibration.T_cam_imu
            arrays[f'natural_{lens}_intrinsics'] = np.array([
                getattr(calibration.model, name) for name in ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'k3', 'k4')])
        for index, segment in enumerate(item.front_maps):
            for key, value in vars(segment).items():
                arrays[f'front_map_{index}_{key}'] = np.asarray(value)
        for track in item.natural_tracks:
            for key in ('node_indices', 'pixels', 'initial_point_m'):
                arrays[f'track_{track["camera"]}_{track["track_id"]}_{key}'] = track[key]
            arrays[f'track_{track["camera"]}_{track["track_id"]}_revisit_count'] = track.get('revisit_count', 0)
            arrays[f'track_{track["camera"]}_{track["track_id"]}_holdout_mask'] = track.get(
                'holdout_mask', np.zeros(len(track['pixels']), dtype=bool))
        np.savez_compressed(directory / 'numerical_inputs.npz', **arrays)
        assets[item.arm] = {name: file_hash(directory / name)
                            for name in ('observations.npz', 'numerical_inputs.npz')}
        if (directory / 'base_tag_observations.npz').is_file():
            assets[item.arm]['base_tag_observations.npz'] = file_hash(directory / 'base_tag_observations.npz')
    return assets
