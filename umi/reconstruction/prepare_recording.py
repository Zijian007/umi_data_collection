"""从已识别的原片准备时间戳、IMU 和可按需生成的镜头视频。"""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from umi.config.parameter_models import ReconstructionParameters, VideoParameters
from umi.core.timing import euroc_ns_to_seconds
from umi.infra import provenance as artifact_identity
from umi.perception.orb.settings import slam_settings_text
from umi.perception.orb.slam import OrbEngine, validate_engines
from umi.perception.video import recording as recording_data
from umi.perception.video.lens import LensSettings, LensVideo
from umi.perception.video.lens import prepare_lens_settings
from umi.perception.video.lens import prepare_lens_videos
from umi.perception.video.recording import RecordingData, RecordingPaths
from umi.store.cache import StageCache
from umi.devices.camera_selection import CalibratedCamera



@dataclass(frozen=True)
class PreparedRecording:
    camera: CalibratedCamera
    paths: RecordingPaths
    lens_settings: LensSettings
    parameters: ReconstructionParameters
    frame_count: int
    lens_videos: tuple[LensVideo, ...]
    video_times_s: np.ndarray  # 原始视频时钟，第一帧约为 0；不含 EuRoC 的人工 +1 s。
    imu: np.ndarray  # 本机 IMU 时间、gyro xyz、acc xyz。
    data: RecordingData

    cores: str = ''
    orb_engine: OrbEngine | None = None
    source_frame_start: int = 0  # 裁剪首帧在原始 INSV 中的帧号。
    full_video_times_s: np.ndarray | None = None
    render_lens: Callable[[str, RecordingPaths, int, int], LensVideo] | None = field(default=None, repr=False)

    def lens_video(self, lens: str) -> LensVideo:
        for video in self.lens_videos:
            if video.lens == lens:
                return video
        if self.render_lens is None or lens not in self.camera.measurements:
            raise ValueError(f'录像没有可用的 {lens} 镜头')
        return self.render_lens(lens, self.paths, self.frame_count, self.source_frame_start)


def lock_measured_rear_rotation(parameters: ReconstructionParameters,
                                camera: CalibratedCamera) -> ReconstructionParameters:
    """Use the installed rotation when the rear calibration was measured."""
    rear = camera.measurements.get('rear', {})
    if rear.get('intrinsics_source') != 'measured' or camera.factory_rear is not None:
        return parameters
    shared = parameters.shared
    poster = shared.poster
    refinement = replace(poster.rear_rotation_refinement, enabled=False)
    return replace(parameters, shared=replace(shared, poster=replace(poster, rear_rotation_refinement=refinement)))


def preparation_inputs(video: Path, camera: CalibratedCamera, video_parameters: VideoParameters) -> dict:
    """建图和任务共用；原片内容已确定设备，标定只决定生成哪些镜头。"""
    return dict(recording_sha256=artifact_identity.file_hash(video),
                lenses=sorted(camera.measurements), video=asdict(video_parameters))


def prepare_recording(recording_path: Path, camera: CalibratedCamera, parameters: ReconstructionParameters, cache_dir: Path, *, cores: str = '',
                      cache: StageCache | None = None, defer_lens_videos: bool = False, require_slam: bool = True) -> PreparedRecording:
    video_parameters = parameters.recording.video
    identity = preparation_inputs(recording_path, camera, video_parameters) if cache else {}
    roots = ('debug/dataset',) if defer_lens_videos else ('debug/dataset', 'debug/lens_videos')
    preparation_identity = dict(identity, products='timestamps_and_imu') if defer_lens_videos else identity

    def render_lens(lens: str, paths: RecordingPaths, frame_count: int, source_frame_start: int) -> LensVideo:
        path = paths.lens_videos / f'{lens}.mp4'
        manifest = path.with_name(f'{lens}_manifest.json')
        if not path.is_file():
            lens_identity = dict(identity, lens=lens, source_frame_start=source_frame_start,
                                 frame_count=frame_count)
            try:
                with (cache.stage('lens_video', f'{camera.serial} {lens} 镜头视频', lens_identity,
                                  paths.output, roots=(str(path.relative_to(paths.output)),
                                  str(manifest.relative_to(paths.output))), link=True)
                      if cache else nullcontext(False)) as reuse:
                    if not reuse:
                        prepare_lens_videos(recording_path, paths, settings, parameters, lenses=(lens,),
                                                          source_frame_start=source_frame_start)
                        if cache and artifact_identity.file_hash(recording_path) != identity['recording_sha256']:
                            raise ValueError('原片在生成镜头视频期间发生变化')
            except Exception:
                path.unlink(missing_ok=True)
                manifest.unlink(missing_ok=True)
                raise
        return settings.for_video(lens, path)

    # 无缓存时（rear 标定等一次性用途）总是重新准备。
    with (cache.stage('prepare', f'{camera.serial} 录像准备', preparation_identity, cache_dir,
                      roots=roots, link=True) if cache else nullcontext(False)) as reuse:
        paths = RecordingPaths(cache_dir)
        paths.logs.mkdir(parents=True, exist_ok=True)
        if reuse:
            extracted_data = RecordingData(json.loads((paths.dataset / 'extract_manifest.json').read_text()), paths.dataset / 'mav0/imu0/data.csv')
        else:
            extracted_data = recording_data.prepare(recording_path, paths, allow_irregular=False,
                frame_step=video_parameters.frame_step)
        if extracted_data.manifest['source']['serial'] != camera.serial:
            raise ValueError('录像设备身份在处理期间发生变化')
        environment = dict(os.environ)
        engine = validate_engines(environment) if require_slam else None
        rear_mask = getattr(camera, 'files', {}).get('rear_mask') if 'rear' in camera.measurements else None
        front_meas = camera.measurements.get('front')
        front_ring_center = (
            (float(front_meas['cx']), float(front_meas['cy']))
            if isinstance(front_meas, dict) and 'cx' in front_meas and 'cy' in front_meas
            else None
        )
        extra_mask_kwargs = {}
        if rear_mask is not None:
            extra_mask_kwargs['rear_mask'] = rear_mask
        if front_ring_center is not None:
            extra_mask_kwargs['front_ring_center'] = front_ring_center
        settings = prepare_lens_settings(environment,
            lens_settings={lens: slam_settings_text(measured, parameters)
                           for lens, measured in camera.measurements.items()},
            front_mask=camera.selected.assets.front_mask if 'front' in camera.measurements else None,
            output=cache_dir / 'settings',
            video=video_parameters,
            **extra_mask_kwargs)
        frame_count = extracted_data.manifest['frames']['n_frames_used']
        if defer_lens_videos:
            lens_videos = ()
        elif reuse:
            lens_videos = tuple(render_lens(lens, paths, frame_count, 0) for lens in camera.measurements)
        else:
            lens_videos = prepare_lens_videos(recording_path, paths, settings, parameters, lenses=tuple(camera.measurements))
        frame_times_s = euroc_ns_to_seconds(np.loadtxt(paths.dataset / 'mav0/cam0/data.csv', delimiter=',', comments='#', usecols=0))
        imu = np.loadtxt(extracted_data.imu_csv, delimiter=',', comments='#')
        imu[:, 0] = euroc_ns_to_seconds(imu[:, 0])
        if len(imu) < 2 or not np.isfinite(imu).all() or not np.all(np.diff(imu[:, 0]) > 0):
            raise ValueError('IMU 数据无效、重复或非递增')
        return PreparedRecording(camera, paths, settings, parameters, frame_count, lens_videos,
                                 frame_times_s, imu, extracted_data,
                                 cores=cores, orb_engine=engine, render_lens=render_lens)
