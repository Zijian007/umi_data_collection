"""场景录像、标定与运行资产准备。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable


from umi.config import operational_settings as settings
from umi.devices import camera_selection as selection
from umi.infra.execution import daemon_map
from umi.perception.orb import install
from umi.reconstruction.prepare_recording import prepare_recording
from umi.store import layout
from umi.store.cache import StageCache
from umi.devices.camera_selection import CalibratedCamera
from umi.scene.models import Episode
from umi.reconstruction.prepare_recording import PreparedRecording
from umi.scene.models import Scene


if TYPE_CHECKING:
    from umi.infra.terminal import Console
    from umi.scene.maps.binding import BatchMap, MapSelection
    from umi.scene.task.inputs.preflight import EpisodeCheckReport
    from umi.perception.poster.detection import DetectionSnapshot
    from umi.store.cache import CacheAudit


@dataclass(frozen=True)
class ResolvedInputs:
    episode: Episode
    cameras: dict[str, CalibratedCamera]
    map_selection: MapSelection
    identity: dict
    video_offsets_s: dict[str, float]
    check_report: EpisodeCheckReport | None
    synchronization_audit: tuple[str, str]
    batch_map: BatchMap | None
    requested_map: str | None = None
    force: bool = False


@dataclass(frozen=True)
class TaskInputs:
    """场景层准备候选与生成轨迹使用的任务输入。"""
    episode: Episode
    recordings: dict[str, PreparedRecording]
    offsets_s: dict[str, float]
    directory: Path
    arm_cpu_sets: dict[str, str] | None
    cache_audit: CacheAudit | None
    console: Console | None
    detections: dict[str, DetectionSnapshot | None] = field(default_factory=dict)
    poster_pnp_candidates: dict[str, Callable] = field(default_factory=dict)
    work_directory: Path | None = None


def arm_cores(arms: tuple[str, ...], cores: str, *, parallel: bool) -> dict[str, str] | None:
    if not parallel or len(arms) < 2:
        return None
    available = settings.available_cpus(cores)
    if len(available) < settings.values('runtime')['arm_min_cpus'] * len(arms):
        return None
    ordered = sorted(available)
    return {arm: ','.join(map(str, ordered[index::len(arms)])) for index, arm in enumerate(arms)}


def shared_interval(recordings: dict[str, PreparedRecording], offsets_s: dict[str, float]) -> tuple[float, float]:
    start = max(recording.video_times_s[0] + offsets_s[arm] for arm, recording in recordings.items())
    end = min(recording.video_times_s[-1] + offsets_s[arm] for arm, recording in recordings.items())
    return start, end


def prepare_episode_recordings(episode: Episode, cameras: dict[str, CalibratedCamera],
                               video_offsets_s: dict[str, float], *, work_dir: Path, cores: str = '',
                               arm_cores: dict[str, str] | None = None, cache_audit=None,
                               console: Console | None | None = None) -> dict[str, PreparedRecording]:
    """准备各手录像并检查共同时间区间；不估计跨相机时间偏移。"""
    scene = episode.scene
    cache_root = layout.metadata(episode.root, 'cache')
    require_slam = scene.reconstruction_mode not in ('auto', 'poster_vio')

    def prepare(arm: str) -> tuple[str, PreparedRecording]:
        cache = StageCache(cache_root, audit=cache_audit, console=console)
        return arm, prepare_recording(
            episode.recordings[arm], cameras[arm], scene.parameters, work_dir / arm,
            cores=arm_cores[arm] if arm_cores else cores, cache=cache,
            defer_lens_videos=True, require_slam=require_slam)

    arms = tuple(episode.recordings)
    if arm_cores and len(arms) > 1:
        # Each arm has independent source/cache directories and an already
        # partitioned CPU set. Parallelize timestamp and IMU preparation
        # without creating nested task-level parallelism.
        prepared = dict(daemon_map(prepare, arms))
    else:
        prepared = dict(prepare(arm) for arm in arms)
    start, end = shared_interval(prepared, video_offsets_s)
    if start >= end:
        raise ValueError('左右手录像在任务时间轴上没有重叠')
    return prepared


def select_camera(recording_path: Path, scene: Scene) -> CalibratedCamera:
    return selection.select_calibrated_camera(
        recording_path, scene.devices, rear_calibrations=scene.rear_calibrations,
        include_rear=scene.tag_layout is not None, dual=scene.mode == 'dual',
        require_poster=scene.parameters.backends.scene_map.poster.tag_fusion_enabled, check_forward_kb4=install.require_forward_kb4)


def select_cameras(recording_paths: dict, scene: Scene, expected_serials: dict | None = None) -> dict[str, CalibratedCamera]:
    cameras = {arm: select_camera(recording_path, scene) for arm, recording_path in recording_paths.items()}
    if expected_serials is not None and any(camera.serial != expected_serials[arm] for arm, camera in cameras.items()):
        raise ValueError('INSV 内部序列号与任务清单不一致')
    if len({camera.serial for camera in cameras.values()}) != len(cameras):
        raise ValueError('左右手必须来自两台不同序列号的相机')
    return cameras


def select_task_cameras(episode: Episode, mode: str) -> dict[str, CalibratedCamera]:
    scene = replace(episode.scene, mode=mode, devices=episode.session.devices,
                    rear_calibrations=selection.rear_files(episode.session.devices))
    return select_cameras(episode.recordings, scene, episode.serials)
