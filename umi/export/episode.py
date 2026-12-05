"""读取与对齐单条双手 take 的视频、位姿与夹爪轨迹。"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from umi.core.arms import ARMS
from umi.core.geometry import resample_pose_series
from umi.devices.gripper_assets import validate_close_threshold_mm
from umi.export.defaults import is_batch_directory
from umi.export.frames import (
    DEFAULT_POSE_TARGET,
    IDENTITY_ARM_POSE,
    POSE_FRAME,
    matrix_to_rot6d,
    resolve_pose_transforms,
)
from umi.infra.provenance import canonical_hash
from umi.store.task_results import (
    TCP_COLUMNS,
    ResultPaths,
    published_episode_arms,
    read_result,
    result_paths,
    validate_result,
)

TIME_TOLERANCE_S = 1e-9  # trajectory.csv 保留 9 位小数
TAG_DISTANCE_COLUMNS = ('tag_distance_mm', 'tag_distance_valid')


@dataclass(frozen=True)
class ArmRecording:
    video: Path
    image_shape: tuple[int, int, int]
    times: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    tag_distance_mm: np.ndarray
    tag_distance_valid: np.ndarray

    @property
    def valid_tag_times(self) -> np.ndarray:
        return self.times[self.tag_distance_valid]

    @property
    def valid_tag_distances(self) -> np.ndarray:
        return self.tag_distance_mm[self.tag_distance_valid]


@dataclass(frozen=True)
class ExportEpisode:
    task: str
    state: np.ndarray
    action: np.ndarray
    arms: dict[str, ArmRecording]
    rows: dict[str, np.ndarray]
    provenance: dict

    @property
    def active_arms(self) -> tuple[str, ...]:
        return tuple(arm for arm in ARMS if arm in self.arms)

    def images(self, *, image_size: int | None = None) -> Iterator[tuple[np.ndarray, ...]]:
        """顺序解码，每手只保留当前的 RGB 帧。"""
        import av

        active = self.active_arms
        with ExitStack() as stack:
            sources = [stack.enter_context(av.open(str(self.arms[arm].video))) for arm in active]
            frames = (
                selected_frames(source, self.arms[arm], self.rows[arm], image_size=image_size)
                for arm, source in zip(active, sources, strict=True)
            )
            yield from zip(*frames, strict=True)


def _expand_scene_batches(source: Path) -> list[Path]:
    if (
        is_batch_directory(source)
        or (source / 'episode.json').is_file()
        or (source / 'results').exists()
        or (source / 'results').is_symlink()
    ):
        return []
    return sorted((child for child in source.iterdir() if is_batch_directory(child)), key=lambda item: item.name)


def discover_results(inputs: list[Path]) -> tuple[list[tuple[Path, ResultPaths]], tuple[Path, ...]]:
    results = {}
    skipped = []
    for raw in inputs:
        raw_path = raw.expanduser().absolute()
        if not raw_path.is_dir():
            raise ValueError(f'目录不存在：{raw_path}')
        scene_batches = _expand_scene_batches(raw_path)
        sources = scene_batches if scene_batches else [raw_path]
        for source in sources:
            batch = is_batch_directory(source)
            if batch:
                candidates = {source / record.name for record in (source / '.pipeline/tasks').glob('*') if record.is_dir()}
                candidates.update(
                    child
                    for child in source.iterdir()
                    if child.is_dir()
                    and (child.name.startswith('take_') or (child / 'results').exists() or (child / 'results').is_symlink())
                )
                takes = sorted(candidates)
            else:
                takes = [source]
            for take in takes:
                result = take / 'results'
                publication = result if batch or result.exists() or result.is_symlink() else take
                if batch and not publication.exists() and not publication.is_symlink():
                    skipped.append(take)
                    continue
                paths = result_paths(publication)
                if not paths.manifest.is_file():
                    raise ValueError(f'找不到已发布的结果清单：{publication}')
                if paths.manifest in results:
                    raise ValueError(f'重复输入：{publication}（也来自 {results[paths.manifest][0]}）')
                results[paths.manifest] = (publication, paths)
    if not results:
        detail = '、'.join(str(take) for take in skipped)
        raise ValueError('没有可导出的已发布 take' + (f'：{detail}' if detail else ''))
    return list(results.values()), tuple(dict.fromkeys(skipped))


def _read_threshold_from_json(path: Path) -> float | None:
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or 'close_threshold_mm' not in document:
        return None
    return validate_close_threshold_mm(document['close_threshold_mm'])


def _resolve_close_threshold(arm: str, manifest: dict, paths: ResultPaths) -> tuple[float, str]:
    tag_report = (manifest.get('tag_distance') or {}).get(arm)
    if isinstance(tag_report, dict) and 'close_threshold_mm' in tag_report:
        return validate_close_threshold_mm(tag_report['close_threshold_mm']), 'episode.tag_distance'

    serial = (((manifest.get('inputs') or {}).get('cameras') or {}).get(arm) or {}).get('serial')
    if isinstance(serial, str) and serial:
        evidence_file = paths.evidence / 'devices' / serial / 'tag_distance.json'
        if (threshold := _read_threshold_from_json(evidence_file)) is not None:
            return threshold, f'evidence:{serial}'

    kit_td = (((((manifest.get('kit') or {}).get('arms') or {}).get(arm) or {}).get('gripper') or {}).get('tag_distance'))
    if isinstance(kit_td, dict) and 'close_threshold_mm' in kit_td:
        return validate_close_threshold_mm(kit_td['close_threshold_mm']), 'kit.tag_distance'
    if isinstance(kit_td, str) and kit_td:
        path = Path(kit_td)
        if (threshold := _read_threshold_from_json(path)) is not None:
            return threshold, f'kit:{path}'

    raise ValueError(f'{paths.manifest} 缺少 {arm} 的 close_threshold_mm，请在夹爪 tag_distance 配置中显式填写')


def load_episode(
    publication: Path, paths: ResultPaths, fps: int, *, pose_target: str = DEFAULT_POSE_TARGET
) -> ExportEpisode:
    manifest = read_result(paths)
    coordinates = validate_result(paths, manifest)
    directories = published_episode_arms(paths, manifest)
    active_arms = tuple(arm for arm in ARMS if arm in directories)
    if not active_arms or set(directories) - set(ARMS) or coordinates.scope == 'local':
        raise ValueError('需要在非局部坐标系下发布的单手或双手轨迹')
    pose_transforms, alignment = resolve_pose_transforms(
        pose_target, manifest.get('tcp_frames') or {}, arms=active_arms
    )
    thresholds = {arm: _resolve_close_threshold(arm, manifest, paths) for arm in active_arms}

    arms = {arm: read_recording(directories[arm], paths.published) for arm in active_arms}
    interval = np.asarray(manifest['common_interval_s'], dtype=float)
    if interval.shape != (2,) or not np.isfinite(interval).all() or interval[0] > interval[1]:
        raise ValueError('共同有效时间区间无效')
    start = max(
        interval[0],
        *(recording.times[0] for recording in arms.values()),
        *(recording.valid_tag_times[0] for recording in arms.values()),
    )
    end = min(
        interval[1],
        *(recording.times[-1] for recording in arms.values()),
        *(recording.valid_tag_times[-1] for recording in arms.values()),
    )
    if end < start:
        raise ValueError('轨迹与有效夹爪测距没有共同时间区间')
    times = start + np.arange(int(np.floor((end - start + TIME_TOLERANCE_S) * fps)) + 1) / fps

    states = []
    rows = {}
    for arm in ARMS:
        if arm in arms:
            threshold, _ = thresholds[arm]
            states.append(
                resample_tcp(
                    arms[arm],
                    times,
                    post_transform=pose_transforms[arm],
                    close_threshold_mm=threshold,
                )
            )
            rows[arm] = nearest_rows(arms[arm].times, times)
        else:
            states.append(np.broadcast_to(IDENTITY_ARM_POSE, (len(times), len(IDENTITY_ARM_POSE))).copy())

    state = np.concatenate(states, axis=1).astype(np.float32)
    action = np.empty_like(state)
    if len(state) > 1:
        action[:-1] = state[1:]
    action[-1] = state[-1]

    task = manifest.get('instruction', '')
    if not isinstance(task, str):
        raise ValueError('任务文本必须是字符串')
    provenance = dict(
        source=str(publication),
        manifest=str(paths.manifest),
        manifest_digest=canonical_hash(manifest),
        arms=list(active_arms),
        pose_frame=POSE_FRAME,
        coordinates=asdict(coordinates),
        tcp_frames=manifest.get('tcp_frames', {}),
        pose_target=pose_target,
        pose_frame_alignment=alignment,
        gripper={
            arm: dict(
                close_threshold_mm=thresholds[arm][0],
                threshold_source=thresholds[arm][1],
                valid_interval_s=[float(arms[arm].valid_tag_times[0]), float(arms[arm].valid_tag_times[-1])],
            )
            for arm in active_arms
        },
        common_interval_s=interval.tolist(),
        sampled_interval_s=[float(times[0]), float(times[-1])],
        video_rows={arm: selected.tolist() for arm, selected in rows.items()},
    )
    if len(active_arms) < len(ARMS):
        provenance['inactive_arm_fill'] = 'identity_pose'
    return ExportEpisode(task, state, action, arms, rows, provenance)


def read_recording(directory: Path, data_root: Path) -> ArmRecording:
    import av

    trajectory = directory / 'trajectory.csv'
    with trajectory.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(('row', *TCP_COLUMNS, *TAG_DISTANCE_COLUMNS)).issubset(reader.fieldnames or ()):
            raise ValueError(f'{trajectory} 缺少帧序号、轨迹或夹爪测距列')
        values = []
        distances = []
        valid_flags = []
        for index, row in enumerate(reader):
            try:
                if int(row['row']) != index:
                    raise ValueError('row 应从零开始连续编号')
                values.append([float(row[key]) for key in TCP_COLUMNS])
                raw_valid = row['tag_distance_valid']
                if raw_valid not in ('0', '1'):
                    raise ValueError(f'tag_distance_valid 无效：{raw_valid!r}')
                is_valid = raw_valid == '1'
                valid_flags.append(is_valid)
                if is_valid:
                    distance = float(row['tag_distance_mm'])
                    if not np.isfinite(distance):
                        raise ValueError('有效行的 tag_distance_mm 必须有限')
                    distances.append(distance)
                else:
                    distances.append(np.nan)
            except (ValueError, TypeError) as error:
                raise ValueError(f'{trajectory} 第 {index + 2} 行无效：{error}') from error
    samples = np.asarray(values, dtype=float)
    tag_distances = np.asarray(distances, dtype=float)
    tag_valid = np.asarray(valid_flags, dtype=bool)
    if len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError(f'{trajectory} 需要至少两行有限位姿')
    if np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError(f'{trajectory} 任务时间戳需要严格递增')
    if not np.allclose(np.linalg.norm(samples[:, 4:], axis=1), 1, rtol=0, atol=1e-5):
        raise ValueError(f'{trajectory} 四元数长度无效')
    if not np.any(tag_valid):
        raise ValueError(f'{trajectory} 缺少有效的 tag_distance_mm 观测')

    video = (directory / 'front.mp4').resolve()
    if not video.is_relative_to(data_root) or not video.is_file():
        raise ValueError(f'{directory} 的 front.mp4 缺失或越界')
    with av.open(str(video)) as container:
        if len(container.streams.video) != 1:
            raise ValueError(f'{video} 需要一个视频流')
        stream = container.streams.video[0]
        shape = (stream.height, stream.width, 3)
        if stream.frames and stream.frames != len(samples):
            raise ValueError(f'{video} 视频帧数 {stream.frames} 与轨迹行数 {len(samples)} 不符')
    return ArmRecording(video, shape, samples[:, 0], samples[:, 1:4], samples[:, 4:], tag_distances, tag_valid)


def resample_gripper(recording: ArmRecording, times: np.ndarray, *, close_threshold_mm: float) -> np.ndarray:
    """在有效标签中心距之间线性插值，再按阈值二值化为 0（开）/ 1（闭）。"""
    valid_times = recording.valid_tag_times
    valid_distances = recording.valid_tag_distances
    query = np.clip(times, valid_times[0], valid_times[-1])
    interpolated_mm = np.interp(query, valid_times, valid_distances)
    return np.where(interpolated_mm <= close_threshold_mm, 1.0, 0.0)


def resample_tcp(
    recording: ArmRecording,
    times: np.ndarray,
    *,
    post_transform: np.ndarray | None = None,
    close_threshold_mm: float,
) -> np.ndarray:
    transforms = np.broadcast_to(np.eye(4), (len(recording.times), 4, 4)).copy()
    transforms[:, :3, :3] = Rotation.from_quat(recording.quaternions).as_matrix()
    transforms[:, :3, 3] = recording.positions
    sample_times = np.clip(times, recording.times[0], recording.times[-1])
    poses = resample_pose_series(recording.times, transforms, sample_times)
    if post_transform is not None:
        poses = poses @ post_transform
    rot6d = matrix_to_rot6d(poses[:, :3, :3])
    gripper = resample_gripper(recording, times, close_threshold_mm=close_threshold_mm)
    return np.column_stack((poses[:, :3, 3], rot6d, gripper))


def nearest_rows(times: np.ndarray, query: np.ndarray) -> np.ndarray:
    after = np.searchsorted(times, query).clip(1, len(times) - 1)
    before = after - 1
    return np.where(query - times[before] <= times[after] - query + TIME_TOLERANCE_S, before, after)


def selected_frames(
    container,
    recording: ArmRecording,
    rows: np.ndarray,
    *,
    image_size: int | None = None,
) -> Iterator[np.ndarray]:
    from av.video.reformatter import Interpolation, VideoReformatter

    reformatter = VideoReformatter()
    written = count = 0
    for index, frame in enumerate(container.decode(video=0)):
        count = index + 1
        if count > len(recording.times):
            break
        if written < len(rows) and rows[written] == index:
            if (frame.height, frame.width, 3) != recording.image_shape:
                raise ValueError(f'{recording.video} 第 {index} 帧分辨率发生变化')
            if image_size is not None and (image_size, image_size) != (frame.height, frame.width):
                interpolation = (
                    Interpolation.AREA
                    if image_size < max(frame.height, frame.width)
                    else Interpolation.BICUBIC
                )
                image = reformatter.reformat(
                    frame,
                    width=image_size,
                    height=image_size,
                    format='rgb24',
                    interpolation=interpolation,
                ).to_ndarray()
            else:
                image = reformatter.reformat(frame, format='rgb24').to_ndarray()
            while written < len(rows) and rows[written] == index:
                yield image
                written += 1
    if count != len(recording.times) or written != len(rows):
        raise ValueError(f'{recording.video} 实际解码帧数与轨迹行数 {len(recording.times)} 不符')
