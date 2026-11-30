"""读取与对齐单条双手 take 的视频和 TCP 轨迹。"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from umi.core.arms import ARMS
from umi.core.geometry import resample_pose_series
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


@dataclass(frozen=True)
class ArmRecording:
    video: Path
    image_shape: tuple[int, int, int]
    times: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray


@dataclass(frozen=True)
class ExportEpisode:
    task: str
    state: np.ndarray
    arms: dict[str, ArmRecording]
    rows: dict[str, np.ndarray]
    provenance: dict

    def images(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """顺序解码，每手只保留当前的 RGB 帧。"""
        import av

        with ExitStack() as stack:
            sources = [stack.enter_context(av.open(str(self.arms[arm].video))) for arm in ARMS]
            frames = (
                selected_frames(source, self.arms[arm], self.rows[arm])
                for arm, source in zip(ARMS, sources, strict=True)
            )
            yield from zip(*frames, strict=True)


def discover_results(inputs: list[Path]) -> tuple[list[tuple[Path, ResultPaths]], tuple[Path, ...]]:
    results = {}
    skipped = []
    for source in inputs:
        source = source.expanduser().absolute()
        if not source.is_dir():
            raise ValueError(f'目录不存在：{source}')
        batch = (source / 'collection.yaml').is_file() or (source / '.pipeline/manifest.yaml').is_file()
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
        raise ValueError('没有可导出的已发布双手 take' + (f'：{detail}' if detail else ''))
    return list(results.values()), tuple(dict.fromkeys(skipped))


def load_episode(publication: Path, paths: ResultPaths, fps: int) -> ExportEpisode:
    manifest = read_result(paths)
    coordinates = validate_result(paths, manifest)
    directories = published_episode_arms(paths, manifest)
    if set(directories) != set(ARMS) or coordinates.scope == 'local':
        raise ValueError('需要在同一坐标系下发布的双手轨迹')

    arms = {arm: read_recording(directories[arm], paths.data) for arm in ARMS}
    interval = np.asarray(manifest['common_interval_s'], dtype=float)
    if interval.shape != (2,) or not np.isfinite(interval).all() or interval[0] > interval[1]:
        raise ValueError('共同有效时间区间无效')
    start = max(interval[0], *(recording.times[0] for recording in arms.values()))
    end = min(interval[1], *(recording.times[-1] for recording in arms.values()))
    if end < start:
        raise ValueError('左右手轨迹没有共同有效时间')
    times = start + np.arange(int(np.floor((end - start + TIME_TOLERANCE_S) * fps)) + 1) / fps

    states = []
    rows = {}
    for arm, recording in arms.items():
        states.append(resample_tcp(recording, times))
        rows[arm] = nearest_rows(recording.times, times)

    task = manifest.get('instruction', '')
    if not isinstance(task, str):
        raise ValueError('任务文本必须是字符串')
    provenance = dict(
        source=str(publication),
        manifest=str(paths.manifest),
        manifest_digest=canonical_hash(manifest),
        coordinates=asdict(coordinates),
        tcp_frames=manifest.get('tcp_frames', {}),
        common_interval_s=interval.tolist(),
        sampled_interval_s=[float(times[0]), float(times[-1])],
        video_rows={arm: selected.tolist() for arm, selected in rows.items()},
    )
    return ExportEpisode(task, np.concatenate(states, axis=1).astype(np.float32), arms, rows, provenance)


def read_recording(directory: Path, data_root: Path) -> ArmRecording:
    import av

    trajectory = directory / 'trajectory.csv'
    with trajectory.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(('row', *TCP_COLUMNS)).issubset(reader.fieldnames or ()):
            raise ValueError(f'{trajectory} 缺少帧序号或轨迹列')
        values = []
        for index, row in enumerate(reader):
            try:
                if int(row['row']) != index:
                    raise ValueError('row 应从零开始连续编号')
                values.append([float(row[key]) for key in TCP_COLUMNS])
            except (ValueError, TypeError) as error:
                raise ValueError(f'{trajectory} 第 {index + 2} 行无效：{error}') from error
    samples = np.asarray(values, dtype=float)
    if len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError(f'{trajectory} 需要至少两行有限位姿')
    if np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError(f'{trajectory} 任务时间戳需要严格递增')
    if not np.allclose(np.linalg.norm(samples[:, 4:], axis=1), 1, rtol=0, atol=1e-5):
        raise ValueError(f'{trajectory} 四元数长度无效')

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
    return ArmRecording(video, shape, samples[:, 0], samples[:, 1:4], samples[:, 4:])


def resample_tcp(recording: ArmRecording, times: np.ndarray) -> np.ndarray:
    transforms = np.broadcast_to(np.eye(4), (len(recording.times), 4, 4)).copy()
    transforms[:, :3, :3] = Rotation.from_quat(recording.quaternions).as_matrix()
    transforms[:, :3, 3] = recording.positions
    sample_times = np.clip(times, recording.times[0], recording.times[-1])
    poses = resample_pose_series(recording.times, transforms, sample_times)
    quaternions = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    flipped = np.einsum('ij,ij->i', quaternions[:-1], quaternions[1:]) < 0
    quaternions[1:] *= np.cumprod(np.where(flipped, -1, 1))[:, None]
    return np.column_stack((poses[:, :3, 3], quaternions))


def nearest_rows(times: np.ndarray, query: np.ndarray) -> np.ndarray:
    after = np.searchsorted(times, query).clip(1, len(times) - 1)
    before = after - 1
    return np.where(query - times[before] <= times[after] - query + TIME_TOLERANCE_S, before, after)


def selected_frames(container, recording: ArmRecording, rows: np.ndarray) -> Iterator[np.ndarray]:
    from av.video.reformatter import VideoReformatter

    reformatter = VideoReformatter()
    written = count = 0
    for index, frame in enumerate(container.decode(video=0)):
        count = index + 1
        if count > len(recording.times):
            break
        if written < len(rows) and rows[written] == index:
            image = reformatter.reformat(frame, format='rgb24').to_ndarray()
            if image.shape != recording.image_shape:
                raise ValueError(f'{recording.video} 第 {index} 帧分辨率发生变化')
            while written < len(rows) and rows[written] == index:
                yield image
                written += 1
    if count != len(recording.times) or written != len(rows):
        raise ValueError(f'{recording.video} 实际解码帧数与轨迹行数 {len(recording.times)} 不符')
