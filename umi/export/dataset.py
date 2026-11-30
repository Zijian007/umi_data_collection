"""构建并发布本地 LeRobot 数据集。"""

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from umi.export import DEFAULT_LEROBOT_VERSION, LEROBOT_VERSIONS
from umi.export.episode import ARMS, discover_results, load_episode

CAMERAS = dict(left='observation.images.hand_left_color', right='observation.images.hand_right_color')
STATE_KEY = 'observation.state'
STATE_NAMES = [f'{arm}_{field}' for arm in ARMS for field in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')]


@dataclass(frozen=True)
class ExportResult:
    output: Path
    episodes: int
    frames: int
    skipped: tuple[Path, ...]


def export_dataset(
    inputs: list[Path],
    output: Path,
    *,
    repo_id: str,
    fps: int = 30,
    lerobot_version: str = DEFAULT_LEROBOT_VERSION,
) -> ExportResult:
    if type(fps) is not int or fps <= 0:
        raise ValueError('帧率必须是正整数')
    if lerobot_version not in LEROBOT_VERSIONS:
        raise ValueError(f'不支持的 LeRobot 数据集版本：{lerobot_version}')
    output = output.expanduser().absolute()
    output = output.parent.resolve() / output.name
    if output.exists() or output.is_symlink():
        raise ValueError(f'目标目录已存在：{output}')
    sources, skipped = discover_results(inputs)
    if any(output.is_relative_to(paths.run) for _, paths in sources):
        raise ValueError(f'目标目录不能位于已发布轨迹的运行目录内：{output}')

    from av.error import FFmpegError

    dataset_class = _load_lerobot(lerobot_version)
    uses_v3 = lerobot_version == 'v3.0'

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{output.name}.', dir=output.parent) as scratch, ExitStack() as writer:
        staged = Path(scratch) / 'dataset'
        episode_records = []
        endpoints = []
        frame_count = 0
        for index, (publication, paths) in enumerate(sources):
            try:
                episode = load_episode(publication, paths, fps)
                shapes = {arm: episode.arms[arm].image_shape for arm in ARMS}
                if index == 0:
                    camera_shapes = shapes
                    dataset = dataset_class.create(
                        repo_id=repo_id,
                        fps=fps,
                        root=staged,
                        features=dataset_features(shapes),
                        video_backend='pyav',
                    )
                    if uses_v3:
                        writer.callback(dataset.finalize)
                elif shapes != camera_shapes:
                    raise ValueError(f'视频分辨率 {shapes} 与数据集已有的分辨率 {camera_shapes} 不一致')

                for state, (left, right) in zip(episode.state, episode.images(), strict=True):
                    dataset.add_frame(
                        {
                            STATE_KEY: state,
                            CAMERAS['left']: left,
                            CAMERAS['right']: right,
                            'task': episode.task,
                        }
                    )
                if uses_v3:
                    dataset.save_episode(parallel_encoding=False)
                else:
                    dataset.save_episode()
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, AssertionError, FFmpegError) as error:
                raise ValueError(f'{publication} 导出失败：{error or type(error).__name__}') from error
            count = len(episode.state)
            episode_records.append(dict(episode_index=index, frames=count, **episode.provenance))
            endpoints.append((frame_count, episode.task, episode.state[0]))
            if count > 1:
                endpoints.append((frame_count + count - 1, episode.task, episode.state[-1]))
            frame_count += count

        writer.close()
        staged.joinpath('meta/umi_export.json').write_text(
            json.dumps(
                dict(schema_version=1, fps=fps, episodes=episode_records, skipped=list(map(str, skipped))),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + '\n',
            encoding='utf-8',
        )
        reopened = dataset_class(repo_id=repo_id, root=staged, video_backend='pyav')
        info = reopened.meta.info
        written_version = info.codebase_version if uses_v3 else info['codebase_version']
        if written_version != lerobot_version:
            raise ValueError(f'LeRobot 读回的数据集版本应为 {lerobot_version}')
        if reopened.num_episodes != len(episode_records) or len(reopened) != frame_count:
            raise ValueError('LeRobot 读回的 episode 数或帧数与写入不一致')
        if uses_v3:
            if (
                reopened.meta.episodes is None
                or len(reopened.meta.episodes) != len(episode_records)
                or STATE_KEY not in (reopened.meta.stats or {})
            ):
                raise ValueError('LeRobot v3.0 读回的 episode 索引或位姿统计不完整')
        elif len(reopened.meta.episodes_stats) != len(episode_records):
            raise ValueError('LeRobot 读回的 episode 统计数量与写入不一致')
        for index, instruction, state in endpoints:
            sample = reopened[index]
            if sample['task'] != instruction or not np.array_equal(sample[STATE_KEY], state):
                raise ValueError(f'LeRobot 第 {index} 帧的任务文本或轨迹与写入不一致')
            for arm, camera in CAMERAS.items():
                height, width, channels = camera_shapes[arm]
                if tuple(sample[camera].shape) != (channels, height, width):
                    raise ValueError(f'LeRobot 第 {index} 帧的 {arm} 视频图像尺寸无效')
        if output.exists() or output.is_symlink():
            raise ValueError(f'目标目录已存在：{output}')
        staged.rename(output)

    return ExportResult(output, len(episode_records), frame_count, skipped)


def _load_lerobot(version: str):
    if version == 'v2.1':
        from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset
    else:
        from lerobot.datasets.dataset_metadata import CODEBASE_VERSION
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if CODEBASE_VERSION != version:
        raise ValueError(f'需要 LeRobot {version}，当前环境是 {CODEBASE_VERSION}')
    return LeRobotDataset


def dataset_features(shapes: dict) -> dict:
    return {
        STATE_KEY: dict(dtype='float32', shape=(len(STATE_NAMES),), names=STATE_NAMES),
        **{
            camera: dict(dtype='video', shape=shapes[arm], names=['height', 'width', 'channels'])
            for arm, camera in CAMERAS.items()
        },
    }
