"""构建并发布本地 LeRobot 数据集。"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from umi.devices.gripper_assets import validate_gripper_range_mm
from umi.export import (
    DEFAULT_GRIPPER_ACTION_CLOSE_THRESHOLD,
    DEFAULT_GRIPPER_ACTION_LEAD_S,
    DEFAULT_GRIPPER_ACTION_OPEN_THRESHOLD,
    DEFAULT_GRIPPER_MODE,
    DEFAULT_LEROBOT_VERSION,
    DEFAULT_POSE_TARGET,
    GRIPPER_MODES,
    LEROBOT_VERSIONS,
    POSE_TARGETS,
)
from umi.export.episode import ARMS, discover_results, load_episode, validate_gripper_action_params
from umi.export.frames import POSE_FRAME
from umi.export.video import prepare_v21_episode
from umi.infra.execution import available_cpu_count

CAMERAS = dict(left='observation.images.hand_left_color', right='observation.images.hand_right_color')
STATE_KEY = 'state.pose'
ACTION_KEY = 'action.pose'
POSE_SIDE_FIELDS = ('x', 'y', 'z', *(f'rot6d_{i}' for i in range(6)), 'gripper')
POSE_NAMES = [f'{arm}_{field}' for arm in ARMS for field in POSE_SIDE_FIELDS]


@dataclass(frozen=True)
class ExportResult:
    output: Path
    episodes: int
    frames: int
    skipped: tuple[Path, ...]


def _episode_label(publication: Path) -> str:
    parent = publication.parent
    if publication.name == 'results' and parent.parent.name:
        return f'{parent.parent.name}/{parent.name}'
    return parent.name or str(publication)


def _write_v21_episode(
    dataset,
    index: int,
    task: str,
    state: np.ndarray,
    action: np.ndarray,
    video_stats: dict[str, dict[str, np.ndarray]],
) -> None:
    import datasets
    from lerobot.common.datasets.compute_stats import compute_episode_stats
    from lerobot.common.datasets.utils import check_timestamps_sync, get_episode_data_index

    length = len(state)
    if dataset.meta.get_task_index(task) is None:
        dataset.meta.add_task(task)
    task_index = dataset.meta.get_task_index(task)
    start_index = dataset.meta.total_frames

    timestamps = np.arange(length, dtype=np.float32) / np.float32(dataset.fps)
    episode_buffer = {
        'index': np.arange(start_index, start_index + length, dtype=np.int64),
        'episode_index': np.full((length,), index, dtype=np.int64),
        'frame_index': np.arange(length, dtype=np.int64),
        'timestamp': timestamps,
        'task_index': np.full((length,), task_index, dtype=np.int64),
        STATE_KEY: state,
        ACTION_KEY: action,
    }
    ep_dataset = datasets.Dataset.from_dict(
        {key: episode_buffer[key] for key in dataset.hf_features},
        features=dataset.hf_features,
        split='train',
    )
    ep_data_path = dataset.root / dataset.meta.get_data_file_path(ep_index=index)
    ep_data_path.parent.mkdir(parents=True, exist_ok=True)
    ep_dataset.to_parquet(ep_data_path)

    non_video_features = {k: v for k, v in dataset.features.items() if v['dtype'] not in ['image', 'video']}
    ep_stats = compute_episode_stats(episode_buffer, non_video_features)
    ep_stats.update(video_stats)
    dataset.meta.save_episode(index, length, [task], ep_stats)

    ep_data_index = get_episode_data_index(dataset.meta.episodes, [index])
    ep_data_index_np = {k: t.numpy() for k, t in ep_data_index.items()}
    check_timestamps_sync(
        episode_buffer['timestamp'],
        episode_buffer['episode_index'],
        ep_data_index_np,
        dataset.fps,
        dataset.tolerance_s,
    )


def _validate_export_options(
    inputs: list[Path],
    output: Path,
    *,
    fps: int,
    lerobot_version: str,
    pose_target: str,
    gripper_mode: str,
    gripper_closed_mm: float | None,
    gripper_open_mm: float | None,
    gripper_action_close_threshold: float,
    gripper_action_open_threshold: float,
    gripper_action_lead_s: float,
    image_size: int | None,
    workers: int | None,
) -> tuple[Path, list[tuple[Path, object]], list[Path]]:
    if type(fps) is not int or fps <= 0:
        raise ValueError('帧率必须是正整数')
    if lerobot_version not in LEROBOT_VERSIONS:
        raise ValueError(f'不支持的 LeRobot 数据集版本：{lerobot_version}')
    if pose_target not in POSE_TARGETS:
        raise ValueError(f'不支持的导出位姿目标：{pose_target}')
    if gripper_mode not in GRIPPER_MODES:
        raise ValueError(f'不支持的导出夹爪模式：{gripper_mode}')
    validate_gripper_action_params(
        close_threshold=gripper_action_close_threshold,
        open_threshold=gripper_action_open_threshold,
        lead_s=gripper_action_lead_s,
    )
    if (gripper_closed_mm is None) != (gripper_open_mm is None):
        raise ValueError('--gripper-closed-mm 与 --gripper-open-mm 必须同时指定')
    if gripper_closed_mm is not None:
        if gripper_mode == 'binary':
            raise ValueError('binary 模式不支持 --gripper-closed-mm / --gripper-open-mm')
        validate_gripper_range_mm(gripper_closed_mm, gripper_open_mm)
    if image_size is not None and (type(image_size) is not int or image_size <= 0 or image_size % 2 != 0):
        raise ValueError('导出图像尺寸必须是大于 0 的偶数')
    if workers is not None and (type(workers) is not int or workers <= 0):
        raise ValueError('并行进程数必须是正整数')
    resolved_output = output.expanduser().absolute()
    resolved_output = resolved_output.parent.resolve() / resolved_output.name
    if resolved_output.exists() or resolved_output.is_symlink():
        raise ValueError(f'目标目录已存在：{resolved_output}')
    sources, skipped = discover_results(inputs)
    if any(resolved_output.is_relative_to(paths.run) for _, paths in sources):
        raise ValueError(f'目标目录不能位于已发布轨迹的运行目录内：{resolved_output}')
    return resolved_output, sources, skipped


def _episode_contract(episode) -> tuple[tuple[str, ...], dict[str, tuple[int, int, int]], tuple[str, str]]:
    active_arms = episode.active_arms
    coords = episode.provenance['coordinates']
    return (
        active_arms,
        {arm: episode.arms[arm].image_shape for arm in active_arms},
        (coords['scope'], coords['axes']),
    )


def _check_episode_compatibility(
    active_arms: tuple[str, ...],
    shapes: dict[str, tuple[int, int, int]],
    coord_spec: tuple[str, str],
    dataset_arms: tuple[str, ...],
    camera_shapes: dict[str, tuple[int, int, int]],
    dataset_coords: tuple[str, str],
) -> None:
    if active_arms != dataset_arms:
        raise ValueError(
            f'有效手集合 {list(active_arms)} 与数据集已有的 {list(dataset_arms)} 不一致，不能混导进同一数据集'
        )
    if shapes != camera_shapes:
        raise ValueError(f'视频分辨率 {shapes} 与数据集已有的分辨率 {camera_shapes} 不一致')
    if coord_spec != dataset_coords:
        raise ValueError(f'坐标系约定 {coord_spec} 与数据集已有的 {dataset_coords} 不一致，不能混导进同一数据集')


def _target_shapes(
    camera_shapes: dict[str, tuple[int, int, int]], image_size: int | None
) -> dict[str, tuple[int, int, int]]:
    return {
        arm: (image_size, image_size, 3) if image_size is not None else shape
        for arm, shape in camera_shapes.items()
    }


def _record_episode(
    episode_records: list[dict],
    endpoints: list[tuple[int, str, np.ndarray, np.ndarray]],
    frame_count: int,
    index: int,
    task: str,
    state: np.ndarray,
    action: np.ndarray,
    provenance: dict,
) -> int:
    count = len(state)
    episode_records.append(dict(episode_index=index, frames=count, **provenance))
    endpoints.append((frame_count, task, state[0], action[0]))
    if count > 1:
        endpoints.append((frame_count + count - 1, task, state[-1], action[-1]))
    return frame_count + count


def _preflight_v21_sources(
    sources: list[tuple[Path, object]],
    fps: int,
    pose_target: str,
    gripper_mode: str,
    gripper_closed_mm: float | None,
    gripper_open_mm: float | None,
    gripper_action_close_threshold: float,
    gripper_action_open_threshold: float,
    gripper_action_lead_s: float,
    ffmpeg_error: type[Exception],
) -> tuple[tuple[str, ...], dict[str, tuple[int, int, int]]]:
    dataset_arms: tuple[str, ...] = ()
    camera_shapes: dict[str, tuple[int, int, int]] = {}
    dataset_coords: tuple[str, str] = ('', '')
    for index, (publication, paths) in enumerate(sources):
        try:
            episode = load_episode(
                publication,
                paths,
                fps,
                pose_target=pose_target,
                gripper_mode=gripper_mode,
                gripper_closed_mm=gripper_closed_mm,
                gripper_open_mm=gripper_open_mm,
                gripper_action_close_threshold=gripper_action_close_threshold,
                gripper_action_open_threshold=gripper_action_open_threshold,
                gripper_action_lead_s=gripper_action_lead_s,
            )
            active_arms, shapes, coord_spec = _episode_contract(episode)
            if index == 0:
                dataset_arms, camera_shapes, dataset_coords = active_arms, shapes, coord_spec
            else:
                _check_episode_compatibility(
                    active_arms, shapes, coord_spec, dataset_arms, camera_shapes, dataset_coords
                )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AssertionError, ffmpeg_error) as error:
            raise ValueError(f'{publication} 导出失败：{error or type(error).__name__}') from error
    return dataset_arms, camera_shapes


def _prepare_v21_episodes(
    sources: list[tuple[Path, object]],
    video_targets_list: list[dict[str, Path]],
    camera_keys: dict[str, str],
    *,
    fps: int,
    pose_target: str,
    gripper_mode: str,
    gripper_closed_mm: float | None,
    gripper_open_mm: float | None,
    gripper_action_close_threshold: float,
    gripper_action_open_threshold: float,
    gripper_action_lead_s: float,
    image_size: int | None,
    workers: int | None,
    output: Path,
) -> list[tuple[int, str, str, np.ndarray, np.ndarray, dict, dict[str, dict[str, np.ndarray]]]]:
    cpus = available_cpu_count(default=4)
    worker_count = min(len(sources), workers if workers is not None else max(1, min(16, cpus // 2)))
    encoder_threads = 2 if worker_count > 1 else min(4, cpus)
    total = len(sources)
    prepared: list[tuple[int, str, str, np.ndarray, np.ndarray, dict, dict[str, dict[str, np.ndarray]]] | None] = [
        None
    ] * total

    if worker_count == 1:
        for index, (publication, paths) in enumerate(sources):
            started = time.monotonic()
            item = prepare_v21_episode(
                index, publication, paths, fps, pose_target,
                video_targets_list[index], camera_keys, encoder_threads, image_size,
                gripper_mode, gripper_closed_mm, gripper_open_mm,
                gripper_action_close_threshold, gripper_action_open_threshold, gripper_action_lead_s,
            )
            prepared[index] = item
            print(
                f'[{index + 1}/{total}] {_episode_label(publication)} · {len(item[3])} 帧 · {time.monotonic() - started:.1f}s',
                file=sys.stderr,
            )
    else:
        print(f'并行导出 {total} 条 episode（{worker_count} 进程 · H.264）→ {output}', file=sys.stderr)
        executor = ProcessPoolExecutor(max_workers=worker_count, mp_context=multiprocessing.get_context('spawn'))
        try:
            futures = {
                executor.submit(
                    prepare_v21_episode, index, publication, paths, fps, pose_target,
                    video_targets_list[index], camera_keys, encoder_threads, image_size,
                    gripper_mode, gripper_closed_mm, gripper_open_mm,
                    gripper_action_close_threshold, gripper_action_open_threshold, gripper_action_lead_s,
                ): (index, publication, time.monotonic())
                for index, (publication, paths) in enumerate(sources)
            }
            completed_count = 0
            for future in as_completed(futures):
                index, publication, started = futures[future]
                item = future.result()
                prepared[index] = item
                completed_count += 1
                print(
                    f'[{completed_count}/{total}] {_episode_label(publication)} · {len(item[3])} 帧 · {time.monotonic() - started:.1f}s',
                    file=sys.stderr,
                )
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)

    return [item for item in prepared if item is not None]


def _export_v21_episodes(
    dataset_class,
    sources: list[tuple[Path, object]],
    staged: Path,
    output: Path,
    *,
    repo_id: str,
    fps: int,
    pose_target: str,
    gripper_mode: str,
    gripper_closed_mm: float | None,
    gripper_open_mm: float | None,
    gripper_action_close_threshold: float,
    gripper_action_open_threshold: float,
    gripper_action_lead_s: float,
    image_size: int | None,
    workers: int | None,
    dataset_arms: tuple[str, ...],
    output_shapes: dict[str, tuple[int, int, int]],
    ffmpeg_error: type[Exception],
) -> tuple[list[dict], list[tuple[int, str, np.ndarray, np.ndarray]], int]:
    dataset = dataset_class.create(
        repo_id=repo_id,
        fps=fps,
        root=staged,
        features=dataset_features(output_shapes),
        video_backend='pyav',
    )
    camera_keys = {arm: CAMERAS[arm] for arm in dataset_arms}
    video_targets_list = [
        {arm: staged / dataset.meta.get_video_file_path(index, CAMERAS[arm]) for arm in dataset_arms}
        for index in range(len(sources))
    ]
    prepared = _prepare_v21_episodes(
        sources, video_targets_list, camera_keys,
        fps=fps, pose_target=pose_target,
        gripper_mode=gripper_mode, gripper_closed_mm=gripper_closed_mm, gripper_open_mm=gripper_open_mm,
        gripper_action_close_threshold=gripper_action_close_threshold,
        gripper_action_open_threshold=gripper_action_open_threshold,
        gripper_action_lead_s=gripper_action_lead_s,
        image_size=image_size, workers=workers, output=output,
    )
    episode_records: list[dict] = []
    endpoints: list[tuple[int, str, np.ndarray, np.ndarray]] = []
    frame_count = 0
    for index, (_, publication_str, task, state, action, provenance, video_stats) in enumerate(prepared):
        try:
            _write_v21_episode(dataset, index, task, state, action, video_stats)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AssertionError, ffmpeg_error) as error:
            raise ValueError(f'{publication_str} 导出失败：{error or type(error).__name__}') from error
        frame_count = _record_episode(episode_records, endpoints, frame_count, index, task, state, action, provenance)
    return episode_records, endpoints, frame_count


def _export_v30_episodes(
    dataset_class,
    sources: list[tuple[Path, object]],
    staged: Path,
    writer: ExitStack,
    *,
    repo_id: str,
    fps: int,
    pose_target: str,
    gripper_mode: str,
    gripper_closed_mm: float | None,
    gripper_open_mm: float | None,
    gripper_action_close_threshold: float,
    gripper_action_open_threshold: float,
    gripper_action_lead_s: float,
    image_size: int | None,
    ffmpeg_error: type[Exception],
) -> tuple[tuple[str, ...], dict[str, tuple[int, int, int]], list[dict], list[tuple[int, str, np.ndarray, np.ndarray]], int]:
    dataset_arms: tuple[str, ...] = ()
    camera_shapes: dict[str, tuple[int, int, int]] = {}
    dataset_coords: tuple[str, str] = ('', '')
    output_shapes: dict[str, tuple[int, int, int]] = {}
    dataset = None
    episode_records: list[dict] = []
    endpoints: list[tuple[int, str, np.ndarray, np.ndarray]] = []
    frame_count = 0
    total = len(sources)
    for index, (publication, paths) in enumerate(sources):
        started = time.monotonic()
        try:
            episode = load_episode(
                publication,
                paths,
                fps,
                pose_target=pose_target,
                gripper_mode=gripper_mode,
                gripper_closed_mm=gripper_closed_mm,
                gripper_open_mm=gripper_open_mm,
                gripper_action_close_threshold=gripper_action_close_threshold,
                gripper_action_open_threshold=gripper_action_open_threshold,
                gripper_action_lead_s=gripper_action_lead_s,
            )
            active_arms, shapes, coord_spec = _episode_contract(episode)
            if index == 0:
                dataset_arms, camera_shapes, dataset_coords = active_arms, shapes, coord_spec
                output_shapes = _target_shapes(shapes, image_size)
                dataset = dataset_class.create(
                    repo_id=repo_id,
                    fps=fps,
                    root=staged,
                    features=dataset_features(output_shapes),
                    video_backend='pyav',
                )
                writer.callback(dataset.finalize)
            else:
                _check_episode_compatibility(
                    active_arms, shapes, coord_spec, dataset_arms, camera_shapes, dataset_coords
                )

            for state, action, frames in zip(
                episode.state, episode.action, episode.images(image_size=image_size), strict=True
            ):
                dataset.add_frame(
                    {
                        STATE_KEY: state,
                        ACTION_KEY: action,
                        **{CAMERAS[arm]: frame for arm, frame in zip(active_arms, frames, strict=True)},
                        'task': episode.task,
                    }
                )
            dataset.save_episode(parallel_encoding=False)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AssertionError, ffmpeg_error) as error:
            raise ValueError(f'{publication} 导出失败：{error or type(error).__name__}') from error
        frame_count = _record_episode(
            episode_records, endpoints, frame_count, index, episode.task,
            episode.state, episode.action, episode.provenance,
        )
        print(
            f'[{index + 1}/{total}] {_episode_label(publication)} · {len(episode.state)} 帧 · {time.monotonic() - started:.1f}s',
            file=sys.stderr,
        )
    return dataset_arms, output_shapes, episode_records, endpoints, frame_count


def _verify_exported_dataset(
    dataset_class,
    staged: Path,
    *,
    repo_id: str,
    lerobot_version: str,
    uses_v3: bool,
    dataset_arms: tuple[str, ...],
    output_shapes: dict[str, tuple[int, int, int]],
    episode_records: list[dict],
    endpoints: list[tuple[int, str, np.ndarray, np.ndarray]],
    frame_count: int,
) -> None:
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
            or ACTION_KEY not in (reopened.meta.stats or {})
        ):
            raise ValueError('LeRobot v3.0 读回的 episode 索引或位姿统计不完整')
    elif len(reopened.meta.episodes_stats) != len(episode_records):
        raise ValueError('LeRobot 读回的 episode 统计数量与写入不一致')
    for index, instruction, state, action in endpoints:
        sample = reopened[index]
        if (
            sample['task'] != instruction
            or not np.array_equal(sample[STATE_KEY], state)
            or not np.array_equal(sample[ACTION_KEY], action)
        ):
            raise ValueError(f'LeRobot 第 {index} 帧的任务文本、状态或动作与写入不一致')
        for arm in dataset_arms:
            camera = CAMERAS[arm]
            height, width, channels = output_shapes[arm]
            if tuple(sample[camera].shape) != (channels, height, width):
                raise ValueError(f'LeRobot 第 {index} 帧的 {arm} 视频图像尺寸无效')


def _batch_label(source: str) -> str:
    path = Path(source)
    if path.name == 'results' and path.parent.parent.name:
        return path.parent.parent.name
    return path.parent.name or source


def _warn_saturated_grippers(episode_records: list[dict]) -> None:
    grouped: dict[tuple[str, str], dict] = {}
    for record in episode_records:
        batch = _batch_label(str(record.get('source', '')))
        for arm, info in (record.get('gripper') or {}).items():
            diag = info.get('diagnostics') if isinstance(info, dict) else None
            if not isinstance(diag, dict):
                continue
            bucket = grouped.setdefault(
                (batch, arm),
                dict(
                    total=0,
                    saturated=0,
                    closed_mm=info.get('closed_mm'),
                    open_mm=info.get('open_mm'),
                    p1_values=[],
                    p99_values=[],
                ),
            )
            bucket['total'] += 1
            if diag.get('saturated'):
                bucket['saturated'] += 1
            bucket['p1_values'].append(float(diag['raw_p1_mm']))
            bucket['p99_values'].append(float(diag['raw_p99_mm']))
    arm_labels = {'left': '左手', 'right': '右手'}
    for (batch, arm), stats in grouped.items():
        if stats['saturated'] <= 0:
            continue
        p1 = min(stats['p1_values'])
        p99 = max(stats['p99_values'])
        print(
            f'提醒：批次 {batch} {arm_labels.get(arm, arm)}夹爪有 {stats["saturated"]}/{stats["total"]} 条 episode '
            f'超过 95% 帧被截断为单一端值（当前 [{stats["closed_mm"]:g}, {stats["open_mm"]:g}] mm，'
            f'实测有效 tag_distance p1~p99 约 {p1:.1f}~{p99:.1f} mm）；'
            '如非刻意保持单态，请检查 hardware/grippers/gripper.yaml 或传 --gripper-closed-mm / --gripper-open-mm',
            file=sys.stderr,
        )


def export_dataset(
    inputs: list[Path],
    output: Path,
    *,
    repo_id: str,
    fps: int = 30,
    lerobot_version: str = DEFAULT_LEROBOT_VERSION,
    pose_target: str = DEFAULT_POSE_TARGET,
    gripper_mode: str = DEFAULT_GRIPPER_MODE,
    gripper_closed_mm: float | None = None,
    gripper_open_mm: float | None = None,
    gripper_action_close_threshold: float = DEFAULT_GRIPPER_ACTION_CLOSE_THRESHOLD,
    gripper_action_open_threshold: float = DEFAULT_GRIPPER_ACTION_OPEN_THRESHOLD,
    gripper_action_lead_s: float = DEFAULT_GRIPPER_ACTION_LEAD_S,
    image_size: int | None = None,
    workers: int | None = None,
) -> ExportResult:
    output, sources, skipped = _validate_export_options(
        inputs, output, fps=fps, lerobot_version=lerobot_version,
        pose_target=pose_target, gripper_mode=gripper_mode,
        gripper_closed_mm=gripper_closed_mm, gripper_open_mm=gripper_open_mm,
        gripper_action_close_threshold=gripper_action_close_threshold,
        gripper_action_open_threshold=gripper_action_open_threshold,
        gripper_action_lead_s=gripper_action_lead_s,
        image_size=image_size, workers=workers,
    )
    os.environ.setdefault('SVT_LOG', '1')
    from av.error import FFmpegError

    dataset_class = _load_lerobot(lerobot_version)
    uses_v3 = lerobot_version == 'v3.0'
    if not uses_v3:
        # Fail fast across all episodes before allocating worker processes or encoding videos.
        dataset_arms, camera_shapes = _preflight_v21_sources(
            sources, fps, pose_target, gripper_mode, gripper_closed_mm, gripper_open_mm,
            gripper_action_close_threshold, gripper_action_open_threshold, gripper_action_lead_s,
            FFmpegError,
        )
        output_shapes = _target_shapes(camera_shapes, image_size)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{output.name}.', dir=output.parent) as scratch, ExitStack() as writer:
        staged = Path(scratch) / 'dataset'
        if not uses_v3:
            episode_records, endpoints, frame_count = _export_v21_episodes(
                dataset_class, sources, staged, output,
                repo_id=repo_id, fps=fps, pose_target=pose_target,
                gripper_mode=gripper_mode, gripper_closed_mm=gripper_closed_mm, gripper_open_mm=gripper_open_mm,
                gripper_action_close_threshold=gripper_action_close_threshold,
                gripper_action_open_threshold=gripper_action_open_threshold,
                gripper_action_lead_s=gripper_action_lead_s,
                image_size=image_size, workers=workers,
                dataset_arms=dataset_arms, output_shapes=output_shapes, ffmpeg_error=FFmpegError,
            )
        else:
            dataset_arms, output_shapes, episode_records, endpoints, frame_count = _export_v30_episodes(
                dataset_class, sources, staged, writer,
                repo_id=repo_id, fps=fps, pose_target=pose_target,
                gripper_mode=gripper_mode, gripper_closed_mm=gripper_closed_mm, gripper_open_mm=gripper_open_mm,
                gripper_action_close_threshold=gripper_action_close_threshold,
                gripper_action_open_threshold=gripper_action_open_threshold,
                gripper_action_lead_s=gripper_action_lead_s,
                image_size=image_size, ffmpeg_error=FFmpegError,
            )

        writer.close()
        export_meta = dict(
            schema_version=2,
            schema_id='g2_lerobot_keys_v3',
            fps=fps,
            arms=list(dataset_arms),
            pose_frame=POSE_FRAME,
            pose_target=pose_target,
            rotation='rot6d',
            rot6d_convention='first_two_columns_fortran',
            gripper_mode=gripper_mode,
            gripper_semantics='close_ratio_0_open_1_closed',
            gripper_state_representation='continuous_0_1' if gripper_mode == 'continuous' else 'binary_0_1',
            gripper_action_representation='binary_0_1',
            action_shift_frames=1,
            action_last_frame='clamp',
            episodes=episode_records,
            skipped=list(map(str, skipped)),
        )
        if gripper_mode == 'continuous':
            export_meta['gripper_filter'] = 'median_3'
            export_meta['gripper_action_inference'] = dict(
                method='hysteresis_onset_lead',
                close_threshold=float(gripper_action_close_threshold),
                open_threshold=float(gripper_action_open_threshold),
                lead_s=float(gripper_action_lead_s),
                lead_frames=int(round(gripper_action_lead_s * fps)),
            )
            _warn_saturated_grippers(episode_records)
        if not uses_v3:
            export_meta['video_codec'] = 'h264'
        if image_size is not None:
            export_meta['image_size'] = image_size
        if len(dataset_arms) < len(ARMS):
            export_meta['inactive_arm_fill'] = 'identity_pose'
        staged.joinpath('meta/umi_export.json').write_text(
            json.dumps(export_meta, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
            encoding='utf-8',
        )
        _verify_exported_dataset(
            dataset_class, staged,
            repo_id=repo_id, lerobot_version=lerobot_version, uses_v3=uses_v3,
            dataset_arms=dataset_arms, output_shapes=output_shapes,
            episode_records=episode_records, endpoints=endpoints, frame_count=frame_count,
        )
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
        STATE_KEY: dict(dtype='float32', shape=(len(POSE_NAMES),), names=POSE_NAMES),
        ACTION_KEY: dict(dtype='float32', shape=(len(POSE_NAMES),), names=POSE_NAMES),
        **{
            camera: dict(dtype='video', shape=shapes[arm], names=['height', 'width', 'channels'])
            for arm, camera in CAMERAS.items()
            if arm in shapes
        },
    }
