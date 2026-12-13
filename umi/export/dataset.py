"""构建并发布本地 LeRobot 数据集。"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from umi.config import operational_settings as settings
from umi.export import (
    LEROBOT_VERSIONS,
    internal_repo_id,
    validate_export_target,
)
from umi.export.episode import (
    ARMS,
    discover_results_detailed,
    load_episode,
    validate_action_shift_frames,
    validate_gripper_action_close_threshold,
    validate_speed_limit,
)
from umi.export.frames import POSE_FRAME
from umi.export.video import nvenc_worker_pool_kwargs, prepare_v21_episode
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
    instructions: tuple[str, ...] = ()
    gripper_summary: dict[str, dict] = field(default_factory=dict)
    excluded: tuple[Path, ...] = ()
    arms: tuple[str, ...] = ()
    reused_episodes: int = 0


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
    gripper_action_close_threshold: float,
    action_shift_frames: int,
    image_size: int | None,
    workers: int | None,
    max_linear_speed_m_s: float | None,
    max_angular_speed_deg_s: float | None,
) -> tuple[Path, list[tuple[Path, object]], tuple[Path, ...], tuple[Path, ...]]:
    if type(fps) is not int or fps <= 0:
        raise ValueError('帧率必须是正整数')
    if lerobot_version not in LEROBOT_VERSIONS:
        raise ValueError(f'不支持的 LeRobot 数据集版本：{lerobot_version}')
    validate_gripper_action_close_threshold(gripper_action_close_threshold)
    validate_action_shift_frames(action_shift_frames)
    validate_speed_limit(max_linear_speed_m_s, 'max_linear_speed_m_s')
    validate_speed_limit(max_angular_speed_deg_s, 'max_angular_speed_deg_s')
    if image_size is not None and (type(image_size) is not int or image_size <= 0 or image_size % 2 != 0):
        raise ValueError('导出图像尺寸必须是大于 0 的偶数')
    if workers is not None and (type(workers) is not int or workers <= 0):
        raise ValueError('并行进程数必须是正整数')
    resolved_output = output.expanduser().absolute()
    resolved_output = resolved_output.parent.resolve() / resolved_output.name
    validate_export_target(resolved_output)
    sources, skipped, excluded = discover_results_detailed(inputs)
    if any(
        resolved_output.is_relative_to(paths.run) or paths.run.is_relative_to(resolved_output)
        for _, paths in sources
    ):
        raise ValueError(f'目标目录不能位于已发布轨迹的运行目录内或包含源目录：{resolved_output}')
    return resolved_output, sources, skipped, excluded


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
    gripper_action_close_threshold: float,
    ffmpeg_error: type[Exception],
    *,
    action_shift_frames: int = 1,
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
    max_gripper_crossing_gap_frames: int | None = None,
) -> tuple[tuple[str, ...], dict[str, tuple[int, int, int]], list]:
    dataset_arms: tuple[str, ...] = ()
    camera_shapes: dict[str, tuple[int, int, int]] = {}
    dataset_coords: tuple[str, str] = ('', '')
    loaded_episodes = []
    for index, (publication, paths) in enumerate(sources):
        try:
            episode = load_episode(
                publication,
                paths,
                fps,
                gripper_action_close_threshold=gripper_action_close_threshold,
                action_shift_frames=action_shift_frames,
                max_linear_speed_m_s=max_linear_speed_m_s,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
                max_gripper_crossing_gap_frames=max_gripper_crossing_gap_frames,
            )
            active_arms, shapes, coord_spec = _episode_contract(episode)
            if index == 0:
                dataset_arms, camera_shapes, dataset_coords = active_arms, shapes, coord_spec
            else:
                _check_episode_compatibility(
                    active_arms, shapes, coord_spec, dataset_arms, camera_shapes, dataset_coords
                )
            loaded_episodes.append(episode)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AssertionError, ffmpeg_error) as error:
            raise ValueError(f'{publication} 导出失败：{error or type(error).__name__}') from error
    return dataset_arms, camera_shapes, loaded_episodes


def _video_cache_key(manifest_digest: str, rows_by_arm: dict, dataset_arms: tuple[str, ...]) -> tuple:
    return (
        manifest_digest,
        tuple((arm, tuple(int(r) for r in rows_by_arm.get(arm, ()))) for arm in dataset_arms),
    )


def _load_reusable_v21_videos(
    existing_output: Path,
    dataset_meta,
    *,
    fps: int,
    image_size: int | None,
    dataset_arms: tuple[str, ...],
) -> dict[tuple, tuple[dict[str, Path], dict[str, dict[str, np.ndarray]]]]:
    export_meta_path = existing_output / 'meta/umi_export.json'
    stats_path = existing_output / 'meta/episodes_stats.jsonl'
    if not export_meta_path.is_file() or not stats_path.is_file():
        return {}
    try:
        prev_meta = json.loads(export_meta_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    if (
        prev_meta.get('fps') != fps
        or prev_meta.get('image_size_px') != image_size
        or prev_meta.get('video_codec') != 'h264'
        or tuple(prev_meta.get('arms') or ()) != dataset_arms
    ):
        return {}
    stats_by_index: dict[int, dict] = {}
    try:
        with stats_path.open(encoding='utf-8') as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                ep_idx = row.get('episode_index')
                ep_stats = row.get('stats')
                if type(ep_idx) is int and isinstance(ep_stats, dict):
                    stats_by_index[ep_idx] = ep_stats
    except (OSError, ValueError):
        return {}

    stat_fields = ('min', 'max', 'mean', 'std', 'count')
    reusable: dict[tuple, tuple[dict[str, Path], dict[str, dict[str, np.ndarray]]]] = {}
    for record in prev_meta.get('episodes') or ():
        if not isinstance(record, dict):
            continue
        old_index = record.get('episode_index')
        digest = record.get('manifest_digest')
        video_rows = record.get('video_rows')
        if type(old_index) is not int or not isinstance(digest, str) or not isinstance(video_rows, dict):
            continue
        saved_ep_stats = stats_by_index.get(old_index)
        if saved_ep_stats is None:
            continue
        mp4_paths: dict[str, Path] = {}
        cam_stats: dict[str, dict[str, np.ndarray]] = {}
        valid = True
        for arm in dataset_arms:
            cam_key = CAMERAS[arm]
            mp4_file = existing_output / dataset_meta.get_video_file_path(old_index, cam_key)
            raw_stats = saved_ep_stats.get(cam_key)
            if not mp4_file.is_file() or not isinstance(raw_stats, dict) or not set(stat_fields).issubset(raw_stats):
                valid = False
                break
            mp4_paths[arm] = mp4_file
            cam_stats[cam_key] = {
                field_name: np.asarray(
                    raw_stats[field_name],
                    dtype=np.int64 if field_name == 'count' else np.float64,
                )
                for field_name in stat_fields
            }
        if valid:
            reusable[_video_cache_key(digest, video_rows, dataset_arms)] = (mp4_paths, cam_stats)
    return reusable


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _prepare_v21_episodes(
    sources: list[tuple[Path, object]],
    loaded_episodes: list,
    video_targets_list: list[dict[str, Path]],
    camera_keys: dict[str, str],
    *,
    dataset_arms: tuple[str, ...],
    reusable_videos: dict[tuple, tuple[dict[str, Path], dict[str, dict[str, np.ndarray]]]],
    fps: int,
    gripper_action_close_threshold: float,
    action_shift_frames: int,
    image_size: int | None,
    workers: int | None,
    output: Path,
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
) -> tuple[list[tuple[int, str, str, np.ndarray, np.ndarray, dict, dict[str, dict[str, np.ndarray]]]], int]:
    total = len(sources)
    prepared: list[tuple[int, str, str, np.ndarray, np.ndarray, dict, dict[str, dict[str, np.ndarray]]] | None] = [
        None
    ] * total
    to_encode: list[int] = []
    reused_count = 0

    for index, ((publication, _paths), episode) in enumerate(zip(sources, loaded_episodes, strict=True)):
        key = _video_cache_key(episode.provenance['manifest_digest'], episode.rows, dataset_arms)
        cached = reusable_videos.get(key)
        if cached is not None:
            cached_mp4s, cached_stats = cached
            for arm in dataset_arms:
                _link_or_copy(cached_mp4s[arm], video_targets_list[index][arm])
            prepared[index] = (
                index,
                str(publication),
                episode.task,
                episode.state,
                episode.action,
                episode.provenance,
                cached_stats,
            )
            reused_count += 1
        else:
            to_encode.append(index)

    if reused_count > 0:
        print(
            f'增量导出：复用已编码视频 {reused_count} 条，需新编码 {len(to_encode)} 条 → {output}',
            file=sys.stderr,
        )

    if not to_encode:
        return [item for item in prepared if item is not None], reused_count

    cpus = available_cpu_count(default=4)
    worker_count = min(len(to_encode), workers if workers is not None else max(1, min(16, cpus // 2)))
    encoder_threads = 2 if worker_count > 1 else min(4, cpus)
    encode_total = len(to_encode)

    if worker_count == 1:
        for done_idx, index in enumerate(to_encode, start=1):
            publication, paths = sources[index]
            started = time.monotonic()
            item = prepare_v21_episode(
                index, publication, paths, fps,
                video_targets_list[index], camera_keys, encoder_threads, image_size,
                gripper_action_close_threshold,
                max_linear_speed_m_s, max_angular_speed_deg_s, action_shift_frames,
            )
            prepared[index] = item
            print(
                f'[{done_idx}/{encode_total}] {_episode_label(publication)} · {len(item[3])} 帧 · {time.monotonic() - started:.1f}s',
                file=sys.stderr,
            )
    else:
        print(f'并行编码 {encode_total} 条新增/变更 episode（{worker_count} 进程 · H.264）→ {output}', file=sys.stderr)
        mp_context = multiprocessing.get_context('spawn')
        with nvenc_worker_pool_kwargs(worker_count, mp_context) as pool_kwargs:
            executor = ProcessPoolExecutor(max_workers=worker_count, mp_context=mp_context, **pool_kwargs)
            try:
                futures = {
                    executor.submit(
                        prepare_v21_episode, index, sources[index][0], sources[index][1], fps,
                        video_targets_list[index], camera_keys, encoder_threads, image_size,
                        gripper_action_close_threshold,
                        max_linear_speed_m_s, max_angular_speed_deg_s, action_shift_frames,
                    ): (index, sources[index][0], time.monotonic())
                    for index in to_encode
                }
                completed_count = 0
                for future in as_completed(futures):
                    index, publication, started = futures[future]
                    item = future.result()
                    prepared[index] = item
                    completed_count += 1
                    print(
                        f'[{completed_count}/{encode_total}] {_episode_label(publication)} · {len(item[3])} 帧 · {time.monotonic() - started:.1f}s',
                        file=sys.stderr,
                    )
            except BaseException:
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                executor.shutdown(wait=True)

    return [item for item in prepared if item is not None], reused_count


def _export_v21_episodes(
    dataset_class,
    sources: list[tuple[Path, object]],
    loaded_episodes: list,
    staged: Path,
    output: Path,
    *,
    repo_id: str,
    fps: int,
    gripper_action_close_threshold: float,
    action_shift_frames: int,
    image_size: int | None,
    workers: int | None,
    dataset_arms: tuple[str, ...],
    output_shapes: dict[str, tuple[int, int, int]],
    ffmpeg_error: type[Exception],
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
    full: bool = False,
) -> tuple[list[dict], list[tuple[int, str, np.ndarray, np.ndarray]], int, int]:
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
    reusable_videos = (
        {}
        if full or not output.is_dir()
        else _load_reusable_v21_videos(
            output, dataset.meta, fps=fps, image_size=image_size, dataset_arms=dataset_arms,
        )
    )
    prepared, reused_count = _prepare_v21_episodes(
        sources, loaded_episodes, video_targets_list, camera_keys,
        dataset_arms=dataset_arms,
        reusable_videos=reusable_videos,
        fps=fps,
        gripper_action_close_threshold=gripper_action_close_threshold,
        action_shift_frames=action_shift_frames,
        image_size=image_size, workers=workers, output=output,
        max_linear_speed_m_s=max_linear_speed_m_s,
        max_angular_speed_deg_s=max_angular_speed_deg_s,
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
    return episode_records, endpoints, frame_count, reused_count


def _export_v30_episodes(
    dataset_class,
    sources: list[tuple[Path, object]],
    staged: Path,
    writer: ExitStack,
    *,
    repo_id: str,
    fps: int,
    gripper_action_close_threshold: float,
    action_shift_frames: int,
    image_size: int | None,
    ffmpeg_error: type[Exception],
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
    max_gripper_crossing_gap_frames: int | None = None,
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
                gripper_action_close_threshold=gripper_action_close_threshold,
                action_shift_frames=action_shift_frames,
                max_linear_speed_m_s=max_linear_speed_m_s,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
                max_gripper_crossing_gap_frames=max_gripper_crossing_gap_frames,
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


def _summarize_exported_grippers(episode_records: list[dict]) -> dict[str, dict]:
    accum: dict[str, dict] = {}
    for record in episode_records:
        weight = max(1, int(record.get('frames') or 1))
        for arm, info in (record.get('gripper') or {}).items():
            diag = info.get('diagnostics') if isinstance(info, dict) else None
            if not isinstance(diag, dict):
                continue
            bucket = accum.setdefault(
                arm,
                dict(weight=0, low=0.0, high=0.0, p05=[], p95=[]),
            )
            bucket['weight'] += weight
            bucket['low'] += weight * float(diag.get('clipped_low_fraction', 0.0))
            bucket['high'] += weight * float(diag.get('clipped_high_fraction', 0.0))
            if 'distance_mm_p05' in diag and 'distance_mm_p95' in diag:
                bucket['p05'].append(float(diag['distance_mm_p05']))
                bucket['p95'].append(float(diag['distance_mm_p95']))
    summary: dict[str, dict] = {}
    for arm in ARMS:
        if arm not in accum or accum[arm]['weight'] <= 0:
            continue
        bucket = accum[arm]
        low = bucket['low'] / bucket['weight']
        high = bucket['high'] / bucket['weight']
        entry: dict[str, float] = dict(
            clipped_low_fraction=round(low, 4),
            continuous_fraction=round(max(0.0, 1.0 - low - high), 4),
            clipped_high_fraction=round(high, 4),
        )
        if bucket['p05'] and bucket['p95']:
            entry['distance_mm_p05'] = round(float(np.median(bucket['p05'])), 1)
            entry['distance_mm_p95'] = round(float(np.median(bucket['p95'])), 1)
        summary[arm] = entry
    return summary


def _warn_gripper_clipping(episode_records: list[dict]) -> None:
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
                    both_ends=0,
                    crossing_gaps=0,
                    max_crossing_frames=0,
                    min_values=[],
                    max_values=[],
                    both_fractions=[],
                    p05=[],
                    p95=[],
                ),
            )
            bucket['total'] += 1
            if diag.get('crossing_gaps'):
                bucket['crossing_gaps'] += 1
                bucket['max_crossing_frames'] = max(
                    bucket['max_crossing_frames'],
                    *(int(item['missing_frames']) for item in diag['crossing_gaps']),
                )
            if diag.get('saturated'):
                bucket['saturated'] += 1
            if diag.get('both_ends_clipped'):
                bucket['both_ends'] += 1
                bucket['both_fractions'].append(
                    float(
                        diag.get(
                            'clipped_both_ends_fraction',
                            float(diag.get('clipped_low_fraction', 0.0)) + float(diag.get('clipped_high_fraction', 0.0)),
                        )
                    )
                )
            bucket['min_values'].append(float(diag['state_min']))
            bucket['max_values'].append(float(diag['state_max']))
            if 'distance_mm_p05' in diag and 'distance_mm_p95' in diag:
                bucket['p05'].append(float(diag['distance_mm_p05']))
                bucket['p95'].append(float(diag['distance_mm_p95']))
    arm_labels = {'left': '左手', 'right': '右手'}
    for (batch, arm), stats in grouped.items():
        mm_hint = ''
        if stats['p05'] and stats['p95']:
            mm_hint = f'；实测指尖距 P05–P95 约 {np.median(stats["p05"]):.1f}–{np.median(stats["p95"]):.1f} mm'
        if stats['saturated'] > 0:
            low = min(stats['min_values'])
            high = max(stats['max_values'])
            print(
                f'提醒：批次 {batch} {arm_labels.get(arm, arm)}夹爪有 {stats["saturated"]}/{stats["total"]} 条 episode '
                f'超过 95% 帧被截断为单一端值（归一化闭合度范围 {low:.3f}~{high:.3f}{mm_hint}）；'
                '如非刻意保持单态，请检查 hardware/grippers/gripper.yaml 的 closed_mm / open_mm 后重新运行 umi-solve.sh',
                file=sys.stderr,
            )
        if stats['both_ends'] > 0:
            avg_clipped = float(np.mean(stats['both_fractions']))
            print(
                f'提醒：批次 {batch} {arm_labels.get(arm, arm)}夹爪有 {stats["both_ends"]}/{stats["total"]} 条 episode '
                f'超过 90% 帧被双端截断为 0 或 1（平均截断 {avg_clipped:.1%}，连续态仅 {max(0.0, 1.0 - avg_clipped):.1%}{mm_hint}）；'
                'state 疑似因 hardware/grippers/gripper.yaml 的 closed_mm / open_mm 范围过窄退化为二值'
                '（调 action 闭合点请改 config/operations/export.yaml 的 gripper_action_close_threshold）',
                file=sys.stderr,
            )
        if stats['crossing_gaps'] > 0:
            print(
                f'提醒：批次 {batch} {arm_labels.get(arm, arm)}夹爪有 {stats["crossing_gaps"]}/{stats["total"]} 条 episode '
                f'存在跨越开闭阈值的连续缺失（最长缺 {stats["max_crossing_frames"]} 帧），期间由线性插值推定开闭时刻；'
                '如需阻止导出此类样本，可传 --max-gripper-crossing-gap-frames <帧数>',
                file=sys.stderr,
            )


def export_dataset(
    inputs: list[Path],
    output: Path,
    *,
    fps: int | None = None,
    lerobot_version: str | None = None,
    gripper_action_close_threshold: float | None = None,
    action_shift_frames: int | None = None,
    image_size: int | None = None,
    workers: int | None = None,
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
    max_gripper_crossing_gap_frames: int | None = None,
    full: bool = False,
) -> ExportResult:
    export_defaults = settings.values('export')
    if fps is None:
        fps = int(export_defaults['fps'])
    if lerobot_version is None:
        lerobot_version = str(export_defaults['lerobot_version'])
    if gripper_action_close_threshold is None:
        gripper_action_close_threshold = float(export_defaults['gripper_action_close_threshold'])
    if action_shift_frames is None:
        action_shift_frames = int(export_defaults['action_shift_frames'])
    output, sources, skipped, excluded = _validate_export_options(
        inputs, output, fps=fps, lerobot_version=lerobot_version,
        gripper_action_close_threshold=gripper_action_close_threshold,
        action_shift_frames=action_shift_frames,
        image_size=image_size, workers=workers,
        max_linear_speed_m_s=max_linear_speed_m_s,
        max_angular_speed_deg_s=max_angular_speed_deg_s,
    )
    repo_id = internal_repo_id(output)
    os.environ.setdefault('SVT_LOG', '1')
    from av.error import FFmpegError

    dataset_class = _load_lerobot(lerobot_version)
    uses_v3 = lerobot_version == 'v3.0'
    reused_episodes = 0
    if not uses_v3:
        # Fail fast across all episodes before allocating worker processes or encoding videos.
        dataset_arms, camera_shapes, loaded_episodes = _preflight_v21_sources(
            sources, fps, gripper_action_close_threshold, FFmpegError,
            action_shift_frames=action_shift_frames,
            max_linear_speed_m_s=max_linear_speed_m_s,
            max_angular_speed_deg_s=max_angular_speed_deg_s,
            max_gripper_crossing_gap_frames=max_gripper_crossing_gap_frames,
        )
        output_shapes = _target_shapes(camera_shapes, image_size)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{output.name}.', dir=output.parent) as scratch, ExitStack() as writer:
        staged = Path(scratch) / 'dataset'
        if not uses_v3:
            episode_records, endpoints, frame_count, reused_episodes = _export_v21_episodes(
                dataset_class, sources, loaded_episodes, staged, output,
                repo_id=repo_id, fps=fps,
                gripper_action_close_threshold=gripper_action_close_threshold,
                action_shift_frames=action_shift_frames,
                image_size=image_size, workers=workers,
                dataset_arms=dataset_arms, output_shapes=output_shapes, ffmpeg_error=FFmpegError,
                max_linear_speed_m_s=max_linear_speed_m_s,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
                full=full,
            )
        else:
            dataset_arms, output_shapes, episode_records, endpoints, frame_count = _export_v30_episodes(
                dataset_class, sources, staged, writer,
                repo_id=repo_id, fps=fps,
                gripper_action_close_threshold=gripper_action_close_threshold,
                action_shift_frames=action_shift_frames,
                image_size=image_size, ffmpeg_error=FFmpegError,
                max_linear_speed_m_s=max_linear_speed_m_s,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
                max_gripper_crossing_gap_frames=max_gripper_crossing_gap_frames,
            )

        writer.close()
        export_meta = dict(
            schema_version=2,
            schema_id='g2_lerobot_keys_v3',
            fps=fps,
            arms=list(dataset_arms),
            pose_frame=POSE_FRAME,
            pose_semantics='flange',
            rotation='rot6d',
            rot6d_convention='first_two_columns_fortran',
            gripper_semantics='close_ratio_0_open_1_closed',
            gripper_state_representation='continuous_0_1',
            gripper_action_representation='binary_0_1',
            gripper_filter='median_3',
            gripper_action_close_threshold=float(gripper_action_close_threshold),
            action_shift_frames=int(action_shift_frames),
            action_last_frame='clamp',
            episodes=episode_records,
            skipped=list(map(str, skipped)),
            excluded=list(map(str, excluded)),
        )
        if max_linear_speed_m_s is not None or max_angular_speed_deg_s is not None:
            export_meta['retiming'] = dict(
                mode='speed_capped',
                max_linear_speed_m_s=max_linear_speed_m_s,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
            )
        _warn_gripper_clipping(episode_records)
        if not uses_v3:
            export_meta['video_codec'] = 'h264'
        if image_size is not None:
            export_meta['image_size_px'] = image_size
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
            validate_export_target(output)
            backup = Path(scratch) / 'previous'
            output.rename(backup)
            try:
                staged.rename(output)
            except BaseException:
                if not output.exists() and backup.exists():
                    backup.rename(output)
                raise
        else:
            staged.rename(output)

    instructions = tuple(dict.fromkeys(instruction for _, instruction, _, _ in endpoints))
    gripper_summary = _summarize_exported_grippers(episode_records)
    return ExportResult(
        output, len(episode_records), frame_count, skipped,
        instructions=instructions,
        gripper_summary=gripper_summary,
        excluded=excluded,
        arms=dataset_arms,
        reused_episodes=reused_episodes,
    )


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
