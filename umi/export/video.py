"""多进程并行直编 H.264 视频并计算兼容 LeRobot 的视频统计量。"""

from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
import queue
from typing import Iterator

import numpy as np

from umi.export.episode import ArmRecording, load_episode, selected_frames
from umi.perception.video import hwaccel
from umi.store.task_results import ResultPaths

VIDEO_CODEC = 'libx264'
VIDEO_PIX_FMT = 'yuv420p'
VIDEO_GOP = 2
VIDEO_CRF = 23
VIDEO_PRESET = 'veryfast'

_WORKER_GPU_INDEX: int | None = None


def init_nvenc_worker(gpu_queue) -> None:
    """为多进程导出 worker 绑定固定的 NVENC GPU 编号，避免所有进程挤占 GPU 0 触发会话数上限。"""
    global _WORKER_GPU_INDEX
    try:
        _WORKER_GPU_INDEX = int(gpu_queue.get(timeout=5.0))
    except (queue.Empty, ValueError, TypeError):
        _WORKER_GPU_INDEX = None


@contextmanager
def nvenc_worker_pool_kwargs(worker_count: int, mp_context) -> Iterator[dict]:
    """多卡 NVENC 就绪时生成 ProcessPoolExecutor 的轮询绑定参数，退出时清理队列资源。"""
    try:
        use_nvenc = hwaccel.use_pyav_nvenc()
    except (RuntimeError, ValueError):
        use_nvenc = False
    gpu_count = hwaccel.nvidia_gpu_count() if use_nvenc else 0
    if not use_nvenc or gpu_count <= 1 or worker_count <= 1:
        yield {}
        return
    gpu_queue = mp_context.Queue()
    for slot in range(worker_count):
        gpu_queue.put(slot % gpu_count)
    try:
        yield {'initializer': init_nvenc_worker, 'initargs': (gpu_queue,)}
    finally:
        gpu_queue.cancel_join_thread()
        gpu_queue.close()


def _sample_indices(data_len: int) -> list[int]:
    min_samples = min(100, data_len)
    num_samples = max(min_samples, min(int(data_len**0.75), 10_000))
    return np.round(np.linspace(0, data_len - 1, num_samples)).astype(int).tolist()


def _auto_downsample_chw(img_chw: np.ndarray, *, target_size: int = 150, max_size_threshold: int = 300) -> np.ndarray:
    _, height, width = img_chw.shape
    if max(width, height) < max_size_threshold:
        return img_chw
    factor = int(width / target_size) if width > height else int(height / target_size)
    return img_chw[:, ::factor, ::factor]


def encode_arm_video_and_stats(
    recording: ArmRecording,
    rows: np.ndarray,
    output_path: Path,
    *,
    fps: int,
    threads: int = 2,
    image_size: int | None = None,
    gpu_index: int | None = None,
) -> dict[str, np.ndarray]:
    """从原视频按帧映射流式直编 H.264 MP4，并按 LeRobot 规则抽取帧计算通道统计量。"""
    import av

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sampled_indices = _sample_indices(len(rows))
    positions_by_index: dict[int, list[int]] = {}
    for pos, frame_idx in enumerate(sampled_indices):
        positions_by_index.setdefault(frame_idx, []).append(pos)

    height, width = (image_size, image_size) if image_size is not None else recording.image_shape[:2]
    sampled_array: np.ndarray | None = None

    hw_mode = hwaccel.configured_hwaccel()
    want_nvenc = (width >= 160 and height >= 160) and hwaccel.use_pyav_nvenc(hw_mode)
    selected_gpu = _WORKER_GPU_INDEX if gpu_index is None else gpu_index

    def _run_encode(use_nvenc: bool) -> None:
        nonlocal sampled_array
        sampled_array = None
        with av.open(str(recording.video)) as src, av.open(str(output_path), 'w') as dst:
            if use_nvenc:
                nvenc_options = {
                    'g': str(VIDEO_GOP),
                    'bf': '0',
                    'rc': 'constqp',
                    'qp': str(VIDEO_CRF),
                    'preset': 'p4',
                }
                if selected_gpu is not None:
                    nvenc_options['gpu'] = str(selected_gpu)
                stream = dst.add_stream(
                    'h264_nvenc',
                    rate=fps,
                    options=nvenc_options,
                )
            else:
                stream = dst.add_stream(
                    VIDEO_CODEC,
                    rate=fps,
                    options={
                        'g': str(VIDEO_GOP),
                        'crf': str(VIDEO_CRF),
                        'preset': VIDEO_PRESET,
                        'threads': str(threads),
                        'x264-params': 'log-level=none',
                    },
                )
            stream.width = width
            stream.height = height
            stream.pix_fmt = VIDEO_PIX_FMT
            stream.time_base = Fraction(1, fps)

            for frame_idx, rgb in enumerate(selected_frames(src, recording, rows, image_size=image_size)):
                video_frame = av.VideoFrame.from_ndarray(rgb, format='rgb24')
                video_frame.pts = frame_idx
                for packet in stream.encode(video_frame):
                    dst.mux(packet)

                if frame_idx in positions_by_index:
                    downsampled = _auto_downsample_chw(np.transpose(rgb, (2, 0, 1)))
                    if sampled_array is None:
                        sampled_array = np.empty((len(sampled_indices), *downsampled.shape), dtype=np.uint8)
                    for pos in positions_by_index[frame_idx]:
                        sampled_array[pos] = downsampled

            for packet in stream.encode():
                dst.mux(packet)

    # auto 模式下若单卡并发触发 NVENC 会话上限将自动回退 libx264，抑制底层 C 库的刷屏报错。
    av.logging.set_level(av.logging.PANIC if (want_nvenc and hw_mode == 'auto') else av.logging.ERROR)
    try:
        try:
            _run_encode(want_nvenc)
        except (av.FFmpegError, OSError, RuntimeError):
            if not want_nvenc or hw_mode != 'auto':
                raise
            Path(output_path).unlink(missing_ok=True)
            av.logging.set_level(av.logging.ERROR)
            _run_encode(False)
    finally:
        av.logging.restore_default_callback()

    if sampled_array is None:
        raise ValueError(f'{recording.video} 没有可编码的视频帧')

    stats = {
        'min': np.min(sampled_array, axis=(0, 2, 3), keepdims=True),
        'max': np.max(sampled_array, axis=(0, 2, 3), keepdims=True),
        'mean': np.mean(sampled_array, axis=(0, 2, 3), keepdims=True),
        'std': np.std(sampled_array, axis=(0, 2, 3), keepdims=True),
    }
    return {
        **{k: np.squeeze(v / 255.0, axis=0) for k, v in stats.items()},
        'count': np.array([len(sampled_array)]),
    }


def prepare_v21_episode(
    index: int,
    publication: Path,
    paths: ResultPaths,
    fps: int,
    video_targets: dict[str, Path],
    camera_keys: dict[str, str],
    encoder_threads: int,
    image_size: int | None = None,
    gripper_action_close_threshold: float = 0.15,
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
    action_shift_frames: int = 1,
) -> tuple[int, str, str, np.ndarray, np.ndarray, dict, dict[str, dict[str, np.ndarray]]]:
    """在独立 worker 中加载轨迹、直编 H.264 视频并计算视频统计量。"""
    try:
        episode = load_episode(
            publication,
            paths,
            fps,
            gripper_action_close_threshold=gripper_action_close_threshold,
            action_shift_frames=action_shift_frames,
            max_linear_speed_m_s=max_linear_speed_m_s,
            max_angular_speed_deg_s=max_angular_speed_deg_s,
        )
        video_stats: dict[str, dict[str, np.ndarray]] = {}
        for arm in episode.active_arms:
            video_stats[camera_keys[arm]] = encode_arm_video_and_stats(
                episode.arms[arm],
                episode.rows[arm],
                video_targets[arm],
                fps=fps,
                threads=encoder_threads,
                image_size=image_size,
            )
        return (
            index,
            str(publication),
            episode.task,
            episode.state,
            episode.action,
            episode.provenance,
            video_stats,
        )
    except Exception as error:
        raise ValueError(f'{publication} 导出失败：{error or type(error).__name__}') from error
