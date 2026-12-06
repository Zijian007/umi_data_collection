"""多进程并行直编 H.264 视频并计算兼容 LeRobot 的视频统计量。"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np

from umi.export.episode import ArmRecording, load_episode, selected_frames
from umi.perception.video import hwaccel
from umi.store.task_results import ResultPaths

VIDEO_CODEC = 'libx264'
VIDEO_PIX_FMT = 'yuv420p'
VIDEO_GOP = 2
VIDEO_CRF = 23
VIDEO_PRESET = 'veryfast'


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

    def _run_encode(use_nvenc: bool) -> None:
        nonlocal sampled_array
        sampled_array = None
        with av.open(str(recording.video)) as src, av.open(str(output_path), 'w') as dst:
            if use_nvenc:
                stream = dst.add_stream(
                    'h264_nvenc',
                    rate=fps,
                    options={
                        'g': str(VIDEO_GOP),
                        'bf': '0',
                        'rc': 'constqp',
                        'qp': str(VIDEO_CRF),
                        'preset': 'p4',
                    },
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

    av.logging.set_level(av.logging.ERROR)
    try:
        try:
            _run_encode(want_nvenc)
        except Exception:
            if not want_nvenc or hw_mode != 'auto':
                raise
            Path(output_path).unlink(missing_ok=True)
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
    pose_target: str,
    video_targets: dict[str, Path],
    camera_keys: dict[str, str],
    encoder_threads: int,
    image_size: int | None = None,
    gripper_mode: str = 'continuous',
    gripper_closed_mm: float | None = None,
    gripper_open_mm: float | None = None,
    gripper_action_close_threshold: float = 0.6,
    gripper_action_open_threshold: float = 0.4,
    gripper_action_lead_s: float = 0.1,
) -> tuple[int, str, str, np.ndarray, np.ndarray, dict, dict[str, dict[str, np.ndarray]]]:
    """在独立 worker 中加载轨迹、直编 H.264 视频并计算视频统计量。"""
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
