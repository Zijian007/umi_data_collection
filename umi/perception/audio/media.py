"""FFmpeg and FFprobe adapters shared by audio synchronization methods."""

import json
import subprocess
from pathlib import Path

import numpy as np


class AudioSyncError(RuntimeError):
    """The audio pair cannot provide a trustworthy synchronization estimate."""


def _read(command: list[str], path: Path) -> bytes:
    try:
        return subprocess.run(command, capture_output=True, check=True).stdout
    except FileNotFoundError as error:
        raise AudioSyncError(f'音频处理需要 {command[0]}') from error
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors='replace').strip().splitlines()
        message = detail[-1] if detail else f'exit {error.returncode}'
        raise AudioSyncError(f'{command[0]} 读取原片失败：{path}：{message}') from error


def probe(path: Path) -> dict:
    command = ['ffprobe', '-v', 'error', '-print_format', 'json', '-show_streams', '-show_format', str(path)]
    return json.loads(_read(command, path))


def mono_pcm(
    path: Path,
    sample_rate_hz: int,
    *,
    executable: str = 'ffmpeg',
    sample_format: str = 's16le',
    first_audio_stream: bool = True,
) -> np.ndarray:
    """Read mono audio with the caller's sample format and stream selection."""
    command = [executable, '-v', 'error', '-i', str(path)]
    if first_audio_stream:
        command.extend(('-map', '0:a:0'))
    command.extend(('-ac', '1', '-ar', str(sample_rate_hz), '-f', sample_format, '-'))
    dtype = {'s16le': '<i2', 'f32le': '<f4'}[sample_format]
    return np.frombuffer(_read(command, path), dtype=dtype).astype(np.float64)
