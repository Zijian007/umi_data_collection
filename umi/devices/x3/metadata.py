"""Read recording identity and duration without decoding its frames."""

from __future__ import annotations

import math
from pathlib import Path

from umi.devices import registry
from umi.infra import provenance as artifact_identity


def inspect(video: Path) -> dict:
    video = video.expanduser().resolve()
    if not video.is_file() or video.suffix.lower() != '.insv':
        raise ValueError(f'需要原始 INSV 录像：{video}')
    serial = registry.validate_id(registry.read_insv_serial(video))
    return dict(serial=serial, sha256=artifact_identity.file_hash(video))


def video_duration_s(video: Path) -> float:
    """Read the recording duration from container metadata without decoding frames."""
    import av

    with av.open(str(video)) as container:
        duration = float(container.duration or 0) / 1e6
        if duration <= 0:
            stream = next(iter(container.streams.video), None)
            if stream is not None and stream.duration is not None:
                duration = float(stream.duration * stream.time_base)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f'无法确定视频时长：{video}')
    return duration
