"""TUM 轨迹格式的米制位置、秒时间戳和 xyzw 四元数读写。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def write_tum(
    path: Path, times_s: np.ndarray, positions: np.ndarray, quaternions_xyzw: np.ndarray, header: str
) -> None:
    """按项目既有精度写入 TUM 轨迹。"""
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for header_line in header.strip().splitlines():
            stream.write('# ' + header_line + '\n')
        for frame_index in range(len(times_s)):
            stream.write(
                '%.6f %.6f %.6f %.6f %.9f %.9f %.9f %.9f\n'
                % (times_s[frame_index], *positions[frame_index], *quaternions_xyzw[frame_index])
            )
