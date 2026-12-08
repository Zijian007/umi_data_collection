"""Task output coordinates and the optional map used to estimate them."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from umi.infra import provenance

DEFAULT_AXES = 'z_up'
POSTER_PLANE_AXES = 'poster_plane'


@dataclass(frozen=True)
class MapReference:
    version: str | None
    frame_id: str | None


@dataclass(frozen=True)
class OutputCoordinates:
    frame_id: str | None
    scope: Literal['shared_scene', 'task_poster', 'local']
    backend: str | None
    source_map: MapReference | None
    T_output_map: list[list[float]] | None
    axes: str = DEFAULT_AXES
    units: str = 'metres'
    T_output_board: list[list[float]] | None = None

    @classmethod
    def from_record(cls, record: dict, *, source_map: dict | None = None) -> OutputCoordinates:
        scope = record.get('scope')
        if scope not in ('shared_scene', 'task_poster', 'local'):
            raise ValueError(f'未知输出坐标范围：{scope!r}')
        output_map = record.get('T_output_map')
        reference = None
        if scope == 'shared_scene' or (scope == 'task_poster' and output_map is not None):
            source = source_map if source_map is not None else record
            reference = MapReference(source.get('version'), source.get('frame_id'))
        backend = record.get('reconstruction_backend')
        if backend is None:
            backend = {'shared_scene': 'scene_map', 'task_poster': 'poster_independent', 'local': 'independent'}[scope]
        return cls(
            record.get('frame_id'),
            scope,
            backend,
            reference,
            output_map,
            record.get('axes') or DEFAULT_AXES,
            record.get('units', 'metres'),
            record.get('T_output_board'),
        )

    @staticmethod
    def evidence_from_record(record: dict) -> dict:
        coordinate_keys = {
            'frame_id',
            'scope',
            'reconstruction_backend',
            'version',
            'axes',
            'units',
            'T_output_map',
            'T_output_board',
        }
        return {key: value for key, value in record.items() if key not in coordinate_keys}

    def to_record(self) -> dict:
        record = dict(
            frame_id=self.frame_id,
            version=self.source_map.version if self.source_map else None,
            reconstruction_backend=self.backend,
            axes=self.axes,
            units=self.units,
        )
        if self.scope != 'shared_scene':
            record['scope'] = self.scope
        if self.T_output_map is not None:
            record['T_output_map'] = self.T_output_map
        if self.T_output_board is not None:
            record['T_output_board'] = self.T_output_board
        return record

    @property
    def uses_map(self) -> bool:
        return self.source_map is not None


def validate_poster_placement(matrix) -> None:
    if (not isinstance(matrix, list) or len(matrix) != 4
            or any(not isinstance(row, list) or len(row) != 4 for row in matrix)
            or any(type(x) not in (float, int) or not math.isfinite(x) for row in matrix for x in row)
            or matrix[3] != [0, 0, 0, 1]):
        raise ValueError('海报坐标变换无效')
    x, y, z = [row[:3] for row in matrix[:3]]
    cross = [x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0]]
    if (any(abs(math.hypot(*axis)-1) > 1e-6 for axis in (x, y, z))
            or abs(sum(a*b for a, b in zip(x, y))) > 1e-6
            or math.dist(cross, z) > 1e-6):
        raise ValueError('海报坐标旋转必须为右手正交矩阵')


def validate_poster_plane_board_transform(matrix) -> None:
    """核对 poster_plane 的 T_output_board 满足重力对齐下的 +X 朝海报外约定。

    允许海报任意偏斜/俯仰（+Z 严格沿重力向上、+X 为 -Z_board 的水平投影，此时 -Z_board 位于 X-Z 平面内且 matrix[0][2] < 0）；
    当海报退化为几乎水平贴放（|matrix[2][2]| ≈ 1）时，要求原点已平移至海报平面中心（排除未初始化的单位阵）。
    """
    validate_poster_placement(matrix)
    if abs(float(matrix[1][2])) > 1e-6 or float(matrix[0][2]) > 1e-6:
        raise ValueError('海报平面坐标变换与当前 +X 朝海报外约定不一致，请重新运行该任务')
    if float(matrix[0][2]) > -1e-3:
        is_horizontal = abs(float(matrix[2][2])) >= 1.0 - 1e-3
        translation_norm = math.hypot(float(matrix[0][3]), float(matrix[1][3]), float(matrix[2][3]))
        if not (is_horizontal and translation_norm > 1e-6):
            raise ValueError('海报平面坐标变换与当前 +X 朝海报外约定不一致，请重新运行该任务')


def task_poster_frame(recording_hashes: dict[str, str], layout_hash: str, *,
                      T_output_board: list[list[float]] | None = None) -> dict:
    identity = provenance.canonical_hash(dict(recordings=recording_hashes, layout=layout_hash))
    frame = dict(frame_id=f'poster:{identity}', scope='task_poster', axes=POSTER_PLANE_AXES, units='metres')
    if T_output_board is not None:
        frame['T_output_board'] = T_output_board
    return frame
