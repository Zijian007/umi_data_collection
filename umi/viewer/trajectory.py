"""查看器的轨迹、逐帧约束和标签间距解析，以及固定外参轨迹转换。"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from umi.core.frame import VALID_TAG_DISTANCE_SOURCES
from umi.store.task_results import POSE_COLUMNS
from umi.viewer import ViewerDataError


def trajectory_from_poses(times: list[float], positions: list[list[float]], quaternions: list[list[float]]) -> dict:
    distances = [math.dist(first, second) for first, second in zip(positions, positions[1:])]
    return dict(position=positions, quaternion=quaternions,
        speed=[0.] + [distance / (end - start) for distance, start, end in zip(distances, times, times[1:])],
        path_length=sum(distances),
        extent=[max(position[axis] for position in positions) - min(position[axis] for position in positions)
                for axis in range(3)])


def _unit_quaternion(quaternion: list[float]) -> list[float]:
    norm = math.sqrt(sum(component * component for component in quaternion))
    if len(quaternion) != 4 or not math.isfinite(norm) or not .9 < norm < 1.1:
        raise ValueError('外参需要有限的单位四元数')
    return [component / norm for component in quaternion]


def rotation_quaternion(rotation: list[list[float]]) -> list[float]:
    if len(rotation) != 3 or any(len(row) != 3 for row in rotation):
        raise ValueError('法兰外参需要 3×3 旋转矩阵')
    if any(not math.isfinite(component) for row in rotation for component in row):
        raise ValueError('法兰外参旋转矩阵包含非有限数值')
    if any(abs(sum(rotation[row][first] * rotation[row][second] for row in range(3))
               - int(first == second)) > 1e-6 for first in range(3) for second in range(3)):
        raise ValueError('法兰外参旋转矩阵不正交')
    trace = sum(rotation[axis][axis] for axis in range(3))
    candidates = [1 + 2 * rotation[axis][axis] - trace for axis in range(3)] + [1 + trace]
    dominant = max(range(4), key=lambda axis: candidates[axis])
    scale = 2 * math.sqrt(candidates[dominant])
    if dominant == 3:
        quaternion = [(rotation[2][1] - rotation[1][2]) / scale,
                      (rotation[0][2] - rotation[2][0]) / scale,
                      (rotation[1][0] - rotation[0][1]) / scale, scale / 4]
    else:
        next_axis, last_axis = (dominant + 1) % 3, (dominant + 2) % 3
        quaternion = [0.] * 4
        quaternion[dominant] = scale / 4
        quaternion[next_axis] = (rotation[dominant][next_axis] + rotation[next_axis][dominant]) / scale
        quaternion[last_axis] = (rotation[dominant][last_axis] + rotation[last_axis][dominant]) / scale
        quaternion[3] = (rotation[last_axis][next_axis] - rotation[next_axis][last_axis]) / scale
    return _unit_quaternion(quaternion)


def _rotate(quaternion: list[float], vector: list[float]) -> list[float]:
    qx, qy, qz, qw = quaternion
    vector_x, vector_y, vector_z = vector
    cross_x, cross_y, cross_z = qy * vector_z - qz * vector_y, qz * vector_x - qx * vector_z, qx * vector_y - qy * vector_x
    return [vector_x + 2 * (qw * cross_x + qy * cross_z - qz * cross_y),
            vector_y + 2 * (qw * cross_y + qz * cross_x - qx * cross_z),
            vector_z + 2 * (qw * cross_z + qx * cross_y - qy * cross_x)]


def _inverse_pose(quaternion: list[float], translation: list[float]) -> tuple[list[float], list[float]]:
    if len(translation) != 3 or not all(math.isfinite(component) for component in translation):
        raise ValueError('外参平移需要三个有限数值')
    inverse = [-component for component in quaternion[:3]] + [quaternion[3]]
    return inverse, _rotate(inverse, [-component for component in translation])


def compose_quaternions(left, right):
    x, y, z, w = left
    a, b, c, d = right
    return _unit_quaternion([w*a + x*d + y*c - z*b, w*b - x*c + y*d + z*a,
                             w*c + x*b - y*a + z*d, w*d - x*a - y*b - z*c])


def _transform_track(times: list[float], track: dict, offset: tuple[list[float], list[float]]) -> dict:
    rotation, translation = offset
    positions, quaternions = [], []
    for position, quaternion in zip(track['position'], track['quaternion']):
        rotated = _rotate(quaternion, translation)
        positions.append([position[axis] + rotated[axis] for axis in range(3)])
        quaternions.append(compose_quaternions(quaternion, rotation))
    return trajectory_from_poses(times, positions, quaternions)


def derive_body_tracks(times: list[float], flange: dict, settings: dict) -> dict:
    flange_geometry = settings['T_camera_flange']
    camera_offset = _inverse_pose(rotation_quaternion(flange_geometry['R_rows']), flange_geometry['t_m'])
    camera = _transform_track(times, flange, camera_offset)
    measured = settings['measurements']['front']
    imu_offset = _inverse_pose(_unit_quaternion(measured['q_xyzw']), measured['p'])
    return dict(camera=camera, imu=_transform_track(times, camera, imu_offset))


def _append_tag_distance(columns: dict, row: dict) -> None:
    try:
        validity_code = row['tag_distance_valid']
        value = float(row['tag_distance_mm']) if row['tag_distance_mm'] else None
        source = row['tag_distance_source']
        valid = validity_code == '1'
        if (validity_code not in ('0', '1') or valid != (value is not None)
                or valid != (source in VALID_TAG_DISTANCE_SOURCES)
                or value is not None and (not math.isfinite(value) or value < 0)):
            raise ValueError('invalid tag distance')
    except (KeyError, ValueError, TypeError) as error:
        raise ViewerDataError('标签间距的时间、有效性或数值无效') from error
    columns['distance_mm'].append(value)
    columns['valid'].append(valid)
    columns['source'].append(source)


def read_flange_trajectory(path: Path) -> tuple[dict, dict | None]:
    """Read flange poses and their optional distance measurements from one CSV time axis."""
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or ()
        if not set(POSE_COLUMNS).issubset(names):
            raise ViewerDataError(f'{path.name} 缺少必需的位姿列')
        distance = dict(distance_mm=[], valid=[], source=[]) if 'tag_distance_mm' in names else None

        def rows():
            for row in reader:
                yield [row[column] for column in POSE_COLUMNS]
                if distance is not None:
                    _append_tag_distance(distance, row)

        return _read_trajectory(path, rows()), distance


def _read_trajectory(path: Path, rows) -> dict:
    times, positions, quaternions = [], [], []
    for line_number, row in enumerate(rows, 1):
        try:
            values = list(map(float, row))
            if len(values) != 8 or not all(math.isfinite(v) for v in values):
                raise ValueError('需要 8 个有限数值')
            if times and values[0] <= times[-1]:
                raise ValueError('时间戳必须严格递增')
            q = values[4:]
            norm = math.sqrt(sum(v * v for v in q))
            if not 0.9 < norm < 1.1:
                raise ValueError('姿态四元数不是单位四元数')
        except (TypeError, ValueError) as error:
            raise ViewerDataError(f'{path.name} 第 {line_number} 行：{error}') from error
        times.append(values[0])
        positions.append(values[1:4])
        quaternions.append([v / norm for v in q])
    if len(times) < 2:
        raise ViewerDataError(f'{path.name} 至少需要两个轨迹点')
    return dict(times=times, **trajectory_from_poses(times, positions, quaternions))


_VALID_POSITION_SOURCES = frozenset({
    'visual_and_poster',
    'visual',
    'poster',
    'cross_arm',
    'visual_and_cross_arm',
    'poster_and_cross_arm',
    'visual_and_poster_and_cross_arm',
    'imu',
})
_VALID_QUALITY_TIERS = frozenset({'high', 'medium', 'low', 'unknown'})


def _optional_bool(raw: str | None) -> bool | None:
    if raw in ('0', '1'):
        return raw == '1'
    return None


def _optional_nonneg_int(raw: str | None) -> int | None:
    if raw and raw.isdecimal():
        return int(raw)
    return None


def _optional_finite_float(raw: str | None) -> float | None:
    if raw is None or raw == '':
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def read_frames(path: Path, times: list[float]) -> tuple[list[dict], list[str]]:
    frames = [dict(constraint='unknown', tracked=None, video_frame=i * 2) for i in range(len(times))]
    if not path.is_file():
        return frames, ['缺少逐帧信息，约束类型显示为未知。']
    invalid = 0
    seen = set()
    with path.open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            try:
                index = int(row['row'])
                if index < 0 or index >= len(times) or index in seen:
                    raise ValueError('row')
                time = float(row['t_episode_s'])
                if not math.isfinite(time) or abs(time - times[index]) > 1e-4:
                    raise ValueError('time')
                constraint = row['constraint']
                if constraint not in ('full', 'rot', 'imu'):
                    raise ValueError('constraint')
                video_frame = int(row['video_frame'])
                if video_frame < 0:
                    raise ValueError('video_frame')
                tracked = int(row['front_lens_tracked'])
                if tracked not in (0, 1):
                    raise ValueError('tracked')
                frame = dict(constraint=constraint, tracked=bool(tracked), video_frame=video_frame)
                source_frame = row.get('source_video_frame') or ''
                if source_frame.isdecimal():
                    frame['source_video_frame'] = int(source_frame)
                pos_source = row.get('position_source')
                if pos_source in _VALID_POSITION_SOURCES:
                    frame['position_source'] = pos_source
                for flag_key in ('poster_position_supported', 'direct_position_supported', 'cross_position_supported'):
                    flag_val = _optional_bool(row.get(flag_key))
                    if flag_val is not None:
                        frame[flag_key] = flag_val
                for int_key in ('natural_front_count', 'natural_rear_count'):
                    int_val = _optional_nonneg_int(row.get(int_key))
                    if int_val is not None:
                        frame[int_key] = int_val
                for float_key in (
                    'natural_spatial_spread',
                    'time_since_direct_support_s',
                    'time_since_position_support_s',
                    'position_support_gap_s',
                ):
                    float_val = _optional_finite_float(row.get(float_key))
                    if float_val is not None:
                        frame[float_key] = float_val
                tier = row.get('quality_tier')
                if tier in _VALID_QUALITY_TIERS:
                    frame['quality_tier'] = tier
                frames[index] = frame
                seen.add(index)
            except (ValueError, KeyError, TypeError):
                invalid += 1
    notes = []
    if invalid or len(seen) != len(times):
        notes.append(f'逐帧信息有 {invalid} 行无效，{len(times) - len(seen)} 帧缺失；缺失帧约束显示为未知。')
    return frames, notes
