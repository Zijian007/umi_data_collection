"""场景共享地图按需读取与坐标系放置展示。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from itertools import product
from pathlib import Path

from umi.config import operational_settings as settings
from umi.perception.orb import atlas
from umi.store import layout
from umi.viewer.trajectory import compose_quaternions
from umi.viewer.trajectory import rotation_quaternion


def _require_local(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f'路径超出当前数据根目录：{path}')
    return resolved


def _is_finite_vector(value, length: int) -> bool:
    return (isinstance(value, list) and len(value) == length
            and all(type(v) in (int, float) and math.isfinite(v) for v in value))


def _validate_submap_header(item: object) -> None:
    if (not isinstance(item, dict) or type(item.get('index')) is not int
            or item.get('coordinates') not in ('map', 'trajectory')
            or not isinstance(item.get('alignment'), dict)
            or item['alignment'].get('status') not in ('aligned', 'unaligned')
            or (item['coordinates'] == 'trajectory') != (item['alignment']['status'] == 'aligned')):
        raise ValueError('子地图信息无效')


def _validate_submap_geometry(item: dict) -> None:
    points, keyframes = item.get('points'), item.get('keyframes')
    if not isinstance(points, list) or len(points) > atlas.MAX_POINTS or not all(_is_finite_vector(p, 3) for p in points):
        raise ValueError('地图点数据无效')
    for keyframe in keyframes if isinstance(keyframes, list) else ():
        if (not isinstance(keyframe, dict) or not _is_finite_vector(keyframe.get('position'), 3)
                or not _is_finite_vector(keyframe.get('quaternion'), 4)
                or type(keyframe.get('time')) not in (float, int) or not math.isfinite(keyframe['time'])
                or sum(v * v for v in keyframe['quaternion']) <= .5):
            raise ValueError('地图关键帧数据无效')
    if not isinstance(keyframes, list):
        raise ValueError('地图关键帧数据无效')
    bounds = item.get('bounds')
    if bounds is not None and (not isinstance(bounds, list) or len(bounds) != 2
                               or not all(_is_finite_vector(v, 3) for v in bounds)):
        raise ValueError('地图范围无效')


def _validate_submap_alignment(alignment: dict) -> None:
    rotation = alignment.get('rotation')
    scale = alignment.get('scale')
    if (type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
            or not _is_finite_vector(alignment.get('translation'), 3) or not isinstance(rotation, list)
            or len(rotation) != 3 or not all(_is_finite_vector(row, 3) for row in rotation)):
        raise ValueError('地图坐标变换无效')


def validate(atlas_record: dict) -> dict:
    if (not isinstance(atlas_record, dict) or atlas_record.get('kind') != 'umi_map_view'
            or atlas_record.get('schema_version') != 1 or not isinstance(atlas_record.get('maps'), list)):
        raise ValueError('地图展示数据格式无效')
    for item in atlas_record['maps']:
        _validate_submap_header(item)
        _validate_submap_geometry(item)
        if item['coordinates'] == 'trajectory':
            _validate_submap_alignment(item['alignment'])
    # 校验元数据中也没有 NaN/Inf；浏览器 JSON.parse 不接受这些值。
    json.dumps(atlas_record, allow_nan=False)
    return atlas_record


def limit_points(document: dict) -> dict:
    budget = settings.values('viewer')['map_max_points']
    return dict(document, maps=[dict(item, points=item['points'][::max(1, (len(item['points']) + budget - 1) // budget)])
                               for item in document['maps']])


def load(directory: Path, summary: dict) -> dict:
    return limit_points(_load(directory, summary))


def _load(directory: Path, summary: dict) -> dict:
    if summary.get('mode') == 'poster':
        return dict(kind='umi_map_view', schema_version=1, maps=[],
                    note='任务海报坐标；无预建场景地图，不叠加旧地图。')
    if summary.get('mode') == 'local':
        return dict(kind='umi_map_view', schema_version=1, maps=[],
                    note='独立回退轨迹使用局部坐标，不叠加共享场景地图。')
    if summary.get('mode') == 'scene':
        return load_shared(directory, summary)
    return dict(kind='umi_map_view', schema_version=1, maps=[],
                note='未关联共享场景地图。')


def load_shared(directory: Path, summary: dict) -> dict:
    """读取本场景固定版本的展示地图；允许单独打开任务，但不接受任意外部路径。"""
    reference, scene = summary.get('map'), summary.get('scene', {})
    if (not isinstance(reference, dict) or not isinstance(scene, dict) or not isinstance(reference.get('path'), str)
            or Path(reference['path']).is_absolute()
            or not isinstance(reference.get('sha256'), str)
            or not re.fullmatch('[0-9a-f]{64}', reference['sha256'])
            or not isinstance(scene.get('version'), str)
            or not re.fullmatch('[0-9a-f_-]+', scene['version'])):
        raise ValueError('场景地图引用无效')
    # 先按引用的原始位置检查固定布局，再解析软链接，防止跨场景或目录越界。
    path = Path(os.path.abspath(directory / reference['path']))
    if len(path.parents) < 5:
        raise ValueError('场景地图引用路径无效')
    map_owner = path.parents[4]
    scene_root = map_owner.parent if layout.is_batch(map_owner) else map_owner
    expected = map_owner / layout.INTERNAL / 'maps/versions' / scene['version'] / 'map.json'
    if (path != expected or not directory.resolve().is_relative_to(map_owner.resolve())
            or not path.resolve().is_relative_to(map_owner.resolve())
            or scene_root.name != scene.get('name')):
        raise ValueError('场景地图引用越界或不属于当前场景')
    manifest_path = path.parent / 'manifest.json'
    _require_local(manifest_path, scene_root)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest.get('kind') != 'umi_scene' or manifest.get('name') != scene.get('name')
            or manifest.get('version') != scene['version']
            or manifest.get('frame_id') != reference.get('frame_id', scene.get('frame_id'))
            or manifest.get('assets', {}).get('map.json') != reference['sha256']):
        raise ValueError('场景地图版本、坐标系或内容身份不一致')
    display_map = path.read_bytes()
    if hashlib.sha256(display_map).hexdigest() != reference['sha256']:
        raise ValueError('场景地图内容已变化')
    document = validate(json.loads(display_map))
    output_map = scene.get('T_output_map') or scene.get('T_board_scene')
    if output_map is not None:
        for item in document['maps']:
            if item['coordinates'] == 'trajectory':
                _place_in_output_frame(item, output_map)
    return document


def _place_in_output_frame(item: dict, matrix: list) -> None:
    rotation = [row[:3] for row in matrix[:3]]
    quaternion = rotation_quaternion(rotation)

    def position(point):
        return [sum(a*b for a, b in zip(row, point)) + row[3] for row in matrix[:3]]

    item['points'] = [position(p) for p in item['points']]
    for keyframe in item['keyframes']:
        keyframe['position'] = position(keyframe['position'])
        keyframe['quaternion'] = compose_quaternions(quaternion, keyframe['quaternion'])
    if item.get('bounds'):
        corners = [position(p) for p in product(*zip(*item['bounds']))]
        item['bounds'] = [[op(axis) for axis in zip(*corners)] for op in (min, max)]
    alignment = item['alignment']
    alignment['translation'] = position(alignment['translation'])
    columns = list(zip(*alignment['rotation']))
    alignment['rotation'] = [[sum(a*b for a, b in zip(row, col)) for col in columns] for row in rotation]
