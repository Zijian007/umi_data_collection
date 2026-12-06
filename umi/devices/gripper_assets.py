"""解析夹爪实测资产。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from umi.core.geometry import camera_from_tcp, validate_transform


def validate_close_threshold_mm(value) -> float:
    """校验夹爪三维标签闭合阈值（正的有限毫米数）。"""
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        raise ValueError('close_threshold_mm 必须是正的有限毫米数')
    return float(value)


def validate_gripper_range_mm(closed_mm, open_mm) -> tuple[float, float]:
    """校验连续归一化用的夹爪全闭/全开标签中心距（mm，要求 0 < closed_mm < open_mm）。"""
    if type(closed_mm) not in (int, float) or not np.isfinite(closed_mm) or closed_mm <= 0:
        raise ValueError('closed_mm 必须是正的有限毫米数')
    if type(open_mm) not in (int, float) or not np.isfinite(open_mm) or open_mm <= 0:
        raise ValueError('open_mm 必须是正的有限毫米数')
    closed, opened = float(closed_mm), float(open_mm)
    if closed >= opened:
        raise ValueError(f'closed_mm（{closed:g}）必须小于 open_mm（{opened:g}）')
    return closed, opened


def validate_tag_sizes(document: dict) -> dict:
    """校验并归一化指尖测距标签配置（支持 YAML 整数键 0/1 或字符串键 "0"/"1"）。"""
    if not isinstance(document, dict):
        raise ValueError('标签间距配置需要 tag_sizes_mm（ID 0/1 黑框边长）与 close_threshold_mm（闭合阈值 mm），可选成对填写 closed_mm 与 open_mm')
    has_closed = 'closed_mm' in document
    has_open = 'open_mm' in document
    if has_closed != has_open:
        raise ValueError('closed_mm 与 open_mm 必须同时填写')
    allowed_keys = {'tag_sizes_mm', 'close_threshold_mm'} | ({'closed_mm', 'open_mm'} if has_closed else set())
    if document.keys() != allowed_keys:
        raise ValueError('标签间距配置需要 tag_sizes_mm（ID 0/1 黑框边长）与 close_threshold_mm（闭合阈值 mm），可选成对填写 closed_mm 与 open_mm')
    raw_sizes = document['tag_sizes_mm']
    if not isinstance(raw_sizes, dict):
        raise ValueError('tag_sizes_mm 必须包含键 "0" 和 "1"')
    normalized: dict[str, float] = {}
    for key, value in raw_sizes.items():
        if key not in ('0', '1', 0, 1) or isinstance(key, bool):
            raise ValueError('tag_sizes_mm 必须包含键 "0" 和 "1"')
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError('标签边长必须是正的有限毫米数')
        str_key = str(key)
        if str_key in normalized:
            raise ValueError('tag_sizes_mm 包含重复的标签 ID')
        normalized[str_key] = float(value)
    if normalized.keys() != {'0', '1'}:
        raise ValueError('tag_sizes_mm 必须包含键 "0" 和 "1"')
    threshold = validate_close_threshold_mm(document['close_threshold_mm'])
    result: dict = dict(tag_sizes_mm=normalized, close_threshold_mm=threshold)
    if has_closed:
        closed, opened = validate_gripper_range_mm(document['closed_mm'], document['open_mm'])
        result['closed_mm'] = closed
        result['open_mm'] = opened
    return result


def read_tag_sizes(path: Path) -> dict:
    return validate_tag_sizes(json.loads(path.read_text(encoding='utf-8')))


def read_tcp_geometry(path: Path) -> dict:
    """在资产入口读取并验证安装外参，计算阶段直接使用已解析的几何。"""
    geometry = json.loads(path.read_text())
    if geometry["units"] != "metres":
        raise ValueError("TCP 变换的 units 必须为 metres")
    validate_transform(camera_from_tcp(geometry))
    return geometry


def camera_from_base_tag(geometry: dict) -> np.ndarray:
    block = geometry.get('T_camera_base_tag')
    if not isinstance(block, dict) or set(block) != {'R_rows', 't_m'}:
        raise ValueError('base_tag 外参文件需要 T_camera_base_tag.{R_rows, t_m}')
    try:
        rotation = np.asarray(block['R_rows'], dtype=float)
        translation = np.asarray(block['t_m'], dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'base_tag 外参矩阵数值无效：{error}') from error
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError('base_tag 外参需要 3×3 的 R_rows 和长度为 3 的 t_m')
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return validate_transform(transform)


def read_base_tag_extrinsic(path: Path) -> dict:
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(document, dict) or document.get('units') != 'metres':
        raise ValueError('base_tag 外参变换的 units 必须为 metres')
    if 'tag_id' in document and (type(document['tag_id']) is not int or not 0 <= document['tag_id'] < 100):
        raise ValueError('base_tag 外参文件的 tag_id 必须为 0–99 整数')
    if 'tag_size_mm' in document and (
        type(document['tag_size_mm']) not in (int, float)
        or not np.isfinite(document['tag_size_mm'])
        or document['tag_size_mm'] <= 0
    ):
        raise ValueError('base_tag 外参文件的 tag_size_mm 必须为正数')
    matrix = camera_from_base_tag(document)
    return dict(document, T_camera_base_tag_matrix=matrix.tolist())
