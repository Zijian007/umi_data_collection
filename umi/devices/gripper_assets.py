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


def read_tag_sizes(path: Path) -> dict:
    tag_size_document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(tag_size_document, dict) or tag_size_document.keys() != {'tag_sizes_mm', 'close_threshold_mm'}:
        raise ValueError('标签间距测量文件需要且仅需 tag_sizes_mm（ID 0/1 黑框边长）与 close_threshold_mm（闭合阈值 mm）')
    sizes = tag_size_document['tag_sizes_mm']
    if not isinstance(sizes, dict) or sizes.keys() != {'0', '1'}:
        raise ValueError('tag_sizes_mm 必须包含字符串键 "0" 和 "1"')
    if any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in sizes.values()):
        raise ValueError('标签边长必须是正的有限毫米数')
    threshold = validate_close_threshold_mm(tag_size_document['close_threshold_mm'])
    return dict(tag_sizes_mm={key: float(value) for key, value in sizes.items()}, close_threshold_mm=threshold)


def read_tcp_geometry(path: Path) -> dict:
    """在资产入口读取并验证安装外参，计算阶段直接使用已解析的几何。"""
    geometry = json.loads(path.read_text())
    if geometry["units"] != "metres":
        raise ValueError("TCP 变换的 units 必须为 metres")
    validate_transform(camera_from_tcp(geometry))
    return geometry
