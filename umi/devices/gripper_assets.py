"""解析夹爪实测资产。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import numpy as np

from umi.core.geometry import camera_from_tcp, validate_transform


class Anchor(TypedDict):
    x: float
    mm: float


class WidthCalibration(TypedDict):
    anchors: list[Anchor]
    open_width_mm: float
    status: str


def read_width_calibration(path: Path) -> WidthCalibration:
    width_calibration_document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(width_calibration_document, dict):
        raise ValueError('夹爪宽度标定必须为 JSON 对象')
    if {'closed_threshold_mm', 'max_gap_s'} & width_calibration_document.keys():
        raise ValueError('宽度处理参数请移到 --expert-config 的 parameters.gripper_width_*，测量文件只保存实测关系')
    mapping = width_calibration_document.get('mapping', width_calibration_document)
    if not isinstance(mapping, dict) or not isinstance(mapping.get('anchors'), list) or len(mapping['anchors']) < 2:
        raise ValueError('宽度标定需要至少两个 anchors，每项包含 x（像素）和 mm')
    anchors = []
    for item in mapping['anchors']:
        if not isinstance(item, dict) or any(type(item.get(key)) not in (int, float) for key in ('x', 'mm')):
            raise ValueError('宽度标定的 x/mm 必须为有限数值')
        anchors.append(dict(x=float(item['x']), mm=float(item['mm'])))
    x = np.array([a['x'] for a in anchors])
    mm = np.array([a['mm'] for a in anchors])
    if (not np.isfinite(x).all() or not np.isfinite(mm).all() or x[0] <= 0 or mm[0] != 0
            or not np.all(np.diff(x) > 0) or not np.all(np.diff(mm) > 0)):
        raise ValueError('宽度标定锚点必须严格递增，首个宽度为 0 mm，像素距离为正')
    return dict(anchors=anchors, open_width_mm=float(mm[-1]),
                status=mapping.get('status', 'unspecified'))


def read_tag_sizes(path: Path) -> dict:
    tag_size_document = json.loads(path.read_text())
    if not isinstance(tag_size_document, dict) or tag_size_document.keys() != {'tag_sizes_mm'}:
        raise ValueError('标签间距测量文件需要且仅需 tag_sizes_mm，分别填写 ID 0/1 的黑色外框边长')
    sizes = tag_size_document['tag_sizes_mm']
    if not isinstance(sizes, dict) or sizes.keys() != {'0', '1'}:
        raise ValueError('tag_sizes_mm 必须包含字符串键 "0" 和 "1"')
    if any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in sizes.values()):
        raise ValueError('标签边长必须是正的有限毫米数')
    return dict(tag_sizes_mm={key: float(value) for key, value in sizes.items()})


def read_tcp_geometry(path: Path) -> dict:
    """在资产入口读取并验证安装外参，计算阶段直接使用已解析的几何。"""
    geometry = json.loads(path.read_text())
    if geometry["units"] != "metres":
        raise ValueError("TCP 变换的 units 必须为 metres")
    validate_transform(camera_from_tcp(geometry))
    return geometry
