"""解析夹爪实测资产。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from umi.core.geometry import camera_from_flange, validate_transform
from umi.infra.paths import GRIPPERS_ROOT

DERIVED_FLANGE_CAMERA_DIR = GRIPPERS_ROOT / 'flange_camera'
DERIVED_RZ180_STATUS = 'DERIVED_RZ180_FROM_MEASURED_HAND_EYE'
DERIVED_RZ180_TRANSFORM = 'T_camera_flange_target = T_camera_flange_source @ Rz(180 deg)'
_FLANGE_LINK_BY_ARM = {'left': 'arm_l_end_link', 'right': 'arm_r_end_link'}
_RZ180 = np.diag([-1.0, -1.0, 1.0, 1.0])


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
    if not isinstance(document, dict) or document.keys() != {'tag_sizes_mm', 'closed_mm', 'open_mm'}:
        raise ValueError('标签间距配置需要 tag_sizes_mm（ID 0/1 黑框边长）与 closed_mm / open_mm（全闭/全开中心距 mm）')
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
    closed, opened = validate_gripper_range_mm(document['closed_mm'], document['open_mm'])
    return dict(tag_sizes_mm=normalized, closed_mm=closed, open_mm=opened)


def read_tag_sizes(path: Path) -> dict:
    return validate_tag_sizes(json.loads(path.read_text(encoding='utf-8')))


def read_flange_camera_geometry(path: Path) -> dict:
    """在资产入口读取并验证相机–法兰实测外参，计算阶段直接使用已解析的几何。"""
    geometry = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(geometry, dict) or geometry.get('units') != 'metres':
        raise ValueError('相机–法兰外参变换的 units 必须为 metres')
    if 'T_camera_flange' not in geometry:
        raise ValueError('相机–法兰外参文件缺少 T_camera_flange')
    if 'arm' in geometry and geometry['arm'] not in ('left', 'right'):
        raise ValueError('相机–法兰外参文件的 arm 必须为 left 或 right')
    validate_transform(camera_from_flange(geometry))
    return geometry


def derive_rz180_flange_camera(
    source_geometry: dict,
    *,
    serial: str,
    source_version: str,
    source_arm: str,
    target_arm: str,
    flange_link: str | None = None,
) -> dict:
    """将实测手眼外参绕法兰自身 Z 轴旋转 180°，派生对侧手臂的 flange_camera 文档。"""
    if source_arm not in _FLANGE_LINK_BY_ARM or target_arm not in _FLANGE_LINK_BY_ARM or source_arm == target_arm:
        raise ValueError(f'跨手派生需要互异的 left/right 手别，收到：{source_arm!r} -> {target_arm!r}')
    T_cf_src = validate_transform(camera_from_flange(source_geometry))
    T_cf_dst = validate_transform(T_cf_src @ _RZ180)
    T_fc_dst = validate_transform(np.linalg.inv(T_cf_dst))
    dst_link = flange_link or _FLANGE_LINK_BY_ARM[target_arm]
    return {
        'status': DERIVED_RZ180_STATUS,
        'units': 'metres',
        'arm': target_arm,
        'flange_link': dst_link,
        'camera_serial': serial,
        'camera_lens': 'front',
        'derived_from': {
            'registry_version': source_version,
            'source_arm': source_arm,
            'transform': DERIVED_RZ180_TRANSFORM,
        },
        'T_flange_camera': {
            'description': (
                f'Pose of front camera optical center in flange ({dst_link}) frame: '
                'p_flange = R @ p_camera + t; T_world_camera = T_world_flange @ T_flange_camera'
            ),
            'R_rows': T_fc_dst[:3, :3].tolist(),
            't_m': T_fc_dst[:3, 3].tolist(),
            'quat_xyzw': Rotation.from_matrix(T_fc_dst[:3, :3]).as_quat().tolist(),
        },
        'T_camera_flange': {
            'description': (
                f'Pose of flange ({dst_link}) in front camera optical center frame: '
                'p_camera = R @ p_flange + t; T_world_flange = T_world_camera @ T_camera_flange'
            ),
            'R_rows': T_cf_dst[:3, :3].tolist(),
            't_m': T_cf_dst[:3, 3].tolist(),
            'quat_xyzw': Rotation.from_matrix(T_cf_dst[:3, :3]).as_quat().tolist(),
        },
    }


def refresh_derived_flange_cameras(
    serial: str,
    source_version: str,
    source_path: Path,
    *,
    directory: Path | None = None,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """当某台相机更新或回滚注册表 flange_camera 时，同步刷新其已有的 Rz(180°) 跨手派生文件。"""
    target_dir = DERIVED_FLANGE_CAMERA_DIR if directory is None else Path(directory)
    if not target_dir.is_dir():
        return [], []
    source_doc = read_flange_camera_geometry(source_path)
    T_cf_src = camera_from_flange(source_doc)
    updated: list[Path] = []
    skipped: list[tuple[Path, str]] = []
    for candidate in sorted(target_dir.glob('*.json')):
        try:
            existing = json.loads(candidate.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(existing, dict) or existing.get('camera_serial') != serial:
            continue
        derived_from = existing.get('derived_from')
        if not isinstance(derived_from, dict) or 'Rz(180' not in str(derived_from.get('transform', '')):
            continue
        source_arm = derived_from.get('source_arm')
        target_arm = existing.get('arm')
        if source_arm not in _FLANGE_LINK_BY_ARM or target_arm not in _FLANGE_LINK_BY_ARM or source_arm == target_arm:
            continue
        if derived_from.get('registry_version') == source_version:
            continue
        if (source_arm == 'left' and T_cf_src[0, 0] <= 0.5) or (source_arm == 'right' and T_cf_src[0, 0] >= -0.5):
            skipped.append((candidate, f'新外参法兰朝向与原手 {source_arm} 不一致，未自动覆盖'))
            continue
        refreshed = derive_rz180_flange_camera(
            source_doc,
            serial=serial,
            source_version=source_version,
            source_arm=source_arm,
            target_arm=target_arm,
            flange_link=existing.get('flange_link'),
        )
        candidate.write_text(json.dumps(refreshed, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        updated.append(candidate)
    return updated, skipped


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
