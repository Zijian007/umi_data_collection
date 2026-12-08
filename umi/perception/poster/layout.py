"""已知海报几何：ID → 米制角点；支持直接读取布局 JSON 或 1:1 矢量海报 PDF。"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from umi.infra import provenance
from umi.infra.paths import ENVIRONMENT_POSTER_LAYOUT as DEFAULT_LAYOUT

_PT_TO_M = 0.0254 / 72.0
_PDF_TARGET_LONG_EDGE_PX = 8850.0
_PDF_MIN_DPI = 100
_PDF_MAX_DPI = 300
_PDF_PAGE_SIZE_RE = re.compile(r'Page size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts')
_PDF_PAGES_RE = re.compile(r'Pages:\s+(\d+)')
_PDF_ROT_RE = re.compile(r'Page rot:\s+(-?\d+)')
_CANONICAL_UNIT_SQUARE = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)


@dataclass(frozen=True)
class TagBoardLayout:
    board_id: str
    dictionary: str
    border_bits: int
    sheet_size_m: tuple[float, float]
    corners_m: dict[int, np.ndarray]
    geometry_status: str
    geometry_hash: str
    asset_hash: str
    source_pdf: dict

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.corners_m))

    @property
    def center_m(self) -> np.ndarray:
        """Return the poster sheet geometric center in layout coordinates."""
        return np.array([self.sheet_size_m[0] * 0.5, self.sheet_size_m[1] * 0.5, 0.0])

    def record(self) -> dict:
        return dict(board_id=self.board_id, dictionary=self.dictionary, border_bits=self.border_bits,
                    geometry_hash=self.geometry_hash, asset_hash=self.asset_hash,
                    geometry_status=self.geometry_status, source_pdf=self.source_pdf)


def _unique_keys(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f'海报布局含重复 JSON 字段：{name}')
        result[name] = value
    return result


def _fit_exact_square(pts_2d: np.ndarray) -> np.ndarray:
    """将检测到的四个二维角点通过二维相似变换正交投影为精确顺时针正方形（TL/TR/BR/BL）。"""
    center = pts_2d.mean(axis=0)
    centered = pts_2d - center
    c_z = _CANONICAL_UNIT_SQUARE[:, 0] + 1j * _CANONICAL_UNIT_SQUARE[:, 1]
    p_z = centered[:, 0] + 1j * centered[:, 1]
    scale_rot = np.vdot(c_z, p_z) / np.vdot(c_z, c_z)
    fitted_z = scale_rot * c_z
    return np.column_stack([fitted_z.real, fitted_z.imag]) + center


def _inspect_pdf_page(pdf_path: Path) -> tuple[float, float, int]:
    """读取单页海报 PDF 的物理尺寸（m）与旋转角。"""
    pdfinfo = shutil.which('pdfinfo')
    if pdfinfo is None:
        raise ValueError('解析海报 PDF 需要系统工具 pdfinfo（poppler-utils）')
    try:
        info = subprocess.check_output([pdfinfo, str(pdf_path)], text=True, stderr=subprocess.PIPE, timeout=30)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError(f'读取海报 PDF 信息失败：{pdf_path}') from error
    pages_match = _PDF_PAGES_RE.search(info)
    if pages_match and int(pages_match.group(1)) != 1:
        raise ValueError(f'海报 PDF 必须为单页文档，当前页数：{pages_match.group(1)}')
    size_match = _PDF_PAGE_SIZE_RE.search(info)
    if size_match is None:
        raise ValueError(f'无法从海报 PDF 读取页面尺寸：{pdf_path}')
    w_pt, h_pt = float(size_match.group(1)), float(size_match.group(2))
    if w_pt <= 0 or h_pt <= 0:
        raise ValueError(f'海报 PDF 页面尺寸无效：{w_pt} x {h_pt} pts')
    rot_match = _PDF_ROT_RE.search(info)
    rot = int(rot_match.group(1)) % 360 if rot_match else 0
    return w_pt * _PT_TO_M, h_pt * _PT_TO_M, rot


@lru_cache(maxsize=16)
def _pdf_to_json_bytes(path_str: str, mtime_ns: int, size: int) -> bytes:
    """从单页 1:1 海报 PDF 提取 ArUco DICT_4X4_100 角点并序列化为规范布局 JSON 字节。"""
    del mtime_ns, size  # 仅作缓存键使用
    import cv2

    pdf_path = Path(path_str)
    pdftoppm = shutil.which('pdftoppm')
    if pdftoppm is None:
        raise ValueError('解析海报 PDF 需要系统工具 pdftoppm（poppler-utils）')
    sheet_w_m, sheet_h_m, rot = _inspect_pdf_page(pdf_path)
    long_in = max(sheet_w_m, sheet_h_m) / 0.0254
    dpi = max(_PDF_MIN_DPI, min(_PDF_MAX_DPI, int(round(_PDF_TARGET_LONG_EDGE_PX / max(long_in, 1.0)))))

    with tempfile.TemporaryDirectory(prefix='umi_poster_pdf_') as temporary:
        prefix = Path(temporary) / 'poster'
        try:
            subprocess.run(
                [pdftoppm, '-png', '-gray', '-r', str(dpi), '-singlefile', str(pdf_path), str(prefix)],
                check=True,
                capture_output=True,
                timeout=60,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise ValueError(f'栅格化海报 PDF 失败：{pdf_path}') from error
        image = cv2.imread(str(prefix.with_suffix('.png')), cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2 or min(image.shape) == 0:
        raise ValueError(f'海报 PDF 渲染结果无效：{pdf_path}')

    height_px, width_px = image.shape
    if rot in (90, 270) or (
        abs((width_px / height_px) - (sheet_h_m / sheet_w_m))
        < abs((width_px / height_px) - (sheet_w_m / sheet_h_m))
    ):
        sheet_w_m, sheet_h_m = sheet_h_m, sheet_w_m

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.markerBorderBits = 1
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners_list, ids, _ = cv2.aruco.ArucoDetector(dictionary, detector_params).detectMarkers(image)
    if ids is None or len(ids) == 0:
        raise ValueError(f'未在海报 PDF 中检测到任何 DICT_4X4_100 标签：{pdf_path}')

    markers_by_id: dict[int, list[list[float]]] = {}
    for corners, raw_id in zip(corners_list, ids.ravel().tolist(), strict=True):
        tag_id = int(raw_id)
        if tag_id in markers_by_id:
            raise ValueError(f'海报 PDF 中存在重复标签 ID：{tag_id}（{pdf_path}）')
        uv = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        xy = np.column_stack([
            (uv[:, 0] + 0.5) / float(width_px) * sheet_w_m,
            (uv[:, 1] + 0.5) / float(height_px) * sheet_h_m,
        ])
        square = _fit_exact_square(xy)
        markers_by_id[tag_id] = [[float(x), float(y), 0.0] for x, y in square]

    pdf_sha = provenance.file_hash(pdf_path)
    document = {
        'kind': 'umi_tag_board',
        'schema_version': 1,
        'board_id': f'{pdf_path.stem}_{pdf_sha[:12]}',
        'dictionary': 'DICT_4X4_100',
        'border_bits': 1,
        'units': 'metres',
        'sheet_size_m': [round(sheet_w_m, 6), round(sheet_h_m, 6)],
        'coordinate_frame': 'sheet_top_left_x_right_y_down_z_into_sheet',
        'corner_order': 'opencv_marker_tl_tr_br_bl',
        'geometry_status': 'pdf_design',
        'source_pdf': {'path': pdf_path.name, 'sha256': pdf_sha},
        'markers': [{'id': tag_id, 'corners_m': markers_by_id[tag_id]} for tag_id in sorted(markers_by_id)],
    }
    return (json.dumps(document, indent=2, sort_keys=True) + '\n').encode('utf-8')


def _resolve_layout_file(path: Path) -> Path:
    """解析海报布局路径：支持直接传 .json / .pdf 文件，或传单个海报文件夹（优先取目录内唯一 .json，其次唯一 .pdf）。"""
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        jsons = sorted(p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() == '.json')
        if len(jsons) == 1:
            return jsons[0]
        if len(jsons) > 1:
            raise ValueError(f'海报目录包含多个 JSON 布局，请显式指定文件：{resolved}')
        pdfs = sorted(p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() == '.pdf')
        if len(pdfs) == 1:
            return pdfs[0]
        if len(pdfs) > 1:
            raise ValueError(f'海报目录包含多个 PDF 文件，请显式指定文件：{resolved}')
        raise ValueError(f'海报目录中未找到 .json 或 .pdf 布局文件：{resolved}')
    return resolved


def _canonical_json_bytes(path: Path) -> bytes:
    resolved = _resolve_layout_file(path)
    if resolved.suffix.lower() == '.pdf':
        stat = resolved.stat()
        return _pdf_to_json_bytes(str(resolved), stat.st_mtime_ns, stat.st_size)
    return resolved.read_bytes()


def _load_json_bytes(raw: bytes) -> TagBoardLayout:
    doc = json.loads(raw, object_pairs_hook=_unique_keys)
    if not isinstance(doc, dict) or doc.get('kind') != 'umi_tag_board' or type(doc.get('schema_version')) is not int or doc['schema_version'] != 1:
        raise ValueError('不支持的海报布局格式')
    required = {'kind', 'schema_version', 'board_id', 'dictionary', 'border_bits', 'units',
                'sheet_size_m', 'coordinate_frame', 'corner_order', 'geometry_status', 'source_pdf', 'markers'}
    if set(doc) != required:
        raise ValueError('海报布局字段缺失或包含未知字段')
    if doc['dictionary'] != 'DICT_4X4_100' or doc['units'] != 'metres':
        raise ValueError('海报布局需要 DICT_4X4_100 和 metres 单位')
    if not isinstance(doc['board_id'], str) or not doc['board_id'].strip():
        raise ValueError('海报 board_id 必须非空')
    if type(doc['border_bits']) is not int or doc['border_bits'] < 1:
        raise ValueError('海报黑边格数必须为正整数')
    if doc['coordinate_frame'] != 'sheet_top_left_x_right_y_down_z_into_sheet' or doc['corner_order'] != 'opencv_marker_tl_tr_br_bl':
        raise ValueError('海报坐标轴或角点顺序不支持')
    if doc['geometry_status'] not in ('pdf_design', 'physically_measured'):
        raise ValueError('海报尺寸来源必须明确为 PDF 设计或实测')
    sheet = np.asarray(doc['sheet_size_m'], float)
    if sheet.shape != (2,) or not np.isfinite(sheet).all() or np.any(sheet <= 0):
        raise ValueError('海报纸张尺寸必须为两个有限正数')
    source = doc['source_pdf']
    if (not isinstance(source, dict) or set(source) != {'path', 'sha256'}
            or not isinstance(source['path'], str) or not source['path']
            or not isinstance(source['sha256'], str) or len(source['sha256']) != 64
            or any(c not in '0123456789abcdef' for c in source['sha256'])):
        raise ValueError('海报需要 PDF 来源路径和 SHA256')
    corners = _read_corners(doc['markers'], sheet)
    geometry = {key: doc[key] for key in (
        'dictionary', 'border_bits', 'units', 'sheet_size_m', 'coordinate_frame', 'corner_order')}
    geometry['markers'] = [{'id': tag_id, 'corners_m': corners[tag_id].tolist()} for tag_id in sorted(corners)]
    return TagBoardLayout(
        board_id=doc['board_id'], dictionary=doc['dictionary'], border_bits=doc['border_bits'],
        sheet_size_m=tuple(sheet), corners_m=corners, geometry_status=doc['geometry_status'],
        geometry_hash=provenance.canonical_hash(geometry), asset_hash=hashlib.sha256(raw).hexdigest(),
        source_pdf=source,
    )


def load(path: Path = DEFAULT_LAYOUT) -> TagBoardLayout:
    """读取显式角点（支持 .json 或 1:1 海报 .pdf），验证平面正方形及检测器角点约定。"""
    return _load_json_bytes(_canonical_json_bytes(path))


def freeze(source: Path, target: Path) -> TagBoardLayout:
    """将海报布局冻结为运行/地图目录下的规范 JSON 文件并返回已校验的布局对象。"""
    resolved = _resolve_layout_file(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if resolved.suffix.lower() == '.pdf':
        target.write_bytes(_canonical_json_bytes(resolved))
    else:
        shutil.copyfile(resolved, target)
    return load(target)


def _read_corners(markers, sheet: np.ndarray) -> dict[int, np.ndarray]:
    if not isinstance(markers, list) or not markers:
        raise ValueError('海报布局没有标签角点')
    corners = {}
    for marker in markers:
        if not isinstance(marker, dict) or set(marker) != {'id', 'corners_m'}:
            raise ValueError('海报标签需要 id 和 corners_m')
        tag_id = marker['id']
        if type(tag_id) is not int or not 0 <= tag_id < 100 or tag_id in corners:
            raise ValueError('海报 ID 必须是唯一的 0–99 整数')
        points = np.asarray(marker['corners_m'], float)
        if points.shape != (4, 3) or not np.isfinite(points).all():
            raise ValueError(f'海报 ID {tag_id} 角点必须为有限的 4×3 数组')
        if (not np.allclose(points[:, 2], 0, rtol=0, atol=1e-10)
                or np.any(points[:, :2] < 0) or np.any(points[:, :2] > sheet)):
            raise ValueError(f'海报 ID {tag_id} 必须位于纸张平面内')
        edges = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(edges, axis=1)
        if (np.min(lengths) <= 1e-6 or not np.allclose(lengths, lengths[0], rtol=1e-6, atol=1e-10)
                or abs(float(edges[0] @ edges[1])) > lengths[0]**2 * 1e-6
                or not np.allclose(edges[0], -edges[2], rtol=1e-6, atol=1e-10)
                or not np.allclose(edges[1], -edges[3], rtol=1e-6, atol=1e-10)
                or np.cross(edges[0], edges[1])[2] <= 0):
            raise ValueError(f'海报 ID {tag_id} 角点须按检测器顺序构成正方形')
        points.setflags(write=False)
        corners[tag_id] = points
    return corners
