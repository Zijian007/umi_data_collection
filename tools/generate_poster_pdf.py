#!/usr/bin/env python3
"""生成 1:1 矢量 ArUco 环境海报目录（内含同名的 .pdf 与 .json，DICT_4X4_100，1 格黑边）。

排版与原版 UMI 标准海报保持一致：
- 顶部居中标题与规格参数行
- 精确 1:1 矢量 ArUco 码图（单整黑框 + 内部白格，无缝抗锯齿）+ 居中浅灰 ID 注释
- 左下角水平 100 mm 打印校尺 + 右下角右侧竖直 100 mm 打印校尺
- 右下角 100% 实际尺寸打印与平整亚光张贴提示
- 若环境安装了 reportlab 自动使用 ReportLab 渲染；否则使用内置零依赖精确矢量 PDF 1.4 引擎，输出视觉与尺寸一致。

用法示例：
  # 生成内置的全部多规格海报文件夹到 hardware/environment_poster/<规格名>/
  .deps/env/bin/python tools/generate_poster_pdf.py --presets

  # 生成自定义规格海报文件夹（同时输出 .pdf 与 .json）
  .deps/env/bin/python tools/generate_poster_pdf.py \
      --width-mm 1200 --height-mm 1800 --cols 7 --rows 10 --tag-mm 120 --pitch-mm 155
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PT_PER_MM = 72.0 / 25.4
DICT_NAME = 'DICT_4X4_100'
DICT_MAX_ID = 99
DEFAULT_START_ID = 12  # 避开夹爪指尖(0-1)、基座(2-3)等预留 ID

# Standard PDF Type1 Helvetica / Helvetica-Bold glyph advance widths (in 1/1000 em) for exact centering/right-align.
_HELVETICA_WIDTHS: dict[str, int] = {
    ' ': 278, '!': 278, '"': 355, '#': 556, '$': 556, '%': 889, '&': 667, "'": 191,
    '(': 333, ')': 333, '*': 389, '+': 584, ',': 278, '-': 333, '.': 278, '/': 278,
    '0': 556, '1': 556, '2': 556, '3': 556, '4': 556, '5': 556, '6': 556, '7': 556,
    '8': 556, '9': 556, ':': 278, ';': 278, '<': 584, '=': 584, '>': 584, '?': 556,
    '@': 1015, 'A': 667, 'B': 667, 'C': 722, 'D': 722, 'E': 667, 'F': 611, 'G': 778,
    'H': 722, 'I': 278, 'J': 500, 'K': 667, 'L': 556, 'M': 833, 'N': 722, 'O': 778,
    'P': 667, 'Q': 778, 'R': 722, 'S': 667, 'T': 611, 'U': 722, 'V': 667, 'W': 944,
    'X': 667, 'Y': 667, 'Z': 611, '[': 278, '\\': 278, ']': 278, '^': 469, '_': 556,
    '`': 333, 'a': 556, 'b': 556, 'c': 500, 'd': 556, 'e': 556, 'f': 278, 'g': 556,
    'h': 556, 'i': 222, 'j': 222, 'k': 500, 'l': 222, 'm': 833, 'n': 556, 'o': 556,
    'p': 556, 'q': 556, 'r': 333, 's': 500, 't': 278, 'u': 556, 'v': 500, 'w': 722,
    'x': 500, 'y': 500, 'z': 500, '{': 334, '|': 260, '}': 334, '~': 584,
}
_HELVETICA_BOLD_WIDTHS: dict[str, int] = {
    ' ': 278, '!': 333, '"': 474, '#': 556, '$': 556, '%': 889, '&': 722, "'": 238,
    '(': 333, ')': 333, '*': 389, '+': 584, ',': 278, '-': 333, '.': 278, '/': 278,
    '0': 556, '1': 556, '2': 556, '3': 556, '4': 556, '5': 556, '6': 556, '7': 556,
    '8': 556, '9': 556, ':': 333, ';': 333, '<': 584, '=': 584, '>': 584, '?': 611,
    '@': 975, 'A': 722, 'B': 722, 'C': 722, 'D': 722, 'E': 667, 'F': 611, 'G': 778,
    'H': 722, 'I': 278, 'J': 556, 'K': 722, 'L': 611, 'M': 833, 'N': 722, 'O': 778,
    'P': 667, 'Q': 778, 'R': 722, 'S': 667, 'T': 611, 'U': 722, 'V': 667, 'W': 944,
    'X': 667, 'Y': 667, 'Z': 611, '[': 333, '\\': 278, ']': 333, '^': 584, '_': 556,
    '`': 333, 'a': 556, 'b': 611, 'c': 556, 'd': 611, 'e': 556, 'f': 333, 'g': 611,
    'h': 611, 'i': 278, 'j': 278, 'k': 556, 'l': 278, 'm': 889, 'n': 611, 'o': 611,
    'p': 611, 'q': 611, 'r': 389, 's': 556, 't': 333, 'u': 611, 'v': 556, 'w': 778,
    'x': 556, 'y': 556, 'z': 500, '{': 389, '|': 280, '}': 389, '~': 584,
}


def _text_width_pt(text: str, size_pt: float, *, bold: bool = False) -> float:
    table = _HELVETICA_BOLD_WIDTHS if bold else _HELVETICA_WIDTHS
    return sum(table.get(ch, 556) for ch in text) * size_pt / 1000.0


@dataclass(frozen=True)
class PosterSpec:
    width_mm: float
    height_mm: float
    cols: int
    rows: int
    tag_mm: float
    pitch_mm: float
    start_id: int = DEFAULT_START_ID
    suffix: str = ''
    description: str = ''

    @property
    def count(self) -> int:
        return self.cols * self.rows

    @property
    def end_id(self) -> int:
        return self.start_id + self.count - 1

    @property
    def gap_mm(self) -> float:
        return self.pitch_mm - self.tag_mm

    @property
    def margin_x_mm(self) -> float:
        span_x = (self.cols - 1) * self.pitch_mm + self.tag_mm
        return (self.width_mm - span_x) * 0.5

    @property
    def margin_y_mm(self) -> float:
        span_y = (self.rows - 1) * self.pitch_mm + self.tag_mm
        return (self.height_mm - span_y) * 0.5

    @property
    def stem(self) -> str:
        w = int(round(self.width_mm))
        h = int(round(self.height_mm))
        t = int(round(self.tag_mm))
        base = f'poster_{w}x{h}mm_{self.cols}x{self.rows}_tag{t}mm'
        return f'{base}_{self.suffix}' if self.suffix else base

    @property
    def filename(self) -> str:
        return f'{self.stem}.pdf'

    def validate(self) -> None:
        if self.width_mm <= 0 or self.height_mm <= 0:
            raise ValueError('纸张宽高必须为正数')
        if self.cols < 1 or self.rows < 1:
            raise ValueError('行列数必须 >= 1')
        if self.tag_mm <= 0 or self.pitch_mm <= self.tag_mm:
            raise ValueError('中心间距 pitch_mm 必须严格大于标签边长 tag_mm')
        if self.start_id < 0 or self.end_id > DICT_MAX_ID:
            raise ValueError(
                f'标签 ID 范围 [{self.start_id}, {self.end_id}] 超出 {DICT_NAME} 上限 (0..{DICT_MAX_ID})'
            )
        if self.margin_x_mm < self.tag_mm / 6.0 or self.margin_y_mm < self.tag_mm / 6.0:
            raise ValueError(
                f'边距过小（margin_x={self.margin_x_mm:.1f}mm, margin_y={self.margin_y_mm:.1f}mm），'
                f'至少需留 1 格白边（{self.tag_mm / 6.0:.1f}mm）'
            )
        if self.gap_mm < self.tag_mm / 6.0:
            raise ValueError(
                f'标签间距过小（gap={self.gap_mm:.1f}mm），至少需留 1 格白边（{self.tag_mm / 6.0:.1f}mm）'
            )


# 常用规格预设（不包含已有的 1000x1500 默认标准板，避免覆盖历史资产哈希）
PRESET_SPECS: tuple[PosterSpec, ...] = (
    PosterSpec(600, 900, 6, 9, 70, 90, description='紧凑桌面 / 小工位'),
    PosterSpec(800, 1200, 6, 9, 100, 125, description='中型台面 / 展架'),
    PosterSpec(1500, 1000, 11, 7, 100, 130, description='宽幅墙面 / 横屏工位'),
    PosterSpec(1500, 2000, 7, 10, 150, 190, description='大型货架 / 远距墙面'),
    PosterSpec(2000, 1200, 11, 7, 130, 165, description='超宽长桌背景墙'),
)


def _pdf_escape(text: str) -> str:
    return text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')


def _fmt(value: float) -> str:
    text = f'{value:.4f}'.rstrip('0').rstrip('.')
    return text if text and text != '-0' else '0'


def expected_corners_m(spec: PosterSpec) -> dict[int, np.ndarray]:
    """返回理论米制角点（纸张左上角为原点，X 向右、Y 向下，角点顺序 TL/TR/BR/BL）。"""
    spec.validate()
    corners: dict[int, np.ndarray] = {}
    mx, my = spec.margin_x_mm / 1000.0, spec.margin_y_mm / 1000.0
    pitch, size = spec.pitch_mm / 1000.0, spec.tag_mm / 1000.0
    tag_id = spec.start_id
    for r in range(spec.rows):
        y0 = round(my + r * pitch, 6)
        y1 = round(y0 + size, 6)
        for c in range(spec.cols):
            x0 = round(mx + c * pitch, 6)
            x1 = round(x0 + size, 6)
            corners[tag_id] = np.array(
                [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]],
                dtype=np.float64,
            )
            tag_id += 1
    return corners


def build_poster_json_bytes(spec: PosterSpec, pdf_name: str, pdf_bytes: bytes) -> bytes:
    """构建与矢量 PDF 精确对应的规范布局 JSON 字节。"""
    corners = expected_corners_m(spec)
    document = {
        'kind': 'umi_tag_board',
        'schema_version': 1,
        'board_id': f'umi_{spec.stem}',
        'dictionary': DICT_NAME,
        'border_bits': 1,
        'units': 'metres',
        'sheet_size_m': [round(spec.width_mm / 1000.0, 6), round(spec.height_mm / 1000.0, 6)],
        'coordinate_frame': 'sheet_top_left_x_right_y_down_z_into_sheet',
        'corner_order': 'opencv_marker_tl_tr_br_bl',
        'geometry_status': 'pdf_design',
        'source_pdf': {
            'path': pdf_name,
            'sha256': hashlib.sha256(pdf_bytes).hexdigest(),
        },
        'markers': [
            {'id': tag_id, 'corners_m': corners[tag_id].tolist()}
            for tag_id in sorted(corners)
        ],
    }
    return (json.dumps(document, indent=2) + '\n').encode('utf-8')


def _layout_metrics(spec: PosterSpec) -> dict:
    """计算与原版 1000x1500 海报风格一致的标题、ID、横纵 100 mm 校尺及打印说明几何参数（单位 pt）。"""
    w_pt = spec.width_mm * PT_PER_MM
    h_pt = spec.height_mm * PT_PER_MM
    tag_pt = spec.tag_mm * PT_PER_MM
    cell_pt = tag_pt / 6.0
    pitch_pt = spec.pitch_mm * PT_PER_MM
    mx_pt = spec.margin_x_mm * PT_PER_MM
    my_pt = spec.margin_y_mm * PT_PER_MM
    gap_pt = spec.gap_mm * PT_PER_MM

    # 文本与校尺尺寸参考原版 1000x1500（title=18pt, sub=11pt, id=8pt, footer=10pt/8.5pt, ruler=100mm）
    scale = min(1.3, max(0.75, min(spec.width_mm, spec.height_mm) / 1000.0))
    title_size = round(min(18.0 * scale, max(10.0, (spec.margin_y_mm - spec.tag_mm / 6.0) * PT_PER_MM * 0.24)), 2)
    sub_size = round(title_size * (11.0 / 18.0), 2)
    id_size = round(max(6.5, min(9.5, gap_pt * 0.14)), 2)
    footer_bold_size = round(max(7.5, min(11.0, 10.0 * scale)), 2)
    footer_sub_size = round(footer_bold_size * 0.85, 2)
    ruler_text_size = round(max(7.0, min(9.5, 8.5 * scale)), 2)

    # 校尺统一使用 100 mm（清晰、与标准直尺对齐；极小纸张不足时退回 50 mm）
    ruler_mm = 100.0 if min(spec.width_mm - 2 * spec.margin_x_mm, spec.height_mm - 2 * spec.margin_y_mm) >= 120.0 else 50.0
    ruler_pt = ruler_mm * PT_PER_MM
    ruler_label = f'{ruler_mm:g} mm - check print scale'

    # 顶部标题坐标（居中置于顶部留白前半区，远离首行标签 1 格白边）
    top_band_pt = max(title_size * 2.5, my_pt - cell_pt * 0.6)
    y_title = h_pt - top_band_pt * 0.36
    y_sub = y_title - title_size * 1.35

    # 底部校尺与打印说明坐标（置于底部留白后半区，远离末行标签 1 格白边及 ID 注释）
    y_footer_top = min(my_pt * 0.44, my_pt - cell_pt * 0.75)
    y_footer_top = max(footer_bold_size * 2.2, y_footer_top)
    y_footer_bot = y_footer_top - footer_bold_size * 1.35
    y_h_ruler = y_footer_top + footer_bold_size * 0.15
    y_h_ruler_label = y_h_ruler - ruler_text_size * 1.55

    # 右侧竖直校尺位于右侧边距中后段（远离最右列标签 1 格白边）
    right_outer_start = w_pt - mx_pt + cell_pt * 0.65
    x_v_ruler = min(w_pt - 18.0 * PT_PER_MM * 0.6, max(right_outer_start + 4.0 * PT_PER_MM, w_pt - mx_pt * 0.48))
    # 若右侧留白较窄，保证校尺与竖排文字不越出纸张右边界
    x_v_ruler = min(x_v_ruler, w_pt - ruler_text_size * 2.2)
    y_v_ruler_bot = my_pt
    y_v_ruler_top = my_pt + ruler_pt

    return dict(
        w_pt=w_pt, h_pt=h_pt, tag_pt=tag_pt, cell_pt=cell_pt,
        pitch_pt=pitch_pt, mx_pt=mx_pt, my_pt=my_pt, gap_pt=gap_pt,
        title_size=title_size, sub_size=sub_size, id_size=id_size,
        footer_bold_size=footer_bold_size, footer_sub_size=footer_sub_size,
        ruler_text_size=ruler_text_size, ruler_mm=ruler_mm, ruler_pt=ruler_pt,
        ruler_label=ruler_label, tick_pt=3.0 * PT_PER_MM,
        y_title=y_title, y_sub=y_sub,
        y_footer_top=y_footer_top, y_footer_bot=y_footer_bot,
        y_h_ruler=y_h_ruler, y_h_ruler_label=y_h_ruler_label,
        x_v_ruler=x_v_ruler, y_v_ruler_bot=y_v_ruler_bot, y_v_ruler_top=y_v_ruler_top,
        title=(
            f'UMI SHARED REFERENCE ({spec.suffix.upper()}) - ARUCO {DICT_NAME}'
            if spec.suffix
            else f'UMI SHARED REFERENCE - ARUCO {DICT_NAME}'
        ),
        subtitle=(
            f'{spec.width_mm:g} x {spec.height_mm:g} mm sheet | {spec.tag_mm:g} mm tags | '
            f'{spec.cols} x {spec.rows} / {spec.count} unique IDs: {spec.start_id}-{spec.end_id} | '
            f'{spec.pitch_mm:g} mm pitch / {spec.gap_mm:g} mm gap'
        ),
        footer_top='PRINT AT 100% / ACTUAL SIZE - NO FIT TO PAGE',
        footer_bot=(
            f'Board IDs {spec.start_id}-{spec.end_id}: marker_size = {spec.tag_mm / 1000.0:.3f} m | '
            f'Preserve original gripper ID sizes | Mount flat, matte surface'
        ),
        title_meta=f'UMI ArUco {DICT_NAME} | {spec.width_mm:g} x {spec.height_mm:g} mm | {spec.tag_mm:g} mm tags',
        subject_meta=(
            f'{spec.count} unique tags, IDs {spec.start_id}-{spec.end_id}; '
            f'black outer square side {spec.tag_mm:g} mm'
        ),
    )


def _build_with_reportlab(spec: PosterSpec, m: dict) -> bytes:
    """使用 ReportLab 生成与原版同源的矢量 PDF。"""
    from reportlab.pdfgen import canvas as rl_canvas

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    buffer = io.BytesIO()
    c = rl_canvas.Canvas(buffer, pagesize=(m['w_pt'], m['h_pt']))
    c.setTitle(m['title_meta'])
    c.setSubject(m['subject_meta'])
    c.setAuthor('UMI Data Collection')
    c.setCreator('tools/generate_poster_pdf.py')

    # 纯白背景
    c.setFillColorGray(1.0)
    c.rect(0, 0, m['w_pt'], m['h_pt'], stroke=0, fill=1)

    # 顶部居中标题
    c.setFillColorGray(0.1)
    c.setFont('Helvetica-Bold', m['title_size'])
    c.drawCentredString(m['w_pt'] * 0.5, m['y_title'], m['title'])
    c.setFillColorGray(0.25)
    c.setFont('Helvetica', m['sub_size'])
    c.drawCentredString(m['w_pt'] * 0.5, m['y_sub'], m['subtitle'])

    # 矢量 ArUco 网格 + 居中 ID
    tag_id = spec.start_id
    for r in range(spec.rows):
        y_top = m['h_pt'] - (m['my_pt'] + r * m['pitch_pt'])
        y_bot = y_top - m['tag_pt']
        for col in range(spec.cols):
            x_left = m['mx_pt'] + col * m['pitch_pt']
            c.setFillColorGray(0.0)
            c.rect(x_left, y_bot, m['tag_pt'], m['tag_pt'], stroke=0, fill=1)
            grid = cv2.aruco.generateImageMarker(dictionary, tag_id, 6)
            c.setFillColorGray(1.0)
            for gr in range(1, 5):
                gc = 1
                while gc < 5:
                    if grid[gr, gc] > 0:
                        run_start = gc
                        while gc < 5 and grid[gr, gc] > 0:
                            gc += 1
                        c.rect(
                            x_left + run_start * m['cell_pt'],
                            y_top - (gr + 1) * m['cell_pt'],
                            (gc - run_start) * m['cell_pt'],
                            m['cell_pt'],
                            stroke=0,
                            fill=1,
                        )
                    else:
                        gc += 1
            y_label = y_bot - m['gap_pt'] * 0.45
            if y_label > m['y_footer_top'] + m['footer_bold_size']:
                c.setFillColorGray(0.45)
                c.setFont('Helvetica', m['id_size'])
                c.drawCentredString(x_left + m['tag_pt'] * 0.5, y_label, f'ID {tag_id}')
            tag_id += 1

    # 左下角水平 100 mm 校尺
    c.setStrokeColorGray(0.1)
    c.setLineWidth(1.2)
    x0, x1, yh, tick = m['mx_pt'], m['mx_pt'] + m['ruler_pt'], m['y_h_ruler'], m['tick_pt']
    c.line(x0, yh, x1, yh)
    c.line(x0, yh - tick, x0, yh + tick)
    c.line(x1, yh - tick, x1, yh + tick)
    c.setFillColorGray(0.2)
    c.setFont('Helvetica', m['ruler_text_size'])
    c.drawCentredString((x0 + x1) * 0.5, m['y_h_ruler_label'], m['ruler_label'])

    # 右下角右侧竖直 100 mm 校尺
    xv, y0, y1 = m['x_v_ruler'], m['y_v_ruler_bot'], m['y_v_ruler_top']
    c.line(xv, y0, xv, y1)
    c.line(xv - tick, y0, xv + tick, y0)
    c.line(xv - tick, y1, xv + tick, y1)
    c.saveState()
    c.translate(xv + m['ruler_text_size'] * 1.45, (y0 + y1) * 0.5)
    c.rotate(90)
    c.setFillColorGray(0.2)
    c.setFont('Helvetica', m['ruler_text_size'])
    c.drawCentredString(0.0, 0.0, m['ruler_label'])
    c.restoreState()

    # 右下角打印提示
    x_right = m['w_pt'] - m['mx_pt']
    c.setFillColorGray(0.1)
    c.setFont('Helvetica-Bold', m['footer_bold_size'])
    c.drawRightString(x_right, m['y_footer_top'], m['footer_top'])
    c.setFillColorGray(0.25)
    c.setFont('Helvetica', m['footer_sub_size'])
    c.drawRightString(x_right, m['y_footer_bot'], m['footer_bot'])

    c.showPage()
    c.save()
    return buffer.getvalue()


def _build_with_native_pdf(spec: PosterSpec, m: dict) -> bytes:
    """内置零依赖精确矢量 PDF 1.4 渲染器（视觉、尺寸与 ReportLab 输出一致）。"""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    ops: list[str] = []

    def draw_centered(x_center: float, y: float, text: str, size: float, *, bold: bool = False, gray: float = 0.2):
        w = _text_width_pt(text, size, bold=bold)
        font = '/F2' if bold else '/F1'
        ops.append(f'{_fmt(gray)} g BT {font} {_fmt(size)} Tf {_fmt(x_center - w * 0.5)} {_fmt(y)} Td ({_pdf_escape(text)}) Tj ET')

    def draw_right(x_right: float, y: float, text: str, size: float, *, bold: bool = False, gray: float = 0.2):
        w = _text_width_pt(text, size, bold=bold)
        font = '/F2' if bold else '/F1'
        ops.append(f'{_fmt(gray)} g BT {font} {_fmt(size)} Tf {_fmt(x_right - w)} {_fmt(y)} Td ({_pdf_escape(text)}) Tj ET')

    def draw_vertical_centered(x: float, y_center: float, text: str, size: float, *, gray: float = 0.2):
        w = _text_width_pt(text, size, bold=False)
        # 逆时针旋转 90°：矩阵 [0, 1, -1, 0, x, y_center - w/2]
        ops.append(
            f'{_fmt(gray)} g BT /F1 {_fmt(size)} Tf 0 1 -1 0 {_fmt(x)} {_fmt(y_center - w * 0.5)} Tm '
            f'({_pdf_escape(text)}) Tj ET'
        )

    # 纯白底色
    ops.append(f'1 g 0 0 {_fmt(m["w_pt"])} {_fmt(m["h_pt"])} re f')

    # 顶部居中标题
    draw_centered(m['w_pt'] * 0.5, m['y_title'], m['title'], m['title_size'], bold=True, gray=0.1)
    draw_centered(m['w_pt'] * 0.5, m['y_sub'], m['subtitle'], m['sub_size'], bold=False, gray=0.25)

    # 逐枚绘制矢量 ArUco 标签（先填完整黑框，再挖内部白色比特格）+ 居中 ID 注释
    tag_id = spec.start_id
    for r in range(spec.rows):
        y_top_pt = m['h_pt'] - (m['my_pt'] + r * m['pitch_pt'])
        y_bot_pt = y_top_pt - m['tag_pt']
        for col in range(spec.cols):
            x_left_pt = m['mx_pt'] + col * m['pitch_pt']
            ops.append(f'0 g {_fmt(x_left_pt)} {_fmt(y_bot_pt)} {_fmt(m["tag_pt"])} {_fmt(m["tag_pt"])} re f')
            grid = cv2.aruco.generateImageMarker(dictionary, tag_id, 6)
            white_rects: list[str] = []
            for gr in range(1, 5):
                gc = 1
                while gc < 5:
                    if grid[gr, gc] > 0:
                        run_start = gc
                        while gc < 5 and grid[gr, gc] > 0:
                            gc += 1
                        rx = x_left_pt + run_start * m['cell_pt']
                        ry = y_top_pt - (gr + 1) * m['cell_pt']
                        white_rects.append(
                            f'{_fmt(rx)} {_fmt(ry)} {_fmt((gc - run_start) * m["cell_pt"])} {_fmt(m["cell_pt"])} re'
                        )
                    else:
                        gc += 1
            if white_rects:
                ops.append('1 g ' + ' '.join(white_rects) + ' f')
            y_label = y_bot_pt - m['gap_pt'] * 0.45
            if y_label > m['y_footer_top'] + m['footer_bold_size']:
                draw_centered(x_left_pt + m['tag_pt'] * 0.5, y_label, f'ID {tag_id}', m['id_size'], gray=0.45)
            tag_id += 1

    # 左下角水平 100 mm 校尺
    x0, x1, yh, tick = m['mx_pt'], m['mx_pt'] + m['ruler_pt'], m['y_h_ruler'], m['tick_pt']
    ops.append(
        f'0.1 G 1.2 w {_fmt(x0)} {_fmt(yh)} m {_fmt(x1)} {_fmt(yh)} l '
        f'{_fmt(x0)} {_fmt(yh - tick)} m {_fmt(x0)} {_fmt(yh + tick)} l '
        f'{_fmt(x1)} {_fmt(yh - tick)} m {_fmt(x1)} {_fmt(yh + tick)} l S'
    )
    draw_centered((x0 + x1) * 0.5, m['y_h_ruler_label'], m['ruler_label'], m['ruler_text_size'], gray=0.2)

    # 右下角右侧竖直 100 mm 校尺
    xv, y0, y1 = m['x_v_ruler'], m['y_v_ruler_bot'], m['y_v_ruler_top']
    ops.append(
        f'0.1 G 1.2 w {_fmt(xv)} {_fmt(y0)} m {_fmt(xv)} {_fmt(y1)} l '
        f'{_fmt(xv - tick)} {_fmt(y0)} m {_fmt(xv + tick)} {_fmt(y0)} l '
        f'{_fmt(xv - tick)} {_fmt(y1)} m {_fmt(xv + tick)} {_fmt(y1)} l S'
    )
    draw_vertical_centered(xv + m['ruler_text_size'] * 1.45, (y0 + y1) * 0.5, m['ruler_label'], m['ruler_text_size'], gray=0.2)

    # 右下角打印提示
    x_right = m['w_pt'] - m['mx_pt']
    draw_right(x_right, m['y_footer_top'], m['footer_top'], m['footer_bold_size'], bold=True, gray=0.1)
    draw_right(x_right, m['y_footer_bot'], m['footer_bot'], m['footer_sub_size'], bold=False, gray=0.25)

    stream_bytes = ('\n'.join(ops) + '\n').encode('ascii')
    compressed = zlib.compress(stream_bytes, level=9)

    objects: list[bytes] = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        (
            f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_fmt(m["w_pt"])} {_fmt(m["h_pt"])}] '
            f'/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>'
        ).encode('ascii'),
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>',
        (
            f'<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n'.encode('ascii')
            + compressed
            + b'\nendstream'
        ),
        (
            f'<< /Title ({_pdf_escape(m["title_meta"])}) /Subject ({_pdf_escape(m["subject_meta"])}) '
            f'/Creator (tools/generate_poster_pdf.py) /Producer (UMI Poster Generator) >>'
        ).encode('ascii'),
    ]

    buf = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f'{idx} 0 obj\n'.encode('ascii'))
        buf.extend(obj)
        buf.extend(b'\nendobj\n')
    xref_pos = len(buf)
    buf.extend(f'xref\n0 {len(objects) + 1}\n'.encode('ascii'))
    buf.extend(b'0000000000 65535 f \n')
    for off in offsets[1:]:
        buf.extend(f'{off:010d} 00000 n \n'.encode('ascii'))
    buf.extend(
        (
            f'trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 7 0 R >>\n'
            f'startxref\n{xref_pos}\n%%EOF\n'
        ).encode('ascii')
    )
    return bytes(buf)


def build_poster_pdf_bytes(spec: PosterSpec) -> tuple[bytes, str]:
    """生成精确 1:1 矢量 PDF 字节流，优先使用 ReportLab，未安装时自动回退至内置矢量 PDF 引擎。"""
    spec.validate()
    metrics = _layout_metrics(spec)
    try:
        import reportlab  # noqa: F401
    except ImportError:
        return _build_with_native_pdf(spec, metrics), 'native_pdf'
    return _build_with_reportlab(spec, metrics), 'reportlab'


def generate_and_verify(spec: PosterSpec, poster_dir: Path) -> dict:
    """在 poster_dir 下写出同名 .pdf 与 .json，并用原生 poster.layout.load() 双重校验。"""
    from umi.perception.poster import layout as poster_layout

    poster_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = poster_dir / f'{spec.stem}.pdf'
    json_path = poster_dir / f'{spec.stem}.json'

    pdf_bytes, engine = build_poster_pdf_bytes(spec)
    json_bytes = build_poster_json_bytes(spec, pdf_path.name, pdf_bytes)
    pdf_path.write_bytes(pdf_bytes)
    json_path.write_bytes(json_bytes)

    from_json = poster_layout.load(json_path)
    from_dir = poster_layout.load(poster_dir)
    if from_dir.asset_hash != from_json.asset_hash:
        raise RuntimeError(f'目录解析与 JSON 布局不一致：{poster_dir}')

    from_pdf = poster_layout.load(pdf_path)
    if set(from_pdf.corners_m) != set(from_json.corners_m):
        missing = sorted(set(from_json.corners_m) - set(from_pdf.corners_m))
        extra = sorted(set(from_pdf.corners_m) - set(from_json.corners_m))
        raise RuntimeError(f'PDF 解析标签不匹配：{pdf_path}（missing={missing}, extra={extra}）')
    errors_mm = [
        float(np.linalg.norm(from_pdf.corners_m[tid] - from_json.corners_m[tid], axis=1).max() * 1000.0)
        for tid in sorted(from_json.corners_m)
    ]
    max_err_mm = max(errors_mm)
    median_err_mm = float(np.median(errors_mm))
    if max_err_mm > 0.5:
        raise RuntimeError(f'PDF 角点提取最大误差超限：{max_err_mm:.3f} mm（{pdf_path}）')
    return {
        'dir': str(poster_dir),
        'engine': engine,
        'pdf': pdf_path.name,
        'json': json_path.name,
        'tags': len(from_json.corners_m),
        'sheet_size_m': from_json.sheet_size_m,
        'median_err_mm': median_err_mm,
        'max_err_mm': max_err_mm,
        'pdf_bytes': len(pdf_bytes),
        'json_bytes': len(json_bytes),
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    parser = argparse.ArgumentParser(description='生成 1:1 矢量 ArUco 环境海报目录（含 .pdf 与 .json）')
    parser.add_argument('--presets', action='store_true', help='生成全部内置多规格海报目录')
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=repo_root / 'hardware/environment_poster',
        help='输出根目录（默认 hardware/environment_poster，每个规格建立独立子目录）',
    )
    parser.add_argument('--width-mm', type=float, help='纸张宽（mm）')
    parser.add_argument('--height-mm', type=float, help='纸张高（mm）')
    parser.add_argument('--cols', type=int, help='列数')
    parser.add_argument('--rows', type=int, help='行数')
    parser.add_argument('--tag-mm', type=float, help='单标签黑框边长（mm）')
    parser.add_argument('--pitch-mm', type=float, help='相邻标签中心距（mm）')
    parser.add_argument('--start-id', type=int, default=DEFAULT_START_ID, help='起始标签 ID（默认 12）')
    parser.add_argument('--suffix', type=str, default='', help='可选规格后缀（如 left / right，写入文件名、board_id 与标题）')
    parser.add_argument('--poster-dir', type=Path, help='自定义规格输出海报文件夹（默认 <out-dir>/<规格名>）')
    args = parser.parse_args(argv)

    if args.presets:
        for spec in PRESET_SPECS:
            target_dir = args.out_dir / spec.stem
            report = generate_and_verify(spec, target_dir)
            print(
                f"[OK][{report['engine']}] {target_dir.name}/ ({report['pdf']} + {report['json']}) | "
                f"{report['tags']} tags | pdf={report['pdf_bytes']}B json={report['json_bytes']}B | "
                f"err median={report['median_err_mm']:.3f}mm max={report['max_err_mm']:.3f}mm"
            )
        return 0

    required = ('width_mm', 'height_mm', 'cols', 'rows', 'tag_mm', 'pitch_mm')
    if any(getattr(args, name) is None for name in required):
        parser.error('请指定 --presets 或完整提供 --width-mm --height-mm --cols --rows --tag-mm --pitch-mm')
    spec = PosterSpec(
        width_mm=args.width_mm,
        height_mm=args.height_mm,
        cols=args.cols,
        rows=args.rows,
        tag_mm=args.tag_mm,
        pitch_mm=args.pitch_mm,
        start_id=args.start_id,
        suffix=args.suffix.strip(),
    )
    target_dir = args.poster_dir or (args.out_dir / spec.stem)
    report = generate_and_verify(spec, target_dir)
    print(
        f"[OK][{report['engine']}] {target_dir}/ ({report['pdf']} + {report['json']}) | "
        f"{report['tags']} tags | pdf={report['pdf_bytes']}B json={report['json_bytes']}B | "
        f"err median={report['median_err_mm']:.3f}mm max={report['max_err_mm']:.3f}mm"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
