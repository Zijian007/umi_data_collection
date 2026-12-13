#!/usr/bin/env python3
"""独立手眼标定工具（Eye-in-Hand: AX=XB + 全角点 KB4 重投影精修）。

完全独立于 umi.* 主代码，仅依赖标准库与 numpy / scipy / opencv / pyav。
仅标定并输出“相机光心 ↔ 机械臂末端法兰”刚体变换。
输入：
  1. Insta360 X3 360 4K60 原始 .insv 视频（工作镜头 front 位于右半幅）
  2. 机械臂停顿实测末端法兰位姿 CSV（pose_id,timestamp_s,x_m,y_m,z_m,qx,qy,qz,qw）
  3. 标定板单个黑框实测边长 --tag-size-mm（默认 24.0，与 X3 标定板一致）
  4. 相机 KB4 内参 calibration.json（可自动按 .insv 序列号从 hardware/.registry 查找）

输出到 --output 目录：
  - flange_camera.json    唯一 JSON 产物：实测外参（T_flange_camera / T_camera_flange）与完整验收指标
  - report.txt            中文验收报告
  - overlays/*.png        标定板角点重投影可视化叠图
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# 硬件与几何常量（独立内联，不导入 umi.*）
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOARD_LAYOUT = PROJECT_ROOT / 'hardware/calibration_targets/aprilgrid.json'
DEFAULT_REGISTRY_INDEX = PROJECT_ROOT / 'hardware/.registry/index.json'

# X3 360 4K60 双镜头规格：front 工作镜头位于右半幅 [1920:3840, 0:1920]
X3_SRC_W = 3840
X3_SRC_H = 1920

# Insta360 INSV 私有尾部协议常量
INSV_MAGIC = b'8db42d694ccc418790edff439fe026bf'
INSV_RECORD_METADATA = 1
INSV_RECORD_GYRO = 3
INSV_FIELD_SERIAL = 1
INSV_FIELD_FIRST_FRAME_TS_US = 24
INSV_FIELD_GYRO_CFG_INFO = 65
INSV_I16_BIAS = 32768.0
G0 = 9.80665

# AprilGrid OpenCV 角点顺序 -> Kalibr (BL, BR, TR, TL)
_OPENCV_TO_KALIBR = [1, 0, 3, 2]


# ---------------------------------------------------------------------------
# SE(3) 与 KB4 球面相机模型
# ---------------------------------------------------------------------------


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    rot = transform[:3, :3]
    trans = transform[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot.T
    inv[:3, 3] = -rot.T @ trans
    return inv


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """右扰动增量 [wx, wy, wz, tx, ty, tz] -> 4x4 刚体变换。"""
    rot = Rotation.from_rotvec(xi[:3]).as_matrix()
    return make_transform(rot, xi[3:6])


def rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    rel = rot_a.T @ rot_b
    trace = float(np.trace(rel))
    cos_val = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return float(np.degrees(np.arccos(cos_val)))


def transform_diff(t_a: np.ndarray, t_b: np.ndarray) -> dict[str, Any]:
    dt = t_a[:3, 3] - t_b[:3, 3]
    return {
        'translation_diff_mm': [float(v * 1000.0) for v in dt],
        'translation_norm_mm': float(np.linalg.norm(dt) * 1000.0),
        'rotation_diff_deg': rotation_angle_deg(t_a[:3, :3], t_b[:3, :3]),
    }


def average_transforms(transforms: list[np.ndarray]) -> np.ndarray:
    rot_sum = np.sum([t[:3, :3] for t in transforms], axis=0)
    u, _, vt = np.linalg.svd(rot_sum)
    rot_mean = u @ vt
    if np.linalg.det(rot_mean) < 0:
        u[:, -1] *= -1.0
        rot_mean = u @ vt
    trans_mean = np.mean([t[:3, 3] for t in transforms], axis=0)
    return make_transform(rot_mean, trans_mean)


@dataclass(frozen=True)
class Kb4Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    k3: float
    k4: float
    width: int
    height: int

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        p = np.asarray(points_cam, dtype=np.float64).reshape(-1, 3)
        if len(p) == 0:
            return np.empty((0, 2), dtype=np.float64)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        r2 = x * x + y * y
        radius = np.sqrt(r2)
        theta = np.arctan2(radius, z)
        t2 = theta * theta
        rd = theta * (1.0 + t2 * (self.k1 + t2 * (self.k2 + t2 * (self.k3 + t2 * self.k4))))
        scale = np.zeros_like(rd)
        pos = radius > 1e-12
        scale[pos] = rd[pos] / radius[pos]
        uv = np.empty((len(p), 2), dtype=np.float64)
        uv[:, 0] = x * scale * self.fx + self.cx
        uv[:, 1] = y * scale * self.fy + self.cy
        invalid = ((r2 + z * z) < 1e-24) | (~pos & (z < 0.0))
        if np.any(invalid):
            uv[invalid] = np.nan
        return uv

    def unproject(self, pixels: np.ndarray) -> np.ndarray:
        uv = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if len(uv) == 0:
            return np.empty((0, 3), dtype=np.float64)
        mx = (uv[:, 0] - self.cx) / self.fx
        my = (uv[:, 1] - self.cy) / self.fy
        rd = np.hypot(mx, my)
        theta = rd.copy()
        for _ in range(15):
            t2 = theta * theta
            f = theta * (1.0 + t2 * (self.k1 + t2 * (self.k2 + t2 * (self.k3 + t2 * self.k4)))) - rd
            df = 1.0 + t2 * (3.0 * self.k1 + t2 * (5.0 * self.k2 + t2 * (7.0 * self.k3 + t2 * 9.0 * self.k4)))
            step = np.where(np.abs(df) > 1e-12, f / df, 0.0)
            theta = np.clip(theta - step, 0.0, math.pi)
            if float(np.max(np.abs(step))) < 1e-12:
                break
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        safe_rd = np.where(rd > 1e-12, rd, 1.0)
        scale = np.where(rd > 1e-12, sin_t / safe_rd, 1.0)
        rays = np.column_stack((mx * scale, my * scale, cos_t))
        norms = np.linalg.norm(rays, axis=1, keepdims=True)
        rays = np.where(norms > 1e-12, rays / norms, np.nan)
        return rays


def load_kb4_calibration(calib_json: Path) -> Kb4Camera:
    raw = json.loads(Path(calib_json).read_text(encoding='utf-8'))
    root = raw.get('value0') or raw
    intr_entry = root['intrinsics'][0]
    cam_type = str(intr_entry.get('camera_type', 'kb4')).lower()
    if cam_type not in ('kb4', 'kannala_brandt4'):
        raise ValueError(f'仅支持 KB4 相机模型，收到 camera_type={cam_type!r}')
    k = intr_entry['intrinsics']
    res_list = root.get('resolution')
    if res_list and len(res_list[0]) == 2:
        width, height = int(res_list[0][0]), int(res_list[0][1])
    else:
        width = height = 1920
    return Kb4Camera(
        fx=float(k['fx']),
        fy=float(k['fy']),
        cx=float(k['cx']),
        cy=float(k['cy']),
        k1=float(k['k1']),
        k2=float(k['k2']),
        k3=float(k['k3']),
        k4=float(k['k4']),
        width=width,
        height=height,
    )


def discover_installed_front_calib(serial: str, registry_index: Path = DEFAULT_REGISTRY_INDEX) -> Path:
    if not registry_index.is_file():
        raise FileNotFoundError(f'未找到设备注册表 {registry_index}，请通过 --calib 显式指定 calibration.json')
    index = json.loads(registry_index.read_text(encoding='utf-8'))
    device = (index.get('devices') or {}).get(serial)
    if not device:
        raise FileNotFoundError(f'注册表中未找到相机序列号 {serial}，请通过 --calib 显式指定 calibration.json')
    sources = device.get('calibration_sources') or {}
    version = sources.get('measured') or device.get('calibration')
    if not version:
        raise FileNotFoundError(f'相机 {serial} 未安装 front 实测标定，请通过 --calib 显式指定 calibration.json')
    registry_root = registry_index.parent
    for source_dir in ('measured', 'factory'):
        candidate = registry_root / 'cameras' / serial / 'calibrations' / 'front' / source_dir / version / 'bundle/calibration.json'
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'无法定位相机 {serial} 标定版本 {version} 的 bundle/calibration.json，请使用 --calib 指定')


# ---------------------------------------------------------------------------
# 独立 Insta360 X3 .insv 尾部元数据 / IMU 解析与按窗口抽帧
# ---------------------------------------------------------------------------


def _read_varint(buf: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        byte = buf[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not (byte & 0x80):
            return value, offset


def _parse_nested_varints(buf: bytes) -> dict[int, int]:
    out: dict[int, int] = {}
    i = 0
    try:
        while i < len(buf):
            key, i = _read_varint(buf, i)
            fn, wt = key >> 3, key & 7
            if wt != 0:
                return {}
            val, i = _read_varint(buf, i)
            out[fn] = val
    except IndexError:
        return {}
    return out


def _parse_metadata_protobuf(buf: bytes) -> dict[int, list[Any]]:
    out: dict[int, list[Any]] = {}
    i = 0
    while i < len(buf):
        key, i = _read_varint(buf, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            val, i = _read_varint(buf, i)
        elif wt == 1:
            val = struct.unpack('<d', buf[i : i + 8])[0]
            i += 8
        elif wt == 2:
            ln, i = _read_varint(buf, i)
            sub = buf[i : i + ln]
            i += ln
            if fn == INSV_FIELD_GYRO_CFG_INFO:
                val = _parse_nested_varints(sub)
            else:
                try:
                    text = sub.decode('utf-8')
                    val = text if text.isprintable() else sub.hex()
                except UnicodeDecodeError:
                    val = sub.hex()
        elif wt == 5:
            val = struct.unpack('<f', buf[i : i + 4])[0]
            i += 4
        else:
            break
        out.setdefault(fn, []).append(val)
    return out


def read_insv_imu_and_meta(insv_path: Path) -> dict[str, Any]:
    """仅读取 .insv 尾部 metadata 与 gyro 记录，返回视频时钟下的 IMU（t_s, acc, gyr, serial）。"""
    path = Path(insv_path)
    total_size = path.stat().st_size
    header_offset = total_size - 72
    if header_offset < 0:
        raise ValueError(f'{path} 文件过小，不是有效的 .insv 录像')
    with open(path, 'rb') as fh:
        fh.seek(header_offset)
        header = fh.read(72)
        if header[40:] != INSV_MAGIC:
            raise ValueError(f'{path} 缺少 Insta360 尾部标识，无法读取 IMU 与相机序列号')
        trailer_size = struct.unpack('<I', header[32:36])[0]
        trailer_start = total_size - trailer_size
        if not 0 <= trailer_start <= header_offset:
            raise ValueError(f'{path} 尾部大小异常：{trailer_size}')

        records: dict[int, tuple[int, int]] = {}
        cursor = header_offset
        for _ in range(64):
            tail_off = cursor - 6
            if tail_off < trailer_start:
                break
            fh.seek(tail_off)
            _, rec_id, rec_size = struct.unpack('<BBI', fh.read(6))
            data_off = tail_off - rec_size
            if rec_size == 0 or data_off < trailer_start:
                break
            records[rec_id] = (data_off, rec_size)
            cursor = data_off

        if INSV_RECORD_METADATA not in records or INSV_RECORD_GYRO not in records:
            raise ValueError(f'{path} 缺少 metadata 或 gyro 尾部记录')

        meta_off, meta_size = records[INSV_RECORD_METADATA]
        fh.seek(meta_off)
        meta_buf = fh.read(meta_size)

        gyro_off, gyro_size = records[INSV_RECORD_GYRO]
        fh.seek(gyro_off)
        gyro_buf = fh.read(gyro_size)

    meta = _parse_metadata_protobuf(meta_buf)
    serial = meta.get(INSV_FIELD_SERIAL, [None])[0]
    fft_us = meta.get(INSV_FIELD_FIRST_FRAME_TS_US, [None])[0]
    cfg = meta.get(INSV_FIELD_GYRO_CFG_INFO, [{}])[0]
    if not isinstance(cfg, dict) or fft_us is None or 1 not in cfg or 2 not in cfg:
        raise ValueError(f'{path} 缺少 first_frame_timestamp_us 或 gyro_cfg_info 量程字段')

    if gyro_size % 20 != 0 or gyro_size < 80:
        raise ValueError(f'{path} 的 gyro 记录长度 {gyro_size} 不符合 X3 i16x6（20 字节/条）格式')
    count = gyro_size // 20
    arr = np.frombuffer(gyro_buf, dtype=np.dtype([('ts', '<u8'), ('v', '<u2', (6,))]), count=count)
    ts_us = arr['ts'].astype(np.float64)
    vals = arr['v'].astype(np.float64) - INSV_I16_BIAS
    acc = vals[:, :3] / (INSV_I16_BIAS / float(cfg[1])) * G0
    gyr = np.deg2rad(vals[:, 3:] / (INSV_I16_BIAS / float(cfg[2])))
    t_s = (ts_us - float(fft_us)) / 1e6

    # 过滤可能存在的非单调重复块
    keep = np.ones(len(t_s), dtype=bool)
    max_t = -float('inf')
    for idx in range(len(t_s)):
        if t_s[idx] > max_t:
            max_t = t_s[idx]
        else:
            keep[idx] = False
    return {
        'serial': serial,
        't_s': t_s[keep],
        'acc': acc[keep],
        'gyr': gyr[keep],
        'fft_us': int(fft_us),
        'n_samples': int(np.sum(keep)),
    }


def extract_front_frames_for_windows(
    insv_path: Path,
    window_sample_times: list[list[float]],
    camera: Kb4Camera,
) -> list[list[tuple[float, np.ndarray]]]:
    """按匹配到的静止窗口时刻精准 seek 并解码 front 工作镜头灰度图（不解码全片）。"""
    import av

    if camera.width != camera.height or camera.width > X3_SRC_H or (X3_SRC_H - camera.width) % 2 != 0:
        raise ValueError(f'不支持的标定分辨率 {camera.width}x{camera.height}（需为 <=1920 的偶数方图）')
    margin = (X3_SRC_H - camera.width) // 2
    x0 = X3_SRC_H + margin  # front 工作镜头位于 3840x1920 右半幅
    x1 = x0 + camera.width
    y0 = margin
    y1 = y0 + camera.height

    results: list[list[tuple[float, np.ndarray]]] = [[] for _ in window_sample_times]
    av.logging.set_level(av.logging.ERROR)
    try:
        with av.open(str(insv_path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = 'AUTO'
            if (stream.width, stream.height) != (X3_SRC_W, X3_SRC_H):
                raise ValueError(
                    f'{insv_path.name} 分辨率为 {stream.width}x{stream.height}，'
                    f'期望 X3 360 4K60（{X3_SRC_W}x{X3_SRC_H}）'
                )
            time_base = float(stream.time_base)
            # 先读第一帧确定起始 PTS 偏移
            first_pts_s = 0.0
            for frame in container.decode(video=0):
                if frame.pts is not None:
                    first_pts_s = float(frame.pts) * time_base
                break

            for win_idx, target_times in enumerate(window_sample_times):
                if not target_times:
                    continue
                targets = sorted(target_times)
                seek_t = max(0.0, targets[0] - 1.5)
                seek_pts = int(round((first_pts_s + seek_t) / time_base))
                container.seek(seek_pts, stream=stream, backward=True, any_frame=False)

                target_cursor = 0
                best_frame: tuple[float, np.ndarray] | None = None
                best_err = float('inf')

                for frame in container.decode(video=0):
                    if frame.pts is None:
                        continue
                    t_rel = float(frame.pts) * time_base - first_pts_s
                    if t_rel < targets[0] - 0.05:
                        continue
                    while target_cursor < len(targets):
                        target = targets[target_cursor]
                        err = abs(t_rel - target)
                        if t_rel <= target:
                            if err < best_err and err <= 0.04:
                                best_err = err
                                best_frame = (t_rel, _crop_front_gray(frame, x0, x1, y0, y1))
                            break
                        # 刚越过 target：比较当前帧和上一帧谁更近
                        if err < best_err and err <= 0.5:
                            chosen = (t_rel, _crop_front_gray(frame, x0, x1, y0, y1))
                        elif best_frame is not None:
                            chosen = best_frame
                        elif err <= 0.5:
                            chosen = (t_rel, _crop_front_gray(frame, x0, x1, y0, y1))
                        else:
                            chosen = None
                        if chosen is not None:
                            results[win_idx].append(chosen)
                        target_cursor += 1
                        best_frame = None
                        best_err = float('inf')
                        if target_cursor < len(targets) and t_rel <= targets[target_cursor]:
                            next_err = abs(t_rel - targets[target_cursor])
                            if next_err <= 0.04:
                                best_err = next_err
                                best_frame = (t_rel, _crop_front_gray(frame, x0, x1, y0, y1))
                            break
                    if target_cursor >= len(targets) or t_rel > targets[-1] + 0.25:
                        break
                if target_cursor < len(targets) and best_frame is not None:
                    results[win_idx].append(best_frame)
    finally:
        av.logging.restore_default_callback()
    return results


def _crop_front_gray(frame, x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
    gray_full = frame.to_ndarray(format='gray')
    return np.ascontiguousarray(gray_full[y0:y1, x0:x1])


# ---------------------------------------------------------------------------
# 机械臂位姿 CSV 读取、IMU 静止窗口切分与自动时间对齐
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RobotPose:
    pose_id: int
    timestamp_s: float
    transform: np.ndarray  # T_{base, flange}


@dataclass(frozen=True)
class StaticWindow:
    index: int
    start_s: float
    end_s: float
    center_s: float
    duration_s: float
    gyro_rms_rad_s: float
    accel_std_m_s2: float


@dataclass(frozen=True)
class MatchedPose:
    pose: RobotPose
    window: StaticWindow
    predicted_video_s: float
    center_residual_s: float


def load_robot_poses_csv(csv_path: Path, *, drop_pose_ids: set[int] | None = None) -> list[RobotPose]:
    required = ('pose_id', 'timestamp_s', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw')
    dropped = drop_pose_ids or set()
    lines = [
        line
        for line in Path(csv_path).read_text(encoding='utf-8-sig').splitlines()
        if line.strip() and not line.lstrip().startswith('#')
    ]
    if not lines:
        raise ValueError(f'{csv_path} 为空')
    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        raise ValueError(f'{csv_path} 缺少表头')
    headers = [name.strip() for name in reader.fieldnames]
    missing = [col for col in required if col not in headers]
    if missing:
        raise ValueError(f'{csv_path} 缺少必需列 {missing}；要求表头为 {",".join(required)}')

    poses: list[RobotPose] = []
    seen_ids: set[int] = set()
    prev_ts = -float('inf')
    for row_num, raw_row in enumerate(reader, start=2):
        row = {k.strip(): (v.strip() if v is not None else '') for k, v in raw_row.items() if k is not None}
        pose_id = int(row['pose_id'])
        if pose_id in seen_ids:
            raise ValueError(f'{csv_path} 第 {row_num} 行 pose_id={pose_id} 重复')
        seen_ids.add(pose_id)
        ts = float(row['timestamp_s'])
        if not math.isfinite(ts) or ts <= prev_ts:
            raise ValueError(f'{csv_path} 第 {row_num} 行 timestamp_s={ts} 未严格递增')
        prev_ts = ts
        if pose_id in dropped:
            continue
        xyz = np.array([float(row['x_m']), float(row['y_m']), float(row['z_m'])], dtype=np.float64)
        quat = np.array([float(row['qx']), float(row['qy']), float(row['qz']), float(row['qw'])], dtype=np.float64)
        if not (np.all(np.isfinite(xyz)) and np.all(np.isfinite(quat))):
            raise ValueError(f'{csv_path} 第 {row_num} 行包含非有限数值')
        q_norm = float(np.linalg.norm(quat))
        if abs(q_norm - 1.0) > 1e-2:
            raise ValueError(f'{csv_path} 第 {row_num} 行四元数模长={q_norm:.6f}，偏离单位长度')
        rot = Rotation.from_quat(quat / q_norm).as_matrix()
        poses.append(RobotPose(pose_id=pose_id, timestamp_s=ts, transform=make_transform(rot, xyz)))
    if len(poses) < 4:
        raise ValueError(f'有效机械臂姿态数不足（仅 {len(poses)} 个，至少需要 4 个，推荐 20~25 个）')
    return poses


def detect_static_windows(
    t_s: np.ndarray,
    acc: np.ndarray,
    gyr: np.ndarray,
    *,
    bin_s: float = 0.20,
    min_duration_s: float = 1.2,
    gyro_thresh_rad_s: float = 0.04,
    accel_std_thresh_m_s2: float = 0.35,
    merge_gap_s: float = 0.20,
) -> list[StaticWindow]:
    """用 ~1000 Hz X3 IMU 陀螺仪（自动扣零偏）+ 低通加速度抖动检测所有静止停顿区间。"""
    valid = t_s >= 0.0
    t_v = t_s[valid]
    acc_v = acc[valid]
    gyr_v = gyr[valid]
    if len(t_v) < 20:
        raise ValueError('有效视频时间范围内的 IMU 样本过少')

    t_end = float(t_v[-1])
    edges = np.arange(0.0, t_end + bin_s, bin_s)
    if len(edges) < 3:
        return []

    # 粗估计静止陀螺仪零偏：取最安静分箱的陀螺仪中位数
    bin_idx = np.clip(np.searchsorted(edges, t_v, side='right') - 1, 0, len(edges) - 2)
    n_bins = len(edges) - 1
    bin_gyr_std = np.full(n_bins, np.inf)
    bin_gyr_mean = np.zeros((n_bins, 3), dtype=np.float64)
    bin_acc_mean = np.zeros((n_bins, 3), dtype=np.float64)
    bin_acc_std = np.full(n_bins, np.inf)
    bin_acc_lp_std = np.full(n_bins, np.inf)
    bin_counts = np.zeros(n_bins, dtype=int)

    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(np.sum(mask))
        bin_counts[b] = cnt
        if cnt < 5:
            continue
        g_slice = gyr_v[mask]
        a_slice = acc_v[mask]
        bin_gyr_mean[b] = np.mean(g_slice, axis=0)
        bin_gyr_std[b] = float(np.linalg.norm(np.std(g_slice, axis=0)))
        bin_acc_mean[b] = np.mean(a_slice, axis=0)
        bin_acc_std[b] = float(np.linalg.norm(np.std(a_slice, axis=0)))
        # 在 0.2s 分箱内按 ~50ms 子窗取均值再算标准差，滤除机械臂伺服高频微振（50~300Hz 零均值抖动），
        # 同时保留真实平动加减速带来的低频加速度变化。
        n_sub = min(4, cnt)
        sub_means = np.array([chunk.mean(axis=0) for chunk in np.array_split(a_slice, n_sub)], dtype=np.float64)
        bin_acc_lp_std[b] = float(np.linalg.norm(np.std(sub_means, axis=0)))

    finite_bins = np.where(np.isfinite(bin_gyr_std))[0]
    if len(finite_bins) == 0:
        return []
    # 邻箱加速度均值变化：拦截低频纯平动加减速（0.5Hz 级斜坡在单箱 0.2s 内方差偏小，但相邻分箱均值会持续漂移），
    # 取左右邻差较小值可保留真实静止窗的首尾边界。
    bin_acc_step = np.zeros(n_bins, dtype=np.float64)
    for b in finite_bins:
        steps: list[float] = []
        if b > 0 and np.isfinite(bin_acc_std[b - 1]):
            steps.append(float(np.linalg.norm(bin_acc_mean[b] - bin_acc_mean[b - 1])))
        if b + 1 < n_bins and np.isfinite(bin_acc_std[b + 1]):
            steps.append(float(np.linalg.norm(bin_acc_mean[b + 1] - bin_acc_mean[b])))
        if steps:
            bin_acc_step[b] = min(steps)

    # 只从低角速度（< 0.08 rad/s，排除匀速转动段）且低抖动的分箱估计陀螺仪零偏
    bin_gyr_norms = np.linalg.norm(bin_gyr_mean, axis=1)
    bias_cands = finite_bins[bin_gyr_norms[finite_bins] < 0.08]
    if len(bias_cands) > 0:
        quiet_score = bin_gyr_std[bias_cands] + 0.1 * bin_acc_lp_std[bias_cands]
        quiet_count = max(1, len(bias_cands) // 3)
        quiet_bins = bias_cands[np.argsort(quiet_score)[:quiet_count]]
        gyro_bias = np.median(bin_gyr_mean[quiet_bins], axis=0)
    else:
        gyro_bias = np.zeros(3, dtype=np.float64)

    # X3 ~1000 Hz 静止本底陀螺仪噪声标准差约 0.02~0.035 rad/s，均值扣零偏后很小；
    # 伺服高频微振可使原始 acc_std 短时升至 ~1.5 m/s²，因此主要以低通 acc_lp_std 与邻箱漂移判静止，
    # 仅对原始 acc_std 设宽松上限拦截明显机械撞击。
    gyro_std_ceil = max(0.08, 2.5 * gyro_thresh_rad_s)
    raw_acc_std_ceil = max(2.5, 5.0 * accel_std_thresh_m_s2)
    is_static_bin = np.zeros(n_bins, dtype=bool)
    for b in finite_bins:
        g_norm = float(np.linalg.norm(bin_gyr_mean[b] - gyro_bias))
        if (
            g_norm < gyro_thresh_rad_s
            and bin_gyr_std[b] < gyro_std_ceil
            and bin_acc_lp_std[b] < accel_std_thresh_m_s2
            and bin_acc_step[b] < accel_std_thresh_m_s2
            and bin_acc_std[b] < raw_acc_std_ceil
        ):
            is_static_bin[b] = True

    # 合并极短间隙
    max_gap_bins = max(0, int(round(merge_gap_s / bin_s)))
    if max_gap_bins > 0:
        b = 0
        while b < n_bins:
            if not is_static_bin[b]:
                j = b
                while j < n_bins and not is_static_bin[j]:
                    j += 1
                if b > 0 and j < n_bins and (j - b) <= max_gap_bins:
                    is_static_bin[b:j] = True
                b = j
            else:
                b += 1

    windows: list[StaticWindow] = []
    b = 0
    while b < n_bins:
        if not is_static_bin[b]:
            b += 1
            continue
        j = b
        while j < n_bins and is_static_bin[j]:
            j += 1
        start_s = float(edges[b])
        end_s = float(min(edges[j], t_end))
        duration_s = end_s - start_s
        if duration_s >= min_duration_s:
            seg = (t_v >= start_s) & (t_v <= end_s)
            g_rms = float(np.sqrt(np.mean(np.sum((gyr_v[seg] - gyro_bias) ** 2, axis=1))))
            a_std = float(np.linalg.norm(np.std(acc_v[seg], axis=0)))
            windows.append(
                StaticWindow(
                    index=len(windows),
                    start_s=start_s,
                    end_s=end_s,
                    center_s=0.5 * (start_s + end_s),
                    duration_s=duration_s,
                    gyro_rms_rad_s=g_rms,
                    accel_std_m_s2=a_std,
                )
            )
        b = j
    return windows


def match_poses_to_windows(
    poses: list[RobotPose],
    windows: list[StaticWindow],
    *,
    explicit_offset_s: float | None = None,
    margin_s: float = 0.75,
) -> tuple[float, list[MatchedPose]]:
    """按相对时间间隔指纹将 CSV 位姿序列唯一匹配到视频静止窗口。"""
    if len(windows) < len(poses):
        summary = ', '.join(f'[{w.start_s:.1f}-{w.end_s:.1f}s]' for w in windows)
        raise ValueError(
            f'视频仅检测到 {len(windows)} 个静止窗口（{summary}），少于 CSV 中的 {len(poses)} 个姿态；'
            '请检查停顿是否满 2 秒或调低 --min-static-s / 调高 --gyro-thresh'
        )

    csv_times = np.array([p.timestamp_s for p in poses], dtype=np.float64)
    win_starts = np.array([w.start_s for w in windows], dtype=np.float64)
    win_ends = np.array([w.end_s for w in windows], dtype=np.float64)
    win_centers = np.array([w.center_s for w in windows], dtype=np.float64)

    def _evaluate_offset(offset_s: float) -> tuple[float, float, list[int]] | None:
        pred = csv_times + offset_s
        chosen: list[int] = []
        outside_total = 0.0
        center_residuals: list[float] = []
        for t_pred in pred:
            # 计算到每个窗口区间的距离（在窗口内则为 0）
            dist_out = np.maximum(0.0, np.maximum(win_starts - t_pred, t_pred - win_ends))
            best_w = int(np.argmin(dist_out + 1e-3 * np.abs(win_centers - t_pred)))
            if dist_out[best_w] > margin_s:
                return None
            if chosen and best_w <= chosen[-1]:
                return None
            chosen.append(best_w)
            outside_total += float(dist_out[best_w])
            center_residuals.append(float(abs(t_pred - win_centers[best_w])))
        low = float(np.max(win_starts[chosen] - csv_times))
        high = float(np.min(win_ends[chosen] - csv_times))
        if low <= high:
            # 存在公共可行偏移区间时取中点（即便某次停顿长达 10 秒也能全部严格落入窗口内）
            refined_offset = 0.5 * (low + high)
        else:
            refined_offset = float(np.median(win_centers[chosen] - csv_times))
        pred_ref = csv_times + refined_offset
        out_ref = np.maximum(0.0, np.maximum(win_starts[chosen] - pred_ref, pred_ref - win_ends[chosen]))
        max_out = float(np.max(out_ref))
        if max_out > margin_s:
            return None
        med_center = float(np.median(np.abs(pred_ref - win_centers[chosen])))
        return (float(np.sum(out_ref)) + 0.25 * med_center, refined_offset, chosen)

    candidates: list[tuple[float, float, list[int]]] = []
    if explicit_offset_s is not None:
        res = _evaluate_offset(explicit_offset_s)
        if res is None:
            raise ValueError(f'显式指定的 --time-offset={explicit_offset_s} 无法将全部 {len(poses)} 个姿态落入静止窗口')
        candidates.append(res)
    else:
        anchor_indices = sorted(set(np.linspace(0, len(poses) - 1, min(5, len(poses)), dtype=int).tolist()))
        for anchor_i in anchor_indices:
            for win_k in range(len(windows)):
                for ref_t in (win_centers[win_k], win_starts[win_k] + min(1.0, 0.5 * windows[win_k].duration_s)):
                    trial_offset = float(ref_t - csv_times[anchor_i])
                    res = _evaluate_offset(trial_offset)
                    if res is not None:
                        candidates.append(res)

    if not candidates:
        win_desc = '\n'.join(
            f'  W{w.index:02d}: {w.start_s:7.2f}s .. {w.end_s:7.2f}s (中心 {w.center_s:7.2f}s, 长 {w.duration_s:.2f}s)'
            for w in windows
        )
        csv_dt = np.diff(csv_times)
        raise ValueError(
            f'无法自动把 {len(poses)} 个 CSV 位姿与 {len(windows)} 个视频静止窗口对齐。\n'
            f'CSV 相邻时间间隔 (s): {[round(float(x), 2) for x in csv_dt]}\n'
            f'检测到的视频静止窗口:\n{win_desc}\n'
            '提示：可用 --drop-poses 剔除异常点，或用 --time-offset 手动指定 video_s - csv_s 粗偏移。'
        )

    candidates.sort(key=lambda item: item[0])
    _, best_offset, best_indices = candidates[0]
    matched = [
        MatchedPose(
            pose=poses[i],
            window=windows[win_idx],
            predicted_video_s=float(csv_times[i] + best_offset),
            center_residual_s=float((csv_times[i] + best_offset) - windows[win_idx].center_s),
        )
        for i, win_idx in enumerate(best_indices)
    ]
    return best_offset, matched


# ---------------------------------------------------------------------------
# AprilGrid 检测与单帧 KB4 PnP
# ---------------------------------------------------------------------------


def load_aprilgrid_3d(layout_json: Path, tag_size_mm: float) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    if tag_size_mm <= 0 or not math.isfinite(tag_size_mm):
        raise ValueError(f'--tag-size-mm 必须是有限正数，收到：{tag_size_mm}')
    layout = json.loads(Path(layout_json).read_text(encoding='utf-8'))
    tag_cols = int(layout['tagCols'])
    tag_rows = int(layout['tagRows'])
    spacing = float(layout['tagSpacing'])
    border_bits = int(layout.get('black_border_bits', 2))
    s = tag_size_mm / 1000.0
    pitch = s * (1.0 + spacing)
    pts3d: dict[int, np.ndarray] = {}
    for r in range(tag_rows):
        for c in range(tag_cols):
            x, y = c * pitch, r * pitch
            pts3d[r * tag_cols + c] = np.array(
                [[x, y, 0.0], [x + s, y, 0.0], [x + s, y + s, 0.0], [x, y + s, 0.0]],
                dtype=np.float64,
            )
    meta = {
        'tagCols': tag_cols,
        'tagRows': tag_rows,
        'tagSpacing': spacing,
        'black_border_bits': border_bits,
        'tag_size_mm': float(tag_size_mm),
    }
    return pts3d, meta


class AprilGridDetector:
    def __init__(self, border_bits: int = 2, upscale: float = 1.0):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters()
        params.markerBorderBits = int(border_bits)
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self._detector = cv2.aruco.ArucoDetector(dictionary, params)
        self._upscale = float(upscale)

    def detect(self, gray: np.ndarray) -> dict[int, np.ndarray]:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        img = (
            cv2.resize(gray, None, fx=self._upscale, fy=self._upscale, interpolation=cv2.INTER_CUBIC)
            if self._upscale != 1.0
            else gray
        )
        corners, ids, _ = self._detector.detectMarkers(img)
        if ids is None:
            return {}
        out: dict[int, np.ndarray] = {}
        for c, tag_id in zip(corners, ids.ravel()):
            pts = c.reshape(4, 2).astype(np.float64)[_OPENCV_TO_KALIBR]
            if self._upscale != 1.0:
                pts = (pts + 0.5) / self._upscale - 0.5
            out[int(tag_id)] = pts
        return out


def aggregate_window_detections(
    frame_dets: list[dict[int, np.ndarray]],
) -> tuple[dict[int, np.ndarray], float]:
    """对静止窗口内多帧检测取逐角点中位数，并返回窗内角点抖动中位数（px）。"""
    if not frame_dets:
        return {}, float('nan')
    per_tag: dict[int, list[np.ndarray]] = {}
    for det in frame_dets:
        for tag_id, corners in det.items():
            per_tag.setdefault(tag_id, []).append(corners)
    min_frames = max(1, (len(frame_dets) + 1) // 2)
    merged: dict[int, np.ndarray] = {}
    jitters: list[float] = []
    for tag_id, samples in per_tag.items():
        if len(samples) < min_frames:
            continue
        stack = np.stack(samples, axis=0)  # (K, 4, 2)
        med = np.median(stack, axis=0)
        merged[tag_id] = med
        if len(samples) > 1:
            jitters.append(float(np.median(np.linalg.norm(stack - med[None, :, :], axis=2))))
    jitter_px = float(np.median(jitters)) if jitters else 0.0
    return merged, jitter_px


def solve_board_pnp_kb4(
    dets: dict[int, np.ndarray],
    camera: Kb4Camera,
    pts3d: dict[int, np.ndarray],
    *,
    min_tags: int = 4,
    min_bearing_z: float = 0.05,
) -> dict[str, Any] | None:
    """使用 KB4 球面反投影 + SQPnP/IPPE + LM 精修，返回 T_{camera, board} 与像素重投影误差。"""
    ids = sorted(tag_id for tag_id in dets if tag_id in pts3d)
    if len(ids) < min_tags:
        return None
    obj = np.concatenate([pts3d[tag_id] for tag_id in ids], axis=0)
    obs = np.concatenate([dets[tag_id] for tag_id in ids], axis=0)
    bearings = camera.unproject(obs)
    keep = np.isfinite(bearings).all(axis=1) & (bearings[:, 2] > min_bearing_z)
    if int(np.sum(keep)) < 4 * min_tags:
        return None

    norm_pts = bearings[keep, :2] / bearings[keep, 2:3]
    obj_k = obj[keep]
    obs_k = obs[keep]

    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    ok, rvec, tvec = cv2.solvePnP(obj_k, norm_pts, np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
    if ok:
        candidates.append((rvec, tvec))
    try:
        n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj_k, norm_pts, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        candidates.extend((rvecs[i], tvecs[i]) for i in range(int(n_sol)))
    except cv2.error:
        pass
    if not candidates:
        return None

    def _kb4_pixel_err(rv: np.ndarray, tv: np.ndarray) -> np.ndarray:
        rot = cv2.Rodrigues(rv)[0]
        p_cam = (rot @ obj_k.T).T + tv.reshape(3)
        uv = camera.project(p_cam)
        err = np.linalg.norm(uv - obs_k, axis=1)
        return np.where(np.isfinite(err) & (p_cam[:, 2] > 0.01), err, 1e6)

    rvec, tvec = min(candidates, key=lambda c: float(np.sqrt(np.mean(_kb4_pixel_err(c[0], c[1]) ** 2))))
    inliers = np.ones(len(obj_k), dtype=bool)
    for _ in range(3):
        inliers = _kb4_pixel_err(rvec, tvec) < 8.0
        if int(np.sum(inliers)) < 2 * min_tags:
            return None
        ok, rvec, tvec = cv2.solvePnP(obj_k[inliers], norm_pts[inliers], np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
    rvec, tvec = cv2.solvePnPRefineLM(obj_k[inliers], norm_pts[inliers], np.eye(3), None, rvec, tvec)
    rot_cb = cv2.Rodrigues(rvec)[0]
    t_cb = make_transform(rot_cb, tvec.reshape(3))

    # 再用精确 KB4 像素模型做一次单帧精修（保留高视角角点精度）
    def _pixel_res(xi: np.ndarray) -> np.ndarray:
        t_cur = t_cb @ se3_exp(xi)
        p_cam = (t_cur[:3, :3] @ obj_k[inliers].T).T + t_cur[:3, 3]
        uv = camera.project(p_cam)
        diff = uv - obs_k[inliers]
        bad = ~np.isfinite(diff) | (p_cam[:, 2:3] <= 0.01)
        return np.where(bad, 100.0, diff).ravel()

    opt = least_squares(_pixel_res, np.zeros(6), loss='soft_l1', f_scale=1.5, max_nfev=100)
    t_cb = t_cb @ se3_exp(opt.x)
    p_cam_all = (t_cb[:3, :3] @ obj_k.T).T + t_cb[:3, 3]
    uv_all = camera.project(p_cam_all)
    err_px = np.linalg.norm(uv_all - obs_k, axis=1)
    inliers = np.isfinite(err_px) & (p_cam_all[:, 2] > 0.01) & (err_px < 5.0)
    if int(np.sum(inliers)) < 2 * min_tags:
        return None
    rmse_px = float(np.sqrt(np.mean(err_px[inliers] ** 2)))
    return {
        'T_camera_board': t_cb,
        'n_tags': len(ids),
        'n_corners': int(len(obj_k)),
        'n_inliers': int(np.sum(inliers)),
        'rmse_px': rmse_px,
        'obj_points': obj_k[inliers],
        'obs_pixels': obs_k[inliers],
    }


# ---------------------------------------------------------------------------
# 两阶段 Hand-Eye 求解器（AX=XB 4 算法对比 + 12-DoF KB4 重投影精修）
# ---------------------------------------------------------------------------


@dataclass
class PoseObservation:
    pose_id: int
    T_base_flange: np.ndarray
    T_camera_board_pnp: np.ndarray
    obj_points: np.ndarray  # (M, 3) 标定板 3D 角点
    obs_pixels: np.ndarray  # (M, 2) 观测像素
    pnp_rmse_px: float
    n_tags: int
    window_jitter_px: float
    time_residual_s: float
    sample_image: np.ndarray | None = None


def _reprojection_residuals(
    observations: list[PoseObservation],
    camera: Kb4Camera,
    T_flange_camera: np.ndarray,
    T_base_board: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    T_camera_flange = invert_transform(T_flange_camera)
    per_pose_errors: list[np.ndarray] = []
    all_vecs: list[np.ndarray] = []
    for obs in observations:
        T_camera_board = T_camera_flange @ invert_transform(obs.T_base_flange) @ T_base_board
        p_cam = (T_camera_board[:3, :3] @ obs.obj_points.T).T + T_camera_board[:3, 3]
        uv = camera.project(p_cam)
        diff = uv - obs.obs_pixels
        bad = ~np.isfinite(diff) | (p_cam[:, 2:3] <= 0.01)
        diff = np.where(bad, 50.0, diff)
        all_vecs.append(diff.ravel())
        per_pose_errors.append(np.linalg.norm(diff, axis=1))
    return np.concatenate(all_vecs), per_pose_errors


def _assess_observability(
    observations: list[PoseObservation],
    jac: np.ndarray,
    *,
    rot_fail_sv: float = 0.015,
    rot_warn_sv: float = 0.06,
    jac_fail_sv: float = 0.005,
    jac_warn_sv: float = 0.02,
) -> dict[str, Any]:
    """评估有效姿态的旋转激励秩与 12-DoF BA 雅可比条件，拦截单轴不可观平移等退化情况。"""
    n_obs = len(observations)
    rots = np.stack([obs.T_base_flange[:3, :3] for obs in observations], axis=0)
    r_mean = np.mean(rots, axis=0)
    centered = (rots - r_mean).reshape(-1, 3) / max(1.0, float(np.sqrt(n_obs)))
    s_rot = np.linalg.svd(centered, compute_uv=False)
    rot_min_sv = float(s_rot[-1])
    rot_rank = int(np.sum(s_rot >= rot_fail_sv))

    j_mat = np.asarray(jac, dtype=np.float64)
    if j_mat.ndim != 2 or j_mat.shape[1] == 0:
        jac_min_sv = 0.0
        jac_rank = 0
        jac_cond = float('inf')
        n_cols = 12
    else:
        n_cols = int(j_mat.shape[1])
        col_norms = np.linalg.norm(j_mat, axis=0)
        nonzero_cols = col_norms > 1e-12
        zero_count = int(n_cols - np.sum(nonzero_cols))
        safe_norms = np.where(nonzero_cols, col_norms, 1.0)
        j_equil = j_mat / safe_norms
        s_jac = np.linalg.svd(j_equil, compute_uv=False)
        jac_min_sv = 0.0 if zero_count > 0 else float(s_jac[-1])
        jac_rank = int(max(0, int(np.sum(s_jac >= jac_fail_sv)) - zero_count))
        jac_cond = float(s_jac[0] / jac_min_sv) if jac_min_sv > 1e-15 else float('inf')

    reasons: list[str] = []
    status = 'PASS'
    if rot_rank < 3 or rot_min_sv < rot_fail_sv:
        status = 'FAIL'
        reasons.append(f'去均值旋转激励秩亏（rank={rot_rank}/3，σ_min={rot_min_sv:.4f} < {rot_fail_sv:g}）')
    elif rot_min_sv < rot_warn_sv:
        status = 'WARN'
        reasons.append(f'去均值旋转激励偏弱（σ_min={rot_min_sv:.4f} < {rot_warn_sv:g}）')

    if jac_rank < n_cols or jac_min_sv < jac_fail_sv:
        status = 'FAIL'
        reasons.append(f'BA 雅可比秩亏（rank={jac_rank}/{n_cols}，σ_min={jac_min_sv:.5f} < {jac_fail_sv:g}）')
    elif jac_min_sv < jac_warn_sv:
        if status == 'PASS':
            status = 'WARN'
        reasons.append(f'BA 雅可比接近奇异（σ_min={jac_min_sv:.5f} < {jac_warn_sv:g}）')

    return {
        'status': status,
        'n_poses': n_obs,
        'rotation_rank': rot_rank,
        'rotation_singular_values': [round(float(v), 5) for v in s_rot],
        'rotation_min_sv': round(rot_min_sv, 5),
        'jacobian_rank': jac_rank,
        'jacobian_cols': n_cols,
        'jacobian_min_sv': round(jac_min_sv, 6),
        'jacobian_cond': (round(jac_cond, 2) if math.isfinite(jac_cond) else None),
        'reasons': reasons,
    }


def solve_hand_eye(
    observations: list[PoseObservation],
    camera: Kb4Camera,
) -> dict[str, Any]:
    if len(observations) < 4:
        raise ValueError(f'有效 PnP 标定姿态不足（仅 {len(observations)} 个，至少需要 4 个）')

    R_g2b = [obs.T_base_flange[:3, :3] for obs in observations]
    t_g2b = [obs.T_base_flange[:3, 3].reshape(3, 1) for obs in observations]
    R_t2c = [obs.T_camera_board_pnp[:3, :3] for obs in observations]
    t_t2c = [obs.T_camera_board_pnp[:3, 3].reshape(3, 1) for obs in observations]

    methods = {
        'DANIILIDIS': cv2.CALIB_HAND_EYE_DANIILIDIS,
        'TSAI': cv2.CALIB_HAND_EYE_TSAI,
        'PARK': cv2.CALIB_HAND_EYE_PARK,
        'HORAUD': cv2.CALIB_HAND_EYE_HORAUD,
    }
    axxb_results: dict[str, dict[str, Any]] = {}
    best_init: tuple[float, str, np.ndarray, np.ndarray] | None = None

    for name, flag in methods.items():
        try:
            R_c2g, t_c2g = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=flag)
            T_fc = make_transform(R_c2g, t_c2g.reshape(3))
            T_wb_list = [obs.T_base_flange @ T_fc @ obs.T_camera_board_pnp for obs in observations]
            T_wb = average_transforms(T_wb_list)
            vec, _ = _reprojection_residuals(observations, camera, T_fc, T_wb)
            rmse = float(np.sqrt(np.mean(vec.reshape(-1, 2) ** 2) * 2.0))
            axxb_results[name] = {
                'T_flange_camera': T_fc,
                'T_base_board': T_wb,
                'init_reproj_rmse_px': rmse,
            }
            if best_init is None or rmse < best_init[0]:
                best_init = (rmse, name, T_fc, T_wb)
        except (cv2.error, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            axxb_results[name] = {'error': str(error)}

    if best_init is None:
        raise RuntimeError('所有 4 种 OpenCV AX=XB 手眼求解均失败，请检查姿态旋转多样性或坐标系方向')

    _, best_method_name, T_fc_init, T_wb_init = best_init

    # 计算 4 种 AX=XB 之间的一致性离散度（对照最优初值）
    method_comparison: dict[str, Any] = {}
    for name, entry in axxb_results.items():
        if 'error' in entry:
            method_comparison[name] = {'error': entry['error']}
            continue
        diff = transform_diff(entry['T_flange_camera'], T_fc_init)
        method_comparison[name] = {
            'init_reproj_rmse_px': round(entry['init_reproj_rmse_px'], 4),
            'diff_vs_best_mm': round(diff['translation_norm_mm'], 3),
            'diff_vs_best_deg': round(diff['rotation_diff_deg'], 3),
        }

    # 阶段 2：12-DoF 全角点 KB4 重投影非线性精修
    def _ba_residuals(params: np.ndarray) -> np.ndarray:
        T_fc = T_fc_init @ se3_exp(params[:6])
        T_wb = T_wb_init @ se3_exp(params[6:12])
        vec, _ = _reprojection_residuals(observations, camera, T_fc, T_wb)
        return vec

    opt = least_squares(_ba_residuals, np.zeros(12, dtype=np.float64), loss='soft_l1', f_scale=1.5, max_nfev=300)
    T_fc_opt = T_fc_init @ se3_exp(opt.x[:6])
    T_wb_opt = T_wb_init @ se3_exp(opt.x[6:12])
    observability = _assess_observability(observations, opt.jac)

    _, per_pose_errs = _reprojection_residuals(observations, camera, T_fc_opt, T_wb_opt)
    all_errs = np.concatenate(per_pose_errs)
    rmse_px = float(np.sqrt(np.mean(all_errs ** 2)))
    median_px = float(np.median(all_errs))
    p95_px = float(np.percentile(all_errs, 95))
    max_px = float(np.max(all_errs))

    # 闭环板位姿离散度：每帧 T_{W,F_i} T_{F,C} T_{C_i,B} 与平均 T_{W,B} 的偏差
    board_trans_errs_mm: list[float] = []
    board_rot_errs_deg: list[float] = []
    per_pose_report: list[dict[str, Any]] = []
    for obs, errs in zip(observations, per_pose_errs, strict=True):
        T_wb_i = obs.T_base_flange @ T_fc_opt @ obs.T_camera_board_pnp
        b_diff = transform_diff(T_wb_i, T_wb_opt)
        board_trans_errs_mm.append(b_diff['translation_norm_mm'])
        board_rot_errs_deg.append(b_diff['rotation_diff_deg'])
        per_pose_report.append(
            {
                'pose_id': obs.pose_id,
                'n_tags': obs.n_tags,
                'n_corners': int(len(errs)),
                'pnp_rmse_px': round(obs.pnp_rmse_px, 4),
                'reproj_rmse_px': round(float(np.sqrt(np.mean(errs ** 2))), 4),
                'reproj_max_px': round(float(np.max(errs)), 4),
                'loop_board_trans_mm': round(b_diff['translation_norm_mm'], 3),
                'loop_board_rot_deg': round(b_diff['rotation_diff_deg'], 3),
                'window_jitter_px': round(obs.window_jitter_px, 4),
                'time_residual_s': round(obs.time_residual_s, 3),
            }
        )

    # 留出法交叉验证（N >= 10 时均匀留出 20%，最多 5 个姿态；仅用训练集独立求初值，避免信息泄漏）
    cv_summary: dict[str, Any] | None = None
    if len(observations) >= 10:
        n_holdout = min(5, max(2, len(observations) // 5))
        holdout_idx = set(np.linspace(1, len(observations) - 2, n_holdout, dtype=int).tolist())
        train_obs = [obs for i, obs in enumerate(observations) if i not in holdout_idx]
        val_obs = [obs for i, obs in enumerate(observations) if i in holdout_idx]

        R_c2g_cv, t_c2g_cv = cv2.calibrateHandEye(
            [obs.T_base_flange[:3, :3] for obs in train_obs],
            [obs.T_base_flange[:3, 3].reshape(3, 1) for obs in train_obs],
            [obs.T_camera_board_pnp[:3, :3] for obs in train_obs],
            [obs.T_camera_board_pnp[:3, 3].reshape(3, 1) for obs in train_obs],
            method=methods[best_method_name],
        )
        T_fc_cv_init = make_transform(R_c2g_cv, t_c2g_cv.reshape(3))
        T_wb_cv_init = average_transforms(
            [obs.T_base_flange @ T_fc_cv_init @ obs.T_camera_board_pnp for obs in train_obs]
        )

        def _train_res(params: np.ndarray) -> np.ndarray:
            T_fc = T_fc_cv_init @ se3_exp(params[:6])
            T_wb = T_wb_cv_init @ se3_exp(params[6:12])
            vec, _ = _reprojection_residuals(train_obs, camera, T_fc, T_wb)
            return vec

        cv_opt = least_squares(_train_res, np.zeros(12, dtype=np.float64), loss='soft_l1', f_scale=1.5, max_nfev=200)
        T_fc_cv = T_fc_cv_init @ se3_exp(cv_opt.x[:6])
        T_wb_cv = T_wb_cv_init @ se3_exp(cv_opt.x[6:12])
        cv_observability = _assess_observability(train_obs, cv_opt.jac)
        _, val_errs_list = _reprojection_residuals(val_obs, camera, T_fc_cv, T_wb_cv)
        val_errs = np.concatenate(val_errs_list)
        cv_diff = transform_diff(T_fc_cv, T_fc_opt)
        cv_summary = {
            'holdout_pose_ids': [obs.pose_id for obs in val_obs],
            'holdout_reproj_rmse_px': round(float(np.sqrt(np.mean(val_errs ** 2))), 4),
            'holdout_reproj_p95_px': round(float(np.percentile(val_errs, 95)), 4),
            'param_shift_mm': round(cv_diff['translation_norm_mm'], 3),
            'param_shift_deg': round(cv_diff['rotation_diff_deg'], 3),
            'observability': cv_observability,
        }

    return {
        'T_flange_camera': T_fc_opt,
        'T_camera_flange': invert_transform(T_fc_opt),
        'T_base_board': T_wb_opt,
        'init_method': best_method_name,
        'init_reproj_rmse_px': round(best_init[0], 4),
        'axxb_comparison': method_comparison,
        'reproj_rmse_px': round(rmse_px, 4),
        'reproj_median_px': round(median_px, 4),
        'reproj_p95_px': round(p95_px, 4),
        'reproj_max_px': round(max_px, 4),
        'loop_board_trans_rms_mm': round(float(np.sqrt(np.mean(np.square(board_trans_errs_mm)))), 3),
        'loop_board_rot_rms_deg': round(float(np.sqrt(np.mean(np.square(board_rot_errs_deg)))), 3),
        'per_pose': per_pose_report,
        'observability': observability,
        'cross_validation': cv_summary,
        'ba_success': bool(opt.success),
        'ba_nfev': int(opt.nfev),
    }


# ---------------------------------------------------------------------------
# 产物生成、验收结论与可视化叠图
# ---------------------------------------------------------------------------


def _format_transform_block(transform: np.ndarray, *, description: str) -> dict[str, Any]:
    quat = Rotation.from_matrix(transform[:3, :3]).as_quat()  # xyzw
    return {
        'description': description,
        'R_rows': [[float(v) for v in row] for row in transform[:3, :3]],
        't_m': [float(v) for v in transform[:3, 3]],
        'quat_xyzw': [float(v) for v in quat],
    }


def build_flange_camera_payload(
    T_flange_camera: np.ndarray,
    T_camera_flange: np.ndarray,
    *,
    serial: str | None,
    arm: str | None = None,
    verdict: str = 'PASS',
    notes: list[str] | None = None,
    suggested_drop_poses: list[int] | None = None,
    inputs: dict[str, Any] | None = None,
    alignment: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    per_pose: list[dict[str, Any]] | None = None,
    overlays: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'status': 'MEASURED_HAND_EYE',
        'verdict': verdict,
        'units': 'metres',
        'camera_serial': serial,
        'camera_lens': 'front',
    }
    if arm in ('left', 'right'):
        payload['arm'] = arm
    payload['T_flange_camera'] = _format_transform_block(
        T_flange_camera,
        description='Pose of camera optical center in flange frame: p_flange = R @ p_camera + t',
    )
    payload['T_camera_flange'] = _format_transform_block(
        T_camera_flange,
        description='Pose of flange in camera optical center frame: p_camera = R @ p_flange + t',
    )
    if notes is not None:
        payload['notes'] = notes
    if suggested_drop_poses is not None:
        payload['suggested_drop_poses'] = suggested_drop_poses
    if inputs is not None:
        payload['inputs'] = inputs
    if alignment is not None:
        payload['alignment'] = alignment
    if metrics is not None:
        payload['metrics'] = metrics
    if per_pose is not None:
        payload['per_pose'] = per_pose
    if overlays is not None:
        payload['overlays'] = overlays
    return payload


def evaluate_verdict(solved: dict[str, Any]) -> tuple[str, list[str]]:
    """按 3D 闭环误差、留出法外参漂移和重投影 RMSE 综合给出 PASS/WARN/FAIL。

    面向 7 轴/人形臂（本体绝对定位底噪通常 1~3 mm）+ 近距鱼眼相机（~25~40 cm）：
    以 3D 闭环一致性和留出外参漂移为核心判据，重投影像素误差作为量级兜底。
    """
    notes: list[str] = []
    verdict = 'PASS'

    def _escalate(level: str) -> None:
        nonlocal verdict
        order = {'PASS': 0, 'WARN': 1, 'FAIL': 2}
        if order[level] > order[verdict]:
            verdict = level

    rmse = solved['reproj_rmse_px']
    if rmse > 6.0:
        _escalate('FAIL')
        notes.append(f'重投影 RMSE={rmse:.3f} px > 6.0 px（可能内参、tag_size_mm、姿态配对或坐标系有误）')
    elif rmse > 3.5:
        _escalate('WARN')
        notes.append(f'重投影 RMSE={rmse:.3f} px（> 3.5 px，建议检查高误差姿态或用 --drop-poses 剔除极端点后复核）')

    loop_mm = solved['loop_board_trans_rms_mm']
    if loop_mm > 5.0:
        _escalate('FAIL')
        notes.append(f'闭环标定板位置 RMS={loop_mm:.2f} mm > 5.0 mm')
    elif loop_mm > 3.0:
        _escalate('WARN')
        notes.append(f'闭环标定板位置 RMS={loop_mm:.2f} mm（> 3.0 mm，检查支架刚性或机械臂极限伸展位姿）')

    loop_deg = solved['loop_board_rot_rms_deg']
    if loop_deg > 2.0:
        _escalate('FAIL')
        notes.append(f'闭环标定板旋转 RMS={loop_deg:.3f} deg > 2.0 deg')
    elif loop_deg > 1.0:
        _escalate('WARN')
        notes.append(f'闭环标定板旋转 RMS={loop_deg:.3f} deg（> 1.0 deg）')

    obs_info = solved.get('observability')
    if isinstance(obs_info, dict):
        obs_status = obs_info.get('status')
        obs_reasons = '；'.join(obs_info.get('reasons') or [])
        if obs_status == 'FAIL':
            _escalate('FAIL')
            notes.append(f'姿态激励不足或平移不可观（{obs_reasons}）；请补录多轴倾斜旋转姿态后重标，拒绝安装')
        elif obs_status == 'WARN':
            _escalate('WARN')
            notes.append(f'姿态旋转激励接近退化（{obs_reasons}）；建议补录绕其他正交轴的转动以提升平移可观性')

    cv_info = solved.get('cross_validation')
    if cv_info:
        cv_obs = cv_info.get('observability')
        if isinstance(cv_obs, dict):
            cv_status = cv_obs.get('status')
            cv_reasons = '；'.join(cv_obs.get('reasons') or [])
            if cv_status == 'FAIL':
                _escalate('FAIL')
                notes.append(f'交叉验证训练子集存在秩亏或不可观分量（{cv_reasons}）；请增加多轴旋转覆盖')
            elif cv_status == 'WARN':
                _escalate('WARN')
                notes.append(f'交叉验证训练子集旋转激励接近退化（{cv_reasons}）；建议补录绕其他轴的转动')
        shift_mm = cv_info['param_shift_mm']
        shift_deg = cv_info['param_shift_deg']
        holdout_px = cv_info['holdout_reproj_rmse_px']
        if shift_mm > 5.0 or shift_deg > 2.0:
            _escalate('FAIL')
            notes.append(
                f'留出法外参漂移过大（{shift_mm:.2f} mm / {shift_deg:.3f} deg），存在过拟合或姿态激励不足'
            )
        elif shift_mm > 3.0 or shift_deg > 1.0:
            _escalate('WARN')
            notes.append(
                f'留出法外参漂移偏大（{shift_mm:.2f} mm / {shift_deg:.3f} deg），建议补充多角度姿态'
            )
        if holdout_px > 10.0:
            _escalate('FAIL')
            notes.append(f'留出法重投影 RMSE={holdout_px:.3f} px > 10.0 px，可能存在严重离群姿态或外参退化')
        elif holdout_px > 6.0:
            _escalate('WARN')
            notes.append(f'留出法重投影 RMSE={holdout_px:.3f} px（> 6.0 px，建议核查离群姿态）')

    return verdict, notes


def save_reprojection_overlays(
    observations: list[PoseObservation],
    camera: Kb4Camera,
    T_flange_camera: np.ndarray,
    T_base_board: np.ndarray,
    overlay_dir: Path,
    *,
    max_images: int = 8,
) -> list[str]:
    overlay_dir.mkdir(parents=True, exist_ok=True)
    T_cf = invert_transform(T_flange_camera)
    with_img = [obs for obs in observations if obs.sample_image is not None]
    if not with_img:
        return []
    indices = np.linspace(0, len(with_img) - 1, min(max_images, len(with_img)), dtype=int)
    saved: list[str] = []
    for idx in sorted(set(indices.tolist())):
        obs = with_img[idx]
        assert obs.sample_image is not None
        vis = cv2.cvtColor(obs.sample_image, cv2.COLOR_GRAY2BGR)
        T_cb = T_cf @ invert_transform(obs.T_base_flange) @ T_base_board
        p_cam = (T_cb[:3, :3] @ obs.obj_points.T).T + T_cb[:3, 3]
        proj = camera.project(p_cam)
        errs = np.linalg.norm(proj - obs.obs_pixels, axis=1)
        for (u_obs, v_obs), (u_pr, v_pr) in zip(obs.obs_pixels, proj, strict=True):
            if not (math.isfinite(u_pr) and math.isfinite(v_pr)):
                continue
            p0 = (int(round(u_obs)), int(round(v_obs)))
            p1 = (int(round(u_pr)), int(round(v_pr)))
            cv2.circle(vis, p0, 5, (0, 220, 0), 1, cv2.LINE_AA)
            cv2.drawMarker(vis, p1, (0, 0, 255), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
            # 10 倍放大残差线，方便肉眼看出方向性偏差
            p_amp = (int(round(u_obs + (u_pr - u_obs) * 10.0)), int(round(v_obs + (v_pr - v_obs) * 10.0)))
            cv2.line(vis, p0, p_amp, (0, 200, 255), 1, cv2.LINE_AA)
        rmse = float(np.sqrt(np.mean(errs ** 2)))
        cv2.putText(
            vis,
            f'pose_id={obs.pose_id}  tags={obs.n_tags}  RMSE={rmse:.3f}px  (green=obs, red=proj, yellow=10x err)',
            (24, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        out_path = overlay_dir / f'pose_{obs.pose_id:03d}.png'
        cv2.imwrite(str(out_path), vis)
        saved.append(str(out_path.name))
    return saved


def format_text_report(
    *,
    verdict: str,
    notes: list[str],
    serial: str | None,
    insv_path: Path,
    csv_path: Path,
    calib_path: Path,
    tag_size_mm: float,
    time_offset_s: float,
    solved: dict[str, Any],
    output_dir: Path,
    arm: str | None = None,
) -> str:
    T_fc = solved['T_flange_camera']
    T_cf = solved['T_camera_flange']
    q_fc = Rotation.from_matrix(T_fc[:3, :3]).as_quat()
    e_fc = Rotation.from_matrix(T_fc[:3, :3]).as_euler('xyz', degrees=True)
    q_cf = Rotation.from_matrix(T_cf[:3, :3]).as_quat()
    e_cf = Rotation.from_matrix(T_cf[:3, :3]).as_euler('xyz', degrees=True)

    lines = [
        f'================ 手眼标定验收报告（光心 ↔ 法兰）[{verdict}] ================',
        f'相机序列号     : {serial or "未知"}',
        f'输入录像       : {insv_path}',
        f'输入位姿 CSV   : {csv_path}',
        f'相机 KB4 内参  : {calib_path}',
        f'标定板单格边长 : {tag_size_mm:.2f} mm',
        f'时间对齐偏移   : video_s - csv_s = {time_offset_s:+.3f} s',
        f'有效标定姿态   : {len(solved["per_pose"])} 个',
        '',
        '--- 1. 核心精度指标 ---',
        f'AX=XB 最优初值 : {solved["init_method"]} (初值重投影 RMSE = {solved["init_reproj_rmse_px"]:.3f} px)',
        f'KB4 精修重投影 : RMSE = {solved["reproj_rmse_px"]:.3f} px | Median = {solved["reproj_median_px"]:.3f} px | '
        f'P95 = {solved["reproj_p95_px"]:.3f} px | Max = {solved["reproj_max_px"]:.3f} px',
        f'闭环标定板一致 : 平移 RMS = {solved["loop_board_trans_rms_mm"]:.2f} mm | '
        f'旋转 RMS = {solved["loop_board_rot_rms_deg"]:.3f} deg',
    ]
    cv_info = solved.get('cross_validation')
    if cv_info:
        lines.append(
            f'留出交叉验证   : 留出姿态 {cv_info["holdout_pose_ids"]} -> '
            f'RMSE = {cv_info["holdout_reproj_rmse_px"]:.3f} px (P95 = {cv_info["holdout_reproj_p95_px"]:.3f} px), '
            f'外参漂移 {cv_info["param_shift_mm"]:.2f} mm / {cv_info["param_shift_deg"]:.3f} deg'
        )
    lines.append('')
    lines.append('--- 2. 4 种 AX=XB 算法一致性对照 ---')
    for name, item in solved['axxb_comparison'].items():
        if 'error' in item:
            lines.append(f'  {name:10s} : 失败 ({item["error"]})')
        else:
            lines.append(
                f'  {name:10s} : 初值 RMSE = {item["init_reproj_rmse_px"]:6.3f} px | '
                f'相对最优初值差 {item["diff_vs_best_mm"]:6.2f} mm / {item["diff_vs_best_deg"]:5.2f} deg'
            )

    lines.append('')
    lines.append('--- 3. 标定结果（相机光心 ↔ 法兰）---')
    lines.append('常用换算（避免左右乘搞反）:')
    lines.append('  已知光心位姿求法兰位姿 : T_world_flange = T_world_camera @ T_camera_flange')
    lines.append('  已知法兰位姿求光心位姿 : T_world_camera = T_world_flange @ T_flange_camera')
    lines.append('')
    lines.append('T_flange_camera (光心在法兰系下，p_flange = R @ p_cam + t):')
    lines.append(f'  t (m)        : {[round(float(v), 6) for v in T_fc[:3, 3]]}')
    lines.append(f'  quat (xyzw)  : {[round(float(v), 6) for v in q_fc]}')
    lines.append(f'  euler xyz(°): {[round(float(v), 3) for v in e_fc]}')
    lines.append('T_camera_flange (法兰在光心系下，p_cam = R @ p_flange + t):')
    lines.append(f'  t (m)        : {[round(float(v), 6) for v in T_cf[:3, 3]]}')
    lines.append(f'  quat (xyzw)  : {[round(float(v), 6) for v in q_cf]}')
    lines.append(f'  euler xyz(°): {[round(float(v), 3) for v in e_cf]}')
    inferred_arm = 'left' if T_cf[0, 0] > 0.9 else ('right' if T_cf[0, 0] < -0.9 else None)
    if inferred_arm is not None:
        arm_cn = '左臂' if inferred_arm == 'left' else '右臂'
        lines.append(f'法兰朝向推断   : {arm_cn}法兰方向（R[0,0]={T_cf[0, 0]:+.3f}；安装时建议传 --arm {inferred_arm} 以便溯源）')

    outliers = detect_outlier_pose_ids(solved['per_pose'])
    extra_notes = list(notes)
    if arm and inferred_arm and arm != inferred_arm:
        extra_notes.append(
            f'命令行备注 --arm {arm} 与实测法兰朝向推断（{inferred_arm}，R[0,0]={T_cf[0, 0]:+.3f}）相反，请核对是否选错机械臂数据'
        )
    if extra_notes or outliers:
        lines.append('')
        lines.append('--- 4. 验收提醒 ---')
        for note in extra_notes:
            lines.append(f'  * {note}')
        if outliers:
            drop_str = ','.join(str(pid) for pid in outliers)
            lines.append(
                f'  * 检测到明显离群姿态 {outliers}，建议在 run.sh 中设置 DROP_POSES="{drop_str}"'
                f'（或追加 --drop-poses {drop_str}）重跑复核'
            )

    lines.append('')
    lines.append('--- 5. 逐姿态误差明细（按重投影 RMSE 降序）---')
    lines.append('  pose_id | tags | PnP_RMSE | BA_RMSE | Max_px | 板位置mm | 板角度deg | 窗抖动px | 时间残差s')
    for row in sorted(solved['per_pose'], key=lambda r: r['reproj_rmse_px'], reverse=True):
        lines.append(
            f'  {row["pose_id"]:7d} | {row["n_tags"]:4d} | {row["pnp_rmse_px"]:8.3f} | '
            f'{row["reproj_rmse_px"]:7.3f} | {row["reproj_max_px"]:6.2f} | '
            f'{row["loop_board_trans_mm"]:8.2f} | {row["loop_board_rot_deg"]:9.3f} | '
            f'{row["window_jitter_px"]:8.3f} | {row["time_residual_s"]:+9.3f}'
        )

    lines.append('')
    lines.append('--- 6. 输出产物 ---')
    lines.append(f'  外参与指标 JSON : {output_dir / "flange_camera.json"}')
    lines.append(f'  重投影叠图      : {output_dir / "overlays"}')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def detect_outlier_pose_ids(per_pose: list[dict[str, Any]]) -> list[int]:
    """找出重投影误差明显高于中位数的离群姿态，给出可直接复制的 --drop-poses 建议。"""
    if len(per_pose) < 6:
        return []
    rmses = np.array([float(row['reproj_rmse_px']) for row in per_pose], dtype=np.float64)
    med = float(np.median(rmses))
    thresh = max(1.5, 3.0 * med)
    flagged = [int(row['pose_id']) for row in per_pose if float(row['reproj_rmse_px']) > thresh]
    # 最多提示误差最大的前 3 个，且保证剩余姿态数 >= 4
    max_suggest = min(3, max(0, len(per_pose) - 4))
    if len(flagged) > max_suggest:
        ranked = sorted(per_pose, key=lambda r: float(r['reproj_rmse_px']), reverse=True)
        flagged = [int(r['pose_id']) for r in ranked[:max_suggest]]
    return sorted(flagged)


def resolve_io_paths(
    input_dir: Path,
    *,
    output: Path | None = None,
) -> tuple[Path, Path, Path]:
    """从单个目录自动发现唯一的 .insv 和 .csv，并在未指定 --output 时自动推导默认输出目录。"""
    folder = input_dir.expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f'数据目录不存在：{folder}')
    insvs = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == '.insv')
    if len(insvs) != 1:
        raise ValueError(f'目录 {folder} 中找到 {len(insvs)} 个 .insv 文件（需要恰好 1 个）')
    csvs = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == '.csv')
    if len(csvs) != 1:
        raise ValueError(f'目录 {folder} 中找到 {len(csvs)} 个 .csv 文件（需要恰好 1 个）')
    insv_resolved = insvs[0].resolve()
    csv_resolved = csvs[0].resolve()
    out_resolved = (
        output.expanduser().resolve()
        if output is not None
        else (folder / f'hand_eye_out_{insv_resolved.stem}')
    )
    return insv_resolved, csv_resolved, out_resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='calibrate_hand_eye.py',
        description='独立手眼标定工具（给定含 1 个 .insv 和 1 个 .csv 的目录 -> 光心 ↔ 法兰外参 flange_camera.json）',
    )
    parser.add_argument('input_dir', nargs='?', type=Path, default=None, help='放有 1 个 .insv 和 1 个 .csv 的数据目录')
    parser.add_argument('--default-input-dir', type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path, default=None, help='输出目录（留空默认输出到 <目录>/hand_eye_out_<录像名>）')
    parser.add_argument('--drop-poses', default='', help='可选：剔除离群姿态 pose_id，逗号分隔，如 3,15')
    parser.add_argument('--tag-size-mm', type=float, default=24.0, help='可选：标定板单格黑框边长 mm（默认 24.0）')
    parser.add_argument('--calib', type=Path, default=None, help='可选：显式指定相机 KB4 calibration.json（默认按序列号查注册表）')
    parser.add_argument('--arm', choices=('left', 'right'), default=None, help='可选备注：记录标定时的手别（left/right），仅作参考元数据；外参按相机序列号索引，与套件左右手解耦')
    parser.add_argument('--install', action='store_true', help='验收通过（PASS/WARN）后自动调用 umi-calib.sh install 登记到设备档案')
    return parser


def _install_to_registry(flange_json: Path, *, serial: str | None) -> int:
    """调用仓库根目录 umi-calib.sh install 登记手眼外参（保持本工具与 umi.* 解耦）。"""
    import subprocess

    calib_script = PROJECT_ROOT / 'umi-calib.sh'
    if not calib_script.is_file():
        print(f'[安装失败] 找不到 {calib_script}', file=sys.stderr)
        return 2
    cmd = ['bash', str(calib_script), 'install', str(flange_json)]
    if serial:
        cmd.extend(['--serial', serial])
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def _parse_drop_poses(raw: str) -> set[int]:
    if not raw.strip():
        return set()
    return {int(token.strip()) for token in raw.split(',') if token.strip()}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_dir = args.input_dir if args.input_dir is not None else args.default_input_dir
    if input_dir is None:
        parser.error('缺少必需参数：input_dir')
    try:
        insv_path, csv_path, out_dir = resolve_io_paths(input_dir, output=args.output)
    except ValueError as error:
        parser.error(str(error))

    drop_ids = _parse_drop_poses(args.drop_poses)
    poses = load_robot_poses_csv(csv_path, drop_pose_ids=drop_ids)
    imu = read_insv_imu_and_meta(insv_path)
    serial = imu['serial']
    calib_path = args.calib if args.calib is not None else discover_installed_front_calib(serial)
    camera = load_kb4_calibration(calib_path)
    pts3d, board_meta = load_aprilgrid_3d(DEFAULT_BOARD_LAYOUT, args.tag_size_mm)

    print(f'[1/5] 读取完成：相机 {serial or "未知"} ({camera.width}x{camera.height}) · CSV {len(poses)} 个姿态 · IMU {imu["n_samples"]} 点')

    windows = detect_static_windows(imu['t_s'], imu['acc'], imu['gyr'])
    time_offset_s, matched = match_poses_to_windows(poses, windows)
    med_tres = float(np.median([abs(m.center_residual_s) for m in matched]))
    max_out = max(
        max(0.0, m.window.start_s - m.predicted_video_s, m.predicted_video_s - m.window.end_s)
        for m in matched
    )
    if max_out <= 1e-6:
        align_desc = f'偏移 {time_offset_s:+.2f}s，全部落入窗内 · 中位中心残差 {med_tres:.2f}s'
    else:
        align_desc = f'偏移 {time_offset_s:+.2f}s，最大越界 {max_out:.2f}s · 中位中心残差 {med_tres:.2f}s'
    print(f'[2/5] 静止窗口对齐完成：检测到 {len(windows)} 段静止窗，匹配 {len(matched)} 个姿态（{align_desc}）')

    # 在每段静止窗内以预测采样时刻为中心（±1.5s，钳位到窗安全内侧）均匀抽 5 帧，
    # 避免片头/片尾超长静止窗把抽帧拉到远离采点时刻的位置。
    frames_per_window = 5
    sample_half_span_s = 1.5
    sample_times_per_win: list[list[float]] = []
    for item in matched:
        w = item.window
        pad = min(0.5, 0.25 * w.duration_s)
        safe_lo, safe_hi = w.start_s + pad, w.end_s - pad
        if safe_hi <= safe_lo:
            sample_times_per_win.append([w.center_s])
        else:
            anchor = min(max(item.predicted_video_s, safe_lo), safe_hi)
            t0 = max(safe_lo, anchor - sample_half_span_s)
            t1 = min(safe_hi, anchor + sample_half_span_s)
            if t1 <= t0:
                sample_times_per_win.append([anchor])
            else:
                sample_times_per_win.append(np.linspace(t0, t1, frames_per_window).tolist())

    decoded_windows = extract_front_frames_for_windows(insv_path, sample_times_per_win, camera)
    detector = AprilGridDetector(border_bits=board_meta['black_border_bits'], upscale=1.0)

    max_pnp_rmse = 5.0
    observations: list[PoseObservation] = []
    rejected_poses: list[dict[str, Any]] = []
    for item, frames in zip(matched, decoded_windows, strict=True):
        frame_dets = [detector.detect(gray) for _, gray in frames]
        merged_dets, jitter_px = aggregate_window_detections(frame_dets)
        pnp = solve_board_pnp_kb4(merged_dets, camera, pts3d)
        if pnp is None or pnp['rmse_px'] > max_pnp_rmse:
            reason = '可见标签不足或 PnP 失败' if pnp is None else f'单帧 PnP RMSE={pnp["rmse_px"]:.2f}px 超限'
            rejected_poses.append({'pose_id': item.pose.pose_id, 'reason': reason})
            continue
        mid_img = frames[len(frames) // 2][1] if frames else None
        observations.append(
            PoseObservation(
                pose_id=item.pose.pose_id,
                T_base_flange=item.pose.transform,
                T_camera_board_pnp=pnp['T_camera_board'],
                obj_points=pnp['obj_points'],
                obs_pixels=pnp['obs_pixels'],
                pnp_rmse_px=pnp['rmse_px'],
                n_tags=pnp['n_tags'],
                window_jitter_px=jitter_px,
                time_residual_s=item.center_residual_s,
                sample_image=mid_img,
            )
        )
    print(f'[3/5] AprilGrid 检测与 KB4 PnP 完成：有效 {len(observations)} 个姿态（跳过 {len(rejected_poses)} 个）')

    solved = solve_hand_eye(observations, camera)
    verdict, notes = evaluate_verdict(solved)
    suggested_drop_poses = detect_outlier_pose_ids(solved['per_pose'])
    print(f'[4/5] 手眼求解与 KB4 精修完成：RMSE={solved["reproj_rmse_px"]:.3f} px · 结论 [{verdict}]')

    out_dir.mkdir(parents=True, exist_ok=True)
    overlays = save_reprojection_overlays(
        observations,
        camera,
        solved['T_flange_camera'],
        solved['T_base_board'],
        out_dir / 'overlays',
    )
    flange_payload = build_flange_camera_payload(
        solved['T_flange_camera'],
        solved['T_camera_flange'],
        serial=serial,
        arm=args.arm,
        verdict=verdict,
        notes=notes,
        suggested_drop_poses=suggested_drop_poses,
        inputs={
            'insv': str(insv_path),
            'poses_csv': str(csv_path),
            'calib_json': str(calib_path.resolve()),
            'board_layout': str(DEFAULT_BOARD_LAYOUT.resolve()),
            'tag_size_mm': float(args.tag_size_mm),
            'drop_poses': sorted(drop_ids),
        },
        alignment={
            'time_offset_s': round(time_offset_s, 4),
            'detected_static_windows': len(windows),
            'matched_poses': len(matched),
            'used_poses': len(observations),
            'rejected_poses': rejected_poses,
        },
        metrics={
            'init_method': solved['init_method'],
            'init_reproj_rmse_px': solved['init_reproj_rmse_px'],
            'reproj_rmse_px': solved['reproj_rmse_px'],
            'reproj_median_px': solved['reproj_median_px'],
            'reproj_p95_px': solved['reproj_p95_px'],
            'reproj_max_px': solved['reproj_max_px'],
            'loop_board_trans_rms_mm': solved['loop_board_trans_rms_mm'],
            'loop_board_rot_rms_deg': solved['loop_board_rot_rms_deg'],
            'axxb_comparison': solved['axxb_comparison'],
            'observability': solved.get('observability'),
            'cross_validation': solved['cross_validation'],
        },
        per_pose=solved['per_pose'],
        overlays=overlays,
    )
    (out_dir / 'flange_camera.json').write_text(
        json.dumps(flange_payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

    report_text = format_text_report(
        verdict=verdict,
        notes=notes,
        serial=serial,
        insv_path=insv_path,
        csv_path=csv_path,
        calib_path=calib_path.resolve(),
        tag_size_mm=args.tag_size_mm,
        time_offset_s=time_offset_s,
        solved=solved,
        output_dir=out_dir,
        arm=args.arm,
    )
    (out_dir / 'report.txt').write_text(report_text, encoding='utf-8')
    print(f'[5/5] 已写入报告与外参文件：{out_dir}')
    print()
    print(report_text)
    if args.install:
        if verdict == 'FAIL':
            print('[跳过安装] 本次手眼标定结论为 FAIL，未自动登记到设备档案。', file=sys.stderr)
            return 2
        return _install_to_registry(out_dir / 'flange_camera.json', serial=serial)
    return 0 if verdict != 'FAIL' else 2


if __name__ == '__main__':
    raise SystemExit(main())
