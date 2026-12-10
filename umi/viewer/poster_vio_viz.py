"""Read-only 3D diagnostic layer for poster_vio episodes in the web viewer.

Keeps ``published/`` (the estimate layer) untouched while reading ``evidence/poster_vio/``
and frozen board/device assets to expose:
1. Individual poster ArUco marker quads on the 3D poster plane;
2. Per-keyframe active observation rays (rear lens -> poster tags, front lens -> cross-arm base_tag);
3. Retained vs. culled 3D natural feature landmarks (from ``landmarks.json`` on new runs,
   or reconstructed from ``numerical_inputs.npz`` + ``quality.json`` on historical runs).

Uses only the Python standard library so ``umi.viewer`` runs without NumPy or GTSAM.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import struct
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Callable

from umi.config import operational_settings as settings
from umi.infra.paths import PROJECT_ROOT
from umi.store.task_results import (
    is_published_arm,
    published_episode_arms,
    read_arm_settings,
    result_paths,
)

_BUILT_IN_POSTERS_ROOT = PROJECT_ROOT / 'hardware' / 'environment_poster'
_TRACK_POINT_RE = re.compile(r'^track_(front|rear)_(\d+)_initial_point_m$')
_MAX_LANDMARK_SPAN_M = 12.0
_DEFAULT_RAY_WINDOW_S = 0.065

_NPY_STRUCT_CODES = {
    '<f8': ('d', 8),
    '<f4': ('f', 4),
    '<i8': ('q', 8),
    '<i4': ('i', 4),
    '|b1': ('?', 1),
    '|u1': ('B', 1),
}


def _unavailable(note: str = '') -> dict:
    return dict(kind='umi_poster_vio_viz', schema_version=1, available=False, note=note)


def _is_finite_matrix4(matrix: object) -> bool:
    return (
        isinstance(matrix, list)
        and len(matrix) == 4
        and all(
            isinstance(row, list)
            and len(row) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in row)
            for row in matrix
        )
    )


def _transform_point(matrix: list[list[float]], point: list[float] | tuple[float, ...]) -> list[float]:
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    return [
        round(matrix[row][0] * x + matrix[row][1] * y + matrix[row][2] * z + matrix[row][3], 5)
        for row in range(3)
    ]


def _reshape_flat(flat: list, shape: tuple[int, ...]):
    if not shape:
        return flat[0] if flat else None
    if len(shape) == 1:
        return list(flat)
    stride = 1
    for dim in shape[1:]:
        stride *= dim
    return [_reshape_flat(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _decode_npy_bytes(raw: bytes):
    """Minimal pure-stdlib .npy reader for little-endian numeric/boolean arrays."""
    if len(raw) < 10 or raw[:6] != b'\x93NUMPY':
        raise ValueError('无效的 NPY 数据头')
    major = raw[6]
    if major == 1:
        header_len = struct.unpack_from('<H', raw, 8)[0]
        offset = 10
    elif major in (2, 3):
        header_len = struct.unpack_from('<I', raw, 8)[0]
        offset = 12
    else:
        raise ValueError(f'不支持的 NPY 版本：{major}')
    header = ast.literal_eval(raw[offset : offset + header_len].decode('latin1').strip())
    if header.get('fortran_order'):
        raise ValueError('不支持 Fortran 顺序的 NPY 数组')
    descr = str(header.get('descr', ''))
    shape = tuple(int(dim) for dim in header.get('shape', ()))
    spec = _NPY_STRUCT_CODES.get(descr)
    if spec is None:
        raise ValueError(f'不支持的 NPY 类型：{descr}')
    fmt_char, item_size = spec
    count = 1
    for dim in shape:
        count *= dim
    data_start = offset + header_len
    data_end = data_start + count * item_size
    if count == 0:
        return _reshape_flat([], shape) if len(shape) <= 1 else []
    values = list(struct.unpack(f'<{count}{fmt_char}', raw[data_start:data_end]))
    return _reshape_flat(values, shape)


@lru_cache(maxsize=8)
def _builtin_poster_catalog() -> dict[str, dict]:
    """Index built-in environment poster JSON files by sha256 and board_id."""
    by_key: dict[str, dict] = {}
    if not _BUILT_IN_POSTERS_ROOT.is_dir():
        return by_key
    for json_path in sorted(_BUILT_IN_POSTERS_ROOT.glob('poster_*/*.json')):
        try:
            raw = json_path.read_bytes()
            doc = json.loads(raw.decode('utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict) or doc.get('kind') != 'umi_tag_board':
            continue
        sha = hashlib.sha256(raw).hexdigest()
        by_key[f'sha:{sha}'] = doc
        board_id = doc.get('board_id')
        if isinstance(board_id, str) and board_id and f'id:{board_id}' not in by_key:
            by_key[f'id:{board_id}'] = doc
    return by_key


def _load_board_markers(evidence_dir: Path, inputs_doc: dict, manifest: dict, contains: Callable[[Path], bool]) -> dict[int, list[list[float]]]:
    """Return ``{tag_id: [[x, y, z] x 4]}`` in board coordinates when a layout JSON is available."""
    frozen = evidence_dir / 'devices' / 'environment_poster.json'
    doc = None
    if frozen.is_file() and contains(frozen):
        try:
            doc = json.loads(frozen.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            doc = None
    if doc is None:
        catalog = _builtin_poster_catalog()
        board_meta = inputs_doc.get('board') if isinstance(inputs_doc.get('board'), dict) else {}
        asset_hash = board_meta.get('asset_hash') or (
            (manifest.get('inputs') or {}).get('environment_tags') or {}
        ).get('asset_hash')
        if isinstance(asset_hash, str):
            doc = catalog.get(f'sha:{asset_hash}')
        if doc is None and isinstance(board_meta.get('board_id'), str):
            doc = catalog.get(f'id:{board_meta["board_id"]}')

    markers: dict[int, list[list[float]]] = {}
    if isinstance(doc, dict) and isinstance(doc.get('markers'), list):
        for entry in doc['markers']:
            if not isinstance(entry, dict) or not isinstance(entry.get('id'), int):
                continue
            corners = entry.get('corners_m')
            if (
                isinstance(corners, list)
                and len(corners) == 4
                and all(
                    isinstance(c, list)
                    and len(c) == 3
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in c)
                    for c in corners
                )
            ):
                markers[int(entry['id'])] = [[float(v) for v in c] for c in corners]
    return markers


def _center_key_xy(corners_4x3: list[list[float]]) -> tuple[int, int]:
    cx = sum(c[0] for c in corners_4x3) * 0.25
    cy = sum(c[1] for c in corners_4x3) * 0.25
    return round(cx * 10000), round(cy * 10000)


def _culled_tag_rows(arm_quality: dict) -> set[int]:
    removed: set[int] = set()
    refinement = arm_quality.get('refinement')
    if not isinstance(refinement, dict):
        return removed
    for round_rec in refinement.get('rounds') or ():
        if not isinstance(round_rec, dict) or not round_rec.get('applied'):
            continue
        for item in round_rec.get('removed') or ():
            if isinstance(item, dict) and item.get('kind') == 'tag' and isinstance(item.get('observation'), int):
                removed.add(int(item['observation']))
    return removed


def _base_tag_corners_imu(size_m: float, T_imu_base_tag: list[list[float]]) -> list[list[float]]:
    half = float(size_m) * 0.5
    local = ((-half, half, 0.0), (half, half, 0.0), (half, -half, 0.0), (-half, -half, 0.0))
    return [_transform_point(T_imu_base_tag, corner) for corner in local]


def _filter_and_transform_landmarks(
    points_board: list,
    T_output_board: list[list[float]],
    board_center_out: list[float],
) -> tuple[list[list[float]], int]:
    """Transform finite board-frame 3D landmarks into output coordinates, dropping far numerical outliers."""
    out: list[list[float]] = []
    cx, cy, cz = board_center_out
    max_r2 = _MAX_LANDMARK_SPAN_M * _MAX_LANDMARK_SPAN_M
    for pt in points_board:
        if (
            not isinstance(pt, (list, tuple))
            or len(pt) != 3
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pt)
        ):
            continue
        p_out = _transform_point(T_output_board, pt)
        dx, dy, dz = p_out[0] - cx, p_out[1] - cy, p_out[2] - cz
        if dx * dx + dy * dy + dz * dz <= max_r2:
            out.append(p_out)
    return out, len(out)


def _subsample(points: list[list[float]], budget: int) -> list[list[float]]:
    if budget <= 0 or len(points) <= budget:
        return points
    stride = max(1, (len(points) + budget - 1) // budget)
    return points[::stride]


def _board_center_out(manifest: dict, T_output_board: list[list[float]]) -> list[float]:
    sheet = ((manifest.get('inputs') or {}).get('environment_tags') or {}).get('sheet_size_m')
    if isinstance(sheet, list) and len(sheet) == 2 and all(isinstance(v, (int, float)) for v in sheet):
        return _transform_point(T_output_board, [float(sheet[0]) * 0.5, float(sheet[1]) * 0.5, 0.0])
    return [0.0, 0.0, 0.0]


def _read_optional_landmarks(vio_dir: Path, contains: Callable[[Path], bool]) -> dict | None:
    landmarks_path = vio_dir / 'landmarks.json'
    if not (landmarks_path.is_file() and contains(landmarks_path)):
        return None
    try:
        parsed = json.loads(landmarks_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if isinstance(parsed, dict) and parsed.get('kind') == 'umi_poster_vio_landmarks':
        return parsed
    return None


def _resolve_arm_timing_and_rear_offset(
    arm: str,
    arm_dir: Path,
    manifest: dict,
    clock_offsets: dict,
    sync_offsets: dict,
) -> tuple[float, list[float]]:
    try:
        arm_settings = read_arm_settings(arm_dir, manifest)
    except (OSError, ValueError, KeyError, TypeError):
        arm_settings = {}
    measurements = arm_settings.get('measurements') or {}
    rear_meas = measurements.get('rear') or {}
    front_meas = measurements.get('front') or {}
    rear_p = rear_meas.get('p')
    rear_offset_imu = (
        [round(float(v), 5) for v in rear_p]
        if isinstance(rear_p, list)
        and len(rear_p) == 3
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in rear_p)
        else [0.0, 0.0, 0.0]
    )
    if arm in clock_offsets and isinstance(clock_offsets[arm], (int, float)) and math.isfinite(clock_offsets[arm]):
        clock_offset_s = float(clock_offsets[arm])
    else:
        front_off_s = float(front_meas.get('cam_time_offset_ns', 0)) * 1e-9
        clock_offset_s = float(sync_offsets.get(arm, 0.0)) - front_off_s
    return clock_offset_s, rear_offset_imu


def _parse_arm_npz(
    npz_path: Path,
    *,
    arm_quality: dict,
    clock_offset_s: float,
    load_seed_landmarks: bool,
    retained_track_keys: set[tuple[str, int]],
    markers_board: dict[int, list[list[float]]],
    id_by_center: dict[tuple[int, int], int],
    fallback_id_counter: list[int],
    observed_tag_ids: set[int],
    retained_board_all: list,
    culled_board_all: list,
) -> dict[float, list[int]]:
    poster_epochs_map: dict[float, list[int]] = {}
    with zipfile.ZipFile(npz_path, 'r') as archive:
        names = set(archive.namelist())
        times_s = _decode_npy_bytes(archive.read('times_s.npy')) if 'times_s.npy' in names else []
        tag_indices = _decode_npy_bytes(archive.read('tag_indices.npy')) if 'tag_indices.npy' in names else []
        board_pts = _decode_npy_bytes(archive.read('board_points_m.npy')) if 'board_points_m.npy' in names else []
        holdout = _decode_npy_bytes(archive.read('tag_holdout_mask.npy')) if 'tag_holdout_mask.npy' in names else None
        init_mask = _decode_npy_bytes(archive.read('tag_initialization_mask.npy')) if 'tag_initialization_mask.npy' in names else None
        single_mask = _decode_npy_bytes(archive.read('single_tag_factor_mask.npy')) if 'single_tag_factor_mask.npy' in names else None

        culled_rows = _culled_tag_rows(arm_quality)
        n_obs = min(len(tag_indices), len(board_pts))
        for row in range(n_obs):
            if row in culled_rows:
                continue
            if holdout is not None and row < len(holdout) and bool(holdout[row]):
                continue
            if init_mask is not None and row < len(init_mask):
                ok = bool(init_mask[row]) or (
                    single_mask is not None and row < len(single_mask) and bool(single_mask[row])
                )
                if not ok:
                    continue
            node_idx = int(tag_indices[row])
            if not (0 <= node_idx < len(times_s)):
                continue
            corners = board_pts[row]
            ckey = _center_key_xy(corners)
            tag_id = id_by_center.get(ckey)
            if tag_id is None:
                tag_id = fallback_id_counter[0]
                fallback_id_counter[0] -= 1
                id_by_center[ckey] = tag_id
                markers_board[tag_id] = [[float(v) for v in c] for c in corners]
            observed_tag_ids.add(tag_id)
            t_ep = round(float(times_s[node_idx]) + clock_offset_s, 6)
            bucket = poster_epochs_map.setdefault(t_ep, [])
            if tag_id not in bucket:
                bucket.append(tag_id)

        if load_seed_landmarks:
            for member in sorted(names):
                if not member.endswith('.npy'):
                    continue
                match = _TRACK_POINT_RE.match(member[:-4])
                if not match:
                    continue
                cam_name, track_id_str = match.group(1), match.group(2)
                pt = _decode_npy_bytes(archive.read(member))
                if isinstance(pt, list) and len(pt) == 3:
                    target = retained_board_all if (cam_name, int(track_id_str)) in retained_track_keys else culled_board_all
                    target.append(pt)
    return poster_epochs_map


def _extract_arm_base_tag(
    arm: str,
    arm_quality: dict,
    base_specs: dict,
    *,
    active_arms: list[str],
    include_cross_epochs: bool,
    clock_offset_s: float,
) -> tuple[dict | None, list[list]]:
    base_info = arm_quality.get('base_tag') if isinstance(arm_quality.get('base_tag'), dict) else {}
    corrections = base_info.get('corrections') if isinstance(base_info.get('corrections'), dict) else {}
    T_imu_bt = corrections.get('T_imu_base_tag_optimized') or corrections.get('T_imu_base_tag_initial')
    spec = base_specs.get(arm) if isinstance(base_specs.get(arm), dict) else {}
    base_tag_record = None
    if _is_finite_matrix4(T_imu_bt) and isinstance(spec.get('size_m'), (int, float)) and spec['size_m'] > 0:
        base_tag_record = dict(
            id=int(spec.get('id', -1)),
            size_m=round(float(spec['size_m']), 4),
            corners_imu_m=_base_tag_corners_imu(float(spec['size_m']), T_imu_bt),
        )

    cross_epochs: list[list] = []
    if include_cross_epochs:
        for obs in base_info.get('observations') or ():
            if not isinstance(obs, dict) or obs.get('status') != 'used':
                continue
            observer = obs.get('observer')
            owner = obs.get('owner')
            imu_t = obs.get('imu_time_s')
            if (
                observer == arm
                and owner in active_arms
                and owner != observer
                and isinstance(imu_t, (int, float))
                and math.isfinite(imu_t)
            ):
                cross_epochs.append([round(float(imu_t) + clock_offset_s, 6), observer, owner])
    return base_tag_record, cross_epochs


def _build_poster_tags_payload(
    markers_board: dict[int, list[list[float]]],
    observed_tag_ids: set[int],
    T_output_board: list[list[float]],
) -> list[dict]:
    poster_tags_out = []
    for tag_id in sorted(markers_board):
        corners_out = [_transform_point(T_output_board, c) for c in markers_board[tag_id]]
        center_out = [round(sum(c[axis] for c in corners_out) * 0.25, 5) for axis in range(3)]
        poster_tags_out.append(
            dict(
                id=int(tag_id),
                corners=corners_out,
                center=center_out,
                observed=(tag_id in observed_tag_ids),
            )
        )
    return poster_tags_out


def load(directory: Path, contains: Callable[[Path], bool]) -> dict:
    """Load 3D poster_vio diagnostics for an episode or published single-arm directory."""
    if is_published_arm(directory):
        paths = result_paths(directory.resolve().parent)
        requested_arms: tuple[str, ...] | None = (directory.resolve().name,)
    else:
        paths = result_paths(directory)
        requested_arms = None

    if not paths.manifest.is_file() or not contains(paths.manifest):
        return _unavailable('未找到任务发布清单。')

    try:
        manifest = json.loads(paths.manifest.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return _unavailable('任务发布清单读取失败。')

    coords = manifest.get('coordinates') or {}
    if coords.get('backend') != 'poster_vio' or coords.get('scope') != 'task_poster':
        return _unavailable('当前结果不由 poster_vio 生成。')

    T_output_board = coords.get('T_output_board')
    if not _is_finite_matrix4(T_output_board):
        return _unavailable('缺少有效的海报输出变换矩阵。')

    vio_dir = paths.evidence / 'poster_vio'
    quality_path = vio_dir / 'quality.json'
    inputs_path = vio_dir / 'inputs.json'
    if not (quality_path.is_file() and inputs_path.is_file() and contains(quality_path) and contains(inputs_path)):
        return _unavailable('未保留 poster_vio 诊断证据。')

    try:
        quality_doc = json.loads(quality_path.read_text(encoding='utf-8'))
        inputs_doc = json.loads(inputs_path.read_text(encoding='utf-8'))
        episode_arms = published_episode_arms(paths, manifest)
    except (OSError, ValueError, KeyError, TypeError):
        return _unavailable('poster_vio 诊断文件格式无效。')

    active_arms = [
        arm for arm in ('left', 'right')
        if arm in episode_arms and (requested_arms is None or arm in requested_arms)
    ]
    if not active_arms:
        return _unavailable('未找到已发布的手臂轨迹。')

    markers_board = _load_board_markers(paths.evidence, inputs_doc, manifest, contains)
    id_by_center = {_center_key_xy(corners): tag_id for tag_id, corners in markers_board.items()}
    fallback_id_counter = [-1]
    board_center_out = _board_center_out(manifest, T_output_board)
    clock_offsets = inputs_doc.get('clock_offsets_s') if isinstance(inputs_doc.get('clock_offsets_s'), dict) else {}
    sync_offsets = ((manifest.get('synchronization') or {}).get('offsets_s')) or {}
    base_specs = inputs_doc.get('base_tag_specs') if isinstance(inputs_doc.get('base_tag_specs'), dict) else {}
    landmarks_doc = _read_optional_landmarks(vio_dir, contains)

    observed_tag_ids: set[int] = set()
    retained_board_all: list = []
    culled_board_all: list = []
    arms_payload: dict[str, dict] = {}
    cross_epochs: list[list] = []

    for arm in active_arms:
        arm_quality = (quality_doc.get('arms') or {}).get(arm) or {}
        clock_offset_s, rear_offset_imu = _resolve_arm_timing_and_rear_offset(
            arm, episode_arms[arm], manifest, clock_offsets, sync_offsets
        )
        retained_track_keys = {
            (str(item['key'][0]), int(item['key'][1]))
            for item in arm_quality.get('natural_residuals') or ()
            if isinstance(item, dict) and isinstance(item.get('key'), list) and len(item['key']) == 2
        }
        has_arm_landmarks_json = (
            landmarks_doc is not None and isinstance((landmarks_doc.get('arms') or {}).get(arm), dict)
        )
        if has_arm_landmarks_json:
            arm_lm = landmarks_doc['arms'][arm]
            retained_board_all.extend(arm_lm.get('retained_board_m') or ())
            culled_board_all.extend(arm_lm.get('culled_board_m') or ())

        poster_epochs_map: dict[float, list[int]] = {}
        npz_path = vio_dir / arm / 'numerical_inputs.npz'
        if npz_path.is_file() and contains(npz_path):
            try:
                poster_epochs_map = _parse_arm_npz(
                    npz_path,
                    arm_quality=arm_quality,
                    clock_offset_s=clock_offset_s,
                    load_seed_landmarks=not has_arm_landmarks_json,
                    retained_track_keys=retained_track_keys,
                    markers_board=markers_board,
                    id_by_center=id_by_center,
                    fallback_id_counter=fallback_id_counter,
                    observed_tag_ids=observed_tag_ids,
                    retained_board_all=retained_board_all,
                    culled_board_all=culled_board_all,
                )
            except (OSError, ValueError, KeyError, zipfile.BadZipFile, struct.error):
                poster_epochs_map = {}

        base_tag_record, arm_cross_epochs = _extract_arm_base_tag(
            arm,
            arm_quality,
            base_specs,
            active_arms=active_arms,
            include_cross_epochs=(requested_arms is None),
            clock_offset_s=clock_offset_s,
        )
        cross_epochs.extend(arm_cross_epochs)
        arms_payload[arm] = dict(
            rear_offset_imu_m=rear_offset_imu,
            poster_epochs=[[t_ep, sorted(ids)] for t_ep, ids in sorted(poster_epochs_map.items())],
            base_tag=base_tag_record,
        )

    cross_epochs.sort(key=lambda item: item[0])
    retained_out, retained_total = _filter_and_transform_landmarks(retained_board_all, T_output_board, board_center_out)
    culled_out, culled_total = _filter_and_transform_landmarks(culled_board_all, T_output_board, board_center_out)
    budget = int(settings.values('viewer')['map_max_points'])

    return dict(
        kind='umi_poster_vio_viz',
        schema_version=1,
        available=True,
        ray_window_s=_DEFAULT_RAY_WINDOW_S,
        poster_tags=_build_poster_tags_payload(markers_board, observed_tag_ids, T_output_board),
        landmarks=dict(
            retained=_subsample(retained_out, budget),
            culled=_subsample(culled_out, max(1000, budget // 4)),
            retained_count=retained_total,
            culled_count=culled_total,
            source='optimized' if landmarks_doc is not None else 'triangulated_seed',
        ),
        arms=arms_payload,
        cross_base_epochs=cross_epochs,
    )
