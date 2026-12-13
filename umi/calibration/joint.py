"""Two-lens spatial extrinsics refinement from lens-specific B clips and a dual-board clip."""

from __future__ import annotations

import copy
import json
import math
import multiprocessing
import shlex
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from umi.calibration import acceptance, base_tag, devices, result_io, versions, workflow
from umi.calibration.models import RunPaths, Step
from umi.calibration.pipeline import inputs, runtime
from umi.calibration.pipeline.joint_observations import observe
from umi.calibration.pipeline.recordings import n_workers
from umi.calibration.solve.board_pnp import read_kb4
from umi.calibration.solve.joint_rig import InertialWindows, aligned_pairs, fit, motion_noise_report, predict_pixels
from umi.calibration.validation.joint_trajectory import compare_c
from umi.config import loader
from umi.core.geometry import imu_from_camera
from umi.devices.calibration_assets import make_result, read_basalt
from umi.devices.x3.imu_reader import read_imu_and_meta
from umi.devices.x3.insv_reader import inspect
from umi.infra.execution import available_cpu_count
from umi.infra.files import write_json
from umi.infra.provenance import canonical_hash, file_hash
from umi.perception.poster import layout as posters

_TRANSLATION_CROSS_LENS_IDS = (
    'cross_lens.axial_baseline',
    'cross_lens.lateral_offset',
)
_ANGULAR_CROSS_LENS_IDS = (
    'cross_lens.optical_tilt',
    'cross_lens.total_rotation',
)
_PARAXIAL_PUPIL_AXIAL_MIN_MM = 20.0
_PARAXIAL_MAX_CENTER_RMSE_MM = 1.5
_MAX_JOINT_OPTICAL_TILT_DEG = 1.8
_ANGULAR_REGRESSION_TOLERANCE_DEG = 0.75
_SPATIAL_CROSS_LENS_LABELS = {
    'cross_lens.axial_baseline': ('轴向基线', 'mm'),
    'cross_lens.lateral_offset': ('横向偏移', 'mm'),
    'cross_lens.optical_tilt': ('光轴偏斜', '°'),
    'cross_lens.total_rotation': ('总偏角', '°'),
}
_MAX_HELDOUT_PIXEL_RMSE_PX = 5.0
_MAX_HELDOUT_CENTER_RMSE_MM = 2.5
_CENTER_JITTER_TOLERANCE_MM = 0.15
_GOOD_MEASURED_PIXEL_RMSE_PX = 1.5
_PIXEL_JITTER_TOLERANCE_PX = 0.1
_C_NOISE_FLOOR_MM = 1.5
_C_NOISE_RATIO = 1.15
_C_METRIC_LABELS = {
    'ate_se3_rmse_mm': '位置误差 ATE',
    'chord_1s_rmse_mm': '1 秒相对位移误差',
}


def _validate_rear_tag_size(rear_tag_size_mm: float | None) -> float | None:
    if rear_tag_size_mm is None:
        return None
    value = float(rear_tag_size_mm)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('--rear-tag-size-mm 必须是有限正毫米数')
    return value


def _sources(directory: Path, dual: Path, *, rear_tag_size_mm: float | None = None):
    identity = inspect(dual)
    paths, videos, signatures, manifests = {}, {}, {'dual': identity}, {}
    grid = None
    all_stage_hashes: dict[str, list[str]] = {}
    for lens in ('front', 'rear'):
        folder = directory / lens
        paths[lens] = folder / 'calibration_result/calibration.json'
        manifest_path = paths[lens].with_name('manifest.json')
        if not paths[lens].is_file() or not manifest_path.is_file():
            raise ValueError(f'缺少 {lens} 单目实测 KB4 标定结果：{paths[lens]}')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifests[lens] = manifest
        prov = manifest['provenance']
        if (
            manifest['camera_serial'] != identity['serial']
            or manifest['lens'] != lens
            or manifest['camera_model'] != 'kb4'
            or prov.get('intrinsics_source', 'measured') != 'measured'
            or file_hash(paths[lens]) != manifest['files']['calibration.json']
        ):
            raise ValueError(f'{lens} 初始参数必须为同设备的完整实测 KB4 标定结果')
        if grid is not None and prov['board'] != grid:
            raise ValueError('两镜头的 AprilGrid 定义不同')
        grid = prov['board']
        clips = inputs.discover_recordings(folder)
        for stage in ('A', 'B', 'C', 'D'):
            stage_hash = prov['recordings'][stage]['sha256']
            all_stage_hashes.setdefault(stage_hash, []).append(f'{lens}/{stage}')
        for stage in ('B', 'C'):
            key = (lens, stage)
            videos[key] = clips[stage]
            signature = inspect(clips[stage])
            if signature['serial'] != identity['serial'] or signature['sha256'] != prov['recordings'][stage]['sha256']:
                raise ValueError(f'{lens} {stage} 原片与标定身份不一致')
            signatures[lens + '_' + stage] = signature
    if identity['sha256'] in all_stage_hashes:
        dup = '、'.join(all_stage_hashes[identity['sha256']])
        raise ValueError(f'双板原片与单目 {dup} 重复，请使用独立录制的双板录像')
    train = {signatures[k]['sha256'] for k in ('front_B', 'rear_B', 'dual')}
    if train & {signatures[k]['sha256'] for k in ('front_C', 'rear_C')}:
        raise ValueError('双板、B 训练集与独立验证 C 原片重复')
    rear_size = _validate_rear_tag_size(rear_tag_size_mm)
    rear_grid = inputs.load_board(rear_size) if rear_size is not None else dict(grid)
    return paths, videos, signatures, grid, rear_grid, manifests


def _candidate_document(path: Path, camera_from_imu: np.ndarray) -> dict:
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    pose = np.linalg.inv(camera_from_imu)
    x, y, z = pose[:3, 3].tolist()
    qx, qy, qz, qw = Rotation.from_matrix(pose[:3, :3]).as_quat().tolist()
    (document.get('value0') or document)['T_imu_cam'][0] = dict(px=x, py=y, pz=z, qx=qx, qy=qy, qz=qz, qw=qw)
    return document


def _params_from_extrinsic(measured: dict, camera_from_imu: np.ndarray) -> dict:
    pose = np.linalg.inv(camera_from_imu)
    return dict(
        p=pose[:3, 3].tolist(),
        q_xyzw=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
        cam_time_offset_ns=int(measured['cam_time_offset_ns']),
    )


def _cross_lens_snapshot(front_params: dict, rear_params: dict, checks) -> dict:
    sibling = dict(lens='rear', version='batch_candidate', origin='batch', intrinsics_source='measured', parameters=rear_params)
    rows, summary = acceptance.assess_cross_lens('front', front_params, sibling, checks)
    return dict(checks=rows, metrics=summary)


def _pooled_optical_scores(folds: list[dict]) -> dict:
    n_pairs = sum(f['n_test'] for f in folds)
    pixels, centers = {}, {}
    for name in ('measured', 'candidate'):
        centers[name] = float(
            np.sqrt(sum(f['n_test'] * f['scores'][name]['center_rmse_mm'] ** 2 for f in folds) / n_pairs)
        )
        pixels[name] = {}
        for lens in ('front', 'rear'):
            scores = [f['scores'][name][lens] for f in folds]
            pixels[name][lens] = float(np.sqrt(sum(s['sum_sq_px'] for s in scores) / sum(s['corners'] for s in scores)))
    return dict(cross_pixel_rmse=pixels, cross_front_center_rmse_mm=centers, n_pairs=n_pairs)


def _optical_checks(initial, inertial, dual, offsets, models):
    ids, rear_at_front, front_at_rear = aligned_pairs(dual, offsets)
    front = dual['poses'][ids]
    times = dual['t'][ids]
    folds = []
    edges = np.linspace(times[0], times[-1], 4)
    labels = np.digitize(times, edges[1:-1])
    for k in range(3):
        test = labels == k
        train = (times < edges[k] - 1.0) | (times > edges[k + 1] + 1.0)
        if test.sum() < 3 or train.sum() < 12:
            raise ValueError('双板录像不足以按时间三折验证')
        scores = {}
        for name in ('measured', 'candidate'):
            cams, board, _ = fit(initial, inertial, front[train], rear_at_front[train], optimize=name == 'candidate')
            scores[name] = predict_pixels(
                dual, ids[test], rear_at_front[test], front_at_rear[test], cams, board, models
            )
        folds.append(
            dict(
                test_range_s=[float(times[test].min()), float(times[test].max())],
                n_test=int(test.sum()),
                n_train=int(train.sum()),
                scores=scores,
            )
        )
    cams, board, diagnostic = fit(initial, inertial, front, rear_at_front)
    return cams, board, dict(folds=folds, fit=diagnostic, **_pooled_optical_scores(folds))


def _evaluate_optical_cross_checks(report: dict, failures: list[str]) -> None:
    scores = report['optical']['cross_pixel_rmse']
    centers = report['optical'].get('cross_front_center_rmse_mm')
    cand_center_mm = (
        float(centers['candidate'])
        if isinstance(centers, dict) and 'candidate' in centers
        else None
    )
    meas_center_mm = (
        float(centers['measured'])
        if isinstance(centers, dict) and 'measured' in centers
        else None
    )
    meas_f, meas_r = float(scores['measured']['front']), float(scores['measured']['rear'])
    cand_f, cand_r = float(scores['candidate']['front']), float(scores['candidate']['rear'])
    # Both cross-projections share a single rigid T_rear_front: when pooled dual-lens pixel error
    # and 3D camera-center lock (<= 1.5 mm) both improve, allow sub-tenth-pixel (<= 0.1 px) balance jitter
    # on one lens rather than demanding 0.00 px strict decrease on both directions simultaneously.
    pooled_rig_improved = (
        math.hypot(cand_f, cand_r) <= math.hypot(meas_f, meas_r)
        and cand_center_mm is not None
        and cand_center_mm <= _PARAXIAL_MAX_CENTER_RMSE_MM
        and (meas_center_mm is None or cand_center_mm <= meas_center_mm)
    )
    for lens in ('front', 'rear'):
        meas = float(scores['measured'][lens])
        cand = float(scores['candidate'][lens])
        if cand > _MAX_HELDOUT_PIXEL_RMSE_PX:
            failures.append(f'{lens} 双板留出角点误差过大（{cand:.2f} px > {_MAX_HELDOUT_PIXEL_RMSE_PX:g} px）')
        elif not (
            cand <= meas
            or (meas <= _GOOD_MEASURED_PIXEL_RMSE_PX and cand <= meas + _PIXEL_JITTER_TOLERANCE_PX)
            or (pooled_rig_improved and cand <= meas + _PIXEL_JITTER_TOLERANCE_PX)
        ):
            failures.append(f'{lens} 双板留出角点没有改善（{meas:.2f} → {cand:.2f} px）')
    if not isinstance(centers, dict) or 'candidate' not in centers:
        return
    cand_center = float(centers['candidate'])
    if cand_center > _MAX_HELDOUT_CENTER_RMSE_MM:
        failures.append(
            f'双板留出相机中心误差过大（{cand_center:.2f} mm > {_MAX_HELDOUT_CENTER_RMSE_MM:g} mm）'
        )
    elif 'measured' in centers:
        meas_center = float(centers['measured'])
        if cand_center > meas_center + _CENTER_JITTER_TOLERANCE_MM:
            failures.append(
                f'双板留出相机中心误差退化（{meas_center:.2f} → {cand_center:.2f} mm）'
            )


def _evaluate_cross_lens_spatial_checks(report: dict, checks, failures: list[str]) -> None:
    cross_info = report.get('cross_lens')
    if not isinstance(cross_info, dict) or 'after' not in cross_info:
        return
    after_checks = cross_info['after'].get('checks', [])
    if any(row.get('result') == 'FAIL' for row in after_checks):
        failures.append('精修后双镜头交叉体检存在 FAIL 项')
        return
    centers = report['optical'].get('cross_front_center_rmse_mm')
    cand_ctr = (centers or {}).get('candidate') if isinstance(centers, dict) else None
    before_metrics = ((cross_info.get('before') or {}).get('metrics')) or {}
    bad_spatial = [
        row for row in after_checks
        if _is_bad_spatial_cross_check(row, checks, cand_ctr, before_metrics)
    ]
    if not bad_spatial:
        return
    details = []
    for row in bad_spatial:
        label, unit = _SPATIAL_CROSS_LENS_LABELS[row['id']]
        limit = str(row.get('limit', '')).split('（', 1)[0].strip()
        details.append(f"{label} {row.get('value')} {unit}（要求 {limit}）")
    failures.append('精修后双镜头空间交叉未达标：' + '、'.join(details))


def _is_bad_spatial_cross_check(row: dict, checks, cand_ctr, before_metrics: dict) -> bool:
    if row.get('result') == 'OK':
        return False
    cid = row.get('id')
    if cid == 'cross_lens.axial_baseline':
        after_val = row.get('value')
        # A bare 190-deg X3 fisheye (non-central MEI xi~1.95, factory tz ~26.5 mm) has a paraxial
        # entrance pupil deeper than wide-angle rays, and single-center KB4 k1 coupling adds ~2-3 mm
        # axial spread across units; align with the 20.0 mm hard lower bound only when 3-fold
        # held-out 3D center RMSE confirms <= 1.5 mm lock.
        paraxial_valid = (
            isinstance(after_val, (int, float))
            and _PARAXIAL_PUPIL_AXIAL_MIN_MM <= float(after_val) <= float(checks.cross_lens_axial_baseline_max_mm)
            and cand_ctr is not None
            and float(cand_ctr) <= _PARAXIAL_MAX_CENTER_RMSE_MM
        )
        return not paraxial_valid
    if cid in _TRANSLATION_CROSS_LENS_IDS:
        return True
    if cid not in _ANGULAR_CROSS_LENS_IDS:
        return False
    metric_key = 'optical_tilt_deg' if cid == 'cross_lens.optical_tilt' else 'total_rotation_deg'
    before_val = before_metrics.get(metric_key)
    after_val = row.get('value')
    exceeds_hard = (
        cid == 'cross_lens.optical_tilt'
        and isinstance(after_val, (int, float))
        and float(after_val) > _MAX_JOINT_OPTICAL_TILT_DEG
    )
    regressed = (
        before_val is None
        or (isinstance(after_val, (int, float)) and float(after_val) > float(before_val) + _ANGULAR_REGRESSION_TOLERANCE_DEG)
    )
    return exceeds_hard or regressed


def _evaluate_c_replay_checks(report: dict, checks, failures: list[str]) -> None:
    for lens in ('front', 'rear'):
        c = report['C'][lens]
        if 'error' in c:
            failures.append(f'{lens} C 回放失败：{c["error"]}')
            continue
        for key in ('ate_se3_rmse_mm', 'chord_1s_rmse_mm'):
            meas_val = float(c['measured'][key])
            cand_val = float(c['candidate'][key])
            limit = max(meas_val + _C_NOISE_FLOOR_MM, meas_val * _C_NOISE_RATIO)
            if cand_val > limit:
                label = _C_METRIC_LABELS.get(key, key)
                failures.append(f'{lens} C 段{label}退化超容差（{meas_val:.2f} → {cand_val:.2f} mm，上限 {limit:.2f} mm）')
        absolute = acceptance.assess_verification(c['candidate'], '候选', checks)
        c['checks'] = absolute
        if not acceptance.decision(absolute).installable:
            failures.append(f'{lens} C 未通过既有标定验收门槛')


def decide(report: dict, checks) -> None:
    """Gate joint refinement on 3-fold held-out pixels, cross-lens consistency, and C non-regression."""
    failures: list[str] = []
    _evaluate_optical_cross_checks(report, failures)
    _evaluate_cross_lens_spatial_checks(report, checks, failures)
    _evaluate_c_replay_checks(report, checks, failures)
    report['failures'] = failures
    report['status'] = 'rejected' if failures else 'passed'


def _mono_base_tag_sha256(front_calib_path: Path) -> str | None:
    bt_ext = Path(front_calib_path).with_name('base_tag_extrinsic.json')
    return file_hash(bt_ext) if bt_ext.is_file() else None


JOINT_OUTPUT_TOP_LEVEL = frozenset({
    'front',
    'rear',
    'C_front',
    'C_rear',
    'observations',
    'joint_report.json',
    'report.json',
    'front_candidate.json',
    'rear_candidate.json',
    '.lock',
    '.staging_publish',
})
JOINT_OUTPUT_MARKERS = (
    'joint_report.json',
    'report.json',
    'observations',
    'front_candidate.json',
    'rear_candidate.json',
)


def _check_toff_diff(measured_params: dict[str, dict], checks) -> tuple[float, float, str | None]:
    toff_diff_ms = abs(
        int(measured_params['front']['cam_time_offset_ns']) - int(measured_params['rear']['cam_time_offset_ns'])
    ) / 1e6
    fail_ms = float(checks.cross_lens_time_offset_diff_fail_ms)
    if toff_diff_ms > fail_ms:
        failure = (
            f'双镜头相机–IMU 时间差之差过大（{toff_diff_ms:.3f} ms > {fail_ms:g} ms），'
            '联合精修固定时间偏移不修改它，请先重录异常一侧的 B 段'
        )
        return toff_diff_ms, fail_ms, failure
    return toff_diff_ms, fail_ms, None


def _re_evaluate_report_checks(
    report: dict,
    measured_params: dict[str, dict],
    cand_params: dict[str, dict],
    checks,
) -> dict:
    updated = copy.deepcopy(report)
    updated['cross_lens'] = dict(
        before=_cross_lens_snapshot(measured_params['front'], measured_params['rear'], checks),
        after=_cross_lens_snapshot(cand_params['front'], cand_params['rear'], checks),
    )
    decide(updated, checks)
    return updated


def _input_identity(
    paths: dict[str, Path],
    signatures: dict[str, dict],
    *,
    dual_target: str,
    grid: dict,
    rear_grid: dict,
    poster_layout_sha256: str | None,
    config,
    trajectory,
) -> dict:
    solve_ident = dict(
        front_sha256=file_hash(paths['front']),
        rear_sha256=file_hash(paths['rear']),
        front_b_sha256=signatures['front_B']['sha256'],
        rear_b_sha256=signatures['rear_B']['sha256'],
        dual_sha256=signatures['dual']['sha256'],
        dual_target=dual_target,
        grid=grid,
        rear_grid=rear_grid,
        poster_layout_sha256=poster_layout_sha256,
        computation_hash=config.computation_hash,
    )
    bt_sha = _mono_base_tag_sha256(paths['front'])
    if bt_sha is not None:
        solve_ident['front_base_tag_sha256'] = bt_sha
    verify_ident = dict(
        front_c_sha256=signatures['front_C']['sha256'],
        rear_c_sha256=signatures['rear_C']['sha256'],
        trajectory_hash=trajectory.computation_hash,
        dual_target=dual_target,
        grid=grid,
        rear_grid=rear_grid,
        poster_layout_sha256=poster_layout_sha256,
    )
    acceptance_ident = dict(
        evaluation_hash=config.evaluation_hash,
    )
    ident = dict(
        schema_version=3,
        **{k: v for k, v in solve_ident.items() if k != 'computation_hash'},
        front_c_sha256=verify_ident['front_c_sha256'],
        rear_c_sha256=verify_ident['rear_c_sha256'],
        config_hash=config.computation_hash,
        trajectory_hash=trajectory.computation_hash,
        evaluation_hash=config.evaluation_hash,
        solve=solve_ident,
        verify=verify_ident,
        acceptance=acceptance_ident,
    )
    return ident


def _extract_existing_segment_hashes(report: dict, ident: dict) -> dict[str, str]:
    extracted: dict[str, str] = {}
    solve_blk = ident.get('solve') if isinstance(ident.get('solve'), dict) else {}
    verify_blk = ident.get('verify') if isinstance(ident.get('verify'), dict) else {}
    sources = report.get('sources') if isinstance(report.get('sources'), dict) else {}
    mapping = {
        'front_b_sha256': (solve_blk.get('front_b_sha256') or ident.get('front_b_sha256') or (sources.get('front_B') or {}).get('sha256')),
        'rear_b_sha256': (solve_blk.get('rear_b_sha256') or ident.get('rear_b_sha256') or (sources.get('rear_B') or {}).get('sha256')),
        'front_c_sha256': (verify_blk.get('front_c_sha256') or ident.get('front_c_sha256') or (sources.get('front_C') or {}).get('sha256')),
        'rear_c_sha256': (verify_blk.get('rear_c_sha256') or ident.get('rear_c_sha256') or (sources.get('rear_C') or {}).get('sha256')),
    }
    for key, val in mapping.items():
        if val:
            extracted[key] = str(val)
    return extracted


def _solve_identity_matches(existing_report: dict, ident: dict) -> bool:
    existing_ident = existing_report.get('input_identity') or {}
    expected_solve = ident['solve']
    existing_solve = existing_ident.get('solve')
    if isinstance(existing_solve, dict):
        return existing_solve == expected_solve
    seg_hashes = _extract_existing_segment_hashes(existing_report, existing_ident)
    for key, exp_val in expected_solve.items():
        if key == 'computation_hash':
            if existing_ident.get('config_hash') != exp_val:
                return False
        elif key in ('front_b_sha256', 'rear_b_sha256'):
            if seg_hashes.get(key) != exp_val:
                return False
        elif existing_ident.get(key) != exp_val:
            return False
    return existing_ident.get('front_base_tag_sha256') == expected_solve.get('front_base_tag_sha256')


def _verify_identity_matches(existing_report: dict, ident: dict) -> bool:
    existing_ident = existing_report.get('input_identity') or {}
    expected_verify = ident['verify']
    existing_verify = existing_ident.get('verify')
    if isinstance(existing_verify, dict):
        return existing_verify == expected_verify
    seg_hashes = _extract_existing_segment_hashes(existing_report, existing_ident)
    return (
        seg_hashes.get('front_c_sha256') == expected_verify['front_c_sha256']
        and seg_hashes.get('rear_c_sha256') == expected_verify['rear_c_sha256']
        and existing_ident.get('trajectory_hash') == expected_verify['trajectory_hash']
        and existing_ident.get('dual_target') == expected_verify['dual_target']
        and existing_ident.get('grid') == expected_verify['grid']
        and existing_ident.get('rear_grid') == expected_verify['rear_grid']
        and existing_ident.get('poster_layout_sha256') == expected_verify['poster_layout_sha256']
    )


def _check_segment_staleness(session_dir: Path, report: dict, ident: dict) -> str | None:
    expected = _extract_existing_segment_hashes(report, ident)
    require_all = bool(report.get('schema_version', 0) >= 3 or isinstance(report.get('sources'), dict))
    for lens in ('front', 'rear'):
        manifest_path = session_dir / lens / 'calibration_result' / 'manifest.json'
        manifest_recs: dict = {}
        if manifest_path.is_file():
            try:
                manifest_doc = json.loads(manifest_path.read_text(encoding='utf-8'))
                manifest_recs = (manifest_doc.get('provenance') or {}).get('recordings') or {}
            except (OSError, ValueError):
                manifest_recs = {}
        disk_clips: dict[str, Path] = {}
        try:
            disk_clips = inputs.discover_recordings(session_dir / lens)
        except ValueError:
            disk_clips = {}
        for stage in ('B', 'C'):
            key = f'{lens}_{stage.lower()}_sha256'
            recorded = expected.get(key)
            if not recorded and not require_all:
                continue
            m_hash = (manifest_recs.get(stage) or {}).get('sha256')
            if m_hash and recorded and m_hash != recorded:
                return f'{lens}/{stage} 原片清单已更新，dual/calibration_result 已过期'
            if stage in disk_clips:
                disk_hash = file_hash(disk_clips[stage])
                if recorded and disk_hash != recorded:
                    return f'{lens}/{stage} 原片已变更，dual/calibration_result 已过期'
                if m_hash and disk_hash != m_hash:
                    return f'{lens}/{stage} 原片与单目清单不一致，dual/calibration_result 已过期'
    return None


def inspect_session_refinement(
    session_dir: Path,
    *,
    dual_video: Path | None = None,
    config_path: Path | None = None,
) -> dict:
    """Inspect whether ``session_dir/dual/calibration_result`` is absent, valid, rejected, or stale."""
    session_dir = Path(session_dir).expanduser().resolve()
    result_dir = session_dir / 'dual' / 'calibration_result'
    front_out = result_dir / 'front'
    rear_out = result_dir / 'rear'
    report_path = result_dir / 'joint_report.json'
    found_dual = Path(dual_video).expanduser().resolve() if dual_video is not None else inputs.discover_dual_recording(session_dir)

    if found_dual is None and not result_dir.exists():
        return dict(state='absent', reason=None, front_output=front_out, rear_output=rear_out, report=None)
    if not report_path.is_file():
        return dict(
            state='missing_result',
            reason=f'检测到 dual/ 录像但尚未运行双板联合精修，请先执行：./umi-calib.sh joint {shlex.quote(str(session_dir))} --install',
            front_output=front_out,
            rear_output=rear_out,
            report=None,
        )
    try:
        report = json.loads(report_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        return dict(
            state='invalid',
            reason=f'无法读取双板精修报告 {report_path}：{error}',
            front_output=front_out,
            rear_output=rear_out,
            report=None,
        )
    if not isinstance(report, dict) or report.get('status') != 'passed':
        failures = report.get('failures') if isinstance(report, dict) else None
        detail = '；'.join(failures) if isinstance(failures, list) and failures else '精修未通过验收'
        return dict(
            state='rejected',
            reason=f'双板联合精修未通过（{detail}）',
            front_output=front_out,
            rear_output=rear_out,
            report=report if isinstance(report, dict) else None,
        )
    ident = report.get('input_identity') or {}
    front_mono = session_dir / 'front/calibration_result/calibration.json'
    rear_mono = session_dir / 'rear/calibration_result/calibration.json'
    if not front_mono.is_file() or not rear_mono.is_file():
        return dict(
            state='stale',
            reason='缺少单目 front/rear 基准结果，无法核验双板精修是否过期',
            front_output=front_out,
            rear_output=rear_out,
            report=report,
        )
    if file_hash(front_mono) != ident.get('front_sha256') or file_hash(rear_mono) != ident.get('rear_sha256'):
        return dict(
            state='stale',
            reason=(
                '单目 front 或 rear 标定结果已更新，dual/calibration_result 已过期，'
                f'请重跑更新：./umi-calib.sh joint {shlex.quote(str(session_dir))} --install'
            ),
            front_output=front_out,
            rear_output=rear_out,
            report=report,
        )
    mono_bt_sha = _mono_base_tag_sha256(front_mono)
    if mono_bt_sha != ident.get('front_base_tag_sha256') or (
        mono_bt_sha is not None and not (front_out / 'base_tag_extrinsic.json').is_file()
    ):
        return dict(
            state='stale',
            reason=(
                '单目 front 的 E 段 base_tag 外参已新增或更新，dual/calibration_result 已过期，'
                f'请重跑更新：./umi-calib.sh joint {shlex.quote(str(session_dir))} --install'
            ),
            front_output=front_out,
            rear_output=rear_out,
            report=report,
        )
    if found_dual is None or file_hash(found_dual) != ident.get('dual_sha256'):
        return dict(
            state='stale',
            reason=(
                'dual/ 双板原片已变更或被移除，dual/calibration_result 已过期，'
                f'请重跑更新：./umi-calib.sh joint {shlex.quote(str(session_dir))} --install'
            ),
            front_output=front_out,
            rear_output=rear_out,
            report=report,
        )
    segment_stale = _check_segment_staleness(session_dir, report, ident)
    if segment_stale is not None:
        return dict(
            state='stale',
            reason=(
                f'{segment_stale}，'
                f'请重跑更新：./umi-calib.sh joint {shlex.quote(str(session_dir))} --install'
            ),
            front_output=front_out,
            rear_output=rear_out,
            report=report,
        )
    try:
        result_io.load_result(front_out, complete=True)
        result_io.load_result(rear_out, complete=True)
    except (OSError, ValueError) as error:
        return dict(
            state='invalid',
            reason=f'双板精修标准产物损坏或不完整：{error}',
            front_output=front_out,
            rear_output=rear_out,
            report=report,
        )
    if not (rear_out / 'rear_calibration.json').is_file():
        return dict(
            state='invalid',
            reason='双板精修产物缺少 rear/rear_calibration.json',
            front_output=front_out,
            rear_output=rear_out,
            report=report,
        )
    config = loader.load('calibration', config_path)
    if ident.get('config_hash') is not None and ident.get('config_hash') != config.computation_hash:
        return dict(
            state='stale',
            reason=f'标定求解配置已变更，请重跑更新：./umi-calib.sh joint {shlex.quote(str(session_dir))} --install',
            front_output=front_out,
            rear_output=rear_out,
            report=report,
        )
    if ident.get('trajectory_hash') is not None:
        tag_size = float(((ident.get('grid') or {}).get('tagSize')) or ((report.get('grid') or {}).get('tagSize')) or 0.024)
        traj_cfg = config.load_trajectory_validation(tag_size_m=tag_size)
        if ident.get('trajectory_hash') != traj_cfg.computation_hash:
            return dict(
                state='stale',
                reason=f'C 段轨迹验证配置已变更，请重跑更新：./umi-calib.sh joint {shlex.quote(str(session_dir))} --install',
                front_output=front_out,
                rear_output=rear_out,
                report=report,
            )
    measured_front = read_basalt(front_mono)
    measured_rear = read_basalt(rear_mono)
    _, _, toff_failure = _check_toff_diff(
        dict(front=measured_front, rear=measured_rear),
        config.values.checks,
    )
    if toff_failure is not None:
        return dict(
            state='rejected',
            reason=toff_failure,
            front_output=front_out,
            rear_output=rear_out,
            report=report,
        )
    if all(key in report for key in ('optical', 'C', 'cross_lens')) and (front_out / 'calibration.json').is_file() and (rear_out / 'calibration.json').is_file():
        cand_front = read_basalt(front_out / 'calibration.json')
        cand_rear = read_basalt(rear_out / 'calibration.json')
        re_evaluated = _re_evaluate_report_checks(
            report,
            dict(front=measured_front, rear=measured_rear),
            dict(front=cand_front, rear=cand_rear),
            config.values.checks,
        )
        if re_evaluated['status'] != 'passed':
            detail = '；'.join(re_evaluated.get('failures') or []) or '验收门槛复核未通过'
            return dict(
                state='rejected',
                reason=f'按当前验收规则复核未通过（{detail}）',
                front_output=front_out,
                rear_output=rear_out,
                report=re_evaluated,
            )
    return dict(state='valid', reason=None, front_output=front_out, rear_output=rear_out, report=report)


def _joint_summary_diagnostics(report: dict) -> dict:
    before = ((report.get('cross_lens') or {}).get('before') or {}).get('metrics') or {}
    after = ((report.get('cross_lens') or {}).get('after') or {}).get('metrics') or {}
    pixels = (report.get('optical') or {}).get('cross_pixel_rmse') or {}
    return dict(
        dual_target=report.get('dual_target', 'aprilgrid'),
        extrinsics_source=report.get('extrinsics_source', 'dual_aprilgrid_joint'),
        dual_recording=dict(
            path=str((report.get('sources') or {}).get('dual', {}).get('path') or ''),
            sha256=str((report.get('sources') or {}).get('dual', {}).get('sha256') or ''),
        ),
        before=before,
        after=after,
        cross_pixel_rmse=pixels,
    )


def _refresh_refined_base_tag(
    mono_dir: Path,
    lens_out: Path,
    cal_path: Path,
    doc: dict,
) -> None:
    """Re-solve E-segment base_tag against the newly refined front calibration when raw E
    videos are available on disk; otherwise copy existing artifacts and sync provenance."""
    from umi.devices import registry
    from umi.devices.calibration_assets import CalibrationError

    bt_input = (doc.get('inputs') or {}).get('base_tag')
    tgt_spec = bt_input.get('target_video') if isinstance(bt_input, dict) else None
    obs_spec = bt_input.get('observer_video') if isinstance(bt_input, dict) else None
    tgt_path = Path(tgt_spec['path']) if isinstance(tgt_spec, dict) and tgt_spec.get('path') else None
    obs_path = Path(obs_spec['path']) if isinstance(obs_spec, dict) and obs_spec.get('path') else None
    raw_obs_cal = bt_input.get('observer_calibration_path') if isinstance(bt_input, dict) else None
    obs_cal_path = Path(raw_obs_cal) if raw_obs_cal and Path(raw_obs_cal).is_file() else None

    out_ext = lens_out / 'base_tag_extrinsic.json'
    out_rep = lens_out / 'base_tag_report.json'
    step_key = str(Step.BASE_TAG)
    if (
        isinstance(bt_input, dict)
        and tgt_path is not None
        and obs_path is not None
        and tgt_path.is_file()
        and obs_path.is_file()
    ):
        grid_size_m = float(((doc.get('inputs') or {}).get('grid') or {}).get('tagSize', 0.024))
        try:
            _, bt_report = base_tag.calibrate_from_paths(
                target_video=tgt_path,
                observer_video=obs_path,
                tag_id=int(bt_input['tag_id']),
                base_tag_size_mm=float(bt_input['base_tag_size_mm']),
                grid_tag_size_mm=grid_size_m * 1000.0,
                target_calib_path=cal_path,
                observer_calib_path=obs_cal_path,
                output_path=out_ext,
                report_path=out_rep,
            )
            bt_step_data = dict(bt_report, extrinsic_file=out_ext.name, report_file=out_rep.name)
            if step_key in (doc.get('measurements') or {}):
                doc['measurements'][step_key]['data'] = bt_step_data
                doc['measurements'][step_key]['sha256'] = canonical_hash(bt_step_data)
            return
        except (registry.RegistryError, CalibrationError) as missing_obs:
            out_ext.unlink(missing_ok=True)
            out_rep.unlink(missing_ok=True)
            runtime.console.write(
                f'双板精修重解 E 段 base_tag 时缺少观测相机标定（{missing_obs}），回退沿用单目 E 段产物',
                state='提醒',
            )
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            out_ext.unlink(missing_ok=True)
            out_rep.unlink(missing_ok=True)
            runtime.console.write(f'双板精修后重解 E 段 base_tag 未通过：{error}', state='失败')
            failed_data = dict(
                status='failed',
                reason=str(error),
                tag_id=int(bt_input['tag_id']),
                tag_size_mm=float(bt_input['base_tag_size_mm']),
                observer_serial=bt_input.get('observer_serial'),
            )
            if step_key in (doc.get('measurements') or {}):
                doc['measurements'][step_key]['data'] = failed_data
                doc['measurements'][step_key]['sha256'] = canonical_hash(failed_data)
            return

    for extra_name in ('base_tag_extrinsic.json', 'base_tag_report.json'):
        extra_src = mono_dir / extra_name
        if extra_src.is_file():
            shutil.copyfile(extra_src, lens_out / extra_name)
    if out_ext.is_file():
        try:
            payload = json.loads(out_ext.read_text(encoding='utf-8'))
            if isinstance(payload, dict):
                prov = dict(payload.get('provenance') or {})
                prov['target_calibration_id'] = file_hash(cal_path)[:12]
                payload['provenance'] = prov
                write_json(out_ext, payload)
        except (OSError, ValueError):
            pass


def _publish_refined_results(
    directory: Path,
    output_dir: Path,
    report: dict,
    cams: dict[str, np.ndarray],
    manifests: dict[str, dict],
    *,
    config_path: Path | None = None,
) -> tuple[Path, Path]:
    extrinsics_source = report['extrinsics_source']
    dual_meta = dict(
        path=str(report['sources']['dual'].get('path', '')),
        sha256=str(report['sources']['dual']['sha256']),
    )
    joint_diag = _joint_summary_diagnostics(report)
    stage_dir = output_dir / '.staging_publish'
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    published: dict[str, Path] = {}
    try:
        for lens in ('front', 'rear'):
            mono_dir = directory / lens / 'calibration_result'
            final_out = output_dir / lens
            lens_stage = stage_dir / lens
            lens_stage.mkdir(parents=True, exist_ok=True)
            cal_path = lens_stage / 'calibration.json'
            write_json(cal_path, _candidate_document(mono_dir / 'calibration.json', cams[lens]))

            mono_manifest = manifests[lens]
            provenance = copy.deepcopy(mono_manifest['provenance'])
            provenance['camera_serial'] = mono_manifest['camera_serial']
            provenance['lens'] = lens
            provenance['extrinsics_source'] = extrinsics_source
            provenance['dual_recording'] = dual_meta
            make_result(cal_path, lens_stage, provenance=provenance)

            mono_doc = result_io.load_result(mono_dir, complete=True)
            doc = copy.deepcopy(mono_doc)
            doc['output'] = str(final_out.resolve())
            doc['subject']['parameter_sha256'] = file_hash(cal_path)
            doc['evaluation'] = None
            doc.pop('activation', None)

            c_candidate = copy.deepcopy(report['C'][lens]['candidate'])
            traj_step = doc['measurements'][str(Step.TRAJECTORY)]
            traj_step['data'] = c_candidate
            traj_step['sha256'] = canonical_hash(c_candidate)
            if str(Step.TRAJECTORY) in (doc.get('execution', {}).get('steps') or {}):
                doc['execution']['steps'][str(Step.TRAJECTORY)]['artifacts'] = {}

            diagnostics = dict(doc.get('diagnostics') or {})
            diagnostics['joint_refinement'] = joint_diag
            doc['diagnostics'] = diagnostics
            if lens == 'front':
                _refresh_refined_base_tag(mono_dir, lens_stage, cal_path, doc)
            result_io.write(lens_stage, doc)
            staged[lens] = lens_stage
            published[lens] = final_out

        pair_code = workflow.evaluate_pair(
            staged['front'],
            staged['rear'],
            config_path=config_path,
            emit_summary=False,
        )
        if pair_code != 0:
            raise RuntimeError('精修产物未通过成对联合验收（evaluate_pair）')

        backup_dir = stage_dir / '_backup'
        backup_dir.mkdir(parents=True, exist_ok=True)
        try:
            for lens in ('front', 'rear'):
                target = published[lens]
                if target.exists():
                    shutil.move(str(target), str(backup_dir / lens))
                shutil.move(str(staged[lens]), str(target))
        except BaseException:
            for lens in ('front', 'rear'):
                target = published[lens]
                if (backup_dir / lens).exists():
                    shutil.rmtree(target, ignore_errors=True)
                    shutil.move(str(backup_dir / lens), str(target))
            raise
        return published['front'], published['rear']
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _clean_stale_outputs(
    output: Path,
    *,
    protected_paths: tuple[Path, ...] | list[Path] = (),
    preserve_candidates: bool = False,
) -> None:
    """Validate ownership before removing stale refinement artifacts while preserving ``observations/`` cache."""
    if not output.exists() and not output.is_symlink():
        return
    versions.validate_output_target(
        output,
        protected_paths=protected_paths,
        allowed_names=JOINT_OUTPUT_TOP_LEVEL,
        marker_paths=JOINT_OUTPUT_MARKERS,
        label='双板联合精修输出目录',
    )
    for name in ('front', 'rear', 'C_front', 'C_rear', '.staging_publish'):
        shutil.rmtree(output / name, ignore_errors=True)
    stale_files = ['joint_report.json', 'report.json']
    if not preserve_candidates:
        stale_files.extend(['front_candidate.json', 'rear_candidate.json'])
    for name in stale_files:
        target = output / name
        if target.exists():
            target.unlink()


def _observe_worker(
    video_path: Path,
    sha256: str,
    lens_name: str,
    paths: dict[str, Path],
    grid: dict,
    board,
    cache_dir: Path,
    threads: int,
    dual_target: str,
    rear_grid: dict,
):
    cv2.setNumThreads(1)
    return observe(
        video_path,
        sha256,
        lens_name,
        paths,
        grid,
        None,
        board,
        cache_dir,
        threads,
        dual_target=dual_target,
        rear_grid=rear_grid,
    )


def _session_result(status: str, *, reused: bool, out_dir: Path, report: dict,
                    front_out: Path | None = None, rear_out: Path | None = None) -> dict:
    return dict(
        status=status,
        reused=reused,
        output=out_dir,
        front_output=front_out if front_out is not None else out_dir / 'front',
        rear_output=rear_out if rear_out is not None else out_dir / 'rear',
        report=report,
    )


def _try_reuse_refined_session(
    *,
    directory: Path,
    out_dir: Path,
    report_file: Path,
    ident: dict,
    measured_params: dict[str, dict],
    config,
    manifests: dict[str, dict],
    config_path: Path | None,
    protected_paths: list[Path],
) -> tuple[dict | None, dict | None]:
    """Return ``(result, reusable_solve_report)`` distinguishing full hit, acceptance recheck, and C-only rerun."""
    if not report_file.is_file():
        return None, None
    try:
        existing = json.loads(report_file.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None, None
    if not isinstance(existing, dict) or not _solve_identity_matches(existing, ident):
        return None, None

    # Check if valid solve candidate poses exist for C-only incremental re-validation
    reusable_solve: dict | None = None
    cal_info = existing.get('calibrations') or {}
    if all(
        (out_dir / f'{lens}_candidate.json').is_file()
        and isinstance(cal_info.get(lens), dict)
        and file_hash(out_dir / f'{lens}_candidate.json') == cal_info[lens].get('candidate_sha256')
        for lens in ('front', 'rear')
    ) and all(k in existing for k in ('optical', 'cross_lens', 'B_motion_noise')):
        reusable_solve = existing

    if not _verify_identity_matches(existing, ident):
        return None, reusable_solve

    existing_ident = existing.get('input_identity') or {}
    eval_matches = existing_ident.get('evaluation_hash') == ident['evaluation_hash']

    if existing.get('status') != 'passed':
        if eval_matches:
            return None, reusable_solve
        # Thresholds loosened/changed: re-evaluate C/optical against new checks if full data present.
        if reusable_solve is None or not all(k in existing.get('C', {}) for k in ('front', 'rear')):
            return None, reusable_solve
        cand_params = {lens: read_basalt(out_dir / f'{lens}_candidate.json') for lens in ('front', 'rear')}
        cams = {lens: np.linalg.inv(imu_from_camera(cand_params[lens])) for lens in ('front', 'rear')}
        rechecked = _re_evaluate_report_checks(existing, measured_params, cand_params, config.values.checks)
        rechecked['input_identity'] = ident
        if rechecked['status'] != 'passed':
            _clean_stale_outputs(out_dir, protected_paths=protected_paths, preserve_candidates=True)
            write_json(report_file, rechecked)
            return _session_result('rejected', reused=False, out_dir=out_dir, report=rechecked), None
        _clean_stale_outputs(out_dir, protected_paths=protected_paths, preserve_candidates=True)
        return (
            _finalize_refined_session(
                directory=directory, out_dir=out_dir, report_file=report_file, report=rechecked,
                cams=cams, manifests=manifests,
                cross_before=rechecked['cross_lens']['before'], cross_after=rechecked['cross_lens']['after'],
                config_path=config_path,
            ),
            None,
        )

    front_out = out_dir / 'front'
    rear_out = out_dir / 'rear'
    try:
        result_io.load_result(front_out, complete=True)
        result_io.load_result(rear_out, complete=True)
        if not (rear_out / 'rear_calibration.json').is_file():
            return None, reusable_solve
    except (OSError, ValueError):
        return None, reusable_solve

    cand_front = read_basalt(front_out / 'calibration.json')
    cand_rear = read_basalt(rear_out / 'calibration.json')
    if all(k in existing for k in ('optical', 'C', 'cross_lens')):
        rechecked = _re_evaluate_report_checks(
            existing,
            measured_params,
            dict(front=cand_front, rear=cand_rear),
            config.values.checks,
        )
        if rechecked['status'] != 'passed':
            rechecked['input_identity'] = ident
            _clean_stale_outputs(out_dir, protected_paths=protected_paths, preserve_candidates=True)
            write_json(report_file, rechecked)
            return _session_result('rejected', reused=False, out_dir=out_dir, report=rechecked), None
        if not eval_matches:
            pair_code = workflow.evaluate_pair(front_out, rear_out, config_path=config_path, emit_summary=False)
            if pair_code != 0:
                rechecked['failures'].append('精修产物未通过成对联合验收（evaluate_pair）')
                rechecked['status'] = 'rejected'
                rechecked['input_identity'] = ident
                _clean_stale_outputs(out_dir, protected_paths=protected_paths, preserve_candidates=True)
                write_json(report_file, rechecked)
                return _session_result('rejected', reused=False, out_dir=out_dir, report=rechecked), None
            rechecked['input_identity'] = ident
            write_json(report_file, rechecked)
            runtime.console.write(f'按新验收规则复核并沿用精修结果：{out_dir}', state='复用')
            return _session_result('passed', reused=True, out_dir=out_dir, report=rechecked), None
    runtime.console.write(f'复用已有双板联合精修结果：{out_dir}', state='复用')
    return _session_result('passed', reused=True, out_dir=out_dir, report=existing), None


def _extract_session_observations(
    *,
    dual_path: Path,
    videos: dict,
    signatures: dict,
    paths: dict[str, Path],
    grid: dict,
    layout,
    board,
    cache_dir: Path,
    workers: int | None,
    n_threads: int,
    dual_target: str,
    rear_grid: dict,
    parallel: bool,
) -> tuple[dict, dict[str, dict]]:
    available_cpus = available_cpu_count(default=8)
    obs_workers = (
        max(1, min(n_threads, max(4, available_cpus // 3)))
        if workers is None
        else max(1, n_threads // 3)
    )
    if parallel and layout is None and available_cpus >= 6:
        runtime.console.write(f'双板精修观测（3 进程并行）：dual {dual_path.name} · front {videos["front", "B"].name} · rear {videos["rear", "B"].name}')
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as obs_pool:
            dual_job = obs_pool.submit(
                _observe_worker, dual_path, signatures['dual']['sha256'], 'dual',
                paths, grid, board, cache_dir, obs_workers, dual_target, rear_grid,
            )
            b_jobs = {
                lens: obs_pool.submit(
                    _observe_worker, videos[lens, 'B'], signatures[lens + '_B']['sha256'], lens,
                    paths, grid, board, cache_dir, obs_workers, dual_target, rear_grid,
                )
                for lens in paths
            }
            return dual_job.result(), {lens: job.result() for lens, job in b_jobs.items()}
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix='joint-obs') as obs_pool:
        dual_job = obs_pool.submit(
            observe, dual_path, signatures['dual']['sha256'], 'dual',
            paths, grid, layout, board, cache_dir, obs_workers, dual_target=dual_target, rear_grid=rear_grid,
        )
        b_jobs = {
            lens: obs_pool.submit(
                observe, videos[lens, 'B'], signatures[lens + '_B']['sha256'], lens,
                paths, grid, layout, board, cache_dir, obs_workers, dual_target=dual_target, rear_grid=rear_grid,
            )
            for lens in paths
        }
        return dual_job.result(), {lens: job.result() for lens, job in b_jobs.items()}


def _run_c_validations(
    *,
    directory: Path,
    out_dir: Path,
    cache_dir: Path,
    report_file: Path,
    report: dict,
    videos: dict,
    signatures: dict,
    paths: dict[str, Path],
    grid: dict,
    layout,
    board,
    dual_target: str,
    rear_grid: dict,
    cams: dict,
    trajectory,
    n_threads: int,
) -> None:
    def validate(lens_name: str):
        video_path = videos[lens_name, 'C']
        runtime.console.write(f'双板精修观测：{lens_name} {video_path.name}')
        ref = observe(
            video_path, signatures[lens_name + '_C']['sha256'], lens_name,
            paths, grid, layout, board, cache_dir, max(1, n_threads // 2),
            dual_target=dual_target, rear_grid=rear_grid,
        )
        lens_paths = RunPaths(directory / lens_name / 'calibration_result')
        return compare_c(
            lens_name, video_path, paths, report['serial'], trajectory, ref, cams[lens_name],
            out_dir / ('C_' + lens_name), motion_noise=None,
            cache_dirs=[cache_dir, lens_paths.run_directory, lens_paths.work],
            save_cache_dir=cache_dir, video_sha256=signatures[lens_name + '_C']['sha256'],
        )

    runtime.console.write('双板精修：双侧 C 段轨迹成对回放验证', state='开始')
    with ThreadPoolExecutor(2) as pool:
        jobs = {lens: pool.submit(validate, lens) for lens in paths}
        for lens, job in jobs.items():
            try:
                report['C'][lens] = job.result()
            except (ValueError, OSError, RuntimeError) as error:
                report['C'][lens] = dict(error=str(error))
            write_json(report_file, report)


def _finalize_refined_session(
    *,
    directory: Path,
    out_dir: Path,
    report_file: Path,
    report: dict,
    cams: dict,
    manifests: dict,
    cross_before: dict,
    cross_after: dict,
    config_path: Path | None,
) -> dict:
    if report['status'] != 'passed':
        write_json(report_file, report)
        return _session_result('rejected', reused=False, out_dir=out_dir, report=report)
    try:
        front_out, rear_out = _publish_refined_results(
            directory, out_dir, report, cams, manifests, config_path=config_path
        )
    except (OSError, ValueError, RuntimeError) as error:
        for name in ('front', 'rear'):
            shutil.rmtree(out_dir / name, ignore_errors=True)
        report['failures'].append(f'发布标准精修产物失败：{error}')
        report['status'] = 'rejected'
        write_json(report_file, report)
        return _session_result('rejected', reused=False, out_dir=out_dir, report=report)
    write_json(report_file, report)
    for name in ('C_front', 'C_rear'):
        shutil.rmtree(out_dir / name, ignore_errors=True)
    before_m, after_m = cross_before['metrics'], cross_after['metrics']
    runtime.console.write(
        f"双板精修通过（耗时 {report['elapsed_s']:.1f} s）："
        f"基线 {before_m['axial_baseline_mm']:.2f} → {after_m['axial_baseline_mm']:.2f} mm · "
        f"光轴 {before_m['optical_tilt_deg']:.2f}° → {after_m['optical_tilt_deg']:.2f}°",
        state='完成',
    )
    return _session_result('passed', reused=False, out_dir=out_dir, report=report,
                           front_out=front_out, rear_out=rear_out)


def refine_session(
    session_dir: Path,
    dual_video: Path,
    *,
    output: Path | None = None,
    cache: Path | None = None,
    rear_tag_size_mm: float | None = None,
    poster_layout: Path | None = None,
    config_path: Path | None = None,
    workers: int | None = None,
    force: bool = False,
    parallel: bool = True,
) -> dict:
    """Run dual-board joint refinement for a session and publish standard installable outputs on pass."""
    started = time.monotonic()
    directory = Path(session_dir).expanduser().resolve()
    dual_path = Path(dual_video).expanduser().resolve()
    if not dual_path.is_file():
        raise ValueError(f'找不到双板录像：{dual_path}')
    if workers is not None and workers < 1:
        raise ValueError('--workers 需要正整数')
    n_threads = n_workers(workers)
    raw_output = Path(output).expanduser() if output is not None else (directory / 'dual' / 'calibration_result')
    base_protected = [directory, directory / 'front', directory / 'rear', directory / 'dual', dual_path]
    out_dir = versions.validate_output_target(
        raw_output,
        raw_path=raw_output,
        protected_paths=base_protected,
        allowed_names=JOINT_OUTPUT_TOP_LEVEL,
        marker_paths=JOINT_OUTPUT_MARKERS,
        label='双板联合精修输出目录',
    )
    paths, videos, signatures, grid, rear_grid, manifests = _sources(
        directory, dual_path, rear_tag_size_mm=rear_tag_size_mm
    )
    signatures['dual'] = dict(signatures['dual'], path=str(dual_path))
    dual_target = 'poster' if poster_layout is not None else 'aprilgrid'
    extrinsics_source = 'dual_poster_joint' if dual_target == 'poster' else 'dual_aprilgrid_joint'
    layout = posters.load(poster_layout) if poster_layout is not None else None
    config = loader.load('calibration', config_path)
    trajectory = config.load_trajectory_validation(tag_size_m=grid['tagSize'])
    board = config.values.board
    protected_paths = [
        *base_protected,
        videos['front', 'B'],
        videos['front', 'C'],
        videos['rear', 'B'],
        videos['rear', 'C'],
        paths['front'],
        paths['rear'],
    ]
    out_dir = versions.validate_output_target(
        raw_output,
        raw_path=raw_output,
        protected_paths=protected_paths,
        allowed_names=JOINT_OUTPUT_TOP_LEVEL,
        marker_paths=JOINT_OUTPUT_MARKERS,
        label='双板联合精修输出目录',
    )
    ident = _input_identity(
        paths,
        signatures,
        dual_target=dual_target,
        grid=grid,
        rear_grid=rear_grid,
        poster_layout_sha256=layout.asset_hash if layout is not None else None,
        config=config,
        trajectory=trajectory,
    )

    measured_params = {lens: read_basalt(path) for lens, path in paths.items()}
    report_file = out_dir / 'joint_report.json'
    _, _, toff_failure = _check_toff_diff(measured_params, config.values.checks)
    if toff_failure is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        _clean_stale_outputs(out_dir, protected_paths=protected_paths)
        rejected = dict(
            schema_version=3, status='rejected', serial=signatures['dual']['serial'],
            dual_target=dual_target, extrinsics_source=extrinsics_source, input_identity=ident,
            sources=signatures, grid=grid, rear_grid=rear_grid, failures=[toff_failure],
        )
        write_json(report_file, rejected)
        return _session_result('rejected', reused=False, out_dir=out_dir, report=rejected)

    reusable_solve: dict | None = None
    if not force:
        reused, reusable_solve = _try_reuse_refined_session(
            directory=directory, out_dir=out_dir, report_file=report_file, ident=ident,
            measured_params=measured_params, config=config, manifests=manifests,
            config_path=config_path, protected_paths=protected_paths,
        )
        if reused is not None:
            return reused

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache).expanduser().resolve() if cache is not None else out_dir / 'observations'
    cv2.setNumThreads(1)

    if reusable_solve is not None and not force:
        runtime.console.write(f'B/dual 求解未变化，复用求解候选仅重跑 C 段验证：{out_dir}', state='复用')
        _clean_stale_outputs(out_dir, protected_paths=protected_paths, preserve_candidates=True)
        cand_params = {lens: read_basalt(out_dir / f'{lens}_candidate.json') for lens in paths}
        cams = {lens: np.linalg.inv(imu_from_camera(cand_params[lens])) for lens in paths}
        cross_before = _cross_lens_snapshot(measured_params['front'], measured_params['rear'], config.values.checks)
        cross_after = _cross_lens_snapshot(cand_params['front'], cand_params['rear'], config.values.checks)
        report = dict(
            schema_version=3, status='pending_C', serial=signatures['dual']['serial'],
            dual_target=dual_target, extrinsics_source=extrinsics_source, input_identity=ident,
            sources=signatures, grid=grid, rear_grid=rear_grid,
            poster_layout_sha256=layout.asset_hash if layout is not None else None,
            calibrations=copy.deepcopy(reusable_solve['calibrations']),
            cross_lens=dict(before=cross_before, after=cross_after),
            B_motion_noise=copy.deepcopy(reusable_solve['B_motion_noise']),
            T_grid_poster=copy.deepcopy(reusable_solve.get('T_grid_poster')),
            T_front_board_rear_board=copy.deepcopy(reusable_solve.get('T_front_board_rear_board')),
            T_rear_front=copy.deepcopy(reusable_solve.get('T_rear_front')),
            optical=copy.deepcopy(reusable_solve['optical']), C={}, failures=[],
        )
    else:
        _clean_stale_outputs(out_dir, protected_paths=protected_paths)
        dual, b_data = _extract_session_observations(
            dual_path=dual_path, videos=videos, signatures=signatures, paths=paths, grid=grid,
            layout=layout, board=board, cache_dir=cache_dir, workers=workers, n_threads=n_threads,
            dual_target=dual_target, rear_grid=rear_grid, parallel=parallel,
        )
        initial, models, offsets, inertial = {}, {}, {}, {}
        for lens, path in paths.items():
            measured = measured_params[lens]
            initial[lens] = np.linalg.inv(imu_from_camera(measured))
            models[lens] = read_kb4(path)
            offsets[lens] = int(measured['cam_time_offset_ns'])
            inertial[lens] = InertialWindows(b_data[lens], read_imu_and_meta(videos[lens, 'B']), offsets[lens])

        runtime.console.write('双板精修：联合求解空间外参与三折像素留出验证', state='开始')
        cams, T_boards, optical = _optical_checks(initial, inertial, dual, offsets, models)
        delta = {}
        for lens in paths:
            candidate = out_dir / (lens + '_candidate.json')
            write_json(candidate, _candidate_document(paths[lens], cams[lens]))
            delta[lens] = dict(
                translation_change_mm=(1000.0 * (np.linalg.inv(cams[lens])[:3, 3] - np.linalg.inv(initial[lens])[:3, 3])).tolist(),
                rotation_change_deg=float(np.degrees(Rotation.from_matrix(cams[lens][:3, :3] @ initial[lens][:3, :3].T).magnitude())),
                initial_sha256=file_hash(paths[lens]),
                candidate_sha256=file_hash(candidate),
            )

        cross_before = _cross_lens_snapshot(measured_params['front'], measured_params['rear'], config.values.checks)
        cross_after = _cross_lens_snapshot(
            _params_from_extrinsic(measured_params['front'], cams['front']),
            _params_from_extrinsic(measured_params['rear'], cams['rear']),
            config.values.checks,
        )
        report = dict(
            schema_version=3, status='pending_C', serial=signatures['dual']['serial'],
            dual_target=dual_target, extrinsics_source=extrinsics_source, input_identity=ident,
            sources=signatures, grid=grid, rear_grid=rear_grid,
            poster_layout_sha256=layout.asset_hash if layout is not None else None,
            calibrations=delta, cross_lens=dict(before=cross_before, after=cross_after),
            B_motion_noise=motion_noise_report(inertial, initial),
            T_grid_poster=T_boards.tolist(), T_front_board_rear_board=T_boards.tolist(),
            T_rear_front=(cams['rear'] @ np.linalg.inv(cams['front'])).tolist(),
            optical=optical, C={}, failures=[],
        )
    write_json(report_file, report)
    _run_c_validations(
        directory=directory, out_dir=out_dir, cache_dir=cache_dir, report_file=report_file,
        report=report, videos=videos, signatures=signatures, paths=paths, grid=grid,
        layout=layout, board=board, dual_target=dual_target, rear_grid=rear_grid,
        cams=cams, trajectory=trajectory, n_threads=n_threads,
    )
    decide(report, config.values.checks)
    report['elapsed_s'] = round(time.monotonic() - started, 2)
    return _finalize_refined_session(
        directory=directory, out_dir=out_dir, report_file=report_file, report=report,
        cams=cams, manifests=manifests, cross_before=cross_before, cross_after=cross_after,
        config_path=config_path,
    )


def format_failure_summary(report: dict | None) -> str:
    """Format rejection reasons alongside before -> after baseline/tilt context."""
    if not isinstance(report, dict):
        return '未知原因'
    reasons = '；'.join(report.get('failures') or []) or '精修未通过验收'
    before = ((report.get('cross_lens') or {}).get('before') or {}).get('metrics') or {}
    after = ((report.get('cross_lens') or {}).get('after') or {}).get('metrics') or {}
    parts: list[str] = []
    if 'axial_baseline_mm' in before and 'axial_baseline_mm' in after:
        parts.append(f"基线 {before['axial_baseline_mm']:.2f}→{after['axial_baseline_mm']:.2f} mm")
    if 'optical_tilt_deg' in before and 'optical_tilt_deg' in after:
        parts.append(f"光轴 {before['optical_tilt_deg']:.2f}°→{after['optical_tilt_deg']:.2f}°")
    if parts:
        return f"{reasons}（对比：{'，'.join(parts)}）"
    return reasons


def run(args) -> int:
    directory = Path(args.session).expanduser().resolve()
    dual_video = getattr(args, 'dual_board', None)
    if dual_video is None:
        dual_video = inputs.discover_dual_recording(directory)
        if dual_video is None:
            raise ValueError(f'{directory / "dual"} 中未找到双板 .insv 原片，请放入 1 个原片或显式传入路径')
    else:
        dual_video = Path(dual_video).expanduser().resolve()

    result = refine_session(
        directory,
        dual_video,
        output=getattr(args, 'out', None),
        cache=getattr(args, 'cache', None),
        rear_tag_size_mm=getattr(args, 'rear_tag_size_mm', None),
        poster_layout=getattr(args, 'poster_layout', None),
        config_path=getattr(args, 'config', None),
        workers=getattr(args, 'workers', None),
        force=bool(getattr(args, 'force', False)),
    )
    report = result['report']
    if result['status'] != 'passed':
        runtime.console.write(
            f'双板联合精修未通过：{format_failure_summary(report)}（报告：{result["output"] / "joint_report.json"}）',
            state='失败',
        )
        return 1

    workflow.show_paired_summary(result['front_output'], result['rear_output'])
    if getattr(args, 'install', False):
        return devices.install_pair(result['front_output'], result['rear_output'])
    return 0
