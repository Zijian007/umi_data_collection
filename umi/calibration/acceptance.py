"""Acceptance rules and verdicts. No filesystem or solver side effects."""

from __future__ import annotations

import json

import numpy as np

from umi.calibration.models import (
    CameraImuResult,
    Decision,
    GravityResult,
    IntrinsicsResult,
    Step,
    TrajectoryValidation,
)
from umi.config import parameter_models
from umi.devices.x3 import factory_kb4
from umi.devices.x3.factory_geometry import KB4_FIELDS, Kb4Model

_MIN_RADIAL_DERIVATIVE_WARN = 0.1
_MAX_FOV_BAND_RMS_WARN_PX = 2.0


def record_check(checks: list, name: str, value, ok: bool | None, limit: str, *, failure: str = "WARN", code: str, required: bool = False) -> None:
    """Record a condition; None means informational, failure sets failed-condition severity."""
    if failure not in ("WARN", "FAIL", "UNAVAILABLE"):
        raise ValueError(f"Invalid failed-check severity: {failure}")
    if ok is None:
        result = "INFO"
    elif ok:
        result = "OK"
    else:
        result = failure
    checks.append({"id": code, "required": required, "check": name, "value": value, "limit": limit, "result": result})


def decision(checks: list, *, execution_ok=True) -> Decision:
    if not execution_ok or any(c['result'] == 'UNAVAILABLE' and c.get('required') for c in checks):
        return Decision.INCOMPLETE
    if any(c['result'] == 'FAIL' for c in checks):
        return Decision.REJECTED
    if any(c['result'] in ('WARN', 'UNAVAILABLE') for c in checks):
        return Decision.WARNINGS
    return Decision.ACCEPTED


def trajectory_checks(checks: list, c: dict, which: str, parameters: parameter_models.CheckParameters) -> None:
    """The C-recording checks for one trajectory_check result (which = short label of the calibration used)."""
    p = parameters
    if (c.get("status") != "ok" or any(c.get(k) is None or not np.isfinite(c[k]) for k in
            ("ate_se3_rmse_mm", "scale_board_over_trajectory", "board_extent_m")) or c["scale_board_over_trajectory"] <= 0):
        record_check(checks, f"C 段：{which}轨迹", c.get("reason") or c.get("note"), False, "能算出轨迹且有足够的标定板帧", failure="UNAVAILABLE", code='trajectory.available', required=True)
        return
    record_check(checks, f"C 段：{which}轨迹误差 ATE (mm)", round(c["ate_se3_rmse_mm"], 2), c["ate_se3_rmse_mm"] <= p.ate_fail_mm, f"<= {p.ate_fail_mm:g}", failure="FAIL", code='trajectory.ate')
    sc = c["scale_board_over_trajectory"]
    record_check(checks, f"C 段：{which}尺度（板 / 轨迹）", round(sc, 4), 1 - p.scale_warn <= sc <= 1 + p.scale_warn,
         f"1 ± {p.scale_warn:g}（超出 1 ± {p.scale_fail:g} 判失败）",
         failure=("FAIL" if not 1 - p.scale_fail <= sc <= 1 + p.scale_fail else "WARN"), code='trajectory.scale')
    record_check(checks, "C 段：有效板参考位姿帧数", c["board_frames"], c["board_frames"] >= p.minimum_board_frames,
         f">= {p.minimum_board_frames}（太少则这项验证不够可靠）", code='trajectory.board_frames')
    if "n" in c and c["n"] is not None:
        matched_n = int(c["n"])
        board_total = int(c["board_frames"])
        cov = float(c["coverage_fraction"]) if c.get("coverage_fraction") is not None else (
            matched_n / board_total if board_total > 0 else 0.0
        )
        longest_s = c.get("longest_unmatched_s")
        gap_text = f"，最长未匹配 {longest_s:.2f} s" if isinstance(longest_s, (int, float)) else ""
        record_check(
            checks,
            "C 段：共同有效对比帧数与覆盖率",
            f"{matched_n}/{board_total}（{cov * 100:.1f}%{gap_text}）",
            matched_n >= p.minimum_comparison_acceptance_frames and cov >= p.minimum_comparison_coverage_fraction,
            f"n >= {p.minimum_comparison_acceptance_frames} 且覆盖率 >= {p.minimum_comparison_coverage_fraction * 100:.0f}%（不足 WARN）",
            code='trajectory.coverage',
        )
    record_check(checks, "C 段：共同有效时间点的板参考移动范围 (m)", round(c["board_extent_m"], 3), c["board_extent_m"] >= p.minimum_board_extent_m,
         f">= {p.minimum_board_extent_m:g}（太小则量不准尺度）", failure="UNAVAILABLE", code='trajectory.extent', required=True)


def solver_fit_checks(checks: list, stage: str, metrics: dict, minimum_corners: float, maximum_reprojection_px: float) -> None:
    """Corner count and reprojection error of one Basalt solve (fields: basalt.last_reprojection)."""
    cpf = metrics["corners_per_frame"]
    cause = "板太远、画面糊或经常出画面" if stage == "A" else "板太远、动得太猛画面糊，或经常出画面"
    severe_low_a = stage == "A" and (cpf is None or cpf < 10.0)
    limit_text = (
        f">= {minimum_corners:g}（< 10 判失败；太少说明{cause}，或 190° 鱼眼拍到第二块 AprilGrid 导致 Basalt 整帧丢弃）"
        if stage == "A"
        else f">= {minimum_corners:g}（太少说明{cause}）"
    )
    record_check(checks, f"{stage} 段：平均每帧检测到的标定板角点数（按全部图像平均）", cpf, cpf is not None and cpf >= minimum_corners,
         limit_text, failure=("FAIL" if severe_low_a else "WARN"), code=f"{stage.lower()}.corners")
    label = "内参" if stage == "A" else "相机–IMU"
    mean = metrics["mean_reprojection_px"]
    record_check(checks, f"{label}：重投影误差均值 (px)", mean, mean is not None and mean <= maximum_reprojection_px,
         f"<= {maximum_reprojection_px:g}（每个角点像素误差的算术平均）", code=f"{stage.lower()}.reprojection_mean")
    record_check(checks, f"{label}：重投影误差 RMS (px)", metrics["rms_reprojection_px"], None,
         "仅供参考（均方根，不小于均值）", code=f"{stage.lower()}.reprojection_rms")


_DIRECTION_LABELS = {'right': '右', 'left': '左', 'down': '下', 'up': '上'}
_IDEAL_FRONT_REAR_ROTATION = np.diag([-1.0, 1.0, -1.0])


def coverage_checks(checks: list, metrics: dict, minimum_reach: float, *, minimum_direction_frames: int = 3) -> None:
    """A-recording coverage (fields: board_pnp.measure_board_coverage)."""
    reach = metrics["reach_radius_percentile"]
    record_check(checks, f"A 段：标定板扫到离画面中心多远（每帧最远角点半径的第 {metrics['coverage_percentile']:g} 百分位，占镜头半径的比例）",
         reach, reach >= minimum_reach, f">= {minimum_reach:g}（板要扫到画面边上）", code='intrinsics.coverage_radius')
    by_direction = metrics["frames_reaching_by_direction"]
    missing = [
        f"{_DIRECTION_LABELS[key]}{by_direction[key]}"
        for key in ("right", "left", "down", "up")
        if by_direction[key] < minimum_direction_frames
    ]
    limit_text = (
        f">= {minimum_direction_frames} 帧/方向（缺方向：{'、'.join(missing)}，建议滚转镜头补扫对应边缘）"
        if missing
        else f">= {minimum_direction_frames} 帧/方向（四个方向均已覆盖）"
    )
    record_check(checks, f"A 段：最远角点半径达到 {metrics['coverage_reach_threshold']:g} 的帧数（右 / 左 / 下 / 上）",
         " / ".join(str(by_direction[key]) for key in ("right", "left", "down", "up")),
         not missing, limit_text, failure="WARN", code='intrinsics.coverage_directions')


def _format_fov_band_rms(bands: list[dict]) -> tuple[str, bool | None]:
    parts: list[str] = []
    bad = False
    has_measured = False
    for band in bands:
        hi = float(band.get('hi_deg', 0.0))
        if hi > 85.0:
            continue
        lo = int(round(float(band.get('lo_deg', 0.0))))
        hi_i = int(round(hi))
        rms = band.get('rms_px')
        corners = int(band.get('corners') or 0)
        if rms is not None and corners > 0:
            has_measured = True
            parts.append(f'{lo}–{hi_i}°: {float(rms):.2f}')
            if corners >= 12 and float(rms) > _MAX_FOV_BAND_RMS_WARN_PX:
                bad = True
    if not has_measured:
        return '无有效板位姿样本', None
    return ' / '.join(parts), (not bad)


def assess_intrinsics(result: IntrinsicsResult, parameters: parameter_models.CheckParameters,
                      *, minimum_direction_frames: int = 3) -> list[dict]:
    p = parameters
    checks = []
    kb4 = result.kb4
    solver_fit_checks(checks, "A", result.solver_metrics, p.intrinsics_minimum_corners, p.intrinsics_mean_reprojection_px)
    min_deriv = factory_kb4.minimum_radial_derivative(kb4, float(np.deg2rad(85.0)))
    record_check(
        checks,
        "内参：85° 视野内最小径向导数 dr/dθ",
        round(min_deriv, 4),
        min_deriv >= _MIN_RADIAL_DERIVATIVE_WARN,
        f">= {_MIN_RADIAL_DERIVATIVE_WARN:g}（<= 0 表示畸变多项式在 85° 内折叠回折，判失败）",
        failure=("FAIL" if min_deriv <= 0.0 else "WARN"),
        code='intrinsics.radial_monotonicity',
    )
    ab = result.board_metrics
    coverage_checks(checks, ab, p.intrinsics_minimum_reach, minimum_direction_frames=minimum_direction_frames)
    bands = ab.get('reprojection_by_fov_band')
    if isinstance(bands, list) and bands:
        band_text, band_ok = _format_fov_band_rms(bands)
        record_check(
            checks,
            "A 段：分视场角带重投影 RMS (px，0–85°)",
            band_text,
            band_ok,
            f"各带 RMS <= {_MAX_FOV_BAND_RMS_WARN_PX:g} px（至少 12 角点的视场带）",
            failure="WARN",
            code='intrinsics.fov_band_rms',
        )
    record_check(checks, "A 段：能认出标定板的帧占比；相机到板的距离 (m)",
         f"{ab['board_pose_fraction']}；{ab['board_distance_m']}", None, "仅供参考", code='intrinsics.observations')
    return checks

def assess_camera_imu(
    result: CameraImuResult,
    imu_metrics: dict,
    parameters: parameter_models.CheckParameters,
    *,
    joint_refined: bool = False,
) -> list[dict]:
    p = parameters
    checks = []
    new = result.parameters
    solver_fit_checks(checks, "B", result.solver_metrics, p.camera_imu_minimum_corners, p.camera_imu_mean_reprojection_px)
    gy = imu_metrics["gyro_norm_p95_rad_s"]
    record_check(checks, "B 段：转动快慢（角速度的 95 分位，rad/s）", gy, gy >= p.minimum_gyro_p95_rad_s,
         f">= {p.minimum_gyro_p95_rad_s:g}（太小说明动作不够）", code='camera_imu.excitation')
    acc_std = imu_metrics.get("accel_norm_std_m_s2")
    if acc_std is not None and np.isfinite(acc_std):
        acc_val = round(float(acc_std), 3)
        acc_ok = float(acc_std) >= p.minimum_accel_std_m_s2
        if joint_refined and not acc_ok:
            record_check(
                checks,
                "B 段：平移激励（加速度模长标准差，m/s²）",
                acc_val,
                None,
                f"双板精修已视觉锁定杠杆臂（单目参考 >= {p.minimum_accel_std_m_s2:g}）",
                code='camera_imu.accel_excitation',
            )
        else:
            record_check(
                checks,
                "B 段：平移激励（加速度模长标准差，m/s²）",
                acc_val,
                acc_ok,
                f">= {p.minimum_accel_std_m_s2:g}（偏弱会影响相机–IMU 杠杆臂精度）",
                failure="WARN",
                code='camera_imu.accel_excitation',
            )
    selection = result.solver_metrics.get("selection") if isinstance(result.solver_metrics, dict) else None
    max_gap = selection.get("max_board_gap_s") if isinstance(selection, dict) else None
    if max_gap is not None and np.isfinite(max_gap):
        record_check(checks, "B 段：有效标定板最长断板间隔 (s)", round(float(max_gap), 3),
             float(max_gap) <= p.maximum_board_gap_s,
             f"<= {p.maximum_board_gap_s:g}（过长断板易导致样条悬空与阻尼锁死）",
             failure="WARN", code='camera_imu.board_gap')
    toff_ns = new.get("cam_time_offset_ns")
    if toff_ns is not None and int(toff_ns) < 0:
        record_check(checks, "相机–IMU：时间偏移符号异常 (ms)", round(int(toff_ns) / 1e6, 3), False,
             ">= 0（X3 正常为正值约 5–7 ms，负值说明存在跨帧时间偏移错误，禁止安装）",
             failure="FAIL", code='camera_imu.time_offset_sign')
    return checks

def assess_gravity(result: GravityResult, parameters: parameter_models.CheckParameters) -> list[dict]:
    p = parameters
    checks = []
    st = str(result.status or "")
    rmax = result.max_residual
    if st not in ('REPORT_ONLY', 'INSUFFICIENT_QUASI_STATIC_COVERAGE'):
        record_check(checks, 'D 段：诊断执行状态', st, False, '本次诊断有效完成', failure='UNAVAILABLE', code='gravity.execution', required=True)
        return checks
    measured = rmax is not None and np.isfinite(rmax) and st == 'REPORT_ONLY'
    record_check(checks, "D 段：静止时测到的重力与配置值的最大偏差 (m/s²)", round(rmax, 3) if rmax is not None else "没有找到静止的时段",
         measured and rmax <= p.gravity_residual_m_s2, f"<= {p.gravity_residual_m_s2}（{result.windows or 0} 个静止时段）", failure="WARN", code='gravity.residual')
    nd = result.directions
    record_check(checks, "D 段：静止朝向数", nd, bool(nd) and nd >= p.minimum_gravity_directions,
         f">= {p.minimum_gravity_directions}（应为 6 个）", code='gravity.directions')

    return checks

def assess_trajectory(result: TrajectoryValidation, parameters: parameter_models.CheckParameters) -> list[dict]:
    p = parameters
    checks = []
    trajectory_checks(checks, result.candidate, "新标定下的", p)
    return checks


def assess_verification(result: dict, name: str, parameters: parameter_models.CheckParameters) -> list[dict]:
    p = parameters
    checks = []
    trajectory_checks(checks, result, f"{name}下的", p)
    ate = result.get("ate_se3_rmse_mm")
    if ate is not None and ate <= p.ate_fail_mm:
        record_check(checks, "C 段：位置误差提醒 (mm)", round(ate, 2), ate <= p.ate_warn_mm,
             f"<= {p.ate_warn_mm:g}", code='trajectory.ate_warning')
    return checks


POLICY_VERSION = 2


def compute_cross_lens_metrics(front_params: dict, rear_params: dict) -> dict:
    """Compute rigid front-to-rear baseline, optical anti-parallelism and time-offset agreement."""
    from scipy.spatial.transform import Rotation as Rot
    from umi.core.geometry import imu_from_camera

    T_front_rear = np.linalg.inv(imu_from_camera(front_params)) @ imu_from_camera(rear_params)
    t_mm = T_front_rear[:3, 3] * 1000.0
    R_fr = T_front_rear[:3, :3]
    total_rot_deg = float(np.degrees(Rot.from_matrix(_IDEAL_FRONT_REAR_ROTATION.T @ R_fr).magnitude()))
    optical_tilt_deg = float(np.degrees(np.arccos(np.clip(-float(R_fr[2, 2]), -1.0, 1.0))))
    toff_front_ms = int(front_params['cam_time_offset_ns']) / 1e6
    toff_rear_ms = int(rear_params['cam_time_offset_ns']) / 1e6
    p_front_mm = [round(float(x) * 1000.0, 2) for x in front_params['p']]
    p_rear_mm = [round(float(x) * 1000.0, 2) for x in rear_params['p']]
    return dict(
        t_front_rear_mm=[round(float(x), 2) for x in t_mm],
        p_front_mm=p_front_mm,
        p_rear_mm=p_rear_mm,
        axial_baseline_mm=round(float(abs(t_mm[2])), 2),
        lateral_offset_mm=round(float(np.hypot(t_mm[0], t_mm[1])), 2),
        optical_tilt_deg=round(optical_tilt_deg, 2),
        total_rotation_deg=round(total_rot_deg, 2),
        time_offset_front_ms=round(toff_front_ms, 3),
        time_offset_rear_ms=round(toff_rear_ms, 3),
        time_offset_diff_ms=round(abs(toff_front_ms - toff_rear_ms), 3),
    )


def assess_cross_lens(
    lens: str,
    current_params: dict,
    sibling: dict | None,
    parameters: parameter_models.CheckParameters,
    *,
    joint_refined: bool = False,
) -> tuple[list[dict], dict | None]:
    """Compare the newly solved lens against the installed opposite lens of the same serial."""
    if not sibling or not isinstance(sibling.get('parameters'), dict):
        return [], None
    other = sibling['parameters']
    front_params, rear_params = (current_params, other) if lens == 'front' else (other, current_params)
    metrics = compute_cross_lens_metrics(front_params, rear_params)
    p = parameters
    checks = []
    origin = sibling.get('origin') or 'registry'
    paired_batch = origin == 'batch'
    axial = metrics['axial_baseline_mm']
    axial_severe = paired_batch and (axial < 20.0 or axial > 40.0)
    axial_min = min(float(p.cross_lens_axial_baseline_min_mm), 20.0) if joint_refined else float(p.cross_lens_axial_baseline_min_mm)
    axial_limit = (
        f'{axial_min:g}–{p.cross_lens_axial_baseline_max_mm:g}（双板精修近轴有效入瞳范围，190° 鱼眼 KB4 正常约 20–32 mm；同批超出 20–40 判失败）'
        if joint_refined
        else f'{p.cross_lens_axial_baseline_min_mm:g}–{p.cross_lens_axial_baseline_max_mm:g}（X3 工厂约 26.5 mm，190° 鱼眼 KB4 近轴/广角有效入瞳约 20–32 mm；同批超出 20–40 判失败）'
    )
    record_check(checks, '双镜头交叉：front–rear 轴向基线 |t_z| (mm)', axial,
         axial_min <= axial <= p.cross_lens_axial_baseline_max_mm,
         axial_limit,
         failure=('FAIL' if axial_severe else 'WARN'), code='cross_lens.axial_baseline')
    lateral = metrics['lateral_offset_mm']
    lateral_severe = paired_batch and lateral > 12.0
    record_check(checks, '双镜头交叉：front–rear 横向偏移 (mm)', lateral,
         lateral <= p.cross_lens_lateral_offset_max_mm,
         f'<= {p.cross_lens_lateral_offset_max_mm:g}（同批超出 12 判失败）',
         failure=('FAIL' if lateral_severe else 'WARN'), code='cross_lens.lateral_offset')
    tilt = metrics['optical_tilt_deg']
    tilt_severe = paired_batch and tilt > 3.0
    record_check(checks, '双镜头交叉：front–rear 光轴反平行偏斜 (°)', tilt,
         tilt <= p.cross_lens_optical_tilt_max_deg,
         f'<= {p.cross_lens_optical_tilt_max_deg:g}（不含双传感器 Z 轴装配滚转；同批超出 3 判失败）',
         failure=('FAIL' if tilt_severe else 'WARN'), code='cross_lens.optical_tilt')
    total_rot = metrics['total_rotation_deg']
    record_check(checks, '双镜头交叉：front–rear 相对理想背靠背总偏角 (°)', total_rot,
         total_rot <= p.cross_lens_total_rotation_max_deg,
         f'<= {p.cross_lens_total_rotation_max_deg:g}（相对 diag(-1, 1, -1)）',
         failure='WARN', code='cross_lens.total_rotation')
    dt_ms = metrics['time_offset_diff_ms']
    if paired_batch:
        dt_limit = (
            f'<= {p.cross_lens_time_offset_diff_max_ms:g}'
            f'（同批成对超出 {p.cross_lens_time_offset_diff_fail_ms:g} 判失败，同机两镜头时间偏移应接近）'
        )
        dt_failure = 'FAIL' if dt_ms > p.cross_lens_time_offset_diff_fail_ms else 'WARN'
    else:
        dt_limit = (
            f'<= {p.cross_lens_time_offset_diff_max_ms:g}'
            f'（对照历史已装对侧仅提醒不阻断单侧重标；同批成对超出 {p.cross_lens_time_offset_diff_fail_ms:g} 判失败）'
        )
        dt_failure = 'WARN'
    record_check(checks, '双镜头交叉：front–rear 相机–IMU 时间差之差 (ms)', dt_ms,
         dt_ms <= p.cross_lens_time_offset_diff_max_ms,
         dt_limit,
         failure=dt_failure,
         code='cross_lens.time_offset_diff')
    summary = dict(
        metrics,
        sibling_lens=sibling.get('lens'),
        sibling_version=sibling.get('version'),
        sibling_origin=origin,
        sibling_intrinsics_source=sibling.get('intrinsics_source'),
    )
    return checks, summary


def assess_factory_intrinsics(a, parameters, factory_parameters, *, minimum_direction_frames: int = 3):
    if factory_parameters is None:
        raise ValueError('工厂来源验收需要明确的 factory 配置')
    rows = []
    origin, validation = a['factory'], a['image_validation']
    fit = origin['conversion_forward_pixels']
    p = factory_parameters
    for field, limit, code in (('rms', p.maximum_fit_rms_px, 'conversion_rms'),
                                ('p99', p.maximum_fit_p99_px, 'conversion_p99')):
        record_check(rows, f'工厂 MEI → KB4 前向转换 {field.upper()} (px)', fit[field], fit[field] <= limit,
             f'<= {limit:g}', failure='FAIL', code='factory.'+code)
    differences = max(x['maximum'] for x in origin['recording_ray_difference_degrees'].values())
    record_check(rows, 'A/B/C/D 工厂射线最大差异 (°)', differences,
         differences <= p.maximum_recording_ray_difference_deg,
         f'<= {p.maximum_recording_ray_difference_deg:g}', failure='FAIL', code='factory.recording_consistency')
    enough = validation['common_frames'] >= p.minimum_holdout_frames
    record_check(rows, 'A 固定工厂内参留出验证帧数', validation['common_frames'], enough,
         f'>= {p.minimum_holdout_frames}', failure='UNAVAILABLE', code='factory.a_available', required=True)
    rms = validation['heldout_pixels']['rms']
    available = (enough and rms is not None and np.isfinite(rms) and rms >= 0
                 and validation['heldout_pixels'].get('count', 0) > 0)
    record_check(rows, 'A 固定工厂内参留出角点 RMS (px)', rms,
         available and rms <= p.holdout_warn_rms_px,
         f'<= {p.holdout_warn_rms_px:g}', failure='WARN' if available else 'UNAVAILABLE',
         code='factory.a_reprojection', required=True)
    coverage_checks(rows, a['coverage'], parameters.intrinsics_minimum_reach,
                   minimum_direction_frames=minimum_direction_frames)
    return rows


def assess_base_tag(result: dict) -> list[dict]:
    from umi.calibration import base_tag as bt

    checks = []
    if result.get('status') != 'PASS':
        record_check(
            checks,
            'E 段：基座标签外参标定',
            result.get('reason') or result.get('status') or '未完成',
            False,
            '双机闭环求解并通过全部验收门限',
            failure='FAIL',
            code='base_tag.status',
            required=True,
        )
        return checks
    inliers = result.get('inlier_frames', 0)
    span = result.get('viewpoint_span_deg', 0.0)
    rms = result.get('reprojection_rms_px')
    p95 = result.get('reprojection_p95_px')
    rms_mm = result.get('reprojection_rms_mm')
    p95_mm = result.get('reprojection_p95_mm')
    trans_dev = result.get('translation_median_dev_mm')
    rot_dev = result.get('rotation_median_dev_deg')
    record_check(checks, 'E 段：基座标签有效共识内点帧数', inliers, inliers >= bt.MINIMUM_INLIER_FRAMES,
         f'>= {bt.MINIMUM_INLIER_FRAMES}', failure='FAIL', code='base_tag.inliers', required=True)
    record_check(checks, 'E 段：观测视角旋转张角 (°)', round(float(span), 2), float(span) >= bt.MINIMUM_VIEWPOINT_SPAN_DEG,
         f'>= {bt.MINIMUM_VIEWPOINT_SPAN_DEG:g}', failure='FAIL', code='base_tag.viewpoint_span', required=True)
    record_check(checks, 'E 段：基座标签角点重投影 RMS (px)', round(float(rms), 3) if rms is not None else None,
         bt.reprojection_rms_accepted(rms, rms_mm),
         f'<= {bt.MAXIMUM_REPROJECTION_RMS_PX:g}（或近距 <= {bt.MAXIMUM_CLOSE_RANGE_RMS_MM:g} mm 且 <= {bt.MAXIMUM_REPROJECTION_HARD_CAP_RMS_PX:g} px）',
         failure='FAIL', code='base_tag.reprojection_rms', required=True)
    record_check(checks, 'E 段：基座标签角点重投影 P95 (px)', round(float(p95), 3) if p95 is not None else None,
         bt.reprojection_p95_accepted(p95, p95_mm),
         f'<= {bt.MAXIMUM_REPROJECTION_P95_PX:g}（或近距 <= {bt.MAXIMUM_CLOSE_RANGE_P95_MM:g} mm 且 <= {bt.MAXIMUM_REPROJECTION_HARD_CAP_P95_PX:g} px）',
         failure='FAIL', code='base_tag.reprojection_p95', required=True)
    record_check(checks, 'E 段：单帧闭环平移中位偏差 (mm)', round(float(trans_dev), 3) if trans_dev is not None else None,
         trans_dev is not None and float(trans_dev) <= bt.MAXIMUM_MEDIAN_TRANSLATION_DEV_MM,
         f'<= {bt.MAXIMUM_MEDIAN_TRANSLATION_DEV_MM:g}', failure='FAIL', code='base_tag.translation_dev', required=True)
    record_check(checks, 'E 段：单帧闭环旋转中位偏差 (°)', round(float(rot_dev), 3) if rot_dev is not None else None,
         rot_dev is not None and float(rot_dev) <= bt.MAXIMUM_MEDIAN_ROTATION_DEV_DEG,
         f'<= {bt.MAXIMUM_MEDIAN_ROTATION_DEV_DEG:g}', failure='FAIL', code='base_tag.rotation_dev', required=True)
    return checks


def evaluate(doc, parameters, calibration_parameters=None, *, factory_parameters=None, sibling_lens=None):
    """Pure policy over explicit measurements; never reads files or executes a stage."""
    m = {key: value['data'] for key, value in doc['measurements'].items()}
    rows = []
    cross_lens_summary = None
    if doc['operation'] == 'calibrate':
        board_cfg = (doc.get('computation') or {}).get('configuration', {}).get('values', {}).get('board', {})
        min_dir_frames = int(board_cfg.get('minimum_direction_frames', 3))
        if Step.INTRINSICS in m:
            a = m[Step.INTRINSICS]
            raw = json.loads(a['calibration_snapshot'])
            k = (raw.get('value0') or raw)['intrinsics'][0]['intrinsics']
            if doc['subject'].get('intrinsics_source', 'measured') == 'factory':
                rows.extend(assess_factory_intrinsics(
                    a, parameters, factory_parameters, minimum_direction_frames=min_dir_frames
                ))
            else:
                rows.extend(assess_intrinsics(
                    IntrinsicsResult(None, Kb4Model(*(k[n] for n in KB4_FIELDS)), a['solver'], a['coverage']),
                    parameters, minimum_direction_frames=min_dir_frames,
                ))
        if Step.CAMERA_IMU in m and calibration_parameters is not None:
            b = m[Step.CAMERA_IMU]
            joint_refined = bool((doc.get('diagnostics') or {}).get('joint_refinement'))
            rows.extend(assess_camera_imu(
                CameraImuResult(None, calibration_parameters, b['solver']),
                m[Step.PREPARE_CAMERA_IMU]['imu'],
                parameters,
                joint_refined=joint_refined,
            ))
            sibling = sibling_lens if sibling_lens is not None else (doc.get('diagnostics') or {}).get('sibling_lens')
            cross_rows, cross_lens_summary = assess_cross_lens(
                doc['subject']['lens'],
                calibration_parameters,
                sibling,
                parameters,
                joint_refined=joint_refined,
            )
            rows.extend(cross_rows)
        if Step.GRAVITY in m:
            rows.extend(assess_gravity(GravityResult(**m[Step.GRAVITY]), parameters))
        required = [Step.INTRINSICS, Step.CAMERA_IMU, Step.GRAVITY, Step.TRAJECTORY]
        rows.extend(assess_trajectory(TrajectoryValidation(m.get(Step.TRAJECTORY, {})), parameters))
        base_tag_evaluation = None
        if doc['inputs'].get('base_tag') is not None or Step.BASE_TAG in m:
            bt_checks = (
                assess_base_tag(m[Step.BASE_TAG])
                if Step.BASE_TAG in m
                else assess_base_tag(dict(status='missing', reason='E 段尚未完成'))
            )
            base_tag_evaluation = dict(
                decision=decision(bt_checks, execution_ok=Step.BASE_TAG in m).value,
                checks=bt_checks,
            )
    else:
        required = [Step.TRAJECTORY]
        rows.extend(assess_verification(m.get(Step.TRAJECTORY, {}), doc['subject'].get('name', '现有标定'), parameters))
        base_tag_evaluation = None
    complete = doc['execution']['status'] == 'complete' and all(step in m for step in required)
    result = dict(decision=decision(rows, execution_ok=complete).value, checks=rows, policy_version=POLICY_VERSION)
    if cross_lens_summary is not None:
        result['cross_lens'] = cross_lens_summary
    if base_tag_evaluation is not None:
        result['base_tag'] = base_tag_evaluation
    return result
