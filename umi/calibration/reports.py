"""Human presentation of explicit measurements and evaluation; no execution or registry access."""

from __future__ import annotations

import shlex
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

from umi.calibration.models import Decision, Step
from umi.infra.terminal import badge as terminal_badge

if TYPE_CHECKING:
    from umi.calibration.devices import InventoryReport


DISPLAY_NAMES = {
    'trajectory.scale': 'C 段：尺度比（板参考 / 轨迹）',
    'trajectory.board_frames': 'C 段：用于验证的板参考位姿帧数',
    'trajectory.extent': 'C 段：板参考运动范围 (m)',
    'a.corners': 'A 段：标定板角点覆盖（平均每帧）',
    'a.reprojection_mean': 'A 段内参：角点重投影误差均值 (px)',
    'a.reprojection_rms': 'A 段内参：角点重投影误差 RMS (px)',
    'b.corners': 'B 段：标定板角点覆盖（平均每帧）',
    'b.reprojection_mean': 'B 段相机–IMU：角点重投影误差均值 (px)',
    'b.reprojection_rms': 'B 段相机–IMU：角点重投影误差 RMS (px)',
    'intrinsics.coverage_radius': 'A 段：画面覆盖范围（最远角点半径 P99 / 镜头半径）',
    'intrinsics.coverage_directions': 'A 段：边缘覆盖方向帧数（右 / 左 / 下 / 上）',
    'intrinsics.radial_monotonicity': '内参：85° 视野内最小径向导数 dr/dθ（防反解折叠）',
    'intrinsics.fov_band_rms': 'A 段：分视场角带重投影 RMS (px，0–85°)',
    'intrinsics.observations': 'A 段：标定板检测覆盖率；相机到板距离 (m)',
    'camera_imu.excitation': 'B 段：旋转激励（角速度 P95，rad/s）',
    'camera_imu.accel_excitation': 'B 段：平移激励（加速度模长标准差，m/s²）',
    'camera_imu.board_gap': 'B 段：有效标定板最长断板间隔 (s)',
    'camera_imu.time_offset_sign': '相机–IMU：时间偏移符号异常 (ms)',
    'cross_lens.axial_baseline': '双镜头交叉：front–rear 轴向基线 |t_z| (mm)',
    'cross_lens.lateral_offset': '双镜头交叉：front–rear 横向偏移 (mm)',
    'cross_lens.optical_tilt': '双镜头交叉：front–rear 光轴反平行偏斜 (°)',
    'cross_lens.total_rotation': '双镜头交叉：front–rear 相对理想背靠背总偏角 (°)',
    'cross_lens.time_offset_diff': '双镜头交叉：front–rear 相机–IMU 时间差之差 (ms)',
    'gravity.residual': 'D 段：静止重力相对配置值的最大偏差 (m/s²)',
    'gravity.directions': 'D 段：有效静止朝向数',
}

DISPLAY_LIMITS = {
    'intrinsics.observations': '仅供参考',
}


def trajectory_error_lines(result, label='候选标定'):
    lines = [f'## C 段轨迹误差（{label}，相机位置）']
    if not result or result.get('status') != 'ok':
        return lines + ['  无法评估：' + ((result or {}).get('reason') or '尚无有效测量')]
    for key, label, digits in (
        ('ate_se3_rmse_mm', '位置误差 RMSE (mm)', 2), ('ate_se3_p95_mm', '位置误差 95 分位 (mm)', 2),
        ('scale_board_over_trajectory', '尺度比（板参考 / 轨迹）', 4),
        ('ate_sim3_rmse_mm', '允许缩放后的 RMSE (mm，仅诊断)', 2)):
        value = result.get(key)
        lines.append(f'  {label}：{value:.{digits}f}' if value is not None else f'  {label}：未记录')
    scale = result.get('scale_board_over_trajectory')
    if scale is not None and scale > 0:
        lines.append(f'  轨迹距离相对板参考的偏差：{(1/scale-1)*100:+.2f}%')
    lines += [f"  板参考位姿：{result.get('board_frames', 0)} 帧；成功匹配：{result.get('n', 0)} 帧",
              f"  板参考运动范围：{result.get('board_extent_m')} m",
              '  说明：只反映本次共同时间范围内的相机位置，不代表姿态角或夹爪尖误差，也不保证其他任务精度。']
    return lines


def trajectory_diagnostic_lines(result):
    evidences = (result or {}).get('diagnostics', [])
    lines = ['### 诊断过程'] if evidences else []
    for evidence in evidences:
        lines.append(f"  第 {evidence['attempt']} 轮诊断：{'采用' if evidence['selected'] else '未采用'}")
        quality = evidence['quality']
        if quality.get('full_fraction') is not None:
            lines.append(f"    地图位置约束覆盖：{100*quality['full_fraction']:.1f}%；独立地图放置：{quality.get('placements', '未记录')}")
        if evidence['quality'].get('reason'):
            lines.append('    重建检查结果：' + evidence['quality']['reason'])
        for name, visual in evidence.get('visual_by_map', {}).items():
            value = visual.get('ate_sim3_rmse_mm')
            lines.append(f'    融合前视觉 {name}：Sim(3) RMSE {value:.2f} mm' if value is not None
                         else f"    融合前视觉 {name}：{visual.get('reason', '证据不足')}")
        for lens, alignment in evidence.get('alignment', {}).items():
            if alignment:
                lines.append(f"    {lens} 视觉–IMU 初始位置残差：{alignment.get('pos_rms_mm')} mm")
        scale = evidence.get('scale_consistency') or {}
        ratio = scale.get('maximum_change_ratio')
        if ratio is not None:
            lines.append(f'    融合尺度最大变化：{ratio:.3f}×')
        if evidence.get('visual_unavailable') or evidence.get('fusion_unavailable'):
            lines.append('    部分中间诊断不可用，详见运行记录。')
    return lines


def acceptance_lines(checks, *, heading='## 验收检查'):
    """Render acceptance checks as Markdown-compatible structured blocks."""
    order = ('FAIL', 'UNAVAILABLE', 'WARN', 'OK', 'INFO')
    rank = {name: index for index, name in enumerate(order)}
    counts = {name: sum(row['result'] == name for row in checks) for name in order}
    summary = '；'.join(f'{name} {counts[name]}' for name in order if counts[name])
    lines = [heading, f'结果统计：{summary}']
    previous = None
    for row in sorted(checks, key=lambda item: (rank.get(item['result'], len(order)), item['id'])):
        result = row['result']
        if result != previous:
            if previous is not None:
                lines.append('')
            lines.append(f'### {result}')
            previous = result
        check = DISPLAY_NAMES.get(row['id'], row['check'])
        value = row['value']
        if row['id'] == 'trajectory.scale' and isinstance(value, (int, float)):
            value = f'{value:.4f}（相对 1 偏差 {(value - 1) * 100:+.2f}%）'
        if row['id'] == 'intrinsics.observations' and isinstance(value, str) and '；' in value:
            coverage, distance = value.split('；', 1)
            value = f'覆盖率 {coverage}；距离 {distance}'
        limit = DISPLAY_LIMITS.get(row['id'], row['limit'])
        if row['id'] == 'trajectory.scale':
            limit = row['limit'].replace('1 ±', '建议范围 1 ±', 1).replace('（超出', '；超出').replace('）', '')
        lines.append(f'- {check}')
        lines.append(f'  - 数值：{value}')
        lines.extend(textwrap.wrap(f"判定：{limit}", width=108,
                                   initial_indent='  - ', subsequent_indent='    ',
                                   break_long_words=False, break_on_hyphens=False) or ['  - 判定：未记录'])
    return lines


def factory_comparison_lines(result):
    lines = ['## INSV 工厂镜头参数对照（自动运行，仅诊断，不参与标定验收）']
    if not result or result.get('status') == 'comparison_failed':
        return lines + ['  未完成：' + ((result or {}).get('reason') or '尚未执行或没有可用参数')]
    if result.get('mapping_status') == 'fixed':
        lines.append('  固定对应：lens1 = 工作镜头，lens0 = 环境镜头；保留两组原始参数；实拍对照镜头见本次设备标题。')
    else:
        lines.append('  历史报告：两组工厂参数作为映射候选比较，尚未采用固定的工作/环境镜头对应关系。')
    lines += [
              '  1920×1920（名义鱼眼圆 r<=880 px）为实测标定范围；1440×1440 为居中子视野对照。',
              '  留出集误差是图像重投影误差，不是轨迹或法兰真值误差。',
              '  详细数据：factory/comparison.json；射线差异图和角点叠加图：factory/。']
    if not result['native']['consistent']:
        lines.append('  注意：A/B/C/D 工厂参数不同；本次使用 C 段参数，不混合其他录像。')
    if result.get('intrinsics_source') == 'factory':
        lines.append('  本次主参数使用工厂拟合 KB4 + 重新实测 B；当前选用模型不是实测 A。')
    if result.get('intrinsics_source', 'measured') == 'measured':
        lines.append('  本次对照未替代实测 A，正式参数仍来自实测标定。')
    if result.get('fits'):
        lines += ['  C 原片两镜头转换诊断：factory/kb4_fit.json；正式参数来源见本次内参来源与 factory/intrinsics.json。',
                  '  拟合范围为 1920×1920 半幅与有效鱼眼圆（r<=880 px，<=85°）的交集；不代表整个方形画面均有效。',
                  '  拟合误差是相对工厂模型的像素差，不是实拍精度；1440 为居中子视野对照。']
        for name, fit in result['fits'].items():
            label = '工作镜头' if fit['lens_role'] == 'working' else ('环境镜头（无实拍验收）' if result.get('compared_lens', 'working') == 'working' else '环境镜头')
            if fit['status'] == 'failed':
                lines.append(f"    {label} {name}：拟合失败，{fit['reason']}")
                continue
            view_label = '1920' if '1920' in fit['views'] else '1440'
            validation = fit['views'][view_label]
            pixels = validation['regions']['all']['pixels']
            if pixels['rms'] is not None:
                lines.append(f"    {label} {name}：独立网格 RMS {pixels['rms']:.4f} / P95 {pixels['p95']:.4f} / "
                             f"P99 {pixels['p99']:.4f} / 最大 {pixels['maximum']:.4f} px（{view_label} 分辨率）")
            lines.append(f"      圆外样本 {validation['outside_nominal_disc']}；圆内 MEI 无效 {validation['invalid_mei']}；"
                         f"径向导数最小值 {validation['minimum_radial_derivative']:.6f}；"
                         f"OpenCV 反投影不一致 {validation['opencv']['inverse_mismatch_samples']} 个")
            boundary = validation['boundary']['pixels']
            if boundary['maximum'] is not None:
                lines.append(f"      边界探针最大误差 {boundary['maximum']:.4f} px；数值状态 {fit['status']}（非精度验收）")
            limits = validation['orb_slam3_inverse_limits']
            if limits['clipped_radius_samples'] or limits['backward_or_horizon_reference_samples']:
                lines.append(f"      未启用前向域修复的 ORB-SLAM3 反投影范围不兼容：{limits['clipped_radius_samples']} 个半径超出截断范围，"
                             f"{limits['backward_or_horizon_reference_samples']} 个参考方向非前向；不能直接启用全视野候选。")
    if result.get('skipped_frames'):
        lines.append(f"  实拍对照提醒：{result['skipped_frames']}")
    for size, view in result['views'].items():
        board = view['board']
        lines.append(f"  {size}×{size}：板观测采样 {board['sampled_frames']} 帧，共同有效 {board['common_frames']} 帧")
        for name, candidate in view['candidates'].items():
            rays = candidate['rays']
            lines.append(f"    {name}：共同有效射线 {rays['common_valid_points']}/{rays['nominal_disc_points']}；"
                         f"MEI 无效 {rays['invalid_mei_points']}，KB4 无效 {rays['invalid_kb4_points']}")
            for region, metrics in rays['regions'].items():
                label = '中心 1440 子视野' if region == 'measured_crop' else '1440 外圈（1920 实测）'
                angle = metrics['angular_degrees']['p95']
                lines.append(f'      {label}射线方向差 P95：{angle:.4f}°' if angle is not None else f'      {label}：无共同有效射线')
        for name, metrics in board['models'].items():
            value = metrics['heldout_pixels']['rms']
            lines.append(f'    {name} 留出角点 RMS：{value:.3f} px' if value is not None else f'    {name}：留出验证证据不足')
            if size == '1920':
                outer = metrics['regions']['outside_measured_crop']
                lines.append(f"      外围留出角点：{outer['count']} 个；" + (
                    f"RMS {outer['rms']:.3f} px" if outer['count'] else '缺少实拍板证据'))
    return lines


def base_tag_lines(result):
    lines = ['## E 段基座标签外参标定（T_camera_base_tag）']
    if not result:
        return lines + ['  未执行或尚无结果']
    if result.get('status') != 'PASS':
        return lines + ['  失败：' + (result.get('reason') or '未知原因')]
    lines.append(
        f"  标签 ID：{result.get('tag_id')}；边长：{result.get('tag_size_mm')} mm；"
        f"同步模式：{result.get('sync_mode', 'static')}；目标视角：{result.get('target_lens', 'front')}"
    )
    if result.get('observer_serial'):
        lines.append(f"  观测相机：{result['observer_serial']}（使用 front 镜头）")
    lines.append(
        f"  共同内点帧：{result.get('inlier_frames', 0)} 帧；"
        f"旋转张角：{float(result.get('viewpoint_span_deg', 0.0)):.2f}°"
    )
    rms = result.get('reprojection_rms_px')
    p95 = result.get('reprojection_p95_px')
    t_dev = result.get('translation_median_dev_mm')
    r_dev = result.get('rotation_median_dev_deg')
    if rms is not None and p95 is not None:
        lines.append(f'  角点重投影误差：RMS {float(rms):.3f} px / P95 {float(p95):.3f} px')
    if t_dev is not None and r_dev is not None:
        lines.append(f'  单帧闭环中位偏差：平移 {float(t_dev):.3f} mm / 旋转 {float(r_dev):.3f}°')
    lines.append('  外参输出：base_tag_extrinsic.json（执行 install 时自动登记到设备档案）')
    return lines


_DIRECTION_CN = {'right': '右', 'left': '左', 'down': '下', 'up': '上'}


_SHORT_CHECK_LABELS = {
    'a.corners': 'A 角点数',
    'a.reprojection_mean': 'A 重投影均值',
    'intrinsics.coverage_radius': 'A 覆盖半径',
    'intrinsics.coverage_directions': 'A 四向边缘覆盖',
    'intrinsics.radial_monotonicity': 'A 85°径向单调性',
    'intrinsics.fov_band_rms': 'A 分视场带 RMS',
    'b.corners': 'B 角点数',
    'b.reprojection_mean': 'B 重投影均值',
    'camera_imu.excitation': 'B 旋转激励',
    'camera_imu.accel_excitation': 'B 平移激励',
    'camera_imu.board_gap': 'B 最长断板',
    'camera_imu.negative_time_offset': 'B 时间偏移异常',
    'camera_imu.damping_locked': 'B 阻尼锁死',
    'cross_lens.axial_baseline': '轴向基线',
    'cross_lens.lateral_offset': '横向偏移',
    'cross_lens.optical_tilt': '光轴偏斜',
    'cross_lens.total_rotation': '总偏角',
    'cross_lens.time_offset_diff': '时差偏差',
    'trajectory.available': 'C 轨迹可用性',
    'trajectory.ate': 'C 轨迹误差 ATE',
    'trajectory.ate_warn': 'C 轨迹误差提醒',
    'trajectory.scale': 'C 尺度比',
    'trajectory.board_frames': 'C 板参考帧数',
    'trajectory.extent': 'C 移动范围',
    'gravity.execution': 'D 执行状态',
    'gravity.residual': 'D 重力残差',
    'gravity.directions': 'D 静止朝向数',
}

_CHECK_UNITS = {
    'a.reprojection_mean': ' px',
    'b.reprojection_mean': ' px',
    'camera_imu.excitation': ' rad/s',
    'camera_imu.accel_excitation': ' m/s²',
    'camera_imu.board_gap': ' s',
    'camera_imu.negative_time_offset': ' ms',
    'cross_lens.axial_baseline': ' mm',
    'cross_lens.lateral_offset': ' mm',
    'cross_lens.optical_tilt': '°',
    'cross_lens.total_rotation': '°',
    'cross_lens.time_offset_diff': ' ms',
    'trajectory.ate': ' mm',
    'trajectory.ate_warn': ' mm',
    'trajectory.extent': ' m',
    'gravity.residual': ' m/s²',
}


def format_terminal_check(check: dict, *, scope: str | None = None, color: bool | None = None) -> str:
    """Format one WARN/FAIL check compactly for terminal cards (no nested prose)."""
    check_id = str(check.get('id') or '')
    label = _SHORT_CHECK_LABELS.get(check_id, str(check.get('check') or check_id))
    value = check.get('value')
    if isinstance(value, float):
        value_text = f'{value:.4g}' if abs(value) >= 10 else f'{value:.3f}'.rstrip('0').rstrip('.')
    else:
        value_text = str(value)
    unit = _CHECK_UNITS.get(check_id, '')
    raw_limit = str(check.get('limit') or '')
    short_limit = raw_limit.split('（', 1)[0].strip() or raw_limit
    if scope:
        pad = max(0, 5 - sum(2 if ord(ch) > 127 else 1 for ch in scope))
        prefix = f"{scope}{' ' * pad} · "
    else:
        prefix = ''
    return f"{terminal_badge(str(check['result']), color=color)} {prefix}{label} = {value_text}{unit}（要求 {short_limit}）"


def _b_quality_flaws(doc: dict | None, evaluation: dict | None) -> list[str]:
    """Summarize objective B-segment weaknesses from measured evidence (no hardcoded lever-arm guesses)."""
    if not isinstance(doc, dict) or not isinstance(evaluation, dict):
        return []
    flagged_ids = {str(c.get('id') or '') for c in evaluation.get('checks', []) if c.get('result') in ('FAIL', 'WARN')}
    measurements = {key: (item.get('data') or {}) for key, item in (doc.get('measurements') or {}).items() if isinstance(item, dict)}
    solver = (measurements.get(str(Step.CAMERA_IMU)) or {}).get('solver') or {}
    selection = solver.get('selection') or {}
    imu = (measurements.get(str(Step.PREPARE_CAMERA_IMU)) or {}).get('imu') or {}
    flaws: list[str] = []
    if 'camera_imu.board_gap' in flagged_ids and selection.get('max_board_gap_s') is not None:
        flaws.append(f"断板 {float(selection['max_board_gap_s']):.2f} s")
    if 'b.reprojection_mean' in flagged_ids and solver.get('mean_reprojection_px') is not None:
        flaws.append(f"重投影 {float(solver['mean_reprojection_px']):.2f} px")
    if 'camera_imu.accel_excitation' in flagged_ids and imu.get('accel_norm_std_m_s2') is not None:
        flaws.append(f"平移激励偏弱 {float(imu['accel_norm_std_m_s2']):.2f} m/s²")
    if 'camera_imu.excitation' in flagged_ids and imu.get('gyro_norm_p95_rad_s') is not None:
        flaws.append(f"旋转激励偏弱 {float(imu['gyro_norm_p95_rad_s']):.2f} rad/s")
    return flaws


def _cross_lens_spatial_hint(
    cross: dict,
    *,
    front_doc: dict | None = None,
    front_eval: dict | None = None,
    rear_doc: dict | None = None,
    rear_eval: dict | None = None,
) -> str:
    """Explain spatial cross-lens drift strictly from measured evidence without guessing IMU offset."""
    flaw_parts: list[str] = []
    front_flaws = _b_quality_flaws(front_doc, front_eval)
    rear_flaws = _b_quality_flaws(rear_doc, rear_eval)
    if front_flaws:
        flaw_parts.append('front/B ' + '、'.join(front_flaws))
    if rear_flaws:
        flaw_parts.append('rear/B ' + '、'.join(rear_flaws))
    summary = f"基线 {cross['axial_baseline_mm']:.2f} mm / 横偏 {cross['lateral_offset_mm']:.2f} mm"
    is_joint_refined = bool(
        ((front_doc or {}).get('diagnostics') or {}).get('joint_refinement')
        or ((rear_doc or {}).get('diagnostics') or {}).get('joint_refinement')
    )
    if is_joint_refined:
        return (
            f'双板精修后近轴入瞳基线（{summary}）：190° 非中心鱼眼在近轴视场下的有效光学中心内移及单中心 KB4 畸变耦合会使等效基线偏短（X3 正常范围约 20–32 mm）'
        )
    if flaw_parts:
        return (
            f'双镜头空间偏离（{summary}）：单靠交叉无法直接归因单侧，优先改善客观有短板的 B 段'
            f"（{'；'.join(flaw_parts)}），或将双板录像放入 dual/ 执行 ./umi-calib.sh joint <日期目录> --install 联合精修"
        )
    return (
        f'双镜头空间偏离（{summary}）：单靠交叉无法直接归因单侧，可重录平移激励偏弱或断板较多一侧的 B 段'
        '（加大六轴平移、保持连续见板），或将双板录像放入 dual/ 执行 ./umi-calib.sh joint <日期目录> --install 联合精修'
    )


def _trajectory_suggestion(c_data: dict, flagged_ids: set[str], *, lens_prefix: str = '') -> str:
    tag = f'{lens_prefix}/C' if lens_prefix else 'C 段'
    frac = c_data.get('map_position_fraction')
    if isinstance(frac, (int, float)) and frac < 0.90:
        return (
            f'重录 {tag}：视觉位置仅覆盖 {frac * 100:.0f}%，断链片段退化为纯 IMU 积分会显著放大误差/尺度 → '
            '录 25–35 s 平稳运动、避免 > 2.5 rad/s 猛甩或急转出纹理视野'
        )
    sim3 = c_data.get('ate_sim3_rmse_mm')
    scale = c_data.get('scale_board_over_trajectory')
    if (
        'trajectory.scale' in flagged_ids
        and isinstance(sim3, (int, float))
        and sim3 < 12.0
        and isinstance(scale, (int, float))
    ):
        return (
            f'检查 {tag} 尺度：去尺度后轨迹误差 {sim3:.1f} mm，但米制尺度偏 {(scale - 1.0) * 100:+.1f}% → '
            '复核标定板黑框边长（board.tag_size_mm），或重录 25–35 s 带充分六自由度平移的 C 段'
        )
    return (
        f'重录 {tag}：25–35 s、开头静置 2–3 s、板前 20–45 cm 平稳六自由度移动'
        '（范围 > 0.25 m、别猛甩；替换后重跑自动复用 A/B/D）'
    )


def actionable_suggestions(
    doc: dict,
    evaluation: dict | None,
    *,
    lens_prefix: str = '',
    include_cross_lens: bool = True,
    peer_doc: dict | None = None,
    peer_eval: dict | None = None,
) -> list[str]:
    """Generate concise, strictly evidence-based re-recording recommendations for WARN/FAIL checks."""
    if not isinstance(evaluation, dict):
        return []
    flagged = [c for c in evaluation.get('checks', []) if c.get('result') in ('FAIL', 'WARN', 'UNAVAILABLE')]
    if not flagged:
        return []
    flagged_ids = {str(c.get('id') or '') for c in flagged}
    measurements = {key: (item.get('data') or {}) for key, item in (doc.get('measurements') or {}).items() if isinstance(item, dict)}
    a_tag = f'{lens_prefix}/A' if lens_prefix else 'A 段'
    b_tag = f'{lens_prefix}/B' if lens_prefix else 'B 段'
    d_tag = f'{lens_prefix}/D' if lens_prefix else 'D 段'
    suggestions: list[str] = []

    if flagged_ids & {'intrinsics.coverage_radius', 'intrinsics.coverage_directions'}:
        by_dir = ((measurements.get(str(Step.INTRINSICS)) or {}).get('coverage') or {}).get('frames_reaching_by_direction') or {}
        missing = [f"{_DIRECTION_CN[k]}({by_dir.get(k, 0)})" for k in ('right', 'left', 'down', 'up') if by_dir.get(k, 0) < 3]
        target_dir = '、'.join(missing) if missing else '四周外圈'
        suggestions.append(
            f'重录 {a_tag}：缺边缘 {target_dir} → 凑近 15–25 cm 歪转 50°–65° 补扫（别盯小屏幕裁切，保持 ≥ 6 个标签）'
        )
    if 'intrinsics.radial_monotonicity' in flagged_ids:
        suggestions.append(
            f'必须重录 {a_tag}：KB4 畸变曲线在 85° 内出现折叠/平坦极值 → 补齐中环与四周外圈覆盖（避免只拍中心或模糊帧拉歪高阶项）'
        )
        suggestions.append(
            f'优化 {a_tag}：确认 360 4K60、快门 ≥ 1/240s、20–40 cm 慢拍稳（目标重投影 ≤ 0.8 px），检查板面平整无反光'
        )

    if 'camera_imu.negative_time_offset' in flagged_ids or 'camera_imu.damping_locked' in flagged_ids:
        suggestions.append(
            f'必须重录 {b_tag}：出现负时差或求解阻尼锁死 → 重录一段连续见板、动作流畅的 B 段替换'
        )
    else:
        b_notes: list[str] = []
        if 'camera_imu.board_gap' in flagged_ids:
            b_notes.append('±35°–45° 盯紧板、握底部别遮鱼眼（目标断板 ≤ 0.4 s）')
        if flagged_ids & {'camera_imu.excitation', 'camera_imu.accel_excitation'}:
            b_notes.append('加大六轴平移（平移加速度 std ≥ 0.3 m/s²、旋转 1.3–2.0 rad/s）')
        if flagged_ids & {'b.reprojection_mean', 'b.corners'}:
            b_mean = ((measurements.get(str(Step.CAMERA_IMU)) or {}).get('solver') or {}).get('mean_reprojection_px')
            mild_only = (
                'b.corners' not in flagged_ids
                and isinstance(b_mean, (int, float))
                and b_mean <= 1.5
            )
            tail = f'（当前 {b_mean:.2f} px 属轻度超限，若 C 段与双镜头交叉良好可留用）' if mild_only else ''
            b_notes.append(f'70–140°/s 圆润划圈避急甩{tail}')
        if b_notes:
            suggestions.append(f'优化 {b_tag}：' + '；'.join(b_notes))

    cross = evaluation.get('cross_lens')
    if include_cross_lens and isinstance(cross, dict):
        lens_name = (doc.get('subject') or {}).get('lens') or lens_prefix
        front_doc, front_eval = (doc, evaluation) if lens_name == 'front' else (peer_doc, peer_eval)
        rear_doc, rear_eval = (peer_doc, peer_eval) if lens_name == 'front' else (doc, evaluation)
        if flagged_ids & {'cross_lens.axial_baseline', 'cross_lens.lateral_offset'}:
            suggestions.append(_cross_lens_spatial_hint(
                cross, front_doc=front_doc, front_eval=front_eval, rear_doc=rear_doc, rear_eval=rear_eval,
            ))
        elif flagged_ids & {'cross_lens.optical_tilt', 'cross_lens.total_rotation'}:
            is_joint_refined = bool(
                ((front_doc or {}).get('diagnostics') or {}).get('joint_refinement')
                or ((rear_doc or {}).get('diagnostics') or {}).get('joint_refinement')
            )
            if is_joint_refined:
                suggestions.append(
                    f"双板精修后光轴偏斜 {cross['optical_tilt_deg']:.2f}°（超出常规 1.5° 装配公差）→ 建议核查双板固定是否晃动或镜头外壳有无磕碰"
                )
            else:
                suggestions.append(
                    f"双镜头光轴偏斜 {cross['optical_tilt_deg']:.2f}° → 可改善有断板或激励偏弱一侧的 B 段，或将双板录像放入 dual/ 执行 ./umi-calib.sh joint <日期目录> --install 联合精修"
                )
        if 'cross_lens.time_offset_diff' in flagged_ids:
            if cross.get('sibling_origin') == 'batch':
                suggestions.append(
                    f"排查双镜头时差：front {cross['time_offset_front_ms']:.2f} ms vs rear {cross['time_offset_rear_ms']:.2f} ms"
                    '（同机两镜头应接近）→ 优先重录断板更多、重投影更高或出现负值那一侧的 B 段'
                )
            else:
                suggestions.append(
                    f"双镜头时差提醒：对照历史已装 {cross.get('sibling_lens')} → 建议传日期目录成对重标"
                )

    if flagged_ids & {'trajectory.ate', 'trajectory.ate_warn', 'trajectory.scale', 'trajectory.board_frames', 'trajectory.extent', 'trajectory.available'}:
        exec_error = (doc.get('execution') or {}).get('error')
        upstream_failed = (
            isinstance(exec_error, dict)
            and exec_error.get('step') not in (None, str(Step.TRAJECTORY))
            and str(Step.TRAJECTORY) not in measurements
        )
        if upstream_failed:
            suggestions.append(
                f"先解决上游失败步骤（{exec_error.get('step')}）后再继续 C 段轨迹验证（当前 C 段尚未执行，无需重录 C）"
            )
        else:
            suggestions.append(_trajectory_suggestion(measurements.get(str(Step.TRAJECTORY)) or {}, flagged_ids, lens_prefix=lens_prefix))

    if flagged_ids & {'gravity.residual', 'gravity.directions', 'gravity.execution'}:
        suggestions.append(f'重录 {d_tag}：6 个朝向各放稳离手静置 3–4 秒（总长 30–40 s）')
    return suggestions


def cross_lens_lines(evaluation: dict | None) -> list[str]:
    cross = (evaluation or {}).get('cross_lens')
    if not isinstance(cross, dict):
        return []
    t_vec = cross.get('t_front_rear_mm') or [0.0, 0.0, 0.0]
    origin = cross.get('sibling_origin') or 'registry'
    peer_desc = (
        f"同批成对联合验收，来源 {cross.get('sibling_intrinsics_source')}"
        if origin == 'batch'
        else f"历史已装版本 {cross.get('sibling_version')}，来源 {cross.get('sibling_intrinsics_source')}"
    )
    lines = [
        '## 同机双镜头交叉一致性体检（front ↔ rear）',
        f"  对照镜头：{cross.get('sibling_lens')}（{peer_desc}）",
        f"  front→rear 平移向量 (mm)：[{t_vec[0]:.2f}, {t_vec[1]:.2f}, {t_vec[2]:.2f}]"
        f"（轴向 |t_z|={cross['axial_baseline_mm']:.2f} mm，横偏 {cross['lateral_offset_mm']:.2f} mm）",
    ]
    p_front = cross.get('p_front_mm')
    p_rear = cross.get('p_rear_mm')
    if isinstance(p_front, list) and len(p_front) == 3 and isinstance(p_rear, list) and len(p_rear) == 3:
        lines.append(
            f"  各镜头相对 IMU 平移 p (mm)：front=[{p_front[0]:.2f}, {p_front[1]:.2f}, {p_front[2]:.2f}]"
            f" · rear=[{p_rear[0]:.2f}, {p_rear[1]:.2f}, {p_rear[2]:.2f}]"
        )
    lines += [
        f"  相对姿态：光轴反平行偏斜 {cross['optical_tilt_deg']:.2f}°；相对 diag(-1, 1, -1) 总偏角 {cross['total_rotation_deg']:.2f}°",
        f"  时间偏移：front {cross['time_offset_front_ms']:.3f} ms vs rear {cross['time_offset_rear_ms']:.3f} ms"
        f"（差值 {cross['time_offset_diff_ms']:.3f} ms）",
    ]
    warned = any(
        row.get('id', '').startswith('cross_lens.') and row.get('result') in ('WARN', 'FAIL')
        for row in (evaluation or {}).get('checks', [])
    )
    if warned:
        lines.append(
            '  建议：双镜头独立标定的刚体链存在偏离，可复查 B 段录制质量，或将双板录像放入 dual/ 执行联合精修：'
            './umi-calib.sh joint <日期目录> --install'
        )
    return lines


def render(doc):
    subject, execution = doc['subject'], doc['execution']
    evaluation = doc.get('evaluation')
    decision = Decision(evaluation['decision']) if evaluation else Decision.INCOMPLETE
    lens_label = {'front': '工作镜头', 'rear': '环境镜头'}.get(subject['lens'], subject['lens'])
    activation_message = doc.get('activation', {}).get('message', '未查询')
    if activation_message == '该来源当前使用的是另一份标定':
        activation_message = '当前设备仍使用该来源的其他标定版本；本报告版本未启用'
    lines = ['# umi-calib 标定报告' if doc['operation'] == 'calibrate' else '# umi-calib 验证报告（只验证，不标定）',
             '', '## 摘要',
             f"- 设备：{subject['serial']}",
             f"- 镜头：{lens_label}（{subject['lens']}）",
             f"- 执行状态：{execution['status']}",
             f"- 结论：{decision.label}"]
    bt_eval = evaluation.get('base_tag') if evaluation else None
    if bt_eval is not None:
        lines.append(f"- E 段 base_tag 结论：{Decision(bt_eval['decision']).label}（与镜头标定独立验收）")
    lines += ['- 当前启用状态：' + activation_message,
              '- 完整证据、配置和恢复信息：`run/record.json`',
              '- 内参来源：' + ('工厂 MEI 拟合 KB4；A 独立验证、B 重新实测' if subject.get('intrinsics_source') == 'factory' else '实测 KB4')]
    joint_ref = (doc.get('diagnostics') or {}).get('joint_refinement')
    if isinstance(joint_ref, dict):
        ext_src = joint_ref.get('extrinsics_source')
        ext_label = '双 AprilGrid 联合精修' if ext_src == 'dual_aprilgrid_joint' else '双板海报联合精修'
        lines.append(f'- 外参来源：{ext_label}（{ext_src}）')
        before = joint_ref.get('before') or {}
        after = joint_ref.get('after') or {}
        if before and after:
            lines.append(
                f"  - 精修对照：基线 {before.get('axial_baseline_mm', 0.0):.2f} → {after.get('axial_baseline_mm', 0.0):.2f} mm"
                f"；横偏 {before.get('lateral_offset_mm', 0.0):.2f} → {after.get('lateral_offset_mm', 0.0):.2f} mm"
                f"；光轴偏斜 {before.get('optical_tilt_deg', 0.0):.2f}° → {after.get('optical_tilt_deg', 0.0):.2f}°"
            )
        px = joint_ref.get('cross_pixel_rmse') or {}
        meas_px, cand_px = px.get('measured') or {}, px.get('candidate') or {}
        if 'front' in meas_px and 'front' in cand_px and 'rear' in meas_px and 'rear' in cand_px:
            lines.append(
                f"  - 三折留出角点：front {meas_px['front']:.2f} → {cand_px['front']:.2f} px"
                f"；rear {meas_px['rear']:.2f} → {cand_px['rear']:.2f} px"
            )
    if execution.get('error'):
        error = execution['error']
        try:
            label = Step(error['step']).label
        except ValueError:
            label = error['step']
        lines += [f"- 失败阶段：{label}", f"- 失败原因：{error['reason']}"]
    if evaluation:
        lines += ['', *acceptance_lines(evaluation['checks'])]
        suggestions = actionable_suggestions(doc, evaluation)
        if suggestions:
            lines += ['', '## 重录与改进建议', *[f'- {tip}' for tip in suggestions]]
        cross_section = cross_lens_lines(evaluation)
        if cross_section:
            lines += ['', *cross_section]
    measurements = {key: item['data'] for key, item in doc['measurements'].items()}
    if doc['operation'] == 'calibrate' and Step.FACTORY in measurements:
        lines += ['', *factory_comparison_lines(measurements.get(Step.FACTORY))]
    lines += [''] + trajectory_error_lines(measurements.get(Step.TRAJECTORY),
        label='候选标定' if doc['operation'] == 'calibrate' else '已选标定')
    lines += trajectory_diagnostic_lines(measurements.get(Step.TRAJECTORY))
    if Step.BASE_TAG in measurements or bt_eval is not None:
        lines += ['', *base_tag_lines(measurements.get(Step.BASE_TAG))]
        if bt_eval is not None:
            lines += ['', *acceptance_lines(bt_eval['checks'], heading='## E 段验收检查')]
            if not Decision(bt_eval['decision']).installable:
                bt_inputs = (doc.get('inputs') or {}).get('base_tag') or {}
                target_path = (bt_inputs.get('target_video') or {}).get('path')
                if target_path:
                    lines.append(f'  修正 E 段后可单独补跑：./umi-calib.sh base-tag {shlex.quote(str(Path(target_path).parent))} --install')
    lines += ['', '## 阶段耗时']
    step_labels = {step.value: step.label for step in Step}
    for key, timing in execution.get('timings', {}).items():
        if key not in step_labels:
            continue
        lines.append(f"  {step_labels[key]}：{timing['elapsed_s']:.3f} 秒（{timing['status']}）")
    # B 检测名称供已有运行记录展示；当前流程只独立检测 A/C。
    labels = {'camera_intrinsics.select': 'A 空间均衡帧筛选',
              'camera_intrinsics.bag': 'A 求解数据准备（转 bag）', 'camera_intrinsics.solve': 'A 参数求解',
              'camera_imu.select_wait': 'B 阶段等待帧预筛', 'camera_imu.select': 'B 帧预清洗与断板诊断',
              'camera_imu.bag': 'B 求解数据准备（转 bag）', 'camera_imu.solve': 'B 参数求解',
              'camera_imu.bag_wait': 'B 阶段等待求解数据', 'A.detect_wait': 'A 阶段等待板检测',
              'A.detect': 'A 板检测/缓存读取', 'A.pnp': 'A 覆盖评估',
              'B.detect': 'B 板检测/缓存读取', 'B.pnp': 'B 覆盖评估', 'C.detect': 'C 板检测/缓存读取',
              'candidate.detect_wait': 'C 阶段等待板检测',
              'candidate.trajectory': 'C 轨迹重建', 'candidate.reference': 'C 标定板参考计算',
              'candidate.diagnostics': 'C 分层诊断'}
    if execution.get('details'):
        lines += ['', '### 本轮子步骤耗时（各项可能重叠，不可直接相加作为总耗时）']
        lines += [f"  {labels[key]}：{timing['elapsed_s']:.3f} 秒" for key, timing in execution['details'].items() if key in labels]
    if doc['operation'] == 'calibrate' and decision.installable:
        lines += ['手动安装：', '  ./umi-calib.sh install ' + shlex.quote(doc['output'])]
    lines += ['', '## 说明', 'WARN 表示诊断提醒；INCOMPLETE 表示证据不足或执行未完成，不能安装。']
    return '\n'.join(lines)+'\n'


def write_report(output, doc):
    (Path(output)/'report.txt').write_text(render(doc), encoding='utf-8')


def _format_version_summary(version: dict) -> str:
    summary = version.get('summary') or {}
    parts: list[str] = []
    if version['lens'] == 'base_tag':
        rms = summary.get('reprojection_rms_px')
        inliers = summary.get('inlier_frames')
        if isinstance(rms, (int, float)):
            parts.append(f'RMS {rms:.2f}px')
        if isinstance(inliers, int):
            parts.append(f'{inliers}帧')
        return ' '.join(parts)
    if version['lens'] == 'flange_camera':
        rms = summary.get('reproj_rmse_px')
        loop_mm = summary.get('loop_board_trans_rms_mm')
        if isinstance(rms, (int, float)):
            parts.append(f'RMS {rms:.2f}px')
        if isinstance(loop_mm, (int, float)):
            parts.append(f'闭环 {loop_mm:.2f}mm')
        return ' '.join(parts)
    if isinstance(summary.get('a_reproj_px'), (int, float)):
        parts.append(f"A={summary['a_reproj_px']:.2f}px")
    if isinstance(summary.get('b_reproj_px'), (int, float)):
        parts.append(f"B={summary['b_reproj_px']:.2f}px")
    if isinstance(summary.get('c_ate_mm'), (int, float)):
        parts.append(f"C={summary['c_ate_mm']:.2f}mm")
    if isinstance(summary.get('toff_ms'), (int, float)):
        parts.append(f"toff={summary['toff_ms']:.2f}ms")
    return ' '.join(parts)


def show_inventory(inventory_report: InventoryReport, *, show_all: bool = False) -> None:
    def _version_detail(version):
        if not version['ok']:
            return version['error']
        if version['lens'] == 'base_tag':
            tag_id = version.get('tag_id')
            size_mm = version.get('tag_size_mm')
            note = f"（{version['note']}）" if version.get('note') else ''
            detail = f'tag {tag_id} / {size_mm} mm{note}'
        elif version['lens'] == 'flange_camera':
            parts = [part for part in (version.get('flange_link'), version.get('arm')) if part]
            base = ' / '.join(parts) or 'measured'
            note = f"（{version['note']}）" if version.get('note') else ''
            detail = f'{base}{note}'
        else:
            detail = version.get('intrinsics_source', '?')
            ext_src = version.get('extrinsics_source') or (version.get('summary') or {}).get('extrinsics_source')
            if ext_src in ('dual_aprilgrid_joint', 'dual_poster_joint'):
                detail = f'{detail} · 双板精修'
            if version.get('legacy_resolution'):
                detail = f'{detail}（历史 1440 归档）'
        summary_text = _format_version_summary(version)
        return f'{detail} · {summary_text}' if summary_text else detail

    def _format_device_row(version, *, mark_state: bool) -> str:
        status_text = 'OK' if version['ok'] else 'FAIL'
        version_id = version.get('version') or '-'
        date_text = (version.get('installed_at') or '')[:10]
        date_part = f'  {date_text}' if date_text else ''
        prefix = ('* [当前] ' if version.get('current') else '  [归档] ') if mark_state else ''
        return f"  {prefix}{version['lens']:<13} {status_text:<4} {version_id}{date_part}  {_version_detail(version)}"

    for device in inventory_report.get('devices', []):
        print(f"{device['serial']} [{device['status']}] 当前镜头参数")
        if device['calibration_owner'] != device['serial']:
            print(f"  借用来源：{device['calibration_owner']}")
        all_versions = list(device['versions'])
        if show_all:
            lens_order = {'front': 0, 'rear': 1, 'base_tag': 2, 'flange_camera': 3}
            ordered = sorted(
                all_versions,
                key=lambda row: (
                    lens_order.get(row['lens'], 9),
                    0 if row.get('current') else 1,
                    row.get('installed_at') or '',
                    row.get('version') or '',
                ),
            )
            # Within each lens keep current first, then newest archived first.
            grouped: list[dict] = []
            for lens_name in ('front', 'rear', 'base_tag', 'flange_camera'):
                lens_rows = [row for row in ordered if row['lens'] == lens_name]
                current_rows = [row for row in lens_rows if row.get('current')]
                archived_rows = sorted(
                    (row for row in lens_rows if not row.get('current')),
                    key=lambda row: (row.get('installed_at') or '', row.get('version') or ''),
                    reverse=True,
                )
                grouped.extend(current_rows)
                grouped.extend(archived_rows)
            for version in grouped:
                print(_format_device_row(version, mark_state=True))
        else:
            visible = [row for row in all_versions if row.get('current', True) or not row['ok']]
            archived_ok_count = sum(1 for row in all_versions if not row.get('current', True) and row['ok'])
            for version in visible:
                mark = not version.get('current', True)
                print(_format_device_row(version, mark_state=mark))
            if archived_ok_count:
                print(f'  （另有 {archived_ok_count} 个历史归档，运行 ./umi-calib.sh devices --all 查看；回滚直接 ./umi-calib.sh install <版本ID>）')
        if not any(version['lens'] == 'rear' for version in all_versions):
            print('  rear     未登记')
        for error in device['errors']:
            print(f'  FAIL：{error}')
    if 'kit' in inventory_report:
        kit = inventory_report['kit']
        print(f"套件 {kit['id']}：{'OK' if kit['ok'] else 'FAIL'}（标定绑定检查）")
        for arm, row in kit['arms'].items():
            print(f"  {arm} / {row['serial']}")
            for lens in ('front', 'rear'):
                version = row[lens]
                print(f"    {lens}：{'OK' if version['ok'] else '未验收/不可用'} / {_version_detail(version)}")
            if 'base_tag' in row:
                version = row['base_tag']
                print(f"    base_tag：{'OK' if version['ok'] else '不可用'} / {_version_detail(version)}")
            if 'flange_camera' in row:
                version = row['flange_camera']
                print(f"    flange_camera：{'OK' if version['ok'] else '不可用'} / {_version_detail(version)}")
            for error in row['errors']:
                print(f'    FAIL：{error}')
        for error in kit['errors']:
            print(f'  FAIL：{error}')
        print('仅检查当前标定资产与来源选择；原片匹配、夹爪安装资产及双镜头组合实测未检查。')
    for error in inventory_report.get('errors', []):
        print(f'FAIL：{error}')
