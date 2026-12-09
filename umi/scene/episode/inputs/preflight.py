"""检查原片的可解码性、IMU 与曝光。"""

from __future__ import annotations

import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from umi.config.reconstruction import load_reconstruction
from umi.core import frame
from umi.devices.x3 import imu_reader
from umi.devices.x3 import insv_reader
from umi.infra.execution import daemon_map
from umi.config.parameter_models import ReconstructionParameters




class RecordingCheckError(RuntimeError):
    pass


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    message: str
    metrics: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status != 'FAIL'


@dataclass
class RecordingCheckReport:
    path: str
    passed: bool
    checks: list[CheckResult] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass
class EpisodeCheckReport:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    videos: dict[str, RecordingCheckReport] = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)


def check_stream(path: Path) -> CheckResult:
    try:
        import av
        with av.open(str(path)) as container:
            streams = list(container.streams.video)
            geometry = [dict(w=s.codec_context.width, h=s.codec_context.height) for s in streams]
            rate = float(streams[0].average_rate or 0) if streams else 0.
            good = frame.detect_profile_from_streams(geometry) == frame.PROFILE and abs(rate - frame.FPS_SRC) <= frame.FPS_TOLERANCE
            return CheckResult('video_stream', 'PASS' if good else 'FAIL',
                '视频流符合 X3 360 4K60' if good else '视频流不符合 X3 360 4K60', dict(streams=geometry, fps=rate))
    except (OSError, ValueError, RuntimeError) as error:
        return CheckResult('video_stream', 'FAIL', f'无法读取视频容器：{error}')


def check_imu(path: Path, parameters: ReconstructionParameters) -> tuple[CheckResult, dict | None]:
    try:
        imu = imu_reader.read_imu_and_meta(path)
    except (OSError, ValueError, RuntimeError) as error:
        return CheckResult('imu_integrity', 'FAIL', f'无法读取 IMU：{error}'), None
    times = np.asarray(imu['t_s'])
    status = imu.get('integrity', {}).get('status')
    if (len(times) < 2 or not np.isfinite(times).all() or not np.all(np.diff(times) > 0)
            or not all(np.isfinite(imu[name]).all() for name in ('acc', 'gyr')) or status != 'OK'):
        return CheckResult('imu_integrity', 'FAIL', 'IMU 数据或时间戳无效', dict(integrity=imu.get('integrity'))), None
    duration = float(times[-1] - max(0., times[0]))
    metrics = dict(samples=len(times), duration_s=duration, integrity=imu.get('integrity'))
    if duration < parameters.recording_preflight.minimum_duration_s:
        return CheckResult('imu_integrity', 'FAIL', '录像有效时长过短', metrics), None
    return CheckResult('imu_integrity', 'PASS', 'IMU 完整性正常', metrics), imu


def check_initial_static(imu: dict, parameters: ReconstructionParameters) -> CheckResult:
    times = np.asarray(imu['t_s'])
    mask = (times >= 0) & (times <= parameters.recording_preflight.static_window_s)
    if np.count_nonzero(mask) < 20:
        return CheckResult('initial_static', 'UNKNOWN', '开头静止窗口采样不足')
    acc = np.linalg.norm(imu['acc'][mask], axis=1)
    gyro = np.linalg.norm(imu['gyr'][mask], axis=1)
    mean, std, p95 = float(acc.mean()), float(acc.std()), float(np.percentile(gyro, 95))
    preflight = parameters.recording_preflight
    good = (abs(mean - imu_reader.G0) <= preflight.maximum_static_gravity_deviation_m_s2
            and std <= preflight.maximum_static_acc_std_m_s2 and p95 <= preflight.maximum_static_gyro_rad_s)
    return CheckResult('initial_static', 'PASS' if good else 'WARN',
        '开头静止质量正常' if good else '开头静止质量不足；以视觉定位和融合质量继续判断',
        dict(acc_mean_m_s2=mean, acc_std_m_s2=std, gyro_p95_rad_s=p95))


def check_exposure(path: Path, parameters: ReconstructionParameters) -> CheckResult:
    try:
        records = insv_reader.records_by_id(insv_reader.parse_trailer(path))
        if 4 not in records:
            return CheckResult('exposure', 'UNKNOWN', '缺少曝光记录')
        exposure_records = insv_reader.read_record_bytes(path, records[4])
        if not exposure_records or len(exposure_records) % 16:
            return CheckResult('exposure', 'UNKNOWN', '曝光记录格式无法识别')
        shutters = np.array([item[1] for item in struct.iter_unpack('<Qd', exposure_records)])
        if not np.isfinite(shutters).all() or np.any(shutters <= 0):
            return CheckResult('exposure', 'UNKNOWN', '曝光记录含无效数值')
        median, cv = float(np.median(shutters)), float(shutters.std() / shutters.mean())
        preflight = parameters.recording_preflight
        metrics = dict(median_shutter_s=median, exposure_cv=cv)
        if median > preflight.maximum_shutter_s:
            return CheckResult(
                'exposure',
                'FAIL',
                f'快门过慢（中位 {median * 1000:.1f} ms > 上限 {preflight.maximum_shutter_s * 1000:g} ms）',
                metrics,
            )
        if cv > preflight.maximum_shutter_variation:
            return CheckResult(
                'exposure',
                'WARN',
                f'快门波动较大（CV={cv:.2f} > {preflight.maximum_shutter_variation:g}，疑似自动曝光；'
                '建议锁定手动快门，本次以视觉与融合质量继续判断）',
                metrics,
            )
        return CheckResult('exposure', 'PASS', '快门和曝光稳定性正常', metrics)
    except (OSError, ValueError, RuntimeError, struct.error) as error:
        return CheckResult('exposure', 'UNKNOWN', f'无法评估曝光：{error}')


def check_video(path: Path, parameters: ReconstructionParameters | None = None) -> RecordingCheckReport:
    parameters = parameters or load_reconstruction()
    checks = [check_stream(path)]
    result, imu = check_imu(path, parameters)
    checks.append(result)
    if imu is not None:
        checks.append(check_initial_static(imu, parameters))
    # 已有米制场景地图，不用任务加速度变化重新判断建图尺度可观测性。
    checks.append(check_exposure(path, parameters))
    reasons = [item.message for item in checks if not item.passed]
    return RecordingCheckReport(str(path), not reasons, checks, reasons)


def check_episode(episode, parameters: ReconstructionParameters | None = None) -> EpisodeCheckReport:
    parameters = parameters or episode.scene.parameters
    def check(item):
        arm, video = item
        return arm, check_video(video, parameters)

    items = tuple(episode.recordings.items())
    recording_reports = dict(daemon_map(check, items)) if len(items) > 1 else dict(check(item) for item in items)
    reasons = [f'[{arm}] {message}' for arm, report in recording_reports.items() for message in report.reasons]
    missing = set(episode.expected_arms) - set(episode.recordings.keys())
    if missing:
        reasons.append('录像不完整，缺少：' + ', '.join(sorted(missing)))
    parameters = asdict(parameters.recording_preflight)
    return EpisodeCheckReport(not reasons, reasons, recording_reports, parameters)
