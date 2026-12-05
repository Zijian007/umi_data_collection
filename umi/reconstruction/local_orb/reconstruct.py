"""用已准备的单手录像重建本地轨迹，供场景后端调用。"""

from __future__ import annotations

import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from umi.config.parameter_models import ReconstructionParameters
from umi.infra.files import write_json
from umi.infra.terminal import Console
from umi.perception.video.recording import write_times_csv
from umi.reconstruction.estimation.constraint_quality import longest_gap
from umi.reconstruction.backend_result import FusedTrajectory
from umi.reconstruction.estimation.models import ReconstructionContext
from umi.reconstruction.estimation.models import OrbRecordingPaths
from umi.reconstruction.local_orb import attempts
from umi.reconstruction.prepare_recording import PreparedRecording, lock_measured_rear_rotation


class LocalReconstructionFailed(ValueError):
    def __init__(self, reason: str, is_quality_rejected: bool):
        super().__init__(reason)
        self.is_quality_rejected = is_quality_rejected


def reconstruct_prepared(source: Path, recording: PreparedRecording, directory: Path,
                         parameters: ReconstructionParameters, *, poster_layout: Path | None = None, poster_detection=None,
                         detection_cache=None, require_poster_support=False, correct_poster_clock=False,
                         confirm_zupt_visually=False, tag_fusion_enabled: bool = False,
                         maximum_position_support_gap_s: float | None = None,
                         progress_console: Console | None = None) -> tuple[FusedTrajectory, dict]:
    """重建已准备的单手录像，并检查输出覆盖原片时间轴。"""
    active = progress_console or attempts.console
    parameters = lock_measured_rear_rotation(parameters, recording.camera)
    paths = OrbRecordingPaths(directory)
    paths.logs.mkdir(parents=True, exist_ok=True)
    settings = attempts.reconstruction_settings(dict(os.environ), camera_json=recording.camera.files['front'],
        front_mask=recording.camera.files['mask'], output=paths.debug/'settings', parameters=parameters)
    poster_status = None
    if poster_layout is not None:
        if 'rear' not in recording.camera.measurements:
            if tag_fusion_enabled:
                raise ValueError('独立回退海报融合缺少环境镜头完整标定')
            poster_status = dict(status='missing_rear_calibration',enabled=False,actual_error='not_measured')
        else:
            from umi.reconstruction.local_orb import environment_assets as calibration_assets
            manifest = calibration_assets.prepare_poster(source, directory/'environment_poster',
                poster_layout, recording.camera.files['rear'], parameters.poster,
                progress=active.write,
                detection_snapshot=poster_detection, detection_cache=detection_cache)
            settings = replace(settings,poster_manifest=manifest)
    context = ReconstructionContext(paths, settings, parameters, len(recording.video_times_s), recording.cores,
                                    tag_fusion_enabled=tag_fusion_enabled,
                                    maximum_position_support_gap_s=maximum_position_support_gap_s,
                                    correct_poster_clock=correct_poster_clock,
                                    confirm_zupt_visually=confirm_zupt_visually)
    # 始终传真实帧时间，不能根据最后一个被跟踪帧推断总帧数或外推尾部。
    times = paths.debug/'times.csv'
    write_times_csv(recording.paths.dataset/'mav0', times)
    recording_data = replace(recording.data, times_csv=times)
    video = settings.lens.for_video('front', recording.lens_video('front').path)
    try:
        attempt = attempts.run_attempts((video,), recording_data, context,
            recording_name=source.name, require_poster_support=require_poster_support, progress_console=active)
    finally:
        # 独立引擎使用指向准备缓存的软链接；发布资产必须自包含，失败目录也可能重命名。
        for linked in paths.reconstruction.glob('try_*/front/front.mp4'):
            if linked.is_symlink():
                linked.unlink()
                try:
                    os.link(video.path, linked)
                except OSError:
                    shutil.copy2(video.path, linked)
    write_json(directory/'attempts.json', dict(chosen=attempt.chosen, attempts=attempt.attempts, reason=attempt.reason))
    if attempt.reason:
        raise LocalReconstructionFailed(f'独立模式也失败：{attempt.reason}', attempt.is_quality_rejected)
    assert attempt.fusion is not None
    output = attempt.fusion.result
    times_s, evidence = output.video_times_s, output.evidence
    positions, quaternions = output.tum[:, 1:4], output.tum[:, 4:]
    if (len(times_s) != len(recording.video_times_s) or
            not np.allclose(times_s, recording.video_times_s, rtol=0, atol=1e-7)):
        raise ValueError('独立回退轨迹未完整覆盖原录像时间轴')
    if not np.isfinite(positions).all() or not np.isfinite(quaternions).all():
        raise ValueError('独立回退轨迹含非有限值')
    poses = np.tile(np.eye(4), (len(times_s), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(quaternions).as_matrix()
    poses[:, :3, 3] = positions
    poster_status = evidence.get('environment_poster',poster_status)
    tracked = np.zeros(len(times_s), bool)
    for (start, end), kind in evidence['chains']['front']:
        if kind == 'full':
            tracked[start:end+1] = True
    # rot-only 链不计入视觉位置约束。
    result = FusedTrajectory(poses, tracked, tracked.copy(), dict(
        mode='independent', scene_map_priors_used=False, localization_fraction=float(tracked.mean()),
        maximum_visual_gap_s=longest_gap(times_s, tracked), independent=evidence, actual_error='not_measured',
        **(dict(environment_poster=poster_status) if poster_status is not None else {})))
    return result, attempt.attempts[attempt.chosen - 1]
