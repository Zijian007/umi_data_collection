"""以候选录像的时间轴测量夹爪开口与标签中心距。"""

from dataclasses import dataclass

from umi.core.arms import arm_label
from umi.infra.terminal import Console
from umi.perception.gripper import distance as gripper_distance
from umi.perception.gripper import width as gripper_width
from umi.perception.gripper.distance import TagDistanceRequest, TagDistanceResult, TagPoseQuality
from umi.perception.gripper.width import WidthResult
from umi.store import layout
from umi.scene.models import Episode
from umi.reconstruction.prepare_recording import PreparedRecording

console = Console('场景')


@dataclass(frozen=True)
class ArmMeasurements:
    width: WidthResult | None
    tag_distance: TagDistanceResult | None


def _distance_summary_line(hand: str, report: dict) -> str:
    acceptance = report.get('acceptance') or {}
    parts = [f'{hand} 夹爪测距通过']
    valid_rows = acceptance.get('valid_rows')
    total_rows = report.get('rows')
    valid_fraction = report.get('valid_fraction')
    if valid_rows is not None and total_rows is not None and valid_fraction is not None:
        parts.append(f'有效 {valid_rows}/{total_rows} 帧（{valid_fraction:.1%}）')
    elif valid_fraction is not None:
        parts.append(f'有效 {valid_fraction:.1%}')
    if (longest := acceptance.get('longest_missing_frames')) is not None:
        parts.append(f'最长缺 {longest} 帧')
    if (elapsed_s := (report.get('detection') or {}).get('elapsed_s')) is not None and elapsed_s >= 0.5:
        parts.append(f'{elapsed_s:.1f}s')
    return ' · '.join(parts)


def measure(episode: Episode, arm: str, recording: PreparedRecording, video_offset_s: float,
            *, console: Console | None = None) -> ArmMeasurements:
    """Measure each hand and report whether the gripper channel met its coverage criteria."""
    active = console or globals()['console']
    hand = arm_label(arm)
    parameters = episode.scene.parameters.measurements
    camera = recording.camera
    width_result = None
    if 'width' in camera.files:
        active.write(f'{hand} 提取指尖标记开合宽度', recording=episode.root.name, step=(2, 3), visible=False)
        width_result = gripper_width.process(
            episode.recordings[arm],
            camera.width_measurement,
            recording.video_times_s,
            video_offset_s,
            layout.metadata(episode.root, 'cache/gripper_width'),
            episode.recording_refs[arm]['sha256'],
            calibration_sha256=camera.asset_hashes['width'],
            max_gap_s=parameters.gripper_width.maximum_interpolation_gap_s,
            closed_threshold_mm=parameters.gripper_width.closed_threshold_mm,
        )
    distance_result = None
    if 'tag_distance' in camera.files:
        active.write(f'{hand} 计算夹爪标签中心三维间距', recording=episode.root.name, step=(2, 3), visible=False)
        request = TagDistanceRequest(
            video=episode.recordings[arm],
            recording_sha256=episode.recording_refs[arm]['sha256'],
            measurement=camera.tag_distance_measurement,
            camera=camera.measurements['front'],
            video_times_s=recording.video_times_s,
            episode_offset_s=video_offset_s,
            measurement_sha256=camera.asset_hashes['tag_distance'],
            camera_sha256=camera.asset_hashes['front'],
            quality=TagPoseQuality(
                parameters.gripper_tags.maximum_reprojection_error_px,
                parameters.gripper_tags.maximum_center_ambiguity_mm,
            ),
            min_valid_fraction=parameters.gripper_tags.minimum_valid_fraction,
            max_missing_frames=parameters.gripper_tags.maximum_missing_frames,
            verified_gap_recovery=parameters.gripper_tags.verified_gap_recovery,
            roi_px=tuple(parameters.gripper_tags.roi_px),
            detection_times_s=recording.full_video_times_s,
        )
        distance_result = gripper_distance.process(
            request,
            layout.metadata(episode.root, 'cache'),
            strict=False,
            progress=lambda message: active.write(
                f'{hand} {message}',
                recording=episode.root.name,
                step=(2, 3),
                visible='双向夹爪标签补检' in message,
            ),
        )
        if distance_result.report.get('acceptance', {}).get('passed', True):
            active.write(_distance_summary_line(hand, distance_result.report),
                         recording=episode.root.name, step=(2, 3))
        else:
            warning = gripper_distance.TagDistanceAcceptanceError(distance_result.report)
            active.write(f'{hand} 夹爪测距未通过 · {warning}（保留轨迹及测距有效标记）',
                         recording=episode.root.name, step=(2, 3), state='提醒')
    return ArmMeasurements(width_result, distance_result)
