"""评估冻结的双手轨迹相对误差及单目双板光心精度。"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from umi.core.geometry import (
    camera_from_flange,
    fit_point_similarity,
    relative_pose_series,
    resample_pose_series,
    validate_transform,
    validate_transforms,
)
from umi.infra import provenance
from umi.store.task_results import (
    SCENE_RESULT_VERSION,
    pose_rows,
    read_result,
    result_paths,
    validate_result,
)


def _relative_pose_errors(reference, measured) -> dict:
    """实测固定双法兰参考下的绝对相对位姿误差；不拟合 SE3/Sim3。"""
    reference = validate_transform(reference)
    measured = np.asarray(measured, float)
    if measured.ndim != 3 or measured.shape[1:] != (4, 4) or not len(measured):
        raise ValueError('相对位姿参考比较需要非空 N×4×4 轨迹')
    for pose in measured:
        validate_transform(pose)
    position = np.linalg.norm(measured[:, :3, 3] - reference[:3, 3], axis=1)
    rotation = np.degrees(Rotation.from_matrix(reference[:3, :3].T @ measured[:, :3, :3]).magnitude())

    def metrics(errors):
        return dict(rmse=float(np.sqrt(np.mean(errors**2))), p95=float(np.percentile(errors, 95)),
                    maximum=float(errors.max()))

    return dict(position_error_m=metrics(position), rotation_error_deg=metrics(rotation), alignment='none')


def evaluate_rigid_pair(run_dir: Path, reference_path: Path) -> dict:
    """用实测固定夹具参考评估已发布的双手位姿轨迹。"""
    run = run_dir.expanduser().resolve()
    paths = result_paths(run)
    if not paths.manifest.is_file():
        paths = result_paths(run / 'results')
    manifest_path = paths.manifest
    manifest_hash = provenance.file_hash(manifest_path)
    manifest = read_result(paths)
    if (manifest.get('kind') != 'umi_scene_episode'
            or manifest.get('schema_version') != SCENE_RESULT_VERSION or manifest.get('status') != 'ok'
            or manifest.get('arms') != dict(left='left', right='right')):
        raise ValueError('固定夹具评估需要同一坐标系下的完整双手成功结果')
    coordinates = validate_result(paths, manifest)
    reference_path = reference_path.expanduser().resolve()
    reference_hash = provenance.file_hash(reference_path)
    reference = json.loads(reference_path.read_text())
    fields = {'kind', 'schema_version', 'measurement_note', 'T_left_flange_right_flange', 'interval_s',
              'maximum_position_error_m', 'maximum_rotation_error_deg', 'maximum_interpolation_gap_s'}
    if (not isinstance(reference, dict) or set(reference) != fields
            or reference.get('kind') != 'umi_rigid_pair_reference' or reference.get('schema_version') != 1
            or not isinstance(reference.get('measurement_note'), str) or not reference['measurement_note'].strip()):
        raise ValueError('需要完整的 umi_rigid_pair_reference v1：位姿、区间、三项上限和实测依据 measurement_note')
    expected = validate_transform(reference['T_left_flange_right_flange'])
    interval = np.asarray(reference['interval_s'], float)
    limits = np.array([reference['maximum_position_error_m'], reference['maximum_rotation_error_deg'],
                       reference['maximum_interpolation_gap_s']], float)
    if (interval.shape != (2,) or not np.isfinite(interval).all() or interval[1] <= interval[0]
            or limits.shape != (3,) or not np.isfinite(limits).all() or np.any(limits <= 0)):
        raise ValueError('夹具区间和误差/插值上限必须为有效的有限数值')
    trajectories = {}
    for arm in ('left', 'right'):
        path = paths.published / arm / 'trajectory.csv'
        asset_name = path.relative_to(paths.published).as_posix()
        if asset_name not in manifest['assets']:
            raise ValueError('被评估的法兰轨迹未登记在资产哈希中')
        values = np.asarray(list(pose_rows(path)), float)
        if provenance.file_hash(path) != manifest['assets'][asset_name]:
            raise ValueError('评估期间法兰轨迹发生变化')
        if values.ndim != 2 or values.shape[1] != 8 or not np.isfinite(values).all():
            raise ValueError('法兰轨迹格式或数值无效')
        times = values[:, 0]
        if len(times) < 2 or not np.all(np.diff(times) > 0):
            raise ValueError(f'{arm} 法兰时间必须包含至少两个有限且严格递增的时间戳')
        if not np.allclose(np.linalg.norm(values[:, 4:], axis=1), 1., atol=1e-5):
            raise ValueError('法兰四元数不是单位四元数')
        poses = np.tile(np.eye(4), (len(times), 1, 1))
        poses[:, :3, :3] = Rotation.from_quat(values[:, 4:]).as_matrix()
        poses[:, :3, 3] = values[:, 1:4]
        trajectories[arm] = times, poses
    start = max(trajectory[0][0] for trajectory in trajectories.values())
    end = min(trajectory[0][-1] for trajectory in trajectories.values())
    if interval[0] < start or interval[1] > end:
        raise ValueError('夹具评估区间必须完整落在双手共同时间内，禁止截短或外推')
    left_times = trajectories['left'][0]
    query = left_times[(left_times >= interval[0]) & (left_times <= interval[1])]
    if len(query) < 2:
        raise ValueError('夹具区间共同样本不足')
    poses, gaps = {}, []
    for arm, (times, matrices) in trajectories.items():
        right = np.clip(np.searchsorted(times, query), 0, len(times)-1)
        left = np.maximum(right-1, 0)
        exact = np.abs(times[right]-query) <= 1e-9
        gaps.extend(np.where(exact, 0., times[right]-times[left]))
        gaps.extend(np.diff(np.r_[interval[0], times[(times > interval[0]) & (times < interval[1])], interval[1]]))
        poses[arm] = resample_pose_series(times, matrices, query)
    measured = relative_pose_series(poses['left'], poses['right'])
    metrics = _relative_pose_errors(expected, measured)
    reasons = []
    if manifest.get('synchronization', {}).get('confirmed') is not True:
        reasons.append('synchronization_unconfirmed')
    if max(gaps) > limits[2]:
        reasons.append('interpolation_gap_exceeded')
    passed = (metrics['position_error_m']['maximum'] <= limits[0]
              and metrics['rotation_error_deg']['maximum'] <= limits[1])
    # 防止离线报告比较到评估期间被替换的输入。
    if (provenance.file_hash(manifest_path) != manifest_hash
            or provenance.file_hash(reference_path) != reference_hash):
        raise ValueError('评估期间结果或参考发生变化')
    return dict(kind='umi_relative_pose_evaluation', schema_version=1,
                status='not_ready' if reasons else 'passed' if passed else 'failed',
                not_ready_reasons=reasons, frame_id=coordinates.frame_id,
                run=str(paths.run), result_sha256=manifest_hash,
                reference=dict(path=str(reference_path), sha256=reference_hash, definition=reference),
                interval_s=interval.tolist(), sampled_interval_s=[float(query[0]), float(query[-1])],
                samples=len(query), maximum_interpolation_gap_s=float(max(gaps)),
                synchronization=manifest.get('synchronization'), **metrics)


def _strict_increasing_times(values, label: str) -> np.ndarray:
    times = np.asarray(values, dtype=float)
    if times.ndim != 1 or len(times) == 0 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f'{label} 必须为非空、有限且严格递增的时间序列')
    return times


def _summary_metrics(values: np.ndarray) -> dict[str, float]:
    return dict(
        rmse=float(np.sqrt(np.mean(values**2))),
        p95=float(np.percentile(values, 95)),
        maximum=float(np.max(values)),
    )


def read_board_reference(path: Path, *, min_tags: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """读取前镜头 AprilGrid PnP 参考真值（.npz 或 .jsonl），返回 `(times_s, T_board_camera)`。"""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f'找不到标定板参考文件：{source}')
    if source.suffix.lower() == '.npz':
        with np.load(source, allow_pickle=False) as data:
            if 'times' in data and 'T_board_camera' in data:
                raw_times, raw_poses = data['times'], data['T_board_camera']
            elif 't' in data and 'poses' in data:
                raw_times, raw_poses = data['t'], data['poses']
            else:
                raise ValueError(f'NPZ 参考文件缺少 times/T_board_camera 或 t/poses 字段：{source}')
    elif source.suffix.lower() == '.jsonl':
        rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
        rows = [row for row in rows if row.get('n_tags', 0) >= min_tags and row.get('T') is not None]
        if not rows:
            raise ValueError(f'JSONL 参考文件中没有有效标定板参考帧（n_tags >= {min_tags}）：{source}')
        raw_times = [row['t'] for row in rows]
        raw_poses = [row['T'] for row in rows]
    else:
        raise ValueError(f'不支持的参考文件格式（仅支持 .npz / .jsonl）：{source}')
    times = _strict_increasing_times(raw_times, '标定板参考时间戳')
    poses = validate_transforms(raw_poses)
    if len(poses) != len(times):
        raise ValueError('标定板参考时间戳与位姿帧数不一致')
    return times, poses


def _resolve_published_paths(task_or_results_dir: Path):
    run = Path(task_or_results_dir).expanduser().resolve()
    paths = result_paths(run)
    if not paths.manifest.is_file() and (run / 'results').exists():
        paths = result_paths(run / 'results')
    return paths


def _read_named_trajectory_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not csv_path.is_file():
        raise ValueError(f'找不到轨迹文件：{csv_path}')
    required = ('t_video_s', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
    with csv_path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(column not in reader.fieldnames for column in required):
            raise ValueError(f'轨迹 CSV 缺少必需列 {required}：{csv_path}')
        rows = [[float(row[column]) for column in required] for row in reader]
    if len(rows) < 2:
        raise ValueError(f'轨迹 CSV 至少需要 2 帧：{csv_path}')
    values = np.asarray(rows, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f'轨迹 CSV 含无效数值：{csv_path}')
    times = _strict_increasing_times(values[:, 0], '轨迹 t_video_s')
    positions = values[:, 1:4]
    quaternions = values[:, 4:8]
    if not np.allclose(np.linalg.norm(quaternions, axis=1), 1.0, atol=1e-5):
        raise ValueError(f'轨迹四元数不是单位四元数：{csv_path}')
    return times, positions, quaternions


def load_published_camera_trajectory(task_or_results_dir: Path, arm: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """读取并校验已发布任务轨迹，还原为工作镜头光心位姿系列 `(video_times_s, T_world_camera, metadata)`。"""
    paths = _resolve_published_paths(task_or_results_dir)
    manifest = read_result(paths)
    if (manifest.get('kind') != 'umi_scene_episode'
            or manifest.get('schema_version') != SCENE_RESULT_VERSION
            or manifest.get('status') != 'ok'):
        raise ValueError(f'任务未发布有效成功结果：{paths.published}')
    coordinates = validate_result(paths, manifest)
    arm_results = manifest.get('arm_results') or {}
    if arm not in arm_results:
        raise ValueError(f'发布结果中缺少 {arm} 手的标定几何：{paths.manifest}')
    csv_path = paths.published / arm / 'trajectory.csv'
    times, positions, quaternions = _read_named_trajectory_csv(csv_path)
    flange = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
    flange[:, :3, :3] = Rotation.from_quat(quaternions).as_matrix()
    flange[:, :3, 3] = positions
    camera_poses = flange @ np.linalg.inv(camera_from_flange(arm_results[arm]))
    serial = (manifest.get('kit', {}).get('arms', {}).get(arm, {}).get('serial')
              or (manifest.get('inputs', {}).get('cameras') or {}).get(arm, {}).get('serial'))
    front_json = (paths.evidence / 'devices' / serial / 'front.json') if serial else None
    if front_json is None or not front_json.is_file():
        front_json = next(iter(sorted(paths.evidence.glob('devices/*/front.json'))), None)
    metadata = dict(
        result=str(paths.published),
        backend=coordinates.backend,
        frame_id=coordinates.frame_id,
        arm=arm,
        front_calibration_sha256=provenance.file_hash(front_json) if front_json is not None and front_json.is_file() else None,
    )
    return times, camera_poses, metadata


def score_optical_center_trajectory(
    reference_times: np.ndarray,
    reference_poses: np.ndarray,
    video_times: np.ndarray,
    camera_poses: np.ndarray,
    *,
    align_window_s: float = 5.0,
) -> dict:
    """用前段刚体对齐 + 后续真值误差与全程 SE(3)/Sim(3) 评估工作镜头光心轨迹精度。"""
    if not math.isfinite(align_window_s) or align_window_s <= 0:
        raise ValueError('--align-window-s 必须是有限正数')
    ref_times = _strict_increasing_times(reference_times, '标定板参考时间戳')
    ref_poses = validate_transforms(reference_poses)
    if len(ref_times) != len(ref_poses):
        raise ValueError('标定板参考时间戳与位姿长度不一致')
    vid_times = _strict_increasing_times(video_times, '预测轨迹时间戳')
    if len(vid_times) < 2:
        raise ValueError('预测轨迹至少需要 2 帧')
    pred_poses = validate_transforms(camera_poses)
    if len(vid_times) != len(pred_poses):
        raise ValueError('预测轨迹时间戳与位姿长度不一致')

    common = (ref_times >= vid_times[0] - 1e-9) & (ref_times <= vid_times[-1] + 1e-9)
    matched_times = ref_times[common]
    matched_ref = ref_poses[common]
    if len(matched_times) < 4:
        raise ValueError(f'共同区间内有效参考帧不足（仅 {len(matched_times)} 帧，至少需要 4 帧）')

    predicted = resample_pose_series(
        vid_times, pred_poses, np.clip(matched_times, vid_times[0], vid_times[-1])
    )
    early = matched_times < align_window_s
    if np.count_nonzero(early) < 3:
        early = matched_times < matched_times[0] + align_window_s
    if np.count_nonzero(early) < 3 or not np.any(~early):
        raise ValueError(
            f'对齐窗口 {align_window_s}s 内外帧数不足：对齐 {int(np.count_nonzero(early))} 帧、'
            f'评分 {int(np.count_nonzero(~early))} 帧'
        )

    ref_rot = matched_ref[:, :3, :3]
    pred_rot = predicted[:, :3, :3]
    rotation = Rotation.from_matrix(ref_rot[early] @ pred_rot[early].transpose(0, 2, 1)).mean().as_matrix()
    translated_pred = predicted[:, :3, 3] @ rotation.T
    translation = np.median(matched_ref[early, :3, 3] - translated_pred[early], axis=0)
    error_mm = 1000.0 * np.linalg.norm(
        translated_pred[~early] + translation - matched_ref[~early, :3, 3], axis=1
    )
    rot_error_deg = np.degrees(
        Rotation.from_matrix(ref_rot[~early].transpose(0, 2, 1) @ rotation @ pred_rot[~early]).magnitude()
    )

    pred_xyz = predicted[:, :3, 3]
    ref_xyz = matched_ref[:, :3, 3]
    _, r_se3, t_se3, _ = fit_point_similarity(pred_xyz, ref_xyz, with_scale=False)
    scale, r_sim3, t_sim3, _ = fit_point_similarity(pred_xyz, ref_xyz, with_scale=True)
    se3_err_mm = 1000.0 * np.linalg.norm((pred_xyz @ r_se3.T) + t_se3 - ref_xyz, axis=1)
    sim3_err_mm = 1000.0 * np.linalg.norm(scale * (pred_xyz @ r_sim3.T) + t_sim3 - ref_xyz, axis=1)

    return dict(
        alignment_frames=int(np.count_nonzero(early)),
        align_interval_s=[float(matched_times[early][0]), float(matched_times[early][-1])],
        scoring_frames=int(np.count_nonzero(~early)),
        score_interval_s=[float(matched_times[~early][0]), float(matched_times[~early][-1])],
        optical_center_mm=_summary_metrics(error_mm),
        rotation_deg=_summary_metrics(rot_error_deg),
        full_sequence=dict(
            frames=int(len(matched_times)),
            se3_rmse_mm=float(np.sqrt(np.mean(se3_err_mm**2))),
            se3_p95_mm=float(np.percentile(se3_err_mm, 95)),
            sim3_rmse_mm=float(np.sqrt(np.mean(sim3_err_mm**2))),
            sim3_p95_mm=float(np.percentile(sim3_err_mm, 95)),
            scale_ref_over_pred=float(scale),
        ),
    )
