"""读取与对齐单条双手 take 的视频、位姿与夹爪轨迹。"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from umi.config import operational_settings as settings
from umi.core.arms import ARMS
from umi.core.geometry import resample_pose_series
from umi.export.defaults import is_batch_directory
from umi.export.frames import (
    IDENTITY_ARM_POSE,
    POSE_FRAME,
    matrix_to_rot6d,
)
from umi.infra.provenance import canonical_hash, file_hash
from umi.perception.gripper.distance import detect_gripper_crossing_gaps
from umi.store import layout
from umi.store.exclusions import read_excluded_takes, take_exclusion
from umi.store.task_results import (
    POSE_COLUMNS,
    ResultPaths,
    published_episode_arms,
    read_result,
    result_paths,
    validate_result,
)

TIME_TOLERANCE_S = 1e-9  # trajectory.csv 保留 9 位小数
GRIPPER_COLUMNS = ('tag_distance_valid', 'gripper_closure')
GRIPPER_SATURATION_FRACTION = 0.95
GRIPPER_BOTH_ENDS_CLIP_FRACTION = 0.90
ARM_GRIPPER_COLUMN = {'left': 9, 'right': 19}


@dataclass(frozen=True)
class ArmRecording:
    video: Path
    image_shape: tuple[int, int, int]
    times: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    gripper_closure: np.ndarray
    gripper_valid: np.ndarray
    gripper_distance_mm: np.ndarray | None = None

    @property
    def valid_gripper_times(self) -> np.ndarray:
        return self.times[self.gripper_valid]

    @property
    def valid_gripper_closure(self) -> np.ndarray:
        return self.gripper_closure[self.gripper_valid]


@dataclass(frozen=True)
class ExportEpisode:
    task: str
    state: np.ndarray
    action: np.ndarray
    arms: dict[str, ArmRecording]
    rows: dict[str, np.ndarray]
    provenance: dict

    @property
    def active_arms(self) -> tuple[str, ...]:
        return tuple(arm for arm in ARMS if arm in self.arms)

    def images(self, *, image_size: int | None = None) -> Iterator[tuple[np.ndarray, ...]]:
        """顺序解码，每手只保留当前的 RGB 帧。"""
        import av

        active = self.active_arms
        with ExitStack() as stack:
            sources = [stack.enter_context(av.open(str(self.arms[arm].video))) for arm in active]
            frames = (
                selected_frames(source, self.arms[arm], self.rows[arm], image_size=image_size)
                for arm, source in zip(active, sources, strict=True)
            )
            yield from zip(*frames, strict=True)


def _expand_scene_batches(source: Path) -> list[Path]:
    if (
        is_batch_directory(source)
        or (source / 'take.json').is_file()
        or (source / 'results').exists()
        or (source / 'results').is_symlink()
    ):
        return []
    return sorted((child for child in source.iterdir() if is_batch_directory(child)), key=lambda item: item.name)


def _publication_batch_and_take(
    source: Path,
    publication: Path,
    paths: ResultPaths,
) -> tuple[Path | None, Path | None]:
    """还原发布目录所属的（批次目录, take 目录）；独立历史结果返回 (None, None)。"""
    candidate = source.parent if source.name in ('results', 'local_results') else source
    if is_batch_directory(candidate.parent):
        return candidate.parent, candidate
    if publication.name in ('results', 'local_results') and is_batch_directory(publication.parent.parent):
        return publication.parent.parent, publication.parent
    run = paths.run
    if (
        run.parent.name == 'runs'
        and run.parent.parent.parent.name == 'takes'
        and run.parent.parent.parent.parent.name == '.pipeline'
    ):
        batch = run.parents[3]
        if is_batch_directory(batch):
            return batch, batch / run.parents[1].name
    return None, None


def _publication_staleness_reason(batch: Path, take: Path, paths: ResultPaths) -> str | None:
    """校验批次所属 take 的最近成功记录、当前输入摘要与发布 run 是否一致；一致或独立旧结果返回 None。"""
    pipeline_take = batch / '.pipeline' / 'takes' / take.name
    state_path = pipeline_take / 'state.json'
    take_manifest = pipeline_take / 'take.yaml'
    batch_manifest = batch / '.pipeline' / 'manifest.yaml'
    has_pipeline_manifests = take_manifest.is_file() or batch_manifest.is_file()

    if not state_path.is_file():
        if has_pipeline_manifests:
            return '缺少求解状态记录 state.json，需重新运行 umi-solve.sh'
        return None

    try:
        state = json.loads(state_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return '求解状态文件 state.json 损坏'
    if not isinstance(state, dict):
        return '求解状态文件 state.json 格式无效'
    attempt = state.get('attempt')
    if not isinstance(attempt, dict):
        return '最近运行记录已失效，需重新求解'
    status = attempt.get('status')
    if status not in ('ok', 'skipped', 'local_ok', 'local_skipped'):
        return f'最近一次求解状态不可导出（{status or "unknown"}）'
    attempt_run = attempt.get('run')
    if not isinstance(attempt_run, str) or not attempt_run:
        return '最近一次成功记录缺少运行目录引用'
    if (take / attempt_run).resolve() != paths.run.resolve():
        return '已发布结果与最近一次运行记录不一致'
    if take_manifest.is_file() and attempt.get('manifest_sha256') != file_hash(take_manifest):
        return '原片清单 take.yaml 已变更，需重新求解'
    if batch_manifest.is_file() and attempt.get('batch_sha256') != file_hash(batch_manifest):
        return '批次清单 manifest.yaml 已变更，需重新求解'
    if has_pipeline_manifests or 'take_configuration_sha256' in attempt:
        try:
            current_cfg_hash = layout.task_configuration_hash(take)
        except (OSError, ValueError) as error:
            return f'任务配置无效：{error}'
        if attempt.get('take_configuration_sha256', canonical_hash({})) != current_cfg_hash:
            return 'collection.yaml 中的任务指令或参数已变更，需重新求解'
    return None


def discover_results_detailed(
    inputs: list[Path],
) -> tuple[list[tuple[Path, ResultPaths]], tuple[Path, ...], tuple[Path, ...]]:
    results = {}
    skipped = []
    excluded = []
    for raw in inputs:
        raw_path = raw.expanduser().absolute()
        if not raw_path.is_dir():
            raise ValueError(f'目录不存在：{raw_path}')
        scene_batches = _expand_scene_batches(raw_path)
        sources = scene_batches if scene_batches else [raw_path]
        for source in sources:
            batch = is_batch_directory(source)
            if batch:
                excluded_takes = read_excluded_takes(source)
                candidates = {source / record.name for record in (source / '.pipeline/takes').glob('*') if record.is_dir()}
                candidates.update(
                    child
                    for child in source.iterdir()
                    if child.is_dir()
                    and (child.name.startswith('take_') or (child / 'results').exists() or (child / 'results').is_symlink())
                )
                takes = sorted(candidates)
            else:
                excluded_takes = {}
                takes = [source]
            for take in takes:
                if batch:
                    if take.name in excluded_takes:
                        excluded.append(take)
                        continue
                else:
                    logical_take = take.parent if take.name in ('results', 'local_results') else take
                    if take_exclusion(logical_take) is not None:
                        raise ValueError(
                            f'{logical_take} 已在 excluded_takes.json 中标记排除，如需导出请先在 umi-view 恢复'
                        )
                result = take / 'results'
                publication = result if batch or result.exists() or result.is_symlink() else take
                if batch and not publication.exists() and not publication.is_symlink():
                    skipped.append(take)
                    continue
                paths = result_paths(publication)
                if batch:
                    if _publication_staleness_reason(source, take, paths) is not None:
                        skipped.append(take)
                        continue
                else:
                    owner_batch, owner_take = _publication_batch_and_take(source, publication, paths)
                    if owner_batch is not None and owner_take is not None:
                        stale_reason = _publication_staleness_reason(owner_batch, owner_take, paths)
                        if stale_reason is not None:
                            raise ValueError(f'{publication} 发布结果已失效，请先重新运行 umi-solve.sh：{stale_reason}')
                if not paths.manifest.is_file():
                    raise ValueError(f'找不到已发布的结果清单：{publication}')
                if paths.manifest in results:
                    raise ValueError(f'重复输入：{publication}（也来自 {results[paths.manifest][0]}）')
                results[paths.manifest] = (publication, paths)
    if not results:
        detail_parts = []
        if excluded:
            detail_parts.append('已排除：' + '、'.join(str(take) for take in dict.fromkeys(excluded)))
        if skipped:
            detail_parts.append('、'.join(str(take) for take in dict.fromkeys(skipped)))
        detail = '；'.join(detail_parts)
        raise ValueError('没有可导出的已发布 take' + (f'：{detail}' if detail else ''))
    return list(results.values()), tuple(dict.fromkeys(skipped)), tuple(dict.fromkeys(excluded))


def discover_results(inputs: list[Path]) -> tuple[list[tuple[Path, ResultPaths]], tuple[Path, ...]]:
    results, skipped, _excluded = discover_results_detailed(inputs)
    return results, skipped


def validate_gripper_action_close_threshold(value: float) -> float:
    if type(value) not in (int, float) or not np.isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError('gripper_action_close_threshold 必须在 (0, 1) 内')
    return float(value)


def validate_action_shift_frames(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError('action_shift_frames 必须是非负整数')
    return value


def validate_speed_limit(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0.0:
        raise ValueError(f'{name} 必须是大于 0 的有限数值或 None')
    return float(value)


def _gaussian_smooth_1d(values: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or len(values) < 3:
        return values.copy()
    x = np.arange(-radius, radius + 1, dtype=float)
    sigma = max(radius * 0.5, 0.5)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode='edge')
    return np.convolve(padded, kernel, mode='valid')


def _rotation_step_angles_rad(rotations: np.ndarray) -> np.ndarray:
    delta = np.matmul(np.swapaxes(rotations[:-1], -1, -2), rotations[1:])
    trace = delta[:, 0, 0] + delta[:, 1, 1] + delta[:, 2, 2]
    return np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))


def build_speed_capped_times(
    arms: dict[str, ArmRecording],
    start: float,
    end: float,
    fps: int,
    *,
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
) -> tuple[np.ndarray, dict | None]:
    """生成导出源时间采样序列；启用限速时仅对超速段做平滑时间拉伸，双手共享同一进度轴。"""
    v_max = validate_speed_limit(max_linear_speed_m_s, 'max_linear_speed_m_s')
    w_max_deg = validate_speed_limit(max_angular_speed_deg_s, 'max_angular_speed_deg_s')
    uniform_times = start + np.arange(int(np.floor((end - start + TIME_TOLERANCE_S) * fps)) + 1) / fps
    if v_max is None and w_max_deg is None:
        return uniform_times, None

    duration = float(end - start)
    if duration <= TIME_TOLERANCE_S:
        return np.array([float(start)], dtype=float), dict(
            mode='speed_capped',
            max_linear_speed_m_s=v_max,
            max_angular_speed_deg_s=w_max_deg,
            source_duration_s=round(duration, 4),
            output_duration_s=0.0,
            duration_scale=1.0,
            max_stretch_factor=1.0,
        )

    dt_candidates = [1.0 / fps]
    for recording in arms.values():
        if len(recording.times) > 1:
            dt_candidates.append(float(np.median(np.diff(recording.times))))
    dt_eval = max(min(dt_candidates), 1e-4)
    n_eval = max(2, int(round(duration / dt_eval)) + 1)
    t_src = np.linspace(start, end, n_eval, dtype=float)
    dt_src = np.diff(t_src)

    stretch = np.ones(len(dt_src), dtype=float)
    w_max_rad = None if w_max_deg is None else float(np.radians(w_max_deg))
    for recording in arms.values():
        transforms = np.broadcast_to(np.eye(4), (len(recording.times), 4, 4)).copy()
        transforms[:, :3, :3] = Rotation.from_quat(recording.quaternions).as_matrix()
        transforms[:, :3, 3] = recording.positions
        sample_times = np.clip(t_src, recording.times[0], recording.times[-1])
        poses = resample_pose_series(recording.times, transforms, sample_times)
        if v_max is not None:
            lin_speed = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) / dt_src
            stretch = np.maximum(stretch, lin_speed / v_max)
        if w_max_rad is not None:
            ang_speed = _rotation_step_angles_rad(poses[:, :3, :3]) / dt_src
            stretch = np.maximum(stretch, ang_speed / w_max_rad)

    if np.all(stretch <= 1.0 + 1e-9):
        return uniform_times, dict(
            mode='speed_capped',
            max_linear_speed_m_s=v_max,
            max_angular_speed_deg_s=w_max_deg,
            source_duration_s=round(duration, 4),
            output_duration_s=round(float(uniform_times[-1] - uniform_times[0]), 4),
            duration_scale=1.0,
            max_stretch_factor=1.0,
        )

    # 对拉伸倍率取高斯上包络：圆滑进出限速区的速度拐角，同时严格保证每段输出速度不超过上限。
    dt_actual = float(dt_src[0])
    radius = max(1, int(round(0.133 / dt_actual)))
    stretch_smooth = np.maximum(stretch, _gaussian_smooth_1d(stretch, radius))

    tau = np.concatenate(([0.0], np.cumsum(stretch_smooth * dt_src)))
    total_virtual_s = float(tau[-1])
    n_out = int(np.floor((total_virtual_s + TIME_TOLERANCE_S) * fps)) + 1
    tau_grid = np.arange(n_out, dtype=float) / fps
    times = np.interp(tau_grid, tau, t_src)
    output_duration = float(tau_grid[-1]) if n_out > 1 else 0.0
    return times, dict(
        mode='speed_capped',
        max_linear_speed_m_s=v_max,
        max_angular_speed_deg_s=w_max_deg,
        source_duration_s=round(duration, 4),
        output_duration_s=round(output_duration, 4),
        duration_scale=round(output_duration / duration, 4),
        max_stretch_factor=round(float(stretch_smooth.max()), 3),
    )


def load_episode(
    publication: Path,
    paths: ResultPaths,
    fps: int,
    *,
    gripper_action_close_threshold: float | None = None,
    action_shift_frames: int | None = None,
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
    max_gripper_crossing_gap_frames: int | None = None,
) -> ExportEpisode:
    export_defaults = settings.values('export')
    if gripper_action_close_threshold is None:
        gripper_action_close_threshold = float(export_defaults['gripper_action_close_threshold'])
    if action_shift_frames is None:
        action_shift_frames = int(export_defaults['action_shift_frames'])
    close_th = validate_gripper_action_close_threshold(gripper_action_close_threshold)
    shift = validate_action_shift_frames(action_shift_frames)
    v_max = validate_speed_limit(max_linear_speed_m_s, 'max_linear_speed_m_s')
    w_max_deg = validate_speed_limit(max_angular_speed_deg_s, 'max_angular_speed_deg_s')
    if max_gripper_crossing_gap_frames is not None and (
        type(max_gripper_crossing_gap_frames) is not int or max_gripper_crossing_gap_frames < 0
    ):
        raise ValueError('max_gripper_crossing_gap_frames 必须是非负整数或 None')
    manifest = read_result(paths)
    coordinates = validate_result(paths, manifest)
    directories = published_episode_arms(paths, manifest)
    active_arms = tuple(arm for arm in ARMS if arm in directories)
    if not active_arms or set(directories) - set(ARMS) or coordinates.scope == 'local':
        raise ValueError('需要在非局部坐标系下发布的单手或双手轨迹')

    arms = {arm: read_recording(directories[arm], paths.published) for arm in active_arms}
    interval = np.asarray(manifest['common_interval_s'], dtype=float)
    if interval.shape != (2,) or not np.isfinite(interval).all() or interval[0] > interval[1]:
        raise ValueError('共同有效时间区间无效')
    start = max(
        interval[0],
        *(recording.times[0] for recording in arms.values()),
        *(recording.valid_gripper_times[0] for recording in arms.values()),
    )
    end = min(
        interval[1],
        *(recording.times[-1] for recording in arms.values()),
        *(recording.valid_gripper_times[-1] for recording in arms.values()),
    )
    if end < start:
        raise ValueError('轨迹与有效夹爪测距没有共同时间区间')
    times, retiming_meta = build_speed_capped_times(
        arms, start, end, fps,
        max_linear_speed_m_s=v_max,
        max_angular_speed_deg_s=w_max_deg,
    )

    states = []
    rows = {}
    for arm in ARMS:
        if arm in arms:
            states.append(resample_flange(arms[arm], times))
            rows[arm] = nearest_rows(arms[arm].times, times)
        else:
            states.append(np.broadcast_to(IDENTITY_ARM_POSE, (len(times), len(IDENTITY_ARM_POSE))).copy())

    state = np.concatenate(states, axis=1).astype(np.float32)
    if shift == 0:
        action = state.copy()
    elif shift < len(state):
        action = np.empty_like(state)
        action[:-shift] = state[shift:]
        action[-shift:] = state[-1]
    else:
        action = np.broadcast_to(state[-1], state.shape).copy()
    for arm in active_arms:
        col = ARM_GRIPPER_COLUMN[arm]
        action[:, col] = np.where(action[:, col] >= close_th, 1.0, 0.0).astype(np.float32)

    task = manifest.get('instruction', '')
    if not isinstance(task, str):
        raise ValueError('任务文本必须是字符串')
    gripper_meta = {}
    for arm in active_arms:
        col = ARM_GRIPPER_COLUMN[arm]
        series = state[:, col]
        clipped_low = float(np.mean(series <= 1e-6))
        clipped_high = float(np.mean(series >= 1.0 - 1e-6))
        clipped_both = clipped_low + clipped_high
        saturated = bool(
            clipped_low >= GRIPPER_SATURATION_FRACTION or clipped_high >= GRIPPER_SATURATION_FRACTION
        )
        both_ends_clipped = bool(clipped_both >= GRIPPER_BOTH_ENDS_CLIP_FRACTION and not saturated)
        diagnostics = dict(
            state_min=round(float(series.min()), 4),
            state_max=round(float(series.max()), 4),
            clipped_low_fraction=round(clipped_low, 4),
            clipped_high_fraction=round(clipped_high, 4),
            clipped_both_ends_fraction=round(clipped_both, 4),
            saturated=saturated,
            both_ends_clipped=both_ends_clipped,
        )
        raw_mm = arms[arm].gripper_distance_mm
        if raw_mm is not None:
            valid_mm = raw_mm[arms[arm].gripper_valid & np.isfinite(raw_mm)]
            if len(valid_mm):
                diagnostics['distance_mm_p05'] = round(float(np.percentile(valid_mm, 5)), 1)
                diagnostics['distance_mm_p95'] = round(float(np.percentile(valid_mm, 95)), 1)
        valid_mask = arms[arm].gripper_valid
        observed_frames = int(valid_mask.sum())
        total_frames = int(len(valid_mask))
        crossing_gaps = detect_gripper_crossing_gaps(
            arms[arm].times,
            arms[arm].gripper_closure,
            valid_mask,
            close_threshold=close_th,
        )
        if max_gripper_crossing_gap_frames is not None and crossing_gaps:
            worst = max(crossing_gaps, key=lambda gap: gap['missing_frames'])
            if worst['missing_frames'] > max_gripper_crossing_gap_frames:
                raise ValueError(
                    f'{arm} 夹爪存在跨越开闭阈值 {close_th} 的长缺口'
                    f'（缺 {worst["missing_frames"]} 帧 / {worst["duration_s"]:.2f}s），'
                    '已阻止导出；请先在 umi-view 核对或排除该 take'
                )
        diagnostics['observed_valid_frames'] = observed_frames
        diagnostics['total_source_frames'] = total_frames
        diagnostics['observed_valid_fraction'] = round(observed_frames / max(1, total_frames), 4)
        diagnostics['interpolated_frames'] = total_frames - observed_frames
        diagnostics['crossing_gaps'] = crossing_gaps
        gripper_meta[arm] = dict(
            filter='median_3',
            action_close_threshold=close_th,
            diagnostics=diagnostics,
            valid_interval_s=[float(arms[arm].valid_gripper_times[0]), float(arms[arm].valid_gripper_times[-1])],
        )
    provenance = dict(
        source=str(publication),
        manifest=str(paths.manifest),
        manifest_digest=canonical_hash(manifest),
        arms=list(active_arms),
        pose_frame=POSE_FRAME,
        coordinates=asdict(coordinates),
        flange_frames=manifest.get('flange_frames', {}),
        gripper=gripper_meta,
        common_interval_s=interval.tolist(),
        sampled_interval_s=[float(times[0]), float(times[-1])],
        video_rows={arm: selected.tolist() for arm, selected in rows.items()},
    )
    if retiming_meta is not None:
        provenance['retiming'] = retiming_meta
    if len(active_arms) < len(ARMS):
        provenance['inactive_arm_fill'] = 'identity_pose'
    return ExportEpisode(task, state, action, arms, rows, provenance)


def read_recording(directory: Path, data_root: Path) -> ArmRecording:
    import av

    trajectory = directory / 'trajectory.csv'
    with trajectory.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        fieldnames = set(reader.fieldnames or ())
        if not set(('row', *POSE_COLUMNS)).issubset(fieldnames) or 'tag_distance_valid' not in fieldnames:
            raise ValueError(f'{trajectory} 缺少帧序号、轨迹或夹爪测距列')
        if 'gripper_closure' not in fieldnames:
            raise ValueError(f'{trajectory} 缺少归一化夹爪列 gripper_closure，请重新运行 umi-solve.sh 发布该任务')
        values = []
        closures = []
        distances_mm = []
        has_distance_mm = 'tag_distance_mm' in fieldnames
        valid_flags = []
        for index, row in enumerate(reader):
            try:
                if int(row['row']) != index:
                    raise ValueError('row 应从零开始连续编号')
                values.append([float(row[key]) for key in POSE_COLUMNS])
                raw_valid = row['tag_distance_valid']
                if raw_valid not in ('0', '1'):
                    raise ValueError(f'tag_distance_valid 无效：{raw_valid!r}')
                is_valid = raw_valid == '1'
                valid_flags.append(is_valid)
                if is_valid:
                    closure = float(row['gripper_closure'])
                    if not np.isfinite(closure) or not (-1e-6 <= closure <= 1.0 + 1e-6):
                        raise ValueError('有效行的 gripper_closure 必须在 [0, 1] 内')
                    closures.append(float(np.clip(closure, 0.0, 1.0)))
                    if has_distance_mm:
                        raw_mm_str = (row.get('tag_distance_mm') or '').strip()
                        distances_mm.append(float(raw_mm_str) if raw_mm_str else np.nan)
                else:
                    closures.append(np.nan)
                    if has_distance_mm:
                        distances_mm.append(np.nan)
            except (ValueError, TypeError) as error:
                raise ValueError(f'{trajectory} 第 {index + 2} 行无效：{error}') from error
    samples = np.asarray(values, dtype=float)
    gripper_closure = np.asarray(closures, dtype=float)
    gripper_valid = np.asarray(valid_flags, dtype=bool)
    gripper_distance_mm = np.asarray(distances_mm, dtype=float) if has_distance_mm else None
    if len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError(f'{trajectory} 需要至少两行有限位姿')
    if np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError(f'{trajectory} 任务时间戳需要严格递增')
    if not np.allclose(np.linalg.norm(samples[:, 4:], axis=1), 1, rtol=0, atol=1e-5):
        raise ValueError(f'{trajectory} 四元数长度无效')
    if not np.any(gripper_valid):
        raise ValueError(f'{trajectory} 缺少有效的夹爪观测')

    video = (directory / 'front.mp4').resolve()
    if not video.is_relative_to(data_root) or not video.is_file():
        raise ValueError(f'{directory} 的 front.mp4 缺失或越界')
    with av.open(str(video)) as container:
        if len(container.streams.video) != 1:
            raise ValueError(f'{video} 需要一个视频流')
        stream = container.streams.video[0]
        shape = (stream.height, stream.width, 3)
        if stream.frames and stream.frames != len(samples):
            raise ValueError(f'{video} 视频帧数 {stream.frames} 与轨迹行数 {len(samples)} 不符')
    return ArmRecording(
        video, shape, samples[:, 0], samples[:, 1:4], samples[:, 4:],
        gripper_closure, gripper_valid, gripper_distance_mm,
    )


def _median_filter_3(values: np.ndarray) -> np.ndarray:
    """对有效闭合度序列做 3 帧中值滤波（保留首尾值），去除单帧毛刺。"""
    if len(values) < 3:
        return values.copy()
    windows = np.stack((values[:-2], values[1:-1], values[2:]), axis=1)
    filtered = values.copy()
    filtered[1:-1] = np.median(windows, axis=1)
    return filtered


def resample_gripper(recording: ArmRecording, times: np.ndarray) -> np.ndarray:
    """重采样归一化夹爪闭合度（0.0=全开，1.0=全闭）。"""
    valid_times = recording.valid_gripper_times
    valid_closure = recording.valid_gripper_closure
    query = np.clip(times, valid_times[0], valid_times[-1])
    filtered = _median_filter_3(valid_closure)
    return np.clip(np.interp(query, valid_times, filtered), 0.0, 1.0)


def resample_flange(
    recording: ArmRecording,
    times: np.ndarray,
) -> np.ndarray:
    transforms = np.broadcast_to(np.eye(4), (len(recording.times), 4, 4)).copy()
    transforms[:, :3, :3] = Rotation.from_quat(recording.quaternions).as_matrix()
    transforms[:, :3, 3] = recording.positions
    sample_times = np.clip(times, recording.times[0], recording.times[-1])
    poses = resample_pose_series(recording.times, transforms, sample_times)
    rot6d = matrix_to_rot6d(poses[:, :3, :3])
    gripper = resample_gripper(recording, times)
    return np.column_stack((poses[:, :3, 3], rot6d, gripper))


def nearest_rows(times: np.ndarray, query: np.ndarray) -> np.ndarray:
    after = np.searchsorted(times, query).clip(1, len(times) - 1)
    before = after - 1
    return np.where(query - times[before] <= times[after] - query + TIME_TOLERANCE_S, before, after)


def selected_frames(
    container,
    recording: ArmRecording,
    rows: np.ndarray,
    *,
    image_size: int | None = None,
) -> Iterator[np.ndarray]:
    from av.video.reformatter import Interpolation, VideoReformatter

    reformatter = VideoReformatter()
    written = count = 0
    for index, frame in enumerate(container.decode(video=0)):
        count = index + 1
        if count > len(recording.times):
            break
        if written < len(rows) and rows[written] == index:
            if (frame.height, frame.width, 3) != recording.image_shape:
                raise ValueError(f'{recording.video} 第 {index} 帧分辨率发生变化')
            if image_size is not None and (image_size, image_size) != (frame.height, frame.width):
                interpolation = (
                    Interpolation.AREA
                    if image_size < max(frame.height, frame.width)
                    else Interpolation.BICUBIC
                )
                image = reformatter.reformat(
                    frame,
                    width=image_size,
                    height=image_size,
                    format='rgb24',
                    interpolation=interpolation,
                ).to_ndarray()
            else:
                image = reformatter.reformat(frame, format='rgb24').to_ndarray()
            while written < len(rows) and rows[written] == index:
                yield image
                written += 1
    if count != len(recording.times) or written != len(rows):
        raise ValueError(f'{recording.video} 实际解码帧数与轨迹行数 {len(recording.times)} 不符')
