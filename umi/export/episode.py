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

from umi.config.operational_settings import (
    DEFAULT_EXPORT_GRIPPER_MODE as DEFAULT_GRIPPER_MODE,
    DEFAULT_GRIPPER_ACTION_CLOSE_THRESHOLD,
    DEFAULT_GRIPPER_ACTION_LEAD_S,
    DEFAULT_GRIPPER_ACTION_OPEN_THRESHOLD,
    EXPORT_GRIPPER_MODES as GRIPPER_MODES,
    read_yaml_file,
)
from umi.core.arms import ARMS
from umi.core.geometry import resample_pose_series
from umi.devices.gripper_assets import validate_close_threshold_mm, validate_gripper_range_mm
from umi.export.defaults import is_batch_directory
from umi.export.frames import (
    DEFAULT_POSE_TARGET,
    IDENTITY_ARM_POSE,
    POSE_FRAME,
    matrix_to_rot6d,
    resolve_pose_transforms,
)
from umi.infra.paths import DEFAULT_GRIPPER_CONFIG
from umi.infra.provenance import canonical_hash
from umi.store.task_results import (
    TCP_COLUMNS,
    ResultPaths,
    published_episode_arms,
    read_result,
    result_paths,
    validate_result,
)

TIME_TOLERANCE_S = 1e-9  # trajectory.csv 保留 9 位小数
TAG_DISTANCE_COLUMNS = ('tag_distance_mm', 'tag_distance_valid')
GRIPPER_ACTION_MIN_SLOPE_PER_S = 0.4
GRIPPER_ACTION_MAX_BACKTRACK_S = 0.5
GRIPPER_SATURATION_FRACTION = 0.95
ARM_GRIPPER_COLUMN = {'left': 9, 'right': 19}


@dataclass(frozen=True)
class ArmRecording:
    video: Path
    image_shape: tuple[int, int, int]
    times: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    tag_distance_mm: np.ndarray
    tag_distance_valid: np.ndarray

    @property
    def valid_tag_times(self) -> np.ndarray:
        return self.times[self.tag_distance_valid]

    @property
    def valid_tag_distances(self) -> np.ndarray:
        return self.tag_distance_mm[self.tag_distance_valid]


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
        or (source / 'episode.json').is_file()
        or (source / 'results').exists()
        or (source / 'results').is_symlink()
    ):
        return []
    return sorted((child for child in source.iterdir() if is_batch_directory(child)), key=lambda item: item.name)


def _is_stale_batch_publication(take: Path, publication: Path) -> bool:
    """批次导出时忽略最近一次运行失败或与当前已发布软链接不一致的残留结果。"""
    state_path = take.parent / '.pipeline' / 'tasks' / take.name / 'state.json'
    if not state_path.is_file():
        return False
    try:
        state = json.loads(state_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    attempt = state.get('attempt') if isinstance(state, dict) else None
    if not isinstance(attempt, dict):
        return False
    if attempt.get('status') not in ('ok', 'skipped', 'local_ok', 'local_skipped'):
        return True
    attempt_run = attempt.get('run')
    if not isinstance(attempt_run, str) or not attempt_run:
        return False
    return (take / attempt_run).resolve() != result_paths(publication).run.resolve()


def discover_results(inputs: list[Path]) -> tuple[list[tuple[Path, ResultPaths]], tuple[Path, ...]]:
    results = {}
    skipped = []
    for raw in inputs:
        raw_path = raw.expanduser().absolute()
        if not raw_path.is_dir():
            raise ValueError(f'目录不存在：{raw_path}')
        scene_batches = _expand_scene_batches(raw_path)
        sources = scene_batches if scene_batches else [raw_path]
        for source in sources:
            batch = is_batch_directory(source)
            if batch:
                candidates = {source / record.name for record in (source / '.pipeline/tasks').glob('*') if record.is_dir()}
                candidates.update(
                    child
                    for child in source.iterdir()
                    if child.is_dir()
                    and (child.name.startswith('take_') or (child / 'results').exists() or (child / 'results').is_symlink())
                )
                takes = sorted(candidates)
            else:
                takes = [source]
            for take in takes:
                result = take / 'results'
                publication = result if batch or result.exists() or result.is_symlink() else take
                if batch and not publication.exists() and not publication.is_symlink():
                    skipped.append(take)
                    continue
                if batch and _is_stale_batch_publication(take, publication):
                    skipped.append(take)
                    continue
                paths = result_paths(publication)
                if not paths.manifest.is_file():
                    raise ValueError(f'找不到已发布的结果清单：{publication}')
                if paths.manifest in results:
                    raise ValueError(f'重复输入：{publication}（也来自 {results[paths.manifest][0]}）')
                results[paths.manifest] = (publication, paths)
    if not results:
        detail = '、'.join(str(take) for take in skipped)
        raise ValueError('没有可导出的已发布 take' + (f'：{detail}' if detail else ''))
    return list(results.values()), tuple(dict.fromkeys(skipped))


def _read_threshold_from_json(path: Path) -> float | None:
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or 'close_threshold_mm' not in document:
        return None
    return validate_close_threshold_mm(document['close_threshold_mm'])


def _resolve_close_threshold(arm: str, manifest: dict, paths: ResultPaths) -> tuple[float, str]:
    tag_report = (manifest.get('tag_distance') or {}).get(arm)
    if isinstance(tag_report, dict) and 'close_threshold_mm' in tag_report:
        return validate_close_threshold_mm(tag_report['close_threshold_mm']), 'episode.tag_distance'

    serial = (((manifest.get('inputs') or {}).get('cameras') or {}).get(arm) or {}).get('serial')
    if isinstance(serial, str) and serial:
        evidence_file = paths.evidence / 'devices' / serial / 'tag_distance.json'
        if (threshold := _read_threshold_from_json(evidence_file)) is not None:
            return threshold, f'evidence:{serial}'

    kit_td = (((((manifest.get('kit') or {}).get('arms') or {}).get(arm) or {}).get('gripper') or {}).get('tag_distance'))
    if isinstance(kit_td, dict) and 'close_threshold_mm' in kit_td:
        return validate_close_threshold_mm(kit_td['close_threshold_mm']), 'kit.tag_distance'
    if isinstance(kit_td, str) and kit_td:
        path = Path(kit_td)
        if (threshold := _read_threshold_from_json(path)) is not None:
            return threshold, f'kit:{path}'

    raise ValueError(f'{paths.manifest} 缺少 {arm} 的 close_threshold_mm，请在夹爪 tag_distance 配置中显式填写')


def _extract_range_from_mapping(document: object, *, context: str) -> tuple[float, float] | None:
    if not isinstance(document, dict):
        return None
    has_closed = 'closed_mm' in document
    has_open = 'open_mm' in document
    if has_closed != has_open:
        raise ValueError(f'{context} 中 closed_mm 与 open_mm 必须同时填写')
    if not has_closed:
        return None
    return validate_gripper_range_mm(document['closed_mm'], document['open_mm'])


def _read_range_from_json(path: Path) -> tuple[float, float] | None:
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding='utf-8'))
    return _extract_range_from_mapping(document, context=str(path))


def _read_range_from_default_gripper_yaml(path: Path) -> tuple[float, float] | None:
    if not path.is_file():
        return None
    document = read_yaml_file(path)
    return _extract_range_from_mapping(document.get('tag_distance'), context=str(path))


def _resolve_gripper_range(
    arm: str,
    manifest: dict,
    paths: ResultPaths,
    *,
    closed_mm: float | None = None,
    open_mm: float | None = None,
) -> tuple[float, float, str]:
    if (closed_mm is None) != (open_mm is None):
        raise ValueError('--gripper-closed-mm 与 --gripper-open-mm 必须同时指定')
    if closed_mm is not None and open_mm is not None:
        closed, opened = validate_gripper_range_mm(closed_mm, open_mm)
        return closed, opened, 'command_line'

    tag_report = (manifest.get('tag_distance') or {}).get(arm)
    if (resolved := _extract_range_from_mapping(tag_report, context=f'{paths.manifest}:{arm}')) is not None:
        return resolved[0], resolved[1], 'episode.tag_distance'

    serial = (((manifest.get('inputs') or {}).get('cameras') or {}).get(arm) or {}).get('serial')
    if isinstance(serial, str) and serial:
        evidence_file = paths.evidence / 'devices' / serial / 'tag_distance.json'
        if (resolved := _read_range_from_json(evidence_file)) is not None:
            return resolved[0], resolved[1], f'evidence:{serial}'

    kit_td = (((((manifest.get('kit') or {}).get('arms') or {}).get(arm) or {}).get('gripper') or {}).get('tag_distance'))
    if isinstance(kit_td, dict):
        if (resolved := _extract_range_from_mapping(kit_td, context=f'{paths.manifest}:kit.{arm}.tag_distance')) is not None:
            return resolved[0], resolved[1], 'kit.tag_distance'
    elif isinstance(kit_td, str) and kit_td:
        path = Path(kit_td)
        if (resolved := _read_range_from_json(path)) is not None:
            return resolved[0], resolved[1], f'kit:{path}'

    if (resolved := _read_range_from_default_gripper_yaml(DEFAULT_GRIPPER_CONFIG)) is not None:
        return resolved[0], resolved[1], 'default:hardware/grippers/gripper.yaml'

    raise ValueError(
        f'{paths.manifest} 缺少 {arm} 的 closed_mm / open_mm，'
        '请在 hardware/grippers/gripper.yaml 中配置或通过 --gripper-closed-mm / --gripper-open-mm 显式指定'
    )


def validate_gripper_action_params(
    *,
    close_threshold: float,
    open_threshold: float,
    lead_s: float,
) -> tuple[float, float, float]:
    if type(close_threshold) not in (int, float) or not np.isfinite(close_threshold) or not (0.0 < close_threshold < 1.0):
        raise ValueError('gripper_action_close_threshold 必须在 (0, 1) 内')
    if type(open_threshold) not in (int, float) or not np.isfinite(open_threshold) or not (0.0 < open_threshold < 1.0):
        raise ValueError('gripper_action_open_threshold 必须在 (0, 1) 内')
    if open_threshold >= close_threshold:
        raise ValueError(
            f'gripper_action_open_threshold（{open_threshold:g}）必须小于 gripper_action_close_threshold（{close_threshold:g}）'
        )
    if type(lead_s) not in (int, float) or not np.isfinite(lead_s) or not (0.0 <= lead_s <= 1.0):
        raise ValueError('gripper_action_lead_s 必须在 [0, 1] 秒内')
    return float(close_threshold), float(open_threshold), float(lead_s)


def infer_binary_gripper_action(
    state_gripper: np.ndarray,
    *,
    fps: int,
    close_threshold: float = DEFAULT_GRIPPER_ACTION_CLOSE_THRESHOLD,
    open_threshold: float = DEFAULT_GRIPPER_ACTION_OPEN_THRESHOLD,
    lead_s: float = DEFAULT_GRIPPER_ACTION_LEAD_S,
) -> np.ndarray:
    """从连续 [0, 1] 夹爪 state 曲线离线反推对齐 G2 动力学的二值 0/1 action 指令。

    步骤：滞回双阈值确认开合事件 → 沿同向斜坡回溯至起跳帧 → 按提前时长 lead_s 前移切换点。
    """
    if type(fps) is not int or fps <= 0:
        raise ValueError('帧率必须是正整数')
    close_th, open_th, lead = validate_gripper_action_params(
        close_threshold=close_threshold,
        open_threshold=open_threshold,
        lead_s=lead_s,
    )
    series = np.asarray(state_gripper, dtype=float)
    count = len(series)
    if count == 0:
        return np.empty(0, dtype=float)

    midpoint = 0.5 * (close_th + open_th)
    if series[0] >= close_th:
        initial = 1.0
    elif series[0] <= open_th:
        initial = 0.0
    else:
        initial = 1.0 if series[0] >= midpoint else 0.0

    events: list[tuple[int, float]] = []
    current = initial
    for index in range(1, count):
        if current == 0.0 and series[index] >= close_th:
            events.append((index, 1.0))
            current = 1.0
        elif current == 1.0 and series[index] <= open_th:
            events.append((index, 0.0))
            current = 0.0

    min_step = GRIPPER_ACTION_MIN_SLOPE_PER_S / fps
    max_backtrack = max(1, int(round(GRIPPER_ACTION_MAX_BACKTRACK_S * fps)))
    lead_frames = int(round(lead * fps))
    action = np.full(count, initial, dtype=float)
    prev_trigger = 0
    for cross_index, target in events:
        sign = 1.0 if target == 1.0 else -1.0
        floor = max(prev_trigger, cross_index - max_backtrack)
        onset = cross_index
        while onset > floor:
            step1 = sign * (series[onset] - series[onset - 1])
            if step1 >= min_step:
                onset -= 1
            elif onset - 2 >= floor and step1 >= 0.0 and sign * (series[onset] - series[onset - 2]) >= 2.0 * min_step:
                onset -= 2
            else:
                break
        trigger = max(prev_trigger, onset - lead_frames)
        action[trigger:] = target
        prev_trigger = trigger
    return action


def load_episode(
    publication: Path,
    paths: ResultPaths,
    fps: int,
    *,
    pose_target: str = DEFAULT_POSE_TARGET,
    gripper_mode: str = DEFAULT_GRIPPER_MODE,
    gripper_closed_mm: float | None = None,
    gripper_open_mm: float | None = None,
    gripper_action_close_threshold: float = DEFAULT_GRIPPER_ACTION_CLOSE_THRESHOLD,
    gripper_action_open_threshold: float = DEFAULT_GRIPPER_ACTION_OPEN_THRESHOLD,
    gripper_action_lead_s: float = DEFAULT_GRIPPER_ACTION_LEAD_S,
) -> ExportEpisode:
    if gripper_mode not in GRIPPER_MODES:
        raise ValueError(f'不支持的导出夹爪模式：{gripper_mode}')
    if (gripper_closed_mm is None) != (gripper_open_mm is None):
        raise ValueError('--gripper-closed-mm 与 --gripper-open-mm 必须同时指定')
    if gripper_mode == 'binary' and gripper_closed_mm is not None:
        raise ValueError('binary 模式不支持 --gripper-closed-mm / --gripper-open-mm')
    close_th, open_th, lead_s = validate_gripper_action_params(
        close_threshold=gripper_action_close_threshold,
        open_threshold=gripper_action_open_threshold,
        lead_s=gripper_action_lead_s,
    )
    manifest = read_result(paths)
    coordinates = validate_result(paths, manifest)
    directories = published_episode_arms(paths, manifest)
    active_arms = tuple(arm for arm in ARMS if arm in directories)
    if not active_arms or set(directories) - set(ARMS) or coordinates.scope == 'local':
        raise ValueError('需要在非局部坐标系下发布的单手或双手轨迹')
    pose_transforms, alignment = resolve_pose_transforms(
        pose_target, manifest.get('tcp_frames') or {}, arms=active_arms
    )
    thresholds: dict[str, tuple[float, str]] = {}
    ranges: dict[str, tuple[float, float, str]] = {}
    if gripper_mode == 'binary':
        thresholds = {arm: _resolve_close_threshold(arm, manifest, paths) for arm in active_arms}
    else:
        ranges = {
            arm: _resolve_gripper_range(
                arm, manifest, paths, closed_mm=gripper_closed_mm, open_mm=gripper_open_mm
            )
            for arm in active_arms
        }

    arms = {arm: read_recording(directories[arm], paths.published) for arm in active_arms}
    interval = np.asarray(manifest['common_interval_s'], dtype=float)
    if interval.shape != (2,) or not np.isfinite(interval).all() or interval[0] > interval[1]:
        raise ValueError('共同有效时间区间无效')
    start = max(
        interval[0],
        *(recording.times[0] for recording in arms.values()),
        *(recording.valid_tag_times[0] for recording in arms.values()),
    )
    end = min(
        interval[1],
        *(recording.times[-1] for recording in arms.values()),
        *(recording.valid_tag_times[-1] for recording in arms.values()),
    )
    if end < start:
        raise ValueError('轨迹与有效夹爪测距没有共同时间区间')
    times = start + np.arange(int(np.floor((end - start + TIME_TOLERANCE_S) * fps)) + 1) / fps

    states = []
    rows = {}
    for arm in ARMS:
        if arm in arms:
            if gripper_mode == 'binary':
                threshold, _ = thresholds[arm]
                closed_mm = open_mm = None
            else:
                closed_mm, open_mm, _ = ranges[arm]
                threshold = None
            states.append(
                resample_tcp(
                    arms[arm],
                    times,
                    post_transform=pose_transforms[arm],
                    gripper_mode=gripper_mode,
                    close_threshold_mm=threshold,
                    closed_mm=closed_mm,
                    open_mm=open_mm,
                )
            )
            rows[arm] = nearest_rows(arms[arm].times, times)
        else:
            states.append(np.broadcast_to(IDENTITY_ARM_POSE, (len(times), len(IDENTITY_ARM_POSE))).copy())

    state = np.concatenate(states, axis=1).astype(np.float32)
    action = np.empty_like(state)
    if len(state) > 1:
        action[:-1] = state[1:]
    action[-1] = state[-1]
    if gripper_mode == 'continuous':
        for arm in active_arms:
            col = ARM_GRIPPER_COLUMN[arm]
            action[:, col] = infer_binary_gripper_action(
                state[:, col],
                fps=fps,
                close_threshold=close_th,
                open_threshold=open_th,
                lead_s=lead_s,
            ).astype(np.float32)

    task = manifest.get('instruction', '')
    if not isinstance(task, str):
        raise ValueError('任务文本必须是字符串')
    if gripper_mode == 'binary':
        gripper_meta = {
            arm: dict(
                mode='binary',
                close_threshold_mm=thresholds[arm][0],
                threshold_source=thresholds[arm][1],
                valid_interval_s=[float(arms[arm].valid_tag_times[0]), float(arms[arm].valid_tag_times[-1])],
            )
            for arm in active_arms
        }
    else:
        lead_frames = int(round(lead_s * fps))
        gripper_meta = {}
        for arm in active_arms:
            col = ARM_GRIPPER_COLUMN[arm]
            series = state[:, col]
            clipped_low = float(np.mean(series <= 1e-6))
            clipped_high = float(np.mean(series >= 1.0 - 1e-6))
            raw_p1, raw_p99 = (float(value) for value in np.percentile(arms[arm].valid_tag_distances, [1, 99]))
            gripper_meta[arm] = dict(
                mode='continuous',
                closed_mm=ranges[arm][0],
                open_mm=ranges[arm][1],
                range_source=ranges[arm][2],
                filter='median_3',
                action_inference=dict(
                    method='hysteresis_onset_lead',
                    close_threshold=close_th,
                    open_threshold=open_th,
                    lead_s=lead_s,
                    lead_frames=lead_frames,
                ),
                diagnostics=dict(
                    raw_p1_mm=round(raw_p1, 3),
                    raw_p99_mm=round(raw_p99, 3),
                    state_min=round(float(series.min()), 4),
                    state_max=round(float(series.max()), 4),
                    clipped_low_fraction=round(clipped_low, 4),
                    clipped_high_fraction=round(clipped_high, 4),
                    saturated=bool(
                        clipped_low >= GRIPPER_SATURATION_FRACTION or clipped_high >= GRIPPER_SATURATION_FRACTION
                    ),
                ),
                valid_interval_s=[float(arms[arm].valid_tag_times[0]), float(arms[arm].valid_tag_times[-1])],
            )
    provenance = dict(
        source=str(publication),
        manifest=str(paths.manifest),
        manifest_digest=canonical_hash(manifest),
        arms=list(active_arms),
        pose_frame=POSE_FRAME,
        coordinates=asdict(coordinates),
        tcp_frames=manifest.get('tcp_frames', {}),
        pose_target=pose_target,
        pose_frame_alignment=alignment,
        gripper_mode=gripper_mode,
        gripper=gripper_meta,
        common_interval_s=interval.tolist(),
        sampled_interval_s=[float(times[0]), float(times[-1])],
        video_rows={arm: selected.tolist() for arm, selected in rows.items()},
    )
    if len(active_arms) < len(ARMS):
        provenance['inactive_arm_fill'] = 'identity_pose'
    return ExportEpisode(task, state, action, arms, rows, provenance)


def read_recording(directory: Path, data_root: Path) -> ArmRecording:
    import av

    trajectory = directory / 'trajectory.csv'
    with trajectory.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(('row', *TCP_COLUMNS, *TAG_DISTANCE_COLUMNS)).issubset(reader.fieldnames or ()):
            raise ValueError(f'{trajectory} 缺少帧序号、轨迹或夹爪测距列')
        values = []
        distances = []
        valid_flags = []
        for index, row in enumerate(reader):
            try:
                if int(row['row']) != index:
                    raise ValueError('row 应从零开始连续编号')
                values.append([float(row[key]) for key in TCP_COLUMNS])
                raw_valid = row['tag_distance_valid']
                if raw_valid not in ('0', '1'):
                    raise ValueError(f'tag_distance_valid 无效：{raw_valid!r}')
                is_valid = raw_valid == '1'
                valid_flags.append(is_valid)
                if is_valid:
                    distance = float(row['tag_distance_mm'])
                    if not np.isfinite(distance):
                        raise ValueError('有效行的 tag_distance_mm 必须有限')
                    distances.append(distance)
                else:
                    distances.append(np.nan)
            except (ValueError, TypeError) as error:
                raise ValueError(f'{trajectory} 第 {index + 2} 行无效：{error}') from error
    samples = np.asarray(values, dtype=float)
    tag_distances = np.asarray(distances, dtype=float)
    tag_valid = np.asarray(valid_flags, dtype=bool)
    if len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError(f'{trajectory} 需要至少两行有限位姿')
    if np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError(f'{trajectory} 任务时间戳需要严格递增')
    if not np.allclose(np.linalg.norm(samples[:, 4:], axis=1), 1, rtol=0, atol=1e-5):
        raise ValueError(f'{trajectory} 四元数长度无效')
    if not np.any(tag_valid):
        raise ValueError(f'{trajectory} 缺少有效的 tag_distance_mm 观测')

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
    return ArmRecording(video, shape, samples[:, 0], samples[:, 1:4], samples[:, 4:], tag_distances, tag_valid)


def _median_filter_3(values: np.ndarray) -> np.ndarray:
    """对有效测距序列做 3 帧中值滤波（保留首尾值），去除单帧毛刺。"""
    if len(values) < 3:
        return values.copy()
    windows = np.stack((values[:-2], values[1:-1], values[2:]), axis=1)
    filtered = values.copy()
    filtered[1:-1] = np.median(windows, axis=1)
    return filtered


def resample_gripper(
    recording: ArmRecording,
    times: np.ndarray,
    *,
    gripper_mode: str = DEFAULT_GRIPPER_MODE,
    close_threshold_mm: float | None = None,
    closed_mm: float | None = None,
    open_mm: float | None = None,
) -> np.ndarray:
    """按模式重采样夹爪闭合度（0.0=全开，1.0=全闭）。"""
    if gripper_mode not in GRIPPER_MODES:
        raise ValueError(f'不支持的导出夹爪模式：{gripper_mode}')
    valid_times = recording.valid_tag_times
    valid_distances = recording.valid_tag_distances
    query = np.clip(times, valid_times[0], valid_times[-1])
    if gripper_mode == 'binary':
        threshold = validate_close_threshold_mm(close_threshold_mm)
        interpolated_mm = np.interp(query, valid_times, valid_distances)
        return np.where(interpolated_mm <= threshold, 1.0, 0.0)
    closed, opened = validate_gripper_range_mm(closed_mm, open_mm)
    filtered_mm = _median_filter_3(valid_distances)
    interpolated_mm = np.interp(query, valid_times, filtered_mm)
    return np.clip((opened - interpolated_mm) / (opened - closed), 0.0, 1.0)


def resample_tcp(
    recording: ArmRecording,
    times: np.ndarray,
    *,
    post_transform: np.ndarray | None = None,
    gripper_mode: str = DEFAULT_GRIPPER_MODE,
    close_threshold_mm: float | None = None,
    closed_mm: float | None = None,
    open_mm: float | None = None,
) -> np.ndarray:
    transforms = np.broadcast_to(np.eye(4), (len(recording.times), 4, 4)).copy()
    transforms[:, :3, :3] = Rotation.from_quat(recording.quaternions).as_matrix()
    transforms[:, :3, 3] = recording.positions
    sample_times = np.clip(times, recording.times[0], recording.times[-1])
    poses = resample_pose_series(recording.times, transforms, sample_times)
    if post_transform is not None:
        poses = poses @ post_transform
    rot6d = matrix_to_rot6d(poses[:, :3, :3])
    gripper = resample_gripper(
        recording,
        times,
        gripper_mode=gripper_mode,
        close_threshold_mm=close_threshold_mm,
        closed_mm=closed_mm,
        open_mm=open_mm,
    )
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
