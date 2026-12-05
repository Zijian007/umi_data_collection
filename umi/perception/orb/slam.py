"""纯视觉建图、固定地图定位与逐图合并；不融合 IMU。"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

from umi.config import operational_settings as operational
from umi.config.parameter_models import SharedOrbParameters
from umi.infra import execution
from umi.infra.execution import ProcessingError
from umi.infra.files import write_json
from umi.infra.paths import python_executable
from umi.perception.orb import merge as orb_merge
from umi.perception.orb.install import orb_capabilities, orb_child_environment, orb_directory, orb_executable, orb_vocabulary
from umi.perception.video.lens import LensVideo


@dataclass(frozen=True)
class OrbEngine:
    directory: Path
    vocabulary: Path


@dataclass(frozen=True)
class OrbContext:
    engine: OrbEngine
    environment: dict[str, str]
    parameters: SharedOrbParameters
    frame_count: int
    cores: str = ''


@dataclass(frozen=True)
class MapAtlas:
    video: LensVideo
    archive: Path


@dataclass(frozen=True)
class AtlasMap:
    index: int
    keyframes: int


@dataclass(frozen=True)
class LensLocalization:
    lens: str
    frames_csv: Path


class OrbUnavailable(ProcessingError):
    """ORB could not execute or did not produce a usable map."""

    def __init__(self, stage: str, reason: str, *, category: str, return_code: int = 1):
        super().__init__(stage, reason, return_code=return_code)
        self.category = category


def resolve_engine(environment: dict[str, str]) -> OrbEngine:
    """Resolve optional ORB paths when an ORB caller needs them."""
    directory = orb_directory(environment)
    return OrbEngine(directory, orb_vocabulary(directory, environment))


def validate_engines(environment: dict[str, str]) -> OrbEngine:
    """Check engine inputs read-only before a workflow can replace old output."""
    try:
        python_executable(environment)
    except ValueError as error:
        raise ProcessingError('准备运行环境', str(error)) from error
    if not environment.get('ORB3_DIR'):
        raise ProcessingError('准备运行环境', '缺少环境变量 ORB3_DIR；请通过 ./umi-scene.sh 启动')
    orb = orb_directory(environment).resolve()
    vocabulary = orb_vocabulary(orb, environment).resolve()
    for path in (orb_executable(orb), vocabulary):
        if not path.is_file():
            raise ProcessingError('准备运行环境', f'ORB-SLAM3 文件不存在：{path}')
    return OrbEngine(orb, vocabulary)


def supports_inprocess_localization(context: OrbContext) -> bool:
    """检查当前 ORB 二进制是否支持建图后单进程缓存特征重定位。"""
    return orb_capabilities(context.engine.directory, context.environment).get('inprocess_localization') is True


def supports_keypoint_mask(context: OrbContext) -> bool:
    """检查当前 ORB 二进制是否支持非破坏性关键点级遮罩（建图与定位均可安全共用遮罩）。"""
    return orb_capabilities(context.engine.directory, context.environment).get('keypoint_mask') is True


def _merge_localized_maps(lens_dir: Path, lens: str, maps: tuple[AtlasMap, ...],
                          context: OrbContext, directory: Path) -> LensLocalization:
    merged = lens_dir / 'loc/frames.csv'
    merged.parent.mkdir(parents=True, exist_ok=True)
    log = directory / 'logs' / f'{lens}_merge.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    sources = [(f'm{item.index}', item.keyframes, str(lens_dir / f'loc_m{item.index}' / 'frames.csv')) for item in maps]
    stage = f'合并定位（{lens}）'
    try:
        result = orb_merge.merge(sources, merged)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        log.write_text(f'{error}\n', encoding='utf-8')
        raise ProcessingError(stage, f'{error}；日志：{log}', return_code=1) from error
    summary = (
        f"merged {merged} frames {result['frames']} valid per source {result['counts']} switches {result['switches']}"
    )
    log.write_text(summary + '\n', encoding='utf-8')
    append_run(directory, summary)
    return LensLocalization(lens, merged)


def build_maps(videos: tuple[LensVideo, ...], context: OrbContext,
               directory: Path, *, front_gyro_rotations: Path | None = None) -> tuple[MapAtlas, ...]:
    """第一轮视觉计算：每个镜头独立建图，仅建图时对工作镜头遮手。"""
    atlases = []
    for video in videos:
        atlas, _ = _build_atlas(video, context, directory, front_gyro_rotations=front_gyro_rotations)
        atlases.append(atlas)
    return tuple(atlases)


def _build_atlas(video: LensVideo, context: OrbContext, directory: Path, *,
                 front_gyro_rotations: Path | None = None, localize_after_mapping: bool = False,
                 information_stride: int = 0) -> tuple[MapAtlas, tuple[AtlasMap, ...]]:
    lens_dir = directory / video.lens
    lens_dir.mkdir(parents=True)
    linked_video = lens_dir / f'{video.lens}.mp4'
    linked_video.symlink_to(video.path.resolve())
    current = replace(video, path=linked_video)
    output = lens_dir / 'map'
    archive = output / 'map.osa'
    options = ['--save_map', str(archive), '--output_trajectory_csv', str(output / 'kf_traj.csv')]
    if video.lens == 'front' and front_gyro_rotations is not None:
        options += ['--mapping_gyro_rotations', str(front_gyro_rotations)]
    action = '建图并定位' if localize_after_mapping else '建图'
    stage = f'{action}（{video.lens}）'
    maps = run_orb(current, output, context, directory, stage=stage, extra=options, mask=video.mask,
                   inprocess_dir=lens_dir if localize_after_mapping else None,
                   information_stride=information_stride)
    if not archive.is_file() or archive.stat().st_size == 0:
        raise OrbUnavailable(stage, f'未生成地图；日志：{output / "log.txt"}',
                             category='no_usable_map', return_code=5)
    return MapAtlas(current, archive), maps


def relocalize_all_maps(atlases: tuple[MapAtlas, ...], context: OrbContext,
                        directory: Path, *, front_information_stride: int = 0,
                        front_pose_priors: dict[int, Path] | None = None) -> tuple[LensLocalization, ...]:
    """逐图重放同一视频并合并定位；导出工作镜头像素权重时应用建图遮手图。"""
    results = []
    for atlas in atlases:
        lens_dir = directory / atlas.video.lens
        first = lens_dir / 'loc_m0'
        front = atlas.video.lens == 'front'
        stride = front_information_stride if front else 0
        priors = (front_pose_priors or {}) if front else {}
        localize_map(atlas, 0, first, context, directory, pose_priors=priors.get(0), information_stride=stride)
        # 引擎在首次加载图集时输出地图元数据；解析集中在一个边界函数中。
        maps = read_atlas_maps(first / 'log.txt', lens=atlas.video.lens)
        for item in maps:
            if item.index != 0:
                localize_map(atlas, item.index, lens_dir / f'loc_m{item.index}', context, directory,
                             pose_priors=priors.get(item.index), information_stride=stride)
        merged = _merge_localized_maps(lens_dir, atlas.video.lens, maps, context, directory)
        results.append(merged)
    return tuple(results)


def build_and_localize_maps(videos: tuple[LensVideo, ...], context: OrbContext, directory: Path, *,
                            front_information_stride: int = 0) -> tuple[tuple[MapAtlas, ...], tuple[LensLocalization, ...]]:
    """支持时在单进程建图结束后直接完成固定地图定位，否则回退为两遍流程。"""
    inprocess_capable = supports_inprocess_localization(context)
    keypoint_mask_capable = supports_keypoint_mask(context)
    atlases, localizations = [], []
    for video in videos:
        same_mask = (
            video.mask is None
            or keypoint_mask_capable
            or (front_information_stride > 0 and video.lens == 'front')
        )
        if not (inprocess_capable and same_mask):
            (atlas,) = build_maps((video,), context, directory)
            (localization,) = relocalize_all_maps((atlas,), context, directory,
                                                  front_information_stride=front_information_stride)
            atlases.append(atlas)
            localizations.append(localization)
            continue

        atlas, maps = _build_atlas(
            video, context, directory, localize_after_mapping=True,
            information_stride=front_information_stride if video.lens == 'front' else 0)
        atlases.append(atlas)
        localizations.append(_merge_localized_maps(directory / video.lens, video.lens, maps, context, directory))
    return tuple(atlases), tuple(localizations)


def read_atlas_maps(log: Path, *, lens: str) -> tuple[AtlasMap, ...]:
    """ORB-SLAM3 已有日志接口 -> 地图索引和关键帧数，供逐图定位与合并使用。"""
    return _parse_atlas_maps(log.read_text(encoding='utf-8', errors='replace'), log, lens)


def _parse_atlas_maps(text: str, log: Path, lens: str) -> tuple[AtlasMap, ...]:
    items = tuple(AtlasMap(int(index), int(keyframes)) for index, keyframes in re.findall(
        r'^atlas_map index (\d+) id \d+ keyframes (\d+)\b', text, re.MULTILINE))
    if not items or items[0].index != 0 or len({item.index for item in items}) != len(items):
        raise ProcessingError(f'定位（{lens}）', f'无法读取图集中的地图列表；日志：{log}')
    return items


class WarmReverseUnavailable(RuntimeError):
    """The installed ORB driver predates forward warm-up for reverse playback."""


def localize_map(atlas: MapAtlas, index: int, output: Path,
                  context: OrbContext, directory: Path, *, reverse: bool = False,
                  frame_range: tuple[int, int] | None = None, warm_reverse: bool = False,
                  information_stride: int = 0, pose_priors: Path | None = None) -> None:
    extra = ['--load_map', str(atlas.archive), '--localization_only']
    if pose_priors is not None:
        extra += ['--localization_pose_priors', str(pose_priors)]
    use_mask = bool(information_stride) or supports_keypoint_mask(context)
    run_orb(atlas.video, output, context, directory, stage=f'定位（{atlas.video.lens}，地图 {index}）',
             extra=extra, information_stride=information_stride, map_index=index,
             mask=atlas.video.mask if use_mask else None,
             reverse=reverse, frame_range=frame_range, warm_reverse=warm_reverse)


def _validate_frames_csv(path: Path, expected_frames: int, *, start: int, end: int, reverse: bool,
                         require_information: bool) -> int:
    seen = 0
    with path.open() as stream:
        reader = csv.DictReader(stream)
        if require_information and 'camera_information' not in (reader.fieldnames or ()):
            raise ValueError('ORB 定位结果缺少请求的 camera_information 列，请运行 ./install.sh 更新驱动')
        for row in reader:
            expected_index = end - 1 - seen if reverse else start + seen
            if int(row['frame_idx']) != expected_index or not math.isfinite(float(row['t'])):
                raise ValueError('ORB 帧索引或时间戳无效')
            if row['ok'] == '1':
                values = [float(row[k]) for k in ('tx', 'ty', 'tz', 'qx', 'qy', 'qz', 'qw')]
                if not all(math.isfinite(v) for v in values) or not .81 < sum(v * v for v in values[3:]) < 1.21:
                    raise ValueError('ORB 定位位姿无效')
            seen += 1
    if seen != expected_frames:
        raise ValueError(f'ORB 帧表不完整：{seen}/{expected_frames}')
    return seen


@dataclass(frozen=True)
class _Playback:
    start: int
    end: int
    reverse: bool
    warm_reverse: bool

    @property
    def frames(self) -> int:
        return self.end - self.start

    @property
    def warmup_frames(self) -> int:
        return self.end + 1 if self.warm_reverse else 0

    def validate_csv(self, path: Path, *, require_information: bool) -> int:
        return _validate_frames_csv(path, self.frames, start=self.start, end=self.end,
                                    reverse=self.reverse, require_information=require_information)


def _orb_environment(context: OrbContext, map_index: int) -> dict[str, str]:
    environment = orb_child_environment(context.engine.directory, context.environment)
    environment['ORB_MAP_INDEX'] = str(map_index)
    # ORB pyramid workers should sleep while the serial mapper runs local BA.
    environment.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
    return operational.child_environment(environment)


def _orb_command(video, output, context, playback, *, extra, mask, range_requested, inprocess_dir, information_stride):
    initial_tag = context.parameters.initial_tag
    command = ['./x3_mono_slam', '--vocabulary', str(context.engine.vocabulary), '--setting', str(video.settings),
               '--input_video', str(video.path), '--output_frames_csv', str(output / 'frames.csv'),
               '--aruco_dict_id', str(initial_tag.dictionary),
               '--init_tag_id', str(initial_tag.id),
               '--init_tag_size', str(initial_tag.size_m)]
    if mask is not None:
        command += ['--mask_img', str(mask)]
    if playback.reverse:
        command += ['--reverse']
    if playback.warm_reverse:
        command.append('--warm_reverse')
    if range_requested:
        command += ['--frame_start', str(playback.start), '--frame_end', str(playback.end)]
    if information_stride:
        command += ['--front_information_stride', str(information_stride)]
    command += extra
    if inprocess_dir is not None:
        command += ['--localize_after_mapping_dir', str(inprocess_dir)]
    budget = operational.values('runtime')
    blocks = (playback.frames + playback.warmup_frames) // 30
    timeout_s = blocks * budget['slam_timeout_per_30_frames_s'] + budget['slam_timeout_base_s']
    if inprocess_dir is not None:
        timeout_s = int(timeout_s * 1.25) + 30
    return _engine_command(context, command, timeout_s=timeout_s)


def _execute_orb(command, context, output, stage, map_index) -> int:
    try:
        return execution.run_stage_command(command, output / 'log.txt', stage=stage,
                                  environment=_orb_environment(context, map_index),
                                  cwd=orb_executable(context.engine.directory).parent,
                                  stderr=output / 'stderr.txt', check=False)
    except ProcessingError as error:
        cause = error.__cause__
        if (not isinstance(cause, (FileNotFoundError, PermissionError))
                or cause.filename in {str(output / 'log.txt'), str(output / 'stderr.txt')}):
            raise
        category = 'engine_missing' if isinstance(cause, FileNotFoundError) else 'engine_start_failed'
        raise OrbUnavailable(stage, str(error), category=category, return_code=error.return_code) from error


def _execution_record(stage, lens, return_code, frame_count, playback, *, accepted=False) -> dict:
    return dict(stage=stage, lens=lens, return_code=return_code, expected_frames=playback.frames,
                video_frames=frame_count, frame_range=[playback.start, playback.end],
                compatibility_exit=return_code in (139, -11), accepted=accepted,
                reverse=playback.reverse, warmup_frames=playback.warmup_frames)


def _process_tracking(output, directory, video, context, playback, return_code, *, stage, inprocess_dir,
                      information_stride):
    log = output / 'log.txt'
    text = log.read_text(encoding='utf-8', errors='replace')
    tracked_lines = re.findall(r'TRACKED.*', text)
    prior_stats = re.search(r'^POSE_PRIOR available (\d+) attempted (\d+) accepted (\d+)$', text, re.MULTILINE)
    gyro_stats = re.search(r'^GYRO_TRACKING predicted (\d+) rejected (\d+) recovered (\d+) keyframes_withheld (\d+)$',
                           text, re.MULTILINE)
    notices = [stat[0] for stat in (prior_stats, gyro_stats) if stat is not None]
    append_run(directory, f'{output.name}: rc={return_code} ' + ' '.join(tracked_lines + notices))
    record = _execution_record(stage, video.lens, return_code, context.frame_count, playback)
    scheduling = re.findall(r'^offline_sync=([01])$', text, re.MULTILINE)
    record['offline_sync'] = bool(int(scheduling[-1])) if scheduling else None
    cadence = re.findall(r'^offline_keyframe_interval_s=(\S+) minimum_frames=(\d+)$', text, re.MULTILINE)
    record.update(offline_keyframe_interval_s=None, offline_minimum_keyframe_frames=None)
    try:
        if prior_stats:
            available, attempted, accepted = map(int, prior_stats.groups())
            record['pose_prior'] = dict(available=available, attempted=attempted, accepted=accepted)
        if gyro_stats:
            predicted, rejected, recovered, keyframes_withheld = map(int, gyro_stats.groups())
            record['gyro_tracking'] = dict(predicted=predicted, rejected=rejected, recovered=recovered,
                                           keyframes_withheld=keyframes_withheld)
        if cadence:
            interval = float(cadence[-1][0])
            if not math.isfinite(interval) or not 0 <= interval <= 1:
                raise ValueError('ORB 离线选帧间隔无效')
            record.update(offline_keyframe_interval_s=interval, offline_minimum_keyframe_frames=int(cadence[-1][1]))
        tracked = _validate_exit(text, log, stage, return_code, playback, context.engine)
        require_info = information_stride != 0
        seen = playback.validate_csv(output / 'frames.csv', require_information=require_info and inprocess_dir is None)
        path = directory / 'logs/tracking.json'
        summary = json.loads(path.read_text()) if path.is_file() else {}
        maps = ()
        if inprocess_dir is not None:
            maps = _parse_atlas_maps(text, log, video.lens)
            summary.update(_inprocess_tracking(text, maps, directory, inprocess_dir,
                                               playback, record, require_information=require_info))
        record.update(accepted=True, rows=seen, tracked=tracked)
        summary[f'{video.lens}/{output.name}'] = record
        write_json(path, summary)
        return maps
    except (OSError, ValueError, KeyError) as error:
        raise ProcessingError(stage, f'{error}；日志：{output / "log.txt"}') from error
    finally:
        write_json(output / 'execution.json', record)


def _validate_exit(text, log, stage, return_code, playback, engine) -> int:
    # A shutdown SIGSEGV is accepted only when the engine finished all frames.
    if return_code not in (0, 139, -11):
        stderr_path = log.with_name('stderr.txt')
        lines = [line.strip() for line in stderr_path.read_text(encoding='utf-8', errors='replace').splitlines()
                 if line.strip()] if stderr_path.is_file() else []
        if return_code == 109:
            if playback.warm_reverse and any('--warm_reverse' in line for line in lines):
                raise WarmReverseUnavailable('已安装的 ORB 驱动不支持 --warm_reverse')
            if any('--front_information_stride' in line or '--localize_after_mapping_dir' in line for line in lines):
                raise OrbUnavailable(stage, '当前 ORB 驱动不支持工作镜头地图像素权重或单进程重定位，请运行 ./install.sh 更新',
                                     category='engine_unsupported', return_code=return_code)
        cause = f'；{lines[-1][:500]}' if lines else ''
        category = 'engine_failed' if engine.vocabulary.is_file() else 'engine_missing'
        raise OrbUnavailable(stage, f'ORB 退出码 {return_code}{cause}；日志：{log}；错误日志：{stderr_path}',
                             category=category, return_code=return_code)
    stats = re.findall(r'^TRACKED (\d+) / (\d+)\b', text, re.MULTILINE)
    if not stats or int(stats[-1][1]) != playback.frames:
        if return_code in (139, -11):
            raise OrbUnavailable(stage, f'ORB 未处理完录像即退出；日志：{log}',
                                 category='engine_failed', return_code=return_code)
        raise ValueError('ORB 未写出完整帧数的结束统计')
    return int(stats[-1][0])


def _inprocess_tracking(text, maps, directory, inprocess_dir, playback, record, *, require_information):
    localized = {int(idx): (int(ok), int(total)) for idx, ok, total in re.findall(
        r'^LOCALIZED_MAP (\d+) TRACKED (\d+) / (\d+)\b', text, re.MULTILINE)}
    playback = replace(playback, reverse=False, warm_reverse=False)
    lens, return_code = record['lens'], record['return_code']
    scheduling = {key: record[key] for key in
                  ('offline_sync', 'offline_keyframe_interval_s', 'offline_minimum_keyframe_frames')}
    summary = {}
    for item in maps:
        ok, total = localized.get(item.index, (0, 0))
        if total != playback.frames:
            raise ValueError(f'ORB 未写出地图 {item.index} 完整帧数的单进程定位统计')
        name = f'loc_m{item.index}'
        loc_csv = inprocess_dir / name / 'frames.csv'
        if not loc_csv.is_file():
            raise ValueError(f'ORB 未生成地图 {item.index} 单进程定位结果：{loc_csv}')
        rows = playback.validate_csv(loc_csv, require_information=require_information)
        append_run(directory, f'{name}: rc={return_code} inprocess TRACKED {ok} / {total}')
        report = _execution_record(f'定位（{lens}，地图 {item.index}）', lens, return_code,
                                   record['video_frames'], playback, accepted=True)
        report.update(inprocess=True, **scheduling, rows=rows, tracked=ok)
        summary[f'{lens}/{name}'] = report
    return summary


def run_orb(video: LensVideo, output: Path, context: OrbContext, directory: Path, *,
             stage: str, extra: list[str], mask: Path | None = None, map_index: int = 0,
             reverse: bool = False, frame_range: tuple[int, int] | None = None, warm_reverse: bool = False,
             inprocess_dir: Path | None = None, information_stride: int = 0) -> tuple[AtlasMap, ...]:
    start, end = frame_range if frame_range is not None else (0, context.frame_count)
    if not (type(start) is int and type(end) is int and 0 <= start < end <= context.frame_count):
        raise ValueError('ORB 处理范围必须是视频内非空的 [start, end) 帧区间')
    if warm_reverse and (not reverse or end >= context.frame_count):
        raise ValueError('带正向预热的回追需要反向模式，并在视频内保留折返点')
    playback = _Playback(start, end, reverse, warm_reverse)
    output.mkdir(parents=True)
    command = _orb_command(video, output, context, playback, extra=extra, mask=mask,
                           range_requested=frame_range is not None, inprocess_dir=inprocess_dir,
                           information_stride=information_stride)
    return_code = _execute_orb(command, context, output, stage, map_index)
    return _process_tracking(output, directory, video, context, playback, return_code,
                             stage=stage, inprocess_dir=inprocess_dir, information_stride=information_stride)


def append_run(directory: Path, line: str) -> None:
    with (directory / 'logs/run.txt').open('a', encoding='utf-8') as output:
        output.write(line + '\n')


def _engine_command(context: OrbContext, command: list[str], *, timeout_s: int | None = None) -> list[str]:
    """沿用 nice、可选 taskset，以及 SLAM 的外部 timeout。"""
    prefix = ['nice', '-n', '10']
    if context.cores:
        prefix += ['taskset', '-c', context.cores]
    if timeout_s is not None:
        prefix += ['timeout', str(timeout_s)]
    return prefix + command
