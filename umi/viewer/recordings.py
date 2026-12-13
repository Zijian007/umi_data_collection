"""Read UMI output layouts into a small, explicit browser data contract."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
from copy import deepcopy
from functools import lru_cache, partial
from pathlib import Path

from ruamel.yaml.error import YAMLError

from umi.viewer import ViewerDataError
from umi.viewer.cache import file_identity
from umi.viewer.trajectory import (
    derive_body_tracks,
    read_frames,
    read_flange_trajectory,
    trajectory_from_poses,
)
from umi.viewer.video import rear_source
from umi.infra.files import read_yaml
from umi.store import layout
from umi.store.exclusions import read_excluded_takes, set_take_excluded
from umi.store.task_results import (
    arm_evidence,
    is_published_arm,
    published_arm_run,
    published_episode_arms,
    read_arm_settings,
    read_arm_summary,
    result_paths,
    scene_reference,
)
from umi.store.runs import read_task_state


_SKIP_DIRECTORIES = {
    'node_modules', 'details', 'debug', 'diagnostics', 'work', 'bundle', 'umi_calib_out', 'calibration_result',
    'run', '__pycache__', 'runs', 'versions', 'archive', 'cache', 'imports', 'mapping', 'videos', 'pending',
}

@lru_cache(maxsize=32)
def _read_manifest(identity: tuple) -> dict:
    return json.loads(Path(identity[0]).read_text(encoding='utf-8'))


def read_manifest(path: Path) -> dict:
    """Reuse parsed manifests while returning independent metadata to each consumer."""
    return deepcopy(_read_manifest(file_identity(path)))


@lru_cache(maxsize=4096)
def _read_capture_yaml(identity: tuple) -> dict:
    return read_yaml(Path(identity[0]))


def read_capture_yaml(path: Path) -> dict:
    """采集清单很小但纯 Python YAML 解析很慢；按文件身份记忆，返回独立副本。"""
    return deepcopy(_read_capture_yaml(file_identity(path)))


def recording_key(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:20]


def capture_status(directory: Path) -> dict:
    """从采集清单和状态读取身份、最近尝试与已发布结果。"""
    def read_manifest_yaml(path: Path) -> dict:
        try:
            return read_capture_yaml(path)
        except (ValueError, YAMLError) as error:
            raise ViewerDataError(f'采集清单格式无效：{path}；{error}') from error

    session_dir = directory.parent
    episode_path = layout.manifest(directory, 'take.yaml')
    session_path = layout.manifest(session_dir, 'manifest.yaml')
    episode = read_manifest_yaml(episode_path)
    session = read_manifest_yaml(session_path)
    collection_path = session_dir / 'collection.yaml'
    if not collection_path.is_file():
        raise ViewerDataError('批次缺少有效 collection.yaml')
    try:
        task_options = layout.task_configuration(directory)
    except (ValueError, YAMLError) as error:
        raise ViewerDataError(f'批次配置格式无效：{collection_path}；{error}') from error
    if ('collection' in session and (session_dir / session['collection']).resolve() != collection_path.resolve()
            or 'session' in episode and layout.manifest((directory / episode['session']).resolve(), 'manifest.yaml') != session_path):
        raise ViewerDataError('采集清单与所属目录不一致')
    batch_arms = session.get('expected_arms', [arm for arm in ('left', 'right') if arm in session['kit']['arms']])
    expected_arms = task_options.get('expected_arms', episode.get('expected_arms', batch_arms))
    view = read_task_state(directory, episode_path, session_path, expected_arms, episode['recordings'])
    return dict(scene=session_dir.parent.name, kit=session['kit']['id'], session=session_dir.name,
                name=directory.name, expected_arms=expected_arms, **view)


def read_episode(directory: Path, contains, *, shared: bool = False) -> tuple[dict, dict[str, Path]]:
    """shared=True 返回缓存中的只读清单（录像库扫描只取标量字段，省去每条 take 的深拷贝）。"""
    paths = result_paths(directory)
    if not contains(paths.manifest):
        raise ViewerDataError('任务清单超出查看目录')
    manifest = _read_manifest(file_identity(paths.manifest)) if shared else read_manifest(paths.manifest)
    try:
        arms = published_episode_arms(paths, manifest)
    except ValueError as error:
        raise ViewerDataError(str(error)) from error
    if any(not contains(path / 'trajectory.csv') for path in arms.values()):
        raise ViewerDataError('共享场景手路径缺失或越界')
    return manifest, arms


def _slerp_quaternion(q0: list[float], q1: list[float], fraction: float) -> list[float]:
    dot = sum(first * second for first, second in zip(q0, q1))
    target = q1
    if dot < 0:
        target = [-coordinate for coordinate in q1]
        dot = -dot
    if dot > 0.9995:
        interpolated = [(1 - fraction) * first + fraction * second for first, second in zip(q0, target)]
    else:
        angle = math.acos(max(-1.0, min(1.0, dot)))
        sin_angle = math.sin(angle)
        w0 = math.sin((1 - fraction) * angle) / sin_angle
        w1 = math.sin(fraction * angle) / sin_angle
        interpolated = [w0 * first + w1 * second for first, second in zip(q0, target)]
    norm = math.sqrt(sum(coordinate * coordinate for coordinate in interpolated))
    return [coordinate / norm for coordinate in interpolated]


def sample_track(times, track, query):
    positions, quaternions = [], []
    for time in query:
        right = min(len(times)-1, max(1, bisect.bisect_left(times, time)))
        left = right-1
        if not times[0]-1e-8 <= time <= times[-1]+1e-8:
            raise ViewerDataError('双手轨迹不能在共同时间区间外插值')
        fraction = max(0., min(1., (time-times[left])/(times[right]-times[left])))
        positions.append([(1-fraction)*a+fraction*b for a, b in zip(track['position'][left], track['position'][right])])
        quaternions.append(_slerp_quaternion(track['quaternion'][left], track['quaternion'][right], fraction))
    return trajectory_from_poses(query, positions, quaternions)


def load_episode(catalog, key: str, directory: Path, *, playback_only: bool = False) -> dict:
    metadata, paths = read_episode(directory, catalog.contains)
    load = partial(catalog.load, playback_only=True) if playback_only else catalog.load
    loaded = {arm: load(recording_key(path)) for arm, path in paths.items()}
    scene_record = scene_reference(metadata)
    for arm, recording in loaded.items():
        scene = recording['summary'].get('scene', {})
        if scene.get('frame_id') != scene_record['frame_id'] or scene.get('version') != scene_record['version']:
            raise ViewerDataError(f'{arm} 轨迹不属于本任务声明的场景坐标/地图版本')
    primary_arm = 'left' if 'left' in loaded else 'right'
    primary = loaded[primary_arm]
    start = max(recording['times'][0] for recording in loaded.values())
    end = min(recording['times'][-1] for recording in loaded.values())
    selected = [frame_index for frame_index, time in enumerate(primary['times']) if start <= time <= end]
    if len(selected) < 2:
        raise ViewerDataError('左右手没有共同有效时间')
    query = [primary['times'][frame_index] for frame_index in selected]
    primary['tracks'] = {
        name: trajectory_from_poses(query, [track['position'][i] for i in selected],
                                    [track['quaternion'][i] for i in selected])
        for name, track in primary['tracks'].items()
    }
    primary['frames'] = [primary['frames'][frame_index] for frame_index in selected]
    if primary.get('tag_distance') is not None:
        primary['tag_distance'] = {name: [values[frame_index] for frame_index in selected]
                                   for name, values in primary['tag_distance'].items()}
    primary['times'] = query
    primary.update(id=key, name=metadata.get('name', directory.parent.parent.name), path=str(directory),
        primary_arm=primary_arm, companion=None, companion_tracks={})
    if not playback_only:
        primary['episode'] = metadata
    for arm, other in loaded.items():
        if arm == primary_arm:
            continue
        tracks = other['tracks']
        companion = {name: value for name, value in other.items() if name != 'tracks'} if playback_only else other
        primary['companion'] = dict(companion, arm=arm)
        primary['companion_tracks'] = {name: sample_track(other['times'], track, query) for name, track in tracks.items()}
    return primary


def video_urls(base: str, video: Path | None) -> dict:
    from umi.viewer.video import cached_preview, video_version

    if video is None:
        return dict(video_url=None, poster_url=None, preview_url=None, preview_video_url=None, frame_url=None)
    version = video_version(video)
    preview = cached_preview(video)
    return dict(video_url=f'{base}/video?v={version}', poster_url=f'{base}/frame?t=0&v={version}',
                preview_url=f'{base}/preview', frame_url=f'{base}/frame',
                preview_video_url=f'{base}/preview/video?v={preview.stem}' if preview else None)


def _playback_summary(summary: dict) -> dict:
    fields = ('scene', 'status', 'mode', 'reason', 'calibration_used', 'constraint_fraction', 'position_support')
    selected = {field: summary[field] for field in fields if field in summary}
    fusion = summary.get('fusion') or {}
    for field in ('reconstruction_backend', 'maximum_position_support_gap_s', 'maximum_visual_gap_s'):
        if field in fusion:
            selected[field] = fusion[field]
    poster = fusion.get('environment_poster')
    if isinstance(poster, dict):
        selected['environment_poster'] = {
            key: poster[key] for key in ('status', 'final_reprojection_rms_px') if key in poster
        }
    return selected


def _poster_board_geometry(summary: dict, manifest: dict) -> dict | None:
    """Compute poster corners, center, top midpoint, and front-face normal in the output frame."""
    scene = summary.get('scene') or {}
    if scene.get('scope') != 'task_poster':
        return None
    matrix = scene.get('T_output_board')
    if matrix is None:
        return None

    sheet = (manifest.get('inputs') or {}).get('environment_tags', {}).get('sheet_size_m')
    if (isinstance(sheet, (list, tuple)) and len(sheet) == 2
            and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in sheet)):
        width, height = float(sheet[0]), float(sheet[1])
    else:
        t = [matrix[row][3] for row in range(3)]
        center_board = [-sum(matrix[row][col] * t[row] for row in range(3)) for col in range(3)]
        if center_board[0] > 0.05 and center_board[1] > 0.05 and abs(center_board[2]) < 1e-4:
            width, height = 2.0 * center_board[0], 2.0 * center_board[1]
        else:
            width, height = 1.0, 1.5

    def transform_point(point: tuple[float, float, float]) -> list[float]:
        return [sum(matrix[row][col] * point[col] for col in range(3)) + matrix[row][3] for row in range(3)]

    normal = [-matrix[row][2] for row in range(3)]
    norm = math.sqrt(sum(v * v for v in normal))
    if norm > 0:
        normal = [v / norm for v in normal]
    return dict(
        size_m=[round(width, 4), round(height, 4)],
        corners=[transform_point(p) for p in ((0.0, 0.0, 0.0), (width, 0.0, 0.0), (width, height, 0.0), (0.0, height, 0.0))],
        center=transform_point((width * 0.5, height * 0.5, 0.0)),
        top_midpoint=transform_point((width * 0.5, 0.0, 0.0)),
        normal=normal,
    )


class RecordingCatalog:
    """Only expose result directories and videos within the selected local root."""

    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        if not self.root.is_dir():
            raise ViewerDataError(f'数据目录不存在：{self.root}')
        self.run_root = result_paths(self.root).run
        self.directories: dict[str, Path] = {}
        self.task_dirs: dict[str, tuple[Path, str]] = {}

    def contains(self, path: Path) -> bool:
        resolved = path.resolve()
        if resolved.is_relative_to(self.run_root):
            return True
        # 单独打开任务时，允许读取该任务在批次内的集中产物。
        if layout.is_batch(self.root.parent):
            internal = self.root.parent / layout.INTERNAL / 'takes' / self.root.name
            if internal.resolve().is_relative_to(self.root.parent):
                return resolved.is_relative_to(internal.resolve())
        return False

    def summary(self, directory: Path) -> dict:
        return self._read_summary(directory)[0]

    def _read_summary(self, directory: Path) -> tuple[dict, dict]:
        manifest_path = directory.parent / 'take.json'
        if not is_published_arm(directory) or not self.contains(manifest_path):
            raise ViewerDataError('摘要文件超出当前数据目录。')
        try:
            manifest = read_manifest(manifest_path)
            return read_arm_summary(directory, manifest), manifest
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ViewerDataError(f'场景运行元数据无效：{error}') from error

    def _capture(self, directory: Path) -> dict:
        try:
            state_path = layout.manifest(directory, 'state.json')
            if state_path.exists() and not self.contains(state_path):
                raise ViewerDataError('任务状态超出查看目录')
            return capture_status(directory)
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return dict(status='pending')

    def _task_target(self, directory: Path) -> tuple[Path, str] | None:
        batch = directory.parent.resolve()
        if layout.is_batch(batch) and batch.is_relative_to(self.root):
            return batch, directory.name
        return None

    def _exclusion_fields(
        self,
        task_target: tuple[Path, str] | None,
        cache: dict[Path, dict[str, dict[str, str]]] | None = None,
    ) -> dict:
        if task_target is None:
            return dict(excludable=False, excluded=False, excluded_reason='', excluded_at='')
        batch, take_name = task_target
        if cache is not None and batch in cache:
            excluded_map = cache[batch]
        else:
            try:
                excluded_map = read_excluded_takes(batch)
            except ValueError:
                excluded_map = {}
            if cache is not None:
                cache[batch] = excluded_map
        info = excluded_map.get(take_name)
        return dict(
            excludable=True,
            excluded=info is not None,
            excluded_reason=(info or {}).get('reason', ''),
            excluded_at=(info or {}).get('excluded_at', ''),
        )

    def _unpublished_entry(
        self,
        directory: Path,
        capture: dict,
        exclusion: dict,
    ) -> dict:
        return dict(id=recording_key(directory),
                    name='/'.join(str(capture[name]) for name in ('scene', 'kit', 'session', 'name')),
                    path=str(directory.relative_to(self.root)), status=capture['status'],
                    available=False, serial=', '.join(capture['expected_arms']),
                    reason=capture.get('attempt', {}).get('reason', ''),
                    **exclusion)

    def _published_entry(
        self,
        episode: Path,
        task_name: str,
        capture: dict,
        exclusion: dict,
    ) -> tuple[dict, dict[str, Path]]:
        metadata, arms = read_episode(episode, self.contains, shared=True)
        key = recording_key(episode)
        interval = metadata['common_interval_s']
        kit = capture.get('kit') or metadata.get('kit', {}).get('id')
        scene = scene_reference(metadata)
        label = '/'.join(filter(None, (scene.get('name'), kit, metadata.get('session'), metadata.get('name', task_name))))
        entry = dict(id=key, name=label, path=str(episode.relative_to(self.root)),
            serial=('海报轨迹' if scene.get('scope') == 'task_poster' else
                    '仅局部排障（不导出）' if scene.get('scope') == 'local' else
                    '双手任务' if len(arms) == 2 else '单手任务'), status=capture.get('status', metadata['status']),
            published=capture.get('published'), current=capture.get('current'), attempt=capture.get('attempt'),
            available=True, duration=interval[1] - interval[0],
            rows=metadata.get('rows'), calibration=scene['version'],
            **exclusion)
        index = {key: episode.resolve()}
        index.update((recording_key(path), path) for path in arms.values())
        return entry, index

    def scan(self) -> dict:
        directories = {}
        task_dirs: dict[str, tuple[Path, str]] = {}
        excluded_cache: dict[Path, dict[str, dict[str, str]]] = {}
        entries = []
        for current, children, files in os.walk(self.root, followlinks=False):
            directory = Path(current)
            children[:] = sorted(name for name in children if name not in _SKIP_DIRECTORIES and not name.startswith('.'))
            capture = {}
            episode = directory
            task_target = None
            capture_path = layout.manifest(directory, 'take.yaml')
            if capture_path.is_file() and self.contains(capture_path):
                children.clear()
                capture = self._capture(directory)
                task_target = self._task_target(directory)
                published = capture.get('published')
                if not published:
                    if 'scene' in capture:
                        exclusion = self._exclusion_fields(task_target, excluded_cache)
                        entry = self._unpublished_entry(directory, capture, exclusion)
                        entries.append(entry)
                        if task_target is not None:
                            task_dirs[entry['id']] = task_target
                    continue
                episode = directory / Path(published['path']).name

            # The result pointer selects the current release. Never descend into run history.
            if result_paths(episode).manifest.is_file():
                children.clear()
                try:
                    exclusion = self._exclusion_fields(task_target, excluded_cache)
                    entry, index = self._published_entry(episode, directory.name, capture, exclusion)
                except (ViewerDataError, OSError, ValueError, KeyError):
                    continue
                entries.append(entry)
                directories.update(index)
                if task_target is not None:
                    task_dirs[entry['id']] = task_target
            elif 'take.json' in files:
                children.clear()
        self.directories = directories
        self.task_dirs = task_dirs
        entries.sort(key=lambda entry: (entry.get('available', True), entry['name']), reverse=True)
        return dict(root=str(self.root), recordings=entries)

    def set_exclusion(self, key: str, *, excluded: bool, reason: str = '') -> dict:
        target = self.task_dirs.get(key)
        if target is None:
            if key in self.directories:
                raise ViewerDataError('当前条目不属于可排除的场景批次任务。')
            raise KeyError(key)
        batch, take_name = target
        if not batch.is_relative_to(self.root) or not layout.is_batch(batch):
            raise ViewerDataError('排除目标超出当前查看目录。')
        updated = set_take_excluded(batch, take_name, excluded=excluded, reason=reason)
        info = updated.get(take_name)
        return dict(
            id=key,
            excludable=True,
            excluded=info is not None,
            excluded_reason=(info or {}).get('reason', ''),
            excluded_at=(info or {}).get('excluded_at', ''),
        )

    def directory(self, key: str) -> Path:
        directory = self.directories.get(key)
        if directory is None or not self.contains(directory):
            raise ViewerDataError('录像不存在，请刷新列表。')
        return directory

    def _media_directory(self, key: str) -> Path:
        directory = self.directory(key)
        if result_paths(directory).manifest.is_file():
            _, arms = read_episode(directory, self.contains)
            return arms['left'] if 'left' in arms else arms['right']
        return directory

    def video_path(self, key: str) -> Path | None:
        path = self._media_directory(key) / 'front.mp4'
        return path if path.is_file() and self.contains(path) else None

    def rear_source(self, key: str):
        directory = self.directory(key)

        def contains_raw(path: Path) -> bool:
            if self.contains(path):
                return True
            # Opening take_001/results resolves to its published run directory.
            # In that mode only the matching task and arm may supply an INSV.
            run = published_arm_run(directory)
            task = run.parent.parent
            if (self.run_root != run or run.parent.name != 'runs' or task.parent.name != 'takes'
                    or task.parent.parent.name != layout.INTERNAL):
                return False
            arm_inputs = task.parent.parent.parent / task.name / directory.name
            return path.resolve().is_relative_to(arm_inputs)

        return rear_source(directory, self.contains, contains_raw=contains_raw)

    def load_map_points(self, key: str) -> dict:
        from umi.viewer import maps
        directory = self._media_directory(key)
        return maps.load(directory, self.summary(directory))

    def load_poster_vio_viz(self, key: str) -> dict:
        from umi.viewer import poster_vio_viz
        return poster_vio_viz.load(self.directory(key), self.contains)

    def details(self, key: str) -> dict:
        directory = self.directory(key)
        if result_paths(directory).manifest.is_file():
            episode, _ = read_episode(directory, self.contains)
            return dict(directory=str(directory), episode=episode)
        return dict(directory=str(directory), summary=self.summary(directory))

    def playback(self, key: str) -> dict:
        """Return the trajectory and media data needed before opening diagnostics."""
        recording = self.load(key, playback_only=True)
        for arm in (recording, recording.get('companion')):
            if arm is None:
                continue
            media_key = arm.get('video_recording_id', arm['id'])
            source = self.rear_source(media_key)
            if source is not None:
                path, clip = source
                base = f'/api/recordings/{media_key}/rear'
                arm['rear'] = (video_urls(base, path) if clip is None else
                               dict(preview_url=f'{base}/preview', frame_url=f'{base}/frame'))
        recording.update(self._exclusion_fields(self.task_dirs.get(key)))
        return recording

    def load(self, key: str, *, playback_only: bool = False) -> dict:
        directory = self.directory(key)
        if result_paths(directory).manifest.is_file():
            return load_episode(self, key, directory, playback_only=playback_only)
        summary, manifest = self._read_summary(directory)
        pose_path = directory / 'trajectory.csv'
        if not self.contains(pose_path):
            raise ViewerDataError('轨迹文件超出当前数据目录。')
        flange, tag_distance = read_flange_trajectory(pose_path)
        times = flange.pop('times')
        tracks = dict(flange=flange)
        frames_path = arm_evidence(directory, 'frames.csv')
        if not self.contains(frames_path):
            raise ViewerDataError('逐帧文件超出当前数据目录。')
        frames, notes = read_frames(frames_path, times)
        try:
            tracks.update(derive_body_tracks(times, flange, read_arm_settings(directory, manifest)))
        except (OSError, ValueError, KeyError, TypeError) as error:
            notes.append(f'相机/IMU 显示轨迹未重建：{error}')
        front_path = directory / 'front.mp4'
        video = front_path if front_path.is_file() and self.contains(front_path) else None
        urls = video_urls(f'/api/recordings/{key}', video)
        return dict(id=key, name=directory.name, path=str(directory),
                    summary=_playback_summary(summary) if playback_only else summary, times=times,
                    tag_distance=tag_distance, poster_board=_poster_board_geometry(summary, manifest),
                    tracks=tracks, frames=frames, notes=notes + list(summary.get('notes') or []),
                    video_recording_id=key, **urls,
                    video_time_offset_s=summary.get('video_time_offset_s', times[0]),
                    video_note='工作镜头裁切视频 · 与轨迹使用同一视频时钟' if video else '未保留工作镜头视频，仍可独立回放三维轨迹。')
