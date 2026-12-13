"""Track calibrated front/rear features on synchronized grayscale frames.

Pixels use the calibrated 1920 full half-frame (restricted to the valid fisheye disc r <= 880 px).
Forward/backward optical flow and geometric triangulation reject invalid tracks before they enter
the joint graph. The KB4 geometry and landmark staging follow specialist da29719 (MIT, see NOTICE.md).
"""
from __future__ import annotations

from functools import lru_cache
import os
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field

import cv2
import numpy as np

from umi.config.parameter_models import PosterVioOptions
from umi.core.frame import CROP, LENS_HALF, MAX_FISHEYE_RADIUS_HALF_PX, crop_xywh
from umi.perception.video.hwaccel import resolve_flow_backend
from umi.reconstruction.backends.poster_vio.constants import (
    FEATURE_MAX_HALF_ANGLE_DEG,
    GEOMETRIC_THRESHOLD_PX,
    MAXIMUM_LANDMARK_DEPTH_M,
    MINIMUM_LANDMARK_DEPTH_M,
    MINIMUM_PARALLAX_DEG,
    REVISIT_MATCH_RATIO,
    REVISIT_MAXIMUM_BANK,
    REVISIT_MAXIMUM_REPROJECTION_PX,
)
from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_batch

# cv2.setRNGSeed 修改进程全局随机状态；并发跟踪双镜头时仅需保护 RANSAC 调用段。
_ESSENTIAL_RNG_LOCK = threading.Lock()
_VALID_FISHEYE_RADIUS_PX = MAX_FISHEYE_RADIUS_HALF_PX
_DEFAULT_OPENCV_THREADS = 4
_UNTHROTTLED_OPENCV_THREADS = 8


@lru_cache(maxsize=8)
def _valid_fisheye_disc_mask(cx: float = CROP / 2.0, cy: float = CROP / 2.0) -> np.ndarray:
    """Mask out the four black corners beyond the valid 1920×1920 fisheye disc (r > 880 px) around (cx, cy)."""
    yy, xx = np.ogrid[:CROP, :CROP]
    inside = (xx - float(cx)) ** 2 + (yy - float(cy)) ** 2 <= _VALID_FISHEYE_RADIUS_PX ** 2
    return np.where(inside, 255, 0).astype(np.uint8)


def _sample_indices(length, limit):
    # Called only when length > limit >= 2. The spacing exceeds one index.
    return np.rint(np.linspace(0, length - 1, limit)).astype(int)


def subsample_observations(node_indices, pixels, maximum_observations):
    """保留首尾和均匀分布的中间观测，限制单条轨迹进入联合图的规模。"""
    nodes = np.asarray(node_indices)
    points = np.asarray(pixels)
    if nodes.ndim != 1 or points.shape != (len(nodes), 2):
        raise ValueError('poster_vio 自然特征轨迹观测形状无效')
    if maximum_observations is not None and (type(maximum_observations) is not int
                                             or maximum_observations < 2):
        raise ValueError('poster_vio 自然特征轨迹观测上限必须至少为 2')
    if maximum_observations is None or len(nodes) <= maximum_observations:
        return nodes, points
    selected = _sample_indices(len(nodes), maximum_observations)
    return nodes[selected], points[selected]


@dataclass(frozen=True)
class FeatureCameraInput:
    """One camera's exact source frames, IMU graph nodes and frozen geometry."""

    camera: str
    source_frames: np.ndarray
    video_times_s: np.ndarray
    node_indices: np.ndarray
    seed_poses: np.ndarray
    camera_from_imu: np.ndarray
    model: object
    feature_mask: np.ndarray | None = None
    excluded_polygons: dict = field(default_factory=dict)
    minimum_track_length: int | None = None
    should_purify_front: bool = False


@dataclass
class _ActiveTrack:
    history: list[tuple[int, np.ndarray]] = field(default_factory=list)
    descriptor: np.ndarray | None = None
    age: int = 1
    revisit_count: int = 0

    @property
    def point(self):
        return self.history[-1][1]

    def observe(self, node, point, limit):
        self.history.append((node, point.astype(float)))
        if len(self.history) > limit:
            self.history = [self.history[i] for i in _sample_indices(len(self.history), limit)]


def _count_valid_grid_cells(mask: np.ndarray, grid_size: int, *, min_valid_fraction: float = 0.05) -> int:
    """统计有效鱼眼掩膜覆盖到的网格单元数量，避免圆外黑边稀释每格配额。"""
    if grid_size <= 0:
        return 1
    h, w = mask.shape[:2]
    ys = np.linspace(0, h, grid_size + 1, dtype=int)
    xs = np.linspace(0, w, grid_size + 1, dtype=int)
    valid = 0
    for gy in range(grid_size):
        for gx in range(grid_size):
            cell = mask[ys[gy] : ys[gy + 1], xs[gx] : xs[gx + 1]]
            if cell.size and float(np.mean(cell > 0)) >= min_valid_fraction:
                valid += 1
    return max(1, valid)


def select_spatial_grid_corners(
    candidates: np.ndarray,
    active_points: np.ndarray,
    *,
    need: int,
    max_features: int,
    grid_size: int,
    active_cell_count: int,
    image_size: int = CROP,
) -> np.ndarray:
    """在全图统一阈值筛选并按响应降序排列的候选中，按鱼眼网格均衡取点并全局高质量回补。"""
    if need <= 0 or not len(candidates):
        return np.empty((0, 2), dtype=candidates.dtype if len(candidates) else np.float32)
    if grid_size <= 0 or len(candidates) <= need:
        return candidates[:need]
    cell_size = float(image_size) / float(grid_size)
    counts = np.zeros((grid_size, grid_size), dtype=int)
    if len(active_points):
        ax = np.clip((active_points[:, 0] / cell_size).astype(int), 0, grid_size - 1)
        ay = np.clip((active_points[:, 1] / cell_size).astype(int), 0, grid_size - 1)
        np.add.at(counts, (ay, ax), 1)
    valid_cells = max(1, int(active_cell_count))
    per_cell_quota = max(1, (int(max_features) + valid_cells - 1) // valid_cells)
    cx = np.clip((candidates[:, 0] / cell_size).astype(int), 0, grid_size - 1)
    cy = np.clip((candidates[:, 1] / cell_size).astype(int), 0, grid_size - 1)
    picked_mask = np.zeros(len(candidates), dtype=bool)
    picked_indices: list[int] = []
    # 第一轮：按全图响应降序优先填满未达配额的网格，绝不降低全局角点响应门槛
    for idx in range(len(candidates)):
        gx, gy = int(cx[idx]), int(cy[idx])
        if counts[gy, gx] < per_cell_quota:
            counts[gy, gx] += 1
            picked_mask[idx] = True
            picked_indices.append(idx)
            if len(picked_indices) >= need:
                break
    # 第二轮：若有效纹理集中在局部导致总数不足，按全图响应降序用剩余候选回补
    if len(picked_indices) < need:
        remaining = np.flatnonzero(~picked_mask)[: need - len(picked_indices)]
        picked_indices.extend(remaining.tolist())
    return candidates[picked_indices]


class _FeatureTracker:
    def __init__(self, camera_input, *, max_features, maximum_tracks, minimum_track_length, maximum_track_length,
                 parameters, maximum_observations_per_track=None):
        self.camera_input = camera_input
        self.parameters = parameters
        frames, times, nodes = map(np.asarray, (camera_input.source_frames, camera_input.video_times_s, camera_input.node_indices))
        if (camera_input.camera not in LENS_HALF or frames.ndim != 1 or times.ndim != 1 or nodes.ndim != 1
                or len(frames) != len(times) or len(frames) != len(nodes)
                or not np.issubdtype(frames.dtype, np.integer) or np.any(frames < 0)
                or not np.issubdtype(nodes.dtype, np.integer)
                or np.any(nodes < 0) or np.any(nodes >= len(camera_input.seed_poses))
                or np.any(np.diff(frames) <= 0) or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0) or np.any(np.diff(nodes) <= 0)):
            raise ValueError('poster_vio 自然特征相机、源帧、时间和节点必须有效且一一对应')
        if camera_input.camera == 'front' and camera_input.feature_mask is None:
            raise ValueError('poster_vio front 自然特征必须使用冻结遮手图')
        if camera_input.feature_mask is not None and (
                camera_input.feature_mask.shape != (CROP, CROP) or camera_input.feature_mask.dtype != np.uint8):
            raise ValueError('poster_vio 自然特征遮手图必须匹配标定裁切和灰度格式')
        cx = round(float(camera_input.model.cx), 2)
        cy = round(float(camera_input.model.cy), 2)
        disc_mask = _valid_fisheye_disc_mask(cx, cy)
        self.mask = (disc_mask.copy() if camera_input.feature_mask is None
                     else cv2.bitwise_and(camera_input.feature_mask, disc_mask))
        self.frames, self.times, self.nodes = frames, times, nodes
        self.crop = crop_xywh(LENS_HALF[camera_input.camera])
        self.camera_from_imu_inverse = np.linalg.inv(camera_input.camera_from_imu)
        self.max_features = max_features
        self.spatial_grid_size = int(getattr(parameters.frontend, 'spatial_grid_size', 0))
        self._valid_grid_cells = _count_valid_grid_cells(self.mask, self.spatial_grid_size)
        effective_min_len = camera_input.minimum_track_length if camera_input.minimum_track_length is not None else minimum_track_length
        if type(effective_min_len) is not int or not 2 <= effective_min_len <= maximum_track_length:
            raise ValueError('poster_vio 自然特征相机最短轨迹长度无效')
        if maximum_observations_per_track is not None and maximum_observations_per_track < effective_min_len:
            raise ValueError('poster_vio 自然特征观测上限不能少于相机最短轨迹长度')
        self.minimum_track_length, self.maximum_track_length = effective_min_len, maximum_track_length
        self.maximum_observations_per_track = maximum_observations_per_track
        self.active: dict[int, _ActiveTrack] = {}
        self.retained, self.bank = {}, {}
        self.pending = []
        self.stats = dict(created_tracks=0, reassociations=0, reassociation_rollbacks=0,
                          geometric_rejections=0, triangulation_batches=0)
        self.next_id = 0
        # Reserve output slots across the entire recording. Active tracks keep
        # renewing even after early intervals have filled their archive quota.
        self.bin_count = min(maximum_tracks, max(1, (len(frames) + maximum_track_length - 1) // maximum_track_length))
        self.bin_quotas = [maximum_tracks // self.bin_count + int(i < maximum_tracks % self.bin_count)
                           for i in range(self.bin_count)]
        self.previous = None
        self.selected_index = 0
        self._orb = cv2.ORB_create() if parameters.revisit.enabled else None
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING) if parameters.revisit.enabled else None

    @property
    def is_done(self):
        return self.selected_index == len(self.frames)

    def consume(self, source_index, gray, timestamp):
        if self.is_done or source_index != self.frames[self.selected_index]:
            return
        frame_time = self.times[self.selected_index]
        if timestamp is None or not np.isclose(timestamp, frame_time, rtol=0, atol=1e-7):
            raise ValueError(f'poster_vio {self.camera_input.camera} 原片时间戳与冻结观测不一致')
        x, y, width, height = self.crop
        current = np.ascontiguousarray(gray[y:y + height, x:x + width])
        mask = self._frame_mask(source_index)
        node = int(self.nodes[self.selected_index])
        if self.active:
            self._follow_tracks(current, mask, node, source_index)
        if len(self.active) < max(1, self.max_features // 2):
            self.flush()
            self._detect_tracks(current, mask, node, frame_time)
        if len(self.pending) >= 64:
            self.flush()
        self.previous = current
        self.selected_index += 1

    def _frame_mask(self, source_index):
        polygons = self.camera_input.excluded_polygons.get(int(source_index), ())
        if not polygons:
            return self.mask
        mask = self.mask.copy()
        for polygon in polygons:
            cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 0)
        return mask

    def _follow_tracks(self, current, mask, node, source_index):
        points = np.asarray([track.point for track in self.active.values()], dtype=np.float32)
        predicted, keep = self._flow_matches(current, points)
        candidates = np.flatnonzero(keep)
        if len(candidates):
            consistent = bearing_inliers(points[candidates], predicted[candidates], self.camera_input.model,
                self._camera_pose(self.nodes[self.selected_index - 1]), self._camera_pose(node),
                threshold_px=GEOMETRIC_THRESHOLD_PX,
                seed=int(source_index) * 2 + int(self.camera_input.camera == 'front'),
                max_half_angle_deg=FEATURE_MAX_HALF_ANGLE_DEG,
                use_essential_ransac=not self.camera_input.should_purify_front)
            self.stats['geometric_rejections'] += int(np.count_nonzero(~consistent))
            keep[candidates] &= consistent

        following = {}
        for (track_id, track), point, good in zip(self.active.items(), predicted, keep):
            if good and mask[int(round(point[1])), int(round(point[0]))]:
                track.observe(node, point, self.maximum_track_length)
                track.age += 1
                if track.age < self.maximum_track_length:
                    following[track_id] = track
        for track_id in self.active.keys() - following.keys():
            self._retire(track_id)
        self.active = following

    def _flow_matches(self, current, points):
        predicted, status, _ = cv2.calcOpticalFlowPyrLK(self.previous, current, points, None)
        if predicted is not None and status is not None:
            backward, back_status, _ = cv2.calcOpticalFlowPyrLK(current, self.previous, predicted, None)
            if backward is not None and back_status is not None:
                return predicted, (status.ravel().astype(bool) & back_status.ravel().astype(bool)
                    & (np.linalg.norm(backward - points, axis=1) <= 1.)
                    & np.isfinite(predicted).all(axis=1)
                    & (predicted >= 1).all(axis=1) & (predicted < CROP - 1).all(axis=1))
        return points, np.zeros(len(points), dtype=bool)

    def _camera_pose(self, node):
        return self.camera_input.seed_poses[node] @ self.camera_from_imu_inverse

    def _detect_tracks(self, current, mask, node, frame_time):
        if self.active:
            if mask is self.mask:
                mask = mask.copy()
            for track in self.active.values():
                cv2.circle(mask, tuple(np.round(track.point).astype(int)), 12, 0, -1)
        need = self.max_features - len(self.active)
        if need <= 0:
            return
        candidate_limit = max(need * 4, self.max_features * 4) if self.spatial_grid_size > 0 else need
        found = cv2.goodFeaturesToTrack(current, maxCorners=candidate_limit,
                                         qualityLevel=.01, minDistance=10, blockSize=7, mask=mask)
        if found is None:
            return
        points = found.reshape(-1, 2)
        if self.spatial_grid_size > 0:
            active_pts = (
                np.asarray([track.point for track in self.active.values()], dtype=np.float32)
                if self.active
                else np.empty((0, 2), dtype=np.float32)
            )
            points = select_spatial_grid_corners(
                points,
                active_pts,
                need=need,
                max_features=self.max_features,
                grid_size=self.spatial_grid_size,
                active_cell_count=self._valid_grid_cells,
            )
        descriptors, matches = {}, {}
        if self._orb is not None:
            descriptors = describe(current, points, orb=self._orb)
            revisit = self.parameters.revisit
            gap = revisit.maximum_gap_s
            # Use the frozen video time at both ends to avoid rounding at an exposure.
            self.bank = {key: track for key, track in self.bank.items() if frame_time - track['last_time_s'] <= gap}
            matches = match_revisits(points, descriptors, self.bank, self._camera_pose(node), self.camera_input.model,
                frame_time, maximum_gap_s=gap, ratio=REVISIT_MATCH_RATIO,
                maximum_reprojection_px=REVISIT_MAXIMUM_REPROJECTION_PX,
                matcher=self._matcher)
        for row, point in enumerate(points):
            track = _ActiveTrack(descriptor=descriptors.get(row))
            if row in matches:
                track_id = matches[row]
                retired = self.bank.pop(track_id)
                track.history = list(zip(retired['node_indices'].tolist(), retired['pixels'].copy()))
                track.revisit_count = retired.get('revisit_count', 0) + 1
                self.stats['reassociations'] += 1
            else:
                if self.next_id >= 1_000_000:
                    raise ValueError('poster_vio 自然特征 ID 命名空间耗尽')
                track_id = self.next_id
                self.next_id += 1
                self.stats['created_tracks'] += 1
            track.observe(node, point, self.maximum_track_length)
            self.active[track_id] = track

    def _retire(self, track_id):
        track = self.active.pop(track_id)
        if len(track.history) < self.minimum_track_length:
            return
        nodes, pixels = zip(*track.history)
        nodes, pixels = subsample_observations(nodes, pixels, self.maximum_observations_per_track)
        self.pending.append(dict(track_id=track_id, node_indices=nodes, pixels=pixels,
            camera=self.camera_input.camera, descriptor=track.descriptor, revisit_count=track.revisit_count))

    def flush(self):
        if not self.pending:
            return
        candidates, training = [], []
        stride = self.parameters.holdout.natural_stride
        for track in self.pending:
            held = (track['node_indices'] % stride == stride - 1) if stride else np.zeros(len(track['pixels']), dtype=bool)
            if np.count_nonzero(~held) < self.minimum_track_length:
                if track.get('revisit_count', 0) > 0:
                    self.stats['reassociation_rollbacks'] += 1
                continue
            track['holdout_mask'] = held
            candidates.append(track)
            training.append(dict(node_indices=track['node_indices'][~held], pixels=track['pixels'][~held]))
        points = triangulate_batch(training, self.camera_input.seed_poses, self.camera_input.camera_from_imu, self.camera_input.model,
                                   minimum_parallax_deg=MINIMUM_PARALLAX_DEG,
                                   minimum_depth_m=MINIMUM_LANDMARK_DEPTH_M, maximum_depth_m=MAXIMUM_LANDMARK_DEPTH_M,
                                   should_purify_front=bool(self.camera_input.should_purify_front))
        self.stats['triangulation_batches'] += 1
        for track, point in zip(candidates, points):
            if not np.isfinite(point).all():
                if track.get('revisit_count', 0) > 0:
                    self.stats['reassociation_rollbacks'] += 1
                continue
            track['initial_point_m'] = point
            # 仅在重关联后的合并轨迹通过三角化后才替换旧轨迹，避免失败重关联丢弃历史有效轨迹。
            for existing_bucket in self.retained.values():
                existing_bucket[:] = [record for record in existing_bucket if record['track_id'] != track['track_id']]
            start = int(np.searchsorted(self.nodes, track['node_indices'][0]))
            end = int(np.searchsorted(self.nodes, track['node_indices'][-1]))
            track['last_time_s'] = float(self.times[end])
            fraction = (self.times[start] - self.times[0]) / max(float(self.times[-1] - self.times[0]), 1e-12)
            bin_index = min(self.bin_count - 1, int(fraction * self.bin_count))
            bucket = self.retained.setdefault(bin_index, [])
            bucket.append(track)
            bucket.sort(key=lambda record: (-len(record['node_indices']), record['track_id']))
            del bucket[self.bin_quotas[bin_index]:]
            if track['descriptor'] is not None and self.parameters.revisit.enabled:
                self.bank[track['track_id']] = track
        self.pending.clear()
        while len(self.bank) > REVISIT_MAXIMUM_BANK:
            self.bank.pop(next(iter(self.bank)))

    def finish(self):
        if not self.is_done:
            raise ValueError(f'poster_vio 原片截断或缺少 {self.camera_input.camera} 自然特征源帧')
        for track_id in list(self.active):
            self._retire(track_id)
        self.flush()
        return tuple({key: value for key, value in track.items() if key not in ('descriptor', 'last_time_s')}
                     for index in sorted(self.retained) for track in self.retained[index])


GrayFrames = Iterable[tuple[int, np.ndarray, float | None]]
FrameReader = Callable[[set[int]], AbstractContextManager[GrayFrames]]


def track_frames(cameras: tuple[FeatureCameraInput, ...], read_frames: FrameReader, *,
                 parameters: PosterVioOptions, max_features=200, maximum_tracks=2000,
                 minimum_track_length=3, maximum_track_length=40,
                 maximum_observations_per_track=None, diagnostics=None,
                 device_index: int | None = None):
    """Track selected grayscale exposures, releasing the source on success or failure."""
    if (any(type(value) is not int or value < 1 for value in
            (max_features, maximum_tracks, minimum_track_length, maximum_track_length))
            or not 2 <= minimum_track_length <= maximum_track_length):
        raise ValueError('poster_vio 自然特征数量必须为正整数，轨迹长度必须满足 2 <= 最短 <= 最长')
    if (maximum_observations_per_track is not None
            and (type(maximum_observations_per_track) is not int
                 or maximum_observations_per_track < minimum_track_length)):
        raise ValueError('poster_vio 自然特征观测上限必须为整数且不少于最短轨迹长度')
    if not cameras or len({camera_input.camera for camera_input in cameras}) != len(cameras):
        raise ValueError('poster_vio 自然特征需要不重复的相机输入')
    effective_backend = resolve_flow_backend(parameters.frontend.flow_backend)
    if effective_backend == 'dis_cuda':
        from umi.reconstruction.backends.poster_vio.gpu_tracker import GpuFeatureTracker

        trackers = [
            GpuFeatureTracker(
                camera_input,
                max_features=max_features,
                maximum_tracks=maximum_tracks,
                minimum_track_length=minimum_track_length,
                maximum_track_length=maximum_track_length,
                maximum_observations_per_track=maximum_observations_per_track,
                parameters=parameters,
                device_index=device_index,
            )
            for camera_input in cameras
        ]
    else:
        trackers = [_FeatureTracker(camera_input, max_features=max_features, maximum_tracks=maximum_tracks,
                    minimum_track_length=minimum_track_length, maximum_track_length=maximum_track_length,
                    maximum_observations_per_track=maximum_observations_per_track, parameters=parameters)
                    for camera_input in cameras]
    prev_cv2_threads = cv2.getNumThreads()
    throttled_cv2 = (
        effective_backend != 'dis_cuda'
        and prev_cv2_threads > _UNTHROTTLED_OPENCV_THREADS
        and 'UMI_OPENCV_THREADS' not in os.environ
    )
    if throttled_cv2:
        cv2.setNumThreads(_DEFAULT_OPENCV_THREADS)
    try:
        selected_frames = {int(index) for tracker in trackers for index in tracker.frames}
        if selected_frames:
            with read_frames(selected_frames) as frames:
                _dispatch_frames(frames, trackers)
        result = {tracker.camera_input.camera: tracker.finish() for tracker in trackers}
    finally:
        for tracker in trackers:
            if hasattr(tracker, 'close'):
                tracker.close()
        if throttled_cv2:
            cv2.setNumThreads(prev_cv2_threads)
    if diagnostics is not None:
        diagnostics.update({tracker.camera_input.camera: dict(
            tracker.stats,
            flow_backend=effective_backend,
            max_features=tracker.max_features,
            retained_tracks=len(result[tracker.camera_input.camera]),
            retained_observations=sum(len(track['node_indices']) for track in result[tracker.camera_input.camera]),
            maximum_observations_per_track=tracker.maximum_observations_per_track)
                            for tracker in trackers})
    return result


def _dispatch_frames(frames: GrayFrames, trackers):
    """Overlap source reads with tracking and process each lens in frame order."""
    schedules = [iter(tracker.frames) for tracker in trackers]
    next_frames = [next(schedule, None) for schedule in schedules]
    use_pool = len(trackers) > 1 or not hasattr(trackers[0], '_worker')
    executor = ThreadPoolExecutor(max_workers=len(trackers)) if use_pool else nullcontext()
    pending = []
    with executor as pool:
        try:
            for source_index, gray, timestamp in frames:
                ready = [index for index, target in enumerate(next_frames) if source_index == target]
                if not ready:
                    continue
                for future in pending:
                    future.result()
                if pool is None:
                    trackers[ready[0]].consume(source_index, gray, timestamp)
                else:
                    pending = [pool.submit(trackers[i].consume, source_index, gray, timestamp) for i in ready]
                for i in ready:
                    next_frames[i] = next(schedules[i], None)
                if all(target is None for target in next_frames):
                    break
            for future in pending:
                future.result()
        finally:
            for future in pending:
                future.cancel()


def bearing_inliers(previous, current, model, previous_pose, current_pose, *, threshold_px=3., seed=0,
                    max_half_angle_deg: float = 87.0, use_essential_ransac: bool = True):
    """Calibrated epipolar/rotation gate plus deterministic essential RANSAC.

    A dominant moving object can fit its own essential matrix; agreement with
    the metric pose seed is required as well. This is not semantic segmentation.
    """
    first, second = model.unproject(previous), model.unproject(current)
    valid = np.isfinite(first).all(axis=1) & np.isfinite(second).all(axis=1)
    min_z = float(np.cos(np.deg2rad(max_half_angle_deg)))
    valid &= (first[:, 2] > min_z) & (second[:, 2] > min_z)
    relative = np.linalg.inv(current_pose) @ previous_pose
    rotated = first @ relative[:3, :3].T
    distance = np.linalg.norm(relative[:3, 3])
    tolerance = threshold_px / min(model.fx, model.fy)
    if distance < 1e-5:
        rotated /= np.maximum(np.linalg.norm(rotated, axis=1, keepdims=True), 1e-12)
        valid &= np.linalg.norm(np.cross(rotated, second), axis=1) <= tolerance
        return valid
    normal = np.cross(np.broadcast_to(relative[:3, 3], rotated.shape), rotated)
    denominator = np.linalg.norm(normal, axis=1)
    valid &= np.abs(np.sum(normal * second, axis=1)) <= tolerance * np.maximum(denominator, 1e-12)
    candidates = np.flatnonzero(valid)
    if use_essential_ransac and len(candidates) >= 8:
        a, b = first[candidates], second[candidates]
        norm_a, norm_b = a[:, :2] / a[:, 2:], b[:, :2] / b[:, 2:]
        with _ESSENTIAL_RNG_LOCK:
            cv2.setRNGSeed(int(seed) % 2147483647)
            _, mask = cv2.findEssentialMat(norm_a, norm_b,
                focal=1., pp=(0., 0.), method=cv2.USAC_DEFAULT, prob=.999, threshold=tolerance)
        if mask is not None:
            valid[candidates] &= mask.ravel().astype(bool)
    return valid


def describe(gray, points, *, orb=None):
    """ORB descriptors at existing LK corners; IDs preserve compute() filtering."""
    points = np.asarray(points)
    keypoints = [cv2.KeyPoint(float(point[0]), float(point[1]), 31., class_id=i)
                 for i, point in enumerate(points)]
    returned, descriptors = (cv2.ORB_create() if orb is None else orb).compute(gray, keypoints)
    if descriptors is None:
        return {}
    return {point.class_id: descriptor.copy() for point, descriptor in zip(returned, descriptors)}


def match_revisits(points, descriptors, bank, camera_pose, model, time_s, *, maximum_gap_s,
                   ratio=.75, maximum_reprojection_px=4., matcher=None):
    """Unique descriptor matches independently checked by metric reprojection."""
    available = [(key, track) for key, track in bank.items()
                 if 0 < time_s - track['last_time_s'] <= maximum_gap_s]
    if len(available) < 2 or not descriptors:
        return {}
    rows = list(descriptors)
    query = np.asarray([descriptors[row] for row in rows], dtype=np.uint8)
    target = np.asarray([track['descriptor'] for _, track in available], dtype=np.uint8)
    matches = (cv2.BFMatcher(cv2.NORM_HAMMING) if matcher is None else matcher).knnMatch(query, target, k=2)
    inverse = np.linalg.inv(camera_pose)
    result, used = {}, set()
    for pair in sorted(matches, key=lambda pair: pair[0].distance if len(pair) else 256):
        if len(pair) < 2 or pair[0].distance >= ratio * pair[1].distance:
            continue
        best = pair[0]
        row, (key, track) = rows[best.queryIdx], available[best.trainIdx]
        point = inverse[:3, :3] @ track['initial_point_m'] + inverse[:3, 3]
        if (key in used or point[2] <= 0 or not np.isfinite(point).all()
                or np.linalg.norm(model.project(point[None])[0] - points[row]) > maximum_reprojection_px):
            continue
        result[row] = key
        used.add(key)
    return result
