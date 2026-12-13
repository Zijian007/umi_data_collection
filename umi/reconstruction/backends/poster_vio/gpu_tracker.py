"""Chunked GPU DIS optical-flow feature tracker for Poster VIO.

Maintains strict input/output contract equivalence with ``track._FeatureTracker`` while
computing dense forward/backward DIS optical flow, corner seeding, and descriptor
revisit matching in batches on CUDA.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import itertools
from typing import Any
import cv2
import numpy as np

from umi.core.frame import CROP, LENS_HALF, crop_xywh
from umi.reconstruction.backends.poster_vio import gpu_dis
from umi.reconstruction.backends.poster_vio.constants import (
    CUDA_FB_THRESHOLD_PX,
    CUDA_FLOW_SCALE,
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
from umi.reconstruction.backends.poster_vio.track import (
    _ActiveTrack,
    _count_valid_grid_cells,
    _valid_fisheye_disc_mask,
    bearing_inliers,
    describe,
    select_spatial_grid_corners,
    subsample_observations,
)

_BATCH_PAIRS = 20
_DEVICE_COUNTER = itertools.count()
_SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03)
_LK_POLISH_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.02)


def _select_cuda_device(hint_index: int | None = None):
    import torch

    count = max(1, int(torch.cuda.device_count()))
    idx = (0 if hint_index is None else int(hint_index)) % count
    return torch.device(f'cuda:{idx}')


def _match_revisits_gpu(
    points: np.ndarray,
    descriptors: dict[int, np.ndarray],
    bank: dict[int, dict],
    camera_pose: np.ndarray,
    model: object,
    time_s: float,
    device,
    *,
    maximum_gap_s: float,
    ratio: float = 0.75,
    maximum_reprojection_px: float = 4.0,
) -> dict[int, int]:
    """GPU Hamming top-2 descriptor matching verified by metric KB4 reprojection."""
    available = [
        (key, track)
        for key, track in bank.items()
        if 0.0 < time_s - track['last_time_s'] <= maximum_gap_s
    ]
    if len(available) < 2 or not descriptors:
        return {}
    rows = list(descriptors)
    query = np.asarray([descriptors[row] for row in rows], dtype=np.uint8)
    target = np.asarray([track['descriptor'] for _, track in available], dtype=np.uint8)
    best_dist, best_idx, second_dist = gpu_dis.hamming_knn2_gpu(query, target, device)

    inverse = np.linalg.inv(camera_pose)
    order = np.argsort(best_dist, kind='stable')
    cand_q = []
    cand_t = []
    for q_idx in order.tolist():
        if float(best_dist[q_idx]) < float(ratio) * float(second_dist[q_idx]):
            cand_q.append(q_idx)
            cand_t.append(int(best_idx[q_idx]))
    if not cand_q:
        return {}

    pts_world = np.stack([available[t_idx][1]['initial_point_m'] for t_idx in cand_t], axis=0)
    pts_cam = pts_world @ inverse[:3, :3].T + inverse[:3, 3]
    valid_cam = np.isfinite(pts_cam).all(axis=1) & (pts_cam[:, 2] > 0.0)
    projected = np.full((len(cand_q), 2), np.nan, dtype=np.float64)
    if np.any(valid_cam):
        projected[valid_cam] = model.project(pts_cam[valid_cam])

    result: dict[int, int] = {}
    used: set[int] = set()
    for slot, (q_idx, t_idx) in enumerate(zip(cand_q, cand_t)):
        if not valid_cam[slot]:
            continue
        key = available[t_idx][0]
        if key in used:
            continue
        row = rows[q_idx]
        err = float(np.linalg.norm(projected[slot] - points[row]))
        if np.isfinite(err) and err <= maximum_reprojection_px:
            result[row] = key
            used.add(key)
    return result


class GpuFeatureTracker:
    """Chunked GPU DIS optical-flow tracker with wide candidate pool and strict bin admission."""

    def __init__(
        self,
        camera_input,
        *,
        max_features: int,
        maximum_tracks: int,
        minimum_track_length: int,
        maximum_track_length: int,
        parameters,
        maximum_observations_per_track: int | None = None,
        device_index: int | None = None,
    ):
        self.camera_input = camera_input
        self.parameters = parameters
        frames, times, nodes = map(
            np.asarray,
            (camera_input.source_frames, camera_input.video_times_s, camera_input.node_indices),
        )
        if (
            camera_input.camera not in LENS_HALF
            or frames.ndim != 1
            or times.ndim != 1
            or nodes.ndim != 1
            or len(frames) != len(times)
            or len(frames) != len(nodes)
            or not np.issubdtype(frames.dtype, np.integer)
            or np.any(frames < 0)
            or not np.issubdtype(nodes.dtype, np.integer)
            or np.any(nodes < 0)
            or np.any(nodes >= len(camera_input.seed_poses))
            or np.any(np.diff(frames) <= 0)
            or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
            or np.any(np.diff(nodes) <= 0)
        ):
            raise ValueError('poster_vio 自然特征相机、源帧、时间和节点必须有效且一一对应')
        if camera_input.camera == 'front' and camera_input.feature_mask is None:
            raise ValueError('poster_vio front 自然特征必须使用冻结遮手图')
        if camera_input.feature_mask is not None and (
            camera_input.feature_mask.shape != (CROP, CROP) or camera_input.feature_mask.dtype != np.uint8
        ):
            raise ValueError('poster_vio 自然特征遮手图必须匹配标定裁切和灰度格式')

        cx = round(float(camera_input.model.cx), 2)
        cy = round(float(camera_input.model.cy), 2)
        disc_mask = _valid_fisheye_disc_mask(cx, cy)
        self.mask = (
            disc_mask.copy()
            if camera_input.feature_mask is None
            else cv2.bitwise_and(camera_input.feature_mask, disc_mask)
        )
        self.frames, self.times, self.nodes = frames, times, nodes
        self.crop = crop_xywh(LENS_HALF[camera_input.camera])
        self.camera_from_imu_inverse = np.linalg.inv(camera_input.camera_from_imu)
        self.max_features = int(max_features)
        self.spatial_grid_size = int(getattr(parameters.frontend, 'spatial_grid_size', 0))
        self._valid_grid_cells = _count_valid_grid_cells(self.mask, self.spatial_grid_size)

        effective_min_len = (
            camera_input.minimum_track_length
            if camera_input.minimum_track_length is not None
            else minimum_track_length
        )
        if type(effective_min_len) is not int or not 2 <= effective_min_len <= maximum_track_length:
            raise ValueError('poster_vio 自然特征相机最短轨迹长度无效')
        if maximum_observations_per_track is not None and maximum_observations_per_track < effective_min_len:
            raise ValueError('poster_vio 自然特征观测上限不能少于相机最短轨迹长度')
        self.minimum_track_length = effective_min_len
        self.maximum_track_length = maximum_track_length
        self.maximum_observations_per_track = maximum_observations_per_track

        self.flow_scale = CUDA_FLOW_SCALE
        self.fb_threshold_px = CUDA_FB_THRESHOLD_PX
        self.device = _select_cuda_device(device_index)
        self._dis_fwd: Any = gpu_dis.BatchedDisFlowEngine(self.device, vr_iter=5)
        self._dis_bwd: Any = gpu_dis.BatchedDisFlowEngine(self.device, vr_iter=2)

        self.active: dict[int, _ActiveTrack] = {}
        self.retained: dict[int, list[dict]] = {}
        self.bank: dict[int, dict] = {}
        self.pending: list[dict] = []
        self.stats = dict(
            created_tracks=0,
            reassociations=0,
            reassociation_rollbacks=0,
            geometric_rejections=0,
            triangulation_batches=0,
        )
        self.next_id = 0
        self.bin_count = min(
            maximum_tracks,
            max(1, (len(frames) + maximum_track_length - 1) // maximum_track_length),
        )
        self.bin_quotas = [
            maximum_tracks // self.bin_count + int(i < maximum_tracks % self.bin_count)
            for i in range(self.bin_count)
        ]

        import torch

        self.selected_index = 0
        self._processed_index = 0
        self._has_submitted_any = False
        self._worker_prev_crop: np.ndarray | None = None
        self._pinned_u8: Any = torch.empty((_BATCH_PAIRS + 1, CROP, CROP), dtype=torch.uint8, pin_memory=True)
        self._base_mask_gpu: Any = torch.as_tensor(self.mask > 0, device=self.device)
        self._pinned_mask_u8: Any = torch.empty((CROP, CROP), dtype=torch.uint8, pin_memory=True)
        self._pinned_mask_np: np.ndarray | None = self._pinned_mask_u8.numpy()
        self._buffer: list[tuple[int, np.ndarray, int, float]] = []
        self._orb = cv2.ORB_create() if parameters.revisit.enabled else None
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._pending_batch: Future[None] | None = None

    @property
    def is_done(self) -> bool:
        return self.selected_index == len(self.frames)

    def consume(self, source_index: int, gray: np.ndarray, timestamp: float | None) -> None:
        if self.is_done or source_index != self.frames[self.selected_index]:
            return
        frame_time = float(self.times[self.selected_index])
        if timestamp is None or not np.isclose(timestamp, frame_time, rtol=0, atol=1e-7):
            raise ValueError(f'poster_vio {self.camera_input.camera} 原片时间戳与冻结观测不一致')
        x, y, width, height = self.crop
        current = np.ascontiguousarray(gray[y : y + height, x : x + width])
        node = int(self.nodes[self.selected_index])
        self._buffer.append((int(source_index), current, node, frame_time))
        self.selected_index += 1
        target_len = _BATCH_PAIRS if self._has_submitted_any else (_BATCH_PAIRS + 1)
        if len(self._buffer) >= target_len:
            self._submit_buffer()

    def _frame_mask(self, source_index: int) -> np.ndarray:
        polygons = self.camera_input.excluded_polygons.get(int(source_index), ())
        if not polygons:
            return self.mask
        mask = self.mask.copy()
        for polygon in polygons:
            cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 0)
        return mask

    def _camera_pose(self, node: int) -> np.ndarray:
        return self.camera_input.seed_poses[node] @ self.camera_from_imu_inverse

    def _submit_buffer(self) -> None:
        if not self._buffer:
            return
        if self._pending_batch is not None:
            self._pending_batch.result()
            self._pending_batch = None
        batch = self._buffer
        self._buffer = []
        self._has_submitted_any = True
        self._pending_batch = self._worker.submit(self._drain_batch, batch)

    def _drain_batch(self, batch: list[tuple[int, np.ndarray, int, float]]) -> None:
        if not batch:
            return
        import torch
        import torch.nn.functional as F

        with torch.cuda.device(self.device), torch.no_grad():
            first_is_new = self._worker_prev_crop is None
            total_frames = len(batch) + (0 if first_is_new else 1)
            if total_frames <= self._pinned_u8.shape[0]:
                pinned_slice = self._pinned_u8[:total_frames]
                pinned_np = pinned_slice.numpy()
                slot = 0
                if not first_is_new:
                    np.copyto(pinned_np[0], self._worker_prev_crop)
                    slot = 1
                for item in batch:
                    np.copyto(pinned_np[slot], item[1])
                    slot += 1
                seq_u8 = pinned_slice.to(self.device, non_blocking=True)
            else:
                crops = [item[1] for item in batch]
                seq_np = np.stack(crops if first_is_new else [self._worker_prev_crop, *crops], axis=0)
                seq_u8 = torch.as_tensor(seq_np, dtype=torch.uint8, device=self.device)

            if abs(self.flow_scale - 1.0) > 1e-6:
                scaled_h = max(32, int(round(CROP * self.flow_scale)))
                if scaled_h * 2 == CROP:
                    scaled_seq = (
                        seq_u8.view(total_frames, scaled_h, 2, scaled_h, 2)
                        .sum(dim=(2, 4), dtype=torch.float32)
                        .mul_(0.25)
                        .unsqueeze(1)
                    )
                else:
                    scaled_seq = F.interpolate(
                        seq_u8.float().unsqueeze(1), size=(scaled_h, scaled_h), mode='area'
                    )
                eff_scale = float(scaled_h) / float(CROP)
            else:
                scaled_seq = seq_u8.float().unsqueeze(1)
                eff_scale = 1.0

            n_pairs = total_frames - 1
            if n_pairs > 0:
                i0 = scaled_seq[:-1]
                i1 = scaled_seq[1:]
                flows_fwd = self._dis_fwd.calc(i0, i1)
                flows_bwd = self._dis_bwd.calc(i1, i0)
            else:
                flows_fwd = flows_bwd = None

            pair_cursor = 0
            for idx_in_buf, (source_index, current, node, frame_time) in enumerate(batch):
                frame_slot = idx_in_buf if first_is_new else idx_in_buf + 1
                mask = self._frame_mask(source_index)
                if self._worker_prev_crop is not None and flows_fwd is not None:
                    if self.active:
                        self._follow_tracks_step(
                            self._worker_prev_crop,
                            current,
                            flows_fwd[pair_cursor],
                            flows_bwd[pair_cursor],
                            eff_scale,
                            mask,
                            node,
                            source_index,
                        )
                    pair_cursor += 1

                if len(self.active) < max(1, self.max_features // 2):
                    self.flush()
                    full_frame_t = seq_u8[frame_slot].float()
                    self._detect_tracks_gpu(current, full_frame_t, mask, node, frame_time)
                if len(self.pending) >= 64:
                    self.flush()
                self._worker_prev_crop = current
                self._processed_index += 1

    def _follow_tracks_step(
        self,
        prev_gray: np.ndarray,
        current: np.ndarray,
        flow_fwd_hw2,
        flow_bwd_hw2,
        eff_scale: float,
        mask: np.ndarray,
        node: int,
        source_index: int,
    ) -> None:
        points = np.asarray([track.point for track in self.active.values()], dtype=np.float32)
        predicted, keep = gpu_dis.propagate_points_gpu(
            flow_fwd_hw2,
            flow_bwd_hw2,
            points,
            flow_scale=eff_scale,
            full_size=CROP,
            fb_threshold_px=self.fb_threshold_px,
        )

        # Single-level full-resolution 1920x1920 LK patch polish (maxLevel=0, zero pyramid cost)
        surv = np.flatnonzero(keep)
        if len(surv):
            init_pts = predicted[surv].copy()
            polished, lk_status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray,
                current,
                points[surv],
                init_pts,
                winSize=(15, 15),
                maxLevel=0,
                criteria=_LK_POLISH_CRITERIA,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            if polished is not None and lk_status is not None:
                delta = np.linalg.norm(polished - predicted[surv], axis=1)
                accept_polish = (
                    lk_status.ravel().astype(bool)
                    & np.isfinite(polished).all(axis=1)
                    & (delta <= 2.0)
                    & (polished >= 1.0).all(axis=1)
                    & (polished < float(CROP - 1)).all(axis=1)
                )
                predicted[surv[accept_polish]] = polished[accept_polish]

        candidates = np.flatnonzero(keep)
        if len(candidates):
            prev_node = int(self.nodes[self._processed_index - 1])
            consistent = bearing_inliers(
                points[candidates],
                predicted[candidates],
                self.camera_input.model,
                self._camera_pose(prev_node),
                self._camera_pose(node),
                threshold_px=GEOMETRIC_THRESHOLD_PX,
                seed=int(source_index) * 2 + int(self.camera_input.camera == 'front'),
                max_half_angle_deg=FEATURE_MAX_HALF_ANGLE_DEG,
                use_essential_ransac=not self.camera_input.should_purify_front,
            )
            self.stats['geometric_rejections'] += int(np.count_nonzero(~consistent))
            keep[candidates] &= consistent

        following: dict[int, _ActiveTrack] = {}
        for (track_id, track), point, good in zip(self.active.items(), predicted, keep):
            if good and mask[int(round(float(point[1]))), int(round(float(point[0])))]:
                track.observe(node, point, self.maximum_track_length)
                track.age += 1
                if track.age < self.maximum_track_length:
                    following[track_id] = track
        for track_id in self.active.keys() - following.keys():
            self._retire(track_id)
        self.active = following

    def _detect_tracks_gpu(
        self,
        current: np.ndarray,
        full_frame_t,
        mask: np.ndarray,
        node: int,
        frame_time: float,
    ) -> None:
        if mask is self.mask and not self.active:
            active_mask = mask
            mask_gpu = self._base_mask_gpu
        else:
            assert self._pinned_mask_np is not None
            np.copyto(self._pinned_mask_np, mask)
            for track in self.active.values():
                cv2.circle(self._pinned_mask_np, tuple(np.round(track.point).astype(int)), 12, 0, -1)
            active_mask = self._pinned_mask_np
            mask_gpu = self._pinned_mask_u8.to(self.device, non_blocking=True) > 0

        budget = self.max_features - len(self.active)
        if budget <= 0:
            return
        candidate_limit = max(budget * 4, self.max_features * 4) if self.spatial_grid_size > 0 else budget
        points = gpu_dis.detect_shi_tomasi_gpu(
            full_frame_t,
            mask_gpu=mask_gpu,
            max_corners=candidate_limit,
            quality_level=0.01,
            min_distance=10,
            block_size=7,
        )
        if len(points) == 0:
            return
        if self.spatial_grid_size > 0:
            active_pts = (
                np.asarray([track.point for track in self.active.values()], dtype=np.float32)
                if self.active
                else np.empty((0, 2), dtype=np.float32)
            )
            points = select_spatial_grid_corners(
                points,
                active_pts,
                need=budget,
                max_features=self.max_features,
                grid_size=self.spatial_grid_size,
                active_cell_count=self._valid_grid_cells,
            )

        # Subpixel corner polish bounded near integer peak
        sub = points.reshape(-1, 1, 2).copy()
        cv2.cornerSubPix(current, sub, (5, 5), (-1, -1), _SUBPIX_CRITERIA)
        sub_2d = sub.reshape(-1, 2)
        valid_sub = (
            np.isfinite(sub_2d).all(axis=1)
            & (np.linalg.norm(sub_2d - points, axis=1) <= 1.5)
            & (sub_2d >= 1.0).all(axis=1)
            & (sub_2d < float(CROP - 1)).all(axis=1)
        )
        points = np.where(valid_sub[:, None], sub_2d, points)

        descriptors: dict[int, np.ndarray] = {}
        matches: dict[int, int] = {}
        if self._orb is not None:
            descriptors = describe(current, points, orb=self._orb)
            revisit = self.parameters.revisit
            gap = revisit.maximum_gap_s
            self.bank = {
                key: track for key, track in self.bank.items() if frame_time - track['last_time_s'] <= gap
            }
            matches = _match_revisits_gpu(
                points,
                descriptors,
                self.bank,
                self._camera_pose(node),
                self.camera_input.model,
                frame_time,
                self.device,
                maximum_gap_s=gap,
                ratio=REVISIT_MATCH_RATIO,
                maximum_reprojection_px=REVISIT_MAXIMUM_REPROJECTION_PX,
            )

        for row, point in enumerate(points):
            px_ok = bool(active_mask[int(round(float(point[1]))), int(round(float(point[0])))])
            if not px_ok:
                continue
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

    def _retire(self, track_id: int) -> None:
        track = self.active.pop(track_id)
        if len(track.history) < self.minimum_track_length:
            return
        nodes, pixels = zip(*track.history)
        nodes, pixels = subsample_observations(nodes, pixels, self.maximum_observations_per_track)
        self.pending.append(
            dict(
                track_id=track_id,
                node_indices=nodes,
                pixels=pixels,
                camera=self.camera_input.camera,
                descriptor=track.descriptor,
                revisit_count=track.revisit_count,
            )
        )

    def flush(self) -> None:
        if not self.pending:
            return
        candidates, training = [], []
        stride = self.parameters.holdout.natural_stride
        for track in self.pending:
            held = (
                (track['node_indices'] % stride == stride - 1)
                if stride
                else np.zeros(len(track['pixels']), dtype=bool)
            )
            if np.count_nonzero(~held) < self.minimum_track_length:
                if track.get('revisit_count', 0) > 0:
                    self.stats['reassociation_rollbacks'] += 1
                continue
            track['holdout_mask'] = held
            candidates.append(track)
            training.append(dict(node_indices=track['node_indices'][~held], pixels=track['pixels'][~held]))

        points = triangulate_batch(
            training,
            self.camera_input.seed_poses,
            self.camera_input.camera_from_imu,
            self.camera_input.model,
            minimum_parallax_deg=MINIMUM_PARALLAX_DEG,
            minimum_depth_m=MINIMUM_LANDMARK_DEPTH_M,
            maximum_depth_m=MAXIMUM_LANDMARK_DEPTH_M,
            should_purify_front=bool(self.camera_input.should_purify_front),
        )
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
            del bucket[self.bin_quotas[bin_index] :]
            if track['descriptor'] is not None and self.parameters.revisit.enabled:
                self.bank[track['track_id']] = track
        self.pending.clear()
        while len(self.bank) > REVISIT_MAXIMUM_BANK:
            self.bank.pop(next(iter(self.bank)))

    def close(self) -> None:
        if self._pending_batch is not None:
            self._pending_batch.cancel()
        self._worker.shutdown(wait=True)
        self._pending_batch = None
        self._pinned_u8 = None
        self._base_mask_gpu = None
        self._pinned_mask_np = None
        self._pinned_mask_u8 = None
        self._dis_fwd = None
        self._dis_bwd = None

    def finish(self) -> tuple[dict, ...]:
        try:
            if not self.is_done:
                raise ValueError(f'poster_vio 原片截断或缺少 {self.camera_input.camera} 自然特征源帧')
            if self._buffer:
                self._submit_buffer()
            if self._pending_batch is not None:
                self._pending_batch.result()
                self._pending_batch = None
            for track_id in list(self.active):
                self._retire(track_id)
            self.flush()
            return tuple(
                {key: value for key, value in track.items() if key not in ('descriptor', 'last_time_s')}
                for index in sorted(self.retained)
                for track in self.retained[index]
            )
        finally:
            self.close()
