"""Poster VIO GPU DIS 光流前端、回退路由与复用身份测试。"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from umi.config.reconstruction import load_reconstruction
from umi.core.frame import CROP, SRC_H, SRC_W
from umi.devices.x3.factory_geometry import Kb4Model
from umi.perception.video import hwaccel
from umi.reconstruction.backends.poster_vio.track import FeatureCameraInput, track_frames
from umi.scene.episode import reuse


class PosterVioGpuRoutingTests(unittest.TestCase):
    def tearDown(self):
        hwaccel.clear_caches()

    def test_flow_backend_auto_and_reuse_identity(self):
        params = load_reconstruction()
        scene = SimpleNamespace(parameters=params, poster_vio_base_tag_enabled=True)

        with patch.object(hwaccel, 'torch_cuda_available', return_value=False):
            self.assertEqual(hwaccel.resolve_flow_backend('auto', hwaccel='auto'), 'lk_cpu')
            self.assertFalse(hwaccel.can_upgrade_flow_backend('auto', hwaccel='auto'))
            self.assertEqual(hwaccel.resolve_flow_backend('lk_cpu', hwaccel='cuda'), 'lk_cpu')
            with self.assertRaisesRegex(RuntimeError, 'dis_cuda'):
                hwaccel.resolve_flow_backend('dis_cuda', hwaccel='auto')
            cpu_identity = reuse._backend_inputs('poster_vio', scene, {})
            self.assertEqual(cpu_identity['parameters']['vio']['frontend']['flow_backend'], 'lk_cpu')
            self.assertNotIn('cuda_maximum_features', cpu_identity['parameters']['vio']['frontend'])

        with patch.object(hwaccel, 'torch_cuda_available', return_value=True):
            self.assertEqual(hwaccel.resolve_flow_backend('auto', hwaccel='auto'), 'lk_cpu')
            self.assertTrue(hwaccel.can_upgrade_flow_backend('auto', hwaccel='auto'))
            self.assertFalse(hwaccel.can_upgrade_flow_backend('auto', hwaccel='cpu'))
            self.assertFalse(hwaccel.can_upgrade_flow_backend('lk_cpu', hwaccel='auto'))
            self.assertEqual(hwaccel.resolve_flow_backend('dis_cuda', hwaccel='auto'), 'dis_cuda')
            gpu_identity = reuse._backend_inputs('poster_vio', scene, {})
            self.assertEqual(
                gpu_identity['parameters']['vio']['frontend']['flow_backend'],
                'lk_cpu+dis_cuda_fallback',
            )
            self.assertEqual(gpu_identity['parameters']['vio']['frontend']['cuda_maximum_features'], 1200)
            self.assertNotEqual(cpu_identity, gpu_identity)

    @unittest.skipUnless(hwaccel.torch_cuda_available(), '需要 PyTorch CUDA 环境（如 .deps/env）')
    def test_gpu_hamming_knn2_matches_opencv_bfmatcher(self):
        import torch
        from umi.reconstruction.backends.poster_vio import gpu_dis

        device = torch.device('cuda:0')
        rng = np.random.default_rng(7)
        query = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
        target = rng.integers(0, 256, size=(96, 32), dtype=np.uint8)
        target[10] = query[3]
        best_d, best_i, second_d = gpu_dis.hamming_knn2_gpu(query, target, device)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(query, target, k=2)
        for q_row, pair in enumerate(bf):
            self.assertEqual(int(best_d[q_row]), int(pair[0].distance))
            self.assertEqual(int(second_d[q_row]), int(pair[1].distance))
        self.assertEqual(int(best_i[3]), 10)
        self.assertEqual(int(best_d[3]), 0)

    @unittest.skipUnless(hwaccel.torch_cuda_available(), '需要 PyTorch CUDA 环境（如 .deps/env）')
    def test_gpu_dis_subpixel_translation_and_mask_equivalence(self):
        import torch
        from umi.reconstruction.backends.poster_vio import gpu_dis

        device = torch.device('cuda:0')
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        tex = (
            127.5
            + 60.0 * np.sin(xx * 0.17) * np.cos(yy * 0.13)
            + 40.0 * np.cos((xx + yy) * 0.09)
        ).clip(0, 255)
        shift_x, shift_y = 3.25, -2.5
        mat = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
        shifted = cv2.warpAffine(tex, mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        engine = gpu_dis.BatchedDisFlowEngine(device, vr_iter=10)
        i0 = torch.as_tensor(tex[None, None], dtype=torch.float32, device=device)
        i1 = torch.as_tensor(shifted[None, None], dtype=torch.float32, device=device)
        flow = engine.calc(i0, i1)[0, 32:-32, 32:-32].cpu().numpy()
        self.assertLess(abs(float(np.median(flow[..., 0])) - shift_x), 0.2)
        self.assertLess(abs(float(np.median(flow[..., 1])) - shift_y), 0.2)

        mask_u8 = np.full((256, 256), 255, dtype=np.uint8)
        mask_u8[:32, :] = 0
        tex_gpu = torch.as_tensor(tex, dtype=torch.float32, device=device)
        pts_u8 = gpu_dis.detect_shi_tomasi_gpu(tex_gpu, mask_u8, max_corners=60, min_distance=10)
        pts_gpu_mask = gpu_dis.detect_shi_tomasi_gpu(
            tex_gpu, mask_gpu=torch.as_tensor(mask_u8 > 0, device=device), max_corners=60, min_distance=10
        )
        np.testing.assert_array_equal(pts_u8, pts_gpu_mask)

    def test_greedy_radius_suppress_2d_matches_reference(self):
        from umi.reconstruction.backends.poster_vio import gpu_dis

        rng = np.random.default_rng(7)
        xs_cand = rng.integers(0, CROP, size=2400).astype(np.float32)
        ys_cand = rng.integers(0, CROP, size=2400).astype(np.float32)
        grid_pts = gpu_dis._greedy_radius_suppress_2d(
            xs_cand, ys_cand, CROP, CROP, max_corners=400, min_distance=10
        )
        kept_ref = []
        for xv, yv in zip(xs_cand.tolist(), ys_cand.tolist()):
            if not any((xv - kx) ** 2 + (yv - ky) ** 2 < 100.0 for kx, ky in kept_ref):
                kept_ref.append((xv, yv))
                if len(kept_ref) >= 400:
                    break
        np.testing.assert_array_equal(grid_pts, np.asarray(kept_ref, dtype=np.float32))

    @unittest.skipUnless(hwaccel.torch_cuda_available(), '需要 PyTorch CUDA 环境（如 .deps/env）')
    def test_gpu_feature_tracker_triangulates_tracks_end_to_end(self):
        import torch

        model = Kb4Model(fx=520.0, fy=520.0, cx=960.0, cy=960.0, k1=0.0, k2=0.0, k3=0.0, k4=0.0)
        n_frames = 12
        poses = np.repeat(np.eye(4)[None], n_frames, axis=0)
        poses[:, 0, 3] = np.linspace(0.0, 0.24, n_frames)

        pts_3d = [
            [gx, gy, 1.8 + 0.15 * np.sin(gx * 3.0)]
            for gx in np.linspace(-0.7, 0.7, 9)
            for gy in np.linspace(-0.7, 0.7, 9)
        ]
        pts_3d_arr = np.asarray(pts_3d, dtype=np.float64)

        full_frames = []
        for k in range(n_frames):
            half = np.full((CROP, CROP), 24, dtype=np.uint8)
            cam_pts = (pts_3d_arr - poses[k, :3, 3]) @ poses[k, :3, :3]
            uv = model.project(cam_pts)
            for idx_pt, (u, v) in enumerate(uv):
                iu, iv = int(round(u)), int(round(v))
                if 20 <= iu < CROP - 20 and 20 <= iv < CROP - 20:
                    cv2.rectangle(half, (iu - 5, iv - 5), (iu + 5, iv + 5), 220, -1)
                    cv2.rectangle(half, (iu - 2, iv - 2), (iu + 2, iv + 2), 60 + (idx_pt % 80), -1)
            half = cv2.GaussianBlur(half, (3, 3), 0.7)
            canvas = np.zeros((SRC_H, SRC_W), dtype=np.uint8)
            canvas[:, :CROP] = half  # rear lens = left half
            full_frames.append(canvas)

        cam_input = FeatureCameraInput(
            camera='rear',
            source_frames=np.arange(n_frames, dtype=int),
            video_times_s=np.arange(n_frames, dtype=float) * 0.1,
            node_indices=np.arange(n_frames, dtype=int),
            seed_poses=poses,
            camera_from_imu=np.eye(4),
            model=model,
        )

        @contextmanager
        def fake_reader(selected):
            def gen():
                for idx in sorted(selected):
                    yield idx, full_frames[idx], float(idx) * 0.1
            yield gen()

        base_vio = load_reconstruction().poster_vio
        vio_opts = replace(
            base_vio,
            frontend=replace(base_vio.frontend, flow_backend='dis_cuda', cuda_maximum_features=300, maximum_tracks=40),
        )
        diag = {}
        with patch.dict(os.environ, {'UMI_VIDEO_HWACCEL': 'auto'}):
            out = track_frames(
                (cam_input,),
                fake_reader,
                parameters=vio_opts,
                max_features=300,
                maximum_tracks=40,
                minimum_track_length=4,
                maximum_track_length=20,
                maximum_observations_per_track=8,
                diagnostics=diag,
                device_index=1 if torch.cuda.device_count() > 1 else 0,
            )
        tracks = out['rear']
        self.assertEqual(diag['rear']['flow_backend'], 'dis_cuda')
        self.assertGreaterEqual(len(tracks), 15)
        self.assertLessEqual(len(tracks), 40)
        for tr in tracks:
            self.assertTrue(np.isfinite(tr['initial_point_m']).all())
            self.assertGreater(tr['initial_point_m'][2], 1.0)
            self.assertEqual(len(tr['holdout_mask']), len(tr['pixels']))

    def test_optimize_graph_rejects_nonfinite_initial_error(self):
        import gtsam
        from umi.reconstruction.backends.poster_vio.constraints.graph import optimize_graph
        from umi.reconstruction.backends.poster_vio.models import PosterSolveQualityError

        g = gtsam.NonlinearFactorGraph()
        k = gtsam.symbol('p', 0)
        g.add(gtsam.PriorFactorPoint3(k, np.array([0.0, 0.0, 0.0]), gtsam.noiseModel.Isotropic.Sigma(3, 1.0)))
        vals = gtsam.Values()
        vals.insert(k, np.array([np.nan, 0.0, 0.0]))
        with self.assertRaisesRegex(PosterSolveQualityError, '非有限'):
            optimize_graph(g, vals, gtsam.LevenbergMarquardtParams(), None)

    def test_track_frames_restores_opencv_threads(self):
        prev_threads = cv2.getNumThreads()
        try:
            cv2.setNumThreads(32)
            model = Kb4Model(fx=520.0, fy=520.0, cx=960.0, cy=960.0, k1=0.0, k2=0.0, k3=0.0, k4=0.0)
            cam_input = FeatureCameraInput(
                camera='rear',
                source_frames=np.array([0, 1], dtype=int),
                video_times_s=np.array([0.0, 0.1], dtype=float),
                node_indices=np.array([0, 1], dtype=int),
                seed_poses=np.repeat(np.eye(4)[None], 2, axis=0),
                camera_from_imu=np.eye(4),
                model=model,
            )

            observed_threads = []

            @contextmanager
            def fake_reader(selected):
                def gen():
                    observed_threads.append(cv2.getNumThreads())
                    for idx in sorted(selected):
                        yield idx, np.zeros((SRC_H, SRC_W), dtype=np.uint8), float(idx) * 0.1
                yield gen()

            base_vio = load_reconstruction().poster_vio
            vio_opts = replace(base_vio, frontend=replace(base_vio.frontend, flow_backend='lk_cpu'))
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop('UMI_OPENCV_THREADS', None)
                track_frames((cam_input,), fake_reader, parameters=vio_opts)
            self.assertEqual(observed_threads, [4])
            self.assertEqual(cv2.getNumThreads(), 32)
        finally:
            cv2.setNumThreads(prev_threads)
