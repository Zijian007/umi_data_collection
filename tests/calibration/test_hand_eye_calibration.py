"""Regression tests for hand-eye calibration observability and rank-deficiency gating."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.hand_eye_calibration import calibrate_hand_eye as he


def _synth_hand_eye_observations(
    rotations: list[np.ndarray],
    translations: list[np.ndarray],
    *,
    T_fc_true: np.ndarray,
    T_wb_true: np.ndarray,
    camera: he.Kb4Camera,
) -> list[he.PoseObservation]:
    xs, ys = np.meshgrid(np.linspace(-0.12, 0.12, 6), np.linspace(-0.08, 0.08, 4))
    pts_3d = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size, dtype=np.float64)])
    observations: list[he.PoseObservation] = []
    for idx, (R_bf, t_bf) in enumerate(zip(rotations, translations, strict=True), start=1):
        T_bf = he.make_transform(R_bf, t_bf)
        T_cb = he.invert_transform(T_bf @ T_fc_true) @ T_wb_true
        pts_cam = (T_cb[:3, :3] @ pts_3d.T).T + T_cb[:3, 3]
        assert np.all(pts_cam[:, 2] > 0.05), 'synthetic board points must sit in front of camera'
        uv = camera.project(pts_cam)
        observations.append(
            he.PoseObservation(
                pose_id=idx,
                T_base_flange=T_bf,
                T_camera_board_pnp=T_cb,
                obj_points=pts_3d,
                obs_pixels=uv,
                pnp_rmse_px=0.0,
                n_tags=6,
                window_jitter_px=0.0,
                time_residual_s=0.0,
            )
        )
    return observations


class HandEyeObservabilityTests(unittest.TestCase):
    def setUp(self):
        self.camera = he.Kb4Camera(
            fx=520.0, fy=520.0, cx=960.0, cy=960.0,
            k1=0.01, k2=-0.002, k3=0.0, k4=0.0, width=1920, height=1920,
        )
        R_fc = Rotation.from_euler('xyz', [5.0, -4.0, 175.0], degrees=True).as_matrix()
        self.T_fc_true = he.make_transform(R_fc, np.array([0.015, -0.045, 0.080]))
        R_wb = Rotation.from_euler('xyz', [180.0, 0.0, 10.0], degrees=True).as_matrix()
        self.T_wb_true = he.make_transform(R_wb, np.array([0.35, -0.10, 0.65]))

    def test_single_axis_z_rotation_with_3d_translations_is_rejected_for_8_and_16_poses(self):
        for n_poses in (8, 16):
            with self.subTest(n_poses=n_poses):
                angles = np.linspace(-70.0, 70.0, n_poses)
                rotations = [Rotation.from_euler('z', a, degrees=True).as_matrix() for a in angles]
                translations = [
                    np.array([
                        0.32 + 0.06 * np.cos(0.4 * i),
                        -0.12 + 0.06 * np.sin(0.5 * i),
                        0.25 + 0.04 * np.sin(0.3 * i),
                    ])
                    for i in range(n_poses)
                ]
                obs = _synth_hand_eye_observations(
                    rotations, translations,
                    T_fc_true=self.T_fc_true, T_wb_true=self.T_wb_true, camera=self.camera,
                )
                solved = he.solve_hand_eye(obs, self.camera)
                verdict, notes = he.evaluate_verdict(solved)
                self.assertEqual(verdict, 'FAIL')
                self.assertEqual(solved['observability']['status'], 'FAIL')
                self.assertLess(solved['observability']['rotation_rank'], 3)
                self.assertLess(solved['observability']['jacobian_rank'], 12)
                self.assertTrue(any('秩亏' in n or '不可观' in n for n in notes))
                if n_poses >= 10:
                    cv_obs = solved['cross_validation']['observability']
                    self.assertEqual(cv_obs['status'], 'FAIL')
                    self.assertLess(cv_obs['rotation_rank'], 3)
                    self.assertLess(cv_obs['jacobian_rank'], 12)

    def test_near_degenerate_tiny_orthogonal_tilt_triggers_warning_or_fail(self):
        n_poses = 12
        rng = np.random.default_rng(7)
        rotations = [
            Rotation.from_euler('zyx', [a, 0.7 * np.sin(0.9 * i), 0.6 * np.cos(0.7 * i)], degrees=True).as_matrix()
            for i, a in enumerate(np.linspace(-60.0, 60.0, n_poses))
        ]
        translations = [
            np.array([0.30, -0.10, 0.25]) + rng.uniform(-0.04, 0.04, size=3)
            for _ in range(n_poses)
        ]
        obs = _synth_hand_eye_observations(
            rotations, translations,
            T_fc_true=self.T_fc_true, T_wb_true=self.T_wb_true, camera=self.camera,
        )
        solved = he.solve_hand_eye(obs, self.camera)
        verdict, notes = he.evaluate_verdict(solved)
        self.assertIn(verdict, ('WARN', 'FAIL'))
        self.assertIn(solved['observability']['status'], ('WARN', 'FAIL'))
        self.assertTrue(any('退化' in n or '秩亏' in n for n in notes))

    def test_multi_axis_3d_rotations_pass_observability_and_recover_translation(self):
        n_poses = 14
        rotations = [
            Rotation.from_euler(
                'zyx',
                [
                    -45.0 + 90.0 * i / (n_poses - 1),
                    24.0 * np.sin(1.1 * i),
                    22.0 * np.cos(0.85 * i),
                ],
                degrees=True,
            ).as_matrix()
            for i in range(n_poses)
        ]
        translations = [
            np.array([
                0.32 + 0.05 * np.sin(0.6 * i),
                -0.10 + 0.05 * np.cos(0.5 * i),
                0.24 + 0.03 * np.sin(0.9 * i),
            ])
            for i in range(n_poses)
        ]
        obs = _synth_hand_eye_observations(
            rotations, translations,
            T_fc_true=self.T_fc_true, T_wb_true=self.T_wb_true, camera=self.camera,
        )
        solved = he.solve_hand_eye(obs, self.camera)
        verdict, _ = he.evaluate_verdict(solved)
        self.assertEqual(verdict, 'PASS')
        self.assertEqual(solved['observability']['status'], 'PASS')
        self.assertEqual(solved['observability']['rotation_rank'], 3)
        self.assertEqual(solved['observability']['jacobian_rank'], 12)
        self.assertEqual(solved['cross_validation']['observability']['status'], 'PASS')
        np.testing.assert_allclose(solved['T_flange_camera'][:3, 3], self.T_fc_true[:3, 3], atol=5e-4)
