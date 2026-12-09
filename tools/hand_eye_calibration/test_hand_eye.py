"""独立手眼标定工具的合成数据端到端单元测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import calibrate_hand_eye as he


def _sample_camera() -> he.Kb4Camera:
    return he.Kb4Camera(
        fx=504.18,
        fy=504.75,
        cx=966.96,
        cy=963.94,
        k1=0.0958,
        k2=-0.0370,
        k3=0.0160,
        k4=-0.0043,
        width=1920,
        height=1920,
    )


def _synthetic_observations(
    camera: he.Kb4Camera,
    T_fc_true: np.ndarray,
    T_wb_true: np.ndarray,
    pts3d: dict[int, np.ndarray],
    *,
    n_poses: int = 24,
    pixel_noise_std: float = 0.25,
    seed: int = 42,
) -> list[he.PoseObservation]:
    rng = np.random.default_rng(seed)
    board_pts = np.concatenate(list(pts3d.values()), axis=0)
    board_center = np.mean(board_pts, axis=0)
    T_cf_true = he.invert_transform(T_fc_true)

    observations: list[he.PoseObservation] = []
    # 生成具有充分三轴旋转和不同深度的 24 个虚拟机械臂法兰姿态
    for idx in range(n_poses):
        az = rng.uniform(-0.7, 0.7)
        el = rng.uniform(0.15, 0.85)
        dist = rng.uniform(0.32, 0.58)
        cam_pos_b = board_center + np.array(
            [
                dist * np.sin(az) * np.cos(el),
                dist * np.sin(el) - 0.12,
                dist * np.cos(az) * np.cos(el),
            ]
        )
        # 构造相机朝向标定板中心 + 随机滚转（Roll）与小偏移
        z_cam = (board_center + rng.uniform(-0.04, 0.04, size=3)) - cam_pos_b
        z_cam /= np.linalg.norm(z_cam)
        up = np.array([0.0, 1.0, 0.0])
        x_cam = np.cross(up, z_cam)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        R_bc = np.column_stack((x_cam, y_cam, z_cam))
        roll = rng.uniform(-1.1, 1.1)
        R_bc = R_bc @ Rotation.from_euler('z', roll).as_matrix()

        T_bc = he.make_transform(R_bc, cam_pos_b)
        T_cb = he.invert_transform(T_bc)
        T_wb_c = T_wb_true @ T_bc
        T_wf = T_wb_c @ T_cf_true

        dets: dict[int, np.ndarray] = {}
        for tag_id, corners_3d in pts3d.items():
            p_cam = (T_cb[:3, :3] @ corners_3d.T).T + T_cb[:3, 3]
            if np.any(p_cam[:, 2] <= 0.05):
                continue
            uv = camera.project(p_cam)
            uv_noisy = uv + rng.normal(0.0, pixel_noise_std, size=uv.shape)
            if np.all((uv_noisy[:, 0] > 30) & (uv_noisy[:, 0] < camera.width - 30) & (uv_noisy[:, 1] > 30) & (uv_noisy[:, 1] < camera.height - 30)):
                dets[tag_id] = uv_noisy

        pnp = he.solve_board_pnp_kb4(dets, camera, pts3d)
        assert pnp is not None, f'合成姿态 {idx} PnP 失败'
        observations.append(
            he.PoseObservation(
                pose_id=idx + 1,
                T_base_flange=T_wf,
                T_camera_board_pnp=pnp['T_camera_board'],
                obj_points=pnp['obj_points'],
                obs_pixels=pnp['obs_pixels'],
                pnp_rmse_px=pnp['rmse_px'],
                n_tags=pnp['n_tags'],
                window_jitter_px=0.05,
                time_residual_s=0.02,
            )
        )
    return observations


class HandEyeCalibrationTests(unittest.TestCase):
    def test_kb4_project_unproject_roundtrip(self):
        cam = _sample_camera()
        # 包含前向与大视角（接近 100°）射线
        dirs = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.4, -0.3, 0.86],
                [-0.8, 0.5, 0.3],
                [0.95, 0.25, -0.18],
            ],
            dtype=np.float64,
        )
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        uv = cam.project(dirs)
        restored = cam.unproject(uv)
        np.testing.assert_allclose(restored, dirs, atol=1e-7)

    def test_csv_parser_validation_and_drop_poses(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / 'poses.csv'
            csv_path.write_text(
                '# comment line\n'
                'pose_id,timestamp_s,x_m,y_m,z_m,qx,qy,qz,qw\n'
                '1,100.0,0.1,0.2,0.3,0,0,0,1\n'
                '2,107.2,0.1,0.2,0.4,0,0,0,1\n'
                '3,115.5,0.2,0.2,0.4,0,0,0,1\n'
                '4,122.1,0.2,0.3,0.4,0,0,0,1\n'
                '5,130.0,0.3,0.3,0.4,0,0,0,1\n',
                encoding='utf-8',
            )
            poses = he.load_robot_poses_csv(csv_path, drop_pose_ids={3})
            self.assertEqual([p.pose_id for p in poses], [1, 2, 4, 5])

            bad_csv = Path(tmp) / 'bad.csv'
            bad_csv.write_text(
                'pose_id,timestamp_s,x_m,y_m,z_m,qx,qy,qz,qw\n'
                '1,100.0,0.1,0.2,0.3,0,0,0,2.0\n'
                '2,107.2,0.1,0.2,0.4,0,0,0,1\n'
                '3,115.5,0.2,0.2,0.4,0,0,0,1\n'
                '4,122.1,0.2,0.3,0.4,0,0,0,1\n',
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, '四元数模长'):
                he.load_robot_poses_csv(bad_csv)

    def test_imu_static_windows_and_fingerprint_matching(self):
        # 模拟 500 Hz IMU，含 1 个片头无用停顿 + 6 个标定停顿 + 1 个片尾无用停顿
        fs = 500
        duration = 65.0
        t_s = np.arange(0.0, duration, 1.0 / fs)
        rng = np.random.default_rng(7)
        gyro_bias = np.array([0.004, -0.003, 0.002])
        gyr = gyro_bias + rng.normal(0.0, 0.003, size=(len(t_s), 3))
        acc = np.array([0.0, 0.0, 9.80665]) + rng.normal(0.0, 0.02, size=(len(t_s), 3))

        true_static_intervals = [
            (1.0, 4.0),    # 片头无效静止
            (7.0, 10.2),   # pose 1 (center 8.6)
            (14.5, 17.7),  # pose 2 (center 16.1, dt=7.5)
            (20.8, 24.0),  # pose 3 (center 22.4, dt=6.3)
            (29.0, 32.2),  # pose 4 (center 30.6, dt=8.2)
            (35.0, 38.4),  # pose 5 (center 36.7, dt=6.1)
            (44.0, 47.2),  # pose 6 (center 45.6, dt=8.9)
            (55.0, 60.0),  # 片尾无效静止
        ]
        # 非静止段施加明显角速度和加速度变化
        is_quiet = np.zeros(len(t_s), dtype=bool)
        for s, e in true_static_intervals:
            is_quiet |= (t_s >= s) & (t_s <= e)
        moving = ~is_quiet
        gyr[moving] += np.array([0.45, -0.35, 0.50])
        acc[moving] += rng.normal(0.0, 0.8, size=(int(np.sum(moving)), 3))

        windows = he.detect_static_windows(t_s, acc, gyr, min_duration_s=1.5)
        self.assertEqual(len(windows), len(true_static_intervals))

        # 构造带固定时钟偏移 +1700000000s 且带 ±0.25s 采样抖动的 CSV 位姿
        true_offset = -1700000000.0
        pose_centers = [0.5 * (s + e) for s, e in true_static_intervals[1:7]]
        csv_jitters = [0.15, -0.20, 0.10, -0.12, 0.22, -0.08]
        poses = [
            he.RobotPose(
                pose_id=i + 1,
                timestamp_s=c - true_offset + jit,
                transform=np.eye(4),
            )
            for i, (c, jit) in enumerate(zip(pose_centers, csv_jitters, strict=True))
        ]
        est_offset, matched = he.match_poses_to_windows(poses, windows)
        self.assertAlmostEqual(est_offset, true_offset, delta=0.3)
        self.assertEqual([m.window.index for m in matched], [1, 2, 3, 4, 5, 6])

    def test_uneven_pause_durations_and_realistic_1000hz_x3_noise(self):
        # 模拟真实 X3 ~1000 Hz 本底噪声（gyr std ~0.03 rad/s、acc std ~0.22 m/s²）及不均匀停顿时长
        fs = 1000
        duration = 70.0
        t_s = np.arange(0.0, duration, 1.0 / fs)
        rng = np.random.default_rng(19)
        gyro_bias = np.array([0.005, -0.004, 0.003])
        gyr = gyro_bias + rng.normal(0.0, 0.017, size=(len(t_s), 3))  # 3D norm std ~0.030 rad/s
        acc = np.array([0.0, 0.0, 9.80665]) + rng.normal(0.0, 0.13, size=(len(t_s), 3))  # 3D norm std ~0.22 m/s²

        true_intervals = [
            (2.0, 11.0),   # pose 1 意外停了 9 秒（操作员停下 1s 后在 t=3.0 记录）
            (15.0, 18.0),  # pose 2 停 3 秒（在 t=16.0 记录）
            (22.0, 25.0),  # pose 3 停 3 秒
            (30.0, 33.0),  # pose 4 停 3 秒
            (37.0, 40.0),  # pose 5 停 3 秒
            (46.0, 49.0),  # pose 6 停 3 秒
        ]
        is_quiet = np.zeros(len(t_s), dtype=bool)
        for s, e in true_intervals:
            is_quiet |= (t_s >= s) & (t_s <= e)
        moving = ~is_quiet
        gyr[moving] += np.array([0.5, -0.4, 0.3])
        acc[moving] += rng.normal(0.0, 1.0, size=(int(np.sum(moving)), 3))

        windows = he.detect_static_windows(t_s, acc, gyr, min_duration_s=1.2)
        self.assertEqual(len(windows), len(true_intervals))

        # 操作员统一在每个停顿开始后 1.0s 记录 CSV，时钟偏移 +50000s
        poses = [
            he.RobotPose(pose_id=i + 1, timestamp_s=s + 1.0 + 50000.0, transform=np.eye(4))
            for i, (s, _) in enumerate(true_intervals)
        ]
        _, matched = he.match_poses_to_windows(poses, windows)
        self.assertEqual([m.window.index for m in matched], [0, 1, 2, 3, 4, 5])

    def test_high_freq_servo_buzz_does_not_split_static_windows(self):
        # 1000 Hz IMU：每个静止停顿中段叠加 0.8s 高频伺服微振（120Hz，原始 acc_std ~ 1.0 m/s²，但零均值不移动）
        # 同时在一段无旋转区间叠加低频平动加速度脉冲（应被正确排除为非静止）
        fs = 1000
        duration = 55.0
        t_s = np.arange(0.0, duration, 1.0 / fs)
        rng = np.random.default_rng(29)
        gyro_bias = np.array([0.003, -0.002, 0.001])
        gyr = gyro_bias + rng.normal(0.0, 0.004, size=(len(t_s), 3))
        acc = np.array([0.0, 0.0, 9.80665]) + rng.normal(0.0, 0.08, size=(len(t_s), 3))

        true_intervals = [
            (2.0, 12.0),   # pose 1
            (16.0, 26.0),  # pose 2
            (30.0, 40.0),  # pose 3
            (44.0, 54.0),  # pose 4
        ]
        is_quiet = np.zeros(len(t_s), dtype=bool)
        for s, e in true_intervals:
            is_quiet |= (t_s >= s) & (t_s <= e)
        moving = ~is_quiet
        gyr[moving] += np.array([0.4, -0.3, 0.25])
        # 第 2→3 姿态间做纯平动（无角速度，只有低频加减速）
        pure_trans = (t_s >= 26.2) & (t_s <= 29.8)
        gyr[pure_trans] = gyro_bias + rng.normal(0.0, 0.004, size=(int(np.sum(pure_trans)), 3))
        acc[pure_trans, 0] += 1.2 * np.sin(2.0 * np.pi * 0.5 * (t_s[pure_trans] - 26.2))

        # 在每个静止窗中段注入 0.8s 高频 120Hz 伺服微振（峰峰值 ~2.8 m/s² -> acc_std ~ 1.0 m/s²）
        for s, e in true_intervals:
            mid = 0.5 * (s + e)
            buzz = (t_s >= mid - 0.4) & (t_s <= mid + 0.4)
            acc[buzz, 1] += 1.4 * np.sin(2.0 * np.pi * 120.0 * t_s[buzz])

        windows = he.detect_static_windows(t_s, acc, gyr, min_duration_s=1.2)
        self.assertEqual(len(windows), len(true_intervals))
        for win, (s, e) in zip(windows, true_intervals, strict=True):
            self.assertGreater(win.duration_s, (e - s) - 0.6)

    def test_synthetic_end_to_end_hand_eye_flange_camera(self):
        camera = _sample_camera()
        pts3d, _ = he.load_aprilgrid_3d(he.DEFAULT_BOARD_LAYOUT, tag_size_mm=24.0)

        T_fc_true = he.make_transform(
            Rotation.from_euler('xyz', [18.0, -4.0, 176.0], degrees=True).as_matrix(),
            np.array([0.004, -0.052, 0.038]),
        )
        T_cf_true = he.invert_transform(T_fc_true)
        T_wb_true = he.make_transform(
            Rotation.from_euler('xyz', [0.05, -0.04, 0.35]).as_matrix(),
            np.array([0.45, -0.05, 0.02]),
        )

        obs = _synthetic_observations(camera, T_fc_true, T_wb_true, pts3d, n_poses=24, pixel_noise_std=0.25)
        solved = he.solve_hand_eye(obs, camera)

        err_fc = he.transform_diff(solved['T_flange_camera'], T_fc_true)
        err_cf = he.transform_diff(solved['T_camera_flange'], T_cf_true)
        self.assertLess(err_fc['translation_norm_mm'], 1.0)
        self.assertLess(err_fc['rotation_diff_deg'], 0.1)
        self.assertLess(err_cf['translation_norm_mm'], 1.0)
        self.assertLess(err_cf['rotation_diff_deg'], 0.1)
        self.assertLess(solved['reproj_rmse_px'], 0.5)
        self.assertIsNotNone(solved['cross_validation'])
        self.assertLess(solved['cross_validation']['holdout_reproj_rmse_px'], 0.6)
        np.testing.assert_allclose(solved['T_flange_camera'] @ solved['T_camera_flange'], np.eye(4), atol=1e-12)

        verdict, _ = he.evaluate_verdict(solved)
        self.assertEqual(verdict, 'PASS')

        payload = he.build_flange_camera_payload(
            solved['T_flange_camera'],
            solved['T_camera_flange'],
            serial='TEST_SERIAL',
            verdict=verdict,
        )
        self.assertEqual(payload['status'], 'MEASURED_HAND_EYE')
        self.assertEqual(payload['verdict'], 'PASS')
        self.assertEqual(len(payload['T_flange_camera']['R_rows']), 3)
        self.assertEqual(len(payload['T_flange_camera']['t_m']), 3)
        self.assertEqual(len(payload['T_flange_camera']['quat_xyzw']), 4)
        self.assertNotIn('euler_xyz_deg', payload['T_flange_camera'])
        self.assertNotIn('matrix_4x4', payload['T_camera_flange'])
        json.dumps(payload, allow_nan=False)

    def test_resolve_io_paths_and_outlier_suggestions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'session_01'
            folder.mkdir()
            insv = folder / 'VID_001.insv'
            csv_file = folder / 'poses.csv'
            insv.write_bytes(b'')
            csv_file.write_text('pose_id\n', encoding='utf-8')

            got_insv, got_csv, got_out = he.resolve_io_paths(folder)
            self.assertEqual(got_insv, insv.resolve())
            self.assertEqual(got_csv, csv_file.resolve())
            self.assertEqual(got_out, folder.resolve() / 'hand_eye_out_VID_001')

            (folder / 'VID_002.insv').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, '找到 2 个 .insv'):
                he.resolve_io_paths(folder)

        per_pose = [
            {'pose_id': i + 1, 'reproj_rmse_px': 0.4}
            for i in range(8)
        ]
        per_pose[5]['reproj_rmse_px'] = 3.2
        self.assertEqual(he.detect_outlier_pose_ids(per_pose), [6])

    def test_evaluate_verdict_thresholds(self):
        # 典型 7 轴/人形臂近距鱼眼 PASS 案例（~2 mm 闭环，外参漂移 < 1 mm）
        v, notes = he.evaluate_verdict({
            'reproj_rmse_px': 2.93,
            'loop_board_trans_rms_mm': 2.07,
            'loop_board_rot_rms_deg': 0.41,
            'cross_validation': {'param_shift_mm': 0.31, 'param_shift_deg': 0.38, 'holdout_reproj_rmse_px': 5.28},
        })
        self.assertEqual(v, 'PASS')
        self.assertEqual(notes, [])

        # 外参漂移偏大 -> WARN
        v, notes = he.evaluate_verdict({
            'reproj_rmse_px': 2.63,
            'loop_board_trans_rms_mm': 2.29,
            'loop_board_rot_rms_deg': 0.46,
            'cross_validation': {'param_shift_mm': 3.20, 'param_shift_deg': 0.49, 'holdout_reproj_rmse_px': 3.95},
        })
        self.assertEqual(v, 'WARN')
        self.assertTrue(any('漂移偏大' in n for n in notes))

        # 闭环超限或重投影严重异常 -> FAIL
        v, _ = he.evaluate_verdict({
            'reproj_rmse_px': 6.5,
            'loop_board_trans_rms_mm': 2.0,
            'loop_board_rot_rms_deg': 0.5,
            'cross_validation': {'param_shift_mm': 0.5, 'param_shift_deg': 0.2, 'holdout_reproj_rmse_px': 4.0},
        })
        self.assertEqual(v, 'FAIL')

    def test_arm_and_install_cli_options(self):
        parser = he.build_parser()
        parsed = parser.parse_args(['/tmp/data', '--arm', 'left', '--install'])
        self.assertEqual(parsed.input_dir, Path('/tmp/data'))
        self.assertEqual(parsed.arm, 'left')
        self.assertTrue(parsed.install)
        fallback = parser.parse_args(['--default-input-dir', '/tmp/default', '--install'])
        self.assertIsNone(fallback.input_dir)
        self.assertEqual(fallback.default_input_dir, Path('/tmp/default'))
        override = parser.parse_args(['--default-input-dir', '/tmp/default', '/tmp/override'])
        self.assertEqual(override.input_dir, Path('/tmp/override'))
        payload = he.build_flange_camera_payload(
            np.eye(4), np.eye(4), serial='TEST_SERIAL', arm='left', verdict='PASS',
        )
        self.assertEqual(payload['arm'], 'left')

    def test_install_to_registry_invokes_umi_calib(self):
        from unittest import mock

        recorded = {}

        def fake_run(cmd, check=False):
            recorded['cmd'] = cmd
            recorded['check'] = check
            return mock.Mock(returncode=0)

        flange_json = Path('/tmp/out/flange_camera.json')
        with mock.patch('subprocess.run', side_effect=fake_run):
            rc = he._install_to_registry(flange_json, serial='IAQEB2607YM6T5')

        self.assertEqual(rc, 0)
        self.assertFalse(recorded['check'])
        self.assertEqual(
            recorded['cmd'],
            ['bash', str(he.PROJECT_ROOT / 'umi-calib.sh'), 'install', str(flange_json), '--serial', 'IAQEB2607YM6T5'],
        )


if __name__ == '__main__':
    unittest.main()
