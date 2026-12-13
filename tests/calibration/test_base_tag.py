"""设备标定、出厂模型和实际运行流程。"""

from __future__ import annotations

from tests.fakes.calibration_workspace import sample_trajectory
import json
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np
from tests.fakes.registry import SAMPLE_CAMERA_JSON
from umi.apps import calib as calib_cli
from umi.calibration import devices as inventory
from umi.calibration import workflow as calibration_workflow
from umi.calibration.models import CalibrationRequest, Decision
from umi.calibration.pipeline import board_detection, inputs
from umi.calibration.pipeline import recordings as calibration_recordings
from umi.calibration.pipeline import runtime as calibration_runtime
from umi.calibration.solve import basalt, board_pnp
from umi.calibration.validation import trajectory as trajectory_validation
from umi.devices import calibration_assets, registry
from umi.devices.x3 import factory_geometry as optical
from umi.infra import provenance as artifact_identity


class BaseTagCalibrationTests(unittest.TestCase):
    def _synthetic_observations(
        self,
        *,
        n_frames: int = 24,
        span_deg: float = 35.0,
        noise_px: float = 0.15,
        add_outlier: bool = True,
    ):
        from scipy.spatial.transform import Rotation
        from umi.calibration import base_tag as bt

        kb4 = optical.Kb4Model(520.0, 520.0, 960.0, 960.0, 0.02, -0.005, 0.001, -0.0002)
        T_grid_target = np.eye(4, dtype=float)
        T_grid_target[:3, :3] = Rotation.from_euler('xyz', [0.15, -0.1, 0.05]).as_matrix()
        T_grid_target[:3, 3] = np.array([0.08, -0.05, 0.35])

        T_true = np.eye(4, dtype=float)
        T_true[:3, :3] = Rotation.from_euler('xyz', [0.35, -0.25, 0.45]).as_matrix()
        T_true[:3, 3] = np.array([0.018, -0.042, 0.135])

        tag_size_m = 0.013
        tag_corners_3d = bt.base_tag_corners_m(tag_size_m)
        rng = np.random.default_rng(12345)
        angles = np.linspace(-np.deg2rad(span_deg) / 2.0, np.deg2rad(span_deg) / 2.0, n_frames)
        observations = []
        tag_in_grid = T_grid_target @ T_true
        tag_center_grid = tag_in_grid[:3, 3]

        for idx, az in enumerate(angles):
            el = 0.15 * np.sin(2.0 * az)
            dist = 0.24 + 0.02 * np.cos(az)
            # Observer camera looking toward the base_tag from distinct viewpoints.
            obs_pos = tag_center_grid + dist * np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
            z_axis = tag_center_grid - obs_pos
            z_axis /= np.linalg.norm(z_axis)
            up = np.array([0.0, 1.0, 0.0])
            x_axis = np.cross(up, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            T_grid_obs = np.eye(4, dtype=float)
            T_grid_obs[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
            T_grid_obs[:3, 3] = obs_pos

            T_obs_tag = np.linalg.inv(T_grid_obs) @ tag_in_grid
            in_obs = tag_corners_3d @ T_obs_tag[:3, :3].T + T_obs_tag[:3, 3]
            uv = kb4.project(in_obs)
            if noise_px > 0:
                uv = uv + rng.normal(0.0, noise_px, size=uv.shape)
            if add_outlier and idx == n_frames - 1:
                uv = uv + np.array([[45.0, -30.0], [45.0, -30.0], [45.0, -30.0], [45.0, -30.0]])
            observations.append(bt.BaseTagFrameObservation(float(idx) * 0.1, T_grid_target, T_grid_obs, uv))
        return observations, kb4, T_true, tag_size_m

    def test_solver_recovers_ground_truth_and_cli_writes_validated_asset(self):
        from umi.calibration import base_tag as bt
        from umi.devices import gripper_assets

        observations, kb4, T_true, tag_size_m = self._synthetic_observations(n_frames=24, span_deg=35.0, noise_px=0.12)
        solved = bt.solve_base_tag_extrinsic(observations, kb4, tag_size_m)
        T_est = solved['T_camera_base_tag']
        trans_err_mm = float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])) * 1000.0
        rot_err_deg = bt._rotation_distance_deg(T_est[:3, :3], T_true[:3, :3])
        self.assertLess(trans_err_mm, 0.5)
        self.assertLess(rot_err_deg, 0.2)
        self.assertLess(solved['reprojection_rms_px'], 1.5)
        self.assertGreaterEqual(solved['inlier_frames'], 20)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_video = root / 'target.insv'
            observer_video = root / 'observer.insv'
            target_video.write_bytes(b'target')
            observer_video.write_bytes(b'observer')
            out_json = root / 'kit_001/left_base_tag.json'
            fake_record = dict(
                json=str(SAMPLE_CAMERA_JSON),
                calibration_version='front_measured_001',
                intrinsics_source='measured',
                measurement=calibration_assets.read_basalt(SAMPLE_CAMERA_JSON),
            )
            target_times = np.array([obs.time_s for obs in observations])
            target_poses = [obs.T_grid_target_front for obs in observations]
            obs_frames = [(obs.time_s, obs.T_grid_observer, obs.tag_corners_px) for obs in observations]
            with patch.object(bt.registry, 'read_insv_serial', side_effect=['CAM_TARGET', 'CAM_OBS']), \
                 patch.object(bt.registry, 'get', return_value=fake_record), \
                 patch.object(bt.board_pnp, 'read_kb4', return_value=kb4), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                 patch.object(bt, '_read_imu_gyro_deg_s', return_value=(target_times, np.zeros(len(target_times)), 0.1)), \
                 patch.object(bt, '_extract_observer_frames', return_value=obs_frames):
                code = calib_cli.main([
                    'base-tag', str(target_video), str(observer_video),
                    '--tag-id', '3', '--base-tag-size-mm', '13.0',
                    '--out', str(out_json),
                ])
            self.assertEqual(code, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue((out_json.with_name('left_base_tag_report.json')).is_file())
            parsed = gripper_assets.read_base_tag_extrinsic(out_json)
            self.assertEqual(parsed['camera_serial'], 'CAM_TARGET')
            self.assertEqual(parsed['tag_id'], 3)
            self.assertAlmostEqual(parsed['tag_size_mm'], 13.0)
            np.testing.assert_allclose(np.asarray(parsed['T_camera_base_tag_matrix'])[:3, 3], T_true[:3, 3], atol=5e-4)

    def test_solver_rejects_insufficient_frames_or_viewpoint_span_without_writing_asset(self):
        from umi.calibration import base_tag as bt

        few_obs, kb4, _, tag_size_m = self._synthetic_observations(n_frames=10, span_deg=30.0, noise_px=0.05, add_outlier=False)
        with self.assertRaisesRegex(ValueError, '内点帧数不足'):
            bt.solve_base_tag_extrinsic(few_obs, kb4, tag_size_m)

        narrow_obs, kb4, _, tag_size_m = self._synthetic_observations(n_frames=20, span_deg=4.0, noise_px=0.05, add_outlier=False)
        with self.assertRaisesRegex(ValueError, '视角旋转激励不足'):
            bt.solve_base_tag_extrinsic(narrow_obs, kb4, tag_size_m)

    def test_solver_prunes_single_corner_glitch_frames_and_rejects_wrong_size(self):
        from umi.calibration import base_tag as bt

        observations, kb4, T_true, tag_size_m = self._synthetic_observations(
            n_frames=30, span_deg=40.0, noise_px=0.15, add_outlier=False
        )
        # Corrupt one corner by 8 px on 6 frames (mimicking thin-border clipping) while keeping
        # single-frame IPPE pose close enough to survive initial SE(3) consensus.
        glitched = []
        for idx, obs in enumerate(observations):
            uv = obs.tag_corners_px.copy()
            if idx % 5 == 0:
                uv[0] += np.array([7.5, -3.5])
            glitched.append(bt.BaseTagFrameObservation(obs.time_s, obs.T_grid_target_front, obs.T_grid_observer, uv))

        solved = bt.solve_base_tag_extrinsic(glitched, kb4, tag_size_m)
        T_est = solved['T_camera_base_tag']
        self.assertLess(float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])) * 1000.0, 0.5)
        self.assertLess(bt._rotation_distance_deg(T_est[:3, :3], T_true[:3, :3]), 0.3)
        self.assertLess(solved['reprojection_rms_px'], 1.0)
        self.assertEqual(solved['inlier_frames'], 24)

        # Wrong physical tag size must still be strictly rejected even with reprojection refinement.
        with self.assertRaisesRegex(ValueError, '未通过验收|内点帧数不足'):
            bt.solve_base_tag_extrinsic(observations, kb4, tag_size_m * 0.75)

    def test_dynamic_audio_sync_sign_convention(self):
        from types import SimpleNamespace
        from umi.calibration import base_tag as bt

        observations, kb4, T_true, _ = self._synthetic_observations(n_frames=24, span_deg=35.0, noise_px=0.05, add_outlier=False)
        # Positive other_started_later_s=+2.5 means observer local time is 2.5s ahead of target local time:
        # t_target = t_observer - 2.5.
        other_started_later_s = 2.5
        target_times = np.array([obs.time_s for obs in observations], dtype=float)
        # Move target slightly along X so static check returns False (dynamic mode) and wrong sync sign fails.
        moved_target_poses = []
        moved_obs_frames = []
        for idx, obs in enumerate(observations):
            shift = np.eye(4, dtype=float)
            shift[0, 3] = 0.015 * np.sin(0.4 * idx)
            moved_target = shift @ obs.T_grid_target_front
            moved_obs = shift @ obs.T_grid_observer
            moved_target_poses.append(moved_target)
            moved_obs_frames.append((obs.time_s + other_started_later_s, moved_obs, obs.tag_corners_px))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_video = root / 'target.insv'
            observer_video = root / 'observer.insv'
            target_video.write_bytes(b'target')
            observer_video.write_bytes(b'observer')
            out_json = root / 'dynamic_base_tag.json'
            fake_record = dict(
                json=str(SAMPLE_CAMERA_JSON),
                calibration_version='front_measured_001',
                intrinsics_source='measured',
                measurement=calibration_assets.read_basalt(SAMPLE_CAMERA_JSON),
            )
            fake_estimate = SimpleNamespace(other_started_later_s=other_started_later_s, method='kiwi')
            fake_pair = SimpleNamespace(estimate=lambda: fake_estimate)
            with patch.object(bt.registry, 'read_insv_serial', side_effect=['CAM_TARGET', 'CAM_OBS']), \
                 patch.object(bt.registry, 'get', return_value=fake_record), \
                 patch.object(bt.board_pnp, 'read_kb4', return_value=kb4), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, moved_target_poses)), \
                 patch.object(bt, '_read_imu_gyro_deg_s', return_value=(target_times, np.full(len(target_times), 5.0), 5.0)), \
                 patch.object(bt, '_extract_observer_frames', return_value=moved_obs_frames), \
                 patch.object(bt.kiwi.RecordingPair, 'read', return_value=fake_pair):
                document, report = bt.calibrate_from_paths(
                    target_video=target_video,
                    observer_video=observer_video,
                    tag_id=3,
                    base_tag_size_mm=13.0,
                    grid_tag_size_mm=24.0,
                    output_path=out_json,
                )
            self.assertEqual(report['sync_mode'], 'kiwi')
            self.assertFalse(report['target_static'])
            self.assertAlmostEqual(report['sync_offset_s'], -other_started_later_s)
            np.testing.assert_allclose(np.asarray(document['T_camera_base_tag']['t_m']), T_true[:3, 3], atol=5e-4)

    def test_discover_recordings_rejects_rear_e_and_bad_e_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            front = root / 'front'
            for stage in ('A', 'B', 'C', 'D'):
                (front / stage).mkdir(parents=True)
                (front / stage / f'{stage}.insv').write_bytes(stage.encode())
            (front / 'E').mkdir()
            # Empty E/ folder is treated as "not provided" so pre-created template folders do not block A/B/C/D.
            self.assertNotIn('E', inputs.discover_recordings(front, allow_e=True))
            (front / 'E' / 'only_one.insv').write_bytes(b'1')
            with self.assertRaisesRegex(ValueError, 'E 段需要正好 2 个'):
                inputs.discover_recordings(front, allow_e=True)

            (front / 'E' / 'second.insv').write_bytes(b'2')
            found = inputs.discover_recordings(front, allow_e=True)
            self.assertIn('E', found)
            self.assertEqual(len(found['E']), 2)

            # Rear folder with E/ must be rejected in prepare_calibration.
            rear = root / 'rear'
            for stage in ('A', 'B', 'C', 'D'):
                (rear / stage).mkdir(parents=True)
                (rear / stage / f'{stage}.insv').write_bytes(stage.encode())
            (rear / 'E').mkdir()
            (rear / 'E' / 'e1.insv').write_bytes(b'1')
            (rear / 'E' / 'e2.insv').write_bytes(b'2')
            request = CalibrationRequest(folder=rear, recordings=None, output=root / 'rear_out', tag_size_mm=24.0, lens='rear')
            with self.assertRaisesRegex(ValueError, '仅支持工作镜头 front'):
                inputs.prepare_inputs(request)

    def test_rear_auto_reuses_sibling_front_d_when_rear_d_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / '20261202'
            front = session / 'front'
            rear = session / 'rear'
            for stage in ('A', 'B', 'C', 'D'):
                (front / stage).mkdir(parents=True)
                (front / stage / f'front_{stage}.insv').write_bytes(stage.encode())
            for stage in ('A', 'B', 'C'):
                (rear / stage).mkdir(parents=True)
                (rear / stage / f'rear_{stage}.insv').write_bytes(stage.encode())

            # 1. Without rear/D/, rear automatically reuses ../front/D/.
            found = inputs.discover_recordings(rear)
            self.assertEqual(found['D'], front / 'D' / 'front_D.insv')

            # 2. Explicit rear/D/ overrides ../front/D/.
            (rear / 'D').mkdir()
            (rear / 'D' / 'rear_D.insv').write_bytes(b'D')
            found_override = inputs.discover_recordings(rear)
            self.assertEqual(found_override['D'], rear / 'D' / 'rear_D.insv')

            # 3. Missing both rear/D/ and ../front/D/ gives a clear error.
            (rear / 'D' / 'rear_D.insv').unlink()
            (rear / 'D').rmdir()
            (front / 'D' / 'front_D.insv').unlink()
            (front / 'D').rmdir()
            with self.assertRaisesRegex(ValueError, '也未找到可复用的同级'):
                inputs.discover_recordings(rear)

    def test_board_pnp_skips_degenerate_sqpnp_frame_instead_of_crashing(self):

        kb4 = board_pnp.read_kb4(SAMPLE_CAMERA_JSON)
        grid = inputs.load_board(24.0)
        pts3d = board_pnp.grid_points_3d(grid)
        # Synthesize 4 tags with valid pixel coordinates, then simulate OpenCV SQPnP assertion failure.
        dets = {
            tag_id: np.array([[600 + 80 * tag_id, 600], [660 + 80 * tag_id, 600],
                              [660 + 80 * tag_id, 660], [600 + 80 * tag_id, 660]], dtype=float)
            for tag_id in range(4)
        }
        with patch.object(board_pnp.cv2, 'solvePnP', side_effect=cv2.error('++num_null_vectors_ <= 6')):
            self.assertIsNone(board_pnp.pnp_from_detections(dets, kb4, pts3d))

    @contextmanager
    def _mock_abcd_stages(self):
        def build(video, destination, **kwargs):
            destination.mkdir(parents=True, exist_ok=True)
            (destination / 'mav0/imu0').mkdir(parents=True, exist_ok=True)
            (destination / 'mav0/imu0/data.csv').write_text('0,0,0,0,0,0,9.81', encoding='utf-8')

        def run_calibration_command(command, log, **kwargs):
            command = list(map(str, command))
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a' if kwargs.get('append') else 'w') as stream:
                stream.write('$ ' + ' '.join(command) + '\n')
            if '--result-path' in command:
                destination = Path(command[command.index('--result-path') + 1])
                (destination / 'calibration.json').write_bytes(SAMPLE_CAMERA_JSON.read_bytes())
                (destination / 'corners.cereal').touch()
            if any('umi.calibration.imu_physical_check' in part for part in command):
                destination = Path(command[command.index('--out') + 1])
                destination.mkdir(exist_ok=True)
                (destination / 'imu_calib_physical_check.json').write_text(json.dumps({
                    'status': 'REPORT_ONLY',
                    'provenance': {
                        'calibration_sha256': artifact_identity.file_hash(Path(command[command.index('--calib') + 1])),
                        'euroc_roots': [command[command.index('--euroc') + 1]],
                        'params': {
                            key: (None if flag is None else cast(command[command.index(flag) + 1]))
                            for key, flag, cast in (
                                ('window_s', '--window-s', float), ('gyro_max_dps', '--gyro-max-dps', float),
                                ('acc_std_max', '--acc-std-max', float), ('min_window_samples', '--min-window-samples', int),
                                ('gravity', '--gravity', float), ('max_gravity_residual', None, float),
                                ('distinct_dir_cos', '--distinct-dir-cos', float), ('minimum_span_fraction', '--min-window-span-fraction', float),
                            )
                        },
                    },
                    'pooled': {
                        'n_windows_qualifying_total': 100,
                        'direction_coverage': {'n_distinct_gravity_directions': 6},
                        'residual_cal_abs_max': 0.1,
                    },
                }), encoding='utf-8')
            return 0

        board = dict(
            reach_radius_percentile=0.8, coverage_percentile=99.0, coverage_reach_threshold=0.75,
            board_pose_fraction=1, board_distance_m=[0.3, 0.5],
            frames_reaching_by_direction=dict(right=10, left=10, down=10, up=10),
        )
        with ExitStack() as stack:
            for module, name, value in [
                (calibration_runtime, 'check_environment', True),
                (calibration_recordings, 'imu_stats', {'gyro_norm_p95_rad_s': 1.0}),
                (basalt, 'last_reprojection', {'corners_per_frame': 50, 'mean_reprojection_px': 0.5, 'rms_reprojection_px': 0.6}),
                (board_pnp, 'measure_board_coverage', board),
                (trajectory_validation, 'trajectory_check', sample_trajectory()),
                (board_detection, 'detect_all', dict(n_frames=0, shape=None, dets={}, video_time_s=[])),
            ]:
                stack.enter_context(patch.object(module, name, return_value=value))
            stack.enter_context(patch.object(calibration_runtime, 'run_calibration_command', side_effect=run_calibration_command))
            stack.enter_context(patch.object(calibration_recordings, 'build', side_effect=build))
            yield

    def test_workflow_run_with_segment_e_auto_registers_and_binds_in_kit(self):
        from umi.calibration import base_tag as bt
        from umi.devices import gripper_assets
        from umi.solve.collection import kit as scene_kit

        observations, kb4, T_true, _ = self._synthetic_observations(n_frames=24, span_deg=35.0, noise_px=0.1, add_outlier=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_root = root / 'registry'
            kits_root = root / 'kits'
            front = root / 'session' / 'front'
            for stage in ('A', 'B', 'C', 'D'):
                (front / stage).mkdir(parents=True)
                (front / stage / f'{stage}.insv').write_bytes(stage.encode())
            (front / 'E').mkdir()
            # Intentionally name observer file alphabetically BEFORE target file to verify serial matching.
            obs_video = front / 'E' / '00_observer.insv'
            tgt_video = front / 'E' / '99_target.insv'
            obs_video.write_bytes(b'obs')
            tgt_video.write_bytes(b'tgt')

            # Prepare an isolated registry with observer already registered, and a kit.yaml for target.
            (reg_root / 'cameras').mkdir(parents=True)
            (reg_root / 'index.json').write_text(json.dumps({
                'kind': 'umi_device_registry', 'version': 3, 'devices': {},
            }), encoding='utf-8')
            obs_bundle = root / 'obs_bundle'
            calibration_assets.make_result(
                SAMPLE_CAMERA_JSON,
                obs_bundle,
                provenance=dict(camera_serial='CAM_OBS', lens='front', intrinsics_source='measured'),
            )
            gripper_yaml = root / 'gripper.yaml'
            gripper_yaml.write_text(
                'base_tag:\n  size_mm: 13.0\n  ids:\n    right: 2\n    left: 3\n',
                encoding='utf-8',
            )
            kit_dir = kits_root / 'kit_e_test'
            kit_dir.mkdir(parents=True)
            flange_json = kit_dir / 'flange_camera.json'
            flange_json.write_text(json.dumps({
                'units': 'metres',
                'camera_serial': 'CAM_TARGET',
                'camera_lens': 'front',
                'T_camera_flange': {'R_rows': np.eye(3).tolist(), 't_m': [0.0, 0.0, 0.1]},
                'T_flange_camera': {'R_rows': np.eye(3).tolist(), 't_m': [0.0, 0.0, -0.1]},
            }), encoding='utf-8')
            tags_json = kit_dir / 'tags.json'
            tags_json.write_text(json.dumps({
                'tag_sizes_mm': {'0': 6.0, '1': 6.0},
                'closed_mm': 16.0,
                'open_mm': 34.0,
            }), encoding='utf-8')
            (kit_dir / 'kit.yaml').write_text(
                'arms:\n'
                '  left:\n'
                '    serial: CAM_TARGET\n'
                '    intrinsics: {front: measured, rear: factory}\n'
                '    gripper:\n'
                '      flange_camera: flange_camera.json\n'
                '      tag_distance: tags.json\n'
                '      base_tag: {id: 3, size_mm: 13.0}\n',
                encoding='utf-8',
            )

            out = root / 'out'
            request = CalibrationRequest(folder=front, recordings=None, output=out, tag_size_mm=24.0, lens='front', workers=1)

            def serial_for(path: Path) -> str:
                return 'CAM_OBS' if Path(path).name == '00_observer.insv' else 'CAM_TARGET'

            target_times = np.array([obs.time_s for obs in observations])
            target_poses = [obs.T_grid_target_front for obs in observations]
            obs_frames = [(obs.time_s, obs.T_grid_observer, obs.tag_corners_px) for obs in observations]

            with patch.multiple(registry, ROOT=reg_root, INDEX=reg_root / 'index.json', CAMERAS=reg_root / 'cameras'), \
                 patch.object(inputs, 'DEFAULT_GRIPPER_CONFIG', gripper_yaml), \
                 patch.object(scene_kit, 'KITS', kits_root), \
                 self._mock_abcd_stages():
                registry.register('CAM_OBS', obs_bundle, status='active', note='observer')
                with patch.object(registry, 'read_insv_serial', side_effect=serial_for), \
                     patch.object(bt, 'detect_base_tag_id', return_value=3), \
                     patch.object(bt.board_pnp, 'read_kb4', return_value=kb4), \
                     patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                     patch.object(bt, '_read_imu_gyro_deg_s', return_value=(target_times, np.zeros(len(target_times)), 0.1)), \
                     patch.object(bt, '_extract_observer_frames', return_value=obs_frames):
                    code = calibration_workflow.run(request)
                self.assertEqual(code, 0)
                self.assertTrue((out / 'base_tag_extrinsic.json').is_file())
                report_txt = (out / 'report.txt').read_text(encoding='utf-8')
                self.assertIn('E 段基座标签外参标定', report_txt)
                self.assertIn('标签 ID：3；边长：13.0 mm', report_txt)

                # Installing the front bundle automatically registers BOTH front and base_tag.
                self.assertEqual(inventory.install(out), 0)
                bt_version = registry.current_base_tag_version('CAM_TARGET')
                self.assertIsNotNone(bt_version)
                bt_doc = gripper_assets.read_base_tag_extrinsic(registry.base_tag_path('CAM_TARGET', bt_version))
                np.testing.assert_allclose(np.asarray(bt_doc['T_camera_base_tag_matrix'])[:3, 3], T_true[:3, 3], atol=5e-4)

                # kit.yaml without explicit extrinsic: automatically resolves the registered base_tag calibration.
                loaded_kit = scene_kit.read_kit('kit_e_test')
                self.assertEqual(loaded_kit['arms']['left']['base_tag_calibration'], bt_version)
                kit_rep = inventory.kit_status('kit_e_test')
                self.assertTrue(kit_rep['ok'])
                self.assertEqual(kit_rep['arms']['left']['base_tag']['version'], bt_version)

                # Placing the same physical camera under right arm without explicit base_tag.id adopts registered tag_id=3.
                cross_kit_dir = kits_root / 'kit_e_as_right'
                cross_kit_dir.mkdir(parents=True)
                (cross_kit_dir / 'flange_camera.json').write_text((kit_dir / 'flange_camera.json').read_text())
                grippers_root = root / 'grippers'
                grippers_root.mkdir(parents=True)
                (grippers_root / 'gripper.yaml').write_text(
                    'base_tag:\n  size_mm: 13.0\n  dictionary: DICT_4X4_100\n  ids:\n    right: 2\n    left: 3\n',
                    encoding='utf-8',
                )
                (cross_kit_dir / 'kit.yaml').write_text(
                    'gripper: ../../grippers/gripper.yaml\n'
                    'arms:\n'
                    '  right:\n'
                    '    serial: CAM_TARGET\n'
                    '    intrinsics: {front: measured, rear: factory}\n'
                    '    gripper:\n'
                    '      flange_camera: flange_camera.json\n',
                    encoding='utf-8',
                )
                with patch.object(scene_kit, 'GRIPPERS', grippers_root):
                    loaded_as_right = scene_kit.read_kit('kit_e_as_right')
                    self.assertEqual(loaded_as_right['arms']['right']['gripper']['base_tag']['id'], 3)
                    self.assertEqual(loaded_as_right['arms']['right']['base_tag_calibration'], bt_version)
                    # Explicit conflicting id in kit.yaml is still rejected.
                    (cross_kit_dir / 'kit.yaml').write_text(
                        'gripper: ../../grippers/gripper.yaml\n'
                        'arms:\n'
                        '  right:\n'
                        '    serial: CAM_TARGET\n'
                        '    intrinsics: {front: measured, rear: factory}\n'
                        '    gripper:\n'
                        '      flange_camera: flange_camera.json\n'
                        '      base_tag: {id: 2}\n',
                        encoding='utf-8',
                    )
                    with self.assertRaisesRegex(ValueError, 'tag_id=3'):
                        scene_kit.read_kit('kit_e_as_right')

                # Explicit extrinsic: in kit.yaml still takes precedence over registered base_tag.
                manual_json = kit_dir / 'manual_base_tag.json'
                manual_json.write_text(json.dumps({
                    'units': 'metres',
                    'tag_id': 3,
                    'tag_size_mm': 13.0,
                    'T_camera_base_tag': {'R_rows': np.eye(3).tolist(), 't_m': [0.05, 0.0, 0.12]},
                }), encoding='utf-8')
                (kit_dir / 'kit.yaml').write_text(
                    'arms:\n'
                    '  left:\n'
                    '    serial: CAM_TARGET\n'
                    '    intrinsics: {front: measured, rear: factory}\n'
                    '    gripper:\n'
                    '      flange_camera: flange_camera.json\n'
                    '      tag_distance: tags.json\n'
                    '      base_tag: {id: 3, size_mm: 13.0, extrinsic: manual_base_tag.json}\n',
                    encoding='utf-8',
                )
                loaded_manual = scene_kit.read_kit('kit_e_test')
                self.assertNotIn('base_tag_calibration', loaded_manual['arms']['left'])
                self.assertEqual(loaded_manual['arms']['left']['gripper']['base_tag']['extrinsic'], str(manual_json.resolve()))
                kit_manual_rep = inventory.kit_status('kit_e_test')
                self.assertTrue(kit_manual_rep['ok'])
                self.assertEqual(kit_manual_rep['arms']['left']['base_tag']['note'], 'kit.yaml 显式外参')

    def test_workflow_run_decouples_front_acceptance_from_failed_segment_e(self):
        from umi.calibration import base_tag as bt

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_root = root / 'registry'
            front = root / 'session' / 'front'
            for stage in ('A', 'B', 'C', 'D'):
                (front / stage).mkdir(parents=True)
                (front / stage / f'{stage}.insv').write_bytes(stage.encode())
            (front / 'E').mkdir()
            (front / 'E' / 'obs.insv').write_bytes(b'obs')
            (front / 'E' / 'tgt.insv').write_bytes(b'tgt')
            (reg_root / 'cameras').mkdir(parents=True)
            (reg_root / 'index.json').write_text(json.dumps({
                'kind': 'umi_device_registry', 'version': 3, 'devices': {},
            }), encoding='utf-8')
            obs_bundle = root / 'obs_bundle'
            calibration_assets.make_result(
                SAMPLE_CAMERA_JSON,
                obs_bundle,
                provenance=dict(camera_serial='CAM_OBS', lens='front', intrinsics_source='measured'),
            )
            gripper_yaml = root / 'gripper.yaml'
            gripper_yaml.write_text('base_tag:\n  id: 3\n  size_mm: 13.0\n', encoding='utf-8')
            out = root / 'out'
            request = CalibrationRequest(
                folder=front, recordings=None, output=out, tag_size_mm=24.0, lens='front', workers=1,
                install=True,
            )

            def serial_for(path: Path) -> str:
                return 'CAM_OBS' if Path(path).name == 'obs.insv' else 'CAM_TARGET'

            with patch.multiple(registry, ROOT=reg_root, INDEX=reg_root / 'index.json', CAMERAS=reg_root / 'cameras'), \
                 patch.object(inputs, 'DEFAULT_GRIPPER_CONFIG', gripper_yaml), \
                 self._mock_abcd_stages():
                registry.register('CAM_OBS', obs_bundle, status='active', note='observer')
                with patch.object(registry, 'read_insv_serial', side_effect=serial_for), \
                     patch.object(bt, 'calibrate_from_paths', side_effect=ValueError('内点帧数不足：仅 4 帧')):
                    code = calibration_workflow.run(request)
                # Exit code is non-zero because E failed, yet passing A/B/C/D front IS installed cleanly.
                self.assertEqual(code, 1)
                self.assertFalse((out / 'base_tag_extrinsic.json').exists())
                self.assertTrue((out / 'run/logs/base_tag_error.log').is_file())
                record = json.loads((out / 'run/record.json').read_text(encoding='utf-8'))
                self.assertEqual(record['evaluation']['decision'], Decision.ACCEPTED.value)
                self.assertEqual(record['evaluation']['base_tag']['decision'], Decision.REJECTED.value)
                self.assertEqual(registry.get('CAM_TARGET')['serial'], 'CAM_TARGET')
                self.assertIsNone(registry.current_base_tag_version('CAM_TARGET'))
                # Standalone install on the same directory also installs front cleanly and skips failed E.
                self.assertEqual(inventory.install(out), 0)
                self.assertIsNone(registry.current_base_tag_version('CAM_TARGET'))
                report_txt = (out / 'report.txt').read_text(encoding='utf-8')
                self.assertIn('E 段 base_tag 结论：FAIL', report_txt)
                self.assertIn('./umi-calib.sh base-tag', report_txt)

    def test_base_tag_cli_uses_gripper_yaml_defaults_and_rejects_same_serial(self):
        from umi.calibration import base_tag as bt
        from umi.devices import gripper_assets

        observations, kb4, T_true, _ = self._synthetic_observations(n_frames=24, span_deg=35.0, noise_px=0.1, add_outlier=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gripper_yaml = root / 'gripper.yaml'
            gripper_yaml.write_text(
                'base_tag:\n  size_mm: 13.0\n  ids:\n    right: 4\n    left: 5\n',
                encoding='utf-8',
            )
            target_video = root / 'target.insv'
            observer_video = root / 'observer.insv'
            target_video.write_bytes(b'target')
            observer_video.write_bytes(b'observer')
            fake_record = dict(
                json=str(SAMPLE_CAMERA_JSON),
                calibration_version='front_measured_001',
                intrinsics_source='measured',
                measurement=calibration_assets.read_basalt(SAMPLE_CAMERA_JSON),
            )
            target_times = np.array([obs.time_s for obs in observations])
            target_poses = [obs.T_grid_target_front for obs in observations]
            obs_frames = [(obs.time_s, obs.T_grid_observer, obs.tag_corners_px) for obs in observations]

            with patch.object(inputs, 'DEFAULT_GRIPPER_CONFIG', gripper_yaml), \
                 patch.object(bt, 'detect_base_tag_id', return_value=5), \
                 patch.object(bt.registry, 'read_insv_serial', side_effect=['CAM_TARGET', 'CAM_OBS']), \
                 patch.object(bt.registry, 'get', return_value=fake_record), \
                 patch.object(bt.board_pnp, 'read_kb4', return_value=kb4), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                 patch.object(bt, '_read_imu_gyro_deg_s', return_value=(target_times, np.zeros(len(target_times)), 0.1)), \
                 patch.object(bt, '_extract_observer_frames', return_value=obs_frames):
                code = calib_cli.main(['base-tag', str(target_video), str(observer_video)])
            self.assertEqual(code, 0)
            default_out = root / 'base_tag_extrinsic.json'
            self.assertTrue(default_out.is_file())
            parsed = gripper_assets.read_base_tag_extrinsic(default_out)
            self.assertEqual(parsed['tag_id'], 5)
            self.assertAlmostEqual(parsed['tag_size_mm'], 13.0)
            np.testing.assert_allclose(np.asarray(parsed['T_camera_base_tag_matrix'])[:3, 3], T_true[:3, 3], atol=5e-4)

            # Reject passing two recordings from the same camera.
            with patch.object(bt.registry, 'read_insv_serial', side_effect=['CAM_SAME', 'CAM_SAME']):
                with self.assertRaisesRegex(ValueError, '不能是同一台相机'):
                    bt.calibrate_from_paths(
                        target_video=target_video,
                        observer_video=observer_video,
                        tag_id=5,
                        base_tag_size_mm=13.0,
                        output_path=root / 'same_err.json',
                    )

    def test_detect_base_tag_id_auto_picks_unique_candidate_and_rejects_ambiguous_or_missing(self):
        from umi.calibration import base_tag as bt

        class _FakePlane(bytes):
            def __new__(cls, arr: np.ndarray):
                obj = super().__new__(cls, arr.tobytes())
                obj.height = arr.shape[0]
                obj.line_size = arr.shape[1]
                return obj

        class _FakeVideoFrame:
            def __init__(self, marker: int):
                self.planes = [_FakePlane(np.full((1920, 3840), marker, dtype=np.uint8))]

        class _FakeContainer:
            def __init__(self, markers: list[int]):
                self.streams = SimpleNamespace(video=[SimpleNamespace(codec_context=SimpleNamespace(skip_frame='DEFAULT'))])
                self._markers = markers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def decode(self, stream):
                del stream
                for m in self._markers:
                    yield _FakeVideoFrame(m)

        # 1. Dominant ID 3 (8 frames vs 0 frames of ID 2) -> picks 3
        with patch.object(bt.av, 'open', return_value=_FakeContainer([3] * 8)), \
             patch.object(bt, 'configure_decoder'), \
             patch.object(bt.PosterDetector, 'detect', side_effect=lambda g: ([(int(g[0, 0]), np.zeros((4, 2)))], None, None)):
            self.assertEqual(bt.detect_base_tag_id(Path('obs.insv'), (2, 3)), 3)

        # 2. Ambiguous: both ID 2 (5 frames) and ID 3 (6 frames) -> raises ValueError
        with patch.object(bt.av, 'open', return_value=_FakeContainer([2] * 5 + [3] * 6)), \
             patch.object(bt, 'configure_decoder'), \
             patch.object(bt.PosterDetector, 'detect', side_effect=lambda g: ([(int(g[0, 0]), np.zeros((4, 2)))], None, None)):
            with self.assertRaisesRegex(ValueError, '同时检出多个候选'):
                bt.detect_base_tag_id(Path('obs.insv'), (2, 3))

        # 3. Missing: zero candidate hits -> raises ValueError
        with patch.object(bt.av, 'open', return_value=_FakeContainer([99] * 6)), \
             patch.object(bt, 'configure_decoder'), \
             patch.object(bt.PosterDetector, 'detect', return_value=([], None, None)):
            with self.assertRaisesRegex(ValueError, '未在观测录像'):
                bt.detect_base_tag_id(Path('obs.insv'), (2, 3))

    def test_imu_auto_identifies_static_target_and_guards_swapped_e_folder(self):
        from umi.calibration import base_tag as bt
        from umi.devices import gripper_assets

        observations, kb4, T_true, _ = self._synthetic_observations(n_frames=24, span_deg=35.0, noise_px=0.1, add_outlier=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gripper_yaml = root / 'gripper.yaml'
            gripper_yaml.write_text(
                'base_tag:\n  size_mm: 13.0\n  ids:\n    left: 7\n    right: 8\n',
                encoding='utf-8',
            )
            tgt_dir = root / 'target_dir'
            obs_dir = root / 'obs_dir'
            tgt_dir.mkdir()
            obs_dir.mkdir()
            static_target = tgt_dir / 'static_target.insv'
            moving_observer = obs_dir / 'moving_observer.insv'
            static_target.write_bytes(b'target')
            moving_observer.write_bytes(b'observer')

            def serial_for(path: Path) -> str:
                return 'CAM_TARGET' if Path(path).name == 'static_target.insv' else 'CAM_OBS'

            def gyro_for(path: Path):
                t = np.linspace(0.0, 10.0, 20)
                if Path(path).name == 'static_target.insv':
                    return t, np.full(20, 0.2), 0.2
                return t, np.full(20, 22.0), 22.0

            fake_record = dict(
                json=str(SAMPLE_CAMERA_JSON),
                calibration_version='front_measured_001',
                intrinsics_source='measured',
                measurement=calibration_assets.read_basalt(SAMPLE_CAMERA_JSON),
            )
            target_times = np.array([obs.time_s for obs in observations])
            target_poses = [obs.T_grid_target_front for obs in observations]
            obs_frames = [(obs.time_s, obs.T_grid_observer, obs.tag_corners_px) for obs in observations]

            # 1. Pass (moving_observer, static_target) in REVERSED order to `base-tag`:
            # IMU auto-swaps them and solves for CAM_TARGET (auto-detected id=7) next to static_target.insv.
            with patch.object(inputs, 'DEFAULT_GRIPPER_CONFIG', gripper_yaml), \
                 patch.object(bt, 'detect_base_tag_id', return_value=7), \
                 patch.object(bt.registry, 'read_insv_serial', side_effect=serial_for), \
                 patch.object(bt.registry, 'get', return_value=fake_record), \
                 patch.object(bt.board_pnp, 'read_kb4', return_value=kb4), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                 patch.object(bt, '_read_imu_gyro_deg_s', side_effect=gyro_for), \
                 patch.object(bt, '_extract_observer_frames', return_value=obs_frames):
                code = calib_cli.main(['base-tag', str(moving_observer), str(static_target)])
            self.assertEqual(code, 0)
            out_json = tgt_dir / 'base_tag_extrinsic.json'
            self.assertTrue(out_json.is_file())
            parsed = gripper_assets.read_base_tag_extrinsic(out_json)
            self.assertEqual(parsed['camera_serial'], 'CAM_TARGET')
            self.assertEqual(parsed['tag_id'], 7)
            np.testing.assert_allclose(np.asarray(parsed['T_camera_base_tag_matrix'])[:3, 3], T_true[:3, 3], atol=5e-4)

            # 2. Putting this same pair into CAM_OBS's front/E/ triggers swapped-hand guard.
            req = CalibrationRequest(folder=root / 'front', recordings=None, output=root / 'out', tag_size_mm=24.0, lens='front')
            with patch.object(inputs, 'DEFAULT_GRIPPER_CONFIG', gripper_yaml), \
                 patch.object(registry, 'read_insv_serial', side_effect=serial_for), \
                 patch.object(bt, '_read_imu_gyro_deg_s', side_effect=gyro_for):
                with self.assertRaisesRegex(ValueError, '疑似放反了左右手录像'):
                    inputs._prepare_base_tag_inputs((moving_observer, static_target), camera_serial='CAM_OBS', request=req)

            # 3. When observer has not installed a 1920 front calibration yet, E is deferred gracefully (returns None)
            #    so A/B/C/D runs without deadlock and without moving front/E/.
            with patch.object(inputs, 'DEFAULT_GRIPPER_CONFIG', gripper_yaml), \
                 patch.object(registry, 'read_insv_serial', side_effect=serial_for), \
                 patch.object(bt, '_read_imu_gyro_deg_s', side_effect=gyro_for), \
                 patch.object(registry, 'get', side_effect=calibration_assets.CalibrationError('需要 1920x1920')):
                deferred = inputs._prepare_base_tag_inputs(
                    (static_target, moving_observer), camera_serial='CAM_TARGET', request=req
                )
            self.assertIsNone(deferred)

            # 4. Passing a single E/ directory to `base-tag` auto-discovers the 2 videos and IMU-identifies roles.
            e_dir = root / 'front_E'
            e_dir.mkdir()
            (e_dir / '00_moving_observer.insv').write_bytes(b'obs')
            (e_dir / '99_static_target.insv').write_bytes(b'tgt')

            def dir_serial(path: Path) -> str:
                return 'CAM_TARGET' if 'static_target' in Path(path).name else 'CAM_OBS'

            def dir_gyro(path: Path):
                t = np.linspace(0.0, 10.0, 20)
                if 'static_target' in Path(path).name:
                    return t, np.full(20, 0.2), 0.2
                return t, np.full(20, 20.0), 20.0

            with patch.object(inputs, 'DEFAULT_GRIPPER_CONFIG', gripper_yaml), \
                 patch.object(bt, 'detect_base_tag_id', return_value=7), \
                 patch.object(bt.registry, 'read_insv_serial', side_effect=dir_serial), \
                 patch.object(bt.registry, 'get', return_value=fake_record), \
                 patch.object(bt.board_pnp, 'read_kb4', return_value=kb4), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                 patch.object(bt, '_read_imu_gyro_deg_s', side_effect=dir_gyro), \
                 patch.object(bt, '_extract_observer_frames', return_value=obs_frames):
                code = calib_cli.main(['base-tag', str(e_dir)])
            self.assertEqual(code, 0)
            self.assertTrue((e_dir / 'base_tag_extrinsic.json').is_file())

    def test_static_target_pose_filter_drops_button_shake_and_mid_bump(self):
        from umi.calibration import base_tag as bt

        times = np.linspace(0.0, 10.0, 21)  # 0.5 s spacing
        clean_pose = np.eye(4, dtype=float)
        clean_pose[:3, 3] = np.array([0.1, -0.2, 0.35])
        shaky_pose = np.eye(4, dtype=float)
        shaky_pose[:3, 3] = np.array([0.12, -0.2, 0.35])  # 20 mm button/bump glitch

        poses = []
        for t in times:
            if t < 1.4 or t > 8.6 or abs(t - 5.0) < 0.01:
                poses.append(shaky_pose.copy())
            else:
                poses.append(clean_pose.copy())

        imu_t = np.linspace(0.0, 10.0, 1001)
        imu_gyro = np.full_like(imu_t, 0.25)
        imu_gyro[(imu_t < 1.2) | (imu_t > 8.8)] = 15.0
        imu_gyro[np.abs(imu_t - 5.0) <= 0.1] = 8.0
        imu_info = (imu_t, imu_gyro, 0.3)

        kept = bt._select_static_target_poses(times, poses, imu_info)
        pose, std_m = bt.aggregate_static_pose(kept)
        # Edge frames (<1.5s, >8.5s) and mid bump at t=5.0s must all be dropped.
        self.assertEqual(len(kept), 14)
        self.assertLess(std_m, 1e-9)
        np.testing.assert_allclose(pose[:3, 3], clean_pose[:3, 3], atol=1e-9)

    def test_device_inventory_handles_intact_archived_1440_vs_active_and_tampered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_root = root / 'registry'
            (reg_root / 'cameras').mkdir(parents=True)
            (reg_root / 'index.json').write_text(json.dumps({
                'kind': 'umi_device_registry', 'version': 3, 'devices': {},
            }), encoding='utf-8')

            # Build an intact legacy 1440 version directly on disk.
            legacy_raw = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            legacy_raw['value0']['resolution'] = [[1440, 1440]]
            legacy_raw['value0']['intrinsics'][0]['intrinsics']['cx'] -= 240.0
            legacy_raw['value0']['intrinsics'][0]['intrinsics']['cy'] -= 240.0
            legacy_dir = reg_root / 'cameras/CAM_LEGACY/calibrations/front/measured/front_measured_legacy1440'
            (legacy_dir / 'bundle').mkdir(parents=True)
            legacy_cal = legacy_dir / 'bundle/calibration.json'
            legacy_cal.write_text(json.dumps(legacy_raw), encoding='utf-8')
            legacy_cal_sha = artifact_identity.file_hash(legacy_cal)
            legacy_meta = legacy_dir / 'bundle/manifest.json'
            legacy_meta.write_text(json.dumps({
                'kind': 'umi_camera_calibration_result', 'schema_version': 3,
                'camera_serial': 'CAM_LEGACY', 'lens': 'front', 'camera_model': 'kb4',
                'resolution': [1440, 1440], 'provenance': {'intrinsics_source': 'measured'},
                'files': {'calibration.json': legacy_cal_sha},
            }), encoding='utf-8')
            (legacy_dir / 'manifest.json').write_text(json.dumps({
                'version': 'front_measured_legacy1440',
                'kind': 'umi_camera_calibration', 'serial': 'CAM_LEGACY',
                'lens': 'front', 'intrinsics_source': 'measured',
                'assets': {
                    'bundle/calibration.json': legacy_cal_sha,
                    'bundle/manifest.json': artifact_identity.file_hash(legacy_meta),
                },
            }), encoding='utf-8')

            with patch.multiple(registry, ROOT=reg_root, INDEX=reg_root / 'index.json', CAMERAS=reg_root / 'cameras'):
                # 1. While active pointer still references 1440, inventory MUST fail.
                registry.save_index({
                    'kind': 'umi_device_registry', 'version': 3,
                    'devices': {
                        'CAM_LEGACY': {
                            'serial': 'CAM_LEGACY', 'status': 'active',
                            'calibration': 'front_measured_legacy1440',
                            'calibration_sources': {'measured': 'front_measured_legacy1440'},
                        },
                    },
                })
                self.assertFalse(inventory.device_inventory()[0]['ok'])

                # 2. After installing a 1920 version, the intact archived 1440 no longer blocks ok.
                fresh_bundle = root / 'fresh_1920'
                calibration_assets.make_result(
                    SAMPLE_CAMERA_JSON,
                    fresh_bundle,
                    provenance=dict(camera_serial='CAM_LEGACY', lens='front', intrinsics_source='measured'),
                )
                registry.register('CAM_LEGACY', fresh_bundle, status='active', note='upgraded 1920')
                status = inventory.device_inventory()[0]
                self.assertTrue(status['ok'])
                archived_rows = [row for row in status['versions'] if row['version'] == 'front_measured_legacy1440']
                self.assertEqual(len(archived_rows), 1)
                self.assertTrue(archived_rows[0].get('legacy_resolution'))

                # 3. Tampering with the archived 1440 file MUST still fail inventory.
                legacy_cal.write_text('{}', encoding='utf-8')
                self.assertFalse(inventory.device_inventory()[0]['ok'])

    def test_base_tag_cli_accepts_tag_size_mm_and_workers_and_rejects_invalid(self):
        from umi.calibration import base_tag as bt

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_video = root / 'target.insv'
            observer_video = root / 'observer.insv'
            target_video.write_bytes(b't')
            observer_video.write_bytes(b'o')

            captured: dict = {}

            def fake_calibrate(**kwargs):
                captured.update(kwargs)
                return {'camera_serial': 'CAM_T'}, {'status': 'PASS'}

            with patch.object(bt, 'identify_static_target_role', return_value=(target_video, observer_video, False, (0.1, 1.5))), \
                    patch.object(bt, 'calibrate_from_paths', side_effect=fake_calibrate):
                rc = calib_cli.main([
                    'base-tag', str(target_video), str(observer_video),
                    '--tag-id', '7', '--base-tag-size-mm', '14.5',
                    '--tag-size-mm', '36.0', '--workers', '2',
                ])
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(captured['grid_tag_size_mm'], 36.0)
            self.assertEqual(captured['workers'], 2)

            for bad_args in (
                ['base-tag', str(target_video), str(observer_video), '--tag-size-mm', '0'],
                ['base-tag', str(target_video), str(observer_video), '--tag-size-mm', 'nan'],
                ['base-tag', str(target_video), str(observer_video), '--workers', '0'],
            ):
                with self.subTest(bad_args=bad_args):
                    self.assertEqual(calib_cli.main(bad_args), 2)

    def test_dynamic_mode_rejects_audio_sync_failure_and_records_sync_and_toff_provenance(self):
        from types import SimpleNamespace
        from scipy.spatial.transform import Rotation
        from umi.calibration import base_tag as bt
        from umi.perception.audio.media import AudioSyncError

        kb4 = bt.board_pnp.read_kb4(SAMPLE_CAMERA_JSON)
        T_true = np.eye(4)
        T_true[:3, 3] = np.array([0.0, -0.05, 0.08])
        tag_size_mm = 13.0
        half = (tag_size_mm / 1000.0) / 2.0
        tag_pts = np.array([[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]], dtype=float)
        grid_pts = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0]], dtype=float)

        # Two cameras co-moving uniformly at 0.1 m/s along +X, true offset 200 ms.
        other_started_later_s = 0.20
        target_times = np.linspace(0.0, 5.0, 201)
        target_poses = []
        for t in target_times:
            T_bg = np.eye(4)
            T_bg[:3, 3] = np.array([-0.1 * t, 0.0, 0.45])
            target_poses.append(T_bg)

        obs_times = np.linspace(0.4, 3.6, 32)
        obs_frames = []
        for idx, t_obs in enumerate(obs_times):
            t_tgt = t_obs - other_started_later_s
            T_grid_tgt = np.eye(4)
            T_grid_tgt[:3, 3] = np.array([-0.1 * t_tgt, 0.0, 0.45])
            tilt = Rotation.from_euler('xy', [10.0 * np.sin(0.5 * idx), 12.0 * np.cos(0.4 * idx)], degrees=True).as_matrix()
            T_grid_obs = np.eye(4)
            T_grid_obs[:3, :3] = tilt
            T_grid_obs[:3, 3] = np.array([-0.1 * t_tgt + 0.03 * np.sin(idx), 0.03 * np.cos(idx), 0.30])
            T_obs_cam = np.linalg.inv(T_grid_obs) @ T_grid_tgt
            pts_obs = ((T_obs_cam @ T_true)[:3, :3] @ tag_pts.T).T + (T_obs_cam @ T_true)[:3, 3]
            corners_px = kb4.project(pts_obs)
            obs_frames.append((t_obs, T_grid_obs, corners_px))
        _ = grid_pts

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_video = root / 'target.insv'
            observer_video = root / 'observer.insv'
            target_video.write_bytes(b'target')
            observer_video.write_bytes(b'observer')

            def run_with_toff(target_toff_ns: int, obs_toff_ns: int, *, fail_audio: bool, suffix: str):
                base_doc = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
                tgt_doc = json.loads(json.dumps(base_doc))
                tgt_doc['value0']['cam_time_offset_ns'] = target_toff_ns
                obs_doc = json.loads(json.dumps(base_doc))
                obs_doc['value0']['cam_time_offset_ns'] = obs_toff_ns
                tgt_json = root / f'cal_t_{suffix}.json'
                obs_json = root / f'cal_o_{suffix}.json'
                tgt_json.write_text(json.dumps(tgt_doc), encoding='utf-8')
                obs_json.write_text(json.dumps(obs_doc), encoding='utf-8')
                rec_t = dict(json=str(tgt_json), calibration_version='f1', intrinsics_source='measured', measurement=calibration_assets.read_basalt(tgt_json))
                rec_o = dict(json=str(obs_json), calibration_version='f2', intrinsics_source='measured', measurement=calibration_assets.read_basalt(obs_json))
                out_json = root / f'dyn_{suffix}.json'
                sync_ctx = (
                    patch.object(bt.kiwi.RecordingPair, 'read', side_effect=AudioSyncError('no audio peak'))
                    if fail_audio
                    else patch.object(
                        bt.kiwi.RecordingPair, 'read',
                        return_value=SimpleNamespace(estimate=lambda: SimpleNamespace(other_started_later_s=other_started_later_s, method='kiwi', peak_ratio=9.5)),
                    )
                )
                with patch.object(bt.registry, 'read_insv_serial', side_effect=['CAM_TARGET', 'CAM_OBS']), \
                     patch.object(bt.registry, 'get', side_effect=[rec_t, rec_o]), \
                     patch.object(bt.board_pnp, 'read_kb4', return_value=kb4), \
                     patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                     patch.object(bt, '_read_imu_gyro_deg_s', return_value=(target_times, np.full(len(target_times), 5.0), 5.0)), \
                     patch.object(bt, '_extract_observer_frames', return_value=obs_frames), \
                     sync_ctx:
                    return bt.calibrate_from_paths(
                        target_video=target_video,
                        observer_video=observer_video,
                        tag_id=3,
                        base_tag_size_mm=tag_size_mm,
                        grid_tag_size_mm=24.0,
                        target_calib_path=tgt_json,
                        observer_calib_path=obs_json,
                        output_path=out_json,
                    )

            # 1. Uniform co-moving target with audio sync failure MUST raise instead of falling back to offset=0!
            with self.assertRaisesRegex(ValueError, '拒绝回退|音频时间同步失败'):
                run_with_toff(4_000_000, 4_000_000, fail_audio=True, suffix='fail')
            self.assertFalse((root / 'dyn_fail.json').exists())

            # 2. Equal offsets (4ms / 4ms) succeed with zero cam_toff_diff_s and full provenance.
            doc_eq, rep_eq = run_with_toff(4_000_000, 4_000_000, fail_audio=False, suffix='44')
            prov_eq = doc_eq['provenance']
            self.assertEqual(prov_eq['sync_mode'], 'kiwi')
            self.assertFalse(prov_eq['sync_degraded'])
            self.assertFalse(prov_eq['target_static'])
            self.assertAlmostEqual(prov_eq['sync_offset_s'], -other_started_later_s)
            self.assertAlmostEqual(prov_eq['cam_toff_diff_s'], 0.0)
            self.assertAlmostEqual(prov_eq['sync_quality']['peak_ratio'], 9.5)
            np.testing.assert_allclose(np.asarray(doc_eq['T_camera_base_tag']['t_m']), T_true[:3, 3], atol=1e-4)

            # 3. Different camera IMU offsets (4ms vs 7ms) record exact cam_toff_diff_s (+3 ms).
            doc_diff, _ = run_with_toff(4_000_000, 7_000_000, fail_audio=False, suffix='47')
            self.assertAlmostEqual(doc_diff['provenance']['cam_toff_diff_s'], 0.003)



