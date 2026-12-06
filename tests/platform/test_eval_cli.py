"""双板光心精度评测函数与 umi-eval CLI 单元测试。"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from umi import evaluation
from umi.apps import eval as eval_cli
from umi.core.geometry import poster_plane_frame_transform
from umi.infra import provenance
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.store.task_results import SCENE_RESULT_VERSION


def _se3_series(times: np.ndarray, *, radius: float = 0.25) -> np.ndarray:
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, 3] = np.column_stack([
        radius * np.cos(0.4 * times),
        radius * np.sin(0.4 * times),
        0.15 * np.sin(0.8 * times) + 0.5,
    ])
    angles = 0.25 * np.column_stack([np.sin(times), np.cos(0.5 * times), 0.3 * times])
    poses[:, :3, :3] = Rotation.from_rotvec(angles).as_matrix()
    return poses


class BoardReferenceTests(unittest.TestCase):
    def test_reads_npz_variants_and_jsonl_with_tag_filter(self):
        times = np.array([0.0, 0.5, 1.0, 1.5])
        poses = _se3_series(times)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            npz_primary = root / 'ref1.npz'
            np.savez(npz_primary, times=times, T_board_camera=poses)
            out_t, out_p = evaluation.read_board_reference(npz_primary)
            np.testing.assert_allclose(out_t, times)
            np.testing.assert_allclose(out_p, poses)

            npz_alt = root / 'ref2.npz'
            np.savez(npz_alt, t=times, poses=poses)
            out_t2, out_p2 = evaluation.read_board_reference(npz_alt)
            np.testing.assert_allclose(out_t2, times)
            np.testing.assert_allclose(out_p2, poses)

            jsonl = root / 'ref.jsonl'
            rows = [
                dict(t=0.0, n_tags=8, T=poses[0].tolist()),
                dict(t=0.5, n_tags=12, T=poses[1].tolist()),
                dict(t=1.0, n_tags=15, T=None),
                dict(t=1.5, n_tags=18, T=poses[3].tolist()),
            ]
            jsonl.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            out_t3, out_p3 = evaluation.read_board_reference(jsonl, min_tags=12)
            np.testing.assert_allclose(out_t3, times[[1, 3]])
            np.testing.assert_allclose(out_p3, poses[[1, 3]])

    def test_rejects_non_increasing_or_empty_reference(self):
        times = np.array([0.0, 1.0, 1.0])
        poses = _se3_series(times)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bad_npz = root / 'bad.npz'
            np.savez(bad_npz, times=times, T_board_camera=poses)
            with self.assertRaises(ValueError):
                evaluation.read_board_reference(bad_npz)

            empty_jsonl = root / 'empty.jsonl'
            empty_jsonl.write_text(json.dumps(dict(t=0.0, n_tags=5, T=poses[0].tolist())) + '\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                evaluation.read_board_reference(empty_jsonl, min_tags=12)


class OpticalCenterScoringTests(unittest.TestCase):
    def test_exact_rigid_transform_yields_zero_error(self):
        ref_t = np.linspace(0.0, 15.0, 151)
        ref_poses = _se3_series(ref_t)
        rigid = np.eye(4)
        rigid[:3, :3] = Rotation.from_euler('xyz', [18.0, -32.0, 110.0], degrees=True).as_matrix()
        rigid[:3, 3] = np.array([1.2, -0.7, 0.45])
        pred_poses = np.linalg.inv(rigid) @ ref_poses

        result = evaluation.score_optical_center_trajectory(ref_t, ref_poses, ref_t, pred_poses)
        self.assertLess(result['optical_center_mm']['maximum'], 1e-9)
        self.assertLess(result['rotation_deg']['maximum'], 1e-9)
        self.assertLess(result['full_sequence']['se3_rmse_mm'], 1e-9)
        self.assertAlmostEqual(result['full_sequence']['scale_ref_over_pred'], 1.0, places=9)

    def test_detects_known_translation_rotation_and_scale_drift(self):
        ref_t = np.linspace(0.0, 12.0, 121)
        ref_poses = _se3_series(ref_t)
        pred_poses = ref_poses.copy()
        late = ref_t >= 5.0
        # Add +3 mm X shift and 2.5 deg yaw rotation on late scoring frames.
        pred_poses[late, 0, 3] += 0.003
        yaw_err = Rotation.from_euler('z', 2.5, degrees=True).as_matrix()
        pred_poses[late, :3, :3] = yaw_err @ pred_poses[late, :3, :3]

        result = evaluation.score_optical_center_trajectory(ref_t, ref_poses, ref_t, pred_poses, align_window_s=5.0)
        self.assertAlmostEqual(result['optical_center_mm']['rmse'], 3.0, places=4)
        self.assertAlmostEqual(result['optical_center_mm']['p95'], 3.0, places=4)
        self.assertAlmostEqual(result['optical_center_mm']['maximum'], 3.0, places=4)
        self.assertAlmostEqual(result['rotation_deg']['rmse'], 2.5, places=4)

        scaled_poses = ref_poses.copy()
        scaled_poses[:, :3, 3] *= 0.8
        scaled = evaluation.score_optical_center_trajectory(ref_t, ref_poses, ref_t, scaled_poses)
        self.assertAlmostEqual(scaled['full_sequence']['scale_ref_over_pred'], 1.25, places=4)
        self.assertGreater(scaled['full_sequence']['se3_rmse_mm'], 20.0)
        self.assertLess(scaled['full_sequence']['sim3_rmse_mm'], 1e-8)

    def test_falls_back_to_relative_window_when_reference_starts_late(self):
        ref_t = np.linspace(12.0, 24.0, 61)
        ref_poses = _se3_series(ref_t)
        result = evaluation.score_optical_center_trajectory(ref_t, ref_poses, ref_t, ref_poses, align_window_s=5.0)
        self.assertGreaterEqual(result['alignment_frames'], 3)
        self.assertEqual(result['scoring_frames'], len(ref_t) - result['alignment_frames'])
        self.assertLess(result['optical_center_mm']['maximum'], 1e-9)

    def test_load_published_camera_trajectory_recovers_optical_center_with_extra_columns(self):
        times = np.linspace(0.0, 2.0, 21)
        cam_poses = _se3_series(times)
        t_cam_flange = np.eye(4)
        t_cam_flange[:3, :3] = Rotation.from_euler('xyz', [5.0, -10.0, 15.0], degrees=True).as_matrix()
        t_cam_flange[:3, 3] = np.array([0.01, -0.02, 0.08])
        flange_poses = cam_poses @ t_cam_flange

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / '.pipeline/tasks/take_001/runs/r1'
            published = run / 'published'
            data_dir = published / 'left'
            evidence = run / 'evidence'
            data_dir.mkdir(parents=True)
            front_json = evidence / 'devices/CAM1/front.json'
            front_json.parent.mkdir(parents=True)
            front_json.write_text('{"id": 1}\n', encoding='utf-8')

            csv_path = data_dir / 'trajectory.csv'
            with csv_path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['row', 't_video_s', 't_episode_s', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'gripper_distance_mm'])
                quats = Rotation.from_matrix(flange_poses[:, :3, :3]).as_quat()
                for idx, (t_s, pose, quat) in enumerate(zip(times, flange_poses, quats)):
                    writer.writerow([idx, f'{t_s:.6f}', f'{t_s:.6f}', pose[0, 3], pose[1, 3], pose[2, 3],
                                     quat[0], quat[1], quat[2], quat[3], 42.0])

            manifest = dict(
                kind='umi_scene_episode',
                schema_version=SCENE_RESULT_VERSION,
                status='ok',
                scene_name='eval_scene',
                kit=dict(arms=dict(left=dict(serial='CAM1'))),
                arms=dict(left='left'),
                coordinates=dict(
                    frame_id='poster:abc',
                    scope='task_poster',
                    backend='poster_vio',
                    source_map=None,
                    T_output_map=None,
                    T_output_board=poster_plane_frame_transform((1.0, 1.5)).tolist(),
                    axes='poster_plane',
                    units='metres',
                ),
                routing=dict(requested_mode='poster_vio', attempts=[dict(backend='poster_vio', status='succeeded')]),
                arm_results=dict(
                    left=dict(
                        T_camera_flange=dict(
                            R_rows=t_cam_flange[:3, :3].tolist(),
                            t_m=t_cam_flange[:3, 3].tolist(),
                        ),
                        fusion=dict(
                            environment_poster=dict(status='fused'),
                            scene_map_priors_used=False,
                        ),
                    )
                ),
                assets={'left/trajectory.csv': provenance.file_hash(csv_path)},
                evidence_assets={'devices/CAM1/front.json': provenance.file_hash(front_json)},
            )
            write_json(published / 'episode.json', manifest)

            loaded_t, loaded_cam, meta = evaluation.load_published_camera_trajectory(published, 'left')
            np.testing.assert_allclose(loaded_t, times, atol=1e-6)
            np.testing.assert_allclose(loaded_cam, cam_poses, atol=1e-6)
            self.assertEqual(meta['backend'], 'poster_vio')
            self.assertEqual(meta['front_calibration_sha256'], provenance.file_hash(front_json))


class EvalCliTests(unittest.TestCase):
    def test_variant_resolution(self):
        self.assertEqual(eval_cli._resolve_variants(['poster_vio']), ('poster_vio',))
        self.assertEqual(eval_cli._resolve_variants(['all', 'poster_independent']),
                         ('poster_vio', 'poster_independent'))

    def test_auto_kit_selection_prefers_measured_rear_and_rejects_ambiguity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            kits = root / 'kits'
            for name, rear_a, rear_b in (('kit_a', 'factory', None), ('kit_b', 'measured', None)):
                kit_dir = kits / name
                kit_dir.mkdir(parents=True)
                write_yaml(
                    kit_dir / 'kit.yaml',
                    {
                        'arms': {
                            'left': {
                                'serial': 'CAM_SER',
                                'intrinsics': {'front': 'measured', 'rear': rear_a},
                                'gripper': {'flange_camera': '../shared/flange_camera.json'},
                            }
                        }
                    },
                )
            kit_payload = {
                'id': 'kit_b',
                'arms': {
                    'left': {
                        'serial': 'CAM_SER',
                        'calibration': 'front_measured_1',
                        'intrinsics_source': 'measured',
                        'rear_intrinsics_source': 'measured',
                        'rear_calibration': 'rear_measured_1',
                    }
                },
            }
            with patch.object(eval_cli.collection_kit, 'read_kit', return_value=kit_payload) as read_kit_mock, \
                 patch.object(eval_cli.registry, 'get', return_value={'json': '/tmp/front.json'}):
                resolved = eval_cli._resolve_kit_and_arm('CAM_SER', kits_root=kits)
            self.assertEqual(resolved['kit'], 'kit_b')
            self.assertEqual(resolved['arm'], 'left')
            read_kit_mock.assert_called_once_with('kit_b')

            # If two kits both use rear: factory, auto-matching must ask user to disambiguate.
            write_yaml(
                kits / 'kit_b/kit.yaml',
                {
                    'arms': {
                        'left': {
                            'serial': 'CAM_SER',
                            'intrinsics': {'front': 'measured', 'rear': 'factory'},
                            'gripper': {'flange_camera': '../shared/flange_camera.json'},
                        }
                    }
                },
            )
            with self.assertRaises(ValueError):
                eval_cli._resolve_kit_and_arm('CAM_SER', kits_root=kits)
            with patch.object(eval_cli.collection_kit, 'read_kit', return_value=kit_payload), \
                 patch.object(eval_cli.registry, 'get', return_value={'json': '/tmp/front.json'}):
                explicit = eval_cli._resolve_kit_and_arm('CAM_SER', kit_name='kit_a', arm_name='left', kits_root=kits)
            self.assertEqual(explicit['kit'], 'kit_a')

    def test_prepare_variant_batch_hardlinks_recording_and_keeps_expert_config(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / 'clip.insv'
            video.write_bytes(b'insv-bytes')
            expert = root / 'expert.yaml'
            write_yaml(expert, {'backends': {'poster_vio': {'culling': {'maximum_rounds': 4}}}})
            out_dir = root / 'eval_out'
            layout = root / 'poster.json'
            layout.write_text('{}', encoding='utf-8')

            with patch.object(eval_cli.SceneOverrides, 'load', side_effect=lambda p: p) as load_mock:
                batch_dir, overrides = eval_cli._prepare_variant_batch(
                    'poster_vio',
                    video,
                    out_dir=out_dir,
                    kit_name='kit_001',
                    arm='left',
                    layout_path=layout,
                    expert_config=expert,
                )
            self.assertTrue(load_mock.called)
            self.assertEqual(overrides, out_dir / 'runs/poster_vio/expert_config.yaml')
            linked = batch_dir / 'take_001/left/clip.insv'
            self.assertTrue(linked.is_file() and not linked.is_symlink())
            self.assertEqual(os.stat(linked).st_ino, os.stat(video).st_ino)

            collection = read_yaml(batch_dir / 'collection.yaml')
            self.assertEqual(collection['processing']['backend']['mode'], 'poster_vio')
            overlay = read_yaml(overrides)
            self.assertEqual(overlay['backends']['poster_vio']['culling']['maximum_rounds'], 4)

    def test_dry_run_and_end_to_end_scoring_report(self):
        ref_t = np.linspace(0.0, 12.0, 61)
        ref_poses = _se3_series(ref_t)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / 'dual.insv'
            video.write_bytes(b'dummy-insv')
            ref_file = root / 'ref.npz'
            np.savez(ref_file, times=ref_t, T_board_camera=ref_poses)
            out_dir = root / 'out'
            fake_front = root / 'front.json'
            fake_front.write_text('{}', encoding='utf-8')
            fake_layout = root / 'poster.json'
            fake_layout.write_text('{}', encoding='utf-8')
            selection = dict(
                serial='CAM1',
                kit='kit_001',
                arm='left',
                front_calibration=fake_front,
                front_calibration_version='v1',
                intrinsics_source='measured',
                rear_intrinsics_source='measured',
                rear_calibration_version='r1',
            )

            with patch.object(eval_cli.poster_layout_loader, 'load'), \
                 patch.object(eval_cli.registry, 'read_insv_serial', return_value='CAM1'), \
                 patch.object(eval_cli, '_resolve_kit_and_arm', return_value=selection):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                    code = eval_cli.main([
                        str(video), '--poster-layout', str(fake_layout),
                        '--reference', str(ref_file), '--backend', 'poster_vio', 'poster_independent',
                        '--out', str(out_dir), '--dry-run', '--json',
                    ])
                self.assertEqual(code, 0)
                preview = json.loads(stdout.getvalue())
                self.assertEqual(preview['mode'], 'dry_run')
                self.assertEqual(preview['variants'], ['poster_vio', 'poster_independent'])

            def fake_schedule_run(paths, **_kwargs):
                batch = paths[0]
                return [dict(status='failed', error='boom')] if 'poster_vio' == batch.parent.name else [dict(status='ok')]

            with patch.object(eval_cli.poster_layout_loader, 'load'), \
                 patch.object(eval_cli.registry, 'read_insv_serial', return_value='CAM1'), \
                 patch.object(eval_cli, '_resolve_kit_and_arm', return_value=selection), \
                 patch.object(eval_cli.scene_schedule, 'run', side_effect=fake_schedule_run), \
                 patch.object(
                     eval_cli.evaluation,
                     'load_published_camera_trajectory',
                     return_value=(ref_t, ref_poses, dict(result='/tmp/r', backend='poster_independent', frame_id='poster:x', arm='left', front_calibration_sha256='abc')),
                 ):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                    code = eval_cli.main([
                        str(video), '--poster-layout', str(fake_layout),
                        '--reference', str(ref_file), '--backend', 'poster_vio', 'poster_independent',
                        '--out', str(out_dir), '--json',
                    ])
                self.assertEqual(code, 1)
                report = json.loads(stdout.getvalue())
                self.assertEqual(report['runs']['poster_vio']['status'], 'failed')
                self.assertEqual(report['runs']['poster_independent']['status'], 'ok')
                self.assertLess(report['runs']['poster_independent']['accuracy']['optical_center_mm']['rmse'], 1e-9)
                self.assertTrue((out_dir / 'accuracy.json').is_file())

    def test_ensure_board_reference_accepts_kb4_model_dataclass(self):
        from umi.devices.x3.factory_geometry import Kb4Model

        kb4 = Kb4Model(500., 501., 960., 961., 0.08, -0.02, 0.008, -0.002)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / 'clip.insv'
            video.write_bytes(b'video')
            front = root / 'front.json'
            front.write_text('{}', encoding='utf-8')
            out_dir = root / 'out'
            ref_t = np.array([0.0, 0.1, 0.2])
            ref_p = _se3_series(ref_t)
            rows = [(i, float(ref_t[i]), ref_p[i], 16, 0.05) for i in range(len(ref_t))]
            with patch.object(eval_cli.board_pnp, 'read_kb4', return_value=kb4), \
                 patch.object(eval_cli.calibration_inputs, 'load_board', return_value={
                     'tagCols': 6, 'tagRows': 6, 'tagSpacing': 0.3, 'tagSize': 0.024,
                 }), \
                 patch.object(eval_cli, '_MINIMUM_REFERENCE_FRAMES', 3), \
                 patch.object(eval_cli, '_decode_and_solve_reference_frames', return_value=rows):
                times, poses, meta = eval_cli._extract_board_reference(
                    video, front, out_dir=out_dir, ref_hz=10.0, tag_size_mm=24.0,
                    workers=1, force_reference=False, console=eval_cli.Console('评测'),
                )
            np.testing.assert_allclose(times, ref_t)
            np.testing.assert_allclose(poses, ref_p)
            self.assertEqual(meta['source'], 'extracted')
            marker = json.loads((out_dir / 'board_reference.json').read_text(encoding='utf-8'))
            self.assertEqual(marker['inputs']['front_kb4'], [500., 501., 960., 961., 0.08, -0.02, 0.008, -0.002])


