"""标定输入、阶段产物、验收与报告。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tests.fakes.registry import SAMPLE_CAMERA_JSON
from umi.apps import calib as calib_cli
from umi.calibration import workflow as calibration_workflow
from umi.calibration.pipeline.board_detection import GridDetector
from umi.calibration.validation import trajectory
from umi.config import loader as config
from umi.devices import registry
from umi.infra import provenance as artifact_identity
from contextlib import redirect_stdout
from unittest.mock import patch
from scipy.spatial.transform import Rotation
from umi.calibration import acceptance, devices, precheck, reports, result_io
from umi.config import loader


class PrecheckCliTests(unittest.TestCase):
    def test_precheck_cli_readonly_ok_and_fail_exit_codes(self):
        import io
        from contextlib import redirect_stdout
        from umi.apps import calib as calib_cli
        from umi.calibration import precheck

        with tempfile.TemporaryDirectory() as tmp:
            front = Path(tmp) / 'front'
            for idx, stage in enumerate('ABCD'):
                d = front / stage
                d.mkdir(parents=True)
                (d / f'{stage}.insv').write_bytes(f'fake-{stage}-{idx}'.encode())
            before = sorted(p.relative_to(front) for p in front.rglob('*'))

            ok_seg = lambda s: dict(segment=s, status='OK', video=f'{s}.insv', metrics={}, summary='ok', advice=[])
            with patch.object(registry, 'read_insv_serial', return_value='IAQEB2609JPAR3'), \
                    patch.object(precheck, 'check_a_segment', return_value=ok_seg('A')), \
                    patch.object(precheck, 'check_b_segment', return_value=ok_seg('B')), \
                    patch.object(precheck, 'check_c_segment', return_value=ok_seg('C')), \
                    patch.object(precheck, 'check_d_segment', return_value=ok_seg('D')):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = calib_cli.main(['precheck', str(front), '--json'])
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload['overall'], 'OK')
            self.assertEqual(payload['serial'], 'IAQEB2609JPAR3')
            # Must be strictly read-only.
            self.assertEqual(sorted(p.relative_to(front) for p in front.rglob('*')), before)

            fail_d = dict(segment='D', status='FAIL', video='D.insv', metrics={}, summary='no static', advice=['重录'])
            with patch.object(registry, 'read_insv_serial', return_value='IAQEB2609JPAR3'), \
                    patch.object(precheck, 'check_a_segment', return_value=ok_seg('A')), \
                    patch.object(precheck, 'check_b_segment', return_value=ok_seg('B')), \
                    patch.object(precheck, 'check_c_segment', return_value=ok_seg('C')), \
                    patch.object(precheck, 'check_d_segment', return_value=fail_d):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = calib_cli.main(['precheck', str(front), '--json'])
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(buf.getvalue())['overall'], 'FAIL')

    def test_precheck_mixup_guardrails_catch_duplicates_and_swapped_segments(self):
        from umi.calibration import precheck

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b, c, d = (root / f'{s}.insv' for s in 'ABCD')
            a.write_bytes(b'same-data')
            b.write_bytes(b'same-data')
            c.write_bytes(b'c-data')
            d.write_bytes(b'd-data')
            found = dict(A=a, B=b, C=c, D=d)
            results = [
                dict(segment='A', status='OK', metrics=dict(visible_frames=50, duration_s=40.0, gyro_norm_p95_rad_s=2.1)),
                dict(segment='B', status='OK', metrics=dict(valid_frames=50, duration_s=40.0, gyro_norm_p95_rad_s=0.15)),
                dict(segment='C', status='OK', metrics=dict(duration_s=30.0, gyro_norm_p95_rad_s=1.0)),
                dict(segment='D', status='FAIL', metrics=dict(duration_s=45.0, qualifying_windows=0)),
            ]
            alerts = precheck.check_segment_mixups(found, results)
            codes = {item['code']: item['status'] for item in alerts}
            self.assertEqual(codes.get('mixup.duplicate_recording'), 'FAIL')
            self.assertEqual(codes.get('mixup.b_d_swapped'), 'FAIL')
            self.assertEqual(codes.get('mixup.a_b_swapped'), 'WARN')

    def test_session_batch_orchestration_runs_fronts_then_deferred_base_tag_then_rears(self):
        from umi.apps import calib as calib_cli
        from umi.calibration import workflow as calibration_workflow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cam1 = root / 'CAM1/20261203'
            cam2 = root / 'CAM2/20261203'
            for cam in (cam1, cam2):
                (cam / 'front/E').mkdir(parents=True)
                (cam / 'rear').mkdir(parents=True)

            # --out must be rejected when multiple targets are expanded.
            self.assertEqual(calib_cli.main(['run', str(cam1), '--out', str(root / 'out')]), 2)

            calls = []

            def fake_run(request, *, defer_install=False):
                calls.append((
                    'run',
                    request.folder.parent.parent.name,
                    request.lens,
                    defer_install,
                ))
                return 0

            def fake_pair(front_out, rear_out, *, config_path=None):
                calls.append(('pair', front_out.parent.parent.parent.name))
                return 0

            def fake_install(output_dir):
                calls.append(('install', output_dir.parent.parent.parent.name, output_dir.parent.name))
                return 0

            def fake_deferred(front_dir, request):
                return (front_dir / 'E') if front_dir == cam1 / 'front' else None

            def fake_base_tag(bt_args):
                calls.append(('base-tag', bt_args.inputs[0].parent.parent.parent.name, 'E'))
                return 0

            with patch.object(calibration_workflow, 'run', side_effect=fake_run), \
                    patch.object(calibration_workflow, 'evaluate_pair', side_effect=fake_pair), \
                    patch.object(devices, 'install', side_effect=fake_install), \
                    patch.object(calib_cli, '_needs_deferred_base_tag', side_effect=fake_deferred), \
                    patch.object(calib_cli, '_run_base_tag_calibration', side_effect=fake_base_tag):
                code = calib_cli.main(['run', str(cam1), str(cam2), '--install'], parallel=False)
            self.assertEqual(code, 0)
            self.assertEqual(set(calls[:2]), {('run', 'CAM1', 'front', True), ('run', 'CAM1', 'rear', True)})
            self.assertEqual(set(calls[2:4]), {('run', 'CAM2', 'front', True), ('run', 'CAM2', 'rear', True)})
            self.assertEqual(calls[4:], [
                ('pair', 'CAM1'),
                ('pair', 'CAM2'),
                ('install', 'CAM1', 'front'),
                ('install', 'CAM2', 'front'),
                ('base-tag', 'CAM1', 'E'),
                ('install', 'CAM1', 'rear'),
                ('install', 'CAM2', 'rear'),
            ])

            # If paired cross-lens evaluation fails for CAM1, neither CAM1/front nor CAM1/rear installs.
            calls.clear()

            def fail_cam1_pair(front_out, rear_out, *, config_path=None):
                cam_name = front_out.parent.parent.parent.name
                calls.append(('pair', cam_name))
                return 1 if cam_name == 'CAM1' else 0

            with patch.object(calibration_workflow, 'run', side_effect=fake_run), \
                    patch.object(calibration_workflow, 'evaluate_pair', side_effect=fail_cam1_pair), \
                    patch.object(devices, 'install', side_effect=fake_install), \
                    patch.object(calib_cli, '_needs_deferred_base_tag', return_value=None):
                code = calib_cli.main(['run', str(cam1), str(cam2), '--install'], parallel=False)
            self.assertEqual(code, 1)
            self.assertEqual(set(calls[:2]), {('run', 'CAM1', 'front', True), ('run', 'CAM1', 'rear', True)})
            self.assertEqual(set(calls[2:4]), {('run', 'CAM2', 'front', True), ('run', 'CAM2', 'rear', True)})
            self.assertEqual(calls[4:], [
                ('pair', 'CAM1'),
                ('pair', 'CAM2'),
                ('install', 'CAM2', 'front'),
                ('install', 'CAM2', 'rear'),
            ])

            # If cam1/front fails during parallel front+rear run, paired evaluation and install are skipped.
            calls.clear()

            def fail_cam1_front(request, *, defer_install=False):
                calls.append((request.folder.parent.parent.name, request.lens))
                return 1 if request.folder == cam1 / 'front' else 0

            with patch.object(calibration_workflow, 'run', side_effect=fail_cam1_front), \
                    patch.object(calibration_workflow, 'evaluate_pair', side_effect=fake_pair) as pair_mock:
                code = calib_cli.main(['run', str(cam1)], parallel=False)
            self.assertEqual(code, 1)
            self.assertEqual(set(calls), {('CAM1', 'front'), ('CAM1', 'rear')})
            pair_mock.assert_not_called()

            # Paired front+rear MUST genuinely overlap in flight (never submit().result() sequentially).
            import threading
            from concurrent.futures import ThreadPoolExecutor

            barrier = threading.Barrier(2, timeout=3.0)

            def concurrent_run(request, *args, **kwargs):
                barrier.wait()
                return 0

            with patch.object(calibration_workflow, 'run', side_effect=concurrent_run), \
                    patch.object(calibration_workflow, 'evaluate_pair', return_value=0), \
                    patch.object(calib_cli, '_needs_deferred_base_tag', return_value=None):
                self.assertEqual(calib_cli.main(['run', str(cam1)], parallel=False), 0)

            barrier.reset()
            with patch.object(calib_cli, 'ProcessPoolExecutor', side_effect=lambda max_workers, mp_context=None: ThreadPoolExecutor(max_workers=max_workers)), \
                    patch.object(calib_cli, '_run_lens_worker', side_effect=concurrent_run), \
                    patch.object(calibration_workflow, 'evaluate_pair', return_value=0), \
                    patch.object(calib_cli, '_needs_deferred_base_tag', return_value=None):
                self.assertEqual(calib_cli.main(['run', str(cam1)], parallel=True), 0)

    def test_evaluate_pair_updates_both_reports_and_blocks_severe_time_offset_mismatch(self):
        from scipy.spatial.transform import Rotation
        from umi.calibration import result_io, workflow as calibration_workflow
        from umi.devices import calibration_assets

        def write_candidate(out_dir: Path, *, lens: str, p_vec, q_xyzw, toff_ns: int):
            (out_dir / 'run' / 'work').mkdir(parents=True, exist_ok=True)
            (out_dir / 'run' / 'logs').mkdir(parents=True, exist_ok=True)
            sample = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            t_ic = sample['value0']['T_imu_cam'][0]
            t_ic.update(px=p_vec[0], py=p_vec[1], pz=p_vec[2],
                        qx=q_xyzw[0], qy=q_xyzw[1], qz=q_xyzw[2], qw=q_xyzw[3])
            sample['value0']['cam_time_offset_ns'] = toff_ns
            calib_path = out_dir / 'calibration.json'
            calib_path.write_text(json.dumps(sample), encoding='utf-8')
            digest = artifact_identity.file_hash(calib_path)
            grid = dict(tagCols=6, tagRows=6, tagSpacing=0.3, tagSize=0.024)
            (out_dir / 'manifest.json').write_text(json.dumps(dict(
                kind='umi_camera_calibration_result', schema_version=3, camera_serial='CAM_PAIR',
                lens=lens, intrinsics_source='measured',
                files={'calibration.json': digest}, provenance=dict(board=grid, recordings={}),
            )), encoding='utf-8')
            cfg = config.load('calibration')
            traj_cfg = cfg.load_trajectory_validation(tag_size_m=0.024)
            raw_measurements = dict(
                estimate_intrinsics=dict(
                    calibration_snapshot=json.dumps(sample),
                    solver=dict(converged=1, corners_per_frame=100.0, mean_reprojection_px=0.6, rms_reprojection_px=0.7),
                    coverage=dict(
                        reach_radius_percentile=0.85,
                        coverage_percentile=99.0,
                        coverage_reach_threshold=0.75,
                        board_pose_fraction=0.9,
                        board_distance_m=[0.2, 0.35],
                        frames_reaching_by_direction=dict(right=10, left=10, down=10, up=10),
                    ),
                ),
                estimate_camera_imu=dict(
                    solver=dict(converged=2, corners_per_frame=100.0, mean_reprojection_px=0.8, rms_reprojection_px=0.9),
                ),
                prepare_camera_imu=dict(imu=dict(gyro_norm_p95_rad_s=1.5, accel_norm_std_m_s2=0.6)),
                measure_gravity=dict(status='REPORT_ONLY', max_residual=0.05, directions=6, windows=40),
                validate_trajectory=dict(
                    status='ok', validity='valid', n=200, board_frames=200, board_extent_m=0.35,
                    ate_se3_rmse_mm=8.0, ate_se3_p95_mm=14.0, ate_sim3_rmse_mm=7.5,
                    scale_board_over_trajectory=1.01,
                ),
            )
            measurements = {
                key: dict(data=val, sha256=artifact_identity.canonical_hash(val))
                for key, val in raw_measurements.items()
            }
            doc = dict(
                kind='umi_calibration_run', schema_version=3, measurement_version=1,
                operation='calibrate', output=str(out_dir),
                subject=dict(serial='CAM_PAIR', lens=lens, parameter_file='calibration.json',
                             intrinsics_source='measured', parameter_sha256=digest),
                inputs=dict(grid=dict(tagCols=6, tagRows=6, tagSpacing=0.3, tagSize=0.024),
                            recordings={}),
                computation=dict(configuration=cfg.snapshot(), trajectory_validation=traj_cfg.snapshot(),
                                 intrinsics_source='measured', backend=dict(kind=lens)),
                measurements=measurements,
                execution=dict(status='complete', error=None, steps={}, timings={}, details={}),
                evaluation=dict(decision='accepted', checks=[], policy_version=acceptance.POLICY_VERSION),
                evaluation_history=[],
            )
            doc['evaluation']['evidence_fingerprint'] = result_io.fingerprint(doc)
            result_io.write(out_dir, doc)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            front_out = root / 'front/calibration_result'
            rear_out = root / 'rear/calibration_result'
            R_rear = np.diag([-1.0, 1.0, -1.0]) @ Rotation.from_euler('xyz', [0.2, 0.1, -1.0], degrees=True).as_matrix()
            q_rear = Rotation.from_matrix(R_rear).as_quat().tolist()

            # Case 1: Severe time-offset mismatch (> 3 ms, even when both sides are positive) -> both rejected.
            write_candidate(front_out, lens='front', p_vec=[0.0, 0.0, 0.0], q_xyzw=[0.0, 0.0, 0.0, 1.0], toff_ns=6_000_000)
            write_candidate(rear_out, lens='rear', p_vec=[0.0, 0.0, -0.030], q_xyzw=q_rear, toff_ns=1_000_000)
            self.assertEqual(calibration_workflow.evaluate_pair(front_out, rear_out), 1)
            self.assertEqual(result_io.read(front_out)['evaluation']['decision'], 'rejected')
            self.assertEqual(result_io.read(rear_out)['evaluation']['decision'], 'rejected')
            self.assertTrue((front_out / 'run' / 'work').is_dir())
            self.assertFalse((rear_out / 'rear_calibration.json').exists())
            self.assertIn('同批成对联合验收', (front_out / 'report.txt').read_text(encoding='utf-8'))

            # Case 2: Consistent pair -> both pass, work/ cleaned up, rear_calibration.json published.
            write_candidate(rear_out, lens='rear', p_vec=[0.0, 0.0, -0.030], q_xyzw=q_rear, toff_ns=5_600_000)
            self.assertEqual(calibration_workflow.evaluate_pair(front_out, rear_out), 0)
            self.assertEqual(result_io.read(front_out)['evaluation']['decision'], 'accepted')
            self.assertEqual(result_io.read(rear_out)['evaluation']['decision'], 'accepted')
            self.assertFalse((front_out / 'run' / 'work').exists())
            self.assertFalse((rear_out / 'run' / 'work').exists())
            self.assertTrue((rear_out / 'rear_calibration.json').is_file())

    def test_rear_is_fully_independent_of_front_in_backend_lens_settings_and_registry(self):
        from types import SimpleNamespace
        from umi.config.reconstruction import load_reconstruction
        from umi.devices import calibration_assets
        from umi.perception.video import lens

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. The rear trajectory backend needs neither front calibration nor registry.
            source = SimpleNamespace(camera_serial='CAM_REAR_FIRST')
            generator, identity = trajectory.prepare_backend(
                lens='rear', serial=source.camera_serial, intrinsics_source='measured')
            self.assertTrue(callable(generator))
            self.assertEqual(identity['kind'], 'rear')
            self.assertNotIn('camera', identity)

            # 2. prepare_lens_settings works for rear-only without front or front_mask.
            settings = lens.prepare_lens_settings(
                {},
                lens_settings={'rear': 'rear-yaml'},
                front_mask=None,
                output=root / 'settings',
                video=load_reconstruction().video,
            )
            self.assertIsNone(settings.front_settings)
            self.assertIsNone(settings.front_mask)
            self.assertEqual(settings.rear_settings.read_text(encoding='utf-8'), 'rear-yaml')
            rear_vid = settings.for_video('rear', root / 'rear.mp4')
            self.assertIsNone(rear_vid.mask)

            # 3. registry.register_rear works before front is installed; installing front later keeps rear.
            reg_root = root / '.registry'
            cameras_dir = reg_root / 'cameras'
            index_path = reg_root / 'index.json'
            cameras_dir.mkdir(parents=True)
            index_path.write_text(json.dumps(dict(kind='umi_device_registry', version=3, devices={})), encoding='utf-8')
            sample = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            rear_json = root / 'rear_calibration.json'
            rear_json.write_text(json.dumps(dict(
                sample, kind='umi_rear_calibration', camera_serial='CAM_REAR_FIRST',
                lens='rear', intrinsics_source='measured', validation=dict(verdict='PASS'),
            )), encoding='utf-8')
            bundle = root / 'front_bundle'
            bundle.mkdir()
            calib_file = bundle / 'calibration.json'
            calib_file.write_text(json.dumps(sample), encoding='utf-8')
            (bundle / 'manifest.json').write_text(json.dumps(dict(
                kind='umi_camera_calibration_result', schema_version=3, camera_serial='CAM_REAR_FIRST',
                lens='front', intrinsics_source='measured',
                files={'calibration.json': artifact_identity.file_hash(calib_file)},
            )), encoding='utf-8')

            with patch.object(registry, 'ROOT', reg_root), \
                    patch.object(registry, 'INDEX', index_path), \
                    patch.object(registry, 'CAMERAS', cameras_dir):
                installed_rear = registry.register_rear(rear_json, note='rear first')
                self.assertEqual(installed_rear['serial'], 'CAM_REAR_FIRST')
                inv = devices.device_inventory()
                self.assertEqual(len(inv), 1)
                self.assertTrue(inv[0]['ok'], inv[0])
                with self.assertRaisesRegex(registry.RegistryError, 'front'):
                    registry.get('CAM_REAR_FIRST')
                registry.register('CAM_REAR_FIRST', bundle, note='front second')
                self.assertEqual(
                    registry.current_rear_version('CAM_REAR_FIRST', 'measured'),
                    installed_rear['version'],
                )

    def test_actionable_suggestions_pinpoint_c_dropout_lever_arm_side_and_missing_edges(self):
        # Clean PASS produces zero suggestion clutter.
        self.assertEqual(reports.actionable_suggestions({}, dict(checks=[dict(id='a.corners', result='OK')])), [])

        # C segment ORB dropout + A missing direction + B board gap + cross-lens baseline drift with objective B flaws.
        doc = dict(
            subject=dict(lens='front'),
            measurements=dict(
                estimate_intrinsics=dict(data=dict(coverage=dict(
                    frames_reaching_by_direction=dict(right=20, left=18, down=1, up=30),
                ))),
                estimate_camera_imu=dict(data=dict(
                    solver=dict(mean_reprojection_px=1.05, selection=dict(max_board_gap_s=1.07)),
                )),
                validate_trajectory=dict(data=dict(
                    status='ok', map_position_fraction=0.769, ate_se3_rmse_mm=164.7, ate_sim3_rmse_mm=47.8,
                    scale_board_over_trajectory=0.174,
                )),
            ),
        )
        evaluation = dict(
            checks=[
                dict(id='intrinsics.coverage_directions', result='WARN'),
                dict(id='camera_imu.board_gap', result='WARN'),
                dict(id='cross_lens.axial_baseline', result='WARN'),
                dict(id='trajectory.ate', result='FAIL'),
            ],
            cross_lens=dict(
                axial_baseline_mm=35.01, lateral_offset_mm=3.71, optical_tilt_deg=0.97,
                p_front_mm=[8.56, 15.49, 16.78], p_rear_mm=[8.74, -19.53, 13.25],
                time_offset_front_ms=5.566, time_offset_rear_ms=4.682, time_offset_diff_ms=0.884,
                sibling_lens='rear', sibling_origin='batch',
            ),
        )
        peer_doc = dict(
            subject=dict(lens='rear'),
            measurements=dict(
                estimate_camera_imu=dict(data=dict(
                    solver=dict(mean_reprojection_px=1.30, selection=dict(max_board_gap_s=0.53)),
                )),
            ),
        )
        peer_eval = dict(checks=[
            dict(id='b.reprojection_mean', result='WARN'),
            dict(id='camera_imu.board_gap', result='WARN'),
        ])
        tips = '\n'.join(reports.actionable_suggestions(doc, evaluation, peer_doc=peer_doc, peer_eval=peer_eval))
        self.assertIn('下(1)', tips)
        self.assertIn('±35°–45°', tips)
        self.assertIn('单靠交叉无法直接归因单侧', tips)
        self.assertIn('front/B 断板 1.07 s', tips)
        self.assertIn('rear/B 断板 0.53 s、重投影 1.30 px', tips)
        self.assertIn('视觉位置仅覆盖 77%', tips)

        # Verify scope alignment width (front / rear / 交叉 all align cleanly).
        line_f = reports.format_terminal_check(dict(id='camera_imu.board_gap', result='WARN', value=1.068, limit='<= 0.5'), scope='front', color=False)
        line_r = reports.format_terminal_check(dict(id='camera_imu.board_gap', result='WARN', value=0.534, limit='<= 0.5'), scope='rear', color=False)
        line_c = reports.format_terminal_check(dict(id='cross_lens.axial_baseline', result='WARN', value=35.01, limit='27.5–33.5'), scope='交叉', color=False)
        self.assertIn('[WARN] front · ', line_f)
        self.assertIn('[WARN] rear  · ', line_r)
        self.assertIn('[WARN] 交叉  · ', line_c)

    def test_uninstall_clears_camera_registry_and_archives_for_clean_recalibration(self):
        from umi.apps import calib as calib_cli
        from umi.devices import calibration_assets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_root = root / '.registry'
            cameras_dir = reg_root / 'cameras'
            index_path = reg_root / 'index.json'
            cameras_dir.mkdir(parents=True)
            index_path.write_text(json.dumps(dict(kind='umi_device_registry', version=3, devices={})), encoding='utf-8')

            bundle = root / 'bundle'
            bundle.mkdir()
            sample = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            calib_file = bundle / 'calibration.json'
            calib_file.write_text(json.dumps(sample), encoding='utf-8')
            (bundle / 'manifest.json').write_text(json.dumps(dict(
                kind='umi_camera_calibration_result', schema_version=3, camera_serial='CAM_CLEAN',
                lens='front', intrinsics_source='measured',
                files={'calibration.json': artifact_identity.file_hash(calib_file)},
            )), encoding='utf-8')
            rear_json = root / 'rear_calibration.json'
            rear_payload = dict(sample, kind='umi_rear_calibration', camera_serial='CAM_CLEAN',
                                lens='rear', intrinsics_source='measured', validation=dict(verdict='PASS'))
            rear_json.write_text(json.dumps(rear_payload), encoding='utf-8')

            with patch.object(registry, 'ROOT', reg_root), \
                    patch.object(registry, 'INDEX', index_path), \
                    patch.object(registry, 'CAMERAS', cameras_dir):
                registry.register('CAM_CLEAN', bundle, note='initial')
                registry.register_rear(rear_json, note='initial rear')
                self.assertIsNotNone(devices.lookup_sibling_lens('CAM_CLEAN', 'front'))
                self.assertTrue((cameras_dir / 'CAM_CLEAN').is_dir())

                # Unknown serials are rejected.
                self.assertEqual(calib_cli.main(['uninstall', 'UNKNOWN_CAM']), 2)

                # Uninstall removes index entry and archive dir cleanly while leaving raw source files untouched.
                self.assertEqual(calib_cli.main(['uninstall', 'CAM_CLEAN']), 0)
                self.assertEqual(registry.load_index()['devices'], {})
                self.assertFalse((cameras_dir / 'CAM_CLEAN').exists())
                self.assertIsNone(devices.lookup_sibling_lens('CAM_CLEAN', 'front'))
                self.assertEqual(devices.device_inventory(), [])
                self.assertTrue(bundle.is_dir() and rear_json.is_file())

                # Fresh reinstall works cleanly afterward.
                registry.register('CAM_CLEAN', bundle, note='recalibrated')
                self.assertIn('CAM_CLEAN', registry.load_index()['devices'])


class DualPrecheckTests(unittest.TestCase):
    def test_check_dual_segment_ok_low_frames_pure_translation_and_fast_warn(self):
        cfg = loader.load('calibration')
        t_imu = np.arange(0.0, 28.0, 0.005)
        frames = [(float(i), np.zeros((16, 16), np.uint8), np.zeros((16, 16), np.uint8)) for i in range(1, 25)]
        good_dets = {i: np.zeros((4, 2)) for i in range(16)}

        # 1. Normal multi-axis gentle motion -> OK
        gyr_ok = np.column_stack([
            0.35 * np.sin(0.8 * t_imu),
            0.30 * np.cos(0.7 * t_imu),
            0.25 * np.sin(0.5 * t_imu + 0.4),
        ])
        meta = dict(width=3840, height=1920, duration_s=28.0, fps=60.0)
        with patch.object(precheck, '_video_meta', return_value=meta), \
             patch.object(precheck.registry, 'read_insv_serial', return_value='CAM_TEST'), \
             patch.object(precheck.imu_reader, 'read_imu_and_meta', return_value=dict(t_s=t_imu, gyr=gyr_ok, acc=np.zeros((len(t_imu), 3)))), \
             patch.object(precheck, '_decode_sparse_dual_luma', return_value=frames), \
             patch('umi.calibration.precheck.GridDetector.detect', return_value=good_dets):
            res_ok = precheck.check_dual_segment(Path('dual.insv'), 'CAM_TEST', cfg, workers=1)
        self.assertEqual(res_ok['status'], 'OK')
        self.assertTrue(res_ok['metrics']['multiaxis_ok'])

        # 2. Pure translation during joint-visible window [10, 20]s, even with shaking outside -> FAIL
        gyr_tr = np.zeros((len(t_imu), 3))
        outside = (t_imu < 5.0) | (t_imu > 23.0)
        gyr_tr[outside] = np.column_stack([0.8 * np.sin(t_imu[outside]), 0.7 * np.cos(t_imu[outside]), 0.6 * np.sin(2 * t_imu[outside])])
        joint_only_frames = [(float(i), np.zeros((16, 16), np.uint8), np.zeros((16, 16), np.uint8)) for i in range(10, 21)]
        with patch.object(precheck, '_video_meta', return_value=meta), \
             patch.object(precheck.registry, 'read_insv_serial', return_value='CAM_TEST'), \
             patch.object(precheck.imu_reader, 'read_imu_and_meta', return_value=dict(t_s=t_imu, gyr=gyr_tr, acc=np.zeros((len(t_imu), 3)))), \
             patch.object(precheck, '_decode_sparse_dual_luma', return_value=joint_only_frames), \
             patch('umi.calibration.precheck.GridDetector.detect', return_value=good_dets):
            res_tr = precheck.check_dual_segment(Path('dual.insv'), 'CAM_TEST', cfg, workers=1)
        self.assertEqual(res_tr['status'], 'FAIL')
        self.assertFalse(res_tr['metrics']['multiaxis_ok'])

        # 3. Too fast rotation -> WARN
        gyr_fast = gyr_ok * 5.0
        with patch.object(precheck, '_video_meta', return_value=meta), \
             patch.object(precheck.registry, 'read_insv_serial', return_value='CAM_TEST'), \
             patch.object(precheck.imu_reader, 'read_imu_and_meta', return_value=dict(t_s=t_imu, gyr=gyr_fast, acc=np.zeros((len(t_imu), 3)))), \
             patch.object(precheck, '_decode_sparse_dual_luma', return_value=frames), \
             patch('umi.calibration.precheck.GridDetector.detect', return_value=good_dets):
            res_fast = precheck.check_dual_segment(Path('dual.insv'), 'CAM_TEST', cfg, workers=1)
        self.assertEqual(res_fast['status'], 'WARN')

        # 4. Too few joint frames -> FAIL
        with patch.object(precheck, '_video_meta', return_value=meta), \
             patch.object(precheck.registry, 'read_insv_serial', return_value='CAM_TEST'), \
             patch.object(precheck.imu_reader, 'read_imu_and_meta', return_value=dict(t_s=t_imu, gyr=gyr_ok, acc=np.zeros((len(t_imu), 3)))), \
             patch.object(precheck, '_decode_sparse_dual_luma', return_value=frames[:4]), \
             patch('umi.calibration.precheck.GridDetector.detect', return_value=good_dets):
            res_few = precheck.check_dual_segment(Path('dual.insv'), 'CAM_TEST', cfg, workers=1)
        self.assertEqual(res_few['status'], 'FAIL')

    def test_run_precheck_detects_duplicate_dual_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / 'CAM_DUP' / '20261203'
            shared_bytes = b'duplicate-b-recording'
            for lens in ('front', 'rear'):
                for stage in ('A', 'B', 'C', 'D'):
                    d = session / lens / stage
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f'{lens}_{stage}.insv').write_bytes(shared_bytes if (lens == 'front' and stage == 'B') else f'{lens}_{stage}'.encode())
            dual_dir = session / 'dual'
            dual_dir.mkdir(parents=True)
            (dual_dir / 'VID_dual.insv').write_bytes(shared_bytes)

            def fake_single(folder, *, configuration, n_workers):
                del configuration, n_workers
                return dict(schema_version=1, serial='CAM_DUP', lens=folder.name, folder=str(folder), overall='OK', elapsed_s=0.1, segments=[], mixups=[])

            fake_dual_row = dict(segment='DUAL', status='OK', video='VID_dual.insv', metrics={}, summary='ok', advice=[])
            buf = io.StringIO()
            with patch.object(precheck, '_evaluate_single_target', side_effect=fake_single), \
                 patch.object(precheck, 'check_dual_segment', return_value=fake_dual_row), \
                 redirect_stdout(buf):
                code = precheck.run_precheck([session], json_output=True)
            self.assertEqual(code, 1)
            payload = json.loads(buf.getvalue())
            dual_rep = next(t for t in payload['targets'] if t['lens'] == 'dual')
            self.assertEqual(dual_rep['overall'], 'FAIL')
            self.assertEqual(dual_rep['mixups'][0]['code'], 'mixup.duplicate_dual_recording')

    def test_precheck_flags_wild_or_duplicate_apriltags_and_acceptance_fails_severe_low_a_corners(self):
        from umi.calibration.pipeline.board_detection import GridDetector

        det = GridDetector(refine=False)
        fake_corners = [np.zeros((1, 4, 2), dtype=np.float32)] * 2
        # Duplicate tag ID -> last_wild_tags is True
        det.det = SimpleNamespace(detectMarkers=lambda _: (fake_corners, np.array([[5], [5]]), None))
        det.detect(np.zeros((16, 16), dtype=np.uint8))
        self.assertTrue(det.last_wild_tags)
        # Out-of-grid tag ID (>= 36) -> last_wild_tags is True
        det.det = SimpleNamespace(detectMarkers=lambda _: (fake_corners, np.array([[1], [42]]), None))
        det.detect(np.zeros((16, 16), dtype=np.uint8))
        self.assertTrue(det.last_wild_tags)
        # Normal distinct IDs inside 0..35 -> last_wild_tags is False
        det.det = SimpleNamespace(detectMarkers=lambda _: (fake_corners, np.array([[1], [2]]), None))
        det.detect(np.zeros((16, 16), dtype=np.uint8))
        self.assertFalse(det.last_wild_tags)

        # check_a_segment fails when >= 3 frames (>= 15%) contain wild/duplicate tags.
        cfg = loader.load('calibration')
        good_dets = {i: np.array([[960.0, 960.0]] * 4) for i in range(10)}
        sparse_wild = [(float(i), good_dets, 100.0, i < 4) for i in range(10)]
        meta = dict(width=3840, height=1920, duration_s=40.0, fps=60.0)
        with patch.object(precheck, '_video_meta', return_value=meta), \
             patch.object(precheck, '_decode_sparse_luma', return_value=[]), \
             patch.object(precheck, '_detect_sparse_aprilgrid', return_value=sparse_wild), \
             patch.object(precheck.imu_reader, 'read_imu_and_meta', return_value=dict(t_s=np.array([]), gyr=np.empty((0, 3)))):
            res_a = precheck.check_a_segment(Path('A.insv'), 'front', cfg, workers=1)
        self.assertEqual(res_a['status'], 'FAIL')
        self.assertEqual(res_a['metrics']['wild_tag_frames'], 4)
        self.assertTrue(any('第二块' in tip for tip in res_a['advice']))

        # acceptance.solver_fit_checks upgrades A corners_per_frame < 10 to hard FAIL (non-installable).
        rows: list[dict] = []
        acceptance.solver_fit_checks(
            rows, 'A', dict(corners_per_frame=3.4, mean_reprojection_px=0.73, rms_reprojection_px=0.77), 30, 1.0
        )
        by_id = {row['id']: row for row in rows}
        self.assertEqual(by_id['a.corners']['result'], 'FAIL')
        self.assertFalse(acceptance.decision(rows).installable)

    def test_precheck_e_unpacking_dual_distance_warn_and_multisector_a_plot(self):
        cfg = loader.load('calibration')
        meta = dict(width=3840, height=1920, duration_s=35.0, fps=60.0)

        # 1. check_e_segment must unpack 4-tuple detections cleanly when candidate_ids are configured.
        obs_frames = [(float(i), np.zeros((32, 32), np.uint8)) for i in range(6)]
        grid_dets = [(float(i), {k: np.zeros((4, 2)) for k in range(16)}, 10.0, False) for i in range(6)]
        fake_tag_corners = np.array([[100.0, 100.0], [140.0, 100.0], [140.0, 140.0], [100.0, 140.0]])
        with patch.object(precheck.registry, 'read_insv_serial', side_effect=['CAM_TARGET', 'CAM_OBS']), \
             patch.object(precheck.bt_module, 'identify_static_target_role', return_value=(Path('t.insv'), Path('o.insv'), False, (0.5, 25.0))), \
             patch.object(precheck.inputs, 'load_default_base_tag_config', return_value=((7,), 22.0)), \
             patch.object(precheck, '_decode_sparse_luma', return_value=obs_frames), \
             patch.object(precheck, '_detect_sparse_aprilgrid', return_value=grid_dets), \
             patch.object(precheck, 'PosterDetector') as poster_cls:
            poster_cls.return_value.detect.side_effect = [([(7, fake_tag_corners + i * 30.0)], None, None) for i in range(6)]
            res_e = precheck.check_e_segment((Path('t.insv'), Path('o.insv')), 'CAM_TARGET', workers=1)
        self.assertEqual(res_e['status'], 'OK')
        self.assertEqual(res_e['metrics']['tag_id'], 7)

        # 2. check_dual_segment warns when boards are placed too far (~36 cm for 24 mm A4 tags -> ~34 px tag edges).
        t_imu = np.arange(0.0, 30.0, 0.005)
        gyr_ok = np.column_stack([0.3 * np.sin(0.8 * t_imu), 0.25 * np.cos(0.7 * t_imu), 0.2 * np.sin(0.5 * t_imu)])
        far_quad = np.array([[800.0, 800.0], [834.0, 800.0], [834.0, 834.0], [800.0, 834.0]])
        far_dets = {k: far_quad for k in range(16)}
        dual_frames = [(float(i), np.zeros((16, 16), np.uint8), np.zeros((16, 16), np.uint8)) for i in range(1, 20)]
        with patch.object(precheck, '_video_meta', return_value=meta), \
             patch.object(precheck.registry, 'read_insv_serial', return_value='CAM_TEST'), \
             patch.object(precheck.imu_reader, 'read_imu_and_meta', return_value=dict(t_s=t_imu, gyr=gyr_ok, acc=np.zeros((len(t_imu), 3)))), \
             patch.object(precheck, '_decode_sparse_dual_luma', return_value=dual_frames), \
             patch('umi.calibration.precheck.GridDetector.detect', return_value=far_dets):
            res_far = precheck.check_dual_segment(Path('dual.insv'), 'CAM_TEST', cfg, workers=1)
        self.assertEqual(res_far['status'], 'WARN')
        self.assertGreater(res_far['metrics']['estimated_front_distance_cm'], 30.0)
        self.assertTrue(any('单侧距板偏远' in tip for tip in res_far['advice']))

        # 3. check_a_segment credits all sectors reached in a single close-up frame and exports plots when requested.
        multi_dets = {
            0: np.array([[960.0, 150.0], [990.0, 150.0], [990.0, 180.0], [960.0, 180.0]]),   # up (r ~ 0.84)
            1: np.array([[150.0, 960.0], [180.0, 960.0], [180.0, 990.0], [150.0, 990.0]]),   # left (r ~ 0.84)
            2: np.array([[1770.0, 960.0], [1800.0, 960.0], [1800.0, 990.0], [1770.0, 990.0]]),  # right (r ~ 0.88)
            3: np.array([[960.0, 1770.0], [990.0, 1770.0], [990.0, 1800.0], [960.0, 1800.0]]),  # down (r ~ 0.88)
        }
        sampled_a = [(float(i), np.full((1920, 1920), 120, dtype=np.uint8)) for i in range(6)]
        dets_a = [(float(i), multi_dets, 50.0, False) for i in range(6)]
        with tempfile.TemporaryDirectory() as tmp:
            plot_dir = Path(tmp) / 'plots'
            with patch.object(precheck, '_video_meta', return_value=meta), \
                 patch.object(precheck, '_decode_sparse_luma', return_value=sampled_a), \
                 patch.object(precheck, '_detect_sparse_aprilgrid', return_value=dets_a), \
                 patch.object(precheck.imu_reader, 'read_imu_and_meta', return_value=dict(t_s=np.array([]), gyr=np.empty((0, 3)))):
                res_plot = precheck.check_a_segment(Path('A.insv'), 'front', cfg, workers=1, plot_dir=plot_dir, plot_prefix='TESTCAM')
            self.assertEqual(res_plot['metrics']['frames_reaching_by_direction'], dict(right=6, left=6, down=6, up=6))
            self.assertTrue(Path(res_plot['metrics']['diagnostic_plots']['coverage_map']).is_file())
            self.assertTrue(Path(res_plot['metrics']['diagnostic_plots']['extreme_frames']).is_file())


