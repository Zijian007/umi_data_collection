"""设备标定、出厂模型和实际运行流程。"""

from __future__ import annotations

import copy
import io
import json
import tempfile
import threading
import unittest
from argparse import Namespace
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from registry_fakes import SAMPLE_CAMERA_JSON, device_record

from umi.apps import calib as calib_cli
from umi.apps import scene as scene_cli
from umi.calibration import acceptance, devices, reports, result_io
from umi.calibration import devices as inventory
from umi.calibration import workflow as calibration_workflow
from umi.calibration.models import (
    ROLE_STEPS,
    CalibrationRequest,
    CameraImuResult,
    Decision,
    GravityResult,
    IntrinsicsResult,
    Kb4,
    RunPaths,
    Step,
    VerificationRequest,
)
from umi.calibration.pipeline import board_detection, inputs
from umi.calibration.pipeline import recordings as calibration_recordings
from umi.calibration.pipeline import runtime as calibration_runtime
from umi.calibration.solve import basalt, board_pnp
from umi.calibration.solve import factory_intrinsics as solver
from umi.calibration.validation import factory_comparison as diagnostic
from umi.calibration.validation import factory_comparison as factory
from umi.calibration.validation import trajectory as trajectory_validation
from umi.config import loader as config
from umi.devices import calibration_assets, registry
from umi.devices import calibration_assets as calibration_source
from umi.devices import calibration_assets as origin
from umi.devices import calibration_assets as tcal
from umi.devices.x3 import factory_geometry as optical
from umi.devices.x3 import factory_kb4 as fit
from umi.devices.x3.factory_geometry import Kb4Model, Mei
from umi.infra import provenance as artifact_identity
from umi.infra.files import locked, read_yaml, write_json, write_yaml
from umi.scene.collection import batch as batch_inputs
from umi.scene.collection import batch as batches
from umi.scene.collection import kit as batches_kit
from umi.scene.collection import kit as kit_inputs
from umi.devices import camera_selection
from umi.scene.task.inputs import prepare as camera_assets
from umi.scene.maps import versions as map_repository

"""Peripheral workflow regressions; no camera recordings or solver execution required."""


class DeviceCommandTests(unittest.TestCase):
    def test_devices_dispatches_directly_to_listing(self):
        with patch.object(devices, 'list_devices', return_value=0) as listing:
            self.assertEqual(calib_cli.main(['devices']), 0)
            listing.assert_called_once_with(kit=None, json_output=False, show_all=False)
        with patch.object(devices, 'list_devices', return_value=0) as listing:
            self.assertEqual(calib_cli.main(['devices', '--all']), 0)
            listing.assert_called_once_with(kit=None, json_output=False, show_all=True)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            calib_cli.main(['devices', '--kit', 'kit_001', '--require-rear'])
        self.assertEqual(error.exception.code, 2)

    def test_install_flags_map_to_explicit_device_parameters(self):
        with patch.object(devices, 'install', return_value=0) as install:
            self.assertEqual(calib_cli.main(['install', '/result']), 0)
            install.assert_called_once_with(Path('/result'))
        for removed in ('--force', '--allow-rejected', '--serial'):
            with self.subTest(removed=removed), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                calib_cli.main(['install', '/result', removed])
            self.assertEqual(error.exception.code, 2)

    def test_install_dispatches_front_or_rear_from_one_public_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            front = root / 'front_result'
            rear = root / 'rear_result'
            front.mkdir()
            rear.mkdir()
            (rear / 'rear_calibration.json').write_text('{}')
            with patch.object(devices, 'install_bundle', return_value=3) as front_install, \
                 patch.object(devices, '_install_rear_asset', return_value=4) as rear_install:
                self.assertEqual(devices.install(front), 3)
                self.assertEqual(devices.install(rear), 4)
            front_install.assert_called_once_with(front, camera_serial=None)
            rear_install.assert_called_once_with(rear / 'rear_calibration.json', camera_serial=None)

    def test_install_resolves_result_from_lens_and_date_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / '20261203'
            front_res = session / 'front' / 'calibration_result'
            rear_res = session / 'rear' / 'calibration_result'
            for path in (front_res, rear_res):
                (path / 'run').mkdir(parents=True)
                (path / 'run' / 'record.json').write_text('{}', encoding='utf-8')
            (rear_res / 'rear_calibration.json').write_text('{}', encoding='utf-8')

            with patch.object(devices, 'install_bundle', return_value=0) as front_install, \
                 patch.object(devices, '_install_rear_asset', return_value=0) as rear_install:
                self.assertEqual(devices.install(session / 'front'), 0)
                front_install.assert_called_once_with(front_res.resolve(), camera_serial=None)

            with patch.object(devices, 'install_bundle', return_value=0) as front_install, \
                 patch.object(devices, '_install_rear_asset', return_value=0) as rear_install:
                self.assertEqual(devices.install(session), 0)
                front_install.assert_called_once_with(front_res.resolve(), camera_serial=None)
                rear_install.assert_called_once_with((rear_res / 'rear_calibration.json').resolve(), camera_serial=None)

    def test_install_version_id_rolls_back_atomically_and_devices_folds_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_root = root / 'registry'
            (reg_root / 'cameras').mkdir(parents=True)
            (reg_root / 'index.json').write_text(json.dumps({
                'kind': 'umi_device_registry', 'version': 3, 'devices': {},
            }), encoding='utf-8')
            b1, b2 = root / 'bundle_1', root / 'bundle_2'
            calibration_assets.make_result(
                SAMPLE_CAMERA_JSON, b1,
                provenance=dict(camera_serial='CAM_ROLL', lens='front', intrinsics_source='measured'),
            )
            cal2 = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            cal2['value0']['cam_time_offset_ns'] = 777000
            cal2_path = root / 'cal2.json'
            cal2_path.write_text(json.dumps(cal2), encoding='utf-8')
            calibration_assets.make_result(
                cal2_path, b2,
                provenance=dict(camera_serial='CAM_ROLL', lens='front', intrinsics_source='measured'),
            )

            with patch.multiple(registry, ROOT=reg_root, INDEX=reg_root / 'index.json', CAMERAS=reg_root / 'cameras'):
                first = registry.register(
                    'CAM_ROLL', b1, summary=dict(a_reproj_px=0.81, b_reproj_px=1.02, c_ate_mm=2.9)
                )
                second = registry.register(
                    'CAM_ROLL', b2, summary=dict(a_reproj_px=0.95, b_reproj_px=1.18, c_ate_mm=4.1)
                )
                v1 = first['calibration_version']
                v2 = second['calibration_version']
                self.assertNotEqual(v1, v2)
                self.assertEqual(registry.get('CAM_ROLL')['calibration_version'], v2)

                default_out = io.StringIO()
                with redirect_stdout(default_out):
                    self.assertEqual(calib_cli.main(['devices']), 0)
                default_text = default_out.getvalue()
                self.assertIn(v2, default_text)
                self.assertIn('A=0.95px', default_text)
                self.assertNotIn(v1, default_text)
                self.assertIn('另有 1 个历史归档', default_text)

                all_out = io.StringIO()
                with redirect_stdout(all_out):
                    self.assertEqual(calib_cli.main(['devices', '--all']), 0)
                all_text = all_out.getvalue()
                self.assertIn('* [当前] front', all_text)
                self.assertIn('[归档] front', all_text)
                self.assertIn(v1, all_text)
                self.assertIn('A=0.81px', all_text)

                self.assertEqual(calib_cli.main(['install', v1]), 0)
                self.assertEqual(registry.get('CAM_ROLL')['calibration_version'], v1)

                Path(registry.read_front_version('CAM_ROLL', v2)['json']).write_text('{}', encoding='utf-8')
                self.assertEqual(calib_cli.main(['install', v2]), 2)
                self.assertEqual(registry.get('CAM_ROLL')['calibration_version'], v1)

    def test_help_contains_only_supported_device_commands(self):
        help_text = calib_cli.build_parser().format_help()
        self.assertNotIn('adopt-sample', help_text)
        self.assertNotIn('install-rear', help_text)


class AcceptanceTests(unittest.TestCase):
    def trajectory(self, ate=5.0, scale=1.0):
        return dict(status="ok", ate_se3_rmse_mm=ate,
                    scale_board_over_trajectory=scale, board_frames=150, board_extent_m=0.2)

    def test_trajectory_gate_boundaries(self):
        for ate, scale, expected in [
            (30, 1, "PASS"), (30.01, 1, "FAIL"),
            (5, 1.029, "PASS"), (5, 1.031, "PASS（有提醒，见报告）"),
            (5, 1.099, "PASS（有提醒，见报告）"), (5, 1.101, "FAIL"),
            (5, 0.899, "FAIL"),
        ]:
            with self.subTest(ate=ate, scale=scale):
                rows = []
                acceptance.c_items(rows, self.trajectory(ate, scale), "新标定下的", parameters=config.load('calibration').values.checks)
                self.assertEqual(acceptance.decision(rows).label, expected)

    def test_missing_trajectory_fails(self):
        rows = []
        acceptance.c_items(rows, {"status": "trajectory_failed", "reason": "failure"}, "test", parameters=config.load('calibration').values.checks)
        self.assertEqual(acceptance.decision(rows), Decision.INCOMPLETE)

    def test_insufficient_board_extent_blocks_acceptance(self):
        data = self.trajectory()
        data.update(board_frames=50, board_extent_m=0.1)
        rows = []
        acceptance.c_items(rows, data, "test", parameters=config.load('calibration').values.checks)
        self.assertEqual(acceptance.decision(rows), Decision.INCOMPLETE)

    def test_info_does_not_affect_verdict(self):
        rows = []
        acceptance.item(rows, "sample comparison", 100, None, "informational", code="sample")
        self.assertEqual(rows[0]["result"], "INFO")
        self.assertEqual(acceptance.decision(rows).label, "PASS")

    def test_gravity_failure_and_insufficient_evidence_remain_distinct(self):
        for status, directions, residual, expected in [
            ('REPORT_ONLY', 6, 0.1, 'PASS'),
            ('REPORT_ONLY', 2, 0.1, 'PASS（有提醒，见报告）'),
            ('REPORT_ONLY', 6, 0.4, 'PASS（有提醒，见报告）'),
            ('INSUFFICIENT_QUASI_STATIC_COVERAGE', 0, None, Decision.WARNINGS.label),
            (None, None, None, Decision.INCOMPLETE.label),
        ]:
            with self.subTest(status=status, directions=directions):
                result = GravityResult(status, 100, directions, residual)
                self.assertEqual(acceptance.decision(acceptance.assess_gravity(result, parameters=config.load('calibration').values.checks)).label, expected)


class RegistryFallbackTests(unittest.TestCase):
    def test_unknown_camera_has_distinct_error(self):
        with patch.object(registry, "load_index", return_value={"devices": {}}):
            with self.assertRaises(registry.UnknownCameraError):
                registry.get("new-camera")
        self.assertTrue(issubclass(registry.UnknownCameraError, registry.RegistryError))

    def run_verify(self, error, directory):
        video = directory / "C.insv"
        video.touch()
        args = Namespace(config=None, dry_run=False, video=str(video), out=str(directory / "verify"), force=False,
                         cores=None, tag_size_mm=24.0)
        with ExitStack() as stack:
            stack.enter_context(patch.object(calibration_runtime, "check_environment", return_value=True))
            stack.enter_context(patch.object(registry, "read_insv_serial", return_value="camera"))
            stack.enter_context(patch.object(registry, "resolve_insv", side_effect=error))
            stack.enter_context(patch.object(calibration_runtime.console, "write"))
            return calibration_workflow.verify(inputs.parse_verify_args(args))

    def test_broken_registry_is_rejected(self):
        for reason in ("invalid status", "hash mismatch", "incomplete bundle"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                rc = self.run_verify(registry.RegistryError(reason), Path(tmp))
                self.assertEqual(rc, 2)

    def test_unknown_camera_is_rejected_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = self.run_verify(registry.UnknownCameraError("unknown"), Path(tmp))
            self.assertEqual(rc, 2)
            self.assertFalse((Path(tmp) / 'verify').exists())


class FullWorkflowTests(unittest.TestCase):
    @contextmanager
    def simulation(self, root, *, fail_command=None, fail_recording=None, trajectory=None, mock_install=True):
        """Keep real orchestration, gates, bundle creation and reporting; fake expensive I/O."""
        folder = root / "front"
        folder.mkdir()
        args = Namespace(config=None, dry_run=False, folder=folder, a=folder / "A.insv", b=folder / "B.insv",
                         c=folder / "C.insv", d=folder / "D.insv", out=str(root / "out"),
                         force=False, cores=None, tag_size_mm=24.0,
                         install=False, workers=1)
        for stage in "ABCD":
            (folder / f"{stage}.insv").write_bytes(b"recording")
        commands = []

        def build(video, destination, **kwargs):
            destination.mkdir(parents=True, exist_ok=True)
            (destination/'mav0/imu0').mkdir(parents=True, exist_ok=True)
            (destination/'mav0/imu0/data.csv').write_text('0,0,0,0,0,0,9.81')
            if video.stem == fail_recording:
                raise RuntimeError("unreadable recording")

        def run_calibration_command(command, log, **kwargs):
            command = list(map(str, command))
            commands.append(command)
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a' if kwargs.get('append') else 'w') as stream:
                stream.write('$ ' + ' '.join(command) + '\n')
            if (log.name, kwargs.get('append', False)) == fail_command:
                return 1
            if "--result-path" in command:
                destination = Path(command[command.index("--result-path") + 1])
                (destination / "calibration.json").write_bytes(SAMPLE_CAMERA_JSON.read_bytes())
                (destination / "corners.cereal").touch()
            if any("umi.calibration.imu_physical_check" in part for part in command):
                destination = Path(command[command.index("--out") + 1])
                destination.mkdir(exist_ok=True)
                (destination / "imu_calib_physical_check.json").write_text(json.dumps({
                    "status": "REPORT_ONLY",
                    "provenance": {"calibration_sha256": artifact_identity.file_hash(Path(command[command.index("--calib")+1])), "euroc_roots": [command[command.index('--euroc')+1]],
                        "params": {key: (None if flag is None else cast(command[command.index(flag)+1])) for key, flag, cast in (
                            ('window_s','--window-s',float), ('gyro_max_dps','--gyro-max-dps',float),
                            ('acc_std_max','--acc-std-max',float), ('min_window_samples','--min-window-samples',int),
                            ('gravity','--gravity',float), ('max_gravity_residual',None,float),
                            ('distinct_dir_cos','--distinct-dir-cos',float), ('minimum_span_fraction','--min-window-span-fraction',float))}},
                    "pooled": {"n_windows_qualifying_total": 100,
                               "direction_coverage": {"n_distinct_gravity_directions": 6},
                               "residual_cal_abs_max": 0.1},
                }))
            return 0

        board = dict(reach_radius_percentile=0.8, coverage_percentile=99.0, coverage_reach_threshold=0.75, board_pose_fraction=1, board_distance_m=[0.3, 0.5],
                     frames_reaching_by_direction=dict(right=10, left=10, down=10, up=10))
        with ExitStack() as stack:
            for module, name, value in [
                (calibration_runtime, "check_environment", True), (registry, "read_insv_serial", "camera"),
                (calibration_recordings, "imu_stats", {"gyro_norm_p95_rad_s": 1.0}),
                (basalt, "last_reprojection", {"corners_per_frame": 50, "mean_reprojection_px": 0.5, "rms_reprojection_px": 0.6}),
                (board_pnp, "measure_board_coverage", board),
                (trajectory_validation, "trajectory_check", trajectory or AcceptanceTests().trajectory()),
                (board_detection, "detect_all", dict(n_frames=0, shape=None, dets={}, video_time_s=[])),
            ]:
                stack.enter_context(patch.object(module, name, return_value=value))
            stack.enter_context(patch.object(calibration_runtime, "run_calibration_command", side_effect=run_calibration_command))
            stack.enter_context(patch.object(calibration_recordings, "build", side_effect=build))
            install = stack.enter_context(patch("umi.calibration.devices.install", return_value=0)) if mock_install else None
            yield args, commands, install

    def read_result(self, args):
        return result_io.load_result(Path(args.out))

    def test_measured_a3_size_reaches_candidate_verify_and_recheck(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, _):
            args.tag_size_mm = 35.7
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            calls = trajectory_validation.trajectory_check.call_args_list
            self.assertEqual([call.kwargs['tag'] for call in calls], ['candidate'])
            for call in calls:
                self.assertAlmostEqual(call.kwargs['grid']['tagSize'], .0357)
                self.assertAlmostEqual(call.kwargs['trajectory_configuration'].values.shared.orb.initial_tag.size_m, .0357)
            doc = self.read_result(args)
            self.assertAlmostEqual(doc['computation']['trajectory_validation']['values']['shared']['orb']['initial_tag']['size_m'], .0357)
            commands.clear()
            self.assertEqual(calibration_workflow.recheck(Path(args.out), None), 0)
            self.assertEqual(commands, [])
            trajectory_validation.trajectory_check.reset_mock()
            calibration = dict(tcal.describe(Path(args.out), 'registry'), serial='camera')
            with patch.object(registry, 'resolve_insv', return_value=calibration):
                self.assertEqual(calibration_workflow.verify(VerificationRequest(
                    args.c, Path(tmp) / 'verification', args.tag_size_mm)), 0)
            self.assertAlmostEqual(trajectory_validation.trajectory_check.call_args.kwargs[
                'trajectory_configuration'].values.shared.orb.initial_tag.size_m, .0357)
            self.assertEqual(calibration_workflow.recheck(Path(tmp) / 'verification', None), 0)

    def test_completed_run_is_reused_without_rewriting_its_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            output = Path(args.out)
            files = [output / 'run/record.json', output / 'calibration.json', output / 'report.txt']
            original = [path.read_bytes() for path in files]
            commands.clear()
            args.workers = 2
            with patch.object(calibration_recordings, 'build', side_effect=AssertionError('must not decode again')):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertEqual(commands, [])
            self.assertEqual([path.read_bytes() for path in files], original)

    def test_cli_single_directory_reuses_and_resets_in_place_on_recompute_or_changed_input(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, _):
            base = Path(args.out)
            command = ['run', str(args.folder), '--out', str(base)]
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(calib_cli.main([*command, '--dry-run']), 0)
            self.assertEqual(json.loads(output.getvalue())['action'], 'new')
            self.assertFalse(base.exists())
            self.assertFalse((base.parent / f'.{base.name}.calibration-series.lock').exists())
            self.assertEqual(calib_cli.main(command), 0)
            record = base / 'run/record.json'
            original = record.read_bytes()
            self.assertTrue((base / 'run' / '.lock').is_file())
            self.assertFalse((base.parent / f'.{base.name}.calibration-series.lock').exists())
            commands.clear()
            self.assertEqual(calib_cli.main(command), 0)
            self.assertEqual(commands, [])
            self.assertEqual(record.read_bytes(), original)
            self.assertEqual(calib_cli.main([*command, '--recompute']), 0)
            self.assertTrue(commands)
            self.assertFalse(base.with_name('out_v002').exists())
            commands.clear()
            args.c.write_bytes(b'new recording')
            self.assertEqual(calib_cli.main(command), 0)
            self.assertTrue(commands)
            self.assertFalse(base.with_name('out_v002').exists())
            self.assertTrue(record.is_file())

    def test_cli_repeats_incomplete_run_without_resume_flag(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, _):
            command = ['run', str(args.folder), '--out', args.out]
            trajectory_validation.trajectory_check.side_effect = [
                dict(status='trajectory_failed', reason='lost tracking'), AcceptanceTests().trajectory()]
            self.assertEqual(calib_cli.main(command), 1)
            commands.clear()
            self.assertEqual(calib_cli.main(command), 0)
            self.assertEqual(commands, [])
            self.assertEqual(self.read_result(args)['execution']['timings'][Step.TRAJECTORY]['status'], 'computed')

    def test_resume_c_failure_reuses_ab_and_board_detections(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, _):
            trajectory_validation.trajectory_check.side_effect = [dict(status='trajectory_failed', reason='lost tracking'), AcceptanceTests().trajectory()]
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            self.assertTrue((Path(args.out) / 'run/work/C_board.npz').is_file())
            self.assertEqual(board_detection.detect_all.call_count, 2)
            commands.clear()
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertEqual(commands, [])
            self.assertEqual(board_detection.detect_all.call_count, 2)
            self.assertEqual(self.read_result(args)['execution']['timings'][Step.TRAJECTORY]['status'], 'computed')

    def test_c_sampling_change_recomputes_in_place_with_current_sampling(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            override = Path(tmp) / 'sampling.yaml'
            override.write_text('board:\n  validation_step: 2\n')
            args.config = override
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            updated = result_io.load_result(Path(args.out))
            self.assertEqual(updated['computation']['configuration']['values']['board']['validation_step'], 2)
            self.assertFalse((Path(tmp) / 'out_v002').exists())

    def test_imu_parameter_change_recomputes_in_place_with_new_solver_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            override = Path(tmp) / 'imu.yaml'
            override.write_text('imu:\n  gyro_noise: 0.0004\n')
            args.config = override
            commands.clear()
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            command = next(command for command in commands if '--gyro-noise-std' in command)
            self.assertEqual(float(command[command.index('--gyro-noise-std') + 1]), .0004)
            self.assertFalse((Path(tmp) / 'out_v002').exists())

    def test_c_detection_overlaps_a_and_is_shared_with_sample_comparison(self):
        started, solving = threading.Event(), threading.Event()
        detect, solve = calibration_workflow._detect_board, basalt.estimate_intrinsics
        def detect_board(dataset, execution, board, role, identity, **options):
            if role == 'C':
                started.set()
                self.assertTrue(solving.wait(5), 'A solver did not overlap C detection')
                self.assertEqual(execution.workers, 2)
            return detect(dataset, execution, board, role, identity, **options)
        def solve_a(*args):
            self.assertTrue(started.wait(5), 'C detection was not started before A')
            solving.set()
            return solve(*args)
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            args.workers = 4
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(8))), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=detect_board), \
                    patch.object(basalt, 'estimate_intrinsics', side_effect=solve_a):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertEqual([call.args[0].name for call in board_detection.detect_all.call_args_list].count('C'), 1)
            self.assertFalse((Path(args.out) / 'run/work').exists())
            self.assertTrue(self.read_result(args)['execution']['details']['C.detect']['background'])

    def test_solver_failure_cancels_and_joins_c_detection(self):
        started, stopped = threading.Event(), threading.Event()
        detect = calibration_workflow._detect_board
        def detect_board(dataset, execution, board, role, identity, **options):
            if role != 'C':
                return detect(dataset, execution, board, role, identity, **options)
            started.set()
            if options['cancelled'].wait(5):
                stopped.set()
            return {}, {}
        def solve_a(*args):
            self.assertTrue(started.wait(5))
            raise RuntimeError('solver failed')
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            args.workers = 4
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(8))), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=detect_board), \
                    patch.object(basalt, 'estimate_intrinsics', side_effect=solve_a):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            self.assertTrue(stopped.is_set(), 'workflow returned before background detection stopped')
            self.assertEqual(self.read_result(args)['execution']['error']['step'], Step.INTRINSICS)
            self.assertFalse((Path(args.out) / 'run/work/C_board.npz').exists())

    def test_a_detection_and_b_bag_overlap_a_without_duplicate_conversion(self):
        started, solving, detected, converted = (threading.Event() for _ in range(4))
        detect, solve, prepare = calibration_workflow._detect_board, basalt.estimate_intrinsics, basalt.prepare_bag
        def detect_board(dataset, execution, board, role, identity, **options):
            if role == 'A':
                started.set()
                self.assertTrue(solving.wait(5))
                self.assertEqual(execution.workers, 4)
            result = detect(dataset, execution, board, role, identity, **options)
            if role == 'A':
                detected.set()
            return result
        def prepare_bag(*args, **kwargs):
            if kwargs['name'] == 'camera_imu':
                self.assertTrue(detected.is_set(), 'B conversion must follow A detection in one lane')
            result = prepare(*args, **kwargs)
            if kwargs['name'] == 'camera_imu':
                converted.set()
            return result
        def solve_a(*args):
            self.assertTrue(started.wait(5))
            solving.set()
            self.assertTrue(converted.wait(5), 'B bag should be prepared before A finishes')
            return solve(*args)
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, _):
            args.workers = 8
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(16))), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=detect_board), \
                    patch.object(basalt, 'prepare_bag', side_effect=prepare_bag), \
                    patch.object(basalt, 'estimate_intrinsics', side_effect=solve_a):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            conversions = [Path(command[command.index('--out')+1]).name for command in commands if '--euroc' in command and '--out' in command]
            self.assertEqual(conversions.count('camera_intrinsics.bag'), 1)
            self.assertEqual(conversions.count('camera_imu.bag'), 1)
            details = self.read_result(args)['execution']['details']
            self.assertTrue(details['A.detect']['background'])
            self.assertTrue(details['camera_imu.bag']['background'])
            self.assertIn('camera_imu.bag_wait', details)
            with patch.object(basalt, 'prepare_bag', side_effect=AssertionError('completed run must not convert')), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=AssertionError('completed run must not detect')):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)

    def test_a_failure_cancels_detector_and_drops_queued_b_conversion(self):
        started, stopped = threading.Event(), threading.Event()
        detect = calibration_workflow._detect_board
        def detect_board(dataset, execution, board, role, identity, **options):
            if role != 'A':
                return detect(dataset, execution, board, role, identity, **options)
            started.set()
            self.assertTrue(options['cancelled'].wait(5))
            stopped.set()
            raise RuntimeError('cancelled detector')
        def solve_a(*args):
            self.assertTrue(started.wait(5))
            raise RuntimeError('A solver failed')
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, _):
            args.workers = 8
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(16))), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=detect_board), \
                    patch.object(basalt, 'estimate_intrinsics', side_effect=solve_a):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            self.assertTrue(stopped.is_set())
            self.assertEqual(commands, [])
            self.assertEqual(self.read_result(args)['execution']['error']['step'], Step.INTRINSICS)

    def test_background_b_conversion_failure_preserves_a_and_stops_b_solver(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp),
                fail_command=('camera_imu.log', False)) as (args, commands, _):
            args.workers = 8
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(16))):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            doc = self.read_result(args)
            self.assertIn(Step.INTRINSICS, doc['measurements'])
            self.assertEqual(doc['execution']['error']['step'], Step.CAMERA_IMU)
            self.assertFalse(any('basalt_calibrate_imu' in ' '.join(command) for command in commands))

    def test_changed_checks_apply_on_rerun(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertEqual(self.read_result(args)['evaluation']['decision'], Decision.ACCEPTED)
            override = Path(tmp) / 'strict.yaml'
            override.write_text('checks:\n  ate_fail_mm: 3.0\n  ate_warn_mm: 1.0\n')
            args.config = override
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            self.assertEqual(self.read_result(args)['evaluation']['decision'], Decision.REJECTED)

    def test_corrupted_solver_artifact_triggers_clean_recompute(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            (Path(args.out) / 'calibration.json').write_text('corrupt')
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            tcal.describe(Path(args.out), 'registry')

    def test_locked_output_rejects_concurrent_run(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            before = (Path(args.out) / 'report.txt').read_bytes()
            args.force = True
            with locked(Path(args.out) / 'run', name='.lock'):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 2)
            self.assertEqual((Path(args.out) / 'report.txt').read_bytes(), before)

    def test_untracked_directory_is_reset_cleanly_in_place(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            output = Path(args.out)
            output.mkdir()
            (output / 'stale.txt').write_text('historical result')
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertFalse((output / 'stale.txt').exists())
            self.assertTrue((output / 'report.txt').is_file())

    def test_resume_verify_skips_decode_detection_and_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            args.video = args.c
            selected = dict(device_record(), serial='camera')
            with patch.object(registry, 'resolve_insv', return_value=selected):
                self.assertEqual(calibration_workflow.verify(inputs.parse_verify_args(args)), 0)
                with patch.object(calibration_recordings, 'build', side_effect=AssertionError('must reuse')):
                    self.assertEqual(calibration_workflow.verify(inputs.parse_verify_args(args)), 0)
            self.assertEqual(trajectory_validation.trajectory_check.call_count, 1)

    def test_cli_verify_reuses_existing_result(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            output = args.c.parent / f'{args.c.stem}_calibration_verification'
            command = ['verify', str(args.c)]
            selected = dict(device_record(), serial='camera')
            with patch.object(registry, 'resolve_insv', return_value=selected):
                self.assertEqual(calib_cli.main(command), 0)
                record = output / 'run/record.json'
                original = record.read_bytes()
                with patch.object(calibration_recordings, 'build', side_effect=AssertionError('must reuse')):
                    self.assertEqual(calib_cli.main(command), 0)
                self.assertEqual(trajectory_validation.trajectory_check.call_count, 1)
                self.assertEqual(record.read_bytes(), original)

    def test_run_writes_installable_bundle_with_mocked_solver(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, install):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            out = Path(args.out)
            report = self.read_result(args)
            self.assertEqual(report['evaluation']['decision'], Decision.ACCEPTED)
            self.assertEqual(report['subject']['serial'], "camera")
            trajectory_validation.trajectory_check.assert_called_once()
            self.assertEqual(trajectory_validation.trajectory_check.call_args.kwargs['tag'], 'candidate')
            self.assertNotIn('sample_trajectory', report['measurements'])
            self.assertEqual({call.args[0].name for call in board_detection.detect_all.call_args_list}, {'A', 'C'})
            self.assertNotIn('coverage', result_io.measurement(report, Step.CAMERA_IMU))
            self.assertNotIn('camera_imu.observations', {row['id'] for row in report['evaluation']['checks']})
            self.assertNotIn('样例轨迹对照', (out / 'report.txt').read_text())
            tcal.describe(out, "registry")
            self.assertEqual(len(commands), 5)  # A bag, A solve, B bag, B solve, D check
            for command in (commands[0], commands[2]):
                self.assertEqual(command[1:3], ['-m', 'umi.calibration.euroc_to_bag'])
            self.assertEqual(commands[4][1:3], ['-m', 'umi.calibration.imu_physical_check'])
            self.assertIn("--fixed-scale-opt-offset", commands[3])
            self.assertFalse((out / "run" / "work").exists())
            self.assertEqual({p.name for p in out.iterdir()}, {"report.txt", "calibration.json", "manifest.json", "run"})
            self.assertFalse((out / "run" / "work" / "camera_imu").exists())
            self.assertTrue((out / "calibration.json").is_file())
            self.assertEqual(list(out.rglob("*.cereal")), [])
            self.assertEqual({str(path.relative_to(out)) for path in out.rglob('*') if path.is_file()}, {
                'report.txt', 'calibration.json', 'manifest.json', 'run/.lock', 'run/record.json',
                'run/logs/camera_intrinsics.log', 'run/logs/camera_imu.log',
                'run/logs/gravity_check.log', 'run/logs/factory_error.log'})  # Fake INSV has no factory metadata.
            document = json.loads((out / 'run/record.json').read_text())
            self.assertEqual(document['execution']['status'], 'complete')
            self.assertEqual(document['schema_version'], 3)
            self.assertNotIn('report', document)
            self.assertNotIn('parameters', document['measurements'][Step.CAMERA_IMU]['data'])
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertEqual(manifest['camera_serial'], 'camera')
            self.assertEqual(manifest['lens'], 'front')
            self.assertNotIn('T_imu_cam', manifest)
            self.assertNotIn('cam_time_offset_ns', manifest)
            self.assertEqual(manifest['files']['calibration.json'], artifact_identity.file_hash(out / 'calibration.json'))
            before = {str(path.relative_to(out)): path.read_bytes() for path in out.rglob('*') if path.is_file()}
            self.assertEqual(result_io.measurement(result_io.load_result(out), Step.TRAJECTORY), result_io.measurement(report, Step.TRAJECTORY))
            self.assertEqual({str(path.relative_to(out)): path.read_bytes() for path in out.rglob('*') if path.is_file()}, before)
            self.assertFalse((out / 'run/work').exists())
            install.assert_not_called()

    def test_interruption_marks_run_incomplete_until_resumed(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            cfg = Path(tmp) / 'new_imu.yaml'
            cfg.write_text('imu:\n  gyro_noise: 0.0003\n')
            args.config = cfg
            with patch.object(basalt, 'estimate_camera_imu', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    calibration_workflow.run(inputs.parse_run_args(args))
            with self.assertRaisesRegex(ValueError, '尚未完成'):
                result_io.load_result(Path(args.out), complete=True)

    def test_solver_failure_preserves_completed_evidence_and_stops(self):
        for failed_log, stage, command_count in [
            (('camera_intrinsics.log', False), Step.INTRINSICS, 1), (('camera_intrinsics.log', True), Step.INTRINSICS, 2),
            (('camera_imu.log', False), Step.CAMERA_IMU, 3), (('camera_imu.log', True), Step.CAMERA_IMU, 4),
        ]:
            with self.subTest(failed_log=failed_log), tempfile.TemporaryDirectory() as tmp:
                with self.simulation(Path(tmp), fail_command=failed_log) as (args, commands, install):
                    self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
                    report = self.read_result(args)
                    self.assertEqual(report['evaluation']['decision'], Decision.INCOMPLETE)
                    self.assertEqual(report['execution']['error']['step'], stage)
                    self.assertEqual({role for role, step in ROLE_STEPS.items() if step in report['measurements']}, set("ABCD"))
                    self.assertEqual(Step.INTRINSICS in report['measurements'], stage == Step.CAMERA_IMU)
                    self.assertNotIn(Step.TRAJECTORY, report['measurements'])
                    self.assertEqual(len(commands), command_count)
                    self.assertTrue((Path(args.out) / "run" / "work").exists())
                    self.assertTrue((Path(args.out) / "run" / "logs" / "stage_error.log").is_file())
                    install.assert_not_called()

    def test_extraction_failure_preserves_earlier_imu_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.simulation(Path(tmp), fail_recording="B") as (args, commands, install):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
                report = self.read_result(args)
                self.assertEqual(report['execution']['error']['step'], Step.PREPARE_CAMERA_IMU)
                self.assertEqual({role for role, step in ROLE_STEPS.items() if step in report['measurements']}, {"A"})
                self.assertEqual(commands, [])
                self.assertTrue((Path(args.out) / "run" / "work").exists())
                install.assert_not_called()

    def test_failed_stage_retains_work_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.simulation(Path(tmp), fail_command=('camera_imu.log', True)) as (args, _, _):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
                self.assertTrue((Path(args.out) / "run" / "work" / "ds" / "B").is_dir())

    def test_unexpected_c_detection_error_writes_failure_report(self):
        def detect(dataset, *args, **kwargs):
            if dataset.name == 'C':
                raise OSError('cannot read board image')
            return dict(n_frames=0, shape=None, dets={}, video_time_s=[])

        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, install):
            with patch.object(board_detection, 'detect_all', side_effect=detect):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            report = self.read_result(args)
            self.assertEqual(report['execution']['error']['step'], Step.TRAJECTORY)
            self.assertIn(Step.CAMERA_IMU, report['measurements'])
            self.assertIn(Step.GRAVITY, report['measurements'])
            self.assertTrue((Path(args.out) / 'manifest.json').is_file())
            self.assertIn('cannot read board image', report['execution']['error']['reason'])
            self.assertTrue((Path(args.out) / 'run' / 'work').exists())
            install.assert_not_called()

    def test_bad_identity_does_not_clear_existing_output_even_with_force(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, commands, install):
            output = Path(args.out)
            output.mkdir()
            saved = output / "previous-result.txt"
            saved.write_text("keep me")
            args.force = True
            with patch.object(registry, "read_insv_serial", side_effect=["camera", "other", "camera", "camera"]):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 2)
            self.assertEqual(saved.read_text(), "keep me")
            self.assertEqual(commands, [])
            install.assert_not_called()

    def test_install_requires_explicit_option_and_passing_verdict(self):
        for ate, expected in [(5.0, 0), (31.0, 1)]:
            with self.subTest(ate=ate), tempfile.TemporaryDirectory() as tmp:
                with self.simulation(Path(tmp), trajectory=AcceptanceTests().trajectory(ate=ate)) as (args, _, install):
                    args.install = True
                    self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), expected)
                    if expected == 0:
                        install.assert_called_once_with(Path(args.out), camera_serial="camera")
                    else:
                        install.assert_not_called()

    def test_verify_uses_the_same_measurements_and_report_layout(self):
        for ate, expected in [(5, Decision.ACCEPTED), (15, Decision.WARNINGS), (31, Decision.REJECTED)]:
            with self.subTest(ate=ate), tempfile.TemporaryDirectory() as tmp:
                with self.simulation(Path(tmp), trajectory=AcceptanceTests().trajectory(ate=ate)) as (args, commands, install):
                    args.video = args.c
                    args.video.touch()
                    selected = dict(device_record(), serial='camera')
                    with patch.object(registry, 'read_insv_serial', return_value='camera'), patch.object(registry, 'resolve_insv', return_value=selected):
                        self.assertEqual(calibration_workflow.verify(inputs.parse_verify_args(args)), int(expected == Decision.REJECTED))
                    report = self.read_result(args)
                    self.assertEqual(report['evaluation']['decision'], expected)
                    self.assertEqual(result_io.measurement(report, Step.TRAJECTORY)['ate_se3_rmse_mm'], ate)
                    self.assertIn('位置误差 RMSE', (Path(args.out) / 'report.txt').read_text())
                    self.assertEqual({p.name for p in Path(args.out).iterdir()}, {'report.txt', 'run'})
                    self.assertEqual((Path(args.out) / 'run' / 'work').exists(), expected == Decision.REJECTED)
                    self.assertEqual(commands, [])
                    install.assert_not_called()

    def test_verify_failures_identify_the_actual_stage(self):
        cases = [
            (calibration_recordings, 'build', Step.PREPARE_VALIDATION),
            (board_detection, 'detect_all', Step.TRAJECTORY),
            (trajectory_validation, 'trajectory_check', Step.TRAJECTORY),
        ]
        for module, operation, stage in cases:
            for error_type in (RuntimeError, OSError):
                with self.subTest(stage=stage, error=error_type), tempfile.TemporaryDirectory() as tmp:
                    with self.simulation(Path(tmp)) as (args, _, install):
                        args.video = args.c
                        args.video.touch()
                        selected = dict(device_record(), serial='camera')

                        def fail(*values, **options):
                            if operation == 'build':
                                values[1].mkdir(parents=True)
                            raise error_type('test failure')

                        with patch.object(registry, 'resolve_insv', return_value=selected), patch.object(module, operation, side_effect=fail):
                            self.assertEqual(calibration_workflow.verify(inputs.parse_verify_args(args)), 1)
                        report = self.read_result(args)
                        self.assertEqual(report['evaluation']['decision'], Decision.INCOMPLETE)
                        self.assertEqual(report['execution']['error']['step'], stage)
                        self.assertEqual(report['execution']['error']['reason'], 'test failure')
                        self.assertTrue(any(row['result'] == 'UNAVAILABLE' for row in report['evaluation']['checks']))
                        text = (Path(args.out) / 'report.txt').read_text()
                        self.assertIn(f'失败阶段：{stage.label}', text)
                        self.assertNotIn('录像读不了', text)
                        log = (Path(args.out) / 'run/logs/stage_error.log').read_text()
                        self.assertIn(error_type.__name__, log)
                        self.assertIn('test failure', log)
                        self.assertTrue((Path(args.out) / 'run/work').exists())
                        install.assert_not_called()

    def test_acceptance_error_preserves_measurements_and_failure_report(self):
        with tempfile.TemporaryDirectory() as tmp, self.simulation(Path(tmp)) as (args, _, _):
            with patch.object(acceptance, 'assess_intrinsics', side_effect=ValueError('invalid acceptance metric')):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            report = self.read_result(args)
            self.assertEqual(report['execution']['error']['step'], 'evaluation')
            self.assertEqual(report['execution']['error']['reason'], 'invalid acceptance metric')
            self.assertIn(Step.INTRINSICS, report['measurements'])
            self.assertTrue(set(ROLE_STEPS.values()) <= report['measurements'].keys())
            self.assertTrue((Path(args.out) / 'run/logs/stage_error.log').is_file())

    def test_both_workflows_publish_reports_before_cleanup(self):
        for command in ('run', 'verify'):
            for fail in (False, True):
                with self.subTest(command=command, fail=fail), tempfile.TemporaryDirectory() as tmp:
                    with self.simulation(Path(tmp)) as (args, _, _), ExitStack() as stack:
                        if command == 'verify':
                            args.video = args.c
                            args.video.touch()
                            selected = dict(device_record(), serial='camera')
                            stack.enter_context(patch.object(registry, 'resolve_insv', return_value=selected))
                        if fail:
                            stack.enter_context(patch.object(board_detection, 'detect_all', side_effect=RuntimeError('board failure')))
                        original_rmtree = calibration_workflow.shutil.rmtree
                        cleanups = []

                        def cleanup(directory, *values, **options):
                            if Path(directory) == Path(args.out) / 'run/work':
                                published = self.read_result(args)
                                self.assertEqual(published['evaluation']['decision'], Decision.INCOMPLETE if fail else Decision.ACCEPTED)
                                self.assertTrue((Path(args.out) / 'report.txt').is_file())
                                cleanups.append(directory)
                            return original_rmtree(directory, *values, **options)

                        stack.enter_context(patch.object(calibration_workflow.shutil, 'rmtree', side_effect=cleanup))
                        request = inputs.parse_run_args(args) if command == 'run' else inputs.parse_verify_args(args)
                        result = calibration_workflow.run(request) if command == 'run' else calibration_workflow.verify(request)
                        self.assertEqual(result, int(fail))
                        self.assertEqual(len(cleanups), int(not fail))

    def test_interrupted_workflows_keep_checkpoints_and_work(self):
        for command in ('run', 'verify'):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as tmp:
                with self.simulation(Path(tmp)) as (args, _, _), ExitStack() as stack:
                    if command == 'verify':
                        args.video = args.c
                        args.video.touch()
                        selected = dict(device_record(), serial='camera')
                        stack.enter_context(patch.object(registry, 'resolve_insv', return_value=selected))
                    stack.enter_context(patch.object(board_detection, 'detect_all', side_effect=KeyboardInterrupt))
                    request = inputs.parse_run_args(args) if command == 'run' else inputs.parse_verify_args(args)
                    with self.assertRaises(KeyboardInterrupt):
                        if command == 'run':
                            calibration_workflow.run(request)
                        else:
                            calibration_workflow.verify(request)
                    self.assertTrue((Path(args.out) / 'run/work').exists())
                    checkpoint = json.loads((Path(args.out) / 'run/record.json').read_text())
                    self.assertTrue(any(item['status'] == 'failed' for item in checkpoint['execution']['timings'].values()))


class ReportAndCliTests(unittest.TestCase):
    def test_run_arguments_still_dispatch(self):
        with patch.object(calibration_workflow, "run", return_value=0) as run:
            rc = calib_cli.main(["run", "front", "--tag-size-mm", "36", "--install"])
            self.assertEqual(rc, 0)
            request = run.call_args.args[0]
            self.assertEqual(request.folder, Path('front'))
            self.assertEqual(request.lens, 'front')
            self.assertIsNone(request.recordings)
            self.assertEqual(request.tag_size_mm, 36)
            self.assertTrue(request.install)

    def test_removed_options_are_rejected_even_for_dry_run(self):
        for removed in ('--resume', '--force', '--workers', '--cores', '--show-config', '--keep-work'):
            with self.subTest(removed=removed), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                calib_cli.main(['run', 'front', '--dry-run', removed])
            self.assertEqual(error.exception.code, 2)

    def test_verify_arguments_dispatch_to_workflow(self):
        with patch.object(calibration_workflow, 'verify', return_value=1) as verify:
            result = calib_cli.main(['verify', 'C.insv', '--tag-size-mm', '36'])
        self.assertEqual(result, 1)
        request = verify.call_args.args[0]
        self.assertEqual(request.video, Path('C.insv'))
        self.assertIsNone(request.output)
        self.assertEqual(request.tag_size_mm, 36)

    def test_invalid_recording_arguments_never_start_workflow(self):
        for folder in ('folder', 'Front', 'rear_ABCD', 'front/A', 'front/rear/A'):
            with self.subTest(folder=folder), patch.object(calibration_workflow, 'run') as run:
                self.assertEqual(calib_cli.main(['run', folder]), 2)
                run.assert_not_called()


# Independent geometry and >180 degree field-of-view regression checks.


class FactoryKb4Tests(unittest.TestCase):
    def test_forward_conversion_rejects_nonmonotonic_or_inaccurate_fit(self):
        mei = Mei(3000., 2995., 958., 963., 1., 0., 0., 0., .002, -.003)
        fitted = dict(kb4=dict(fx=20., fy=20., cx=960., cy=960., k1=0., k2=0., k3=0., k4=0.),
                      views={'1920': dict(minimum_radial_derivative=-1.)})
        limits = SimpleNamespace(maximum_fit_rms_px=2., maximum_fit_p99_px=3.)
        with patch.object(fit, 'fit', return_value=fitted):
            with self.assertRaisesRegex(ValueError, '单调'):
                fit.fit_forward(mei, limits)
            fitted['views']['1920']['minimum_radial_derivative'] = 1.
            with self.assertRaisesRegex(ValueError, '误差超限'):
                fit.fit_forward(mei, limits)

    def test_fit_uses_heldout_domain_and_records_tangential_approximation_error(self):
        mei = Mei(3000., 2995., 958., 963., 1., 0., 0., 0., .002, -.003)
        result = fit.fit(mei)
        self.assertEqual(result['status'], 'ok')
        self.assertTrue(result['diagnostic_only'])
        self.assertEqual(result['acceptance'], 'not_evaluated')
        self.assertEqual(result['resolution'], [1920, 1920])
        self.assertEqual(len(result['attempts']), 2)
        validation = result['views']['1920']
        self.assertIn('1440', result['views'])
        self.assertGreater(validation['regions']['all']['pixels']['rms'], .01)
        self.assertGreater(validation['minimum_radial_derivative'], 0.)
        self.assertEqual(validation['regions']['all']['pixels']['invalid'], 0)
        self.assertEqual(validation['rectangle_samples'], validation['disc_samples']+validation['outside_nominal_disc'])
        self.assertGreater(validation['outside_nominal_disc'], 0)
        self.assertGreater(validation['boundary']['pixels']['count'], 100)
        training = set(map(tuple, fit.grid(1920, fit.FIT_SIDE, .5)))
        heldout = set(map(tuple, fit.grid(1920, fit.VALIDATION_SIDE, .37)))
        self.assertFalse(training & heldout)
        self.assertLess(validation['opencv']['projection_agreement_pixels']['maximum'], 1e-9)
        json.dumps(result, allow_nan=False)

    def test_unproject_preserves_backward_rays_and_board_pnp_does_not_fold_them(self):
        kb = Kb4Model(450., 451., 720., 719., .04, -.005, .001, 0.)
        theta = np.radians([0., 35., 89., 90., 95., 110., 140.])
        rays = np.column_stack((np.sin(theta), np.zeros(len(theta)), np.cos(theta)))
        pixels = kb.project(rays)
        np.testing.assert_allclose(kb.unproject(pixels), rays, atol=1e-10)
        actual = board_pnp.kb4_unproject(pixels, Kb4(*vars(kb).values()))
        np.testing.assert_allclose(actual, rays, atol=1e-10)
        self.assertTrue((actual[4:, 2] < 0).all())
        # A tag seen entirely behind the lens cannot seed the forward PnP stage.
        grid = board_pnp.grid_points_3d(dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024))
        detections = {i: kb.project(points+[.2, .1, -.2]) for i, points in grid.items()}
        self.assertIsNone(board_pnp.pnp_from_detections(detections, Kb4(*vars(kb).values()), grid))

    def test_opencv_is_diagnostic_not_spherical_ground_truth(self):
        # The same model at both ends makes conversion error exactly zero,
        # but a 960 px disc with f=500 crosses the 90 degree ray angle.
        kb = Kb4Model(500., 500., 719.5, 719.5, 0., 0., 0., 0.)
        validation = fit.validate(kb, kb, 1440)
        self.assertLess(validation['regions']['all']['pixels']['maximum'], 1e-9)
        self.assertGreater(validation['theta_max_degrees'], 90.)
        self.assertGreater(validation['opencv']['inverse_mismatch_samples'], 0)
        self.assertGreater(validation['orb_slam3_inverse_limits']['clipped_radius_samples'], 0)
        self.assertGreater(validation['orb_slam3_inverse_limits']['backward_or_horizon_reference_samples'], 0)

    def test_forward_board_pose_survives_distorted_radius_above_opencv_clip(self):
        kb = Kb4Model(150., 151., 720., 719., .6, 0., 0., 0.)
        grid = board_pnp.grid_points_3d(dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024))
        translation = np.array([.5, -.1, .3])
        detections = {i: kb.project(points+translation) for i, points in grid.items()}
        radius = np.linalg.norm((np.concatenate(list(detections.values()))-[kb.cx, kb.cy])/[kb.fx, kb.fy], axis=1)
        self.assertGreater(radius.max(), np.pi/2)
        pose = board_pnp.pnp_from_detections(detections, Kb4(*vars(kb).values()), grid)
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(pose['T_bc'][:3, 3], -translation, atol=1e-7)

    def test_narrow_rays_still_match_opencv_and_crop_resize_conventions(self):
        kb = Kb4Model(1000., 1001., 719.5, 719.5, .02, -.001, 0., 0.)
        validation = fit.validate(kb, kb, 1440)
        self.assertEqual(validation['opencv']['inverse_mismatch_samples'], 0)
        self.assertLess(validation['roundtrip_pixels']['maximum'], 1e-9)
        pixels = np.array([[0., 0.], [720., 600.], [1439., 1439.]])
        np.testing.assert_allclose(kb.unproject(pixels), kb.full_view().unproject(pixels+240), atol=1e-12)
        from umi.core.frame import scale_intrinsics
        scaled = scale_intrinsics(vars(kb), 1440, 720)
        np.testing.assert_allclose(Kb4Model(**scaled).unproject((pixels+.5)*.5-.5), kb.unproject(pixels), atol=1e-12)

    def test_folds_and_invalid_domains_cannot_be_silently_accepted(self):
        kb = Kb4Model(500., 500., 720., 720., -1., 0., 0., 0.)
        self.assertLess(fit.minimum_radial_derivative(kb, 1.), 0.)
        self.assertTrue(np.isnan(kb.project([[0., 0., -1.]])).all())
        self.assertEqual(fit.stats([1., np.nan])['invalid'], 1)
        mei = Mei(.001, .001, -10000., -10000., 2., 0., 0., 0., 0., 0.)
        with self.assertRaisesRegex(ValueError, '有效射线不足'):
            fit.fit(mei)


"""Factory optical diagnostics: geometry, held-out evidence and workflow isolation."""


def offset():
    first = [1.94817, 4625., 4624., 2970., 2990., 1., 2., 90., 0., 0., 0.,
             .39, 1.24, -3.86, -.0001, -.002, 11904., 5952., 71.]
    second = first.copy()
    second[3] += 5952
    second[8:11] = [.001, -.0001, -.026]
    return '_'.join(map(str, [2., *first, *second, 199424.]))


class FactoryGeometryTests(unittest.TestCase):
    def test_metadata_blocks_preserve_identity_and_unsupported_formats_are_refused(self):
        parsed = optical.parse_offset(offset())
        self.assertEqual(parsed['mapping_status'], 'fixed')
        self.assertEqual(parsed['lens_assignment'], {'working': 1, 'environment': 0})
        self.assertEqual([lens['role'] for lens in parsed['lenses']], ['environment', 'working'])
        self.assertEqual(parsed['lenses'][1]['lens_type'], 71)
        self.assertEqual(parsed['lenses'][1]['tz'], -.026)
        self.assertEqual(parsed['lenses'][0]['roll'], 90.)
        for raw in (None, '2_bad', offset()+'_0', offset().replace('4625.0', 'nan'),
                    offset().replace('11904.0', '11903.0'), '1_'+offset().split('_', 1)[1]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                optical.parse_offset(raw)

    def test_half_offset_and_crop_preserve_rays(self):
        native = optical.parse_offset(offset())
        a = optical.lens_model(native['lenses'][0], 1920)
        b = optical.lens_model(native['lenses'][1], 1920)
        crop = optical.lens_model(native['lenses'][0], 1440)
        np.testing.assert_allclose([a.cx, a.cy], [b.cx, b.cy])
        rays = np.array([[0., 0., 1.], [.4, -.2, 1.], [-.6, .7, 1.]])
        np.testing.assert_allclose(a.project(rays)-240, crop.project(rays))
        np.testing.assert_allclose(a.unproject(a.project(rays)), rays/np.linalg.norm(rays, axis=1)[:, None], atol=1e-9)
        self.assertEqual(a.fx, 4625*1920/5952)

    def test_kb4_matches_opencv_and_invalid_rays_are_masked(self):
        model = optical.Kb4Model(530., 531., 720., 721., .1, -.05, .02, -.003)
        rays = np.array([[0., 0., 1.], [.6, .2, 1.], [-1., .5, 1.]])
        K = np.array([[model.fx, 0, model.cx], [0, model.fy, model.cy], [0, 0, 1.]])
        expected = cv2.fisheye.projectPoints(rays[:, None], np.zeros(3), np.zeros(3), K,
            np.array([model.k1, model.k2, model.k3, model.k4]))[0][:, 0]
        np.testing.assert_allclose(model.project(rays), expected)
        np.testing.assert_allclose(model.unproject(expected), rays/np.linalg.norm(rays, axis=1)[:, None], atol=1e-10)
        mei = optical.lens_model(optical.parse_offset(offset())['lenses'][0], 1920)
        self.assertTrue(np.isnan(mei.project([[0., 0., -1.]])).all())
        self.assertTrue(np.isnan(mei.unproject([[1e9, 1e9]])).all())

    def test_full_view_separates_extrapolation_and_exports_heatmap(self):
        native = optical.parse_offset(offset())
        mei = optical.lens_model(native['lenses'][0], 1920)
        kb = optical.Kb4Model(530., 530., 720., 720., .1, -.05, .02, -.003)
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp)/'rays.png'
            result = factory.ray_comparison(kb.full_view(), mei, 1920, image)
            self.assertGreater(result['regions']['outside_measured_crop']['sampled_points'], 0)
            self.assertGreater(result['regions']['measured_crop']['angular_degrees']['count'], 0)
            self.assertEqual(cv2.imread(str(image)).shape, (520, 520, 3))
            json.dumps(result, allow_nan=False)


class HeldoutComparisonTests(unittest.TestCase):
    def setUp(self):
        self.model = optical.Kb4Model(530., 531., 960., 961., .1, -.05, .02, -.003)
        self.grid = board_pnp.grid_points_3d(dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024))
        R = cv2.Rodrigues(np.array([.12, -.25, .07]))[0]
        self.detections = {i: self.model.project(p@R.T+[-.09, -.08, .45]) for i, p in self.grid.items()}

    def test_heldout_tags_are_not_used_to_fit_pose(self):
        perfect = factory.fit_board(self.model, self.detections, self.grid)
        self.assertLess(perfect['errors'].max(), 1e-5)
        changed = copy.deepcopy(self.detections)
        for tag in sorted(changed)[::3]:
            changed[tag] += [5., 0.]
        result = factory.fit_board(self.model, changed, self.grid)
        np.testing.assert_allclose(result['errors'], 5., atol=1e-5)
        np.testing.assert_allclose(result['fit_errors'], perfect['fit_errors'], atol=1e-5)

    def test_statistics_use_common_frames_and_report_failures(self):
        class Invalid:
            def unproject(self, pixels):
                return np.full((len(pixels), 3), np.nan)
        summary, _, common = factory.board_comparison({0: self.detections},
            dict(kb4=self.model, bad=Invalid()), self.grid, 1440)
        self.assertEqual(common, [])
        self.assertEqual(summary['models']['kb4']['successful_frames'], 1)
        self.assertEqual(summary['models']['kb4']['heldout_pixels']['count'], 0)
        self.assertTrue(summary['models']['bad']['failures'])

    def test_comparison_artifacts_survive_work_cleanup_and_corruption_invalidates_reuse(self):
        native = optical.parse_offset(offset())
        native['lenses'].reverse()  # Select metadata identity, not the list position.
        native.update(serial='camera', firmware='test', camera_model='Insta360 X3')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration = root/'calibration.json'
            calibration.write_text('{}')
            (root/'factory').mkdir()
            for size in (1440, 1920):
                (root/f'factory/{size}_mei_lens0_rays.png').write_bytes(b'old v1 plot')
            obs = {1920: {0: self.detections}, 1440: {0: {k: p-240 for k, p in self.detections.items()}}}
            with patch.object(board_pnp, 'read_kb4', return_value=Kb4(*vars(self.model).values())), \
                 patch.object(factory, '_observations', return_value=(obs, {0: np.full((1920, 1920), 80, np.uint8)}, {0: 1.}, [])):
                result = factory.compare(Path('C.insv'), dict(consistent=True, recordings=dict(C=native)),
                    calibration, {}, dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024), None, root)
            self.assertEqual(result['status'], 'ok')
            self.assertEqual(result['fits']['lens0']['status'], 'ok')
            self.assertEqual(result['fits']['lens1']['status'], 'ok')
            self.assertTrue((root/'factory/kb4_fit.json').is_file())
            self.assertEqual(calibration.read_text(), '{}')
            self.assertTrue(factory.reusable(root, result))
            self.assertEqual(result['views']['1920']['role'], 'measured_full_view')
            self.assertEqual(result['views']['1440']['role'], 'centred_1440_subcrop')
            self.assertEqual(result['mapping_status'], 'fixed')
            self.assertEqual(result['lens_assignment'], {'working': 1, 'environment': 0})
            self.assertEqual(len(result['native']['recordings']['C']['lenses']), 2)
            for size, view in result['views'].items():
                self.assertEqual(set(view['candidates']), {'mei_lens1'})
                self.assertEqual(set(view['board']['models']), {'kb4', 'mei_lens1', 'factory_fitted_kb4'})
                self.assertAlmostEqual(view['candidates']['mei_lens1']['parameters']['fx'], 4625*1920/5952)
                self.assertFalse((root/f'factory/{size}_mei_lens0_rays.png').exists())
            self.assertFalse(factory.reusable(root, dict(result, method_version=1)))
            text = '\n'.join(reports.factory_comparison_lines(result))
            self.assertIn('不参与标定验收', text)
            self.assertIn('1920×1920', text)
            self.assertIn('lens1 = 工作镜头', text)
            self.assertIn('未替代实测 A', text)
            self.assertIn('历史报告', '\n'.join(reports.factory_comparison_lines(
                dict(result, mapping_status='unverified_candidates'))))
            fit_path = root/'factory/kb4_fit.json'
            original_fit = fit_path.read_bytes()
            fit_path.write_bytes(b'broken')
            self.assertFalse(factory.reusable(root, result))
            fit_path.write_bytes(original_fit)
            self.assertTrue(factory.reusable(root, result))
            (root/'factory/1440_mei_lens1_rays.png').write_bytes(b'broken')
            self.assertFalse(factory.reusable(root, result))

    def test_fitted_parameters_survive_unavailable_board_video(self):
        native = optical.parse_offset(offset())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration = root/'calibration.json'
            calibration.write_text('{}')
            with patch.object(board_pnp, 'read_kb4', return_value=Kb4(*vars(self.model).values())), \
                 patch.object(factory, '_observations', side_effect=ValueError('bad video')):
                result = factory.compare(Path('C.insv'), dict(consistent=True, recordings=dict(C=native)),
                    calibration, {}, dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024), None, root)
            self.assertEqual(result['status'], 'partial')
            self.assertEqual(result['fits']['lens0']['status'], 'ok')
            self.assertEqual(result['fits']['lens1']['status'], 'ok')
            self.assertEqual(result['views']['1440']['board']['common_frames'], 0)
            self.assertIn('bad video', '\n'.join(reports.factory_comparison_lines(result)))
            self.assertFalse(factory.reusable(root, result))

    def test_environment_fit_failure_does_not_remove_working_lens_board_evidence(self):
        native = optical.parse_offset(offset())
        native['lenses'][0]['fx'] = 1.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration = root/'calibration.json'
            calibration.write_text('{}')
            (root/'factory').mkdir()
            stale = root/'factory/1440_lens0_kb4_fit_pixels.png'
            stale.write_bytes(b'old successful diagnostic')
            obs = {1920: {0: self.detections}, 1440: {0: {k: p-240 for k, p in self.detections.items()}}}
            with patch.object(board_pnp, 'read_kb4', return_value=Kb4(*vars(self.model).values())), \
                 patch.object(factory, '_observations', return_value=(obs, {}, {0: 1.}, [])):
                result = factory.compare(Path('C.insv'), dict(consistent=True, recordings=dict(C=native)),
                    calibration, {}, dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024), None, root)
            self.assertEqual(result['status'], 'partial')
            self.assertEqual(result['fits']['lens0']['status'], 'failed')
            self.assertEqual(result['fits']['lens1']['status'], 'ok')
            self.assertEqual(result['views']['1440']['board']['common_frames'], 1)
            self.assertFalse(stale.exists())
            self.assertFalse(factory.reusable(root, result))


class AutomaticWorkflowTests(unittest.TestCase):
    def test_factory_failure_after_metadata_keeps_raw_parameters(self):
        native = dict(consistent=True, recordings={'C': optical.parse_offset(offset())})
        with tempfile.TemporaryDirectory() as tmp, FullWorkflowTests().simulation(Path(tmp)) as (args, _, _):
            with patch.object(factory, 'sources', return_value=native), \
                 patch.object(factory, 'compare', side_effect=ValueError('video decode failed')):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            doc = result_io.load_result(Path(args.out))
            self.assertEqual(result_io.measurement(doc, Step.FACTORY)['native'], native)
            self.assertIn('video decode failed', (Path(args.out)/'report.txt').read_text())

    def test_default_run_records_nonfatal_factory_failure_and_preserves_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp, FullWorkflowTests().simulation(Path(tmp)) as (args, _, _):
            with patch.object(factory, 'sources', side_effect=ValueError('missing offset_v3')) as read:
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            read.assert_called_once()
            doc = result_io.load_result(Path(args.out))
            self.assertEqual(doc['execution']['status'], 'complete')
            self.assertEqual(result_io.measurement(doc, Step.FACTORY)['status'], 'comparison_failed')
            self.assertIn('missing offset_v3', (Path(args.out)/'report.txt').read_text())
            self.assertTrue((Path(args.out)/'run/logs/factory_error.log').is_file())

    def test_factory_success_is_automatic_and_reused_after_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp, FullWorkflowTests().simulation(Path(tmp)) as (args, _, _):
            root = Path(args.out)
            def compare(*arguments, **options):
                self.assertEqual(options['lens'], 'front')
                self.assertEqual(options['intrinsics_source'], 'measured')
                path = arguments[6]/'factory/comparison.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{}')
                return dict(status='ok', method_version=factory.METHOD_VERSION,
                    mapping_status='fixed', native=dict(consistent=True), views={},
                    artifacts={'factory/comparison.json': artifact_identity.file_hash(path)})
            with patch.object(factory, 'sources', return_value={}), patch.object(factory, 'compare', side_effect=compare) as call:
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
                self.assertFalse((root/'run/work').exists())
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
                self.assertEqual(call.call_count, 1)
                (root/'factory/comparison.json').write_text('changed')
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
                self.assertEqual(call.call_count, 2)
                self.assertEqual((root/'factory/comparison.json').read_text(), '{}')


# Source selection must keep B, lenses, maps, and current registry assets paired.


def native():
    data = optical.parse_offset(offset())
    data.update(serial='camera', firmware='test', camera_model='Insta360 X3')
    return data


def factory_bundle(root, *, source='factory', lens='front'):
    raw = json.loads(SAMPLE_CAMERA_JSON.read_text())
    path = root/'input.json';write_json(path,raw)
    camera = calibration_assets.read_basalt(path)
    digest = origin.optical_hash(camera)
    details = dict(camera_serial='camera', lens=lens, lens_index=1 if lens=='front' else 0,
        b_intrinsics_sha256=digest, geometry=dict(kind='kb4_forward', maximum_ray_angle_degrees=85.),
        native=dict(recordings=dict(B=native())), limits=dict(maximum_recording_ray_difference_deg=.1))
    proof = dict(camera_serial='camera', lens=lens, intrinsics_source=source,
        b_intrinsics_sha256=digest, extrinsics_source='measured_with_selected_intrinsics', factory_intrinsics=details)
    bundle = root/'bundle'
    calibration_assets.make_result(path,bundle,provenance=proof)
    return bundle


class SourceTests(unittest.TestCase):
    def test_calibration_source_is_chosen_per_run_and_scene_reads_only_the_kit(self):
        parser = calib_cli.build_parser()
        self.assertEqual(parser.parse_args(['run', 'front']).intrinsics_source, 'measured')
        self.assertEqual(parser.parse_args(['run', 'front', '--intrinsics', 'factory']).intrinsics_source, 'factory')
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            parser.parse_args(['run', 'front', '--intrinsics', 'bogus'])
        self.assertIsNone(parser.parse_args(['devices']).__dict__.get('intrinsics_source'))
        for command in ('run', 'build'):
            with self.assertRaises(SystemExit):
                scene_cli.build_parser().parse_args([command, 'batch', '--intrinsics-source', 'factory'])
        with self.assertRaisesRegex(ValueError, '未知项'):
            batches_kit.select_kit(dict(kit='rig', intrinsics_source='factory'))

    def test_measured_and_factory_versions_coexist_and_wrong_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);idx=root/'registry/index.json';write_json(idx,dict(kind='umi_device_registry',version=3,devices={}))
            with patch.multiple(registry,ROOT=idx.parent,INDEX=idx,CAMERAS=idx.parent/'cameras'):
                measured=factory_bundle(root/'measured',source='measured')
                first=registry.register('camera',measured)
                factory=factory_bundle(root/'factory')
                second=registry.register('camera',factory)
                self.assertNotEqual(first['calibration_version'],second['calibration_version'])
                self.assertEqual(registry.get('camera',intrinsics_source='measured')['calibration_version'],first['calibration_version'])
                self.assertEqual(registry.get('camera',intrinsics_source='factory')['calibration_version'],second['calibration_version'])
                with self.assertRaisesRegex(ValueError,'来源'):
                    registry.get('camera',calibration=first['calibration_version'],intrinsics_source='factory')
                self.assertEqual(registry.get('camera')['calibration_version'],first['calibration_version'])
                index = json.loads(idx.read_text())
                record = index['devices']['camera']
                self.assertNotIn('calibration', record)
                record.pop('calibration_sources')
                record['calibration'] = second['calibration_version']
                write_json(idx, index)
                written = idx.read_bytes()
                self.assertEqual(registry.get('camera')['calibration_version'], second['calibration_version'])
                self.assertEqual(idx.read_bytes(), written)

    def test_factory_bundle_refuses_intrinsics_replaced_without_matching_B(self):
        with tempfile.TemporaryDirectory() as d:
            bundle=factory_bundle(Path(d))
            self.assertEqual(calibration_assets.describe(bundle,'user')['intrinsics_source'],'factory')
            raw=json.loads((bundle/'calibration.json').read_text());raw['value0']['intrinsics'][0]['intrinsics']['fx']+=2
            write_json(bundle/'calibration.json',raw)
            manifest=json.loads((bundle/'manifest.json').read_text());manifest['files']['calibration.json']=artifact_identity.file_hash(bundle/'calibration.json');write_json(bundle/'manifest.json',manifest)
            with self.assertRaisesRegex(calibration_assets.CalibrationError,'匹配'):
                calibration_assets.describe(bundle,'user')

    def test_b_solver_cannot_publish_a_different_intrinsic_model(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=json.loads(SAMPLE_CAMERA_JSON.read_text());path=root/'input.json';write_json(path,raw)
            camera=SimpleNamespace(calibration_json=path)
            changed=copy.deepcopy(raw);changed['value0']['intrinsics'][0]['intrinsics']['k1']+=.01;bad=root/'bad.json';write_json(bad,changed)
            execution=SimpleNamespace(paths=RunPaths(root/'result'))
            with patch.object(basalt,'_run_solver',return_value=(bad,{})),self.assertRaisesRegex(ValueError,'改动'):
                basalt.estimate_camera_imu(None,{},camera,config.load('calibration').values.imu,execution)
            self.assertFalse(execution.paths.calibration.exists())

    def test_frozen_kit_keeps_lens_versions_and_rejects_obsolete_profiles(self):
        with tempfile.TemporaryDirectory() as d:
            tcp = Path(d) / 'tcp.json'
            write_json(tcp, dict(units='metres', T_camera_tcp=dict(R_rows=np.eye(3).tolist(), t_m=[0., 0., 0.])))
            frozen = dict(serial='camera', calibration='002', rear_calibration='rear_002',
                          intrinsics_source='factory', rear_intrinsics_source='factory', gripper=dict(tcp=str(tcp)))
            declaration = dict(id='kit', arms=dict(left=frozen))
            self.assertEqual(kit_inputs.validate_kit(declaration)['arms']['left'], frozen)
            frozen['calibrations'] = {'factory': {'front': '002', 'rear': 'rear_002'}}
            with self.assertRaisesRegex(ValueError, '套件资产快照'):
                kit_inputs.validate_kit(declaration)

    def test_map_mismatch_is_rejected_even_with_identical_numeric_intrinsics(self):
        selected=SimpleNamespace(intrinsics_source='factory')
        camera=SimpleNamespace(serial='camera',selected=selected,asset_hashes=dict(front='same'))
        manifest=dict(inputs=dict(cameras=dict(left=dict(serial='camera',assets=dict(front='same'),intrinsics_source='measured'))))
        with self.assertRaisesRegex(ValueError,'来源不同'):
            map_repository.validate_map_calibrations({'left':camera},manifest)
        manifest['inputs']['cameras']['left']['intrinsics_source']='factory'
        map_repository.validate_map_calibrations({'left':camera},manifest)
        manifest['inputs']['cameras']['left']['assets']['front']='changed'
        with self.assertRaisesRegex(ValueError,'标定版本'):
            map_repository.validate_map_calibrations({'left':camera},manifest)

    def test_factory_image_evidence_is_required_and_finite_large_errors_warn(self):
        p=config.load('calibration').values
        a=dict(factory=dict(conversion_forward_pixels=dict(rms=.5,p99=1.),
            recording_ray_difference_degrees=dict(B=dict(maximum=0.))),
            image_validation=dict(common_frames=0,heldout_pixels=dict(rms=None,count=0)),
            coverage=dict(reach_radius_percentile=.8,coverage_percentile=99,coverage_reach_threshold=.5,
                          frames_reaching_by_direction=dict(right=4,left=4,up=4,down=4)))
        self.assertEqual(acceptance.decision(acceptance.assess_factory_intrinsics(a,p.checks,p.factory)).value,'incomplete')
        a['image_validation']=dict(common_frames=12,heldout_pixels=dict(rms=8.,count=100))
        self.assertEqual(acceptance.decision(acceptance.assess_factory_intrinsics(a,p.checks,p.factory)).value,'accepted_with_warnings')
        a['image_validation']['heldout_pixels']['rms']=None
        self.assertEqual(acceptance.decision(acceptance.assess_factory_intrinsics(a,p.checks,p.factory)).value,'incomplete')
        a['image_validation']['heldout_pixels']['rms']=.7
        self.assertEqual(acceptance.decision(acceptance.assess_factory_intrinsics(a,p.checks,p.factory)).value,'accepted')

    def test_new_recording_cannot_silently_replace_the_frozen_factory_intrinsics(self):
        with tempfile.TemporaryDirectory() as d:
            bundle=factory_bundle(Path(d));proof=calibration_assets.describe(bundle,'user')['intrinsics_provenance']
            with patch.object(optical,'read_factory',return_value=native()):origin.check_recording(Path('video.insv'),proof)
            changed=native();changed['lenses'][1]['fx']*=1.02
            with patch.object(optical,'read_factory',return_value=changed),self.assertRaisesRegex(ValueError,'不一致'):
                origin.check_recording(Path('video.insv'),proof)


class FactoryWorkflowTests(unittest.TestCase):
    def test_both_lenses_skip_A_solver_validate_A_and_recompute_B(self):
        helper=FullWorkflowTests()
        for lens in ('front','rear'):
            with self.subTest(lens=lens),tempfile.TemporaryDirectory() as d,helper.simulation(Path(d)) as (args,commands,_):
                from umi.calibration.pipeline.inputs import parse_run_args
                request=parse_run_args(args)
                from dataclasses import replace
                request=replace(request,lens=lens,intrinsics_source='factory')
                def solve_b(dataset,grid,initial,imu,execution,**kw):
                    raw=json.loads(initial.calibration_json.read_text());raw['value0']['cam_time_offset_ns']=1000000
                    write_json(execution.paths.calibration,raw)
                    from umi.calibration.models import CameraImuResult
                    return CameraImuResult(execution.paths.calibration,calibration_assets.read_basalt(execution.paths.calibration),
                        dict(corners_per_frame=100,mean_reprojection_px=.3,rms_reprojection_px=.4))
                found=dict(n_frames=10,video_time_s=np.arange(10,dtype=float),dets={i:{} for i in range(10)})
                validation=dict(common_frames=10,heldout_pixels=dict(count=100,rms=.4),sufficient=True)
                with patch.object(diagnostic,'sources',return_value=dict(recordings={r:native() for r in 'ABCD'},consistent=True)), \
                     patch('umi.perception.orb.install.require_forward_kb4',return_value={}), \
                     patch.object(calibration_workflow,'_detect_board',return_value=(found,dict(elapsed_s=0))), \
                     patch.object(solver,'validate_images',return_value=validation), \
                     patch.object(calibration_workflow,'_compare_factory',return_value={}), \
                     patch.object(basalt,'estimate_camera_imu',side_effect=solve_b) as b, \
                     patch.object(basalt,'estimate_intrinsics') as measured_a:
                    code=calibration_workflow.run(request,trajectory_generator=(lambda *a,**kw:None) if lens=='rear' else None)
                self.assertIn(code,(0,1))
                doc=result_io.load_result(Path(args.out),complete=True)
                self.assertEqual(doc['subject']['intrinsics_source'],'factory')
                self.assertEqual(doc['measurements'][Step.INTRINSICS]['data']['factory']['lens_index'],1 if lens=='front' else 0)
                self.assertIn(Step.GRAVITY,doc['measurements']);self.assertIn(Step.TRAJECTORY,doc['measurements'])
                measured_a.assert_not_called();b.assert_called_once()
                self.assertTrue((Path(args.out)/'factory/intrinsics.json').is_file())
                self.assertEqual(calibration_assets.describe(Path(args.out),'user')['intrinsics_source'],'factory')
                self.assertIn('A 独立验证',(Path(args.out)/'report.txt').read_text())

class BatchSourceTests(unittest.TestCase):
    def test_source_switch_archives_snapshot_and_clears_incompatible_map(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);batch=root/'shelf/batch_001';batch.mkdir(parents=True)
            kits=root/'kits';gripper=kits/'rig/tcp.json'
            write_json(gripper,dict(units='metres',T_camera_tcp=dict(R_rows=np.eye(3).tolist(),t_m=[0.,0.,0.])))
            write_yaml(kits/'rig/kit.yaml',dict(arms=dict(left=dict(serial='camera',gripper=dict(tcp='tcp.json'),
                intrinsics=dict(front='measured',rear='factory')))))
            write_yaml(batch/'collection.yaml',dict(
                description='',
                map=dict(layout='shared', reference_arm='left'),
                backend=dict(mode='scene_map'),
                kit='rig', arms=['left']))
            def current_camera(serial, *, front, rear):
                return dict(serial=serial, calibration='001' if front == 'measured' else '002',
                    rear_calibration='rear_001' if rear == 'measured' else 'rear_002',
                    intrinsics_source=front, rear_intrinsics_source=rear)
            with patch.object(kit_inputs,'KITS',kits), patch.object(registry,'current_camera', side_effect=current_camera), \
                    patch.object(registry,'rear_path',side_effect=lambda serial,version:root/version):
                factory=kit_inputs.read_kit('rig',intrinsics_source='factory')
                video=batch/'mapping/video.insv';video.parent.mkdir();video.write_bytes(b'video')
                metadata=dict(serial='camera',sha256=artifact_identity.file_hash(video))
                with patch.object(batches.x3_metadata,'inspect',return_value=metadata):
                    current=batches.read_inputs(batch,intrinsics_source='measured')
                    path=batches.save_record(current)
                    previous=read_yaml(path);previous['map']=dict(version='deadbeef',manifest_sha256='0'*64);write_yaml(path,previous)
                    selected=replace(current,previous_record=previous,kit=factory,intrinsics_source='factory')
                    batches.save_record(selected)
                record=read_yaml(path)
                self.assertNotIn('map',record)
                session=batch_inputs.read_batch(path)
                self.assertEqual(session.kit['arms']['left']['calibration'],'002')
                archives=path.parent/'snapshots'
                self.assertFalse(archives.exists())
                self.assertEqual(read_yaml(batch/'collection.yaml'), dict(
                    description='',
                    map=dict(layout='shared', reference_arm='left'),
                    backend=dict(mode='scene_map'),
                    kit='rig', arms=['left']))

    def test_fixed_map_source_is_checked_without_task_reconstruction(self):
        kit=dict(arms=dict(left=dict(serial='camera',calibration='002',intrinsics_source='factory')))
        manifest=dict(inputs=dict(cameras=dict(left=dict(serial='camera',intrinsics_source='measured',calibration_version='001'))))
        with self.assertRaisesRegex(ValueError,'来源不同'):
            map_repository.validate_map_bindings(kit,manifest)

class SourceConfigurationTests(unittest.TestCase):
    def test_A_evidence_rules_can_be_rechecked_without_changing_computation(self):
        first=config.load('calibration')
        changed=config.load('calibration',overrides={'factory':{'holdout_warn_rms_px':3.,'minimum_holdout_frames':8}})
        self.assertEqual(first.computation_hash,changed.computation_hash)
        self.assertNotEqual(first.evaluation_hash,changed.evaluation_hash)
        geometry=config.load('calibration',overrides={'factory':{'maximum_recording_ray_difference_deg':.2}})
        self.assertNotEqual(first.computation_hash,geometry.computation_hash)


"""当前镜头来源、安装替换、历史冻结与混合来源的业务约定。"""


class CurrentLensSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root = self.root / 'registry'
        write_json(root / 'index.json', dict(kind='umi_device_registry', version=3, devices={}))
        for override in (patch.multiple(registry, ROOT=root, INDEX=root/'index.json', CAMERAS=root/'cameras'),
                         patch.object(kit_inputs, 'KITS', self.root/'kits')):
            override.start()
            self.addCleanup(override.stop)
        self.measured = registry.register('camera', factory_bundle(self.root/'measured', source='measured'))
        self.kit_path = kit_inputs.KITS/'rig/kit.yaml'
        write_yaml(self.kit_path, dict(arms=dict(right=dict(serial='camera',
            intrinsics=dict(front='measured', rear='factory'), gripper=dict(tcp='tcp.json')))))

    def rear(self, source, *, offset=0):
        raw = json.loads(SAMPLE_CAMERA_JSON.read_text())
        raw['value0']['cam_time_offset_ns'] += offset
        raw.update(kind='umi_rear_calibration', camera_serial='camera', lens='rear', validation=dict(verdict='PASS'))
        if source == 'factory':
            bundle = factory_bundle(self.root/'rear_factory', lens='rear')
            raw['provenance'] = json.loads((bundle/'manifest.json').read_text())['provenance']
        path = self.root/'rear.json'
        write_json(path, raw)
        return registry.register_rear(path)['version']

    def test_source_only_kit_defaults_and_readonly_resolution(self):
        original = self.kit_path.read_bytes()
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()}
        selected = kit_inputs.read_kit('rig')['arms']['right']
        self.assertEqual(selected['calibration'], self.measured['calibration_version'])
        self.assertEqual(selected['rear_intrinsics_source'], 'factory')
        self.assertNotIn('rear_calibration', selected)
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()})
        data = read_yaml(self.kit_path)
        del data['arms']['right']['intrinsics']
        write_yaml(self.kit_path, data)
        self.assertEqual(kit_inputs.read_kit('rig')['arms']['right'], selected)
        self.assertNotIn(b'calibration:', original)

    def test_install_updates_current_without_editing_kit_or_frozen_batch(self):
        batch = self.root/'scene/batch'
        write_yaml(batch/'collection.yaml', dict(
            description='',
            map=dict(layout='shared', reference_arm='left'),
            backend=dict(mode='scene_map'),
            kit='rig', arms=['right']))
        first = batches.read_inputs(batch, require_mapping=False)
        path = batches.save_record(first)
        frozen = path.read_bytes()
        original_kit = self.kit_path.read_bytes()
        bundle = factory_bundle(self.root/'new', source='measured')
        manifest = json.loads((bundle/'manifest.json').read_text())
        manifest['provenance']['new_measurement'] = True
        write_json(bundle/'manifest.json', manifest)
        current = registry.register('camera', bundle)
        self.assertNotEqual(current['calibration_version'], self.measured['calibration_version'])
        self.assertEqual(batch_inputs.read_batch(path).kit, first.kit)
        self.assertEqual(path.read_bytes(), frozen)
        self.assertEqual(self.kit_path.read_bytes(), original_kit)
        later = batches.read_inputs(batch, require_mapping=False)
        self.assertEqual(later.kit['arms']['right']['calibration'], current['calibration_version'])
        historical = registry.get('camera', calibration=self.measured['calibration_version'])
        self.assertEqual(historical['bundle_sha256'], self.measured['bundle_sha256'])
        # 更新发生在准备和提交之间时拒绝发布混合选择。
        with self.assertRaisesRegex(ValueError, '准备期间'):
            batches.save_record(replace(first, previous_record=read_yaml(path)))

    def test_each_lens_and_source_has_one_current_choice(self):
        old_rear = self.rear('measured')
        current_rear = self.rear('measured', offset=100)
        factory_rear = self.rear('factory')
        factory = registry.register('camera', factory_bundle(self.root/'factory'))
        self.assertEqual(registry.current_rear_version('camera', 'measured'), current_rear)
        self.assertEqual(registry.current_rear_version('camera', 'factory'), factory_rear)
        self.assertTrue(registry.rear_path('camera', old_rear).is_file())
        report = inventory.device_inventory()[0]
        self.assertEqual({row['version'] for row in report['versions']},
                         {self.measured['calibration_version'], factory['calibration_version'],
                          old_rear, current_rear, factory_rear})
        self.assertEqual(len({(row['lens'], row['intrinsics_source']) for row in report['versions']}), 4)
        chosen = kit_inputs.read_kit('rig')['arms']['right']
        self.assertEqual(chosen['calibration'], self.measured['calibration_version'])
        self.assertEqual(chosen['rear_calibration'], factory_rear)
        self.assertTrue(inventory.kit_status('rig')['ok'])
        self.assertTrue(inventory.kit_status('rig')['arms']['right']['dual_calibrations_available'])

    def test_current_inventory_ignores_archived_parameter_damage(self):
        archived = self.rear('measured')
        current = self.rear('measured', offset=100)
        registry.rear_path('camera', archived).write_text('{}')
        self.assertFalse(inventory.device_inventory()[0]['ok'])
        self.assertTrue(inventory.kit_status('rig')['ok'])
        self.assertTrue(registry.rear_path('camera', current).is_file())

    def test_factory_is_not_invented_for_front_and_measured_rear_is_not_fallback(self):
        with self.assertRaisesRegex(ValueError, '来源'):
            kit_inputs.read_kit('rig', intrinsics_source='factory')
        data = read_yaml(self.kit_path)
        data['arms']['right']['intrinsics']['rear'] = 'measured'
        write_yaml(self.kit_path, data)
        with self.assertRaisesRegex(registry.RegistryError, 'rear measured'):
            kit_inputs.read_kit('rig')

    def test_corrupt_current_rear_never_falls_back_to_factory_derivation(self):
        rear = self.rear('factory')
        registry.rear_path('camera', rear).write_text('{}')
        with patch.object(camera_selection.rear_fallback, 'derive') as derive:
            with self.assertRaisesRegex(registry.RegistryError, '哈希'):
                kit_inputs.read_kit('rig')
        derive.assert_not_called()

    def test_frozen_binding_never_resolves_current_again(self):
        frozen = kit_inputs.read_kit('rig')
        with patch.object(registry, 'current_camera', side_effect=AssertionError('current lookup')):
            self.assertEqual(kit_inputs.validate_kit(frozen), frozen)
        declaration = read_yaml(self.kit_path)
        declaration['id'] = 'rig'
        with self.assertRaisesRegex(ValueError, '资产快照'):
            kit_inputs.validate_kit(declaration)

    def test_measured_front_and_factory_rear_are_selected_independently(self):
        self.rear('factory')
        binding = kit_inputs.read_kit('rig')['arms']['right']
        binding = {key: value for key, value in binding.items() if key not in ('serial', 'gripper')}
        scene = SimpleNamespace(devices={'camera': binding}, mode='dual',
            rear_calibrations=camera_selection.rear_files({'camera': binding}), tag_layout=None,
            parameters=SimpleNamespace(backends=SimpleNamespace(scene_map=SimpleNamespace(poster=SimpleNamespace(tag_fusion_enabled=False)))))
        with patch.object(registry, 'read_insv_serial', return_value='camera'), \
             patch.object(calibration_source, 'check_recording'), \
             patch('umi.perception.orb.install.require_forward_kb4'):
            camera = camera_assets.select_camera(Path('video.insv'), scene)
        self.assertEqual(camera.measurements['front']['intrinsics_source'], 'measured')
        self.assertEqual(camera.measurements['rear']['intrinsics_source'], 'factory')

    def test_no_rear_measurement_reports_factory_derivation_and_unavailable_dual(self):
        report = inventory.kit_status('rig')
        self.assertTrue(report['ok'])
        self.assertFalse(report['arms']['right']['dual_calibrations_available'])
        self.assertIn('推导', report['arms']['right']['rear']['error'])

    def test_reinstalling_other_source_does_not_deactivate_measured_result(self):
        registry.register('camera', factory_bundle(self.root/'factory'))
        document = dict(subject=dict(serial='camera', lens='front', intrinsics_source='measured',
            parameter_sha256=self.measured['bundle_sha256']))
        self.assertEqual(devices.activation_status(document)['state'], 'active')

    def test_map_rejects_changed_rear_and_allows_another_camera_source(self):
        self.rear('factory')
        selected = kit_inputs.read_kit('rig')
        manifest = dict(inputs=dict(cameras=dict(right=dict(serial='camera', intrinsics_source='measured',
            calibration_version=self.measured['calibration_version'], assets=dict(rear='old-hash')))))
        with self.assertRaisesRegex(ValueError, '环境镜头'):
            map_repository.validate_map_bindings(selected, manifest)
        manifest['inputs']['cameras']['right']['serial'] = 'another_camera'
        manifest['inputs']['cameras']['right']['intrinsics_source'] = 'factory'
        map_repository.validate_map_bindings(selected, manifest)
        map_repository.validate_map_calibrations({'right': SimpleNamespace(serial='camera',
            selected=SimpleNamespace(intrinsics_source='measured'))}, manifest)

    def test_new_and_old_selection_fields_cannot_be_mixed(self):
        original = read_yaml(self.kit_path)
        for extra in (dict(calibration='001'), dict(calibrations={}), dict(rear_calibration='rear_old'),
                      dict(intrinsics_source='factory'), dict(rear_intrinsics_source='factory')):
            data = deepcopy(original)
            data['arms']['right'].update(extra)
            write_yaml(self.kit_path, data)
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, '当前 kit'):
                kit_inputs.read_kit('rig')

    def test_manual_version_commands_are_retired(self):
        for command in ('upgrade-device', 'activate-calibration'):
            with self.subTest(command=command), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                calib_cli.build_parser().parse_args([command, 'camera'])
            self.assertEqual(error.exception.code, 2)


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
                 patch.object(bt.board_pnp, 'read_kb4', return_value=Kb4(*vars(kb4).values())), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                 patch.object(bt, '_read_target_imu_gyro_deg_s', return_value=(target_times, np.zeros(len(target_times)), 0.1)), \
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
                 patch.object(bt.board_pnp, 'read_kb4', return_value=Kb4(*vars(kb4).values())), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, moved_target_poses)), \
                 patch.object(bt, '_read_target_imu_gyro_deg_s', return_value=(target_times, np.full(len(target_times), 5.0), 5.0)), \
                 patch.object(bt, '_extract_observer_frames', return_value=moved_obs_frames), \
                 patch.object(bt.kiwi_audio.RecordingPair, 'read', return_value=fake_pair):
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
        import cv2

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
                (trajectory_validation, 'trajectory_check', AcceptanceTests().trajectory()),
                (board_detection, 'detect_all', dict(n_frames=0, shape=None, dets={}, video_time_s=[])),
            ]:
                stack.enter_context(patch.object(module, name, return_value=value))
            stack.enter_context(patch.object(calibration_runtime, 'run_calibration_command', side_effect=run_calibration_command))
            stack.enter_context(patch.object(calibration_recordings, 'build', side_effect=build))
            yield

    def test_workflow_run_with_segment_e_auto_registers_and_binds_in_kit(self):
        from umi.calibration import base_tag as bt
        from umi.devices import gripper_assets
        from umi.scene.collection import kit as scene_kit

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
            tcp_json = kit_dir / 'tcp.json'
            tcp_json.write_text(json.dumps({
                'units': 'metres',
                'T_camera_tcp': {'R_rows': np.eye(3).tolist(), 't_m': [0.0, 0.0, 0.1]},
            }), encoding='utf-8')
            tags_json = kit_dir / 'tags.json'
            tags_json.write_text(json.dumps({
                'tag_sizes_mm': {'0': 6.0, '1': 6.0},
                'close_threshold_mm': 20.0,
            }), encoding='utf-8')
            (kit_dir / 'kit.yaml').write_text(
                'arms:\n'
                '  left:\n'
                '    serial: CAM_TARGET\n'
                '    intrinsics: {front: measured, rear: factory}\n'
                '    gripper:\n'
                '      tcp: tcp.json\n'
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
                     patch.object(bt.board_pnp, 'read_kb4', return_value=Kb4(*vars(kb4).values())), \
                     patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                     patch.object(bt, '_read_target_imu_gyro_deg_s', return_value=(target_times, np.zeros(len(target_times)), 0.1)), \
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
                    '      tcp: tcp.json\n'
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
                 patch.object(bt.board_pnp, 'read_kb4', return_value=Kb4(*vars(kb4).values())), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                 patch.object(bt, '_read_target_imu_gyro_deg_s', return_value=(target_times, np.zeros(len(target_times)), 0.1)), \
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
                 patch.object(bt.board_pnp, 'read_kb4', return_value=Kb4(*vars(kb4).values())), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                 patch.object(bt, '_read_target_imu_gyro_deg_s', side_effect=gyro_for), \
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
                 patch.object(bt, '_read_target_imu_gyro_deg_s', side_effect=gyro_for):
                with self.assertRaisesRegex(ValueError, '疑似放反了左右手录像'):
                    inputs._prepare_base_tag_inputs((moving_observer, static_target), camera_serial='CAM_OBS', request=req)

            # 3. When observer has not installed a 1920 front calibration yet, E is deferred gracefully (returns None)
            #    so A/B/C/D runs without deadlock and without moving front/E/.
            with patch.object(inputs, 'DEFAULT_GRIPPER_CONFIG', gripper_yaml), \
                 patch.object(registry, 'read_insv_serial', side_effect=serial_for), \
                 patch.object(bt, '_read_target_imu_gyro_deg_s', side_effect=gyro_for), \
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
                 patch.object(bt.board_pnp, 'read_kb4', return_value=Kb4(*vars(kb4).values())), \
                 patch.object(bt, '_extract_target_poses', return_value=(target_times, target_poses)), \
                 patch.object(bt, '_read_target_imu_gyro_deg_s', side_effect=dir_gyro), \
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


if __name__ == '__main__':
    unittest.main()
