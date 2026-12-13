"""配置读取、结构校验和项目默认值。"""

from __future__ import annotations

from tests.fakes.calibration_workspace import calibration_simulation
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch
from tests.fakes.registry import v2_calibration_bundle
from tests.fakes.trajectory import fusion_output
from tests.fakes.registry import SAMPLE_CAMERA_JSON
from umi.viewer import cache
from umi.viewer import maps
from umi.viewer import server
from umi.viewer import video as media
from umi.calibration import result_io
from umi.calibration import workflow as calibration_workflow
from umi.calibration.models import CalibrationRequest, SegmentPaths
from umi.calibration.pipeline import inputs
from umi.config import loader as config
from umi.config import operational_settings as settings
from umi.config import reconstruction as reconstruction_config
from umi.devices import calibration_assets, registry
from umi.infra.files import read_yaml, write_yaml
from umi.perception.orb import settings as orb_settings
from umi.perception.gripper import distance as tag_distance
from umi.perception.gripper import detection
from umi.perception.gripper.detection import MarkerDetector
from umi.perception.video.lens import prepare_mask
from umi.reconstruction.estimation.models import FusionArtifacts
from umi.reconstruction.local_orb import attempts as reconstruction
from umi.solve.take.inputs import prepare as recordings


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def overlay(self, text, name='custom.yaml'):
        path = self.root / name
        path.write_text(text)
        return path

    def test_defaults_are_typed_immutable_and_preserve_operational_values(self):
        p = reconstruction_config.load_reconstruction()
        self.assertEqual(p.video.size_px, 720)
        self.assertEqual((p.segment_engine.retry.maximum_tries, p.segment_engine.retry.target_localized_fraction), (3, .95))
        self.assertEqual((p.fusion.step, p.fusion.node_stride, p.fusion.refine_chain_pairs), (30, 5, 8))
        self.assertEqual((p.fusion.group_scale_ratio, p.fusion.split_rotation_deg), (1.25, 15))
        self.assertEqual((p.fusion.acc_noise, p.fusion.gyro_noise, p.fusion.gyro_bias_rw), (.002, .0002, .00002))
        self.assertEqual(p.poster_vio.board_tilt_minimum_gap_s, .001)
        self.assertEqual((p.poster_vio.frontend.flow_backend, p.poster_vio.frontend.maximum_tracks), ('auto', 600))
        c = config.load('calibration').values
        self.assertEqual((c.board.intrinsics_step_frames, c.board.validation_step_frames), (5, 1))
        self.assertEqual((c.checks.ate_fail_mm, c.checks.scale_warn, c.checks.scale_fail), (30, .03, .1))
        with self.assertRaises(FrozenInstanceError):
            p.fusion.step = 10

    def test_environment_tag_defaults_have_one_shared_source(self):
        from umi.config import reconstruction

        calibration_config = config.load('calibration')
        trajectory = calibration_config.load_trajectory_validation()
        unified = reconstruction.load_reconstruction()
        self.assertEqual(trajectory.sources, (str(reconstruction.COMMON_PATH),))
        self.assertEqual(trajectory.values.poster, unified.poster)
        calibration = calibration_config.values.imu
        for name in config.CALIBRATION_IMU_FIELDS:
            self.assertEqual(getattr(calibration, name), getattr(trajectory.values.fusion, name))

    def test_calibration_yaml_uses_canonical_check_field_names(self):
        path = self.overlay('checks:\n  intrinsics_mean_reprojection_px: 1.1\n  camera_imu_mean_reprojection_px: 1.3\n')
        resolved = config.load('calibration', path)
        expected = config.load('calibration', inline={
            'checks': {'intrinsics_mean_reprojection_px': 1.1, 'camera_imu_mean_reprojection_px': 1.3}})
        self.assertEqual(resolved.values, expected.values)
        self.assertEqual(resolved.evaluation_hash, expected.evaluation_hash)
        with self.assertRaisesRegex(ValueError, '未知'):
            config.load('calibration', self.overlay('checks:\n  intrinsics_reprojection_px: 1.1\n'))

    def test_strict_validation_rejects_unknown_wrong_type_nonfinite_and_bad_ranges(self):
        bad = ["fusoin:\n  solver: {}", "solver:\n  stride: 5",
               "alignment:\n  step_frames: true", "solver:\n  node_stride: 1.5",
               "imu:\n  noise:\n    acc_noise: 0", "imu:\n  noise:\n    gyro_noise: .nan",
               "visual:\n  position_sigma_m: .inf",
               "video:\n  size_px: 719", "video:\n  size_px: 1442", "video:\n  size_px: 0",
               "video:\n  size_px: true", "video:\n  size_px: 720.0",
               "video:\n  crf: 52", "video:\n  preset: \"made-up\"",
               "segment_engine:\n  retry:\n    target_localized_fraction: 1.1", "segment_engine:\n  retry:\n    maximum_tries: 0",
               "segment_engine:\n  chains:\n    group_scale_ratio: 0.5",
               "imu:\n  initial_gyro_bias:\n    minimum_samples: 3000",
               "orb:\n  scale_factor: 1.0", "orb:\n  minimum_fast: 30", "schema_version: 2",
               "alignment:\n  step_frames: \"10\"", "solver: 10", "zupt:\n  enabled: 1",
               "scene_map:\n  localization:\n    minimum_localized_fraction: 0.4", "trajectory:\n  fusion: {}"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                reconstruction_config.load_reconstruction(self.overlay(text), trajectory_only=True)
        for text in ["poster_vio:\n  frontend:\n    rear_sigma_px: 1.5",
                     "poster_vio:\n  imu:\n    acc_noise_scale: 1.0",
                     "poster_vio:\n  initialization:\n    maximum_hypotheses: 32"]:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, '未知字段'):
                reconstruction_config.load_reconstruction(self.overlay(text))
        for text in ["checks:\n  scale_warn: 0.2", "checks:\n  ate_warn_mm: 31",
                     "checks:\n  cross_lens_axial_baseline_min_mm: 35.0",
                     "checks:\n  cross_lens_optical_tilt_max_deg: 3.0",
                     "checks:\n  cross_lens_time_offset_diff_max_ms: 4.0",
                     "intrinsics_selection:\n  min_tags: 3",
                     "intrinsics_selection:\n  center_radius: 0.8\n  outer_radius: 0.7",
                     "camera_imu_selection:\n  min_tags: 2",
                     "camera_imu_selection:\n  coarse_toff_min_corr: 1.0",
                     "gravity:\n  distinct_direction_cosine: 1", "board:\n  minimum_bearing_z: 2",
                     "board:\n  minimum_pnp_tags: 2", "gravity:\n  minimum_window_span_fraction: 1.1"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                config.load('calibration', self.overlay(text))

    def test_invalid_yaml_missing_file_and_invalid_snapshot_fail_cleanly(self):
        for path in (self.root / 'missing', self.overlay('[fusion\n')):
            with self.assertRaises((ValueError, OSError)):
                reconstruction_config.load_reconstruction(path, trajectory_only=True)
        for data in ([], {}, {'schema_version': 4}):
            with self.assertRaises(ValueError):
                reconstruction_config.decode_reconstruction(data)

    def test_yaml_rejects_duplicate_keys_at_any_level(self):
        for text in ('schema_version: 1\nschema_version: 1\n',
                     'alignment:\n  step_frames: 10\n  step_frames: 20\n'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'duplicate key'):
                reconstruction_config.load_reconstruction(self.overlay(text))

    def test_yaml_requires_mapping_roots_and_string_keys(self):
        for text in ('', '# empty', 'null', '[]', '42', '1: value',
                     'alignment:\n  1: 2\n', 'alignment: []', '{}\n---\n{}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                reconstruction_config.load_reconstruction(self.overlay(text))
        self.assertEqual(reconstruction_config.load_reconstruction(self.overlay('{}')),
                         reconstruction_config.load_reconstruction())

    def test_yaml_boolean_semantics_and_safe_tags(self):
        for word in ('on', 'off', 'yes', 'no'):
            with self.subTest(word=word), self.assertRaises(ValueError):
                reconstruction_config.load_reconstruction(self.overlay(f'zupt:\n  enabled: {word}'))
        for text in ('%YAML 1.1\n---\nzupt:\n  enabled: on\n',
                     'alignment:\n  step_frames: !!python/object/apply:builtins.int ["7"]',
                     'alignment:\n  step_frames: !custom 7'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                reconstruction_config.load_reconstruction(self.overlay(text))

    def test_yaml_scientific_notation_and_complete_snapshot_roundtrip(self):
        resolved = reconstruction_config.load_reconstruction(self.overlay(
            'imu:\n  noise:\n    gyro_noise: 2e-4\nsolver:\n  linear_tolerance: 1e-12'))
        self.assertEqual(resolved.fusion.gyro_noise, .0002)
        self.assertEqual(resolved.fusion.linear_tolerance, 1e-12)
        original_cal = config.load('calibration')
        cal_path = self.root / 'calibration.yaml'
        config.write_yaml(cal_path, original_cal.values)
        restored_cal = config.load('calibration', cal_path)
        self.assertEqual(original_cal.values, restored_cal.values)
        self.assertEqual(original_cal.computation_hash, restored_cal.computation_hash)
        self.assertEqual(original_cal.evaluation_hash, restored_cal.evaluation_hash)

        original_rec = reconstruction_config.load_reconstruction()
        rec_path = self.root / 'reconstruction.yaml'
        config.write_yaml(rec_path, original_rec)
        restored_rec = reconstruction_config.load_reconstruction(rec_path)
        self.assertEqual(original_rec, restored_rec)

    def _trajectory_cfg(self, text='', name='custom.yaml'):
        path = self.overlay(text, name)
        return config.Configuration(
            'trajectory', reconstruction_config.load_reconstruction(path), (str(path),), '{}')

    def test_comments_key_order_location_and_integer_float_spelling_do_not_change_hashes(self):
        a = self._trajectory_cfg(
            "visual:\n  position_sigma_m: 1\nalignment:\n  step_frames: 15\n", 'a.yaml')
        b = self._trajectory_cfg(
            "# comment\nalignment:\n  step_frames: 15\nvisual:\n  position_sigma_m: 1.0\n", 'b.yaml')
        self.assertEqual((a.computation_hash, a.evaluation_hash), (b.computation_hash, b.evaluation_hash))
        self.assertNotEqual(a.sources, b.sources)

    def test_numerical_and_evaluation_hashes_are_independent(self):
        default = self._trajectory_cfg('{}', 'default.yaml')
        retry = self._trajectory_cfg("segment_engine:\n  retry:\n    target_localized_fraction: 0.8", 'retry.yaml')
        self.assertNotEqual(retry.computation_hash, default.computation_hash)
        self.assertEqual(retry.evaluation_hash, default.evaluation_hash)
        c = config.load('calibration')
        changed = config.load('calibration', self.overlay("checks:\n  ate_fail_mm: 20"))
        self.assertEqual(changed.computation_hash, c.computation_hash)
        self.assertNotEqual(changed.evaluation_hash, c.evaluation_hash)

    def test_c_inherited_path_is_relative_to_the_calibration_defaults(self):
        defaults = self.root / 'algorithms'
        defaults.mkdir()
        document = (config.ALGORITHM_DIRECTORY / 'calibration.yaml').read_text()
        (defaults / 'calibration.yaml').write_text(document.replace('config: ""', 'config: validation.yaml', 1))
        (defaults / 'validation.yaml').write_text('solver:\n  node_stride: 3\n')
        expert = self.overlay('checks:\n  ate_fail_mm: 20\n')
        with patch.object(config, 'ALGORITHM_DIRECTORY', defaults):
            calibration = config.load('calibration', expert)
        self.assertEqual(calibration.load_trajectory_validation().values.fusion.node_stride, 3)

    def test_c_applies_relative_trajectory_overrides_with_calibration_constraints(self):
        self.overlay(
            'orb:\n  initial_tag:\n    size_m: 0.024\nsolver:\n  node_stride: 3\n',
            'trajectory-tuning.yaml')
        c = config.load('calibration', self.overlay('trajectory_validation:\n  config: trajectory-tuning.yaml\n'))
        original = c.load_trajectory_validation()
        measured = c.load_trajectory_validation(tag_size_m=.0357)
        self.assertEqual(original.values.orb.initial_tag.size_m, .024)
        self.assertEqual(measured.values.orb.initial_tag.size_m, .0357)
        self.assertEqual(measured.values.fusion.node_stride, 3)
        self.assertNotEqual(original.computation_hash, measured.computation_hash)
        self.assertEqual(measured.snapshot()['cli_overrides'], {'orb': {'initial_tag': {'size_m': .0357}}})
        config.write_yaml(self.root / 'child.yaml', measured.values)
        child = reconstruction_config.load_reconstruction(self.root / 'child.yaml')
        self.assertEqual(child, measured.values)

    def test_fixed_precision_and_geometry_fields_are_no_longer_tuning_options(self):
        for field, value in [('time_match_tolerance_ns', 1000), ('minimum_trajectory_spread_m', .000001),
                             ('coverage_radius_px', 960.)]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, '未知配置项'):
                config.load('calibration', self.overlay(f'board:\n  {field}: {value}\n'))

    def test_retry_gate_changes_quality_assessment(self):
        info = self.root / 'fuse_info.json'
        evidence = dict(frames=100, init_lens='front', chains=dict(front=[[[0, 89], 'full']]),
                        scale_consistency=dict(status='valid', maximum_change_ratio=1.0))
        result = FusionArtifacts(self.root / 'traj.txt', info, fusion_output(evidence))
        p = reconstruction_config.load_reconstruction()
        self.assertTrue(reconstruction.assess_try(result, p.segment_engine.retry, p.poster)['suspicious'])
        self.assertFalse(reconstruction.assess_try(
            result, replace(p.segment_engine.retry, target_localized_fraction=.8), p.poster)['suspicious'])

    def test_slam_generation_uses_both_measurement_and_algorithm_config(self):
        p = reconstruction_config.load_reconstruction(self.overlay("orb:\n  features: 777\n  initial_fast: 21"))
        camera = calibration_assets.read_basalt(SAMPLE_CAMERA_JSON)
        yaml = orb_settings.slam_settings_text(camera, p)
        self.assertIn('ORBextractor.nFeatures: 777', yaml)
        self.assertIn('ORBextractor.iniThFAST: 21', yaml)
        self.assertIn('Camera1.fx: %.12f' % (camera['fx']/2), yaml)
        self.assertNotIn('IMU.NoiseGyro', yaml)  # ORB wrapper is pure monocular.

    def test_slam_geometry_scales_both_lenses_without_changing_distortion(self):
        import cv2

        from umi.core.frame import scale_intrinsics

        camera = calibration_assets.read_basalt(SAMPLE_CAMERA_JSON)
        for rear in (False, True):
            baseline = cv2.FileStorage(orb_settings.slam_settings_text(
                camera, reconstruction_config.load_reconstruction(), rear=rear), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            original = {key: baseline.getNode(f'Camera1.{key}').real() for key in ('fx', 'fy', 'cx', 'cy')}
            distortion = [baseline.getNode(f'Camera1.k{k}').real() for k in range(1, 5)]
            extrinsics = baseline.getNode('IMU.T_b_c1').mat()
            for size in (360, 960, 1440):
                with self.subTest(rear=rear, size=size):
                    p = reconstruction_config.load_reconstruction(overrides={'video': {'size_px': size}})
                    generated = cv2.FileStorage(orb_settings.slam_settings_text(camera, p, rear=rear),
                                                cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
                    self.assertEqual(generated.getNode('Camera.width').real(), size)
                    self.assertEqual(generated.getNode('Camera.height').real(), size)
                    for key, value in scale_intrinsics(original, 720, size).items():
                        self.assertAlmostEqual(generated.getNode(f'Camera1.{key}').real(), value, places=9)
                    self.assertEqual([generated.getNode(f'Camera1.k{k}').real() for k in range(1, 5)], distortion)
                    self.assertTrue((generated.getNode('IMU.T_b_c1').mat() == extrinsics).all())
                    self.assertEqual(generated.getNode('Camera.fps').real(), baseline.getNode('Camera.fps').real())

    def test_resized_mask_preserves_categories_and_source_asset(self):
        import cv2
        import numpy as np

        original = self.root / 'mask.png'
        mask = np.zeros((720, 720), dtype=np.uint8)
        mask[360:, 360:] = 255
        cv2.imwrite(str(original), mask)
        source_bytes = original.read_bytes()
        for size in (360, 720, 960, 1440):
            with self.subTest(size=size):
                output = prepare_mask(original, self.root / f'mask-{size}.png', size)
                resized = cv2.imread(str(output), cv2.IMREAD_GRAYSCALE)
                self.assertEqual(resized.shape, (size, size))
                self.assertEqual(set(np.unique(resized)), {0, 255})
                self.assertTrue((resized[:size//2] == 0).all())
                self.assertTrue((resized[size//2:, size//2:] == 255).all())
        self.assertEqual(original.read_bytes(), source_bytes)

    def test_child_physical_check_uses_explicit_values_without_reloading_defaults(self):
        from umi.calibration import imu_physical_check as physical
        argv = ['--calib', str(SAMPLE_CAMERA_JSON), '--euroc', str(self.root/'dataset'),
                '--out', str(self.root/'check'), '--window-s', '.7', '--gyro-max-dps', '3',
                '--acc-std-max', '.06', '--min-window-samples', '25', '--gravity', '9.81',
                '--distinct-dir-cos', '.9', '--min-window-span-fraction', '.85']
        evidence = dict(status=physical.STATUS_REPORT_ONLY, exit_code=0)
        with patch.object(config, 'load', side_effect=AssertionError('unexpected defaults reload')), patch.object(physical, 'analyze', return_value=evidence) as analyze, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(physical.main(argv), 0)
        self.assertEqual(analyze.call_args.args[2:], (.7,3,.06,25,9.81,None,.9,.85))

    def test_child_video_tool_uses_explicit_values_without_reloading_defaults(self):
        from types import SimpleNamespace

        from umi.perception.video import lens as make_lens_video
        cam = self.root/'mav0/cam0'
        cam.mkdir(parents=True)
        (cam/'data.csv').write_text('#timestamp,filename\n1000000000,frame.png\n')
        video = self.root/'front.mp4'
        video.write_bytes(b'video')
        video_parameters = reconstruction_config.load_reconstruction(overrides={'video': {'size_px': 960, 'crf': 11, 'preset': 'slow'}}).video
        with patch.object(config, 'load', side_effect=AssertionError('unexpected defaults reload')), patch.object(make_lens_video.subprocess, 'run', return_value=SimpleNamespace(stdout='{"streams":[{"nb_read_frames":"1"}]}')) as run, contextlib.redirect_stdout(io.StringIO()):
            make_lens_video.render('source.insv', str(cam.parent), str(video), 'right', video=video_parameters)
        command = run.call_args_list[0].args[0]
        self.assertEqual(command[command.index('-crf')+1], '11')
        self.assertEqual(command[command.index('-preset')+1], 'slow')
        self.assertIn('scale=960:960:flags=area', command[command.index('-vf')+1])
        manifest = json.loads(video.with_name('front_manifest.json').read_text())
        self.assertEqual(manifest['size'], 960)

    def test_v2_bundle_preserves_measurement_and_rejects_tampering(self):
        bundle = v2_calibration_bundle(self.root / 'bundle')
        description = calibration_assets.describe(bundle, 'user')
        self.assertEqual(description['bundle_schema_version'], 2)
        self.assertEqual(description['measurement'], calibration_assets.read_basalt(SAMPLE_CAMERA_JSON))
        camera = bundle / 'calibration_r1440.json'
        camera.write_text(camera.read_text()+' ')
        with self.assertRaises(calibration_assets.CalibrationError):
            calibration_assets.describe(bundle, 'user')

    def test_v1_bundle_is_rejected(self):
        target = v2_calibration_bundle(self.root / 'legacy')
        metadata = json.loads((target / 'bundle.json').read_text())
        metadata['schema_version'] = 1
        (target / 'bundle.json').write_text(json.dumps(metadata))
        with self.assertRaises(calibration_assets.CalibrationError):
            calibration_assets.describe(target, 'user')


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / 'out'

    def test_calibration_dry_run_does_not_prepare_runtime_or_touch_output(self):
        segments = SegmentPaths(*(self.root / f'{name}.insv' for name in 'ABCD'))
        for name, path in segments.items():
            path.write_bytes(f'recording-{name}'.encode())
        request = CalibrationRequest(None, segments, self.output, 24, force=True, dry_run=True)
        with patch.object(registry, 'read_insv_serial', return_value='camera'), patch.object(calibration_workflow.runtime, 'prepare') as prepare, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(calibration_workflow.run(request), 0)
        prepare.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_calibration_config_validated_before_runtime_and_cleanup(self):
        path = self.root / 'bad.yaml'
        path.write_text("checks:\n  ate_warn_mm: 99")
        request = CalibrationRequest(None, None, self.output, 24, config=path, force=True)
        with patch.object(calibration_workflow.runtime, 'prepare') as prepare, patch.object(calibration_workflow.runtime.console, 'write'):
            self.assertEqual(calibration_workflow.run(request), 2)
        prepare.assert_not_called()


class EvaluationTests(unittest.TestCase):
    def test_calibration_recheck_updates_only_acceptance_and_refuses_algorithm_change(self):
        with tempfile.TemporaryDirectory() as temp, calibration_simulation(Path(temp)) as (args, commands, install):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            output = Path(args.out)
            camera = output / 'calibration.json'
            before = camera.read_bytes()
            cfg = Path(temp) / 'strict.yaml'
            cfg.write_text("checks:\n  ate_fail_mm: 2.0\n  ate_warn_mm: 1.0")
            with patch.object(calibration_workflow.runtime, 'run_calibration_command') as execute:
                self.assertEqual(calibration_workflow.recheck(output, cfg), 1)
            execute.assert_not_called()
            install.assert_not_called()
            self.assertEqual(camera.read_bytes(), before)
            report = result_io.load_result(output)
            self.assertEqual(report['evaluation']['decision'], 'rejected')
            self.assertEqual(report['evaluation_history'][0]['decision'], 'accepted')
            report_before = (output / 'run/record.json').read_bytes()
            cfg.write_text("board:\n  validation_step_frames: 2")
            self.assertEqual(calibration_workflow.recheck(output, cfg), 2)
            self.assertEqual(report_before, (output / 'run/record.json').read_bytes())

    def test_calibration_overrides_reach_solver_and_physical_check_commands(self):
        with tempfile.TemporaryDirectory() as temp, calibration_simulation(Path(temp)) as (args, commands, install):
            path = Path(temp) / 'custom.yaml'
            path.write_text("imu:\n  gyro_noise: 0.0004\ngravity:\n  window_s: 0.7\n  minimum_window_span_fraction: 0.9\nboard:\n  intrinsics_step_frames: 7\n  validation_step_frames: 2\n")
            args.config = path
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            imu_command = next(command for command in commands if '--gyro-noise-std' in command)
            self.assertEqual(float(imu_command[imu_command.index('--gyro-noise-std')+1]), .0004)
            gravity_command = next(command for command in commands if any('umi.calibration.imu_physical_check' in part for part in command))
            self.assertEqual(float(gravity_command[gravity_command.index('--window-s')+1]), .7)
            self.assertEqual(float(gravity_command[gravity_command.index('--min-window-span-fraction')+1]), .9)
            from umi.calibration.pipeline import board_detection
            self.assertEqual({call.args[0].name: call.kwargs['step'] for call in board_detection.detect_all.call_args_list},
                             {'A': 7, 'C': 2})
            report = result_io.load_result(Path(args.out))
            self.assertEqual(report['computation']['configuration']['values']['imu']['gyro_noise'], .0004)
            install.assert_not_called()


class OperationalSettingsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for kind in settings.SCHEMA:
            (self.root / f'{kind}.yaml').write_bytes((settings.DIRECTORY / f'{kind}.yaml').read_bytes())
        self.defaults = {kind: dict(settings.load(kind, directory=self.root, environment={}).values)
                         for kind in settings.SCHEMA}
        directory = patch.object(settings, 'DIRECTORY', self.root)
        directory.start()
        self.addCleanup(directory.stop)
        environment = patch.dict(os.environ, dict(os.environ))
        environment.start()
        self.addCleanup(environment.stop)
        for name in (settings.SNAPSHOT_ENV, 'UMI_DATA_ROOT', 'UMI_OPENCV_THREADS', 'UMI_EXPORT_PYTHON', '_UMI_CALLER_PYTHON3'):
            os.environ.pop(name, None)
        settings.current.cache_clear()
        self.addCleanup(settings.current.cache_clear)
        media.shutdown()
        self.addCleanup(media.shutdown)

    def overlay(self, kind, **values):
        write_yaml(self.root / f'{kind}.yaml', {**self.defaults[kind], **values})
        settings.current.cache_clear()

    def test_local_override_files_are_not_read(self):
        write_yaml(self.root / 'runtime.local.yaml', {'decode_threads': 2})
        configured = settings.load('runtime', environment={})
        self.assertEqual(configured.values['decode_threads'], self.defaults['runtime']['decode_threads'])
        self.assertEqual(configured.sources, (str(self.root / 'runtime.yaml'),))

    def test_defaults_environment_cli_and_origins(self):
        self.overlay('runtime', opencv_threads=3, decode_threads=2)
        configured = settings.load('runtime', environment={'UMI_OPENCV_THREADS': '6'})
        self.assertEqual(configured.values['opencv_threads'], 6)
        self.assertEqual(configured.values['decode_threads'], 2)
        self.assertEqual(configured.values['solve_jobs'], 4)
        self.assertEqual(configured.origins['opencv_threads'], 'environment:UMI_OPENCV_THREADS')
        self.assertTrue(configured.origins['decode_threads'].endswith('runtime.yaml'))
        with self.assertRaises(TypeError):
            configured.values['decode_threads'] = 7
        self.overlay('viewer', port=8000)
        configured = settings.load('viewer', overrides={'port': 0})
        self.assertEqual(configured.values['port'], 0)
        self.assertEqual(configured.origins['port'], 'command_line:--port')
        self.assertEqual(self.defaults['viewer']['port'], 9092)
        self.assertEqual(self.defaults['viewer']['preview_workers'], 2)
        self.assertEqual(self.defaults['viewer']['preview_pending'], 4)
        storage_defaults = settings.load('storage', environment={})
        self.assertTrue(storage_defaults.values['data_root'].strip())
        custom_data_root = self.root / 'umi_data'
        (custom_data_root / 'tasks/demo_task/20261210_001').mkdir(parents=True)
        self.overlay('storage', data_root=str(custom_data_root))
        self.assertEqual(settings.resolve_raw_root(), (custom_data_root / 'raw').resolve())
        self.assertEqual(settings.resolve_tasks_root(), (custom_data_root / 'tasks').resolve())
        self.assertEqual(settings.resolve_datasets_root(), (custom_data_root / 'datasets').resolve())
        self.assertEqual(
            settings.resolve_task_input('demo_task'),
            (custom_data_root / 'tasks/demo_task').resolve(),
        )
        self.assertEqual(
            settings.resolve_task_input('demo_task/20261210_001'),
            (custom_data_root / 'tasks/demo_task/20261210_001').resolve(),
        )
        self.assertEqual(settings.resolve_task_input('./relative_local'), Path('./relative_local'))
        overridden_storage = settings.load('storage', environment={'UMI_DATA_ROOT': '/mnt/nvme/umi_data'})
        self.assertEqual(overridden_storage.values['data_root'], '/mnt/nvme/umi_data')
        self.assertEqual(overridden_storage.origins['data_root'], 'environment:UMI_DATA_ROOT')
        export_defaults = settings.load('export', environment={})
        self.assertEqual(export_defaults.values['fps'], 30)
        self.assertEqual(export_defaults.values['lerobot_version'], 'v2.1')
        self.assertEqual(export_defaults.values['gripper_action_close_threshold'], 0.25)
        self.assertEqual(export_defaults.values['action_shift_frames'], 1)
        self.assertEqual(export_defaults.values['image_size_px'], 384)
        self.assertEqual(export_defaults.values['max_linear_speed_m_s'], 0.20)
        self.assertEqual(export_defaults.values['max_angular_speed_deg_s'], 60.0)
        self.overlay('export', gripper_action_close_threshold=0.2, action_shift_frames=0)
        custom_th = settings.load('export', environment={})
        self.assertEqual(custom_th.values['gripper_action_close_threshold'], 0.2)
        self.assertIs(type(custom_th.values['gripper_action_close_threshold']), float)
        self.assertEqual(custom_th.values['action_shift_frames'], 0)
        self.assertIs(type(custom_th.values['action_shift_frames']), int)
        overridden_export = settings.load('export', environment={'UMI_EXPORT_PYTHON': '/opt/lerobot/bin/python'})
        self.assertEqual(overridden_export.values['python'], '/opt/lerobot/bin/python')
        self.assertEqual(overridden_export.origins['python'], 'environment:UMI_EXPORT_PYTHON')
        self.overlay('export', python='')
        empty_python = settings.load('export', environment={})
        self.assertEqual(empty_python.values['python'], '')
        self.assertEqual(settings.resolve_export_python('', fallback_python='/tmp/caller/python3'), '/tmp/caller/python3')
        self.assertEqual(
            settings.resolve_export_python('../openpi/.venv/bin/python'),
            os.path.normpath(str(settings.PROJECT_ROOT / '../openpi/.venv/bin/python')),
        )

    def test_invalid_fields_types_ranges_duplicates_and_relations(self):
        cases = [('runtime', {'decode_threads': True}), ('runtime', {'decode_threads': 0}),
                 ('runtime', {'decode_threads': 1.5}), ('runtime', {'decode_threads': None}),
                 ('storage', {'data_root': ''}), ('storage', {'data_root': '   '}),
                 ('runtime', {'solve_jobs': 0}), ('runtime', {'solve_jobs': True}),
                 ('runtime', {'unknown': 2}), ('viewer', {'port': 65536}),
                 ('viewer', {'preview_workers': 3, 'preview_pending': 2}),
                 ('viewer', {'preview_width_px': 721}), ('viewer', {'map_max_points': 50001}),
                 ('viewer', {'host': ''}), ('viewer', {'preview_timeout_s': float('inf')}),
                 ('export', {'fps': 0}), ('export', {'lerobot_version': 'v1.0'}),
                 ('export', {'gripper_action_close_threshold': 0.0}),
                 ('export', {'gripper_action_close_threshold': 1.0}),
                 ('export', {'gripper_action_close_threshold': True}),
                 ('export', {'action_shift_frames': -1}),
                 ('export', {'action_shift_frames': 1.5}),
                 ('export', {'action_shift_frames': True}),
                 ('export', {'python': '   '}),
                 ('export', {'image_size_px': 0}), ('export', {'image_size_px': 225}), ('export', {'image_size_px': True}),
                 ('export', {'max_linear_speed_m_s': 0.0}), ('export', {'max_linear_speed_m_s': -0.1}),
                 ('export', {'max_linear_speed_m_s': True}), ('export', {'max_angular_speed_deg_s': 0.0}),
                 ('export', {'max_angular_speed_deg_s': -5.0})]
        for kind, overlay in cases:
            with self.subTest(kind=kind, overlay=overlay):
                self.overlay(kind, **overlay)
                with self.assertRaises(ValueError):
                    settings.load(kind, environment={})
                write_yaml(self.root / f'{kind}.yaml', self.defaults[kind])
        (self.root / 'viewer.yaml').write_text('port: 9092\nport: 9093\n')
        with self.assertRaisesRegex(ValueError, 'viewer.yaml'):
            settings.load('viewer')

    def test_snapshot_is_frozen_in_process_and_in_child(self):
        first = settings.current('runtime')
        write_yaml(self.root / 'runtime.yaml', {**self.defaults['runtime'], 'decode_threads': 2})
        self.assertIs(settings.current('runtime'), first)
        env = settings.child_environment()
        # The child uses the snapshot even though the YAML now differs.
        code = "from umi.config import operational_settings as settings; print(settings.values('runtime')['decode_threads'])"
        child = subprocess.run([sys.executable, '-c', code], env=env, text=True,
                               capture_output=True, check=True)
        self.assertEqual(int(child.stdout), first.values['decode_threads'])
        self.assertEqual(settings.load('runtime').values['decode_threads'], 2)

    def test_budget_respects_cpu_affinity_cli_and_custom_threshold(self):
        self.overlay('runtime', calibration_max_workers=6, calibration_reserved_cpus=2, arm_min_cpus=3)
        with patch.object(settings.os, 'sched_getaffinity', return_value=set(range(16))):
            report = settings.execution_report(cores='2-7', workers=20, calibration=True)
            self.assertEqual(report['resources']['available_cpus'], list(range(2, 8)))
            self.assertEqual(report['resources']['calibration_workers'], 6)
            self.assertEqual(report['resources']['opencv_threads'], 1)
            self.assertEqual(settings.calibration_workers(cores='2-7'), 4)
            self.assertEqual(recordings.arm_cores(('left', 'right'), '2-7', parallel=True),
                             {'left': '2,4,6', 'right': '3,5,7'})
            self.assertFalse(settings.execution_report(jobs=2)['resources']['dual_arm_eligible'])
            with self.assertRaisesRegex(ValueError, '--cores'):
                settings.execution_report(cores='40-42')

    def test_dual_arm_mode_label_distinguishes_multijob_and_low_cpu(self):
        self.overlay('runtime', arm_min_cpus=3)
        cases = (
            (1, '0-5', True, '单任务内双手并行'),
            (4, '0-15', False, '单任务内顺序处理左右手'),
            (1, '0-3', False, 'CPU 不足，单任务内顺序处理左右手'),
        )
        with patch.object(settings.os, 'sched_getaffinity', return_value=set(range(16))):
            for jobs, cores, eligible, expected in cases:
                with self.subTest(jobs=jobs, cores=cores):
                    resources = settings.execution_report(cores=cores, jobs=jobs)['resources']
                    self.assertIs(resources['dual_arm_eligible'], eligible)
                    self.assertEqual(settings.dual_arm_mode_label(resources), expected)
                    summary = settings.summary(cores=cores, jobs=jobs)
                    self.assertIn(f'任务并发 {jobs}', summary)
                    self.assertIn(expected, summary)
                    if jobs > 1:
                        self.assertNotIn('不足', summary)
                        self.assertNotIn('不满足', summary)

    def test_runtime_changes_reuse_detection_but_detection_changes_invalidate_final_inputs(self):
        original = [function() for function in (detection.identity, tag_distance.identity)]
        self.overlay('runtime', decode_threads=2, slam_timeout_base_s=900)
        self.assertEqual(original, [function() for function in (detection.identity, tag_distance.identity)])

        document = read_yaml(reconstruction_config.COMMON_PATH)
        document['gripper_tags'].update(candidate_limit=48, full_search_interval_frames=10)
        common_override = self.root / 'common.yaml'
        write_yaml(common_override, document)
        with patch.object(reconstruction_config, 'COMMON_PATH', common_override):
            reconstruction_config.clear_caches()
            self.addCleanup(reconstruction_config.clear_caches)
            for before, function in zip(original, (detection.identity, tag_distance.identity)):
                self.assertNotEqual(before, function())
            detector = MarkerDetector()
            self.assertEqual(detector._candidate_limit, 48)
            self.assertEqual(detector._full_search_interval, 10)
        reconstruction_config.clear_caches()

    def test_gripper_roi_default_is_shared_by_scene_and_detection(self):
        roi = (620, 990, 1330, 1240)
        prior_identity = detection.identity()
        document = read_yaml(reconstruction_config.COMMON_PATH)
        document['gripper_tags']['roi_px'] = list(roi)
        common_override = self.root / 'common.yaml'
        write_yaml(common_override, document)
        with patch.object(reconstruction_config, 'COMMON_PATH', common_override):
            reconstruction_config.clear_caches()
            self.addCleanup(reconstruction_config.clear_caches)
            self.assertEqual(reconstruction_config.load_reconstruction().gripper_tags.roi_px, list(roi))
            self.assertEqual(
                reconstruction_config.load_reconstruction(
                    overrides={'gripper_tags': {'roi_px': [1, 2, 3, 4]}}
                ).gripper_tags.roi_px,
                [1, 2, 3, 4],
            )
            self.assertNotEqual(detection.identity(), prior_identity)
            self.assertEqual(detection.identity()['default_roi_px'], list(roi))
        reconstruction_config.clear_caches()

    def test_viewer_content_changes_invalidate_only_related_artifacts(self):
        video = self.root / 'video.mp4'
        video.write_bytes(b'video')
        with patch.object(media, 'find_ffmpeg', return_value='/ffmpeg'):
            preview, frame = media._preview_target(video), media.video_version(video)
            self.overlay('viewer', preview_workers=3, preview_pending=5, preview_timeout_s=900,
                         preview_encode_threads=2, frame_cache_entries=1)
            self.assertEqual(media._preview_target(video), preview)
            self.assertEqual(media.video_version(video), frame)
            self.overlay('viewer', preview_crf=20)
            self.assertNotEqual(media._preview_target(video), preview)
            self.assertEqual(media.video_version(video), frame)
            self.overlay('viewer', frame_quality=8)
            self.assertEqual(media._preview_target(video), preview)
            self.assertNotEqual(media.video_version(video), frame)

    def test_viewer_configured_cache_and_single_resource_bundle(self):
        self.overlay('viewer', frame_cache_entries=1, preview_workers=2, preview_pending=3,
                     decode_concurrency=3)
        with ThreadPoolExecutor(max_workers=8) as threads:
            bundles = list(threads.map(lambda _: media.preview_service.resources(), range(20)))
        self.assertTrue(all(bundle is bundles[0] for bundle in bundles))
        semaphore, executor = bundles[0]
        self.assertEqual(executor._max_workers, 2)
        for _ in range(3):
            self.assertTrue(semaphore.acquire(blocking=False))
        self.assertFalse(semaphore.acquire(blocking=False))
        for _ in range(3):
            semaphore.release()
        calls = []
        @cache.bounded('frame_cache_entries')
        def invoke(key):
            calls.append(key)
            return key
        for key in (1, 1, 2, 1):
            invoke(key)
        self.assertEqual(calls, [1, 2, 1])

    def test_display_budget_does_not_reject_or_mutate_published_map(self):
        self.overlay('viewer', map_max_points=2)
        document = dict(kind='umi_map_view', schema_version=1, maps=[dict(index=0,
            coordinates='map', alignment=dict(status='unaligned'), points=[[i, 0, 0] for i in range(5)],
            keyframes=[], bounds=None)])
        self.assertEqual(len(maps.validate(document)['maps'][0]['points']), 5)
        with patch.object(maps, '_load', return_value=document):
            self.assertEqual(len(maps.load(self.root, {})['maps'][0]['points']), 2)
        self.assertEqual(len(document['maps'][0]['points']), 5)

    def test_viewer_show_config_uses_yaml_and_cli_without_resources(self):
        self.overlay('storage', data_root='/mnt/sda/custom_umi_data')
        self.overlay('viewer', port=8000, preview_workers=2, preview_pending=3)
        with patch.object(server, 'RecordingCatalog') as catalog, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(server.main(['--show-config', '--port', '0']), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report['effective']['port'], 0)
        self.assertEqual(report['effective']['root'], '/mnt/sda/custom_umi_data/tasks')
        self.assertEqual(report['effective']['preview_workers'], 2)
        self.assertEqual(report['map_export']['timeout_s'], 180)
        self.assertEqual(report['configuration']['origins']['port'], 'command_line:--port')
        self.assertFalse(media.preview_service.is_active)
        catalog.assert_not_called()

    def test_invalid_config_is_reported_before_listen_and_help_still_works(self):
        self.overlay('viewer', port='oops')
        with patch.object(server, 'ViewerHTTPServer') as listen, redirect_stderr(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as error:
                server.main([])
        self.assertEqual(error.exception.code, 2)
        self.assertIn('viewer.yaml', output.getvalue())
        listen.assert_not_called()
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as help_exit:
            server.main(['--help'])
        self.assertEqual(help_exit.exception.code, 0)


