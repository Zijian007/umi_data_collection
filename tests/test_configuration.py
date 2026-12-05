"""配置读取、结构校验和项目默认值。"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import test_calibration_workflow as calibration_tests
from collection_defaults_fakes import defaults_document, patched_defaults
from registry_fakes import legacy_bundle
from trajectory_fakes import fusion_output

from registry_fakes import SAMPLE_CAMERA_JSON

from umi.viewer import cache
from umi.viewer import maps
from umi.viewer import server
from umi.viewer import video as media
from umi.calibration import result_io
from umi.calibration import workflow as calibration_workflow
from umi.calibration.models import CalibrationRequest, SegmentPaths
from umi.calibration.pipeline import inputs
from umi.config import collection_schema
from umi.config import loader as config
from umi.config import operational_settings as settings
from umi.config import reconstruction as reconstruction_config
from umi.config.collection_schema import normalize_collection, validate_collection_defaults
from umi.devices import calibration_assets, registry
from umi.infra.files import read_yaml, write_yaml
from umi.perception.orb import settings as orb_settings
from umi.perception.gripper import distance as tag_distance
from umi.perception.gripper import detection
from umi.perception.gripper.detection import MarkerDetector
from umi.perception.video.lens import prepare_mask
from umi.reconstruction.estimation.models import FusionArtifacts
from umi.reconstruction.local_orb import attempts as reconstruction
from umi.scene.task.inputs import prepare as recordings
from umi.config.parameter_models import reconstruction_leaf_paths

# Configuration boundaries, precedence, provenance and safe workflow behavior.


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
        self.assertEqual(p.recording.video.size_px, 720)
        self.assertEqual((p.segment_engine.retry.maximum_tries, p.segment_engine.retry.target_localized_fraction), (3, .95))
        self.assertEqual((p.fusion.step, p.fusion.node_stride, p.fusion.refine_chain_pairs), (30, 5, 8))
        self.assertEqual((p.fusion.group_scale_ratio, p.fusion.split_rotation_deg), (1.25, 15))
        self.assertEqual((p.fusion.acc_noise, p.fusion.gyro_noise, p.fusion.gyro_bias_rw), (.002, .0002, .00002))
        c = config.load('calibration').values
        self.assertEqual((c.board.intrinsics_step, c.board.validation_step), (5, 1))
        self.assertEqual((c.checks.ate_fail_mm, c.checks.scale_warn, c.checks.scale_fail), (30, .03, .1))
        with self.assertRaises(FrozenInstanceError):
            p.fusion.step = 10

    def test_environment_tag_defaults_have_one_shared_source(self):
        from umi.config import reconstruction

        calibration_config = config.load('calibration')
        trajectory = calibration_config.load_trajectory_validation()
        unified = reconstruction.load_reconstruction()
        self.assertEqual(trajectory.sources, (str(reconstruction.COMMON_PATH),))
        self.assertEqual(trajectory.values.shared.poster, unified.shared.poster)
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
        bad = ["fusoin:\n  solver: {}", "shared:\n  solver:\n    stride: 5",
               "shared:\n  alignment:\n    step_frames: true", "shared:\n  solver:\n    node_stride: 1.5",
               "shared:\n  imu:\n    noise:\n      acc_noise: 0", "shared:\n  imu:\n    noise:\n      gyro_noise: .nan",
               "shared:\n  visual:\n    position_sigma_m: .inf",
               "recording:\n  video:\n    size_px: 719", "recording:\n  video:\n    size_px: 1442", "recording:\n  video:\n    size_px: 0",
               "recording:\n  video:\n    size_px: true", "recording:\n  video:\n    size_px: 720.0",
               "recording:\n  video:\n    crf: 52", "recording:\n  video:\n    preset: \"made-up\"",
               "segment_engine:\n  retry:\n    target_localized_fraction: 1.1", "segment_engine:\n  retry:\n    maximum_tries: 0",
               "segment_engine:\n  chains:\n    group_scale_ratio: 0.5",
               "shared:\n  imu:\n    initial_gyro_bias:\n      minimum_samples: 3000",
               "shared:\n  orb:\n    scale_factor: 1.0", "shared:\n  orb:\n    minimum_fast: 30", "schema_version: 2",
               "shared:\n  alignment:\n    step_frames: \"10\"", "shared: 10", "shared:\n  zupt:\n    enabled: 1",
               "backends:\n  scene_map:\n    localization:\n      minimum_localized_fraction: 0.4", "trajectory:\n  fusion: {}"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                reconstruction_config.load_reconstruction(self.overlay(text), trajectory_only=True)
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
                     'shared:\n  alignment:\n    step_frames: 10\n    step_frames: 20\n'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'duplicate key'):
                reconstruction_config.load_reconstruction(self.overlay(text))

    def test_yaml_requires_mapping_roots_and_string_keys(self):
        for text in ('', '# empty', 'null', '[]', '42', '1: value',
                     'shared:\n  1: 2\n', 'shared: []', '{}\n---\n{}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                reconstruction_config.load_reconstruction(self.overlay(text))
        self.assertEqual(reconstruction_config.load_reconstruction(self.overlay('{}')),
                         reconstruction_config.load_reconstruction())

    def test_yaml_boolean_semantics_and_safe_tags(self):
        for word in ('on', 'off', 'yes', 'no'):
            with self.subTest(word=word), self.assertRaises(ValueError):
                reconstruction_config.load_reconstruction(self.overlay(f'shared:\n  zupt:\n    enabled: {word}'))
        for text in ('%YAML 1.1\n---\nshared:\n  zupt:\n    enabled: on\n',
                     'shared:\n  alignment:\n    step_frames: !!python/object/apply:builtins.int ["7"]',
                     'shared:\n  alignment:\n    step_frames: !custom 7'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                reconstruction_config.load_reconstruction(self.overlay(text))

    def test_yaml_scientific_notation_and_complete_snapshot_roundtrip(self):
        resolved = reconstruction_config.load_reconstruction(self.overlay(
            'shared:\n  imu:\n    noise:\n      gyro_noise: 2e-4\n  solver:\n    linear_tolerance: 1e-12'))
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
            "shared:\n  visual:\n    position_sigma_m: 1\n  alignment:\n    step_frames: 15\n", 'a.yaml')
        b = self._trajectory_cfg(
            "# comment\nshared:\n  alignment:\n    step_frames: 15\n  visual:\n    position_sigma_m: 1.0\n", 'b.yaml')
        self.assertEqual((a.computation_hash, a.evaluation_hash), (b.computation_hash, b.evaluation_hash))
        self.assertNotEqual(a.sources, b.sources)

    def test_numerical_and_evaluation_hashes_are_independent(self):
        default = self._trajectory_cfg('{}', 'default.yaml')
        notes = self._trajectory_cfg("segment_engine:\n  reporting:\n    warnings:\n      minimum_localized_fraction: 0.8", 'notes.yaml')
        retry = self._trajectory_cfg("segment_engine:\n  retry:\n    target_localized_fraction: 0.8", 'retry.yaml')
        self.assertEqual(notes.computation_hash, default.computation_hash)
        self.assertNotEqual(notes.evaluation_hash, default.evaluation_hash)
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
        (defaults / 'validation.yaml').write_text('shared:\n  solver:\n    node_stride: 3\n')
        expert = self.overlay('checks:\n  ate_fail_mm: 20\n')
        with patch.object(config, 'ALGORITHM_DIRECTORY', defaults):
            calibration = config.load('calibration', expert)
        self.assertEqual(calibration.load_trajectory_validation().values.fusion.node_stride, 3)

    def test_c_applies_relative_trajectory_overrides_with_calibration_constraints(self):
        self.overlay(
            'shared:\n  orb:\n    initial_tag:\n      size_m: 0.024\n  solver:\n    node_stride: 3\n',
            'trajectory-tuning.yaml')
        c = config.load('calibration', self.overlay('trajectory_validation:\n  config: trajectory-tuning.yaml\n'))
        original = c.load_trajectory_validation()
        measured = c.load_trajectory_validation(tag_size_m=.0357)
        self.assertEqual(original.values.shared.orb.initial_tag.size_m, .024)
        self.assertEqual(measured.values.shared.orb.initial_tag.size_m, .0357)
        self.assertEqual(measured.values.fusion.node_stride, 3)
        self.assertNotEqual(original.computation_hash, measured.computation_hash)
        self.assertEqual(measured.snapshot()['cli_overrides'], {'shared': {'orb': {'initial_tag': {'size_m': .0357}}}})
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
        self.assertTrue(reconstruction.assess_try(result, p.segment_engine.retry, p.shared.poster)['suspicious'])
        self.assertFalse(reconstruction.assess_try(
            result, replace(p.segment_engine.retry, target_localized_fraction=.8), p.shared.poster)['suspicious'])

    def test_slam_generation_uses_both_measurement_and_algorithm_config(self):
        p = reconstruction_config.load_reconstruction(self.overlay("shared:\n  orb:\n    features: 777\n    initial_fast: 21"))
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
                    p = reconstruction_config.load_reconstruction(overrides={'recording': {'video': {'size_px': size}}})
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
        video_parameters = reconstruction_config.load_reconstruction(overrides={'recording': {'video': {'size_px': 960, 'crf': 11, 'preset': 'slow'}}}).recording.video
        with patch.object(config, 'load', side_effect=AssertionError('unexpected defaults reload')), patch.object(make_lens_video.subprocess, 'run', return_value=SimpleNamespace(stdout='{"streams":[{"nb_read_frames":"1"}]}')) as run, contextlib.redirect_stdout(io.StringIO()):
            make_lens_video.render('source.insv', str(cam.parent), str(video), 'right', video=video_parameters)
        command = run.call_args_list[0].args[0]
        self.assertEqual(command[command.index('-crf')+1], '11')
        self.assertEqual(command[command.index('-preset')+1], 'slow')
        self.assertIn('scale=960:960:flags=area', command[command.index('-vf')+1])
        manifest = json.loads(video.with_name('front_manifest.json').read_text())
        self.assertEqual(manifest['size'], 960)

    def test_v2_bundle_preserves_measurement_and_rejects_tampering(self):
        bundle = legacy_bundle(self.root / 'bundle')
        description = calibration_assets.describe(bundle, 'user')
        self.assertEqual(description['bundle_schema_version'], 2)
        self.assertEqual(description['measurement'], calibration_assets.read_basalt(SAMPLE_CAMERA_JSON))
        camera = bundle / 'calibration_r1440.json'
        camera.write_text(camera.read_text()+' ')
        with self.assertRaises(calibration_assets.CalibrationError):
            calibration_assets.describe(bundle, 'user')

    def test_v1_bundle_is_rejected(self):
        target = legacy_bundle(self.root / 'legacy')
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
        for _, path in segments.items():
            path.write_bytes(b'recording')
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
        helper = calibration_tests.FullWorkflowTests()
        with tempfile.TemporaryDirectory() as temp, helper.simulation(Path(temp)) as (args, commands, install):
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
            cfg.write_text("board:\n  validation_step: 2")
            self.assertEqual(calibration_workflow.recheck(output, cfg), 2)
            self.assertEqual(report_before, (output / 'run/record.json').read_bytes())

    def test_calibration_overrides_reach_solver_and_physical_check_commands(self):
        helper = calibration_tests.FullWorkflowTests()
        with tempfile.TemporaryDirectory() as temp, helper.simulation(Path(temp)) as (args, commands, install):
            path = Path(temp) / 'custom.yaml'
            path.write_text("imu:\n  gyro_noise: 0.0004\ngravity:\n  window_s: 0.7\n  minimum_window_span_fraction: 0.9\nboard:\n  intrinsics_step: 7\n  validation_step: 2\n")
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


# 操作配置的冻结、覆盖、资源预算与缓存边界。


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
        for name in (settings.SNAPSHOT_ENV, 'UMI_OPENCV_THREADS', 'UMI_EXPORT_PYTHON', '_UMI_CALLER_PYTHON3'):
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
        self.assertEqual(configured.origins['opencv_threads'], 'environment:UMI_OPENCV_THREADS')
        self.assertTrue(configured.origins['decode_threads'].endswith('runtime.yaml'))
        with self.assertRaises(TypeError):
            configured.values['decode_threads'] = 7
        self.overlay('viewer', port=8000)
        configured = settings.load('viewer', overrides={'port': 0})
        self.assertEqual(configured.values['port'], 0)
        self.assertEqual(configured.origins['port'], 'command_line:--port')
        self.assertEqual(self.defaults['viewer']['port'], 9092)
        export_defaults = settings.load('export', environment={})
        self.assertEqual(export_defaults.values['output_root'], 'exports')
        self.assertEqual(export_defaults.values['repo_id_namespace'], 'local')
        self.assertEqual(export_defaults.values['fps'], 30)
        self.assertEqual(export_defaults.values['lerobot_version'], 'v2.1')
        self.assertEqual(export_defaults.values['pose_target'], 'g2_flange')
        self.assertEqual(export_defaults.values['image_size'], 384)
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
                 ('runtime', {'unknown': 2}), ('viewer', {'port': 65536}),
                 ('viewer', {'preview_workers': 3, 'preview_pending': 2}),
                 ('viewer', {'preview_width': 721}), ('viewer', {'map_max_points': 50001}),
                 ('viewer', {'host': ''}), ('viewer', {'preview_timeout_s': float('inf')}),
                 ('export', {'fps': 0}), ('export', {'lerobot_version': 'v1.0'}),
                 ('export', {'pose_target': 'other'}), ('export', {'output_root': ''}),
                 ('export', {'repo_id_namespace': 'a/b'}), ('export', {'python': '   '}),
                 ('export', {'image_size': 0}), ('export', {'image_size': 225}), ('export', {'image_size': True})]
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
        document['measurements']['gripper_tags'].update(candidate_limit=48, full_search_interval=10)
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
        document['measurements']['gripper_tags']['roi_px'] = list(roi)
        common_override = self.root / 'common.yaml'
        write_yaml(common_override, document)
        with patch.object(reconstruction_config, 'COMMON_PATH', common_override):
            reconstruction_config.clear_caches()
            self.addCleanup(reconstruction_config.clear_caches)
            self.assertEqual(reconstruction_config.load_reconstruction().measurements.gripper_tags.roi_px, list(roi))
            self.assertEqual(
                reconstruction_config.load_reconstruction(
                    overrides={'measurements': {'gripper_tags': {'roi_px': [1, 2, 3, 4]}}}
                ).measurements.gripper_tags.roi_px,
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
            self.overlay('viewer', preview_workers=2, preview_pending=3, preview_timeout_s=900,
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
            bundles = list(threads.map(lambda _: media._resources(), range(20)))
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
        self.overlay('viewer', port=8000, preview_workers=2, preview_pending=3)
        with patch.object(server, 'RecordingCatalog') as catalog, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(server.main(['--show-config', '--port', '0']), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report['effective']['port'], 0)
        self.assertEqual(report['effective']['preview_workers'], 2)
        self.assertEqual(report['map_export']['timeout_s'], 180)
        self.assertEqual(report['configuration']['origins']['port'], 'command_line:--port')
        self.assertIsNone(media._resource_pair)
        catalog.assert_not_called()

    def test_invalid_config_is_reported_before_listen_and_help_still_works(self):
        self.overlay('viewer', port='oops')
        with patch.object(server, 'ThreadingHTTPServer') as listen, redirect_stderr(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as error:
                server.main([])
        self.assertEqual(error.exception.code, 2)
        self.assertIn('viewer.yaml', output.getvalue())
        listen.assert_not_called()
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as help_exit:
            server.main(['--help'])
        self.assertEqual(help_exit.exception.code, 0)


class CollectionDefaultsTests(unittest.TestCase):
    def test_missing_file_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                collection_schema.load_defaults(Path(directory) / 'missing.yaml')

    def test_project_file_uses_the_collection_layout(self):
        config = collection_schema.load_defaults()
        self.assertEqual(config.path, collection_schema.DEFAULT_COLLECTION_PATH.resolve())
        self.assertEqual(set(config.values), {'audio_sync', 'map', 'backend'})
        self.assertEqual(config.report(), dict(path=str(config.path), values=dict(config.values)))

    def test_normalizes_declared_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'collection_defaults.yaml'
            write_yaml(path, dict(sync=dict(mode='assumed_simultaneous', algorithm='kiwi'),
                                  map=dict(layout='shared', reference_arm='right'),
                                  backend=dict(mode='poster_vio', auto_order=['poster_vio', 'scene_map'],
                                               poster_vio=dict(base_tag=False),
                                               edge_trim=dict(enabled=True, minimum_missing_duration_s=1.5))))
            config = collection_schema.load_defaults(path)
        self.assertEqual(config.values, dict(audio_sync=dict(enabled=False, algorithm='kiwi'),
                                             map=dict(layout='shared', reference_arm='right'),
                                             backend=dict(mode='poster_vio', auto_order=('poster_vio', 'scene_map'),
                                                          base_tag_enabled=False,
                                                          edge_trim=dict(enabled=True, minimum_missing_duration_s=1.5))))

    def test_invalid_missing_and_out_of_scope_fields_are_rejected(self):
        default = read_yaml(collection_schema.DEFAULT_COLLECTION_PATH)
        for path, value in (
                (('sync', 'mode'), 'manual'),
                (('sync', 'mode'), True),
                (('sync', 'algorithm'), 'bogus'),
                (('map', 'layout'), 'bogus'),
                (('map', 'reference_arm'), 'both'),
                (('map', 'version'), 'map-v1'),
                (('map', 'poster_scale'), 'correct'),
                (('backend', 'mode'), 'bogus'),
                (('backend', 'auto_order'), []),
                (('backend', 'auto_order'), ['poster_vio', 'poster_vio']),
                (('backend', 'auto_order'), ['auto']),
                (('backend', 'poster_vio', 'base_tag'), 1),
                (('backend', 'poster_vio', 'base_tag'), {'enabled': True}),
                (('backend', 'poster_vio', 'robust_inertial_seed'), True),
                (('backend', 'edge_trim', 'enabled'), 'yes'),
                (('backend', 'edge_trim', 'minimum_missing_duration_s'), 0),
                (('backend', 'scene_map'), {}),
                (('kit',), 'kit_001'),
                (('tasks',), {}),
                (('schema_version',), 2)):
            document = deepcopy(default)
            section = document
            for key in path[:-1]:
                section = section[key]
            section[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_collection_defaults(document)
        for path in (('sync',), ('sync', 'mode'), ('sync', 'algorithm'), ('map', 'layout'), ('backend', 'mode'),
                     ('backend', 'auto_order'), ('backend', 'poster_vio', 'base_tag'),
                     ('backend', 'edge_trim'), ('backend', 'edge_trim', 'enabled'),
                     ('backend', 'edge_trim', 'minimum_missing_duration_s')):
            document = deepcopy(default)
            section = document
            for key in path[:-1]:
                section = section[key]
            section.pop(path[-1])
            with self.subTest(missing=path), self.assertRaises(ValueError):
                validate_collection_defaults(document)


class CollectionSchemaTests(unittest.TestCase):
    def base(self):
        return dict(
            kit='kit_001',
            arms=['left', 'right'],
            description='shelf',
            poster=dict(layout='poster.json', detection=True),
            backend=dict(mode='auto', scene_map=dict(poster_constraint='staged')))

    def test_reads_project_defaults_and_honors_explicit_overrides(self):
        with TemporaryDirectory() as directory:
            options = defaults_document()
            options['backend']['mode'] = 'poster_vio'
            options['map'] = dict(layout='per_arm', reference_arm='right')
            with patched_defaults(directory, options):
                document = dict(kit='kit', arms=['left'], mapping={})
                inherited = normalize_collection(document)
                overridden = normalize_collection({**document, 'backend': {'mode': 'auto'},
                                                   'map': {'layout': 'shared'}})
        self.assertEqual(inherited['reconstruction']['backend'], 'poster_vio')
        self.assertEqual(inherited['scene']['layout'], 'per_arm')
        self.assertEqual(inherited['scene']['map_reference_arm'], 'right')
        self.assertEqual(overridden['reconstruction']['backend'], 'auto')
        self.assertEqual(overridden['scene']['layout'], 'shared')
        self.assertEqual(overridden['scene']['map_reference_arm'], 'right')

    def test_edge_trim_inherits_defaults_and_honors_batch_and_task_overrides(self):
        with TemporaryDirectory() as directory:
            options = defaults_document()
            options['backend']['edge_trim'] = dict(enabled=True, minimum_missing_duration_s=1.5)
            with patched_defaults(directory, options):
                document = dict(kit='kit', arms=['left'], mapping={})
                inherited = normalize_collection(document)
                disabled = normalize_collection({**document, 'backend': {'edge_trim': {'enabled': False}}})
                task_override = normalize_collection({
                    **document,
                    'tasks': {'take_001': {'backend': {'edge_trim': {'enabled': False}}}},
                })
                self.assertEqual(inherited['reconstruction']['poster_edge_trim'],
                                 dict(enabled=True, minimum_missing_duration_s=1.5))
                self.assertEqual(disabled['reconstruction']['poster_edge_trim'], dict(enabled=False))
                self.assertEqual(task_override['tasks']['take_001']['reconstruction']['poster_edge_trim'],
                                 dict(enabled=False))

                options['backend']['edge_trim'] = dict(enabled=False, minimum_missing_duration_s=2.2)
            with patched_defaults(directory, options):
                from umi.config.collection_schema import apply_backend_options
                from umi.scene.models import Scene
                from umi.config.reconstruction import load_reconstruction

                enabled_batch = normalize_collection({**document, 'backend': {'edge_trim': {'enabled': True}}})
                scene = Scene(Path(directory) / 'collection.yaml', 'batch', 'auto', 'left',
                              {}, {}, load_reconstruction())
                applied = apply_backend_options(scene, enabled_batch['reconstruction'])
                self.assertEqual(applied.recording_trim, dict(enabled=True, minimum_missing_duration_s=2.2))

    def test_normalizes_map_poster_reconstruction_and_task_override(self):
        document = self.base()
        document['backend']['poster_vio'] = dict(base_tag=False)
        document.update(map=dict(layout='per_arm', reference_arm='right', version='map-v1'),
                        tasks=dict(take_001=dict(
                            arms=['right'], sync='assumed_simultaneous',
                            map=dict(epoch='epoch_001'),
                            backend=dict(mode='poster_vio', poster_vio=dict(base_tag=True)))))
        normalized = normalize_collection(document)
        self.assertNotIn('schema_version', normalized)
        self.assertEqual(normalized['scene']['layout'], 'per_arm')
        self.assertEqual(normalized['scene']['map_reference_arm'], 'right')
        self.assertEqual(normalized['scene']['description'], 'shelf')
        self.assertEqual(normalized['map_version'], 'map-v1')
        self.assertEqual(normalized['tasks']['take_001']['expected_arms'], ['right'])
        self.assertEqual(normalized['tasks']['take_001']['map_epoch'], 'epoch_001')
        self.assertEqual(normalized['tasks']['take_001']['synchronization'], 'assumed_simultaneous')
        self.assertEqual(normalized['tasks']['take_001']['reconstruction']['backend'], 'poster_vio')
        self.assertFalse(normalized['reconstruction']['base_tag']['enabled'])
        self.assertTrue(normalized['tasks']['take_001']['reconstruction']['base_tag']['enabled'])

    def test_omitted_poster_depends_on_backends_instead_of_organizer_layout(self):
        document = dict(kit='kit_001', arms=['left'])
        inherited = normalize_collection(document)
        explicit = {**document, 'backend': {'mode': 'auto'}}
        self.assertEqual(normalize_collection(explicit), inherited)
        self.assertEqual(normalize_collection({**explicit, 'mapping': {}}), inherited)
        self.assertNotIn('tags', normalize_collection({**explicit, 'poster': None})['scene'])
        map_only = {**explicit, 'backend': {'mode': 'auto', 'auto_order': ['scene_map']}}
        self.assertNotIn('tags', normalize_collection(map_only)['scene'])
        map_only['tasks'] = {'take_001': {'backend': {'mode': 'poster_vio'}}}
        self.assertIn('tags', normalize_collection(map_only)['scene'])

    def test_task_keys_mirror_the_batch_keys(self):
        document = self.base()
        document.update(instruction='batch instruction', tasks=dict(
            take_001={}, take_002=dict(instruction='own instruction', sync=dict(
                mode='manual', offsets_s=dict(left=0., right=.1), confirmed=True, note='checked'))))
        tasks = normalize_collection(document)['tasks']
        self.assertEqual(tasks['take_001']['instruction'], 'batch instruction')
        self.assertEqual(tasks['take_002']['instruction'], 'own instruction')
        self.assertEqual(tasks['take_002']['synchronization']['offsets_s'], dict(left=0., right=.1))

    def test_task_base_tag_switch_can_inherit_batch_setting(self):
        document = self.base()
        document['backend']['poster_vio'] = dict(base_tag=False)
        document['tasks'] = dict(take_001=dict(backend=dict(mode='poster_vio')))
        normalized = normalize_collection(document)
        self.assertNotIn('base_tag', normalized['tasks']['take_001']['reconstruction'])

    def test_arms_are_required_and_tasks_cannot_expand_them(self):
        document = self.base()
        document.pop('arms')
        with self.assertRaisesRegex(ValueError, '需要 arms'):
            normalize_collection(document)
        document['arms'] = ['right']
        document['tasks'] = dict(take_001=dict(arms=['left']))
        with self.assertRaisesRegex(ValueError, 'tasks.take_001.arms'):
            normalize_collection(document)
        for value in (None, [], ['right', 'right'], [['right']]):
            document['tasks']['take_001']['arms'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_collection(document)

    def test_batch_sync_mode_selects_the_default_for_two_arm_tasks(self):
        document = self.base()
        self.assertNotIn('audio_sync_enabled', normalize_collection(document))
        for mode, enabled in (('audio_auto', True), ('assumed_simultaneous', False)):
            document['sync'] = dict(mode=mode)
            self.assertIs(normalize_collection(document)['audio_sync_enabled'], enabled)
        document['sync'] = dict(algorithm='kiwi')
        self.assertEqual(normalize_collection(document)['audio_sync_algorithm'], 'kiwi')
        for record in (dict(mode='manual'), dict(mode=True), dict(enabled=True), dict(algorithm='other')):
            document['sync'] = record
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, r'sync'):
                normalize_collection(document)

    def test_poster_scale_replaces_the_mapping_switches(self):
        document = self.base()
        expected = dict(off=(False, False), diagnose=(True, False), correct=(True, True))
        for scale, (mapping, correction) in expected.items():
            document['map'] = dict(poster_scale=scale)
            tags = normalize_collection(document)['scene']['tags']
            with self.subTest(scale=scale):
                self.assertEqual((tags['mapping']['enabled'], tags['mapping']['scale']['enabled']),
                                 (mapping, correction))
        document['map'] = dict(poster_scale='on')
        with self.assertRaisesRegex(ValueError, 'map.poster_scale'):
            normalize_collection(document)
        document['map'] = dict(poster_scale='diagnose')
        document['poster']['detection'] = False
        with self.assertRaisesRegex(ValueError, '冲突'):
            normalize_collection(document)
        document.pop('poster')
        document['backend'] = dict(mode='scene_map')
        with self.assertRaisesRegex(ValueError, 'poster.layout'):
            normalize_collection(document)

    def test_poster_constraint_is_one_choice(self):
        document = self.base()
        for value, policy in (('staged', dict(enabled=True, method='staged')),
                              ('joint', dict(enabled=True, method='joint')), ('off', dict(enabled=False))):
            document['backend']['scene_map'] = dict(poster_constraint=value)
            with self.subTest(value=value):
                self.assertEqual(normalize_collection(document)['reconstruction']['scene_map_poster_constraint'],
                                 policy)

    def test_rejects_schema_version_and_conflicting_task_map_selectors(self):
        with self.assertRaisesRegex(ValueError, '不支持 schema_version'):
            normalize_collection(dict(schema_version=1))
        document = self.base()
        document['tasks'] = dict(take_001=dict(map=dict(epoch='e', version='v')))
        with self.assertRaisesRegex(ValueError, '不能同时'):
            normalize_collection(document)

    def test_unsupported_collection_fields_use_the_same_validation(self):
        for document, field in (
                (dict(kit='kit_001', recording=dict(arms=['left'])), 'recording'),
                (dict(kit='kit_001', arms=['left'], scene=dict(description='x')), 'scene'),
                (dict(kit='kit_001', arms=['left'], environment_poster=dict(layout_path='p.json')),
                 'environment_poster'),
                (dict(kit='kit_001', arms=['left'], map=dict(selection=dict(version='v'))), 'map.selection'),
                (dict(kit='kit_001', arms=['left'], backend=dict(mode='auto', poster_edge_trim={})),
                 'backend.poster_edge_trim'),
                (dict(kit='kit_001', arms=['left'], backend=dict(
                    mode='auto', poster_vio=dict(initialization=dict(max_observation_gap_s=3.)))),
                 'backend.poster_vio.initialization'),
                (dict(kit='kit_001', arms=['left'], tasks=dict(take_001=dict(synchronization='audio_auto'))),
                 'tasks.take_001.synchronization')):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, rf'未知字段.*{field.rsplit(".", 1)[-1]}'):
                normalize_collection(document)

    def test_rejects_unknown_backend_poster_and_task_fields(self):
        document = self.base()
        document['reconstruction'] = dict(backend='auto')
        with self.assertRaisesRegex(ValueError, '未知字段.*reconstruction'):
            normalize_collection(document)
        document.pop('reconstruction')
        for field, value in (('task_constraint', True), ('layout_path', 'p.json')):
            document['poster'][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'poster 含未知字段'):
                normalize_collection(document)
            document['poster'].pop(field)
        document['tasks'] = dict(take_001=dict(reconstruction={}))
        with self.assertRaisesRegex(ValueError, r'tasks\.take_001 含未知字段'):
            normalize_collection(document)

    def test_backend_reports_invalid_options_at_the_public_paths(self):
        document = dict(kit='kit_001', arms=['right'])
        for section, options, field in (
            ('scene_map', dict(poster_constraint='other'), 'poster_constraint'),
            ('poster_vio', dict(base_tag=None), 'base_tag'),
            ('poster_vio', dict(maximum_observation_gap_s=float('inf')), 'maximum_observation_gap_s'),
            ('poster_independent', dict(maximum_position_support_gap_s=False), 'maximum_position_support_gap_s'),
            ('poster_independent', dict(maximum_gravity_difference_deg=181), 'maximum_gravity_difference_deg'),
            ('edge_trim', dict(minimum_missing_duration_s=0), 'minimum_missing_duration_s'),
        ):
            document['backend'] = {'mode': 'auto', section: options}
            with self.subTest(section=section, field=field), self.assertRaisesRegex(ValueError, field):
                normalize_collection(document)

    def test_rejects_invalid_backend_declarations(self):
        for record in (dict(mode=True), dict(mode='auto', extra=True), 'auto'):
            document = dict(kit='kit_001', arms=['right'], backend=record)
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, 'backend'):
                normalize_collection(document)
        with self.assertRaisesRegex(ValueError, 'reconstruction'):
            normalize_collection(dict(kit='kit_001', arms=['right'], reconstruction=dict(mode='auto')))


# 公开重建参数树与内部轨迹、场景字段的契约测试。


def _leaf_paths(values: dict, prefix=()):
    for name, value in values.items():
        if isinstance(value, dict):
            yield from _leaf_paths(value, (*prefix, name))
        else:
            yield (*prefix, name)


class ReconstructionSchemaTests(unittest.TestCase):
    def test_yaml_schema_matches_reconstruction_parameter_leaves(self):
        paths = reconstruction_leaf_paths()
        expected = {
            path for path in paths.values()
            if path != ('schema_version',) and path[:3] != ('backends', 'scene_map', 'poster')
        }
        self.assertEqual(reconstruction_config.YAML_LEAF_PATHS, expected)

    def test_project_defaults_are_complete_and_strict(self):
        document = read_yaml(reconstruction_config.COMMON_PATH)
        self.assertEqual(document['schema_version'], reconstruction_config.SCHEMA_VERSION)
        common_fields = {key for key in reconstruction_config.YAML_LEAF_PATHS if key[0] != 'backends'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'common.yaml'
            for mutate, message in (
                    (lambda d: d['shared']['solver'].pop('node_stride'), '缺少字段'),
                    (lambda d: d['shared']['solver'].update(stride=5), '未知字段'),
                    (lambda d: d.update(backends=dict(poster_vio=dict(holdout=dict(stride=5)))), '不属于此文件'),
                    (lambda d: d.update(schema_version=2), 'schema_version'),
                    (lambda d: d.update(schema_version=4.0), 'schema_version'),
                    (lambda d: d.pop('schema_version'), 'schema_version'),
                    (lambda d: d.update(trajectory={}), 'trajectory 是未知字段')):
                broken = copy.deepcopy(document)
                mutate(broken)
                write_yaml(path, broken)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    reconstruction_config._read_default_fields(path, common_fields)

    def test_backend_default_file_checks_its_own_fields(self):
        prefix = ('backends', 'poster_vio')
        fields = {key for key in reconstruction_config.YAML_LEAF_PATHS if key[:2] == prefix}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'poster_vio.yaml'
            document = read_yaml(reconstruction_config.BACKEND_PATHS['poster_vio'])
            document['frontend'].pop('maximum_features')
            write_yaml(path, document)
            with self.assertRaisesRegex(ValueError, r'poster_vio\.yaml.*缺少字段.*maximum_features'):
                reconstruction_config._read_default_fields(path, fields, prefix=prefix)
            document['poster_guidance'] = True
            write_yaml(path, document)
            with self.assertRaisesRegex(ValueError, r'poster_vio\.yaml.*poster_guidance.*未知字段'):
                reconstruction_config._read_default_fields(path, fields, prefix=prefix)

    def test_public_tree_round_trips_the_resolved_values(self):
        tree = reconstruction_config.load_reconstruction().public_dict()
        self.assertNotIn('schema_version', tree)
        document = read_yaml(reconstruction_config.COMMON_PATH)
        document.pop('schema_version')
        document['backends'] = {name: read_yaml(path) for name, path in reconstruction_config.BACKEND_PATHS.items()}
        for path in reconstruction_config.OPTIONAL:
            tree_section = tree
            for key in path[:-1]:
                tree_section = tree_section[key]
            tree_section.pop(path[-1])
        self.assertEqual(tree, document)

    def test_old_expert_paths_and_schema_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'schema_version: 4'):
            reconstruction_config.validate_overlay(dict(schema_version=3), label='expert', scene_overrides=True)
        for path in ('video', 'fusion', 'poster', 'mapping', 'localization'):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, f'{path} 是未知字段'):
                reconstruction_config.validate_overlay({path: {}}, label='expert', scene_overrides=True)

    def test_shared_poster_fields_reach_both_engines(self):
        parameters = reconstruction_config.load_reconstruction(
            overrides=dict(shared=dict(poster=dict(acceptance=dict(maximum_position_std_m=.02)))))
        self.assertEqual(parameters.shared.poster.acceptance.maximum_position_std_m, .02)

    def test_backend_gap_overrides_the_shared_default_regardless_of_yaml_order(self):
        document = dict(backends=dict(poster_independent=dict(maximum_position_support_gap_s=4.)),
                        shared=dict(poster=dict(acceptance=dict(maximum_position_support_gap_s=3.))))
        origins = {}
        values = reconstruction_config.validate_overlay(document, label='expert.yaml', gap_sources=origins)
        self.assertEqual(values['backends']['poster_independent']['maximum_position_support_gap_s'], 4.)
        self.assertEqual(values['backends']['poster_vio']['maximum_position_support_gap_s'], 3.)
        self.assertEqual(origins['backends.poster_independent.maximum_position_support_gap_s'],
                         'expert.yaml:backends.poster_independent.maximum_position_support_gap_s')
        self.assertEqual(origins['backends.poster_vio.maximum_position_support_gap_s'],
                         'expert.yaml:shared.poster.acceptance.maximum_position_support_gap_s')

    def test_segment_overlays_reject_scene_only_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'segment.yaml'
            write_yaml(path, dict(backends=dict(scene_map=dict(localization=dict(minimum_localized_fraction=.4)))))
            with self.assertRaisesRegex(ValueError, '只用于场景流程'):
                reconstruction_config.validate_overlay(read_yaml(path), label=str(path), trajectory_only=True)
            write_yaml(path, dict(shared=dict(poster=dict(acceptance=dict(maximum_position_std_m=.02)))))
            self.assertEqual(
                reconstruction_config.validate_overlay(
                    read_yaml(path), label=str(path), trajectory_only=True)['shared']['poster']['acceptance']['maximum_position_std_m'],
                .02,
            )
