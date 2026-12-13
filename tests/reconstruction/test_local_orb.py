"""共享本地 ORB 重建阶段、视频裁切参数、rear 兜底几何与数值对齐测试。"""

from __future__ import annotations

from umi.infra.paths import PROJECT_ROOT
from tests.fakes.scene_workspace import SceneWorkflowWorkspace, independent_poster_fixture, scene_motion
from tests.fakes.calibration_workspace import native_mei
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import gtsam
import numpy as np
from tests.fakes.trajectory import fusion_output
from tests.fakes.registry import SAMPLE_CAMERA_JSON
from umi.config import loader as config
from umi.config.reconstruction import load_reconstruction
from umi.core import frame
from umi.core.geometry import imu_from_camera
from umi.devices import rear_fallback
from umi.devices import camera_selection
from umi.devices import camera_selection as trajectory_calibration
from umi.devices.calibration_assets import read_basalt
from umi.devices.camera_selection import CalibrationAssets, SelectedCalibration
from umi.devices.x3 import extraction, factory_kb4
from umi.devices.x3 import factory_geometry as factory
from umi.infra.execution import ProcessingError
from umi.perception.orb import settings as orb_settings
from umi.perception.orb import slam as visual_slam
from umi.perception.poster import layout as poster_layout
from umi.perception.video import lens as make_lens_video
from umi.perception.video.lens import prepare_lens_settings, prepare_lens_videos, prepare_mask
from umi.reconstruction.estimation.fusion import solver as fusion_solver
from umi.reconstruction.estimation.models import FusionArtifacts, OrbRecordingPaths as RecordingPaths, ReconstructionContext
from umi.reconstruction.local_orb import attempts as reconstruction
from umi.reconstruction.local_orb import attempts as runtime
from umi.reconstruction.local_orb import fusion_runner
from umi.solve.models import TaskConfig
from umi.solve.take.inputs import prepare as camera_assets
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
import cv2
from tests.fakes.trajectory import FakeEngines
from umi.apps import calib as calib_cli
from umi.calibration.validation import trajectory as calibration_trajectory
from umi.calibration import result_io
from umi.calibration import workflow as calibration_workflow
from umi.calibration.models import (
    CalibrationInputs,
    CameraImuResult,
    Decision,
    GravityResult,
    IntrinsicsResult,
    SegmentPaths,
)
from umi.calibration.pipeline import board_detection
from umi.calibration.pipeline import recordings as calibration_recordings
from umi.calibration.solve import basalt, board_pnp
from umi.calibration.validation import gravity
from umi.devices import calibration_assets
from umi.devices import registry
from umi.devices import camera_selection as selection
from umi.infra import provenance
from umi.infra.files import write_json
from umi.perception.video.lens import LensSettings, LensVideo
from umi.perception.video.recording import RecordingData
from umi.reconstruction.backends.scene_map import task as scene_reconstruction
from umi.reconstruction.prepare_recording import PreparedRecording


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.engines = FakeEngines(self.root)
        self.paths = RecordingPaths(self.root / 'output')
        self.paths.logs.mkdir(parents=True)
        environment = dict(os.environ, **self.engines.environment)
        from umi.config.reconstruction import load_reconstruction
        defaults = load_reconstruction()
        self.settings = runtime.reconstruction_settings(
            environment,
            camera_json=SAMPLE_CAMERA_JSON,
            front_mask=trajectory_calibration.DEFAULT_FRONT_MASK,
            output=self.paths.debug / 'settings',
            parameters=defaults,
        )
        self.context = ReconstructionContext(self.paths, self.settings, defaults, 100)
        self.engines.write_dataset(self.paths.dataset)
        self.data = RecordingData(dict(source={'name': 'VID.insv'}), self.paths.dataset / 'mav0/imu0/data.csv')
        self.video = self.root / 'VID.insv'
        self.video.write_bytes(b'raw recording')
        for execute in self.engines.patches():
            execute.start()
            self.addCleanup(execute.stop)
        quiet = patch.object(runtime.console, 'write')
        quiet.start()
        self.addCleanup(quiet.stop)

    def run_stages(self, context=None, data=None, *, require_poster_support=False, use_rear=False):
        context = context or self.context
        lenses = ('front', 'rear') if use_rear else ('front',)
        videos = prepare_lens_videos(
            self.video, context.paths, context.settings.lens, context.parameters, lenses=lenses
        )
        return reconstruction.run_attempts(
            videos,
            data or self.data,
            context,
            recording_name=self.video.name,
            require_poster_support=require_poster_support,
        )

    def test_explicit_stage_order_and_forwarded_data(self):
        result = self.run_stages()
        self.assertEqual([kind for kind, *_ in self.engines.calls], ['video', 'map', 'localize', 'merge', 'fuse'])
        self.assertEqual(result.chosen, 1)
        self.assertEqual(result.attempts[0]['full_fraction'], 1.0)
        calls = {kind: (command, options) for kind, command, options in self.engines.calls}
        mapping, _ = calls['map']
        locating, _ = calls['localize']
        fusion, _ = calls['fuse']
        from umi.config.reconstruction import decode_reconstruction
        self.assertEqual(mapping[mapping.index('--input_video') + 1], locating[locating.index('--input_video') + 1])
        self.assertEqual(mapping[mapping.index('--save_map') + 1], locating[locating.index('--load_map') + 1])
        self.assertEqual(fusion.front_frames, self.paths.attempt(1) / 'front/loc/frames.csv')
        self.assertEqual(fusion.imu_csv, self.data.imu_csv)
        self.assertFalse(fusion.use_rear)
        self.assertEqual(decode_reconstruction(json.loads(self.settings.parameters_file.read_text())),
                         self.context.parameters)
        self.assertIn('front_setting', (result.directory / 'logs/run.txt').read_text())

    def test_retry_uses_exact_qualified_poster_events_without_hiding_other_failures(self):
        from umi.config.reconstruction import load_reconstruction
        from umi.reconstruction.estimation.constraint_quality import scale_consistency

        directory = self.root / 'poster-quality'
        directory.mkdir()
        trajectory = directory / 'traj_tum.txt'
        trajectory.write_text(''.join(f'{1 + i / 10:.9f} 0 0 0 0 0 0 1\n' for i in range(100)))
        info = directory / 'fuse_info.json'
        for case in ('good', 'sparse_good', 'legacy', 'weak', 'long_gap', 'disabled', 'scale', 'malformed'):
            with self.subTest(case=case):
                events = [i / 10. for i in range(100)] if case == 'good' else [float(i) for i in range(10)]
                poster = dict(status='fused', observation_video_times_s=events, position_support_video_times_s=events.copy())
                if case == 'legacy':
                    poster.pop('position_support_video_times_s')
                elif case == 'weak':
                    poster['position_support_video_times_s'] = []
                elif case == 'long_gap':
                    poster['position_support_video_times_s'] = [0., 1., 2.]
                elif case == 'malformed':
                    poster['position_support_video_times_s'] = [0., 1., 100.]
                evidence = dict(
                    frames=100,
                    init_lens='front',
                    chains=dict(front=[[[0, 9], 'full']]),
                    environment_poster=poster,
                    scale_consistency=scale_consistency(
                        [dict(lens='front', chain=0, sid=0, scale_initial=1., scale_final=3. if case == 'scale' else 1.)]
                    ),
                )
                info.write_text(json.dumps(evidence))
                parameters = load_reconstruction().with_overrides({
                    'segment_engine.retry.use_poster_position_support': case != 'disabled',
                })
                context = replace(self.context, parameters=parameters, tag_fusion_enabled=True)
                fusion = FusionArtifacts(trajectory, info, fusion_output(evidence, trajectory))
                with patch.object(reconstruction, 'run_attempt', return_value=fusion):
                    result = self.run_stages(context)
                self.assertEqual(len(result.attempts), 1 if case in ('good', 'sparse_good') else 3)
                if case == 'malformed':
                    self.assertIsNone(result.chosen)
                elif case == 'scale':
                    self.assertIsNone(result.chosen)
                    self.assertFalse(result.attempts[0]['usable'])
                else:
                    self.assertIsNotNone(result.chosen)
                    self.assertEqual(result.attempts[0]['full_fraction'], .1)
                if case in ('good', 'sparse_good'):
                    quality = result.attempts[0]
                    self.assertEqual(quality['coverage_basis'], 'visual_and_poster')
                    if case == 'sparse_good':
                        self.assertLess(quality['position_support_fraction'], .95)
                    self.assertAlmostEqual(quality['maximum_position_support_gap_s'], .1 if case == 'good' else 1.)

    def test_required_poster_coverage_is_checked_before_comparing_map_placements(self):
        from umi.config.reconstruction import load_reconstruction
        from umi.reconstruction.estimation.constraint_quality import scale_consistency

        def candidate(name, chains, events):
            directory = self.root / name
            directory.mkdir()
            trajectory, info = directory / 'traj_tum.txt', directory / 'fuse_info.json'
            trajectory.write_text(''.join(f'{1 + i / 10:.9f} 0 0 0 0 0 0 1\n' for i in range(100)))
            evidence = dict(
                frames=100,
                init_lens='front',
                chains={'front': chains},
                scale_consistency=scale_consistency([dict(scale_initial=1., scale_final=1.)]),
                environment_poster=dict(status='fused', observation_video_times_s=events, position_support_video_times_s=events),
            )
            info.write_text(json.dumps(evidence))
            return FusionArtifacts(trajectory, info, fusion_output(evidence, trajectory))

        long_gap = candidate('one_bad_map', [([0, 50], 'full')], [0., 1., 2.])
        covered = candidate('two_good_maps', [([0, 24], 'full'), ([26, 50], 'full')], [float(i) for i in range(10)])
        for use_poster_for_retry in (True, False):
            with self.subTest(use_poster_for_retry=use_poster_for_retry):
                paths = RecordingPaths(self.root / str(use_poster_for_retry))
                paths.logs.mkdir(parents=True)
                self.engines.write_dataset(paths.dataset)
                parameters = load_reconstruction().with_overrides({
                    'segment_engine.retry.use_poster_position_support': use_poster_for_retry,
                })
                context = replace(self.context, paths=paths, parameters=parameters, tag_fusion_enabled=True)
                with patch.object(reconstruction, 'run_attempt', side_effect=[long_gap, covered, covered]):
                    result = self.run_stages(context, require_poster_support=True)
                self.assertEqual(result.chosen, 2)
                self.assertFalse(result.attempts[0]['usable'])
                self.assertFalse(result.attempts[0]['poster_acceptance_passed'])
                self.assertIn('共同约束缺口过长', result.attempts[0]['reason'])
                self.assertTrue(result.attempts[1]['usable'])
                self.assertTrue(result.attempts[1]['poster_acceptance_passed'])
                self.assertLess(result.attempts[0]['placements'], result.attempts[1]['placements'])
                self.assertLess(result.attempts[1]['maximum_position_support_gap_s'], 2.)

    def test_measured_lens_settings_are_preserved_without_sample_rear_fallback(self):
        front = calibration_assets.read_basalt(SAMPLE_CAMERA_JSON)
        rear = dict(front, fx=front['fx'] + 40., p=[.01, .02, .03])
        texts = {
            lens: orb_settings.slam_settings_text(camera, self.context.parameters)
            for lens, camera in dict(front=front, rear=rear).items()
        }
        output = self.root / 'measured-settings'
        settings = prepare_lens_settings(
            {**os.environ, **self.engines.environment},
            lens_settings=texts,
            front_mask=trajectory_calibration.DEFAULT_FRONT_MASK,
            output=output,
            video=self.context.parameters.video,
        )
        self.assertEqual(settings.front_settings.read_text(), texts['front'])
        self.assertEqual(settings.rear_settings.read_text(), texts['rear'])
        self.assertNotEqual(settings.front_settings.read_text(), settings.rear_settings.read_text())
        self.assertFalse((output / 'parameters.json').exists())

    def test_output_size_reaches_video_slam_mask(self):
        import cv2
        from umi.config.reconstruction import load_reconstruction

        parameters = load_reconstruction(overrides={'video': {'size_px': 960}})
        settings = runtime.reconstruction_settings(
            dict(os.environ, **self.engines.environment),
            camera_json=SAMPLE_CAMERA_JSON,
            front_mask=trajectory_calibration.DEFAULT_FRONT_MASK,
            output=self.paths.debug / 'settings-960',
            parameters=parameters,
        )
        videos = prepare_lens_videos(
            self.video, self.paths, settings.lens, parameters, lenses=('front',)
        )
        video_command = self.engines.calls[0][1]
        self.assertIn('scale=960:960:', video_command[video_command.index('-vf') + 1])
        self.assertEqual(cv2.imread(str(videos[0].mask), 0).shape, (960, 960))
        self.assertEqual(videos[0].settings, settings.lens.front_settings)

    def test_dual_lenses_visit_every_map_and_use_mapping_mask_only(self):
        rear_video = LensVideo('rear', Path('rear.mp4'), Path('rear.yaml'), None)
        with self.assertRaisesRegex(ValueError, '双镜头 ORB 重建需要环境镜头标定'):
            reconstruction.run_attempts((rear_video,), self.data, self.context, recording_name=self.video.name)
        rear = read_basalt(SAMPLE_CAMERA_JSON)
        settings = runtime.reconstruction_settings(
            self.settings.lens.environment, camera_json=SAMPLE_CAMERA_JSON,
            front_mask=trajectory_calibration.DEFAULT_FRONT_MASK, output=self.paths.debug / 'dual_settings',
            parameters=self.context.parameters, rear_measurement=rear)
        self.settings = settings
        self.context = replace(self.context, settings=settings)
        self.engines.map_count = 2
        result = self.run_stages(use_rear=True)
        kinds = [kind for kind, *_ in self.engines.calls]
        self.assertEqual(
            kinds,
            ['video', 'video', 'map', 'map', 'localize', 'localize', 'merge', 'localize', 'localize', 'merge', 'fuse'],
        )
        for kind, command, options in self.engines.calls:
            if kind == 'map':
                front = '/front/' in command[command.index('--input_video') + 1]
                self.assertEqual('--mask_img' in command, front)
            elif kind == 'localize':
                self.assertNotIn('--mask_img', command)
                self.assertIn(options['env']['ORB_MAP_INDEX'], ('0', '1'))
            elif kind == 'fuse':
                self.assertTrue(command.use_rear)
                self.assertEqual(command.rear_frames, result.directory / 'rear/loc/frames.csv')
        self.assertTrue((result.directory / 'front/loc/frames.csv').read_text().splitlines()[1].endswith(',m1'))

    def test_retry_reuses_video_and_reruns_all_three_core_stages(self):
        self.engines.bad_tries = {1}
        result = self.run_stages()
        self.assertEqual(result.chosen, 2)
        kinds = [kind for kind, *_ in self.engines.calls]
        self.assertEqual(kinds.count('video'), 1)
        for kind in ('map', 'localize', 'fuse'):
            self.assertEqual(kinds.count(kind), 2)
        for number in (1, 2):
            self.assertEqual(
                (self.paths.attempt(number) / 'front/front.mp4').resolve(),
                self.paths.lens_videos / 'front.mp4',
            )

    def test_retry_skips_fusion_when_poster_accepted_the_identical_inputs(self):
        quality = dict(placements=2, full_fraction=.65, suspicious=True, usable=True)
        with patch.object(reconstruction, 'assess_try', return_value=quality) as judge:
            result = self.run_stages(require_poster_support=True)
        self.assertEqual(result.chosen, 1)
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(
            result.attempts[-1],
            {'try': 2, 'rc': 0, 'status': 'skipped', 'repeat_of_attempt': 1, 'stop_reason': 'identical_usable_fusion_inputs'},
        )
        self.assertEqual(judge.call_count, 1)
        self.assertEqual([kind for kind, *_ in self.engines.calls].count('fuse'), 1)
        self.assertFalse(self.paths.attempt(3).exists())

    def test_retry_does_not_reuse_a_fused_candidate_rejected_by_the_poster_gate(self):
        rejected = dict(placements=2, full_fraction=.65, suspicious=True, usable=False, reason='无合格海报支持')
        with patch.object(reconstruction, 'assess_try', return_value=rejected):
            result = self.run_stages(require_poster_support=True)
        self.assertIsNone(result.chosen)
        self.assertEqual(len(result.attempts), 3)
        self.assertEqual([kind for kind, *_ in self.engines.calls].count('fuse'), 3)

    def failing_alignment(self, request, **options):
        request.output.mkdir()
        diagnostic = dict(code='NO_USABLE_LENS', poster_initialization=dict(reason='多标签海报位置观测缺口过长'))
        path = request.output / 'alignment_failure.json'
        path.write_text(json.dumps(diagnostic))
        try:
            self.engines.fuse(request, **options)
        except fusion_runner.FusionFailed as error:
            raise fusion_runner.FusionFailed(str(error), diagnostic=diagnostic, path=path) from error

    def test_identical_alignment_failure_stops_before_repeating_fusion(self):
        self.engines.failures['fuse'] = 2
        with patch.object(fusion_runner, 'execute', side_effect=self.failing_alignment), \
                patch('umi.infra.terminal.PROJECT_ROOT', self.root):
            result = self.run_stages()
        self.assertIsNone(result.chosen)
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(result.attempts[-1]['stop_reason'], 'identical_alignment_inputs')
        self.assertEqual([kind for kind, *_ in self.engines.calls].count('fuse'), 1)
        relative = (self.paths.attempt(1) / 'fuse/alignment_failure.json').relative_to(self.root)
        first, repeated = (record['reason'] for record in result.attempts)
        self.assertIn('尺度/重力初始化未通过（多标签海报位置观测缺口过长）', first)
        self.assertIn('尺度/重力初始化仍未通过（与前次输入相同，跳过重复求解：多标签海报位置观测缺口过长）', repeated)
        for message in (first, repeated):
            self.assertIn(f'诊断：{relative}', message)
            self.assertNotIn(str(self.root), message)

    def test_same_poster_seed_failure_stops_when_visual_input_changes(self):
        self.engines.failures['fuse'] = 2

        def execute(command, **options):
            result = self.engines(command, **options)
            if './x3_mono_slam' in command and '--localization_only' in command:
                path = Path(command[command.index('--output_frames_csv') + 1])
                number = next(p.removeprefix('try_') for p in path.parts if p.startswith('try_'))
                path.write_text(path.read_text().replace('0.000000', f'{number}.000000'))
            return result

        with patch('subprocess.run', side_effect=execute), patch.object(
            fusion_runner, 'execute', side_effect=self.failing_alignment
        ):
            result = self.run_stages()
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual([kind for kind, *_ in self.engines.calls].count('fuse'), 2)
        self.assertEqual(result.attempts[-1]['stop_reason'], 'identical_poster_failure')

    def test_scale_divergence_retries_despite_full_tracking_and_retains_rejection(self):
        self.engines.scale_changes = {1: 3.27}
        result = self.run_stages()
        self.assertEqual(result.chosen, 2)
        rejected = result.attempts[0]
        self.assertEqual(rejected['full_fraction'], 1.)
        self.assertFalse(rejected['usable'])
        self.assertIn('3.270', rejected['reason'])
        self.assertEqual([kind for kind, *_ in self.engines.calls].count('map'), 2)
        self.assertTrue((self.paths.attempt(1) / 'fuse/fuse_info.json').is_file())

    def test_all_divergent_attempts_fail_without_selecting_least_bad(self):
        self.engines.scale_changes = {1: 3.27, 2: .3, 3: 2.1}
        result = self.run_stages()
        self.assertIsNone(result.chosen)
        self.assertEqual(result.failed_stage, '重建质量检查')
        self.assertEqual(len(result.attempts), 3)
        self.assertTrue(all(not q['usable'] for q in result.attempts))
        self.assertIn('尺度', result.reason)

    def test_invalid_scale_cannot_displace_usable_but_fragmented_attempt(self):
        self.engines.bad_tries = {1}
        self.engines.scale_changes = {2: 3., 3: 3.}
        self.assertEqual(self.run_stages().chosen, 1)

    def test_engine_returncode_with_valid_artifact_matches_legacy_policy(self):
        self.engines.map_returncode = 139
        result = self.run_stages()
        self.assertEqual(result.chosen, 1)
        self.assertIn('map: rc=139 TRACKED', (result.directory / 'logs/run.txt').read_text())
        execution = json.loads((result.directory / 'front/map/execution.json').read_text())
        self.assertTrue(execution['compatibility_exit'])
        self.assertTrue(execution['accepted'])
        self.assertIsNone(execution['offline_sync'])
        self.assertIsNone(execution['offline_keyframe_interval_s'])
        self.assertEqual(json.loads((result.directory / 'logs/run.json').read_text())['status'], 'ok')

    def test_engine_scheduling_mode_is_recorded_for_reproducibility(self):
        def execute(command, **options):
            if './x3_mono_slam' in command:
                options['stdout'].write('offline_sync=1\noffline_keyframe_interval_s=0.2 minimum_frames=6\n')
            return self.engines(command, **options)

        with patch('subprocess.run', side_effect=execute):
            result = self.run_stages()
        for stage in ('map', 'loc_m0'):
            record = json.loads((result.directory / 'front' / stage / 'execution.json').read_text())
            self.assertTrue(record['offline_sync'])
            self.assertEqual(record['offline_keyframe_interval_s'], .2)
            self.assertEqual(record['offline_minimum_keyframe_frames'], 6)
            self.assertTrue(record['accepted'])

    def test_timeout_with_written_artifacts_is_rejected(self):
        from umi.config.reconstruction import load_reconstruction
        self.engines.map_returncode = 124
        result = self.run_stages(
            replace(self.context, parameters=load_reconstruction(overrides={'segment_engine': {'retry': {'maximum_tries': 1}}}))
        )
        self.assertIsNone(result.chosen)
        self.assertEqual(result.attempts[0]['rc'], 124)
        record = json.loads((self.paths.attempt(1) / 'front/map/execution.json').read_text())
        self.assertFalse(record['accepted'])
        self.assertFalse(record['compatibility_exit'])

    def test_orb_startup_error_includes_stderr_cause_and_log_path(self):
        from umi.config.reconstruction import load_reconstruction
        cause = 'Camera.fps parameter must be an integer number, aborting...'
        self.engines.failures['map'] = 255

        def execute(command, **options):
            if './x3_mono_slam' in command:
                options['stderr'].write('Optional parameter does not exist...\n' + cause + '\n\n')
            return self.engines(command, **options)

        with patch('subprocess.run', side_effect=execute):
            result = self.run_stages(
                replace(self.context, parameters=load_reconstruction(overrides={'segment_engine': {'retry': {'maximum_tries': 1}}}))
            )
        self.assertIsNone(result.chosen)
        self.assertEqual(result.attempts[0]['rc'], 255)
        self.assertIn(cause, result.reason)
        self.assertIn(str(self.paths.attempt(1) / 'front/map/stderr.txt'), result.reason)
        record = json.loads((self.paths.attempt(1) / 'front/map/execution.json').read_text())
        self.assertFalse(record['accepted'])

    def test_partial_frame_table_is_rejected_even_with_a_zero_exit(self):
        from umi.config.reconstruction import load_reconstruction
        self.engines.frames = 50
        result = self.run_stages(
            replace(self.context, parameters=load_reconstruction(overrides={'segment_engine': {'retry': {'maximum_tries': 1}}}))
        )
        self.assertIsNone(result.chosen)
        self.assertIn('完整帧数', result.reason)

    def test_video_failure_stops_before_any_mapping_attempt(self):
        self.engines.failures['video'] = 9
        with self.assertRaises(ProcessingError) as caught:
            self.run_stages()
        self.assertEqual(caught.exception.stage, '准备镜头视频（front）')
        self.assertEqual([kind for kind, *_ in self.engines.calls], ['video'])
        self.assertFalse(self.paths.reconstruction.exists())

    def test_each_core_failure_is_retried_and_attributes_its_stage(self):
        from umi.config.reconstruction import load_reconstruction
        for kind, stage in (('map', '建图'), ('localize', '定位'), ('merge', '合并定位'), ('fuse', 'IMU 融合')):
            with self.subTest(kind=kind):
                paths = RecordingPaths(self.root / f'failed-{kind}')
                paths.logs.mkdir(parents=True)
                self.engines.write_dataset(paths.dataset)
                self.engines.failures = {kind: 9}
                self.engines.calls.clear()
                context = replace(
                    self.context, paths=paths,
                    parameters=load_reconstruction(overrides={'segment_engine': {'retry': {'maximum_tries': 2}}})
                )
                data = replace(self.data, imu_csv=paths.dataset / 'mav0/imu0/data.csv')
                result = self.run_stages(context, data)
                self.assertIsNone(result.chosen)
                self.assertEqual(len(result.attempts), 2)
                self.assertIn(stage, result.failed_stage)
                self.assertIn('2 次重建均失败', result.reason)
                self.assertIn(stage, (paths.logs / 'runner_try2.log').read_text())
                self.assertEqual([name for name, *_ in self.engines.calls].count('video'), 1)
                if kind != 'fuse':
                    self.assertNotIn('fuse', [name for name, *_ in self.engines.calls])

    def test_missing_atlas_metadata_is_localization_failure(self):
        from umi.config.reconstruction import load_reconstruction
        self.engines.map_count = 0
        result = self.run_stages(
            replace(self.context, parameters=load_reconstruction(overrides={'segment_engine': {'retry': {'maximum_tries': 1}}}))
        )
        self.assertIsNone(result.chosen)
        self.assertIn('定位', result.failed_stage)
        self.assertIn('无法读取图集中的地图列表', result.reason)
        self.assertNotIn('fuse', [kind for kind, *_ in self.engines.calls])

    def test_invalid_fusion_quality_preserves_cause_and_stage(self):
        info = self.root / 'fuse_info.json'
        parameters = self.context.parameters
        for evidence in ([], {'frames': 'invalid'}, {'frames': 10}):
            with self.subTest(evidence=evidence):
                with self.assertRaises(ProcessingError) as caught:
                    reconstruction.assess_try(
                        FusionArtifacts(self.root / 'traj_tum.txt', info, fusion_output(evidence)),
                        parameters.segment_engine.retry,
                        parameters.poster,
                        require_poster_support=True,
                    )
                self.assertEqual(caught.exception.stage, '重建质量检查')
                self.assertEqual(caught.exception.return_code, 1)
                self.assertIn(str(info), str(caught.exception))
                self.assertIsNotNone(caught.exception.__cause__)

    def test_real_atlas_log_protocol_is_parsed_into_map_records(self):
        log = self.root / 'map.log'
        log.write_text('noise\natlas_map index 0 id 23 keyframes 81 mappoints 2492\natlas_map index 1 id 42 keyframes 16 mappoints 520\natlas_map selected index 0\n')
        maps = visual_slam.read_atlas_maps(log, lens='front')
        self.assertEqual([(item.index, item.keyframes) for item in maps], [(0, 81), (1, 16)])

    def test_irregular_times_cpu_pinning_and_fusion_parameters_are_preserved(self):
        lens = replace(self.settings.lens, environment=dict(self.settings.lens.environment, ORB3_EXTRA_LD='/engine/extra'))
        settings = replace(self.settings, lens=lens)
        context = replace(self.context, cores='0-3', settings=settings)
        times = self.paths.debug / 'times.csv'
        times.write_text('t_canonical_s\n1\n1.1\n')
        self.run_stages(context, replace(self.data, times_csv=times))
        for kind, command, options in self.engines.calls:
            if kind in ('map', 'localize'):
                self.assertEqual(command[:5], ['nice', '-n', '10', 'taskset', '-c'])
                self.assertEqual(command[5], '0-3')
                self.assertEqual(command[6:8], ['timeout', '348'])
                self.assertTrue(options['env']['LD_LIBRARY_PATH'].endswith(':/engine/extra'))
            if kind == 'fuse':
                self.assertEqual(options['cores'], '0-3')
                self.assertEqual(command.times, times)
                from umi.config.reconstruction import decode_reconstruction
                actual = decode_reconstruction(json.loads(command.parameters.read_text()))
                expected = context.parameters
                self.assertEqual(actual.fusion.step, expected.fusion.step)
                self.assertEqual(actual.fusion.node_stride, expected.fusion.node_stride)
                self.assertEqual(actual.fusion.split_rotation_deg, expected.fusion.split_rotation_deg)
                self.assertTrue(actual.zupt.enabled)
                self.assertEqual(command.calibration, self.settings.camera_json)


PROJECT = PROJECT_ROOT


TOOLS_PATH = str(Path(os.environ.get('UMI_DEPS', PROJECT / '.deps')) / 'env/bin') + os.pathsep + os.environ.get('PATH', '')


FFMPEG = shutil.which('ffmpeg', path=TOOLS_PATH)


FFPROBE = shutil.which('ffprobe', path=TOOLS_PATH)


class VideoParametersTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def video(self, **values):
        from umi.config.reconstruction import load_reconstruction
        return load_reconstruction(overrides={'video': values}).video

    def test_crop_resize_preserves_camera_rays_for_both_templates(self):
        import cv2
        from umi.config.reconstruction import load_reconstruction

        video = self.video(crop_size_px=1200, crop_offset_x_px=-37, crop_offset_y_px=51, size_px=600, frame_step=4)
        camera = read_basalt(SAMPLE_CAMERA_JSON)
        parameters = load_reconstruction(
            overrides={'video': {'crop_size_px': 1200, 'crop_offset_x_px': -37, 'crop_offset_y_px': 51, 'size_px': 600, 'frame_step': 4}},
        )
        native_pixel = [875., 413.]
        default_parameters = load_reconstruction()
        base_x, base_y, base_size, _ = frame.calibrated_crop_xywh(default_parameters.video)
        x, y, size, _ = frame.calibrated_crop_xywh(video)
        for rear in (False, True):
            base = cv2.FileStorage(
                orb_settings.slam_settings_text(camera, default_parameters, rear=rear),
                cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY,
            )
            generated = cv2.FileStorage(
                orb_settings.slam_settings_text(camera, parameters, rear=rear),
                cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY,
            )
            for pixel, base_offset, offset, focal, centre in zip(
                native_pixel, (base_x, base_y), (x, y), ('fx', 'fy'), ('cx', 'cy')
            ):
                output_pixel = (pixel - offset + .5) * video.size_px / size - .5
                old_pixel = (pixel - base_offset + .5) * 720 / base_size - .5
                expected_ray = (old_pixel - base.getNode('Camera1.' + centre).real()) / base.getNode('Camera1.' + focal).real()
                actual_ray = (output_pixel - generated.getNode('Camera1.' + centre).real()) / generated.getNode('Camera1.' + focal).real()
                self.assertAlmostEqual(actual_ray, expected_ray, places=10)
            self.assertEqual(generated.getNode('Camera.fps').real(), 15)
            self.assertEqual(
                [generated.getNode(f'Camera1.k{k}').real() for k in range(1, 5)],
                [base.getNode(f'Camera1.k{k}').real() for k in range(1, 5)],
            )

    def test_orb_requires_integer_nominal_fps_while_frame_clock_stays_exact(self):
        import cv2
        from umi.config.reconstruction import load_reconstruction

        camera = read_basalt(SAMPLE_CAMERA_JSON)
        for step, expected in ((1, 60), (2, 30), (4, 15), (120, 1)):
            parameters = load_reconstruction(overrides={'video': {'frame_step': step}})
            for rear in (False, True):
                with self.subTest(step=step, rear=rear):
                    settings = cv2.FileStorage(
                        orb_settings.slam_settings_text(camera, parameters, rear=rear),
                        cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY,
                    )
                    node = settings.getNode('Camera.fps')
                    self.assertTrue(node.isInt())
                    self.assertEqual(node.real(), expected)
            self.assertEqual(frame.output_frame_rate(step), Fraction(60000, 1001 * step))

    def test_crop_mask_uses_same_region_and_preserves_source(self):
        import cv2

        source = self.root / 'mask.png'
        mask = np.zeros((1920, 1920), dtype=np.uint8)
        mask[600:, 700:] = 255
        cv2.imwrite(str(source), mask)
        before = source.read_bytes()
        video = self.video(crop_size_px=1000, crop_offset_x_px=20, crop_offset_y_px=-30, size_px=500)
        x, y, size, _ = frame.calibrated_crop_xywh(video)
        target = prepare_mask(source, self.root / 'processed.png', video.size_px, video=video)
        expected = cv2.resize(mask[y:y + size, x:x + size], (500, 500), interpolation=cv2.INTER_NEAREST)
        np.testing.assert_array_equal(cv2.imread(str(target), cv2.IMREAD_GRAYSCALE), expected)
        self.assertEqual(source.read_bytes(), before)

    def test_invalid_combinations_are_rejected_before_processing(self):
        cases = [
            dict(frame_step=0), dict(frame_step=True), dict(crop_size_px=1922),
            dict(crop_size_px=1920, crop_offset_x_px=1), dict(crop_size_px=1200, crop_offset_y_px=-361),
            dict(crop_size_px=600, size_px=720), dict(codec='shell-command'),
            dict(pixel_format='rgb'), dict(resize_filter='unknown'), dict(keep_audio='yes'),
            dict(audio_bitrate_kbps=0),
        ]
        for values in cases:
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.video(**values)

    def test_extracted_timestamps_use_configured_step(self):
        raw = self.root / 'source.insv'
        raw.write_bytes(b'raw')
        times = np.arange(-.05, 1.1, .005)
        imu = dict(
            t_s=times, gyr=np.zeros((len(times), 3)), acc=np.zeros((len(times), 3)), acc_range_g=16, gyro_range_dps=2000
        )
        info = dict(video_streams=[dict(w=3840, h=1920)], average_rate=60000 / 1001)
        for step in (1, 3, 4):
            with self.subTest(step=step), patch.object(extraction, 'video_stream_info', return_value=info), \
                 patch.object(extraction, 'read_imu_and_meta', return_value=imu), \
                 patch.object(extraction, 'presentation_pts', return_value=(list(range(12)), 1001 / 60000)):
                output = self.root / f'frames-{step}'
                manifest = extraction.extract(raw, output, frame_step=step)
                stored = np.loadtxt(output / 'mav0/cam0/data.csv', delimiter=',', comments='#', usecols=0) / 1e9 - 1
                np.testing.assert_allclose(stored, np.arange(0, 12, step) * 1001 / 60000, atol=1e-9)
                self.assertEqual(manifest['frames']['step'], step)
                self.assertTrue(manifest['frames']['regular'])
                self.assertAlmostEqual(manifest['frames']['fps_used'], 60000 / 1001 / step)

    def test_video_changes_invalidate_computation_identity(self):
        from dataclasses import asdict
        from umi.config.reconstruction import load_reconstruction
        from umi.infra.provenance import canonical_hash

        original = load_reconstruction()
        for values in (
            dict(frame_step=4), dict(crop_size_px=1200), dict(codec='libx265'),
            dict(pixel_format='yuv444p'), dict(resize_filter='lanczos'), dict(keep_audio=True),
        ):
            with self.subTest(values=values):
                changed = load_reconstruction(overrides={'video': values})
                self.assertNotEqual(canonical_hash(asdict(changed)), canonical_hash(asdict(original)))

    @unittest.skipUnless(FFMPEG and FFPROBE, 'FFmpeg required')
    def test_real_mp4_frame_rate_dimensions_and_audio_follow_yaml(self):
        import av

        environment = patch.dict(os.environ, PATH=TOOLS_PATH)
        environment.start()
        self.addCleanup(environment.stop)
        raw = self.root / 'source.insv'
        generated = subprocess.run(
            [
                FFMPEG, '-v', 'error', '-f', 'lavfi', '-i', 'color=gray:size=3840x1920:rate=60000/1001',
                '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000', '-frames:v', '12', '-t', '0.2002',
                '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac', '-f', 'mp4', str(raw),
            ],
            capture_output=True, text=True, timeout=40,
        )
        self.assertEqual(generated.returncode, 0, generated.stderr)
        for step, audio in ((1, True), (4, False)):
            video = self.video(
                frame_step=step, crop_size_px=1200, crop_offset_x_px=11, crop_offset_y_px=-9,
                size_px=64, resize_filter='lanczos', keep_audio=audio,
            )
            mav = self.root / f'mav-{step}/cam0'
            mav.mkdir(parents=True)
            count = len(range(0, 12, step))
            (mav / 'data.csv').write_text('#timestamp,filename\n' + '1000000000,frame.png\n' * count)
            target = self.root / f'front-{step}.mp4'
            with redirect_stdout(io.StringIO()):
                make_lens_video.render(str(raw), str(mav.parent), str(target), 'right', video=video)
            with av.open(str(target)) as container:
                stream = container.streams.video[0]
                self.assertEqual((stream.width, stream.height), (64, 64))
                self.assertEqual(stream.average_rate, Fraction(60000, 1001 * step))
                self.assertEqual(bool(container.streams.audio), audio)
                decoded = list(container.decode(video=0))
                self.assertEqual(len(decoded), count)
            manifest = json.loads(target.with_name(target.stem + '_manifest.json').read_text())
            self.assertEqual(manifest['crop_xywh'], list(frame.crop_xywh('right', video)))
            self.assertEqual(manifest['parameters']['keep_audio'], audio)


class RearNumericalTests(unittest.TestCase):
    def test_dual_without_poster_matches_diagnostic_only_baseline(self):
        from umi.core.geometry import resample_pose_series

        inputs, parameters = independent_poster_fixture()
        poses = np.tile(np.eye(4), (len(inputs.video_times_s), 1, 1))
        for k, (position, rotation) in inputs.observations['front'].items():
            poses[k, :3, :3] = rotation
            poses[k, :3, 3] = position * 2.3
        shifted = inputs.video_times_s[:-1] + .013
        rear_poses = resample_pose_series(inputs.video_times_s, poses, shifted) @ imu_from_camera(inputs.poster.measured)
        inputs = replace(
            inputs,
            observations=dict(inputs.observations, rear={k: (pose[:3, 3] / 1.7, pose[:3, :3]) for k, pose in enumerate(rear_poses)}),
        )
        result = fusion_solver.solve(replace(inputs, rear_camera=inputs.poster.measured), parameters, use_rear=True, log=lambda *a, **k: None)
        standalone = fusion_solver.solve(replace(inputs, rear_camera=inputs.poster.measured, poster=None), parameters, use_rear=True, log=lambda *a, **k: None)
        np.testing.assert_array_equal(standalone.T_world_imu, result.T_world_imu)
        self.assertGreater(standalone.evidence['obs']['rear'], 0)
        self.assertNotIn('environment_poster', standalone.evidence)

        dual = fusion_solver.solve(replace(inputs, rear_camera=inputs.poster.measured, poster=None), parameters, use_rear=True, log=lambda *a, **k: None)
        self.assertGreater(dual.evidence['obs']['rear'], 0)
        self.assertNotIn('environment_poster', dual.evidence)

    def test_conflicting_poster_and_rear_measurements_are_rejected(self):

        inputs, parameters = independent_poster_fixture()
        with self.assertRaisesRegex(ValueError, 'rear 标定不一致'):
            fusion_solver.solve(replace(inputs, rear_camera=dict(inputs.poster.measured, cam_time_offset_ns=0)), parameters)


class RearFallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forward = factory_kb4.fit_forward(
            factory.lens_model(native_mei()['lenses'][0], 1920), config.load('calibration').values.factory
        )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / 'VID.insv'
        self.video.write_bytes(b'raw')
        self.output = self.root / 'out'
        camera_copy = self.root / 'camera/calibration.json'
        camera_copy.parent.mkdir(parents=True)
        shutil.copy2(SAMPLE_CAMERA_JSON, camera_copy)
        measured = read_basalt(camera_copy)
        self.selected = SelectedCalibration(
            CalibrationAssets(camera_copy, None, trajectory_calibration.DEFAULT_FRONT_MASK),
            camera_copy.parent,
            'sample',
            'camera',
            'registry',
            'measured',
            'active',
            measured['cam_time_offset_ns'],
        )
        self.native = native_mei()
        self.native['lenses'][0].update(yaw=.581, pitch=.714, roll=90.712, tx=.002, ty=-.001, tz=.003)
        self.native['lenses'][1].update(yaw=-.518, pitch=.410, roll=90.417, tx=-.001542, ty=-.00001, tz=-.026248)
        for override in (
            patch.object(factory, 'read_factory', return_value=self.native),
            patch.object(factory_kb4, 'fit_forward', return_value=self.forward),
        ):
            override.start()
            self.addCleanup(override.stop)

    def derive(self):
        return rear_fallback.derive(
            self.video, front_path=self.selected.assets.camera_json, serial='camera', front_source='measured'
        )

    def test_geometry_matches_specialist_and_composes_front_b_and_clock(self):
        body_from_lens = []
        for lens in self.native['lenses']:
            rotation = gtsam.Rot3.Ypr(*np.deg2rad([lens['yaw'], lens['pitch'], lens['roll']]))
            translation = -rotation.rotate(np.array([lens['tx'], lens['ty'], lens['tz']]))
            if lens['index'] == 0:
                rotation = gtsam.Rot3.Rz(np.pi).compose(rotation)
            body_from_lens.append(gtsam.Pose3(rotation, translation))
        expected_relative = body_from_lens[1].inverse().compose(body_from_lens[0]).matrix()
        np.testing.assert_allclose(factory.working_from_environment(self.native), expected_relative, atol=1e-14)
        front = calibration_assets.read_basalt(self.selected.assets.camera_json)
        derived = self.derive()
        np.testing.assert_allclose(imu_from_camera(derived.measurement), imu_from_camera(front) @ expected_relative, atol=1e-14)
        self.assertEqual(derived.measurement['cam_time_offset_ns'], front['cam_time_offset_ns'])
        self.assertNotEqual(derived.measurement['fx'], front['fx'])
        self.assertEqual(derived.measurement['provenance']['actual_error'], 'not_measured')
        self.assertEqual(json.loads(derived.serialized)['validation']['verdict'], 'NOT_EVALUATED')

    def test_source_identity_and_front_changes_affect_fallback_hash(self):
        first = self.derive()
        document = json.loads(self.selected.assets.camera_json.read_text())
        document['value0']['cam_time_offset_ns'] += 1000000
        write_json(self.selected.assets.camera_json, document)
        self.assertNotEqual(first.sha256, self.derive().sha256)
        self.native['serial'] = 'another-camera'
        with self.assertRaisesRegex(ValueError, '序列号'):
            self.derive()
        with self.assertRaisesRegex(ValueError, '样例'):
            rear_fallback.derive(self.video, front_path=self.selected.assets.camera_json, serial='camera', front_source='sample')

    def test_shared_scene_and_dual_share_fallback_and_frozen_asset_identity(self):
        front = calibration_assets.read_basalt(self.selected.assets.camera_json)
        record = dict(
            serial='camera',
            status='active',
            json=str(self.selected.assets.camera_json),
            dir=str(self.selected.directory),
            source='registry',
            cam_time_offset_ns=front['cam_time_offset_ns'],
            measurement=front,
            intrinsics_source='measured',
        )
        scene = TaskConfig(
            self.root / 'collection.yaml',
            'fallback',
            'shared_front',
            'left',
            {'left': self.video},
            {},
            load_reconstruction(None),
            {'camera': dict(calibration='front-version')},
            tag_layout=poster_layout.DEFAULT_LAYOUT,
        )
        with patch.object(registry, 'read_insv_serial', return_value='camera'), \
             patch.object(registry, 'get', return_value=record), \
             patch('umi.perception.orb.install.require_forward_kb4') as capability:
            shared = camera_assets.select_camera(self.video, scene)
            capability.assert_not_called()
            dual = camera_assets.select_camera(self.video, replace(scene, mode='dual'))
            capability.assert_called_once()
            self.assertEqual(shared.asset_hashes['rear'], dual.asset_hashes['rear'])
            frozen = camera_selection.snapshot_cameras({'left': shared}, self.output)['left']
            self.assertIsNone(frozen.factory_rear)
            self.assertEqual(shared.asset_hashes, frozen.asset_hashes)
            self.assertEqual(json.loads(frozen.files['rear'].read_text())['kind'], rear_fallback.KIND)
            broken = self.root / 'broken.json'
            write_json(broken, {})
            with self.assertRaisesRegex(ValueError, 'camera_serial'):
                camera_assets.select_camera(self.video, replace(scene, rear_calibrations={'camera': broken}))


class RearCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = self.enterContext(SceneWorkflowWorkspace())
        self.video = self.fixture.recording_paths['left']
        self.front = self.fixture.cameras[self.video]
        seg_files = {}
        for stage in 'ABCD':
            seg_path = self.fixture.root / f'rear_seg_{stage}.insv'
            seg_path.write_bytes(f'rear-segment-{stage}'.encode())
            seg_files[stage] = seg_path
            self.fixture.prepared_recordings[seg_path] = self.fixture.prepared_recordings[self.video]
        recordings = SegmentPaths(seg_files['A'], seg_files['B'], seg_files['C'], seg_files['D'])
        self.inputs = CalibrationInputs(recordings, self.front.serial, dict(tagCols=6, tagRows=6, tagSize=.024, tagSpacing=.3))
        self.poses = scene_motion()[1]

    def solve_b(self, dataset, grid, a, parameters, context, *, prepared_bag=None, **_):
        write_json(context.paths.calibration, json.loads(self.front.files['front'].read_text()))
        return CameraImuResult(context.paths.calibration, self.front.measurements['front'], self.metrics())

    @staticmethod
    def metrics():
        return dict(corners_per_frame=1000., mean_reprojection_px=.1, rms_reprojection_px=.12)

    @staticmethod
    def coverage():
        return dict(reach_radius_percentile=1., coverage_percentile=99.0, coverage_reach_threshold=0.5, frames_reaching_by_direction=dict(right=50, left=50, down=50, up=50),
                    board_pose_fraction=1., board_distance_m=[.2, .5])

    def prepare(self, video, camera, *args, **kwargs):
        self.assertEqual(set(camera.measurements), {'rear'})
        self.assertAlmostEqual(args[0].orb.initial_tag.size_m, self.inputs.grid['tagSize'])
        rec = self.fixture.prepared_recordings[video]
        return replace(rec, camera=camera, lens_videos=(LensVideo('rear', rec.lens_videos[0].path, rec.lens_videos[0].settings, None),))

    def run_rear(self, scale, *, tag_size_mm=24., install=False):
        self.inputs = replace(self.inputs, grid=dict(self.inputs.grid, tagSize=tag_size_mm/1000.))
        output = self.fixture.root / 'rear_output'
        def dataset(video, target, **kwargs):
            target.mkdir(parents=True)
        a = IntrinsicsResult(self.front.files['front'], [350., 350., 720., 720., 0., 0., 0., 0.], self.metrics(), self.coverage())
        reference = dict(video_time_s=self.fixture.prepared_recordings[self.video].video_times_s, idx=np.arange(len(self.poses)), p=scale*self.poses[:, :3, 3], n_frames=len(self.poses), reproj_deg_med=[])
        with patch.object(calibration_workflow.inputs, 'prepare_inputs', return_value=self.inputs) as prepare_inputs, \
             patch.object(calibration_workflow.runtime, 'prepare', return_value=True), \
             patch.object(calibration_recordings, 'build', side_effect=dataset) as build, \
             patch.object(calibration_recordings, 'imu_stats', return_value=dict(gyro_norm_p95_rad_s=1.)), \
             patch.object(basalt, 'estimate_intrinsics', return_value=a), \
             patch.object(basalt, 'prepare_bag', return_value=(output/'run/work/camera_imu.bag', dict(elapsed_s=0.))), \
             patch.object(basalt, 'estimate_camera_imu', side_effect=self.solve_b), \
             patch.object(gravity, 'validate_gravity', return_value=GravityResult('REPORT_ONLY', 6, 6, .01)), \
             patch.object(calibration_trajectory, 'prepare_recording', side_effect=self.prepare), \
             patch.object(board_detection, 'detect_cached', return_value={}), \
             patch.object(calibration_workflow, '_coverage', return_value=self.coverage()), \
             patch.object(board_pnp, 'board_reference', return_value=reference):
            arguments = ['run', str(self.fixture.source/'rear'), '--out', str(output), '--tag-size-mm', str(tag_size_mm)]
            code = calib_cli.main(arguments + (['--install'] if install else []))
            doc = result_io.load_result(output)
            result = dict(status=Decision(doc['evaluation']['decision']).label, exit_code=code)
        prepare_inputs.assert_called_once()
        self.assertEqual(build.call_count, 4)
        self.assertTrue(all(call.kwargs['lens'] == 'rear' for call in build.call_args_list))
        self.assertEqual([call.kwargs['with_images'] for call in build.call_args_list], [True, True, True, False])
        return result, output

    def test_publishes_matching_rear_measurement_only_after_independent_C_pass(self):
        result, output = self.run_rear(1.)
        self.assertTrue(result['status'].startswith('PASS'))
        measured = json.loads((output / 'rear_calibration.json').read_text())
        self.assertEqual(measured['camera_serial'], self.front.serial)
        self.assertEqual(measured['lens'], 'rear')
        self.assertLess(measured['validation']['C']['ate_se3_rmse_mm'], 2.)
        self.assertTrue((output / 'report.txt').is_file())
        self.assertNotIn('样例标定', (output / 'report.txt').read_text())

    def test_rear_C_isolates_global_scene_poster_switches(self):
        from umi.config import reconstruction

        enabled = reconstruction.load_reconstruction().with_overrides({
            'scene_map.poster.tag_fusion_enabled': True,
            'scene_map.poster.tag_mapping_enabled': True,
            'scene_map.poster.tag_mapping_scale_enabled': True,
        })
        with patch.object(reconstruction, 'load_reconstruction', return_value=enabled):
            result, _ = self.run_rear(1.)
        self.assertTrue(result['status'].startswith('PASS'))

    def test_C_scale_error_prevents_rear_measurement_publication(self):
        result, output = self.run_rear(1.5)
        self.assertEqual(result['status'], 'FAIL')
        self.assertFalse((output / 'rear_calibration.json').exists())
        self.assertTrue((output / 'run/work').exists())
        self.assertEqual(result_io.load_result(output)['evaluation']['decision'], 'rejected')

    def test_rear_validation_passes_measured_a3_size_to_scene_preparation(self):
        result, output = self.run_rear(1., tag_size_mm=35.7)
        self.assertTrue(result['status'].startswith('PASS'))
        snapshot = result_io.load_result(output)['computation']['trajectory_validation']
        self.assertAlmostEqual(snapshot['values']['orb']['initial_tag']['size_m'], .0357)

    def test_rear_auto_install_uses_rear_measurement_after_acceptance(self):
        with patch.object(calibration_workflow.devices, 'install', return_value=0) as install, \
             patch.object(calibration_workflow.devices, 'install_bundle') as install_front:
            result, output = self.run_rear(1., install=True)
        self.assertEqual(result['exit_code'], 0)
        install.assert_called_once_with(output, camera_serial=self.front.serial)
        install_front.assert_not_called()

    def test_failed_rear_validation_does_not_install(self):
        with patch.object(calibration_workflow.devices, 'install') as install:
            result, _ = self.run_rear(1.5, install=True)
        self.assertEqual(result['exit_code'], 1)
        install.assert_not_called()


class RearPixelsTests(unittest.TestCase):
    def test_front_and_rear_calibration_decode_the_correct_half(self):
        executable = PROJECT_ROOT / '.deps/env/bin/ffmpeg'
        if not executable.is_file():
            self.skipTest('project FFmpeg is not installed')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / 'packed.insv'
            subprocess.run([str(executable), '-nostdin', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi',
                '-i', 'color=black:size=3840x1920:rate=60000/1001,drawbox=x=1920:y=0:w=1920:h=1920:color=white:t=fill',
                '-frames:v', '2', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-f', 'mp4', str(video)], check=True)
            def extract(source, out, **kwargs):
                path = out / 'mav0/cam0'
                path.mkdir(parents=True)
                (path / 'data.csv').write_text('#timestamp,filename\n1000000000,1000000000.png\n')
                imu = out / 'mav0/imu0'
                imu.mkdir()
                (imu / 'data.csv').write_text('#t,wx,wy,wz,ax,ay,az\n1000000000,0,0,0,0,0,9.81\n')
                (out / 'extract_manifest.json').write_text('{}')
            with patch.object(calibration_recordings.extraction, 'extract', side_effect=extract):
                calibration_recordings.build(video, root / 'front', lens='front')
                calibration_recordings.build(video, root / 'rear', lens='rear')
            front = cv2.imread(str(root / 'front/mav0/cam0/data/1000000000.png'), cv2.IMREAD_GRAYSCALE)
            rear = cv2.imread(str(root / 'rear/mav0/cam0/data/1000000000.png'), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(front.shape, (1920, 1920))
            self.assertGreater(float(front.mean()), 220.)
            self.assertLess(float(rear.mean()), 30.)


class SceneFallbackAdapterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.engines = FakeEngines(self.root)
        self.paths = RecordingPaths(self.root / 'prepared')
        self.engines.write_dataset(self.paths.dataset)
        (self.paths.dataset / 'extract_manifest.json').write_text(json.dumps(dict(source=dict(name='right.insv'))))
        self.video = self.root / 'prepared-front.mp4'
        self.video.write_bytes(b'prepared video')
        self.camera = self.root / 'frozen-front.json'
        self.camera.write_bytes(SAMPLE_CAMERA_JSON.read_bytes())
        from umi.config.reconstruction import load_reconstruction

        configuration = load_reconstruction()
        self.episode = SimpleNamespace(expected_arms=('right',), recordings={'right': self.root / 'right.insv'},
                                       scene=SimpleNamespace(parameters=configuration, tag_layout=None,
                                                             environment_tag_detection=False))
        times = np.loadtxt(self.paths.dataset / 'mav0/cam0/data.csv', delimiter=',', usecols=0) / 1e9 - 1
        self.recording = PreparedRecording(
            SimpleNamespace(files={'front': self.camera, 'mask': selection.DEFAULT_FRONT_MASK},
                            measurements={'rear': {'intrinsics_source': 'measured'}}, factory_rear=None),
            self.paths, LensSettings(self.engines.environment, self.root / 'scene-settings.yaml',
                                     selection.DEFAULT_FRONT_MASK, self.root / 'scene-settings.yaml'),
            configuration, len(times),
            (LensVideo('front', self.video, self.root / 'scene-settings.yaml', None),), times, np.empty((0, 7)),
            RecordingData(dict(source=dict(name='right.insv')), self.paths.dataset / 'mav0/imu0/data.csv'))
        for mocked in (patch.dict(os.environ, self.engines.environment),
                       *self.engines.patches(),
                       patch.object(runtime.console, 'write')):
            mocked.start()
            self.addCleanup(mocked.stop)

    def run_fallback(self):
        scene = self.episode.scene
        options = scene.parameters
        request = scene_reconstruction.SceneMapInput('take', 'scene', 'batch', self.episode.expected_arms, {'right': self.recording},
            self.episode.recordings, {}, {}, scene.tag_layout if scene.environment_tag_detection else None,
            options.scene_map, options,
            self.root, self.root / 'cache', runtime.console)
        return scene_reconstruction.reconstruct_local_fallback(request, 'right', self.recording, self.root / 'independent')

    def test_reuses_video_frozen_calibration_and_full_original_clock(self):
        from umi.config.reconstruction import decode_reconstruction

        result = self.run_fallback()
        self.assertEqual([kind for kind, *_ in self.engines.calls], ['map', 'localize', 'merge', 'fuse'])
        self.assertEqual(len(result.T_reference_imu), len(self.recording.video_times_s))
        np.testing.assert_allclose(result.T_reference_imu[:, 0, 3], np.arange(self.engines.frames) * .01)
        self.assertTrue(result.tracked.all())
        self.assertEqual(result.evidence['mode'], 'independent')
        for kind, command, _ in self.engines.calls:
            if kind in ('map', 'localize'):
                actual_video = Path(command[command.index('--input_video') + 1])
                self.assertTrue(actual_video.samefile(self.video))
                self.assertFalse(actual_video.is_symlink())
            if kind == 'fuse':
                self.assertEqual(command.calibration, self.camera)
                times = np.loadtxt(command.times, skiprows=1)
                np.testing.assert_allclose(times - 1, self.recording.video_times_s, rtol=0, atol=1e-9)
                self.assertFalse(command.use_rear)
                self.assertFalse(command.correct_poster_clock)
                self.assertFalse(command.refine_initialization)
                decoded = decode_reconstruction(json.loads(command.parameters.read_text()))
                self.assertFalse(decoded.poster.rear_rotation_refinement.enabled)
                shared = self.episode.scene.parameters.fusion
                for field in ('node_stride', 'acc_noise', 'gyro_noise', 'gravity_tolerance_m_s2'):
                    self.assertEqual(getattr(decoded.fusion, field), getattr(shared, field))
        directory = self.root / 'independent'
        provenance.validate_assets(directory, provenance.artifact_hashes(directory, ('debug',)))

    def test_independent_quality_failure_is_not_published_as_success(self):
        self.engines.scale_changes = {1: 3.27, 2: 3.27, 3: 3.27}
        with self.assertRaisesRegex(ValueError, '独立模式也失败.*尺度'):
            self.run_fallback()
        record = json.loads((self.root / 'independent/attempts.json').read_text())
        self.assertIsNone(record['chosen'])
        self.assertTrue(all(not attempt['usable'] for attempt in record['attempts']))

    def test_truncated_trajectory_cannot_silently_drop_tail_frames(self):
        def fuse(request, **options):
            output = self.engines.fuse(request, **options)
            tum = request.output / 'traj_tum.txt'
            tum.write_text(''.join(tum.read_text().splitlines(keepends=True)[:-1]))
            return replace(output, tum=output.tum[:-1])

        with patch.object(fusion_runner, 'execute', side_effect=fuse):
            with self.assertRaisesRegex(ValueError, '未完整覆盖原录像时间轴'):
                self.run_fallback()

    def test_bimanual_episode_cannot_use_adapter_with_only_one_recording(self):
        self.episode.expected_arms = ('left', 'right')
        with self.assertRaisesRegex(ValueError, '只支持完整单手任务'):
            self.run_fallback()
        self.assertEqual(self.engines.calls, [])


