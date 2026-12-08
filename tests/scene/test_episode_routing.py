"""海报检测、场景约束和独立海报重建。"""

from __future__ import annotations

from umi.infra.paths import PROJECT_ROOT
from tests.fakes.registry import FIXTURES_DIR, v2_calibration_bundle
from tests.fakes.poster_vio import observation, selected_tag_frames, solve_joint_poster_imu
from tests.fakes.scene_workspace import (
    PosterIndependentWorkspace, PosterVioWorkspace, ProcessingWorkspace,
    RegistryVersionWorkspace, SceneFallbackWorkspace, SceneWorkflowWorkspace,
    bright_markers, independent_poster_fixture, make_poster_inputs,
    poster_fusion_fixture, poster_layout_fixture, poster_pose,
    poster_recording, scene_motion,
)
from tests.fakes.calibration_workspace import calibration_simulation, factory_bundle, native_mei, sample_trajectory
import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import av
import cv2
import gtsam
import numpy as np
from scipy.spatial.transform import Rotation
from umi.config.collection_schema import EdgeTrimPolicy
from umi.core.geometry import resample_pose_series
from umi.infra import provenance
from umi.infra.files import read_yaml, write_yaml
from umi.perception.poster import detection as poster_detection
from umi.perception.poster import geometry as poster_pose
from umi.perception.poster import layout as poster_layout
from umi.perception.poster.layout import DEFAULT_LAYOUT, load
from umi.perception.poster.quality import corner_sigma_px, whitened_corner_errors_px, whitened_tag_rms_px
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.backends.poster_independent import task as independent_reconstruction
from umi.reconstruction.backends.poster_independent import task as poster_independent
from umi.reconstruction.backends.poster_vio import task as poster_vio
from umi.reconstruction.backends.poster_vio.initialize import PosterInitializationQualityError
from umi.reconstruction.backends.scene_map import task as scene_reconstruction
from umi.reconstruction.estimation import poster_factors
from umi.reconstruction.estimation.fixed_map import fusion, poster
from umi.reconstruction.estimation.fixed_map.fusion import SceneFusionQualityError
from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations
from umi.reconstruction.estimation.fusion import poster as fusion_poster
from umi.reconstruction.estimation.fusion import solver as fusion_solver
from umi.reconstruction.estimation.fusion.models import FusionInputs
from umi.reconstruction.backend_result import BackendResult
from umi.reconstruction.backend_result import FusedTrajectory
from umi.scene.episode.inputs import detections as measurements
from umi.scene.episode import backend_inputs, routing
from umi.scene import schedule as workflow
from umi.scene.collection import batch as batches
from umi.scene.collection import task as episode_inputs
from umi.config.reconstruction import load_reconstruction
from umi.scene.collection.resolve import SceneOverrides
from umi.scene.errors import MapCompatibilityError, MapUnavailableError
from umi.scene.maps import binding as map_lifecycle_binding
from umi.scene.maps import binding as map_repository_binding
from umi.scene.maps import versions as map_repository
from umi.scene.maps.binding import MapSelection
from umi.store.coordinates import OutputCoordinates
from umi.scene.episode.inputs.prepare import EpisodeInputs
from umi.store.task_results import read_arm_summary
from umi.store.task_results import result_paths
from umi.store.task_results import scene_reference
import csv
import io
import os
import struct
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from threading import Event
from unittest.mock import MagicMock, patch
from tests.fakes.collection_defaults import defaults_document, patched_defaults
from tests.fakes.registry import v2_calibration_bundle, write_batch, write_task
from tests.fakes.trajectory import FakeEngines
from tests.fakes.registry import SAMPLE_CAMERA_JSON
from umi.apps import calib as calib_cli
from umi.apps import scene as cli
from umi.viewer.recordings import RecordingCatalog
from umi.calibration import devices as inventory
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
from umi.config import audio_sync as sync_config
from umi.core.geometry import imu_from_camera
from umi.devices import calibration_assets
from umi.devices import registry
from umi.devices import camera_selection as selection
from umi.infra import provenance as artifact_identity
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.infra.terminal import Console
from umi.perception.audio import kiwi as landmark_audio
from umi.perception.audio.specialist import AUDIO_SYNC_RECIPES, AudioSyncError, AudioSyncEstimate, estimate_offset
from umi.perception.orb.slam import MapAtlas, OrbEngine
from umi.perception.video.lens import LensSettings, LensVideo
from umi.perception.video.recording import RecordingData, RecordingPaths
from umi.reconstruction import orb_mapping as slam
from umi.reconstruction.estimation.fixed_map import fusion, geometry
from umi.reconstruction.estimation.inertial import integrate_samples
from umi.reconstruction.local_orb import fusion_runner
from umi.reconstruction.local_orb import attempts as runtime
from umi.scene.collection import batch as batch_inputs
from umi.scene.collection import resolve as scene_inputs
from umi.scene.collection import kit
from umi.scene.collection import kit as kit_inputs
from umi.scene.collection import recordings as raw_recordings
from umi.devices.x3 import insv_reader
from umi.scene.episode.inputs import sync as synchronization
from umi.scene.episode.inputs import preflight as recording_checks
from umi.scene.episode.inputs.prepare import select_camera
from umi.scene.episode.inputs.sync import estimate_audio_sync
from umi.scene.episode.inputs.sync import load_ready_audio_sync
from umi.scene.maps import build as map_build
from umi.scene.collection.batch import episode_paths
from umi.scene.collection.task import read_episode as read_task_episode
from umi.store import layout
from umi.core.arms import ARMS
from umi.devices.camera_selection import CalibratedCamera
from umi.reconstruction.prepare_recording import PreparedRecording
from umi.store.task_results import (
    pose_rows,
    read_arm_settings,
    read_arm_summary,
    result_paths,
    validate_result,
)
import math
import time
from contextlib import redirect_stdout
from threading import Barrier, Event
from tests.fakes.registry import read_task_configuration, write_batch, write_kit, write_task_configuration
from umi.viewer.recordings import capture_status
from umi.infra.cache import mark_used
from umi.perception.audio.specialist import AudioSyncEstimate
from umi.reconstruction.backends.scene_map import task as episode_execution
from umi.reconstruction.estimation.fixed_map import poster
from umi.scene.maps import epochs as map_epoch_selection
from umi.store import retention as cleanup, runs as episodes
from umi.scene.episode import run as trajectory_writers
from umi.scene import schedule as processing
from umi.scene.collection import batch as processing_batch
from umi.scene.collection import ingest
from umi.scene.collection.resolve import read_synchronization
from umi.scene.episode.inputs import preflight
from umi.scene.episode.inputs import prepare as recordings
from umi.scene.maps import epochs as processing_epochs
from umi.scene.collection.batch import episode_paths as discover_episode_paths
from umi.store import layout as processing_layout
from umi.store.task_results import pose_rows


class AutomaticBackendChainTests(unittest.TestCase):
    def test_bimanual_output_failure_does_not_mark_candidate_succeeded(self):
        from umi.scene.episode import run as task_execution

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            attempt = run / 'reconstruction_attempts' / 'poster_vio'
            attempt.mkdir(parents=True)
            episode = SimpleNamespace(scene=SimpleNamespace(reconstruction_mode='auto'))
            task = EpisodeInputs(episode, {}, {}, attempt, None, None, None)
            coordinates = OutputCoordinates.from_record({'scope': 'shared_scene'})
            result = BackendResult({}, {}, coordinates)
            candidate = routing.SelectedCandidate(
                'poster_vio', routing.CandidateInputs(task, MapSelection.without_map()), result, trim=None,
            )
            with patch.object(task_execution.output, 'write_bimanual_trajectory', side_effect=OSError('write failed')):
                with self.assertRaisesRegex(OSError, 'write failed'):
                    task_execution.materialize_candidate(candidate, run)

            attempts = json.loads((attempt.parent / 'attempts.json').read_text())
            self.assertIsNone(attempts['selected_backend'])
            self.assertEqual(attempts['attempts'][0]['status'], 'failed')
            self.assertTrue(attempt.is_dir())

    def test_auto_generated_poster_vio_preparation_quality_can_fall_through(self):
        episode = SimpleNamespace(
            scene=SimpleNamespace(environment_tag_detection=True,
                                  parameters=load_reconstruction().with_overrides({
                                      'scene_map.poster.tag_fusion_enabled': True}),
                                  reconstruction_mode='auto'))
        inputs = SimpleNamespace(episode=episode)
        with patch.object(poster_vio, 'prepare_task_inputs', side_effect=PosterInitializationQualityError('too few tags')):
            with self.assertRaises(PosterVioQualityError):
                poster_vio.execute_task(inputs)

    def test_poster_vio_bad_input_remains_fatal_in_auto_and_explicit_modes(self):
        issue = ValueError('bad frozen input')
        for mode in ('auto', 'poster_vio'):
            episode = SimpleNamespace(scene=SimpleNamespace(environment_tag_detection=True,
                parameters=load_reconstruction().with_overrides({'scene_map.poster.tag_fusion_enabled': True}),
                reconstruction_mode=mode))
            with self.subTest(mode=mode), patch.object(poster_vio, 'prepare_task_inputs', side_effect=issue):
                with self.assertRaises(ValueError) as caught:
                    poster_vio.execute_task(SimpleNamespace(episode=episode))
                self.assertIs(caught.exception, issue)

    def test_map_quality_then_poster_vio_quality_then_independent(self):
        from umi.scene.episode import routing as estimation
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            calls = []
            console = SimpleNamespace(messages=[], write=lambda message, **_: console.messages.append(message))
            policy = SimpleNamespace(reconstruction_mode='auto', edge_trim=EdgeTrimPolicy(enabled=False, minimum_missing_duration_s=1.),
                                     auto_order=('scene_map', 'poster_vio', 'poster_independent'))
            inputs = EpisodeInputs(SimpleNamespace(root=root, scene=policy), {}, {}, root, None, None, console)
            expected = BackendResult({}, {}, OutputCoordinates.from_record({'scope': 'shared_scene'}))

            def scene(inputs, selection):
                calls.append('scene_map')
                raise SceneFusionQualityError('map coverage too low')

            def vio(inputs, selection):
                calls.append('poster_vio')
                raise PosterVioQualityError('poster support too low')

            def independent(inputs, selection):
                calls.append(('poster_independent', selection.failure))
                return expected

            with patch.dict(estimation.ESTIMATORS, dict(scene_map=scene, poster_vio=vio,
                                                        poster_independent=independent)):
                result = estimation.execute(inputs, MapSelection.available(root / 'map', {'version': 'v'}))
            self.assertIs(result.result, expected)
            estimation.record_materialization(result)
            self.assertEqual([item if isinstance(item, str) else item[0] for item in calls],
                             ['scene_map', 'poster_vio', 'poster_independent'])
            failure = calls[-1][1]
            self.assertEqual(failure['category'], 'scene_quality')
            self.assertEqual([item['backend'] for item in failure['attempts']],
                             ['scene_map', 'poster_vio'])
            attempts = json.loads((root / 'reconstruction_attempts/attempts.json').read_text())
            self.assertEqual(attempts['selected_backend'], 'poster_independent')
            self.assertEqual([item['status'] for item in attempts['attempts']],
                             ['failed', 'failed', 'succeeded'])
            self.assertIn('自动后端路由', console.messages[0])
            self.assertIn('后端切换：scene_map → poster_vio', console.messages[2])
            self.assertIn('后端选定：poster_independent', console.messages[-1])

    def test_last_candidate_retains_its_quality_error(self):
        from umi.scene.episode import routing as estimation
        scene = SimpleNamespace(reconstruction_mode='auto', edge_trim=EdgeTrimPolicy(enabled=False, minimum_missing_duration_s=1.),
                                auto_order=('poster_vio',))
        with tempfile.TemporaryDirectory() as root:
            inputs = EpisodeInputs(SimpleNamespace(scene=scene), {}, {}, Path(root), None, None, None)
            error = PosterVioQualityError('poster support too low')

            def reject(*args):
                raise error

            with patch.dict(estimation.ESTIMATORS, poster_vio=reject), self.assertRaises(PosterVioQualityError) as caught:
                estimation.execute(inputs, MapSelection.without_map())
            self.assertIs(caught.exception, error)


ESTIMATE = AudioSyncEstimate(other_started_later_s=.25, peak_ratio=2., peak_value=3.,
                             sample_rate_hz=16000, max_offset_s=30.)


KIWI_ESTIMATE = replace(
    ESTIMATE, other_started_later_s=-.5, peak_ratio=None, sample_rate_hz=48000,
    method=AUDIO_SYNC_RECIPES['kiwi'],
    diagnostics=dict(landmark_votes=80, landmark_runner_up_votes=8, landmark_support_span_s=4.0))


class SceneSyncTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.batch = self.root / 'shelf' / 'batch_001'
        self.task = self.batch / 'take_001'
        self.recordings = {}
        for arm in ('left', 'right'):
            path = self.task / arm / f'{arm}.insv'
            path.parent.mkdir(parents=True)
            path.write_text(arm)
            self.recordings[arm] = path
        self.collection = dict(
            schema_version=2,
            processing=dict(sync=dict(mode='audio_auto'), backend=dict(mode='scene_map')),
            capture=dict(kit='rig', arms=['left', 'right']),
        )
        write_yaml(self.batch / 'collection.yaml', self.collection)
        self.enterContext(patch.object(kit, 'KITS', self.root / 'kits'))
        write_yaml(kit.KITS / 'rig/kit.yaml', dict(arms={arm: dict(serial=arm) for arm in self.recordings}))
        self.enterContext(patch.object(registry, 'read_insv_serial', side_effect=lambda path: path.read_text()))
        self.enterContext(patch.object(insv_reader, 'video_duration_s', return_value=4.))
        self.estimate = self.enterContext(patch.object(synchronization, 'estimate_offset_from_files',
                                                      return_value=ESTIMATE))
        self.pcm = {path: np.zeros(4) for path in self.recordings.values()}
        self.decode = self.enterContext(patch.object(
            landmark_audio, '_read_recording', side_effect=lambda path, _: (self.pcm[path], (1920, 1080, '30.00'))))
        self.enterContext(patch.object(landmark_audio, '_validate_pair_mode'))

    def resolve(self, algorithm='specialist', *, dry_run=False):
        output = layout.metadata(self.task, 'sync.json')
        return synchronization.resolve_audio_sync(self.recordings, output, algorithm=algorithm, dry_run=dry_run)

    def test_estimate_is_recorded_once_and_then_reused(self):
        sync, reused = self.resolve()
        self.assertFalse(reused)
        self.assertEqual(sync['offsets_s'], dict(left=0., right=-.25))
        self.assertTrue(layout.metadata(self.task, 'sync.json').is_file())
        self.estimate.assert_called_once_with(self.recordings['left'], self.recordings['right'],
                                             parameters=sync_config.load('specialist'))
        self.assertTrue(self.resolve()[1])
        self.estimate.assert_called_once()

    def test_read_only_preview_does_not_write_a_record(self):
        sync, reused = self.resolve(dry_run=True)
        self.assertEqual((reused, sync['offsets_s']), (False, dict(left=0., right=-.25)))
        self.assertFalse(layout.metadata(self.task, 'sync.json').exists())

    def test_switching_algorithms_recomputes_and_dry_run_keeps_the_record(self):
        self.resolve('specialist')
        output = layout.metadata(self.task, 'sync.json')
        previous_bytes = output.read_bytes()
        with patch.object(landmark_audio, '_estimate_pcm',
                          return_value=KIWI_ESTIMATE) as kiwi:
            preview, reused = self.resolve('kiwi', dry_run=True)
            self.assertFalse(reused)
            self.assertEqual(preview['offsets_s'], dict(left=0., right=.5))
            self.assertEqual(output.read_bytes(), previous_bytes)
            self.assertIsNone(preview['peak_ratio'])
            self.assertEqual(preview['diagnostics']['landmark_votes'], 80)
            self.assertFalse(self.resolve('kiwi')[1])
            record = json.loads(output.read_text())
            self.assertEqual(record['inputs']['recipe'], AUDIO_SYNC_RECIPES['kiwi'])
            self.assertEqual(record['video_offset_status'], 'kiwi_same_model_mode_av_delay_cancels')
            self.assertTrue(self.resolve('kiwi')[1])
            self.assertEqual(kiwi.call_count, 2)
        self.estimate.assert_called_once()

    def test_previous_kiwi_recipe_is_recomputed_even_after_failure(self):
        output = layout.metadata(self.task, 'sync.json')
        previous = dict(kind='umi_audio_sync', status='failed', inputs=dict(
            recipe='kiwi_audio_landmarks_gcc_phat_v1'))
        output.parent.mkdir(parents=True)
        output.write_text(json.dumps(previous))
        with patch.object(landmark_audio, '_estimate_pcm',
                          return_value=KIWI_ESTIMATE) as kiwi:
            self.assertFalse(self.resolve('kiwi')[1])
        self.assertEqual(json.loads(output.read_text())['inputs']['recipe'], AUDIO_SYNC_RECIPES['kiwi'])
        kiwi.assert_called_once()

    def test_legacy_failed_kiwi_sync_can_use_verified_specialist_and_reuse_the_record(self):
        output = layout.metadata(self.task, 'sync.json')
        output.parent.mkdir(parents=True)
        original = synchronization._identity(self.recordings, 'kiwi', sync_config.load('kiwi'))
        output.write_text(json.dumps(dict(kind='umi_audio_sync', status='failed', inputs=original)))
        verified = replace(ESTIMATE, method=sync_config.KIWI_FALLBACK_RECIPE,
                           diagnostics=dict(agreed_windows=3, windows=[{}, {}, {}]))
        with patch.object(landmark_audio, '_estimate_pcm',
                          side_effect=landmark_audio.LandmarkMatchError('too few landmarks')) as kiwi, \
                patch.object(landmark_audio, 'specialist_from_files', return_value=ESTIMATE) as specialist, \
                patch.object(landmark_audio, '_verify_specialist', return_value=verified) as verify:
            sync, reused = self.resolve('kiwi')
            self.assertFalse(reused)
            self.assertEqual(sync['offsets_s'], dict(left=0., right=-.25))
            self.assertEqual(sync['fallback']['algorithm'], 'specialist')
            self.assertEqual(self.resolve('kiwi'), (sync, True))
            kiwi.assert_called_once()
            specialist.assert_called_once()
            verify.assert_called_once()
        self.assertEqual([call.args[0] for call in self.decode.call_args_list], list(self.recordings.values()))
        for estimated, reviewed in zip(kiwi.call_args.args[:2], verify.call_args.args[:2], strict=True):
            self.assertIs(estimated, reviewed)

    def test_fallback_does_not_retry_invalid_audio_or_cache_an_unverified_offset(self):
        output = layout.metadata(self.task, 'sync.json')
        for error, should_try in ((AudioSyncError('invalid audio'), False),
                                  (landmark_audio.LandmarkMatchError('weak fingerprints'), True)):
            with self.subTest(should_try=should_try), patch.object(landmark_audio, '_estimate_pcm',
                        side_effect=error), patch.object(landmark_audio.RecordingPair, 'verify_specialist',
                        side_effect=AudioSyncError('windows disagree')) as fallback:
                with self.assertRaises(AudioSyncError):
                    self.resolve('kiwi')
                self.assertEqual(fallback.call_count, int(should_try))
                failed = json.loads(output.read_text())
                self.assertEqual(failed['status'], 'failed')
                self.assertNotIn('offsets_s', failed)
                output.unlink()

    def test_effective_yaml_parameters_invalidate_sync_cache_for_both_algorithms(self):
        directory = self.root / 'audio_sync'
        for name in ('specialist', 'kiwi'):
            write_yaml(directory / f'{name}.yaml', read_yaml(sync_config.source_path(name)))
        self.enterContext(patch.object(sync_config, 'DIRECTORY', directory))
        kiwi = self.enterContext(patch.object(landmark_audio, '_estimate_pcm',
                                             return_value=KIWI_ESTIMATE))
        for name, field, initial, modified, estimator in (
                ('kiwi', 'min_votes', 15, 12, kiwi),
                ('specialist', 'min_peak_ratio', 1.3, 1.5, self.estimate)):
            with self.subTest(algorithm=name):
                first, _ = self.resolve(name)
                self.assertEqual(first['parameters'][field], initial)
                output = layout.metadata(self.task, 'sync.json')
                previous = output.read_bytes()
                config_path = directory / f'{name}.yaml'
                defaults = read_yaml(sync_config.source_path(name))
                write_yaml(config_path, {**defaults, field: initial})
                self.assertTrue(self.resolve(name)[1])
                write_yaml(config_path, {**defaults, field: modified})
                preview, reused = self.resolve(name, dry_run=True)
                self.assertEqual((reused, preview['parameters'][field]), (False, modified))
                self.assertEqual(preview['parameters'], {**first['parameters'], field: modified})
                self.assertEqual(output.read_bytes(), previous)
                ready, _ = self.resolve(name)
                self.assertEqual(ready['parameters'][field], modified)
                passed = estimator.call_args.args[2] if name == 'kiwi' else estimator.call_args.kwargs['parameters']
                self.assertEqual(getattr(passed, field), modified)
                self.assertEqual(json.loads(output.read_text())['inputs']['parameters'], ready['parameters'])
                self.assertEqual(estimator.call_count, 3)

    def test_invalid_yaml_is_reported_before_calling_the_estimator(self):
        directory = self.root / 'audio_sync'
        write_yaml(directory / 'specialist.yaml',
                   {**read_yaml(sync_config.source_path('specialist')), 'min_peak_ratio': True})
        with patch.object(sync_config, 'DIRECTORY', directory), self.assertRaisesRegex(ValueError, 'min_peak_ratio'):
            self.resolve()
        self.assertFalse(layout.metadata(self.task, 'sync.json').exists())
        self.estimate.assert_not_called()


class SceneSyncWorkflowTests(unittest.TestCase):
    def test_scene_run_reuses_audio_sync_until_forced(self):
        fixture = self.enterContext(SceneWorkflowWorkspace())

        write_task_configuration(fixture.task_root, dict(sync=dict(mode='audio_auto')))
        batch_config = fixture.task_root.parent / 'collection.yaml'
        config = read_yaml(batch_config)
        config['processing']['sync'] = dict(algorithm='kiwi')
        write_yaml(batch_config, config)
        with patch.object(landmark_audio.RecordingPair, 'read') as read, \
             patch.object(insv_reader, 'video_duration_s', return_value=8.), redirect_stdout(io.StringIO()):
            estimate = read.return_value.estimate
            estimate.return_value = replace(KIWI_ESTIMATE, other_started_later_s=.25)
            fixture.build_scene()
            workflow.run_episode(fixture.episode_path)
            self.assertEqual(workflow.run_episode(fixture.episode_path)['status'], 'skipped')
            estimate.assert_called_once()
            result = workflow.run_episode(fixture.episode_path, force=True)
        self.assertEqual(result['synchronization']['offsets_s'], dict(left=0., right=-.25))
        self.assertEqual(result['synchronization']['algorithm'], 'kiwi')
        self.assertEqual(estimate.call_count, 2)


class EpisodeAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.f = self.enterContext(SceneWorkflowWorkspace())

    def configure(self, *, offset=-.12, confirmed=True, note='同一事件：左2.00s，右2.12s；末尾已复核'):
        data = dict(instruction='双手把盒子放入托盘', sync=dict(
            mode='manual', offsets_s=dict(left=0., right=offset), confirmed=confirmed, note=note))
        write_task_configuration(self.f.task_root, data)
        return data

    def test_task_without_annotations_is_read_without_rewriting_or_claiming_sync(self):
        before = self.f.episode_path.read_bytes()
        episode = episode_inputs.read_episode(self.f.episode_path)
        self.assertEqual(episode.instruction, '')
        self.assertFalse(episode.synchronization['confirmed'])
        self.assertEqual(episode.offsets(), dict(left=0., right=0.))
        self.assertEqual(self.f.episode_path.read_bytes(), before)

    def test_sync_validation_and_single_camera_default(self):
        for bad in (
            dict(offsets_s=dict(left=0., right=math.nan), confirmed=False),
            dict(offsets_s=dict(left=0.), confirmed=False),
            dict(offsets_s=dict(left=.1, right=0.), confirmed=False),
            dict(offsets_s=dict(left=0., right=0.), confirmed='yes'),
            dict(offsets_s=dict(left=0., right=0.), confirmed=True, note='  '),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_synchronization(bad, ('left', 'right'))
        single = read_synchronization(None, ('right',))
        self.assertTrue(single['confirmed'])
        self.assertEqual(single['offsets_s'], dict(right=0.))

    def test_audio_auto_is_an_unconfirmed_two_camera_request(self):
        result = read_synchronization({'mode': 'audio_auto', 'confirmed': False}, ('left', 'right'))
        self.assertEqual(result['method'], 'audio_auto')
        self.assertEqual(result['offsets_s'], {'left': 0., 'right': 0.})
        self.assertFalse(result['confirmed'])

    def test_task_can_bind_an_explicit_map_version(self):
        write_task_configuration(self.f.task_root, dict(map=dict(version='map_v2')))
        episode = episode_inputs.read_episode(self.f.episode_path)
        self.assertEqual(episode.map_version, 'map_v2')
        self.assertEqual(episode.map_selection['selection'], 'explicit_task')

    def test_batch_epoch_plan_selects_map_for_task_without_task_override(self):
        write_yaml(self.f.batch_root / '.pipeline/map_epochs.yaml', dict(
            schema_version=1,
            maps=[dict(epoch='epoch_001', map_version='map_v1', sequence=0),
                  dict(epoch='epoch_002', map_version='map_v2', sequence=3)],
            tasks=[dict(task='take_001', sequence=4)]))
        episode = episode_inputs.read_episode(self.f.episode_path)
        self.assertEqual(episode.map_version, 'map_v2')
        self.assertEqual(episode.map_selection['selection'], 'latest_prior_map')

    def test_task_can_bind_an_epoch_and_resolve_its_map_version(self):
        write_yaml(self.f.batch_root / '.pipeline/map_epochs.yaml', dict(
            schema_version=1,
            maps=[dict(epoch='epoch_001', map_version='map_v1', sequence=0),
                  dict(epoch='epoch_002', map_version='map_v2', sequence=3)],
            tasks=[dict(task='take_001', sequence=4)]))
        write_task_configuration(self.f.task_root, dict(map=dict(epoch='epoch_001')))
        episode = episode_inputs.read_episode(self.f.episode_path)
        self.assertEqual(episode.map_version, 'map_v1')
        self.assertEqual(episode.map_selection['selection'], 'explicit_epoch')
        self.assertEqual(episode.map_selection['epoch'], 'epoch_001')

    def test_command_epoch_override_is_rejected_when_task_binds_another_epoch(self):
        write_yaml(self.f.batch_root / '.pipeline/map_epochs.yaml', dict(
            schema_version=1,
            maps=[dict(epoch='epoch_001', map_version='map_v1', sequence=0),
                  dict(epoch='epoch_002', map_version='map_v2', sequence=3)],
            tasks=[dict(task='take_001', sequence=4)]))
        write_task_configuration(self.f.task_root, dict(map=dict(epoch='epoch_001')))
        with self.assertRaisesRegex(ValueError, 'map_epoch'):
            episode_inputs.read_episode(self.f.episode_path, map_epoch_override='epoch_002')

    def test_audio_auto_uses_specialist_offset_as_video_and_imu_shift(self):
        write_task_configuration(self.f.task_root, dict(sync=dict(
            mode='audio_auto', confirmed=False)))
        collection_path = self.f.batch_root / 'collection.yaml'
        collection = read_yaml(collection_path)
        collection['processing']['sync'] = dict(mode='audio_auto', algorithm='specialist')
        write_yaml(collection_path, collection)
        self.f.build_scene()
        audio = AudioSyncEstimate(other_started_later_s=.42, peak_ratio=2.4, peak_value=.8,
                                  sample_rate_hz=8000, max_offset_s=60.)
        with patch.object(synchronization, 'estimate_offset_from_files', return_value=audio) as estimate:
            run_result = workflow.run_episode(self.f.episode_path)
        estimate.assert_called_once()
        self.assertEqual(run_result['synchronization']['offsets_s']['right'], -.42)
        result = json.loads((self.f.task_root / 'results/episode.json').read_text())
        self.assertEqual(result['synchronization']['offsets_s']['right'], -.42)
        self.assertEqual(result['synchronization']['raw_audio_offset_s']['right'], .42)
        self.assertEqual(result['synchronization']['peak_ratio'], 2.4)
        self.assertEqual(result['synchronization']['video_offset_status'], 'specialist_assumed_video_clock')
        report = (self.f.task_root / 'results/report.txt').read_text()
        self.assertIn('同步：自动音频（specialist） · 已确认 · 左手 +0.000 s，右手 -0.420 s', report)
        self.assertNotIn('同步原始音频偏移', report)
        self.assertNotIn('specialist_assumed_video_clock', report)

    def test_offsets_change_only_output_time_and_propagate_instruction(self):
        self.f.build_scene()
        workflow.run_episode(self.f.episode_path)
        output = self.f.task_root / 'results'
        before = {arm: np.array(list(pose_rows(output / arm / 'trajectory.csv')), dtype=float) for arm in ('left', 'right')}
        data = self.configure()
        workflow.run_episode(self.f.episode_path)
        for arm in ('left', 'right'):
            current = np.array(list(pose_rows(output / arm / 'trajectory.csv')), dtype=float)
            np.testing.assert_allclose(current[:, 1:], before[arm][:, 1:], atol=1e-9)
            np.testing.assert_allclose(current[:, 0], before[arm][:, 0]+(0. if arm=='left' else -.12), atol=1e-6)
        result = json.loads((output / 'episode.json').read_text())
        self.assertEqual(result['instruction'], data['instruction'])
        self.assertTrue(result['synchronization']['confirmed'])
        self.assertEqual(result['synchronization']['offsets_s']['right'], -.12)

    def test_instruction_only_update_preserves_sync_and_invalidates_result(self):
        original = self.configure()
        self.f.build_scene()
        workflow.run_episode(self.f.episode_path)
        before = self.f.episode_path.read_bytes()
        changed = dict(original, instruction='拿起盒子')
        write_task_configuration(self.f.task_root, changed)
        self.assertEqual(self.f.episode_path.read_bytes(), before)
        self.assertEqual(changed['sync'], original['sync'])
        self.assertFalse(episodes.task_status(read_task_episode(self.f.episode_path, verify=False))['current'])
        workflow.run_episode(self.f.episode_path)
        result = json.loads((self.f.task_root / 'results/episode.json').read_text())
        self.assertEqual(result['instruction'], '拿起盒子')
        self.assertEqual(result['synchronization']['offsets_s'], original['sync']['offsets_s'])

    def test_sync_change_invalidates_result_and_no_overlap_is_rejected(self):
        self.configure()
        self.f.build_scene()
        workflow.run_episode(self.f.episode_path)
        self.configure(offset=-.3)
        self.assertFalse(episodes.task_status(read_task_episode(self.f.episode_path, verify=False))['current'])
        self.configure(offset=-100.)
        with self.assertRaisesRegex(ValueError, '没有重叠'):
            workflow.run_episode(self.f.episode_path)

    def test_instruction_update_keeps_single_hand_in_a_bimanual_kit(self):
        data = read_yaml(self.f.episode_path)
        data['recordings'].pop('left')
        write_yaml(self.f.episode_path, data)
        write_task_configuration(self.f.task_root, dict(arms=['right']))
        configuration = read_task_configuration(self.f.task_root)
        configuration['instruction'] = '把盒子放入托盘'
        write_task_configuration(self.f.task_root, configuration)
        episode = episode_inputs.read_episode(self.f.episode_path)
        self.assertEqual(episode.expected_arms, ('right',))
        self.assertEqual(episode.instruction, '把盒子放入托盘')


class SharedPosterExecutionTests(unittest.TestCase):
    def run_arms(self, *, tag_fusion_enabled: bool, observed=('left', 'right')):
        from umi.perception.poster import layout as poster_layout

        scene = SimpleNamespace(name='scene', environment_tag_detection=True, tag_layout=poster_layout.DEFAULT_LAYOUT,
                                reconstruction_mode='scene_map', poster_vio_base_tag_enabled=False,
                                localization_lenses=lambda arm: ('front',), role=lambda arm, lens: 'shared_front',
                                parameters=load_reconstruction().with_overrides({
                                    'scene_map.poster.tag_fusion_enabled': tag_fusion_enabled}))
        episode = SimpleNamespace(expected_arms=('left', 'right'), session=SimpleNamespace(name='batch'),
                                  scene=scene, root=Path('take'), recordings={'left': Path('left.insv'), 'right': Path('right.insv')},
                                  recording_refs={'left': {'sha256': 'a'}, 'right': {'sha256': 'b'}})
        baselines = {arm: FusedTrajectory(np.eye(4)[None], np.ones(1, bool), np.ones(1, bool), {})
                     for arm in ('left', 'right')}
        inputs = {arm: SimpleNamespace(arm=arm) for arm in ('left', 'right')}
        board = np.eye(4)
        board[:3, 3] = [1., 2., 3.]
        refined = {arm: FusedTrajectory(np.eye(4)[None], np.ones(1, bool), np.ones(1, bool),
                       dict(environment_poster=dict(status='fused', T_scene_board=board.tolist(),
                                                    layout=dict(asset_hash='fixture'))))
                   for arm in ('left', 'right')}
        for arm in refined.keys() - set(observed):
            refined[arm].evidence['environment_poster'] = dict(status='not_observed_shared_board')
        calls = []

        def reconstruct(episode, arm, *args, defer_poster_fusion, **kwargs):
            calls.append((arm, defer_poster_fusion))
            return scene_reconstruction.ArmReconstruction(baselines[arm], inputs[arm] if defer_poster_fusion else None)

        written = {}

        def write(task_inputs, arm, fusion_result, *args):
            self.assertEqual([finished for finished, _ in calls], ['left', 'right'])
            written[arm] = fusion_result
            return f'{arm}-track', None

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(measurements, 'prepare_detections'), \
                patch.object(routing, 'apply_scene_map_poster_policy', side_effect=lambda scene: scene), \
                patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=reconstruct), \
                patch.object(trajectory_writers, 'write_arm_result', side_effect=write), \
                patch.object(poster, 'refine_shared_poster_pose', return_value=refined) as shared:
            task_inputs = EpisodeInputs(episode, {arm: SimpleNamespace(video_times_s=np.array([0.])) for arm in ('left', 'right')},
                {'left': 0., 'right': 0.}, Path(directory), None, None,
                SimpleNamespace(write=lambda *args, **kwargs: None))
            solved = routing._run_scene_map(task_inputs, routing.MapSelection.available(
                Path(directory), dict(version='v1', frame_id='scene/v1')))
            result = trajectory_writers.write_backend_result(task_inputs, solved)
        return result, calls, written, shared, inputs, refined, baselines

    def test_shared_poster_solves_once_and_writes_refined_tracks(self):
        result, calls, written, shared, inputs, refined, _ = self.run_arms(tag_fusion_enabled=True)
        self.assertEqual(calls, [('left', True), ('right', True)])
        shared.assert_called_once_with([inputs['left'], inputs['right']])
        for arm in refined:
            # board = I with origin [1, 2, 3] is horizontal in z_up scene; +Z stays strictly vertically up.
            np.testing.assert_allclose(written[arm].T_reference_imu[0, :3, 3], [-1.5, -2.75, -3.])
        self.assertEqual(result.tracks, {'left': 'left-track', 'right': 'right-track'})
        self.assertEqual(result.coordinates.scope, 'task_poster')

    def test_one_observing_hand_places_both_trajectories(self):
        result, _, written, *_ = self.run_arms(tag_fusion_enabled=True, observed=('left',))
        self.assertEqual(result.coordinates.scope, 'task_poster')
        np.testing.assert_allclose(written['right'].T_reference_imu[0, :3, 3], [-1.5, -2.75, -3.])
        self.assertEqual(written['right'].evidence['environment_poster']['status'], 'not_observed_shared_board')

    def test_missing_alignment_rejects_map_candidate(self):
        with self.assertRaises(episode_execution.SceneFusionQualityError):
            self.run_arms(tag_fusion_enabled=True, observed=())

    def test_without_poster_fusion_writes_both_baselines_after_solving(self):
        _, calls, written, shared, _, _, baselines = self.run_arms(tag_fusion_enabled=False)
        self.assertEqual(calls, [('left', False), ('right', False)])
        shared.assert_not_called()
        self.assertEqual(written, baselines)

    def test_shared_poster_with_wall_board_rotates_to_z_up_output_frame(self):
        from scipy.spatial.transform import Rotation

        from umi.core.geometry import poster_plane_frame_transform
        from umi.perception.poster import layout as poster_layout

        board_layout = poster_layout.load()
        scene = SimpleNamespace(
            name='scene', environment_tag_detection=True, tag_layout=poster_layout.DEFAULT_LAYOUT,
            reconstruction_mode='scene_map', poster_vio_base_tag_enabled=False,
            localization_lenses=lambda arm: ('front',), role=lambda arm, lens: 'shared_front',
            parameters=load_reconstruction().with_overrides({'scene_map.poster.tag_fusion_enabled': True}),
        )
        episode = SimpleNamespace(
            expected_arms=('left', 'right'), session=SimpleNamespace(name='batch'),
            scene=scene, root=Path('take'), recordings={'left': Path('left.insv'), 'right': Path('right.insv')},
            recording_refs={'left': {'sha256': 'a'}, 'right': {'sha256': 'b'}},
        )
        board = np.eye(4)
        board[:3, :3] = Rotation.from_euler('xyz', [90., 15., -20.], degrees=True).as_matrix()
        board[:3, 3] = [0.4, -0.8, 1.2]
        baselines = {arm: FusedTrajectory(np.eye(4)[None], np.ones(1, bool), np.ones(1, bool), {})
                     for arm in ('left', 'right')}
        inputs = {arm: SimpleNamespace(arm=arm) for arm in ('left', 'right')}
        refined = {arm: FusedTrajectory(np.eye(4)[None], np.ones(1, bool), np.ones(1, bool),
                       dict(environment_poster=dict(status='fused', T_scene_board=board.tolist(),
                                                    layout=dict(asset_hash='fixture'))))
                   for arm in ('left', 'right')}

        def reconstruct(episode, arm, *args, defer_poster_fusion, **kwargs):
            return scene_reconstruction.ArmReconstruction(baselines[arm], inputs[arm] if defer_poster_fusion else None)

        written = {}

        def write(task_inputs, arm, fusion_result, *args):
            written[arm] = fusion_result
            return f'{arm}-track', None

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(measurements, 'prepare_detections'), \
                patch.object(routing, 'apply_scene_map_poster_policy', side_effect=lambda s: s), \
                patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=reconstruct), \
                patch.object(trajectory_writers, 'write_arm_result', side_effect=write), \
                patch.object(poster, 'refine_shared_poster_pose', return_value=refined):
            task_inputs = EpisodeInputs(
                episode, {arm: SimpleNamespace(video_times_s=np.array([0.])) for arm in ('left', 'right')},
                {'left': 0., 'right': 0.}, Path(directory), None, None, SimpleNamespace(write=lambda *args, **kwargs: None),
            )
            solved = routing._run_scene_map(task_inputs, routing.MapSelection.available(
                Path(directory), dict(version='v1', frame_id='scene/v1')))
            result = trajectory_writers.write_backend_result(task_inputs, solved)

        to_board = np.linalg.inv(board)
        gravity_board = to_board[:3, :3] @ np.array([0., 0., -scene.parameters.fusion.gravity_m_s2])
        expected_board = poster_plane_frame_transform(board_layout.sheet_size_m, gravity_in_board=gravity_board)
        expected_map = expected_board @ to_board
        self.assertEqual(result.coordinates.scope, 'task_poster')
        self.assertEqual(result.coordinates.axes, 'poster_plane')
        np.testing.assert_allclose(result.coordinates.T_output_board, expected_board, atol=1e-10)
        np.testing.assert_allclose(result.coordinates.T_output_map, expected_map, atol=1e-10)
        w, h = board_layout.sheet_size_m
        corners_board = np.array([[0., 0., 0., 1.], [w, 0., 0., 1.], [w, h, 0., 1.], [0., h, 0., 1.]])
        corners_out = (expected_board @ corners_board.T).T[:, :3]
        np.testing.assert_allclose(corners_out[:, 0], np.zeros(4), atol=1e-10)
        for arm in ('left', 'right'):
            np.testing.assert_allclose(written[arm].T_reference_imu[0], expected_map, atol=1e-10)


class CoreBudgetTests(unittest.TestCase):
    def test_parallel_budget_splits_allowed_cores_and_serializes_small_budget(self):
        arms = ('left', 'right')
        with patch.object(recordings.settings.os, 'sched_getaffinity', return_value=set(range(16))):
            arm_cpu_sets = recordings.arm_cores(arms, '2-9', parallel=True)
            self.assertEqual(arm_cpu_sets, dict(left='2,4,6,8', right='3,5,7,9'))
            self.assertIsNone(recordings.arm_cores(arms, '0-6', parallel=True))
            self.assertIsNone(recordings.arm_cores(arms, '', parallel=False))
            self.assertIsNone(recordings.arm_cores(('left',), '', parallel=True))
            for invalid in ('8-2', '0-1-2', 'none', '99'):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    recordings.arm_cores(arms, invalid, parallel=True)


class SceneSchedulingTests(unittest.TestCase):
    def setUp(self):
        self.f = self.enterContext(SceneWorkflowWorkspace())
        self.f.build_scene()

    def second_task(self):
        path = layout.metadata(self.f.batch_root / 'take_002', 'episode.yaml')
        layout.owner(path).mkdir()
        write_yaml(path, read_yaml(self.f.episode_path))
        return path

    def test_parallel_matches_serial_and_workers_really_overlap(self):
        workflow.run_episode(self.f.episode_path, parallel_arms=False)
        output = self.f.task_root / 'results'
        before = {name: (output / name).read_bytes() for name in
                  ('left/trajectory.csv', 'right/trajectory.csv', 'bimanual.csv')}
        barrier = Barrier(2)
        original = scene_reconstruction.reconstruct_arm_in_scene

        def together(*args, **kwargs):
            barrier.wait(timeout=10)
            return original(*args, **kwargs)

        with patch.object(recordings.settings.os, 'sched_getaffinity', return_value=set(range(8))), \
                patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=together), \
                patch.object(recordings, 'prepare_recording', wraps=recordings.prepare_recording) as prepare:
            workflow.run_episode(self.f.episode_path, force=True)
        self.assertEqual({name: (output / name).read_bytes() for name in before}, before)
        self.assertEqual({call.args[0]: call.kwargs['cores'] for call in prepare.call_args_list}, {
            self.f.recording_paths['left']: '0,2,4,6',
            self.f.recording_paths['right']: '1,3,5,7',
        })

    def test_failure_waits_for_peer_and_preserves_success(self):
        workflow.run_episode(self.f.episode_path, parallel_arms=False)
        previous = (self.f.task_root / 'results').resolve()
        barrier, finished = Barrier(2), Event()
        original = scene_reconstruction.reconstruct_arm_in_scene

        def failing(episode, arm, *args, **kwargs):
            barrier.wait(timeout=10)
            if arm == 'left':
                raise ValueError('left failed')
            try:
                return original(episode, arm, *args, **kwargs)
            finally:
                finished.set()

        with patch.object(recordings.settings.os, 'sched_getaffinity', return_value=set(range(8))), \
                patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=failing), \
                self.assertRaisesRegex(ValueError, 'left failed'):
            workflow.run_episode(self.f.episode_path, force=True)
        self.assertTrue(finished.is_set())
        self.assertEqual((self.f.task_root / 'results').resolve(), previous)
        failed = [path.parent.parent for path in layout.metadata(self.f.task_root, 'runs').glob('*/evidence/error.json')]
        self.assertEqual(len(failed), 1)
        self.assertTrue((failed[0] / 'evidence/right/trajectory.csv').is_file())

    def test_batch_binds_once_and_does_not_nest_arm_parallelism(self):
        second = self.second_task()
        with patch.object(map_lifecycle_binding, 'bind_map', wraps=map_lifecycle_binding.bind_map) as bind, \
                patch.object(recordings, 'arm_cores', wraps=recordings.arm_cores) as budget:
            results = workflow.run_episodes([self.f.episode_path, second], jobs=2)
        self.assertEqual([item['status'] for item in results], ['ok', 'ok'])
        self.assertEqual(bind.call_count, 1)
        self.assertTrue(all(call.kwargs['parallel'] is False for call in budget.call_args_list))

    def test_batch_binding_failure_is_not_retried_for_every_task(self):
        second = self.second_task()
        with patch.object(map_lifecycle_binding, 'bind_map', side_effect=ValueError('broken map')) as bind:
            results = workflow.run_episodes([self.f.episode_path, second], jobs=2)
        self.assertEqual([item['status'] for item in results], ['failed', 'failed'])
        self.assertEqual(bind.call_count, 1)

    def test_shared_map_binding_preserves_each_tasks_backend_options(self):
        second = self.second_task()
        path = self.f.batch_root / 'collection.yaml'
        collection = read_yaml(path)
        processing = collection.setdefault('processing', {})
        processing['poster'] = dict(layout=str(
            PROJECT_ROOT / 'hardware/environment_poster/poster_1000x1500mm_7x11_tag100mm/poster_1000x1500mm_7x11_tag100mm.json'))
        processing['edge_trim'] = dict(enabled=True)
        processing['backend'] = dict(mode='auto', scene_map=dict(poster_constraint='off'))
        processing['tasks'] = dict(
            take_001=dict(backend=dict(mode='scene_map', scene_map=dict(
                poster_constraint='joint'))),
            take_002=dict(edge_trim=dict(enabled=False), backend=dict(poster_vio=dict(base_tag=False))))
        write_yaml(path, collection)
        episodes = [episode_inputs.read_episode(path) for path in (self.f.episode_path, second)]
        binding = map_lifecycle_binding.BatchMap(None, False)
        bound = [binding.bind(episode) for episode in episodes]
        self.assertEqual(bound[0][1], bound[1][1])
        first_scene, second_scene = (item[0].scene for item in bound)
        self.assertEqual(first_scene.reconstruction_mode, 'scene_map')
        self.assertEqual(first_scene.parameters.scene_map.poster.tag_fusion_method, 'joint')
        self.assertTrue(first_scene.parameters.scene_map.poster.tag_fusion_enabled)
        self.assertTrue(first_scene.edge_trim.enabled)
        self.assertEqual(second_scene.reconstruction_mode, 'auto')
        self.assertFalse(second_scene.scene_map_poster_constraint_enabled)
        self.assertFalse(second_scene.edge_trim.enabled)
        self.assertFalse(second_scene.poster_vio_base_tag_enabled)

    def test_bound_map_detects_configuration_and_asset_changes(self):
        episode = episode_inputs.read_episode(self.f.episode_path)
        binding = map_lifecycle_binding.BatchMap(None, False)
        _, directory, manifest = binding.bind(episode)
        self.assertEqual(binding.bind(episode)[1], directory)
        path = directory / next(iter(manifest['assets']))
        original = path.read_bytes()
        path.write_bytes(original + b'changed')
        with self.assertRaisesRegex(ValueError, '运行期间发生变化'):
            binding.bind(episode)
        path.write_bytes(original)
        binding = map_lifecycle_binding.BatchMap(None, False)
        binding.bind(episode)
        collection = read_yaml(self.f.batch_root / 'collection.yaml')
        collection['parameters'] = {'placement_position_sigma_m': .123}
        write_yaml(self.f.batch_root / 'collection.yaml', collection)
        binding.validate(check_configuration=False)
        with self.assertRaisesRegex(ValueError, '运行期间发生变化'):
            binding.validate()


class AutoExportCliTests(unittest.TestCase):
    def _dual_result(self, output: Path, *, status: str = 'ok') -> dict:
        return dict(
            path=str(output.parent / '.pipeline/tasks' / output.parent.name / 'episode.yaml'),
            name=output.parent.name,
            status=status,
            output=str(output),
            quality=dict(arms=dict(left=dict(), right=dict())),
        )

    def test_export_option_validation_fails_fast_before_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            existing = root / 'existing_export'
            existing.mkdir()
            target = str(root / 'scenes/batch_001')
            with patch.object(cli.scene_run, 'run') as run_mock, \
                 patch.object(cli.scene_run.console, 'write') as messages:
                for argv in (
                    [target, '--export-fps', '15'],
                    [target, '--export-repo-id', 'local/demo'],
                    [target, '--export-lerobot-version', 'v3.0'],
                    [target, '--export', '--status'],
                    [target, '--export-output', str(root / 'out'), '--status'],
                    [target, '--export-output', str(root / 'out'), '--show-config'],
                    [target, '--export-output', str(root / 'out'), '--export-fps', '0'],
                    [target, '--export-output', str(existing)],
                ):
                    with self.subTest(argv=argv):
                        messages.reset_mock()
                        self.assertEqual(cli.main(argv), 2)
                        self.assertEqual(messages.call_args.kwargs.get('state'), '失败')
                run_mock.assert_not_called()

    def test_preflight_export_environment_fails_fast_before_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = str(root / 'scenes/batch_001')
            out = root / 'exports/demo'
            with patch.object(cli.scene_run, 'run') as run_mock, \
                 patch.object(cli.scene_run.console, 'write') as messages, \
                 patch.object(cli.subprocess, 'run',
                              return_value=SimpleNamespace(returncode=1, stdout='', stderr='ModuleNotFoundError: No module named lerobot')) as sub_mock:
                self.assertEqual(cli.main([target, '--export-output', str(out)]), 2)
            run_mock.assert_not_called()
            sub_mock.assert_called_once()
            self.assertIn('v2.1', sub_mock.call_args.args[0][2])
            self.assertTrue(any('UMI_EXPORT_PYTHON' in call.args[0] for call in messages.call_args_list))

    def test_dry_run_with_export_skips_preflight_and_subprocess(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = str(root / 'scenes/batch_001')
            out = root / 'exports/demo'
            planned = [dict(path='scenes/batch_001/take_001/episode.yaml', name='take_001', status='planned', output=str(root / 'take_001/results'))]
            with patch.object(cli.scene_run, 'run', return_value=planned), \
                 patch.object(cli.subprocess, 'run') as sub_mock, \
                 patch.object(cli.scene_run.console, 'write') as messages, \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main([target, '--dry-run', '--export-output', str(out)]), 0)
            sub_mock.assert_not_called()
            self.assertTrue(any(call.kwargs.get('state') == '导出' and '预览' in call.args[0] for call in messages.call_args_list))

    def test_flag_export_uses_export_yaml_and_derives_scene_batch_output(self):
        from umi.config import operational_settings as settings

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            batch = root / 'scenes/test_shelf/20261109_002'
            batch.mkdir(parents=True)
            (batch / 'collection.yaml').write_text('schema_version: 2\n', encoding='utf-8')
            export_root = root / 'exports'
            res_a = batch / 'take_001/results'
            results = [self._dual_result(res_a, status='ok')]
            with patch.object(settings, 'resolve_export_output_root', return_value=export_root), \
                 patch.dict(os.environ, {'UMI_EXPORT_PYTHON': '/opt/lerobot/bin/python'}), \
                 patch.object(cli, '_preflight_export_environment') as preflight_mock, \
                 patch.object(cli.scene_run, 'run', return_value=results), \
                 patch.object(cli.scene_run, 'discover_batch_summary_paths', return_value=()), \
                 patch.object(cli.scene_run, 'format_batch_summary', return_value='summary'), \
                 patch.object(cli.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as sub_mock, \
                 patch.object(cli.scene_run.console, 'write'), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main([str(batch), '--export']), 0)
            preflight_mock.assert_called_once_with('v2.1', python_bin='/opt/lerobot/bin/python')
            self.assertEqual(
                sub_mock.call_args.args[0],
                [
                    str(cli.EXPORT_SCRIPT), str(res_a),
                    '--output', str(export_root / 'test_shelf_20261109_002'),
                    '--repo-id', 'local/test_shelf_20261109_002',
                    '--fps', '30',
                    '--lerobot-version', 'v2.1',
                ],
            )
            self.assertEqual(sub_mock.call_args.kwargs['env']['UMI_EXPORT_PYTHON'], '/opt/lerobot/bin/python')

    def test_successful_run_invokes_umi_export_with_defaults_and_custom_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = str(root / 'scenes/batch_001')
            out1 = root / 'exports/shelf_v21'
            out2 = root / 'exports/shelf_v30'
            res_a = root / 'take_001/results'
            res_b = root / 'take_002/results'
            results = [self._dual_result(res_a, status='ok'), self._dual_result(res_b, status='skipped')]
            with patch.dict(os.environ, {'UMI_EXPORT_PYTHON': '/opt/lerobot/bin/python'}), \
                 patch.object(cli, '_preflight_export_environment') as preflight_mock, \
                 patch.object(cli.scene_run, 'run', return_value=results), \
                 patch.object(cli.scene_run, 'discover_batch_summary_paths', return_value=()), \
                 patch.object(cli.scene_run, 'format_batch_summary', return_value='summary'), \
                 patch.object(cli.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as sub_mock, \
                 patch.object(cli.scene_run.console, 'write'), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main([target, '--export-output', str(out1)]), 0)
                preflight_mock.assert_called_once_with('v2.1', python_bin='/opt/lerobot/bin/python')
                self.assertEqual(
                    sub_mock.call_args.args[0],
                    [
                        str(cli.EXPORT_SCRIPT), str(res_a), str(res_b),
                        '--output', str(out1.resolve()),
                        '--repo-id', 'local/shelf_v21',
                        '--fps', '30',
                        '--lerobot-version', 'v2.1',
                    ],
                )
                self.assertIsNone(sub_mock.call_args.kwargs['stdout'])

                preflight_mock.reset_mock()
                sub_mock.reset_mock()
                self.assertEqual(
                    cli.main([
                        target,
                        '--export-output', str(out2),
                        '--export-repo-id', 'team/shelf',
                        '--export-fps', '15',
                        '--export-lerobot-version', 'v3.0',
                    ]),
                    0,
                )
                preflight_mock.assert_called_once_with('v3.0', python_bin='/opt/lerobot/bin/python')
                self.assertEqual(
                    sub_mock.call_args.args[0],
                    [
                        str(cli.EXPORT_SCRIPT), str(res_a), str(res_b),
                        '--output', str(out2.resolve()),
                        '--repo-id', 'team/shelf',
                        '--fps', '15',
                        '--lerobot-version', 'v3.0',
                    ],
                )

                # --force 允许覆盖已存在的导出数据集目录，并向 umi-export.sh 透传 --force。
                (out1 / 'meta').mkdir(parents=True)
                (out1 / 'meta/info.json').write_text('{}')
                preflight_mock.reset_mock()
                sub_mock.reset_mock()
                self.assertEqual(cli.main([target, '--force', '--export-output', str(out1)]), 0)
                self.assertEqual(
                    sub_mock.call_args.args[0],
                    [
                        str(cli.EXPORT_SCRIPT), str(res_a), str(res_b),
                        '--output', str(out1.resolve()),
                        '--repo-id', 'local/shelf_v21',
                        '--fps', '30',
                        '--lerobot-version', 'v2.1',
                        '--force',
                    ],
                )

    def test_strategy_b_partial_failure_exports_only_successful_non_local_takes_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = str(root / 'scenes/batch_001')
            out = root / 'exports/partial'
            dual_ok = root / 'take_001/results'
            single_ok = root / 'take_002/results'
            local_ok = root / 'take_003/local_results'
            results = [
                self._dual_result(dual_ok, status='ok'),
                dict(path='scenes/batch_001/take_002/episode.yaml', name='take_002', status='ok', output=str(single_ok),
                     quality=dict(arms=dict(right=dict()))),
                dict(path='scenes/batch_001/take_003/episode.yaml', name='take_003', status='local_ok', output=str(local_ok),
                     quality=dict(arms=dict(left=dict()))),
                dict(path='scenes/batch_001/take_004/episode.yaml', name='take_004', status='failed', error='boom'),
            ]
            with patch.object(cli, '_preflight_export_environment'), \
                 patch.object(cli.scene_run, 'run', return_value=results), \
                 patch.object(cli.scene_run, 'discover_batch_summary_paths', return_value=()), \
                 patch.object(cli.scene_run, 'format_batch_summary', return_value='summary'), \
                 patch.object(cli.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as sub_mock, \
                 patch.object(cli.scene_run.console, 'write') as messages, \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main([target, '--export-output', str(out)]), 1)
            sub_mock.assert_called_once()
            self.assertEqual(
                sub_mock.call_args.args[0][:4],
                [str(cli.EXPORT_SCRIPT), str(dual_ok), str(single_ok), '--output'],
            )
            self.assertTrue(any('策略 B' in call.args[0] for call in messages.call_args_list))

    def test_zero_exportable_takes_skips_export_subprocess_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = str(root / 'scenes/batch_001')
            out = root / 'exports/empty'
            results = [
                dict(path='scenes/batch_001/take_001/episode.yaml', name='take_001', status='failed', error='boom'),
                dict(path='scenes/batch_001/take_002/episode.yaml', name='take_002', status='local_ok',
                     output=str(root / 'take_002/local_results'), quality=dict(arms=dict(left=dict()))),
            ]
            with patch.object(cli, '_preflight_export_environment'), \
                 patch.object(cli.scene_run, 'run', return_value=results), \
                 patch.object(cli.scene_run, 'discover_batch_summary_paths', return_value=()), \
                 patch.object(cli.scene_run, 'format_batch_summary', return_value='summary'), \
                 patch.object(cli.subprocess, 'run') as sub_mock, \
                 patch.object(cli.scene_run.console, 'write') as messages, \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main([target, '--export-output', str(out)]), 1)
            sub_mock.assert_not_called()
            self.assertTrue(any('跳过自动导出' in call.args[0] for call in messages.call_args_list))

    def test_json_mode_keeps_stdout_valid_json_and_export_failure_returns_nonzero(self):
        import sys

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = str(root / 'scenes/batch_001')
            out = root / 'exports/json_run'
            res_a = root / 'take_001/results'
            results = [self._dual_result(res_a, status='ok')]
            stdout_buf = io.StringIO()
            with patch.object(cli, '_preflight_export_environment'), \
                 patch.object(cli.scene_run, 'run', return_value=results), \
                 patch.object(cli.subprocess, 'run', return_value=SimpleNamespace(returncode=1)) as sub_mock, \
                 patch.object(cli.scene_run.console, 'write') as messages, \
                 redirect_stdout(stdout_buf):
                self.assertEqual(cli.main([target, '--json', '--export-output', str(out)]), 1)
            self.assertEqual(json.loads(stdout_buf.getvalue()), results)
            self.assertIs(sub_mock.call_args.kwargs['stdout'], sys.stderr)
            self.assertTrue(any('已发布的任务结果均已保留' in call.args[0] for call in messages.call_args_list))


