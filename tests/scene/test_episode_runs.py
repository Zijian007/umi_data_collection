"""场景轨迹主流程、同步、设备和独立回退。"""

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
import csv
import io
import json
import os
import struct
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
from tests.fakes.collection_defaults import defaults_document, patched_defaults
from tests.fakes.registry import v2_calibration_bundle, write_batch, write_task
from scipy.spatial.transform import Rotation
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
from umi.infra import provenance
from umi.infra import provenance as artifact_identity
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.infra.terminal import Console
from umi.perception.audio import kiwi as landmark_audio
from umi.perception.audio.specialist import AUDIO_SYNC_RECIPES, AudioSyncError, AudioSyncEstimate, estimate_offset
from umi.perception.orb.slam import MapAtlas, OrbEngine
from umi.perception.video.lens import LensSettings, LensVideo
from umi.perception.video.recording import RecordingData, RecordingPaths
from umi.reconstruction.backends.scene_map import task as scene_reconstruction
from umi.reconstruction import orb_mapping as slam
from umi.reconstruction.estimation.fixed_map import fusion, geometry
from umi.reconstruction.estimation.inertial import integrate_samples
from umi.reconstruction.backend_result import FusedTrajectory
from umi.reconstruction.local_orb import fusion_runner
from umi.reconstruction.local_orb import attempts as runtime
from umi.scene import schedule as workflow
from umi.scene.collection import batch as batch_inputs
from umi.scene.collection import task as episode_inputs
from umi.scene.collection import resolve as scene_inputs
from umi.scene.collection import kit
from umi.scene.collection import kit as kit_inputs
from umi.scene.collection.resolve import SceneOverrides
from umi.scene.collection import recordings as raw_recordings
from umi.devices.x3 import insv_reader
from umi.scene.episode.inputs import sync as synchronization
from umi.scene.episode.inputs import preflight as recording_checks
from umi.scene.episode.inputs.prepare import select_camera
from umi.scene.episode.inputs.sync import estimate_audio_sync
from umi.scene.episode.inputs.sync import load_ready_audio_sync
from umi.scene.maps import binding as map_lifecycle_binding
from umi.scene.maps import build as map_build
from umi.scene.maps import versions as map_repository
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
from unittest.mock import patch
from tests.fakes.registry import read_task_configuration, write_batch, write_kit, write_task_configuration
from umi.viewer.recordings import capture_status
from umi.infra.cache import mark_used
from umi.perception.audio.specialist import AudioSyncEstimate
from umi.reconstruction.backends.scene_map import task as episode_execution
from umi.reconstruction.estimation.fixed_map import poster
from umi.reconstruction.backend_result import BackendResult
from umi.scene.episode.inputs import detections as measurements
from umi.scene.maps import epochs as map_epoch_selection
from umi.scene.episode import backend_inputs, routing
from umi.store import retention as cleanup, runs as episodes
from umi.scene import schedule as processing
from umi.scene.collection import batch as batches
from umi.scene.collection import batch as processing_batch
from umi.scene.collection import ingest
from umi.config.reconstruction import load_reconstruction
from umi.scene.collection.resolve import read_synchronization
from umi.scene.episode.inputs import preflight
from umi.scene.episode.inputs import prepare as recordings
from umi.scene.maps import epochs as processing_epochs
from umi.scene.collection.batch import episode_paths as discover_episode_paths
from umi.store.coordinates import OutputCoordinates
from umi.store import layout as processing_layout
from umi.scene.episode.inputs.prepare import EpisodeInputs
from umi.store.task_results import pose_rows
from umi.store.task_results import result_paths


class SceneNumericalTests(unittest.TestCase):
    def setUp(self):
        from umi.config.reconstruction import load_reconstruction

        self.p = load_reconstruction(None)

    def test_scene_thresholds_override_only_their_alignment_settings(self):
        base = self.p.with_overrides({
            'alignment.maximum_relative_scale_std': .9,
            'alignment.gravity_tolerance_m_s2': 9.,
            'alignment.maximum_acc_bias_m_s2': 8.,
            'alignment.step_frames': 7,
        })
        scene_parameters = self.p.with_overrides({
            'scene_map.mapping_alignment.maximum_scale_relative_std': .15,
            'scene_map.mapping_alignment.gravity_tolerance_m_s2': .4,
            'scene_map.mapping_alignment.maximum_acc_bias_m_s2': 1.5,
        })
        actual = geometry.alignment_parameters(base.fusion, scene_parameters)
        self.assertEqual((actual.maximum_relative_scale_std, actual.gravity_tolerance_m_s2,
                          actual.maximum_acc_bias_m_s2, actual.step), (.15, .4, 1.5, 7))
        self.assertEqual(base.fusion.maximum_acc_bias_m_s2, 8.)
        self.assertEqual(actual.acc_noise, base.fusion.acc_noise)
        self.assertEqual(geometry.alignment_parameters(base.fusion, scene_parameters, gravity=9.8).gravity_m_s2, 9.8)

    def test_recovers_metric_scale_and_rejects_unobservable_motion(self):
        times, poses, imu = scene_motion()
        raw = poses.copy(); raw[:, :3, 3] /= 2.3
        obs = geometry.VisualObservations(times, raw, np.arange(len(times)), 'visual_map')
        result = geometry.metric_alignment(obs, np.eye(4), imu, np.zeros(3), 9.81, self.p, fusion_parameters=self.p.fusion)
        self.assertAlmostEqual(result['scale'], 2.3, delta=.002)
        self.assertLess(result['evidence']['relative_scale_std'], .01)
        raw[:, :3, :3] = np.eye(3)
        with self.assertRaisesRegex(ValueError, '退化|重力'):
            geometry.metric_alignment(geometry.VisualObservations(times, raw, obs.indices, 'visual_map'), np.eye(4), imu, np.zeros(3), 9.81, self.p, fusion_parameters=self.p.fusion)

    def test_gravity_parallel_antiparallel_are_finite(self):
        for vector in ([0, 0, -9.81], [0, 0, 9.81], [1., 2., -9.]):
            g = np.asarray(vector, float)
            rotation = geometry.gravity_rotation(g)
            np.testing.assert_allclose(rotation @ g, [0, 0, -np.linalg.norm(g)], atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(rotation), 1.)

    def test_scene_fusion_preserves_absolute_translation_and_rotation(self):
        times, poses, imu = scene_motion()
        obs = geometry.VisualObservations(times, poses, np.arange(len(times)), 'scene')
        result = fusion.fuse(times, imu, dict(front=obs), dict(front=np.eye(4)), self.p.fusion, self.p.zupt, self.p)
        np.testing.assert_allclose(result.T_reference_imu[:, :3, 3], poses[:, :3, 3], atol=.001)
        self.assertGreater(result.T_reference_imu[0, 0, 3], 3.)  # 没有把每段起点重新置零。
        angle = Rotation.from_matrix(result.T_reference_imu[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3]).magnitude()
        self.assertLess(float(angle.max()), .001)

    def test_camera_lever_is_not_scaled_with_map_positions(self):
        times, body, imu = scene_motion()
        T_imu_cam = geometry.transform(Rotation.from_euler('xyz', [.1, -.2, .3]).as_matrix(), [.03, -.02, .01])
        camera = body @ T_imu_cam
        raw = camera.copy(); raw[:, :3, 3] /= 3.
        obs = geometry.VisualObservations(times, raw, np.arange(len(times)), 'visual_map')
        result = geometry.metric_alignment(obs, np.linalg.inv(T_imu_cam), imu, np.zeros(3), 9.81, self.p, fusion_parameters=self.p.fusion)
        self.assertAlmostEqual(result['scale'], 3., delta=.005)
        solved = fusion.fuse(times, imu, dict(front=geometry.VisualObservations(times, camera, obs.indices, 'scene')),
                            dict(front=np.linalg.inv(T_imu_cam)), self.p.fusion, self.p.zupt, self.p)
        np.testing.assert_allclose(solved.T_reference_imu[:, :3, 3], body[:, :3, 3], atol=.001)

    def test_frozen_front_rear_placement_with_time_offset(self):
        times, rear, _ = scene_motion()
        lever = geometry.transform(Rotation.from_euler('z', .3).as_matrix(), [.04, .01, -.02])
        G = geometry.transform(Rotation.from_euler('z', .7).as_matrix(), [1., -.5, .2])
        front = np.linalg.inv(G) @ (rear @ lever)
        a = geometry.VisualObservations(times, front, np.arange(len(times)), 'metric_map')
        b = geometry.VisualObservations(times, rear, np.arange(len(times)), 'scene')
        solved, evidence = geometry.place_front(a, b, lever, self.p)
        np.testing.assert_allclose(solved, G, atol=1e-8)
        self.assertLess(evidence['position_rms_m'], 1e-7)

    def test_no_interpolation_across_tracking_loss_or_imu_extrapolation(self):
        poses = np.tile(np.eye(4), (2, 1, 1))
        obs = geometry.VisualObservations(np.array([0., .1]), poses, np.array([0, 2]), 'scene')
        sampled = fusion.sample_observations(obs, np.array([0., .05, .1]), .2)
        np.testing.assert_array_equal(sampled.indices, [0, 2])
        imu = np.array([[0, 0, 0, 0, 0, 0, 9.81], [1, 0, 0, 0, 0, 0, 9.81]], float)
        with self.assertRaisesRegex(ValueError, '覆盖'):
            list(integrate_samples(imu, -.01, .5))


class SceneWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Synthetic INSVs have no audio.
        preferences = defaults_document()
        preferences['sync']['mode'] = 'assumed_simultaneous'
        self.enterContext(patched_defaults(self.root, preferences))
        kit_root = patch.object(kit_inputs, 'KITS', self.root / 'kits')
        kit_root.start(); self.addCleanup(kit_root.stop)
        self.source = self.root / 'source'
        self.source.mkdir()
        self.scene_path = self.root / 'lab/seed/collection.yaml'
        self.recording_paths = {arm: self.source / (arm+'.insv') for arm in ARMS}
        for arm, video in self.recording_paths.items():
            video.write_bytes(arm.encode())
        self.device_pins = {f'SERIAL_{arm}': dict(calibration='test', gripper=dict(flange_camera=str(self.source / arm / 'flange_camera.json'))) for arm in ARMS}
        current_camera = patch.object(registry, 'current_camera', side_effect=lambda serial, **kwargs:
            dict(serial=serial, **{key: value for key, value in self.device_pins.get(serial, {'calibration': 'test'}).items()
                                  if key != 'gripper'}))
        current_camera.start(); self.addCleanup(current_camera.stop)
        write_yaml(self.scene_path, dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(kit='test_kit', arms=['left', 'right'], description='test'),
        ))
        self.scene = scene_inputs.read_scene(self.scene_path)
        kit = self.write_kit('test_kit', {arm: dict(serial='SERIAL_'+arm, **self.device_pins['SERIAL_'+arm]) for arm in ARMS})
        self.batch_root = self.scene.root / '20261025_001'
        write_yaml(self.batch_root / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(description='test', kit='test_kit', arms=['left', 'right']),
        ))
        self.session_path = self.batch_root / '.pipeline/manifest.yaml'
        mapping_reference = dict(self.ref('left'), **{key: value for key, value in kit['arms']['left'].items() if key != 'serial'})
        write_yaml(self.session_path, dict(schema_version=5, scene='collection.yaml',
                   mapping=dict(left=mapping_reference),
                   map=dict(version='pending', manifest_sha256='0'*64),
                   kit=kit))
        self.scene = batch_inputs.read_batch(self.session_path).scene
        self.task_root = self.batch_root / 'take_001'
        self.task_root.mkdir()
        self.episode_path = self.batch_root / '.pipeline/tasks/take_001/episode.yaml'
        write_yaml(self.episode_path, dict(schema_version=5,
                   recordings={arm: self.ref(arm) for arm in self.recording_paths}))
        self.rear_files = {}
        self.cameras = {}
        self.prepared_recordings = {}
        self.raw = {}
        for arm in ARMS:
            asset_dir = self.source / arm
            asset_dir.mkdir()
            front = json.loads(SAMPLE_CAMERA_JSON.read_text())
            data = front.get('value0') or front
            data['T_imu_cam'] = [dict(px=0., py=0., pz=0., qx=0., qy=0., qz=0., qw=1.)]
            data['cam_time_offset_ns'] = 0
            write_json(asset_dir / 'front.json', front)
            write_json(asset_dir / 'flange_camera.json', dict(units='metres', T_camera_flange=dict(R_rows=np.eye(3).tolist(), t_m=[0., 0., 0.]), status='test'))
            (asset_dir / 'mask.png').write_bytes(b'mask')
            assets = selection.CalibrationAssets(asset_dir / 'front.json', asset_dir / 'flange_camera.json', asset_dir / 'mask.png')
            selected = selection.SelectedCalibration(assets, asset_dir, 'calib-'+arm, 'SERIAL_'+arm,
                'registry', 'scene_registry', 'active', 0, geometry=json.loads(assets.flange_camera.read_text()))
            camera = CalibratedCamera('SERIAL_'+arm, selected, dict(front=calibration_assets.read_basalt(assets.camera_json)),
                dict(front=assets.camera_json, flange_camera=assets.flange_camera, mask=assets.front_mask))
            self.cameras[self.recording_paths[arm]] = camera
            times, poses, imu = scene_motion(baseline=.6 if arm == 'right' else 0.)
            raw = poses.copy(); raw[:, :3, 3] /= 2.3
            self.raw[arm] = geometry.VisualObservations(times, raw, np.arange(len(times)), 'visual_map')
            encoded = asset_dir / 'front.mp4'
            encoded.write_bytes(b'video-'+arm.encode())
            self.prepared_recordings[self.recording_paths[arm]] = PreparedRecording(camera,
                RecordingPaths(asset_dir), LensSettings({}, asset_dir / 'settings.yaml', assets.front_mask,
                                                        asset_dir / 'settings.yaml'),
                self.scene.parameters, len(times),
                (LensVideo('front', encoded, asset_dir / 'settings.yaml', None),), times, imu,
                RecordingData({}, asset_dir / 'imu.csv'))
        self.patches = [patch('umi.devices.registry.rear_path', side_effect=lambda serial, version: self.rear_files[serial]),
            patch('umi.devices.registry.pin', side_effect=lambda serial: dict(calibration='test')),
            patch('umi.scene.episode.inputs.preflight.check_episode', return_value=recording_checks.EpisodeCheckReport(passed=True)),
            patch('umi.scene.episode.inputs.prepare.select_camera', side_effect=self.select_camera),
            patch('umi.scene.episode.run.validate_engines', return_value=OrbEngine(self.root, self.root)),
            patch('umi.scene.episode.routing.validate_engines', return_value=OrbEngine(self.root, self.root)),
            patch('umi.scene.maps.build.validate_engines', return_value=OrbEngine(self.root, self.root)),
            patch('umi.scene.episode.inputs.prepare.prepare_recording', side_effect=lambda video, camera, *args, **kwargs: replace(self.prepared_recordings[video], camera=camera)),
            patch('umi.reconstruction.orb_mapping.build', side_effect=self.build),
            patch('umi.reconstruction.orb_mapping.atlas_candidates', side_effect=lambda rec, lens, *args, **kwargs: iter([(0, self.observations(rec, lens))])),
            patch('umi.reconstruction.orb_mapping.localize', side_effect=lambda rec, lens, *args, **kwargs: self.observations(rec, lens)),
            patch('umi.reconstruction.orb_mapping.export_map', return_value=dict(index=0, id=0, points=[[0., 0., 0.]], point_count=1,
                keyframes=[], bounds=None, coordinates='trajectory', alignment=dict(status='aligned', scale=2.3,
                rotation=np.eye(3).tolist(), translation=[0., 0., 0.], rmse_m=0., source='fixed_scene')))]
        for item in self.patches:
            item.start(); self.addCleanup(item.stop)

    def select_camera(self, video, scene):
        from umi.devices.gripper_assets import read_flange_camera_geometry
        camera = self.cameras[video]
        return replace(camera,
            selected=replace(camera.selected, geometry=read_flange_camera_geometry(camera.files['flange_camera'])))

    def ref(self, arm):
        video = self.recording_paths[arm]
        return dict(path=str(video), serial='SERIAL_'+arm, sha256=artifact_identity.file_hash(video))

    def write_kit(self, name, arms):
        canonical = {
            arm: dict(
                serial=arms[arm]['serial'],
                intrinsics=dict(arms[arm].get('intrinsics') or dict(front='measured', rear='factory')),
                gripper=dict(arms[arm]['gripper']),
            )
            for arm in ARMS if arm in arms
        }
        return write_kit(name, canonical)

    def build_scene(self, *, bind=False, **kwargs):
        """bind=True 把新版本绑定到批次清单；默认只绑定第一次建图。"""
        self.scene = batch_inputs.read_batch(self.session_path, overrides=getattr(self, 'scene_overrides', None)).scene
        built = map_build.build_version(self.scene, **kwargs)
        if built['status'] != 'planned':
            data = read_yaml(layout.manifest(self.session_path, 'manifest.yaml'))
            if bind or data['map']['version'] == 'pending':
                directory = self.scene.map_root / 'versions' / built['version']
                data['map'] = dict(version=built['version'], manifest_sha256=artifact_identity.file_hash(directory / 'manifest.json'))
                write_yaml(layout.manifest(self.session_path, 'manifest.yaml'), data)
        return built

    def bound_map_version(self):
        """夹具批次清单当前绑定且已发布的地图版本；尚未建图时为 None。"""
        version = read_yaml(self.session_path)['map']['version']
        return version if (self.scene.map_root / 'versions' / version).is_dir() else None

    def build(self, recording, lens, directory, **kwargs):
        directory.mkdir(parents=True)
        archive = directory / 'map.osa'
        archive.write_bytes(b'ORB atlas')
        return MapAtlas(recording.lens_video(lens), archive)

    def observations(self, recording, lens):
        arm = 'left' if recording.camera.serial.endswith('left') else 'right'
        obs = self.raw[arm]
        if lens == 'front':
            return obs
        metric = obs.T_reference_camera.copy(); metric[:, :3, 3] *= 2.3
        rear = metric @ imu_from_camera(recording.camera.measurements['rear'])
        rear[:, :3, 3] /= 2.3
        return geometry.VisualObservations(obs.imu_times_s, rear, obs.indices, 'visual_map')

    def test_compact_result_has_one_report_and_one_metadata_file(self):
        self.build_scene()
        check = recording_checks.CheckResult('initial_static', 'WARN', '开头静止质量不足')
        exposure = recording_checks.CheckResult('exposure', 'WARN', '快门变化提醒')
        report = recording_checks.EpisodeCheckReport(passed=True, videos=dict(
            left=recording_checks.RecordingCheckReport('left.insv', True, checks=[check, exposure])))
        with patch.object(recording_checks, 'check_episode', return_value=report), redirect_stderr(io.StringIO()) as terminal:
            result = workflow.run_episode(self.episode_path)
        self.assertIn('原片检查通过', terminal.getvalue())
        self.assertNotIn('左手 · 开头静止不足', terminal.getvalue())
        self.assertIn('左手 · 快门变化提醒', terminal.getvalue())
        self.assertNotIn('[日志]', terminal.getvalue())
        self.assertIn('左手 · 开头静止不足', (self.task_root / 'run.log').read_text())
        output = self.task_root / 'results'
        paths = result_paths(output)
        self.assertEqual({path.name for path in output.iterdir()}, {'report.txt', 'episode.json', 'left', 'right', 'bimanual.csv'})
        names = {str(path.relative_to(output)) for path in output.rglob('*') if path.is_file()}
        expected = {'report.txt', 'episode.json', 'bimanual.csv'} | {
            f'{arm}/{name}' for arm in ('left', 'right') for name in ('trajectory.csv', 'front.mp4')}
        self.assertEqual(names, expected)
        metadata = json.loads(paths.manifest.read_text())
        self.assertEqual(metadata['schema_version'], 9)
        self.assertTrue(metadata['coordinates']['source_map']['version'])
        self.assertEqual(result['quality']['schema_version'], 1)
        self.assertEqual(set(result['quality']['arms']), {'left', 'right'})
        self.assertIn('visual_constraint_fraction', result['quality']['arms']['left'])
        self.assertEqual(metadata['preflight']['videos']['left']['checks'][0]['status'], 'WARN')
        diagnostics = json.loads((paths.evidence / metadata['diagnostics']).read_text())
        self.assertTrue(diagnostics['cache']['task'])
        self.assertIn(diagnostics['cache']['task'][0]['status'],
                      {'reused', 'computed', 'not_applicable', 'invalidated', 'failed', 'skipped'})
        self.assertTrue((paths.evidence / diagnostics['cache']['map_manifest']).is_file())
        for arm in ('left', 'right'):
            arm_diagnostic = diagnostics['arms'][arm]
            self.assertEqual(arm_diagnostic['localization']['front']['status'], 'forward_complete')
            self.assertNotIn('frame_provenance', arm_diagnostic['fusion'])
            self.assertNotIn('localization', metadata['arm_results'][arm])
            with (paths.evidence / arm_diagnostic['frames']).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(rows)
            self.assertTrue(all(row['map_version'] and row['visual_lens'] == 'front' for row in rows))
            self.assertIn(f'devices/SERIAL_{arm}/front.json', metadata['evidence_assets'])
        self.assertTrue((paths.evidence / 'devices/SERIAL_left/mask.png').samefile(
            paths.evidence / 'devices/SERIAL_right/mask.png'))
        text = (output / 'report.txt').read_text()
        for value in ('左手：', '右手：', '最长定位缺口', '开头静止质量不足'):
            self.assertIn(value, text)
        self.assertNotIn('TCP 自身坐标', text)
        self.assertNotIn(metadata['coordinates']['frame_id'], text)
        validate_result(paths, metadata)
        self.assertEqual(set(metadata['assets']), names - {'episode.json'})
        before = {path: path.read_bytes() for path in output.rglob('*') if path.is_file()}
        reused = workflow.run_episode(self.episode_path)
        self.assertEqual(reused['status'], 'skipped')
        self.assertEqual(reused['quality'], result['quality'])
        self.assertEqual({path: path.read_bytes() for path in output.rglob('*') if path.is_file()}, before)

    def test_preflight_verbose_displays_initial_static_warning(self):
        self.build_scene()
        check = recording_checks.CheckResult('initial_static', 'WARN', '开头静止质量不足')
        report = recording_checks.EpisodeCheckReport(passed=True, videos=dict(
            left=recording_checks.RecordingCheckReport('left.insv', True, checks=[check])))
        with patch.object(recording_checks, 'check_episode', return_value=report), redirect_stderr(io.StringIO()) as terminal:
            workflow.run_episode(self.episode_path, verbose=True)
        self.assertIn('左手 · 开头静止不足（仅记录，不影响 poster_vio 求解）', terminal.getvalue())
        self.assertIn(str(self.task_root / 'run.log'), terminal.getvalue())
        self.assertNotIn('/audit/run.log', terminal.getvalue())

    def single_arm_episode(self):
        document = read_yaml(self.episode_path)
        document['recordings'] = {'right': self.ref('right')}
        collection = read_yaml(self.batch_root / 'collection.yaml')
        collection.setdefault('processing', {}).setdefault('tasks', {})['take_001'] = dict(arms=['right'])
        write_yaml(self.batch_root / 'collection.yaml', collection)
        write_yaml(self.episode_path, document)

    def local_fusion_result(self):
        times, poses, _ = scene_motion(baseline=.6)
        tracked = np.ones(len(times), dtype=bool)
        return FusedTrajectory(poses, tracked, tracked.copy(), dict(mode='independent',
            localization_fraction=1., maximum_visual_gap_s=0., actual_error='not_measured'))

    def test_single_arm_fallback_publication_viewing_and_reuse(self):
        from umi.store import runs as episodes
        self.single_arm_episode()
        self.build_scene()
        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene',
                          side_effect=fusion.SceneFusionQualityError('场景定位不足：覆盖 0.0%')) as shared, \
                patch.object(scene_reconstruction, 'reconstruct_local_fallback', return_value=self.local_fusion_result()) as local:
            result = workflow.run_episode(self.episode_path)
            self.assertEqual(result['status'], 'local_ok')
            output = Path(result['output'])
            self.assertEqual(output.name, 'local_results')
            self.assertFalse((self.task_root / 'results').exists())
            manifest = json.loads((output / 'episode.json').read_text())
            self.assertEqual(manifest['kind'], 'umi_scene_episode')
            self.assertEqual(manifest['coordinates']['scope'], 'local')
            self.assertTrue(result['frame_id'].startswith('local:'))
            self.assertIsNone(manifest['coordinates']['source_map'])
            self.assertIn('覆盖 0.0%', manifest['routing']['fallback']['shared_failure'])
            provenance.validate_assets(output.resolve(), manifest['assets'])
            self.assertEqual(read_arm_summary(output / 'right')['mode'], 'local')
            catalog = RecordingCatalog(self.scene.root)
            entry, = catalog.scan()['recordings']
            self.assertEqual(entry['status'], 'local_ok')
            self.assertEqual(entry['serial'], '独立局部轨迹')
            loaded = catalog.load(entry['id'])
            self.assertEqual(loaded['summary']['scene']['frame_id'], result['frame_id'])
            self.assertEqual(set(loaded['tracks']), {'flange', 'camera', 'imu'})
            self.assertEqual(catalog.load_map_points(entry['id'])['maps'], [])
            self.assertEqual(episodes.task_status(read_task_episode(self.episode_path, verify=False))['output'], str(output))
            self.assertEqual(workflow.run_episode(self.episode_path)['status'], 'local_skipped')
            self.assertEqual(shared.call_count, 1)
            self.assertEqual(local.call_count, 1)
            retried = workflow.run_episode(self.episode_path, force=True)
            self.assertEqual(shared.call_count, 2)
            self.assertNotEqual(retried['frame_id'], result['frame_id'])
        text = workflow.format_batch_summary([dict(path=str(self.episode_path), **result)])
        self.assertIn('局部成功', text)
        self.assertIn('局部回退 1', text)
        self.assertIn('本任务的独立局部坐标', text)

    def test_quality_failure_never_falls_back_for_bimanual_task(self):
        self.build_scene()
        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene',
                          side_effect=fusion.SceneFusionQualityError('场景定位不足')), \
                patch.object(scene_reconstruction, 'reconstruct_local_fallback') as local:
            with self.assertRaisesRegex(fusion.SceneFusionQualityError, '场景定位不足'):
                workflow.run_episode(self.episode_path)
            local.assert_not_called()
        self.assertFalse((self.task_root / 'local_results').exists())

    def test_single_arm_generic_error_does_not_trigger_fallback(self):
        self.single_arm_episode()
        self.build_scene()
        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=ValueError('损坏的输入')), \
                patch.object(scene_reconstruction, 'reconstruct_local_fallback') as local:
            with self.assertRaisesRegex(ValueError, '损坏的输入'):
                workflow.run_episode(self.episode_path)
            local.assert_not_called()

    def test_local_fallback_publishes_track_with_invalid_tag_distance_flagged(self):
        from umi.perception.gripper import distance as tag_distance
        from umi.perception.gripper.distance import TagDistanceResult, TagDistanceSeries
        self.single_arm_episode()
        self.build_scene()
        video = self.recording_paths['right']
        camera = self.cameras[video]
        sizes = dict(tag_sizes_mm={'0': 6., '1': 6.}, closed_mm=35., open_mm=96.)
        path = camera.files['front'].parent / 'tags.json'
        write_json(path, sizes)
        self.cameras[video] = replace(camera, files=dict(camera.files, tag_distance=path),
                                     tag_distance_measurement=sizes)

        def measure(request, cache, **kwargs):
            times = request.video_times_s + request.episode_offset_s
            return TagDistanceResult(TagDistanceSeries(times, np.full(len(times), 50.),
                np.full(len(times), 'two_tags')), dict(valid_fraction=1., **sizes))

        def missing(request, cache, **kwargs):
            self.assertFalse(kwargs['strict'])
            times = request.video_times_s + request.episode_offset_s
            return TagDistanceResult(TagDistanceSeries(times, np.full(len(times), np.nan),
                np.full(len(times), 'missing')), dict(valid_fraction=0., rows=len(times), acceptance=dict(
                    valid_rows=0, minimum_valid_fraction=.5, longest_missing_frames=len(times),
                    maximum_missing_frames=15, longest_missing_interval_s=[0., 7.8], passed=False)))

        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene',
                          side_effect=fusion.SceneFusionQualityError('覆盖不足')), \
                patch.object(scene_reconstruction, 'reconstruct_local_fallback', return_value=self.local_fusion_result()), \
                patch.object(tag_distance, 'measure_tag_distances', side_effect=measure) as process, \
                patch('umi.perception.video.decode.VideoDecode.run', return_value=[]):
            result = workflow.run_episode(self.episode_path)
            output = Path(result['output'])
            first = output.resolve()
            with (output / 'right/trajectory.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['tag_distance_mm'], '50.000000')
            process.assert_called_once()
            process.side_effect = missing
            changed = workflow.run_episode(self.episode_path, force=True)
            self.assertEqual(changed['status'], 'local_ok')
            self.assertNotEqual(output.resolve(), first)
            self.assertFalse(changed['quality']['arms']['right']['tag_distance']['passed'])
            with (output / 'right/trajectory.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual((row['tag_distance_mm'], row['tag_distance_valid']), ('', '0'))
            self.assertFalse((self.task_root / 'results').exists())

    def test_fallback_and_double_failure_preserve_previous_shared_result(self):
        self.single_arm_episode()
        self.build_scene()
        with patch.object(scene_reconstruction, 'reconstruct_local_fallback') as local:
            shared_result = workflow.run_episode(self.episode_path)
            local.assert_not_called()
        shared_output = Path(shared_result['output']).resolve()
        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene',
                          side_effect=fusion.SceneFusionQualityError('覆盖不足')), \
                patch.object(scene_reconstruction, 'reconstruct_local_fallback', return_value=self.local_fusion_result()) as local:
            result = workflow.run_episode(self.episode_path, force=True)
            local_output = Path(result['output']).resolve()
            self.assertEqual(Path(shared_result['output']).resolve(), shared_output)
            self.assertEqual(workflow.run_episode(self.episode_path)['status'], 'local_skipped')
            local.side_effect = ValueError('重力初始化不稳定')
            with self.assertRaisesRegex(ValueError, '共享场景失败：覆盖不足；独立回退失败：重力初始化不稳定'):
                workflow.run_episode(self.episode_path, force=True)
            self.assertEqual(Path(shared_result['output']).resolve(), shared_output)
            self.assertEqual(Path(result['output']).resolve(), local_output)
            failures = list((layout.metadata(self.task_root, 'runs')).glob('*/evidence/error.json'))
            self.assertEqual(len(failures), 1)
            reason = json.loads(failures[0].read_text())['reason']
            self.assertIn('覆盖不足', reason)
            self.assertIn('重力初始化不稳定', reason)

    def test_current_scene_results_remain_readable_and_reusable_without_rewriting(self):
        self.build_scene()
        workflow.run_episode(self.episode_path)
        output = self.task_root / 'results'
        expected = {arm: (read_arm_summary(output / arm), read_arm_settings(output / arm)) for arm in ('left', 'right')}
        before = {path: path.read_bytes() for path in output.rglob('*') if path.is_file()}
        self.assertEqual(workflow.run_episode(self.episode_path)['status'], 'skipped')
        for arm, (summary, settings) in expected.items():
            self.assertEqual(read_arm_summary(output / arm), summary)
            self.assertEqual(read_arm_settings(output / arm), settings)
        catalog = RecordingCatalog(self.scene.root)
        key = catalog.scan()['recordings'][0]['id']
        self.assertIn('camera', catalog.load(key)['tracks'])
        self.assertEqual(catalog.load_map_points(key)['kind'], 'umi_map_view')
        self.assertEqual({path: path.read_bytes() for path in output.rglob('*') if path.is_file()}, before)

    def test_skip_preflight_is_recorded_in_compact_metadata(self):
        self.build_scene()
        workflow.run_episode(self.episode_path, check_recordings=False)
        output = self.task_root / 'results'
        self.assertIsNone(json.loads((output / 'episode.json').read_text())['preflight'])
        self.assertIn('原片检查：跳过', (output / 'report.txt').read_text())

    def test_dual_scene_builds_three_maps_and_keeps_both_hands_in_rear_frame(self):
        data = read_yaml(self.scene_path)
        data.update(mode='dual')
        rear_transform = geometry.transform(Rotation.from_euler('y', np.pi).as_matrix(), [0., 0., -.03])
        for video, camera in list(self.cameras.items()):
            rear_file = camera.files['front'].parent / 'rear.json'
            measured = json.loads(camera.files['front'].read_text())
            payload = measured.get('value0') or measured
            q = Rotation.from_matrix(rear_transform[:3, :3]).as_quat()
            payload['T_imu_cam'] = [dict(px=0., py=0., pz=-.03, qx=float(q[0]), qy=float(q[1]), qz=float(q[2]), qw=float(q[3]))]
            measured.update(kind='umi_rear_calibration', camera_serial=camera.serial, lens='rear', validation=dict(verdict='PASS'))
            write_json(rear_file, measured)
            self.device_pins[camera.serial]['rear_calibration'] = 'rear_test'
            self.rear_files[camera.serial] = rear_file
            camera = replace(camera, measurements=dict(camera.measurements, rear=calibration_assets.read_basalt(rear_file)),
                             files=dict(camera.files, rear=rear_file))
            self.cameras[video] = camera
            rec = self.prepared_recordings[video]
            rear_video = LensVideo('rear', rec.lens_videos[0].path, rec.lens_videos[0].settings, None)
            self.prepared_recordings[video] = replace(rec, camera=camera, lens_videos=(*rec.lens_videos, rear_video))
        write_yaml(self.scene_path, data)
        session_data = read_yaml(layout.manifest(self.session_path, 'manifest.yaml'))
        session_data['mapping'] = {arm: self.ref(arm) for arm in self.recording_paths}
        session_data['kit'] = self.write_kit('test_kit', {arm:dict(serial='SERIAL_'+arm,**self.device_pins['SERIAL_'+arm]) for arm in ARMS})
        write_yaml(self.session_path, session_data)
        built = self.build_scene()
        _, manifest = map_repository.load_published(batch_inputs.read_batch(self.session_path).scene)
        self.assertEqual(set(manifest['maps']), {'shared_rear', 'left_front', 'right_front'})
        self.assertEqual(slam.build.call_count, 3)
        result = workflow.run_episode(self.episode_path)
        self.assertEqual(result['frame_id'], built['frame_id'])
        with (self.task_root / 'results/bimanual.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        separation = [np.linalg.norm([float(row['right_'+axis])-float(row['left_'+axis]) for axis in 'xyz']) for row in rows]
        np.testing.assert_allclose(separation, .6, atol=.003)

        # A task with only a front camera prepared can select a published dual map.
        collection = self.batch_root / 'collection.yaml'
        settings = read_yaml(collection)
        processing = settings.setdefault('processing', {})
        processing['backend'] = dict(mode='auto', auto_order=['scene_map'])
        processing.setdefault('map', {})['version'] = built['version']
        write_yaml(collection, settings)
        session_data = read_yaml(self.session_path)
        del session_data['mapping']
        write_yaml(self.session_path, session_data)

        def select_for_mode(video, scene):
            camera = self.select_camera(video, scene)
            if scene.mode == 'dual':
                return camera
            return replace(camera, measurements={'front': camera.measurements['front']},
                           files={key: path for key, path in camera.files.items() if key != 'rear'})

        with patch('umi.scene.episode.inputs.prepare.select_camera', side_effect=select_for_mode):
            result = workflow.run_episode(self.episode_path)
            self.assertEqual(result['frame_id'], built['frame_id'])
            self.assertEqual(workflow.run_episode(self.episode_path)['status'], 'skipped')

    def test_rear_calibration_requires_matching_serial_lens_and_verdict(self):
        camera = self.cameras[self.recording_paths['left']]
        rear = self.source / 'unverified.json'
        content = json.loads(camera.files['front'].read_text())
        record = dict(serial=camera.serial, status='active', json=str(camera.files['front']),
            dir=str(camera.selected.directory), id='test', source='registry', cam_time_offset_ns=0,
            measurement=camera.measurements['front'])
        scene = replace(self.scene, mode='dual', rear_calibrations={camera.serial: rear})
        with patch('umi.devices.registry.read_insv_serial', return_value=camera.serial), patch('umi.devices.registry.get', return_value=record):
            write_json(rear, content)
            with self.assertRaisesRegex(ValueError, 'camera_serial'):
                select_camera(self.recording_paths['left'], scene)
            content.update(camera_serial=camera.serial, lens='rear')
            write_json(rear, content)
            with self.assertRaisesRegex(ValueError, '缺少通过验收'):
                select_camera(self.recording_paths['left'], scene)
            content.update(kind='umi_rear_calibration', validation=dict(verdict='PASS'))
            write_json(rear, content)
            selected = select_camera(self.recording_paths['left'], scene)
            self.assertIn('rear', selected.measurements)
            shared = replace(scene, mode='shared_front')
            selected = select_camera(self.recording_paths['left'], shared)
            self.assertIn('rear', selected.measurements)
            self.assertEqual(shared.localization_lenses('left'), ('front',))
            content['validation']['verdict'] = 'FAIL'
            write_json(rear, content)
            with self.assertRaisesRegex(ValueError, '缺少通过验收'):
                select_camera(self.recording_paths['left'], shared)

    def test_single_arm_solver_places_both_lenses_before_fusion_and_uses_local_imu_clock(self):
        episode = episode_inputs.read_episode(self.episode_path)
        episode = replace(episode, session=replace(episode.session, scene=replace(episode.scene, mode='dual')))
        recording = self.prepared_recordings[self.recording_paths['right']]
        front = dict(recording.camera.measurements['front'], p=[.03, -.02, .01], cam_time_offset_ns=10000000)
        rear = dict(front, p=[-.02, .01, 0.], cam_time_offset_ns=-20000000)
        camera = replace(recording.camera, measurements=dict(front=front, rear=rear))
        recording = replace(recording, camera=camera)
        placement = dict(scale=2.3, T_scene_metric_map=geometry.transform(
            Rotation.from_euler('z', .4).as_matrix(), [4., -2., 1.]).tolist())
        manifest = dict(version='fixed', maps={
            'right_front': dict(archive='front.osa', index=2, placement=placement),
            'shared_rear': dict(archive='rear.osa', index=3, placement=placement)})
        front_obs = self.raw['right']
        rear_obs = replace(front_obs, imu_times_s=front_obs.imu_times_s-.02)
        sentinel = FusedTrajectory(np.zeros((0, 4, 4)), np.zeros(0, bool), np.zeros(0, bool), {})
        with patch.object(scene_reconstruction, 'localize_with_cache', side_effect=[front_obs, rear_obs]) as localize, patch.object(fusion, 'fuse', return_value=sentinel) as fuse:
            from umi.scene.episode.backend_inputs import scene_map_input
            from umi.scene.episode.inputs.prepare import EpisodeInputs

            inputs = scene_map_input(EpisodeInputs(episode, {'right': recording}, {}, self.root, None, None, None))
            solved = scene_reconstruction.reconstruct_arm_in_scene(inputs, 'right', recording, self.root, manifest)
        self.assertIs(solved.trajectory.T_reference_imu, sentinel.T_reference_imu)
        self.assertIsNone(solved.poster_inputs)
        self.assertEqual([(call.args[3], call.args[4], call.args[5]) for call in localize.call_args_list],
                         [('front', self.root/'front.osa', 2), ('rear', self.root/'rear.osa', 3)])
        times, imu, observations, extrinsics, inertial, zupt, map_parameters = fuse.call_args.args
        np.testing.assert_allclose(times, recording.video_times_s+.01)
        self.assertIs(imu, recording.imu)
        rigid = np.asarray(placement['T_scene_metric_map'])
        expected_positions = 2.3*front_obs.T_reference_camera[:, :3, 3] @ rigid[:3, :3].T+rigid[:3, 3]
        for lens, measured in camera.measurements.items():
            np.testing.assert_allclose(observations[lens].T_reference_camera[:, :3, 3], expected_positions)
            np.testing.assert_allclose(extrinsics[lens][:3, 3], -np.asarray(measured['p']))
        np.testing.assert_array_equal(observations['rear'].imu_times_s, rear_obs.imu_times_s)
        scene_params = episode.scene.parameters
        self.assertEqual(inertial, scene_params.fusion)
        self.assertEqual(zupt, scene_params.zupt)
        self.assertEqual(map_parameters, scene_params)

    def test_shared_front_keeps_rear_calibration_without_localizing_it(self):
        for video, camera in self.cameras.items():
            self.cameras[video] = replace(camera, measurements=dict(camera.measurements,
                rear=camera.measurements['front']), files=dict(camera.files, rear=camera.files['front']))
        built = self.build_scene()
        manifest = json.loads((self.scene.map_root / 'versions' / built['version'] / 'manifest.json').read_text())
        self.assertEqual(set(manifest['maps']), {'shared_front'})
        with patch.object(scene_reconstruction, 'localize_with_cache', wraps=scene_reconstruction.localize_with_cache) as localize:
            result = workflow.run_episode(self.episode_path)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual([call.args[3] for call in localize.call_args_list], ['front', 'front'])
        summary = read_arm_summary(self.task_root / 'results/left')
        settings = read_arm_settings(self.task_root / 'results/left')
        self.assertFalse(settings['frame_geometry']['rear_lens']['used'])
        self.assertIn('rear', settings['measurements'])
        self.assertEqual(summary['fusion']['actual_error'], 'not_measured')

    def test_flange_extrinsic_is_written_with_bimanual_results(self):
        sample_payload = {
            'status': 'MEASURED_HAND_EYE',
            'units': 'metres',
            'arm': 'right',
            'flange_link': 'arm_r_end_link',
            'T_camera_flange': {
                'R_rows': np.eye(3).tolist(),
                't_m': [0.0004, 0.0758, -0.0477],
            },
        }
        raw_bytes = json.dumps(sample_payload).encode('utf-8')
        for camera in self.cameras.values():
            camera.files['flange_camera'].write_bytes(raw_bytes)
        self.build_scene()
        self.assertEqual(workflow.run_episode(self.episode_path)['status'], 'ok')
        output = self.task_root / 'results'
        metadata = json.loads((output / 'episode.json').read_text())
        for arm in ('left', 'right'):
            flange_frame = metadata['flange_frames'][arm]
            self.assertEqual(flange_frame['flange_link'], 'arm_r_end_link')
            settings = read_arm_settings(output / arm)
            self.assertEqual(settings['flange_frame'], flange_frame)
            self.assertEqual(settings['T_camera_flange'], sample_payload['T_camera_flange'])

    def test_multitask_bimanual_metric_world_and_reuse(self):
        built = self.build_scene()
        self.assertEqual(built['status'], 'ok')
        self.assertEqual(self.build_scene()['status'], 'skipped')
        first = workflow.run_episode(self.episode_path)
        output = self.task_root / 'results'
        metadata = json.loads((output / 'episode.json').read_text())
        self.assertEqual(metadata['coordinates']['frame_id'], built['frame_id'])
        self.assertEqual(workflow.run_episode(self.episode_path)['status'], 'skipped')
        shared_map = self.scene.map_root / 'versions' / built['version'] / 'map.json'
        for arm in ('left', 'right'):
            self.assertFalse((output / arm / 'details/map.json').exists())
            summary = read_arm_summary(output / arm)
            self.assertEqual(summary['flange_frame']['status'], 'test')
            self.assertEqual(metadata['flange_frames'][arm], summary['flange_frame'])
            self.assertEqual((output / arm / summary['map']['path']).resolve(), shared_map)
            self.assertEqual(summary['map']['sha256'], artifact_identity.file_hash(shared_map))
        with (output / 'bimanual.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        gaps = [np.linalg.norm([float(row['right_'+axis])-float(row['left_'+axis]) for axis in 'xyz']) for row in rows]
        np.testing.assert_allclose(gaps, .6, atol=.002)
        left = np.array(list(pose_rows(output / 'left/trajectory.csv')), dtype=float)
        self.assertGreater(left[0, 1], 2.)
        self.assertGreater(left[0, 0], .09)
        # 同场景第二个任务沿用原地图，原始 .osa 哈希和版本始终不变。
        second_path = self.batch_root / '.pipeline/tasks/take_002/episode.yaml'
        layout.owner(second_path).mkdir(exist_ok=True)
        write_yaml(second_path, read_yaml(self.episode_path))
        second = workflow.run_episode(second_path)
        self.assertEqual(first['frame_id'], second['frame_id'])
        self.assertEqual(read_yaml(self.session_path)['map']['version'], built['version'])
        slam.build.assert_called_once()
        # 只读查看器在同一时间轴中返回双手；offset 不能在裁到共同时间时被重置。
        catalog = RecordingCatalog(self.scene.root)
        entries = catalog.scan()['recordings']
        self.assertEqual(len(entries), 2)
        loaded = catalog.load(entries[0]['id'])
        self.assertEqual(loaded['primary_arm'], 'left')
        self.assertIsNotNone(loaded['companion'])
        self.assertEqual(loaded['video_time_offset_s'], 0.)
        self.assertGreater(loaded['times'][0], .09)
        self.assertEqual(loaded['companion']['video_time_offset_s'], 0.)
        self.assertTrue(all(frame['constraint'] == 'full' for frame in loaded['frames']))
        self.assertAlmostEqual(np.linalg.norm(np.array(loaded['companion_tracks']['flange']['position'][5])-
                                             loaded['tracks']['flange']['position'][5]), .6, delta=.002)
        playback = catalog.playback(entries[0]['id'])
        self.assertNotIn('episode', playback)
        self.assertNotIn('tracks', playback['companion'])
        self.assertEqual(playback['tracks'], loaded['tracks'])
        self.assertEqual(playback['companion_tracks'], loaded['companion_tracks'])
        self.assertEqual(playback['companion']['times'], loaded['companion']['times'])
        self.assertEqual(catalog.details(entries[0]['id'])['episode'], loaded['episode'])
        self.assertEqual(catalog.load_map_points(entries[0]['id']), json.loads(shared_map.read_text()))
        direct = RecordingCatalog(output)
        self.assertEqual(direct.load_map_points(direct.scan()['recordings'][0]['id']), json.loads(shared_map.read_text()))

    def test_map_version_contains_build_time_and_forced_builds_are_distinct(self):
        with patch('umi.scene.maps.build.datetime') as clock:
            clock.now.return_value = datetime(2026, 10, 25, 15, 30, 0)
            first = self.build_scene()
            self.assertRegex(first['version'], r'^20261025_153000-[0-9a-f]{8}$')
            map_dir, manifest = map_repository.load_published(self.scene)
            self.assertEqual(map_dir.name, first['version'])
            self.assertEqual(manifest['frame_id'], f'lab/{first["version"]}')
            self.assertEqual(manifest['cross_epoch_alignment']['status'], 'not_assumed')
            self.assertEqual(self.build_scene()['version'], first['version'])
            second = self.build_scene(force=True)
        self.assertNotEqual(second['version'], first['version'])
        self.assertEqual(second['version'].rsplit('-', 1)[0], first['version'].rsplit('-', 1)[0])
        # 新版本发布不改变批次已固定的地图。
        episode, _, manifest = map_lifecycle_binding.bind_map(episode_inputs.read_episode(self.episode_path), None, dry_run=True)
        self.assertEqual(episode.session.map_version, first['version'])
        self.assertEqual(manifest['version'], first['version'])

    def test_existing_map_versions_with_fingerprint_remain_usable(self):
        self.build_scene()
        for old_version in ('f4991ea43a3a-65d192ef', '20261025_153000-f4991ea43a3a-65d192ef'):
            with self.subTest(version=old_version):
                map_dir, manifest = map_repository.load_published(self.scene)
                old_dir = map_dir.with_name(old_version)
                map_dir.rename(old_dir)
                manifest.update(version=old_version, frame_id=f'lab/{old_version}')
                write_json(old_dir / 'manifest.json', manifest)
                pointer = dict(version=old_version, manifest_sha256=artifact_identity.file_hash(old_dir / 'manifest.json'))
                session = read_yaml(self.session_path)
                session['map'] = pointer
                write_yaml(self.session_path, session)
                self.assertEqual(map_repository.load_published(self.scene)[0], old_dir)
                self.assertEqual(self.build_scene()['version'], old_version)
                episode, _, manifest = map_lifecycle_binding.bind_map(episode_inputs.read_episode(self.episode_path), None, dry_run=True)
                self.assertEqual(episode.session.map_version, old_version)
                self.assertEqual(manifest['version'], old_version)

    def test_map_manifest_has_one_definition_and_reads_existing_duplicate(self):
        built = self.build_scene()
        map_dir, manifest = map_repository.load_published(self.scene, check_definition=True)
        self.assertNotIn('definition', manifest)
        self.assertEqual(manifest['inputs']['definition'], map_repository.definition(self.scene))
        # 旧清单两处都存了配置；读取仍使用已有的 inputs.definition，无需改写旧文件。
        manifest['definition'] = manifest['inputs']['definition']
        write_json(map_dir / 'manifest.json', manifest)
        session = read_yaml(self.session_path)
        session['map'] = dict(version=built['version'], manifest_sha256=artifact_identity.file_hash(map_dir / 'manifest.json'))
        write_yaml(self.session_path, session)
        self.assertEqual(map_repository.load_published(self.scene, check_definition=True)[1], manifest)
        self.assertEqual(self.build_scene()['status'], 'skipped')

    def test_map_definition_tracks_scene_map_thresholds_and_ignores_shared_alignment_std(self):
        original = map_repository.definition(self.scene)
        shared_tuned = replace(self.scene, parameters=self.scene.parameters.with_overrides({
            'alignment.maximum_relative_scale_std': .7}))
        self.assertEqual(map_repository.definition(shared_tuned), original)
        self.assertNotEqual(map_repository.definition(replace(self.scene, parameters=self.scene.parameters.with_overrides({
            'scene_map.mapping_alignment.maximum_scale_relative_std': .1}))), original)

    def test_map_version_rejects_path_characters(self):
        for version in ('../abcdef', '/abcdef', 'abcdef/123456', 'abcdef\\123456', '', 'abc def', 'abc\n'):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, '场景版本指针无效'):
                map_repository.load_published(self.scene, version=version)

    def test_failed_run_preserves_success_and_rejects_tampered_map(self):
        self.build_scene()
        workflow.run_episode(self.episode_path)
        output = self.task_root / 'results'
        previous = output.resolve()
        with patch('umi.reconstruction.estimation.fixed_map.fusion.fuse', side_effect=ValueError('failed fusion')):
            with self.assertRaisesRegex(ValueError, 'failed fusion'):
                workflow.run_episode(self.episode_path, force=True)
        self.assertEqual(output.resolve(), previous)
        self.assertEqual(json.loads((output / 'episode.json').read_text())['status'], 'ok')
        current_dir, _ = map_repository.load_published(self.scene)
        (current_dir / 'maps/shared_front/map.osa').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, '内容已变'):
            workflow.run_episode(self.episode_path)

    def test_published_result_survives_attempt_state_write_failure(self):
        from umi.store import runs as episodes

        self.build_scene()
        output = self.task_root / 'results'
        with patch.object(episodes, 'record_attempt', side_effect=OSError('state write failed')):
            with self.assertRaisesRegex(OSError, 'state write failed'):
                workflow.run_episode(self.episode_path)
        self.assertTrue(output.is_symlink())
        self.assertEqual(json.loads((output / 'episode.json').read_text())['status'], 'ok')
        self.assertFalse((output / 'error.json').exists())
        target = output.resolve()
        self.assertEqual(workflow.run_episode(self.episode_path)['status'], 'skipped')
        self.assertEqual(output.resolve(), target)
        state = layout.read_state(self.task_root)
        self.assertEqual(state['attempt']['status'], 'skipped')
        self.assertEqual(state['published_run'], state['attempt']['run'])

    def test_missing_arm_dry_run_and_scene_parameters(self):
        data = read_yaml(self.episode_path)
        data['recordings'].pop('right')
        write_yaml(self.episode_path, data)
        with self.assertRaisesRegex(ValueError, '录像不完整'):
            workflow.run_episode(self.episode_path, dry_run=True)
        result = self.build_scene(dry_run=True)
        self.assertEqual(result['status'], 'planned')
        self.assertFalse((self.scene.root / 'maps').exists())
        from umi.config.reconstruction import load_reconstruction
        override = self.root / 'bad.yaml'
        write_yaml(override, dict(recording_pairing=dict(start_tolerance_s=True)))
        with self.assertRaisesRegex(ValueError, r'recording_pairing\.start_tolerance_s'):
            load_reconstruction(override)
        write_yaml(override, dict(recording_pairing=dict(typo=1)))
        with self.assertRaisesRegex(ValueError, '未知'):
            load_reconstruction(override)

    def test_scene_parameter_changes_require_explicit_build(self):
        first = self.build_scene()
        expert = self.root / 'scene-expert.yaml'
        write_yaml(expert, dict(scene_map=dict(mapping_placement=dict(position_sigma_m=.02))))
        overrides = SceneOverrides.load(expert)
        changed_scene = batch_inputs.read_batch(self.session_path, overrides=overrides).scene
        with self.assertRaisesRegex(ValueError, '建图配置已变化'):
            map_repository.load_published(changed_scene, check_definition=True)
        self.assertEqual(workflow.run_episode(self.episode_path, overrides=overrides)['frame_id'], first['frame_id'])
        second = map_build.build_version(changed_scene)
        self.assertNotEqual(first['frame_id'], second['frame_id'])
        manifest_path = layout.manifest(self.session_path, 'manifest.yaml')
        manifest = read_yaml(manifest_path)
        directory = changed_scene.map_root / 'versions' / second['version']
        manifest['map'] = dict(version=second['version'],
                               manifest_sha256=artifact_identity.file_hash(directory / 'manifest.json'))
        write_yaml(manifest_path, manifest)
        write_yaml(expert, dict(scene_map=dict(mapping_placement=dict(position_sigma_m=.02)),
                                recording_pairing=dict(start_tolerance_s=3.)))
        changed_scene = batch_inputs.read_batch(self.session_path, overrides=SceneOverrides.load(expert)).scene
        _, map_manifest = map_repository.load_published(changed_scene)
        self.assertEqual(map_manifest['version'], second['version'])

    def test_device_swapping_across_scenes_without_rebuilding_map(self):
        built = self.build_scene()
        self.assertEqual(built['status'], 'ok')
        swapped_video = self.source / 'swapped_right.insv'
        swapped_video.write_bytes(b'swapped_right_content')
        swapped_serial = 'SERIAL_swapped'
        cam_right = self.cameras[self.recording_paths['right']]
        swapped_cam = replace(cam_right, serial=swapped_serial)
        self.cameras[swapped_video] = swapped_cam
        self.prepared_recordings[swapped_video] = replace(self.prepared_recordings[self.recording_paths['right']], camera=swapped_cam)

        swapped_episode_path = self.batch_root / '.pipeline/tasks/take_swapped/episode.yaml'
        ep_data = read_yaml(self.episode_path)
        ep_data['recordings']['right'] = dict(path=str(swapped_video), serial=swapped_serial, sha256=artifact_identity.file_hash(swapped_video))
        layout.owner(swapped_episode_path).mkdir(exist_ok=True)
        write_yaml(swapped_episode_path, ep_data)

        # 换设备先在采集清单中固定新的套件配置，再复用地图。
        session_data=read_yaml(self.session_path)
        arms = batch_inputs.read_batch(self.session_path).kit['arms']
        arms['right']['serial'] = swapped_serial
        session_data['kit'] = self.write_kit('test_kit', arms)
        write_yaml(self.session_path,session_data)
        res = workflow.run_episode(swapped_episode_path)
        self.assertEqual(res['frame_id'], built['frame_id'])

    def test_viewer_rejects_different_frames_and_path_escape(self):
        self.build_scene()
        workflow.run_episode(self.episode_path)
        output = self.task_root / 'results'
        metadata = json.loads((output / 'episode.json').read_text())
        catalog = RecordingCatalog(self.scene.root)
        key = catalog.scan()['recordings'][0]['id']
        with self.subTest('坐标与来源地图不一致'):
            coordinates = dict(metadata['coordinates'], frame_id='other-frame')
            write_json(output / 'episode.json', dict(metadata, coordinates=coordinates))
            self.assertEqual(catalog.scan()['recordings'], [])
        with self.subTest('手轨迹路径越界'):
            arms = dict(metadata['arms'], right='../../../../')
            write_json(output / 'episode.json', dict(metadata, arms=arms))
            self.assertEqual(catalog.scan()['recordings'], [])
        write_json(output / 'episode.json', metadata)
        self.assertEqual(catalog.scan()['recordings'][0]['id'], key)


    def test_batch_episodes_concurrent_execution_and_resume(self):
        built = self.build_scene()
        ep1 = self.episode_path
        ep2 = self.batch_root / '.pipeline/tasks/take_002/episode.yaml'
        ep3 = self.batch_root / '.pipeline/tasks/take_003/episode.yaml'
        layout.owner(ep2).mkdir(exist_ok=True)
        write_yaml(ep2, read_yaml(ep1))
        layout.owner(ep3).mkdir(exist_ok=True)
        write_yaml(ep3, read_yaml(ep1))

        # 并发 2 个 workers 批量运行
        results = workflow.run_episodes([ep1, ep2, ep3], jobs=2)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r['status'] == 'ok' for r in results))
        self.assertTrue(all(r['frame_id'] == built['frame_id'] for r in results))

        # 再次运行，自动跳过（断点续跑）
        resumed = workflow.run_episodes([ep1, ep2, ep3], jobs=2)
        self.assertEqual(len(resumed), 3)
        self.assertTrue(all(r['status'] == 'skipped' for r in resumed))

    def test_batch_episodes_resilient_to_partial_failure(self):
        self.build_scene()
        ep1 = self.episode_path
        ep_bad = self.batch_root / '.pipeline/tasks/take_bad/episode.yaml'
        bad_data = read_yaml(ep1)
        bad_data['recordings'].pop('right')
        write_yaml(ep_bad, bad_data)

        results = workflow.run_episodes([ep1, ep_bad], jobs=2)
        self.assertEqual(len(results), 2)
        by_name = {r['name']: r for r in results}
        self.assertEqual(by_name['take_001']['status'], 'ok')
        self.assertEqual(by_name['take_bad']['status'], 'failed')
        self.assertIn('录像不完整', by_name['take_bad']['error'])

    def test_compact_batch_progress_keeps_complete_task_logs(self):
        self.build_scene()
        self._register_second_task()
        second = self.batch_root / 'take_002'
        paths = [self.episode_path, layout.metadata(second, 'episode.yaml')]
        with redirect_stderr(io.StringIO()) as terminal:
            results = workflow.run_episodes(paths, jobs=2)
        self.assertEqual([result['status'] for result in results], ['ok', 'ok'])
        self.assertNotIn('[1/3]', terminal.getvalue())
        self.assertNotIn('[2/3]', terminal.getvalue())
        self.assertEqual(terminal.getvalue().count('[总进度]'), 2)
        self.assertIn('/2 · 20261025_001/take_001 · 成功 · scene_map', terminal.getvalue())
        self.assertIn('视觉最低', terminal.getvalue())
        for task in (self.task_root, second):
            audit = (task / 'run.log').read_text()
            for value in ('原片检查通过', '[1/3]', '[2/3]', '轨迹已发布'):
                self.assertIn(value, audit)

        with redirect_stderr(io.StringIO()) as verbose:
            workflow.run_episodes(paths, jobs=2, force=True, verbose=True)
        self.assertIn('[1/3]', verbose.getvalue())
        self.assertIn('[2/3]', verbose.getvalue())

    def test_failed_task_prints_public_log_after_recording_diagnostic(self):
        self.build_scene()
        failure = ValueError('测试轨迹失败')
        with patch('umi.scene.episode.run.routing.choose', side_effect=failure), redirect_stderr(io.StringIO()) as terminal:
            results = workflow.run_episodes([self.episode_path])
        self.assertEqual(results[0]['status'], 'failed')
        log = self.task_root / 'run.log'
        self.assertIn(f'测试轨迹失败 · 日志 {log}', terminal.getvalue())
        self.assertNotIn('/audit/run.log', terminal.getvalue())
        self.assertIn('测试轨迹失败 · 日志 ', log.read_text())
        self.assertIn('/audit/run.log', log.read_text())

    def test_batch_summary_formatting(self):
        summaries = [
            dict(name='take_001', path='/p/.pipeline/tasks/take_001/episode.yaml', status='ok', common_interval_s=(0.5, 12.85),
                 quality=dict(arms=dict(left=dict(visual_constraint_fraction=.95, longest_visual_gap_s=.12))), output='/out/1'),
            dict(name='take_002', path='/p/.pipeline/tasks/take_002/episode.yaml', status='skipped',
                 quality=dict(common_interval_s=(1, 13)), output='/out/2'),
            dict(name='take_003', path='/p/.pipeline/tasks/take_003/episode.yaml', status='failed', error='快门过慢'),
            dict(name='take_004', path='/p/.pipeline/tasks/take_004/episode.yaml', status='planned', output='/out/4'),
        ]
        text = workflow.format_batch_summary(summaries)
        self.assertIn('take_001', text)
        self.assertIn('12.35s', text)
        self.assertIn('左手  视觉 95.0% · 定位缺口 0.12s', text)
        self.assertIn('take_002 · 复用 · 有效 12.00s\n    结果  /out/2', text)
        self.assertIn('快门过慢', text)
        self.assertIn('共 4 项 · 成功 1 · 复用 1 · 失败 1 · 预览 1', text)

    def test_large_batch_summary_folds_normal_tasks_and_links_reports(self):
        batch = self.batch_root
        report = batch / 'summary.txt'
        layout.metadata(batch, 'summary.txt').write_text('报告')
        report.symlink_to('.pipeline/summary.txt')
        log = self.task_root / 'run.log'
        log.write_text('诊断')
        normal = [dict(name=f'take_{index:03}', status='skipped') for index in range(4, 17)]
        failed = dict(name='take_001', path=str(self.episode_path), status='failed', error='测试失败')
        fallback = dict(name='take_002', status='local_ok', backend='independent', fallback=True)
        quality = dict(arms=dict(right=dict(environment_poster_rms_px=1.05, longest_position_support_gap_s=.8,
                                            tag_distance=dict(passed=False, valid_fraction=.7))))
        measurement = dict(name='take_003', status='ok', backend='poster_vio', quality=quality)
        items = [*normal, failed, fallback, measurement]
        report_paths = workflow.discover_batch_summary_paths([*items, dict(path=str(batch), status='failed')])
        self.assertEqual(report_paths, [report])

        text = workflow.format_batch_summary(items, summary_paths=report_paths)
        for entry in ('共 16 项', '需关注任务（3 项）', '已折叠 13 项',
                      '定位缺口 中位 0.80s / 最大 0.80s（上限 2s）',
                      '海报误差 中位 1.05 px / 最大 1.05 px（上限 5 px）', '夹爪测距通过 0/1',
                      f'日志  {log}', f'批次明细  {report}', 'take_001', 'take_002', 'take_003'):
            self.assertIn(entry, text)
        self.assertNotIn('take_004', text)
        expanded = workflow.format_batch_summary(items, verbose=True, summary_paths=report_paths)
        self.assertIn('take_004', expanded)
        self.assertIn(f'批次明细  {report}', expanded)
        self.assertNotIn('已折叠', expanded)
        planned = workflow.format_batch_summary([dict(item, status='planned') for item in items])
        self.assertIn('take_004', planned)
        self.assertNotIn('已折叠', planned)

    def test_quiet_stage_reports_progress_and_keeps_detailed_logs(self):
        lines, events = [], []
        heartbeat_seen = Event()

        def capture(line):
            lines.append(line)
            if '进行中' in line:
                heartbeat_seen.set()

        console = Console('场景').child(recording='batch/take_001', line_sink=capture, event_sink=events.append)
        with redirect_stderr(io.StringIO()) as output:
            console.write('LM 迭代 1 诊断', visible=False)
            with console.heartbeat('轨迹重建', step=(2, 3), interval_s=.01):
                self.assertTrue(heartbeat_seen.wait(2))
        self.assertIn('[batch/take_001][2/3][进行中] 轨迹重建', output.getvalue())
        self.assertNotIn('LM 迭代 1 诊断', output.getvalue())
        self.assertIn('LM 迭代 1 诊断', lines[0])
        self.assertEqual(events[0]['message'], 'LM 迭代 1 诊断')

    def test_console_tty_colors_respect_no_color_and_keep_sinks_plain(self):
        class TtyBuffer(io.StringIO):
            def isatty(self):
                return True

        lines, events = [], []
        console = Console('场景').child(recording='batch/take_001', line_sink=lines.append, event_sink=events.append)
        tty_err = TtyBuffer()
        with patch.dict(os.environ, {}, clear=False), redirect_stderr(tty_err):
            os.environ.pop('NO_COLOR', None)
            os.environ.pop('TERM', None)
            console.section('[1/2] batch/take_001')
            console.write('准备完成', step=(1, 3), state='完成')
        self.assertIn('\033[', tty_err.getvalue())
        self.assertIn('── [1/2] batch/take_001 ──', tty_err.getvalue())
        self.assertEqual(len(lines), 1)
        self.assertNotIn('\033[', lines[0])
        self.assertNotIn('\033[', events[0]['terminal'])

        no_color_err = TtyBuffer()
        with patch.dict(os.environ, {'NO_COLOR': '1'}), redirect_stderr(no_color_err):
            console.write('已回退', state='回退')
        self.assertNotIn('\033[', no_color_err.getvalue())
        self.assertIn('[回退] 已回退', no_color_err.getvalue())

    def test_stage_cache_propagates_task_console_and_hides_fast_reuse(self):
        from umi.store.cache import StageCache

        lines = []
        task_console = Console('场景').child(recording='batch/take_001', line_sink=lines.append)
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            cache = StageCache(root_path / 'cache', console=task_console)
            work1 = root_path / 'work1'
            err1 = io.StringIO()
            with redirect_stderr(err1):
                with cache.stage('prep', '录像准备', {'id': 1}, work1, roots=('data.txt',)) as hit:
                    self.assertFalse(hit)
                    work1.mkdir(parents=True, exist_ok=True)
                    (work1 / 'data.txt').write_text('ok', encoding='utf-8')
            self.assertIn('[batch/take_001][完成] 录像准备 · ', err1.getvalue())
            self.assertNotIn('[开始]', err1.getvalue())
            self.assertTrue(any('[batch/take_001][开始] 录像准备' in line for line in lines))

            work2 = root_path / 'work2'
            err2 = io.StringIO()
            with redirect_stderr(err2):
                with cache.stage('prep', '录像准备', {'id': 1}, work2, roots=('data.txt',)) as hit:
                    self.assertTrue(hit)
            self.assertEqual(err2.getvalue(), '')
            self.assertTrue(any('[batch/take_001][复用] 录像准备 · ' in line for line in lines))

    def test_batch_summary_extended_metadata_and_relative_paths(self):
        from umi.infra.paths import PROJECT_ROOT

        summaries = [
            dict(
                name='take_001',
                path=str(PROJECT_ROOT / 'scenes/demo/.pipeline/tasks/take_001/episode.yaml'),
                status='ok',
                backend='poster_independent',
                fallback=True,
                elapsed_s=75.0,
                common_interval_s=(0.0, 12.0),
                quality=dict(arms=dict(left=dict(
                    visual_constraint_fraction=0.98,
                    longest_visual_gap_s=0.1,
                    tag_distance=dict(passed=True, valid_fraction=0.95, longest_missing_frames=4),
                ))),
                output=str(PROJECT_ROOT / 'scenes/demo/take_001/results'),
            ),
        ]
        plain = workflow.format_batch_summary(summaries, elapsed_s=90.0, color=False)
        self.assertNotIn('\033[', plain)
        self.assertIn('总耗时 1m 30s', plain)
        self.assertIn('take_001 · 成功 · poster_independent（回退） · 有效 12.00s · 耗时 1m 15s', plain)
        self.assertIn('夹爪测距 通过（有效 95.0%，最长缺 4 帧）', plain)
        self.assertIn('    结果  scenes/demo/take_001/results', plain)

        colored = workflow.format_batch_summary(summaries, elapsed_s=90.0, color=True)
        self.assertIn('\033[', colored)

        poster_summary = workflow.format_batch_summary([
            dict(
                name='take_002',
                path=str(PROJECT_ROOT / 'scenes/demo/.pipeline/tasks/take_002/episode.yaml'),
                status='skipped',
                common_interval_s=(0.0, 10.0),
                quality=dict(
                    backend='poster_vio',
                    arms=dict(
                        left=dict(
                            visual_constraint_fraction=0.387,
                            longest_visual_gap_s=1.20,
                            longest_position_support_gap_s=0.20,
                            position_support=dict(fractions=dict(position_supported=0.539)),
                            environment_poster_status='fused',
                            environment_poster_rms_px=1.695,
                        ),
                    ),
                ),
                output=str(PROJECT_ROOT / 'scenes/demo/take_002/results'),
            ),
            dict(
                name='take_003',
                status='local_ok',
                backend='independent',
                fallback=True,
                common_interval_s=(0.0, 5.0),
            ),
        ])
        self.assertIn('take_002 · 复用 · poster_vio · 有效 10.00s', poster_summary)
        self.assertIn('左手  定位缺口 0.20s · 海报 1.70 px', poster_summary)
        self.assertNotIn('位置约束', poster_summary)
        self.assertIn('take_003 · 局部成功 · 独立局部（回退） · 有效 5.00s', poster_summary)

    def _register_second_task(self):
        path = layout.metadata(self.batch_root / 'take_002', 'episode.yaml')
        layout.owner(path).mkdir(exist_ok=True)
        second = read_yaml(self.episode_path)
        for arm in ARMS:
            original = self.recording_paths[arm]
            duplicate = self.source / f'{arm}_take_002.insv'
            duplicate.write_bytes(original.read_bytes() + b'-take-002')
            self.cameras[duplicate] = self.cameras[original]
            self.prepared_recordings[duplicate] = self.prepared_recordings[original]
            second['recordings'][arm] = dict(
                path=str(duplicate),
                serial='SERIAL_' + arm,
                sha256=artifact_identity.file_hash(duplicate))
        write_yaml(path, second)

    def test_batch_run_writes_summary_txt_and_json(self):
        self.build_scene()
        self._register_second_task()
        outcomes = workflow.run([self.batch_root], jobs=2)
        self.assertEqual([item['status'] for item in outcomes], ['ok', 'ok'])
        json_path = layout.metadata(self.batch_root, 'summary.json')
        text_path = layout.metadata(self.batch_root, 'summary.txt')
        link = self.batch_root / 'summary.txt'
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.readlink(), Path('.pipeline/summary.txt'))
        self.assertTrue(link.samefile(text_path))

        def reject_nonfinite(token):
            self.fail(f'非有限 JSON 数值：{token}')

        summary = json.loads(json_path.read_text(), parse_constant=reject_nonfinite)
        self.assertEqual(summary['kind'], 'umi_scene_batch_summary')
        self.assertEqual(summary['schema_version'], 1)
        self.assertEqual(summary['overview']['total'], 2)
        self.assertEqual(summary['overview']['succeeded'], 2)
        self.assertEqual(summary['overview']['by_backend'], {'scene_map': 2})
        self.assertEqual(summary['last_run']['scope'], 'full_batch')
        self.assertEqual(summary['metrics']['visual_constraint_fraction']['count'], 4)
        report = text_path.read_text()
        for heading in ('[整体总览]', '[质量总览（已发布任务）]', '[任务明细（2）]', '场景地图：'):
            self.assertIn(heading, report)
        self.assertIn('场景地图定位覆盖率', report)
        self.assertRegex(report, r'场景地图覆盖 左 [\d.]+%/右 [\d.]+%')
        self.assertNotIn('\x1b', report)

    def test_batch_report_groups_localization_by_published_backend(self):
        summary_module = workflow.batch_summary
        report = summary_module.build_batch_summary(self.batch_root)
        cases = (
            ('poster_vio', .302, .404, 1.57, 1.60, True),
            ('poster_vio', .70, .80, .20, .18, True),
            ('poster_independent', 1., 1., 0., .03, True),
            ('scene_map', .10, .10, 9., 9., False),
        )
        tasks = []
        for index, (backend, visual, combined, visual_gap, combined_gap, fused) in enumerate(cases, 1):
            name = f'take_{index:03}'
            routing = {}
            if backend == 'poster_independent':
                routing['fallback'] = {'backend': 'poster_vio'}
            metadata = dict(
                constraint_fraction={'full': visual},
                position_support={'fractions': {'position_supported': combined}},
                fusion=dict(maximum_visual_gap_s=visual_gap, maximum_position_support_gap_s=combined_gap,
                            environment_poster=dict(status='fused', final_reprojection_rms_px=.99) if fused else None),
                tag_distance=dict(passed=True, valid_fraction=.996),
            )
            manifest = dict(common_interval_s=[0., 9.14], arm_results={'right': metadata}, routing=routing)
            coordinates = SimpleNamespace(backend=backend, scope='task_poster', frame_id='test')
            with patch.object(summary_module.task_results, 'read_result', return_value=manifest), \
                    patch.object(summary_module.task_results, 'read_coordinates', return_value=coordinates):
                result = summary_module._published_metrics(str(self.batch_root / name / 'results'))
            tasks.append(dict(name=name, status='ok', **result))
        report['tasks'] = tasks
        report['failures'] = []
        report['overview'], report['metrics'] = summary_module._aggregate(tasks)

        text = summary_module.format_batch_report(report)
        for line in (
            '定位最长缺口（含海报）：中位 0.18s · 最大 1.60s（take_001）  [上限 2s]',
            '海报重投影误差：中位 0.99 px · 最大 0.99 px（take_001）  [上限 5 px]',
            '本段 ORB 地图定位覆盖率：100.0%（take_003）',
            '本段 ORB 地图定位最长缺口：0.00s（take_003）',
            '场景地图定位覆盖率：10.0%（take_004）',
            'take_001 · 成功 · poster_vio · 9.14s · 定位缺口 1.60s · 海报 0.99 px · 夹爪 99.6%',
            'take_003 · 成功 · poster_independent（回退） · 9.14s · 定位缺口 0.03s · ORB 覆盖 100.0% · 海报 0.99 px · 夹爪 99.6%',
            'take_004 · 成功 · scene_map · 9.14s · 场景地图覆盖 10.0% · 定位缺口 9.00s · 夹爪 99.6%',
        ):
            self.assertIn(line, text)
        for hidden in ('位置观测覆盖率', '自然特征定位覆盖率', 'P95', 'P05', '视觉约束占比', '最长无位置约束', '最长无视觉约束', ' | '):
            self.assertNotIn(hidden, text)
        self.assertEqual(report['metrics']['visual_constraint_fraction']['count'], 4)

    def test_partial_task_rerun_preserves_full_batch_summary(self):
        self.build_scene()
        self._register_second_task()
        workflow.run([self.batch_root], jobs=2)
        outcomes = workflow.run([self.task_root], force=True)
        self.assertEqual([item['status'] for item in outcomes], ['ok'])
        summary = json.loads(layout.metadata(self.batch_root, 'summary.json').read_text())
        self.assertEqual(summary['overview']['total'], 2)
        self.assertEqual([row['name'] for row in summary['tasks']], ['take_001', 'take_002'])
        self.assertEqual([row['touched_in_last_run'] for row in summary['tasks']], [True, False])
        self.assertEqual(summary['last_run']['scope'], 'partial')
        self.assertEqual(summary['last_run']['touched_tasks'], ['take_001'])

    def test_batch_summary_lists_failures_prominently(self):
        self.build_scene()
        self._register_second_task()
        reason = '测试原片损坏'

        def check(episode):
            passed = episode.root.name == 'take_001'
            return recording_checks.EpisodeCheckReport(passed, [] if passed else [reason])

        with patch.object(recording_checks, 'check_episode', side_effect=check):
            workflow.run([self.batch_root], jobs=2)
        summary = json.loads(layout.metadata(self.batch_root, 'summary.json').read_text())
        self.assertEqual(summary['overview']['succeeded'], 1)
        self.assertEqual(summary['overview']['failed'], 1)
        self.assertEqual(summary['failures'], [dict(name='take_002', status='rejected_preflight',
            reason=f'原片检查未通过：{reason}', log_path='take_002/run.log')])
        report = (self.batch_root / 'summary.txt').read_text()
        self.assertIn('[失败与异常任务（1）]', report)
        self.assertIn(reason, report)

    def test_dry_run_does_not_write_batch_summary(self):
        self.build_scene()
        paths = [layout.metadata(self.batch_root, name) for name in ('summary.json', 'summary.txt')]
        link = self.batch_root / 'summary.txt'
        workflow.run([self.batch_root], dry_run=True)
        self.assertFalse(any(path.exists() for path in paths))
        self.assertFalse(link.is_symlink())

        workflow.run([self.batch_root])
        before = [(path.read_bytes(), path.lstat().st_mtime_ns) for path in (*paths, link)]
        workflow.run([self.batch_root], dry_run=True)
        self.assertEqual([(path.read_bytes(), path.lstat().st_mtime_ns) for path in (*paths, link)], before)

    def test_batch_summary_write_error_preserves_task_results(self):
        self.build_scene()
        with patch.object(workflow.batch_summary, 'write_batch_summary', side_effect=OSError('磁盘错误')), \
                redirect_stderr(io.StringIO()) as terminal:
            outcomes = workflow.run([self.batch_root])
        self.assertEqual([item['status'] for item in outcomes], ['ok'])
        self.assertTrue((self.task_root / 'results/episode.json').is_file())
        self.assertIn('写入批次总结失败：磁盘错误', terminal.getvalue())

    def test_batch_summary_after_preparation_failure_includes_invalid_tasks(self):
        self.build_scene()
        workflow.run_episode(self.episode_path)
        self._register_second_task()
        layout.metadata(self.batch_root / 'take_002', 'episode.yaml').write_text('recordings: [')
        reason = '无法准备批次'
        with patch.object(batch_inputs, 'prepare_for_run', side_effect=ValueError(reason)):
            outcomes = workflow.run([self.batch_root])
        self.assertEqual([item['error'] for item in outcomes], [reason])
        summary = json.loads(layout.metadata(self.batch_root, 'summary.json').read_text())
        self.assertEqual(summary['last_run']['batch_error'], reason)
        self.assertEqual(summary['last_run']['by_status'], {'failed': 1})
        self.assertEqual(summary['overview']['by_status'], {'ok': 1, 'invalid': 1})
        self.assertEqual(summary['failures'][0]['name'], 'take_002')

    def test_cli_batch_run_with_jobs_and_json(self):
        self.build_scene()
        self._register_second_task()

        import io

        from umi.apps import scene as cli
        stdout = io.StringIO()
        with patch('sys.stdout', stdout), patch.object(workflow.console, 'write'):
            code = cli.main(['run', str(self.session_path), '--jobs', '2', '--json'])
        self.assertEqual(code, 0)
        output = json.loads(stdout.getvalue().strip())
        self.assertEqual(len(output), 2)
        self.assertTrue(all(item['status'] == 'ok' for item in output))


"""原片检查、静止任务、曝光未知与成功发布保护。"""


class ProcessingTests(unittest.TestCase):
    def test_auto_trims_again_after_map_reselects_recording(self):
        from umi.reconstruction.backends import PosterVioQualityError

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = SimpleNamespace(reconstruction_mode='auto', auto_order=('poster_vio', 'scene_map'))
            inputs = EpisodeInputs(SimpleNamespace(scene=scene), {'left': 'original'}, {}, root, None, None, None,
                                work_directory=root / 'work')
            chosen = SimpleNamespace(manifest={'mode': 'dual'}, failure=None)
            seen = []

            def trim(value):
                seen.append((value.recordings['left'], value.directory.name, value.work_directory.name))
                return replace(value, recordings={'left': 'trimmed ' + value.recordings['left']}), {}

            def prepare(backend, value, selection):
                if backend == 'scene_map':
                    return routing.CandidateInputs(replace(value, recordings={'left': 'map camera'}), chosen)
                return routing.CandidateInputs(value, selection)

            def reject(value, selection):
                raise PosterVioQualityError('first candidate rejected')

            def accept(value, selection):
                self.assertEqual(value.recordings['left'], 'trimmed map camera')
                return BackendResult({}, {}, OutputCoordinates.from_record({'scope': 'shared_scene'}))

            with patch.object(routing, 'uses_edge_trim', return_value=True), \
                    patch.object(routing.tag_trimming, 'prepare', side_effect=trim), \
                    patch.dict(routing.ESTIMATORS, poster_vio=reject, scene_map=accept):
                routing.execute(inputs, routing.MapSelection.without_map(), prepare=prepare)
            self.assertEqual(seen, [('original', '00_poster_vio', '00_poster_vio'),
                                    ('map camera', '01_scene_map', '01_scene_map')])

    def setUp(self):
        self.f = self.enterContext(SceneWorkflowWorkspace())
        for override in (
            patch.object(registry, 'get', return_value={}),
            patch.object(registry, 'read_insv_serial', side_effect=lambda path: 'SERIAL_' + Path(path).read_text().split('_')[0]),
        ):
            override.start()
            self.addCleanup(override.stop)
        write_kit('rig', {arm: dict(serial=serial, intrinsics=dict(front='measured', rear='factory'), gripper=dict(flange_camera='flange_camera.json')) for arm, serial in (dict(left='SERIAL_left', right='SERIAL_right')).items()})
        self.batch = self.f.scene.root / 'prepared'
        write_yaml(self.batch / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(description='test', kit='rig', arms=['left', 'right']),
        ))
        mapping = self.batch / 'mapping/map.INSV'
        mapping.parent.mkdir()
        mapping.write_text('left_mapping')
        self.bind_fake_video(mapping, 'left')
        self.infos = []
        for arm in ('left', 'right'):
            path = self.batch / 'take_001' / arm / 'VID.insv'
            path.parent.mkdir(parents=True)
            path.write_text(arm)
            self.bind_fake_video(path, arm)
            self.infos.append(ingest.RecordingMetadata(path, 'SERIAL_' + arm, artifact_identity.file_hash(path), None, 8.))
        scan = patch.object(ingest, 'scan_raw_videos', side_effect=lambda sources: (
            [item for item in self.infos if item.path.exists()], []))
        scan.start()
        self.addCleanup(scan.stop)

    def bind_fake_video(self, path, arm):
        original = self.f.recording_paths[arm]
        self.f.cameras[path] = self.f.cameras[original]
        self.f.prepared_recordings[path] = self.f.prepared_recordings[original]

    def test_show_config_reads_batch_without_inspecting_videos_or_writing_snapshot(self):
        with patch.object(batches.x3_metadata, 'inspect') as inspect, \
             redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['run', str(self.batch), '--show-config', '--json']), 0)
        inspect.assert_not_called()
        self.assertFalse((self.batch/'.pipeline').exists())
        configuration = json.loads(output.getvalue())['configuration'][0]
        self.assertEqual(configuration['selection']['kit']['id'], 'rig')
        self.assertEqual(configuration['effective']['mode'], 'shared_front')

    def test_collection_auto_layout_uses_mapping_directory_shape(self):
        write_yaml(self.batch / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(map=dict(layout='auto'), backend=dict(mode='scene_map')),
            capture=dict(kit='rig', arms=['left', 'right']),
        ))
        prepared = batches.read_inputs(self.batch)
        self.assertEqual(prepared.scene.mode, 'shared_front')

    def test_runtime_overrides_survive_map_binding_and_preserve_reuse(self):
        from umi.scene.collection.config_report import effective_report
        from umi.scene.collection.resolve import SceneOverrides
        override_path = self.f.root/'override.yaml'
        write_yaml(override_path, dict(
            scene_map=dict(mapping_alignment=dict(maximum_scale_relative_std=.2)),
            gripper_tags=dict(maximum_missing_frames=20)))
        originals = {path: path.read_bytes() for path in (self.f.scene_path, self.batch/'collection.yaml', kit_inputs.KITS/'rig/kit.yaml')}
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['run', str(self.batch), '--expert-config', str(override_path), '--jobs', '2', '--json']), 0)
        self.assertEqual(json.loads(output.getvalue())[0]['status'], 'ok')
        batch = batch_inputs.read_batch(self.batch)
        map_path = batch.scene.map_root/'versions'/batch.map_version/'manifest.json'
        manifest = json.loads(map_path.read_text())
        self.assertEqual(manifest['reconstruction_parameters']['scene_map']['mapping_alignment']['maximum_scale_relative_std'], .2)
        self.assertEqual(manifest['runtime_overrides']['path'], str(override_path))
        result_path = self.batch/'take_001/results/episode.json'
        result = json.loads(result_path.read_text())
        self.assertEqual(result['inputs']['reconstruction_parameters']['gripper_tags']['maximum_missing_frames'], 20)
        self.assertNotIn('poster_vio_per_tag_huber',
                         result['inputs']['reuse_identity']['parameters']['scene_map']['parameters'])
        frozen_overrides = result['runtime_overrides']['values']
        self.assertEqual(frozen_overrides['scene_map']['mapping_alignment']['maximum_scale_relative_std'], .2)
        self.assertEqual({path: path.read_bytes() for path in originals}, originals)
        # Equivalent YAML at a different path does not invalidate computed results.
        equivalent_path = self.f.root/'equivalent.yaml'
        equivalent_path.write_text(override_path.read_text() + '\n# same settings\n')
        equivalent = SceneOverrides.load(equivalent_path)
        self.assertEqual(processing.run([self.batch], overrides=equivalent)[0]['status'], 'skipped')
        result['runtime_overrides']['values'] = {'parameters': {'measurements': {}}}
        write_json(result_path, result)
        self.assertEqual(processing.run([self.batch], overrides=equivalent)[0]['status'], 'ok')
        self.assertEqual(json.loads(result_path.read_text())['runtime_overrides']['values'], equivalent.values)
        # A task-only parameter rebuilds the task, preserving the existing map.
        write_yaml(override_path, dict(
            scene_map=dict(mapping_alignment=dict(maximum_scale_relative_std=.2)),
            gripper_tags=dict(maximum_missing_frames=25)))
        self.assertEqual(processing.run([self.batch], overrides=SceneOverrides.load(override_path))[0]['status'], 'ok')
        self.assertEqual(batch_inputs.read_batch(self.batch).map_version, batch.map_version)
        self.assertEqual(
            json.loads(result_path.read_text())['inputs']['reconstruction_parameters']['gripper_tags']['maximum_missing_frames'],
            25,
        )
        report = effective_report([layout.metadata(self.batch / 'take_001', 'episode.yaml')])
        self.assertEqual(report[0]['target'], str(self.batch / 'take_001'))
        self.assertEqual(report[0]['effective']['mode'], 'shared_front')

    def test_force_rebuilds_bound_map_with_current_expert_parameters(self):
        override_path = self.f.root / 'override.yaml'
        command = ['run', str(self.batch), '--expert-config', str(override_path), '--json']
        previous = None
        for threshold in (.2, .3):
            write_yaml(override_path, dict(scene_map=dict(
                mapping_alignment=dict(maximum_scale_relative_std=threshold))))
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main([*command, '--force']), 0)
            self.assertEqual(json.loads(output.getvalue())[0]['status'], 'ok')
            batch = batch_inputs.read_batch(self.batch)
            self.assertNotEqual(batch.map_version, previous)
            previous = batch.map_version
            manifest_path = batch.scene.map_root / 'versions' / batch.map_version / 'manifest.json'
            self.assertEqual(
                json.loads(manifest_path.read_text())['reconstruction_parameters']['scene_map']['mapping_alignment']['maximum_scale_relative_std'],
                threshold,
            )
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main(command), 0)
            self.assertEqual(json.loads(output.getvalue())[0]['status'], 'skipped')

    def test_batch_snapshot_inspects_each_mapping_video_once(self):
        with patch.object(batches.x3_metadata, 'inspect', wraps=batches.x3_metadata.inspect) as inspect:
            prepared = batches.read_inputs(self.batch)
            batches.save_record(prepared)
        self.assertEqual(inspect.call_count, 1)

    def test_one_command_reuses_unchanged_inputs_and_requires_current_kit(self):
        declaration = self.batch / 'collection.yaml'
        kit = kit_inputs.KITS / 'rig/kit.yaml'
        before = {path: path.read_bytes() for path in (declaration, kit)}
        self.assertFalse((self.batch / '.pipeline').exists())
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['run', str(declaration), '--json']), 0)
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        result = json.loads(output.getvalue())
        self.assertEqual([item['status'] for item in result], ['ok'])
        manifest = layout.metadata(self.batch, 'manifest.yaml')
        session = batch_inputs.read_batch(manifest)
        self.assertIsNotNone(session.map_version)
        self.assertTrue((self.batch / 'take_001/results/left/trajectory.csv').is_file())
        self.assertTrue((self.batch / 'take_001/results/right/trajectory.csv').is_file())
        snapshot = manifest.read_bytes()
        again = processing.run([self.batch])
        self.assertEqual([item['status'] for item in again], ['skipped'])
        self.assertEqual(manifest.read_bytes(), snapshot)
        (kit_inputs.KITS / 'rig/kit.yaml').unlink()
        self.assertEqual(processing.run([self.batch])[0]['status'], 'failed')

    def test_new_scene_preview_writes_nothing_and_real_run_creates_scene(self):
        new_scene = self.f.root / 'new_scene'
        new_scene.mkdir()
        self.batch.rename(new_scene / self.batch.name)
        self.batch = new_scene / self.batch.name
        for index, item in enumerate(self.infos):
            path = self.batch / 'take_001' / ('left' if index == 0 else 'right') / 'VID.insv'
            self.infos[index] = ingest.RecordingMetadata(path, item.serial, item.sha256, None, 8.)
        before = {path: (path.read_bytes(), path.stat().st_ino)
                  for path in new_scene.rglob('*') if path.is_file()}
        result = processing.run([new_scene], dry_run=True)
        self.assertEqual([item['status'] for item in result], ['planned'])
        self.assertEqual({path: (path.read_bytes(), path.stat().st_ino) for path in before}, before)
        self.assertEqual(set(path for path in new_scene.rglob('*') if path.is_file()), set(before))
        self.assertFalse((new_scene / '.scene.lock').exists())
        registered = processing_batch.prepare_batch(self.batch)
        manifest = layout.metadata(self.batch, 'manifest.yaml')
        self.assertFalse((new_scene / 'collection.yaml').exists())
        self.assertTrue(manifest.is_file())
        self.assertEqual(discover_episode_paths([manifest]), [Path(registered['episodes'][0]['path'])])
        self.assertEqual({path: (path.read_bytes(), path.stat().st_ino) for path in before}, before)

    def test_preview_preflights_new_and_registered_tasks_without_writing(self):
        take = self.batch / 'take_001'
        for registered in (False, True):
            if registered:
                processing_batch.prepare_batch(self.batch)
            before = {path: path.read_bytes() for path in self.batch.rglob('*') if path.is_file()}
            for target in (self.batch, take):
                with (
                    self.subTest(registered=registered, target=target),
                    patch.object(preflight, 'check_episode',
                                 return_value=preflight.EpisodeCheckReport(False, ['bad IMU'])) as check,
                ):
                    report = processing.run([target], dry_run=True)
                    self.assertEqual([item['status'] for item in report], ['failed'])
                    self.assertIn('bad IMU', report[0]['error'])
                    self.assertEqual(check.call_args.args[0].root, take)
                    check.reset_mock()
                    self.assertEqual(processing.run([target], dry_run=True, check_recordings=False)[0]['status'], 'planned')
                    check.assert_not_called()
                    self.assertEqual({path: path.read_bytes() for path in self.batch.rglob('*') if path.is_file()}, before)

    def test_missing_peer_returns_failure_without_treating_dual_task_as_single(self):
        self.infos[1].path.unlink()
        result = processing.run([self.batch])
        self.assertTrue(any(item['status'] == 'failed' for item in result))
        episode = episode_inputs.read_episode(layout.metadata(self.batch / 'take_001', 'episode.yaml'))
        self.assertEqual(episode.expected_arms, ('left', 'right'))
        self.assertEqual(set(episode.recordings), {'left'})
        self.assertFalse((self.batch / 'take_001/results').exists())
        self.assertIsNone(batch_inputs.read_batch(self.batch).map_version)

    def test_changed_kit_declaration_is_used_on_next_run(self):
        processing_batch.prepare_batch(self.batch)
        write_kit('another_kit', {arm: dict(serial=serial, intrinsics=dict(front='measured', rear='factory'), gripper=dict(flange_camera='flange_camera.json')) for arm, serial in (dict(left='SERIAL_left', right='SERIAL_right')).items()})
        write_yaml(self.batch / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared'), backend=dict(mode='scene_map')),
            capture=dict(kit='another_kit', arms=['left', 'right']),
        ))
        processing_batch.prepare_batch(self.batch)
        self.assertEqual(batch_inputs.read_batch(self.batch).kit['id'], 'another_kit')

    def test_problem_in_one_take_blocks_complete_tasks_and_explicit_task_entry(self):
        processing_batch.prepare_batch(self.batch)
        incomplete = self.batch / 'take_002/left/VID.insv'
        incomplete.parent.mkdir(parents=True)
        incomplete.write_text('left_unpaired')
        self.bind_fake_video(incomplete, 'left')
        self.infos.append(ingest.RecordingMetadata(incomplete, 'SERIAL_left',
            artifact_identity.file_hash(incomplete), None, 8.))
        for target in (self.batch, self.batch / 'take_001'):
            for dry_run in (False, True):
                with self.subTest(target=target, dry_run=dry_run), \
                        patch.object(workflow, 'run_episodes') as run:
                    report = processing.run([target], dry_run=dry_run)
                    self.assertTrue(report)
                    self.assertTrue(all(item['status'] == 'failed' for item in report))
                    run.assert_not_called()
        self.assertFalse((self.batch / 'take_001/results').exists())
        self.assertIsNone(batch_inputs.read_batch(self.batch).map_version)

    def test_scan_errors_and_ignored_recordings_block_complete_tasks(self):
        processing_batch.prepare_batch(self.batch)
        for category in ('errors', 'ignored'):
            report = dict(episodes=[], skipped=['take_001'], pending=[], errors=[], ignored=[])
            report[category].append(dict(path='bad.insv', reason='invalid input'))
            with self.subTest(category=category), \
                    patch.object(processing_batch, 'prepare_batch', return_value=report), \
                    patch.object(workflow, 'run_episodes') as run:
                self.assertEqual(processing.run([self.batch])[0]['status'], 'failed')
                run.assert_not_called()

    def test_batch_and_direct_task_report_the_same_input_problems(self):
        processing_batch.prepare_batch(self.batch)
        problem = dict(path='bad.insv', reason='invalid input')
        for category in ('errors', 'pending', 'ignored'):
            report = dict(episodes=[], skipped=['take_001'], errors=[], pending=[], ignored=[])
            report[category].append(problem)
            for target in (self.batch, self.batch / 'take_001'):
                for dry_run in (False, True):
                    with self.subTest(category=category, target=target, dry_run=dry_run), \
                            patch.object(processing_batch, 'prepare_batch', return_value=report), \
                            patch.object(workflow, 'run_episodes') as run:
                        summaries = processing.run([target], dry_run=dry_run)
                        self.assertEqual(len(summaries), 1)
                        self.assertEqual(summaries[0]['status'], 'failed')
                        self.assertEqual(summaries[0]['name'], target.name)
                        self.assertEqual(summaries[0]['details'], [problem])
                        self.assertIn('bad.insv: invalid input', summaries[0]['error'])
                        run.assert_not_called()

    def test_rejected_batch_does_not_block_another_batch(self):
        other = self.f.batch_root
        problem = dict(path='bad.insv', reason='invalid input')
        rejected = dict(episodes=[], errors=[problem], pending=[], ignored=[])
        accepted = dict(episodes=[], skipped=['take_001'], errors=[], pending=[], ignored=[])

        def discover(paths, **kwargs):
            return [self.f.episode_path] if paths == [other] else []

        with patch.object(processing_layout, 'configured_batches', return_value=[self.batch, other]), \
                patch.object(processing_batch, 'prepare_batch', side_effect=[rejected, accepted]), \
                patch.object(batch_inputs, 'episode_paths', side_effect=discover), \
                patch.object(workflow, 'run_episodes', return_value=[dict(status='ok')]) as run, \
                patch.object(processing.retention, 'after_batch'):
            summaries = processing.run([self.f.scene.root])
        self.assertEqual([item['status'] for item in summaries], ['failed', 'ok'])
        self.assertEqual(summaries[0]['details'], [problem])
        self.assertEqual(run.call_args.args[0], [self.f.episode_path])

    def test_direct_tasks_prepare_each_batch_once_and_keep_input_order(self):
        first = layout.metadata(self.batch / 'take_002', 'episode.yaml')
        second = self.f.episode_path
        third = layout.metadata(self.batch / 'take_001', 'episode.yaml')
        selected = [first, second, third]
        clean = dict(episodes=[], errors=[], pending=[], ignored=[])
        with patch.object(processing_layout, 'configured_batches', return_value=[]), \
                patch.object(batch_inputs, 'episode_paths', return_value=selected), \
                patch.object(processing_batch, 'prepare_batch', return_value=clean) as prepare, \
                patch.object(workflow, 'run_episodes', return_value=[dict(status='ok')]) as run, \
                patch.object(processing.retention, 'after_batch'):
            processing.run(selected)
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual([call.args[0] for call in prepare.call_args_list],
                         sorted([self.batch, self.f.batch_root]))
        self.assertEqual(run.call_args.args[0], selected)

    def test_run_preview_reads_current_kit_and_keeps_snapshot_unchanged(self):
        processing_batch.prepare_batch(self.batch)
        write_kit('single', {arm: dict(serial=serial, intrinsics=dict(front='measured', rear='factory'), gripper=dict(flange_camera='flange_camera.json')) for arm, serial in (dict(right='SERIAL_right')).items()})
        write_yaml(self.batch / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared'), backend=dict(mode='scene_map')),
            capture=dict(kit='single', arms=['right']),
        ))
        before = {p: p.read_bytes() for p in self.batch.rglob('*') if p.is_file()}
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['run', str(self.batch), '--dry-run', '--json']), 1)
        report = json.loads(output.getvalue())
        mismatch = next(item for item in report if item['status'] == 'failed')
        self.assertEqual(mismatch['details'][0]['serial'], 'SERIAL_left')
        self.assertEqual(batches.read_inputs(self.batch).expected_arms, ('right',))
        self.assertEqual({p: p.read_bytes() for p in self.batch.rglob('*') if p.is_file()}, before)

    def test_epoch_mode_accepts_multiple_mapping_recordings(self):
        second = self.batch / 'mapping/epoch_002.INSV'
        second.write_text('left_mapping_second')
        self.bind_fake_video(second, 'left')
        write_yaml(self.batch / '.pipeline/map_epochs.yaml', dict(
            schema_version=1,
            maps=[dict(epoch='epoch_001', map_version=None, sequence=0,
                       recording='mapping/map.INSV'),
                  dict(epoch='epoch_002', map_version=None, sequence=2,
                       recording='mapping/epoch_002.INSV')],
            tasks=[]))
        registered = processing_batch.prepare_batch(self.batch)
        self.assertEqual(len(registered['episodes']), 1)

    def test_run_builds_pending_epoch_maps_once_and_uses_them(self):
        plan_path = self.batch / '.pipeline/map_epochs.yaml'
        write_yaml(plan_path, dict(schema_version=1,
            maps=[dict(epoch='epoch_001', map_version=None, sequence=0, recording='mapping/map.INSV')],
            tasks=[dict(task='take_001', sequence=1)]))
        initial_plan = plan_path.read_bytes()
        with patch.object(ingest, 'register_recordings', wraps=ingest.register_recordings) as register:
            preview = processing.run([self.batch], dry_run=True)
            self.assertEqual(register.call_count, 1)
            self.assertEqual(preview[0]['status'], 'planned')
            self.assertEqual(plan_path.read_bytes(), initial_plan)
            self.assertFalse((self.batch / '.pipeline/manifest.yaml').exists())
            register.reset_mock()
            result = processing.run([self.batch])
            self.assertEqual(register.call_count, 1)
        self.assertEqual(result[0]['status'], 'ok')
        version = read_yaml(plan_path)['maps'][0]['map_version']
        self.assertIsNotNone(version)
        manifest = json.loads((self.batch / '.pipeline/maps/versions' / version / 'manifest.json').read_text())
        self.assertEqual(result[0]['frame_id'], manifest['frame_id'])
        # 再次运行复用已构建的 epoch 地图
        with patch.object(processing_epochs, 'build_epoch') as build:
            processing.run([self.batch])
        build.assert_not_called()

    def test_auto_builds_only_the_needed_epoch_after_poster_quality_rejections(self):
        from umi.perception.poster.layout import DEFAULT_LAYOUT
        from umi.reconstruction.backends import PosterIndependentQualityError, PosterVioQualityError
        from umi.reconstruction.backends.poster_independent import task as poster_independent
        from umi.reconstruction.backends.poster_vio import task as poster_vio
        from umi.scene.maps import build as map_build

        declaration = self.batch / 'collection.yaml'
        document = read_yaml(declaration)
        order = ['poster_vio', 'poster_independent', 'scene_map']
        proc_cfg = document.setdefault('processing', {})
        proc_cfg['edge_trim'] = dict(enabled=False)
        proc_cfg['backend'] = dict(mode='auto', auto_order=order, scene_map=dict(poster_constraint='off'))
        proc_cfg['poster'] = dict(layout=str(DEFAULT_LAYOUT))
        write_yaml(declaration, document)
        for arm in ('left', 'right'):
            video = self.batch / 'take_002' / arm / 'VID.insv'
            video.parent.mkdir(parents=True)
            video.write_text(arm + '_second')
            self.bind_fake_video(video, arm)
            self.infos.append(ingest.RecordingMetadata(video, 'SERIAL_' + arm,
                                                       artifact_identity.file_hash(video), None, 8.))
        plan_path = self.batch / '.pipeline/map_epochs.yaml'
        write_yaml(plan_path, dict(schema_version=1, maps=[
            dict(epoch='used', map_version=None, sequence=0, recording='mapping/map.INSV'),
            dict(epoch='unused', map_version=None, sequence=3, recording='mapping/unused.INSV')],
            tasks=[dict(task=name, sequence=index) for index, name in enumerate(('take_001', 'take_002'), 1)]))
        before = plan_path.read_bytes()
        preview = processing.run([self.batch], dry_run=True)
        self.assertTrue(all(row['scene_map']['preparation'] == 'on_fallback' for row in preview))
        self.assertTrue(all(row['auto_order'] == order for row in preview))
        self.assertEqual(plan_path.read_bytes(), before)

        def reject(inputs, **kwargs):
            self.assertIsNone(read_yaml(plan_path)['maps'][1]['map_version'])
            raise PosterIndependentQualityError('insufficient poster support')

        with patch.object(measurements, 'prepare_detections', return_value=None), \
                patch.object(poster_vio, 'execute_task', side_effect=PosterVioQualityError('too few tags')), \
                patch.object(poster_independent, 'execute_task', side_effect=reject) as independent, \
                patch.object(map_build, 'build_version', wraps=map_build.build_version) as build:
            result = processing.run([self.batch], jobs=2)
        self.assertEqual([row['status'] for row in result], ['ok', 'ok'], result)
        self.assertEqual(independent.call_count, 2)
        build.assert_called_once()
        self.assertEqual(build.call_args.kwargs['map_epoch'], 'used')
        built, unused = read_yaml(plan_path)['maps']
        self.assertIsNotNone(built['map_version'])
        self.assertIsNone(unused['map_version'])
        for row in result:
            task = self.batch / row['name']
            manifest = json.loads((task / 'results/episode.json').read_text())
            self.assertEqual([attempt['backend'] for attempt in manifest['routing']['attempts']], order)
            self.assertTrue(manifest['inputs']['auto_map_attempted'])
            audit_path, = (self.batch / '.pipeline/tasks' / row['name'] / 'runs').glob('*/audit/run_manifest.json')
            audit = json.loads(audit_path.read_text())
            self.assertEqual(audit['input_hash'], artifact_identity.canonical_hash(manifest['inputs']))
        self.assertEqual([row['status'] for row in processing.run([self.batch], jobs=2)], ['skipped', 'skipped'])

        with patch.object(measurements, 'prepare_detections', return_value=None), \
                patch.object(poster_vio, 'execute_task', side_effect=PosterVioQualityError('too few tags')), \
                patch.object(poster_independent, 'execute_task', side_effect=reject), \
                patch.object(map_build, 'build_version', wraps=map_build.build_version) as rebuild:
            forced = processing.run([self.batch], force=True, jobs=2)
        self.assertEqual([row['status'] for row in forced], ['ok', 'ok'], forced)
        rebuild.assert_called_once()
        self.assertTrue(rebuild.call_args.kwargs['force'])
        updated, unused = read_yaml(plan_path)['maps']
        self.assertNotEqual(updated['map_version'], built['map_version'])
        self.assertIsNone(unused['map_version'])
        self.assertEqual(len({row['frame_id'] for row in forced}), 1)
        self.assertEqual([row['status'] for row in processing.run([self.batch], jobs=2)], ['skipped', 'skipped'])

    def test_run_turns_organizer_handoff_into_an_epoch_plan_and_builds_it(self):
        sha = artifact_identity.file_hash
        mapping = self.batch / 'mapping/epoch_001/map.INSV'
        mapping.parent.mkdir()
        (self.batch / 'mapping/map.INSV').rename(mapping)
        self.bind_fake_video(mapping, 'left')
        take = {arm: dict(path=f'take_001/{arm}/VID.insv', sha256=sha(self.batch / f'take_001/{arm}/VID.insv'))
                for arm in ('left', 'right')}
        collection = self.batch / 'collection.yaml'
        document = read_yaml(collection)
        document.setdefault('processing', {}).setdefault('backend', {})['scene_map'] = dict(poster_constraint='off')
        document['capture'].update(
            mapping=dict(epoch_001=dict(sequence=0, recordings=dict(
                shared=dict(path='mapping/epoch_001/map.INSV', sha256=sha(mapping))))),
            tasks=dict(take_001=dict(sequence=1, recordings=take)),
        )
        write_yaml(collection, document)
        preview = processing.run([self.batch], dry_run=True)
        self.assertEqual(preview[0]['status'], 'planned')
        self.assertFalse((self.batch / '.pipeline/map_epochs.yaml').exists())
        self.assertFalse((self.batch / '.pipeline').exists())
        result = processing.run([self.batch])
        self.assertEqual(result[0]['status'], 'ok', result)
        plan = read_yaml(self.batch / '.pipeline/map_epochs.yaml')
        self.assertEqual([item['epoch'] for item in plan['maps']], ['epoch_001'])
        self.assertIsNotNone(plan['maps'][0]['map_version'])

    def test_multiple_mapping_recordings_without_reliable_order_stop_before_building(self):
        second = self.batch / 'mapping/second.INSV'  # 文件名没有 VID_ 时间戳，无法排序
        second.write_text('left_mapping_second')
        self.bind_fake_video(second, 'left')
        with patch.object(processing_epochs, 'build_epoch') as build:
            result = processing.run([self.batch])
        build.assert_not_called()
        self.assertEqual(result[0]['status'], 'failed')
        self.assertIn('无法自动确定地图 epoch 顺序', result[0]['error'])
        self.assertFalse((self.batch / '.pipeline/map_epochs.yaml').exists())

    def test_status_reports_unbound_default_map_and_pending_epochs(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['run', str(self.batch), '--status', '--json']), 0)
        self.assertEqual(json.loads(output.getvalue())['batches'][0]['map_status'],
                         '批次尚未登记；运行 ./umi-scene.sh run 后生成')
        processing_batch.prepare_batch(self.batch)
        write_yaml(self.batch / '.pipeline/map_epochs.yaml', dict(
            schema_version=1,
            maps=[dict(epoch='epoch_001', map_version=None, sequence=0,
                       recording='mapping/map.INSV')],
            tasks=[dict(task='take_001', sequence=1)]))
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['run', str(self.batch), '--status', '--json']), 0)
        report = json.loads(output.getvalue())
        batch = report['batches'][0]
        self.assertEqual(batch['map_status'], '默认地图尚未绑定')
        self.assertFalse(batch['map_epochs']['map_status'][0]['available'])
        self.assertEqual(batch['map_epochs']['assignments']['take_001']['status'], 'pending')
        self.assertEqual(len(report['tasks']), 1)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['run', str(self.batch), '--status']), 0)
        self.assertIn('地图 epoch：epoch_001 地图尚未构建', output.getvalue())

    def test_preview_and_registration_agree_when_all_clips_are_already_registered(self):
        processing_batch.prepare_batch(self.batch)
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
                  for path in self.batch.rglob('*') if path.is_file()}
        preview = processing_batch.prepare_batch(self.batch, dry_run=True)
        self.assertEqual({path: (path.read_bytes(), path.stat().st_mtime_ns) for path in before}, before)
        actual = processing_batch.prepare_batch(self.batch)
        self.assertEqual(preview['episodes'], actual['episodes'])
        self.assertEqual(preview['skipped'], ['take_001'])
        self.assertEqual(preview['skipped'], actual['skipped'])

    def test_preview_and_registration_both_reject_duplicate_clip_ownership(self):
        processing_batch.prepare_batch(self.batch)
        task_record = read_yaml(layout.metadata(self.batch / 'take_001', 'episode.yaml'))
        write_yaml(layout.metadata(self.batch / 'take_002', 'episode.yaml'), task_record)
        before = {path: path.read_bytes() for path in self.batch.rglob('*') if path.is_file()}
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run), self.assertRaisesRegex(ValueError, '同一原片已属于多个任务'):
                processing_batch.prepare_batch(self.batch, dry_run=dry_run)
        self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_dual_reference_is_resolved_from_scene_options_into_batch_record(self):
        batch_document = read_yaml(self.batch / 'collection.yaml')
        batch_document.setdefault('processing', {})['map'] = dict(layout='per_arm', reference_arm='right')
        write_yaml(self.batch / 'collection.yaml', batch_document)
        left = self.batch / 'mapping/left/VID.insv'
        left.parent.mkdir()
        (self.batch / 'mapping/map.INSV').rename(left)
        right = self.batch / 'mapping/right/VID.insv'
        right.parent.mkdir()
        right.write_text('right_mapping')
        self.bind_fake_video(left, 'left')
        self.bind_fake_video(right, 'right')
        request = batches.read_inputs(self.batch)
        self.assertEqual(set(request.mapping_records), {'left', 'right'})
        path = batches.save_record(request)
        self.assertEqual(read_yaml(path)['mapping_reference_arm'], 'right')
        self.assertEqual(batch_inputs.read_batch(path).scene.reference_arm, 'right')

    def test_missing_mapping_never_adopts_other_batchs_current_map(self):
        self.f.build_scene()
        (self.batch / 'mapping/map.INSV').unlink()
        with self.assertRaisesRegex(ValueError, '建图原片'):
            processing_batch.prepare_batch(self.batch)
        self.assertFalse((layout.metadata(self.batch, 'manifest.yaml')).exists())

    def test_explicit_map_reuse_is_frozen_without_building_another_map(self):
        built = self.f.build_scene()
        (self.batch / 'mapping/map.INSV').unlink()
        write_yaml(self.batch / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared', version=built['version']), backend=dict(mode='scene_map')),
            capture=dict(kit='rig', arms=['left', 'right']),
        ))
        with patch.object(map_lifecycle_binding, 'build_scene', side_effect=AssertionError('unexpected map build')):
            result = processing.run([self.batch])
        self.assertEqual([item['status'] for item in result], ['ok'])
        self.assertEqual(batch_inputs.read_batch(self.batch).map_version, built['version'])

    def test_explicit_map_override_does_not_leave_declared_batch_unrunnable(self):
        first = self.f.build_scene()
        (self.batch / 'mapping/map.INSV').unlink()
        write_yaml(self.batch / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared', version=first['version']), backend=dict(mode='scene_map')),
            capture=dict(kit='rig', arms=['left', 'right']),
        ))
        processing.run([self.batch])
        second = self.f.build_scene(force=True)
        result = processing.run([self.batch], map_version=second['version'])
        self.assertEqual([item['status'] for item in result], ['ok'])
        self.assertEqual(batch_inputs.read_batch(self.batch).map_version, second['version'])
        again = processing.run([self.batch])
        self.assertEqual([item['status'] for item in again], ['ok'])
        self.assertEqual(batch_inputs.read_batch(self.batch).map_version, first['version'])
        self.assertEqual(processing.run([self.batch])[0]['status'], 'skipped')

    def test_ambiguous_mapping_and_unknown_config_fields_fail_before_writing(self):
        other = self.batch / 'mapping/other.insv'
        other.write_text('left_other')
        with self.assertRaisesRegex(ValueError, '多段'):
            processing_batch.prepare_batch(self.batch)
        other.unlink()
        document = read_yaml(self.batch / 'collection.yaml')
        write_yaml(self.batch / 'collection.yaml', dict(document, unknowntypo=True))
        with self.assertRaises(ValueError):
            processing_batch.prepare_batch(self.batch)
        self.assertFalse((layout.metadata(self.batch, 'manifest.yaml')).exists())

    def test_root_programs_match_the_public_entry_points(self):
        project = PROJECT_ROOT
        self.assertEqual(sorted(path.name for path in project.glob('umi*') if path.is_file()),
                         ['umi-calib.sh', 'umi-eval.sh', 'umi-export.sh', 'umi-scene.sh', 'umi-view.sh'])

    def test_task_discovery_skips_batches_already_handled_by_processor(self):
        from unittest.mock import Mock
        processing_batch.prepare_batch(self.batch)
        other = self.f.episode_path
        walk = Mock(wraps=batch_inputs.os.walk)
        with patch.object(batch_inputs.os, 'walk', walk):
            found = discover_episode_paths([self.f.scene.root, self.batch], exclude=[self.batch])
        self.assertEqual(found, [layout.manifest(other, 'episode.yaml')])
        self.assertEqual(walk.call_count, 1)
        self.assertEqual(discover_episode_paths([self.batch / 'collection.yaml']),
                         [layout.metadata(self.batch / 'take_001', 'episode.yaml')])

    def test_rear_calibration_belongs_to_calibration_entry(self):
        from umi.apps import calib as calibration_cli
        with patch('umi.calibration.workflow.run', return_value=0) as run, redirect_stdout(io.StringIO()):
            code = calibration_cli.main(['run', str(self.f.source/'rear'), '--dry-run', '--tag-size-mm', '36'])
        self.assertEqual(code, 0)
        self.assertEqual(run.call_args.args[0].folder, self.f.source/'rear')
        self.assertTrue(run.call_args.args[0].dry_run)
        self.assertEqual(run.call_args.args[0].tag_size_mm, 36.)


