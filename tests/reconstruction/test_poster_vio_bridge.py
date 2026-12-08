"""海报 VIO 的前端、初始化、优化和工作流。"""

from __future__ import annotations

from tests.fakes.poster_vio import solve_joint_poster_imu
from tests.fakes.scene_workspace import (
    PosterIndependentWorkspace,
    PosterVioWorkspace,
    poster_fusion_fixture,
    vio_input,
)
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from umi.core.geometry import poster_plane_frame_transform
from umi.perception.poster import detection, geometry
from umi.perception.poster import layout as poster_layout
from umi.perception.poster.geometry import camera_model
from umi.reconstruction.backends.poster_vio import assets as vio_assets
from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
from umi.reconstruction.backends.poster_vio import task as poster_vio
from umi.reconstruction.backends.poster_vio import solve as refinement
from umi.scene.episode.inputs import detections as measurements
from umi.scene.episode import run as publication
from umi.store import layout
from umi.scene.episode.inputs.prepare import EpisodeInputs
from umi.store.task_results import result_paths


class PosterVioWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.data = poster_fusion_fixture()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        _, times, imu, _, extrinsics, trajectory, parameters, detections, board, measured, truth, board_pose = self.data
        board_pose = board_pose.copy()
        board_pose[2, 3] = 1.0  # Three visible tags provide useful geometry at this distance.
        self.truth, self.board_pose = truth, board_pose
        self.trajectory = trajectory
        self.detections = {}
        recordings, paths = {}, {}
        for arm in ('left', 'right'):
            ext = extrinsics['rear'].copy()
            if arm == 'right':
                ext[:3, :3] = Rotation.from_euler('xyz', [.05, .03, -.02]).as_matrix() @ ext[:3, :3]
                ext[:3, 3] += [.02, -.01, .01]
            imu_camera = np.linalg.inv(ext)
            rear = dict(measured, q_xyzw=Rotation.from_matrix(imu_camera[:3, :3]).as_quat().tolist(),
                        p=imu_camera[:3, 3].tolist())
            front_pose = imu_camera.copy()
            front_pose[:3, :3] = front_pose[:3, :3] @ Rotation.from_rotvec([0., np.pi, 0.]).as_matrix()
            front_pose[:3, 3] += [.06, .01, -.02]
            front = dict(rear, cam_time_offset_ns=23000000, fx=480., fy=490.,
                q_xyzw=Rotation.from_matrix(front_pose[:3, :3]).as_quat().tolist(), p=front_pose[:3, 3].tolist())
            mask = self.root / f'{arm}_mask.png'
            cv2.imwrite(str(mask), np.zeros((1920, 1920), dtype=np.uint8))
            camera = SimpleNamespace(measurements=dict(front=front, rear=rear),
                asset_hashes={'rear': arm + '-sha'}, files={'mask': mask}, base_tag=None)
            recordings[arm] = SimpleNamespace(camera=camera, video_times_s=times,
                full_video_times_s=None, source_frame_start=0, imu=imu.copy())
            body = self.poses(arm, detections.imu_times_s(rear['cam_time_offset_ns']))
            points = np.array([board.corners_m[int(tag)] for tag in detections.tag_ids])
            pixels, _ = geometry.project_observations(board_pose, body @ np.linalg.inv(ext), points,
                                                       geometry.camera_model(rear))
            self.detections[arm] = replace(detections, corners_half_px=pixels)
            paths[arm] = self.root / f'{arm}.insv'
            paths[arm].write_bytes(arm.encode())
        parameters = parameters.with_overrides({'poster_vio.frontend.use_front_natural': True})
        scene = SimpleNamespace(parameters=parameters, trajectory=SimpleNamespace(values=trajectory),
            environment_tag_detection=True, tag_layout=poster_layout.DEFAULT_LAYOUT,
            name='fixture', reconstruction_mode='poster_vio', poster_vio_base_tag_enabled=True)
        episode = SimpleNamespace(root=self.root / 'take_001', scene=scene,
                                  expected_arms=('left', 'right'), recordings=paths,
                                  recording_refs={arm: dict(sha256=arm) for arm in paths},
                                  session=SimpleNamespace(name='batch'))
        self.inputs = EpisodeInputs(episode, recordings, dict(left=0., right=.12), self.root / 'run',
                                None, None, SimpleNamespace(write=lambda *a, **k: None))
        self.inputs.directory.mkdir()
        self.patch_prepare = patch.object(measurements, 'prepare_detections', side_effect=self.prepare_detections)
        self.patch_detection = patch.object(detection, 'cached', side_effect=self.detect)
        self.patch_frontend = patch.object(vio_assets, 'track_cameras', return_value={'front': (), 'rear': ()})
        for patched in (self.patch_prepare, self.patch_detection, self.patch_frontend):
            patched.start()
            self.addCleanup(patched.stop)

    def poses(self, arm, times):
        poses = np.tile(np.eye(4), (len(times), 1, 1))
        poses[:, 0, 3] = .12 * times if arm == 'left' else .3 - .08 * times
        return poses

    def prepare_detections(self, episode, arm, recording, **kwargs):
        cache = layout.metadata(episode.root, 'cache/environment_tags') / arm
        report = self.detect(episode.recordings[arm], cache)
        board = poster_layout.load(episode.scene.tag_layout)
        return detection.DetectionSnapshot(cache, board, self.detections[arm], report)

    def detect(self, video, cache, *args, **kwargs):
        observations = self.detections[video.stem]
        cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache / 'observations.npz', **observations.__dict__)
        return {}

    def test_arm_seed_uses_observations_without_a_run_directory(self):
        from umi.core.geometry import imu_from_camera
        from umi.core.timing import video_to_imu_seconds
        from umi.perception.poster.geometry import camera_model
        from umi.reconstruction.backends.poster_vio.initialize import seed_arm
        from umi.reconstruction.backends.poster_vio.models import NaturalCamera

        inputs = vio_input(self.inputs, prepare_detections=False)
        board = poster_layout.load(inputs.tag_layout)
        recording = inputs.recordings['left']
        measured = recording.camera.measurements['rear']
        rear = NaturalCamera(np.linalg.inv(imu_from_camera(measured)), camera_model(measured))
        times = video_to_imu_seconds(recording.video_times_s,
                                    recording.camera.measurements['front']['cam_time_offset_ns'])

        with patch.object(Path, 'open', side_effect=AssertionError('seed must use in-memory observations')):
            initial = seed_arm('left', self.detections['left'], board, recording.imu, times, rear,
                               inputs.parameters, inputs.fusion, rear_offset_ns=measured['cam_time_offset_ns'],
                               keyframe_maximum_dt_s=inputs.options.keyframes.maximum_dt_s)

        self.assertFalse((inputs.directory / 'poster_vio').exists())
        np.testing.assert_array_equal(initial.node_times[initial.tag_indices], initial.tags.times)
        self.assertTrue(np.isfinite(initial.poses).all())

    def test_arm_seed_bridges_long_gap_without_recovery_trigger(self):
        from umi.core.geometry import imu_from_camera
        from umi.core.timing import video_to_imu_seconds
        from umi.perception.poster.geometry import camera_model
        from umi.reconstruction.backends.poster_vio.initialize import seed_arm
        from umi.reconstruction.backends.poster_vio.models import NaturalCamera

        inputs = vio_input(self.inputs, prepare_detections=False)
        board = poster_layout.load(inputs.tag_layout)
        recording = inputs.recordings['left']
        measured = recording.camera.measurements['rear']
        rear = NaturalCamera(np.linalg.inv(imu_from_camera(measured)), camera_model(measured))
        times = video_to_imu_seconds(recording.video_times_s,
                                    recording.camera.measurements['front']['cam_time_offset_ns'])
        detections = self.detections['left']
        sample_times = detections.video_times_s
        mid = sample_times[0] + 0.5 * (sample_times[-1] - sample_times[0])
        drop = (sample_times >= mid - 0.2) & (sample_times <= mid + 0.2)
        usable = detections.usable & ~drop[detections.sample_indices]
        gapped = replace(detections, usable=usable)
        parameters = inputs.parameters.with_overrides({'poster_vio.maximum_observation_gap_s': 1.0})

        initial = seed_arm('left', gapped, board, recording.imu, times, rear,
                           parameters, inputs.fusion, rear_offset_ns=measured['cam_time_offset_ns'],
                           keyframe_maximum_dt_s=inputs.options.keyframes.maximum_dt_s)
        self.assertNotIn('recovery_trigger', initial.inertial)
        self.assertGreater(initial.inertial.get('imu_bridged_nodes', 0), 0)

    def test_two_arms_arbitrary_poster_and_front_time_offset_recover_metric_poses(self):
        messages = []
        with patch.object(self.inputs.console, 'write', side_effect=lambda message, **kwargs: messages.append(message)):
            request, arms, board_seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        events = []

        def progress(event, **details):
            events.append((event, details))
            messages.append(poster_vio._solver_message(event, details))

        with patch.object(refinement, '_recover_final_states', wraps=refinement._recover_final_states) as recover:
            result = solve_joint_poster_imu(request.problem(), arms, board_seed, progress=progress)
        self.assertTrue(any(event == 'iteration' and 'error_after' in details for event, details in events))
        recover.assert_called_once()
        self.assertEqual([message for message in messages if message.startswith('VIO 阶段')], [
            'VIO 阶段 · 准备每手初值', 'VIO 阶段 · 组装视觉观测', 'VIO 阶段 · 冻结求解输入',
            'VIO 阶段 · 联合求解', 'VIO 阶段 · 恢复全帧轨迹', 'VIO 阶段 · 最终验收',
        ])
        self.assertEqual(result.quality.status, 'solved')
        expected_gravity = self.board_pose[:3, :3].T @ [0., 0., -9.81]
        for item in arms:
            np.testing.assert_allclose(item.gravity_m_s2, expected_gravity, atol=1e-6)
            expected = np.linalg.inv(self.board_pose) @ self.poses(item.arm, item.times_s)
            np.testing.assert_allclose(result.trajectories[item.arm], expected, atol=1e-5)
            self.assertEqual(result.arm_evidence[item.arm]['natural_tracks'], 0)
            self.assertTrue((self.inputs.directory / 'poster_vio' / item.arm / 'numerical_inputs.npz').is_file())
        self.assertTrue((self.inputs.directory / 'poster_vio/inputs.json').is_file())

    def test_deferred_front_video_renders_in_background_once(self):
        from threading import Event

        started, release = Event(), Event()
        video = object()

        def render(lens):
            self.assertEqual(lens, 'front')
            started.set()
            self.assertTrue(release.wait(timeout=5))
            return video

        recording = SimpleNamespace(lens_video=render, render_lens=render, lens_videos=())
        inputs = SimpleNamespace(arms=('left',), recordings={'left': recording}, parallel_arms=True)
        with poster_vio_inputs.preparation_jobs(inputs) as jobs:
            try:
                self.assertTrue(started.wait(timeout=5))
                future = jobs.front_video_futures['left']
                self.assertFalse(future.done())
                jobs.start_deferred_front_videos()
                self.assertIs(jobs.front_video_futures['left'], future)
            finally:
                release.set()
            jobs.wait_for_front_videos()
            self.assertIs(future.result(), video)

    def test_collection_switch_skips_kit_base_tag_assets(self):
        for index, arm in enumerate(('left', 'right'), start=2):
            self.inputs.recordings[arm].camera.base_tag = dict(
                id=index, size_mm=13.0, dictionary='DICT_4X4_100')
        self.inputs.episode.scene.poster_vio_base_tag_enabled = False
        request, _, _ = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        self.assertEqual(request.base_tag_specs, {})
        for arm in ('left', 'right'):
            self.assertFalse((self.inputs.directory / f'poster_vio/{arm}/base_tag_observations.npz').exists())

    def test_route_publishes_optimized_exposure_nodes_and_truthful_support_masks(self):
        written = {}

        def write(inputs, arm, trajectory, coordinate):
            written[arm] = trajectory
            return object(), None

        with patch.object(publication, 'write_arm_result', side_effect=write):
            solved = poster_vio.execute_task(vio_input(self.inputs))
            self.assertFalse(written)
            result = publication.write_backend_result(self.inputs, solved)
        self.assertEqual(set(result.tracks), {'left', 'right'})
        self.assertEqual(result.coordinates.backend, 'poster_vio')
        self.assertEqual(result.coordinates.axes, 'poster_plane')
        expected_gravity = self.board_pose[:3, :3].T @ [0., 0., -9.81]
        expected_transform = poster_plane_frame_transform(
            poster_layout.load().sheet_size_m, gravity_in_board=expected_gravity)
        np.testing.assert_allclose(result.coordinates.T_output_board, expected_transform, atol=1e-6)
        for arm, trajectory in written.items():
            recording = self.inputs.recordings[arm]
            expected_times = recording.video_times_s + .023
            expected = expected_transform @ np.linalg.inv(self.board_pose) @ self.poses(arm, expected_times)
            np.testing.assert_allclose(trajectory.T_reference_imu, expected, atol=1e-5)
            np.testing.assert_allclose(
                trajectory.evidence['poster_vio']['gravity_output_m_s2'],
                expected_transform[:3, :3] @ expected_gravity, atol=1e-5)
            self.assertFalse(trajectory.tracked.any())
            self.assertFalse(trajectory.front_tracked.any())
            self.assertEqual(trajectory.evidence['environment_poster']['status'], 'fused')

    def test_replay_publishes_both_arms_without_recomputing_observations(self):
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        with patch.object(poster_vio, 'prepare_task_inputs', side_effect=AssertionError('must use frozen inputs')), \
             patch.object(publication, 'write_arm_result', return_value=(object(), None)) as write:
            solved = poster_vio.replay_task(vio_input(self.inputs), request=request, arms=arms, board_seed=seed)
            result = publication.write_backend_result(self.inputs, solved)

        self.assertEqual(set(result.tracks), {'left', 'right'})
        self.assertEqual(result.coordinates.backend, 'poster_vio')
        self.assertEqual([call.args[1] for call in write.call_args_list], ['left', 'right'])

    def test_route_rejects_partial_replay_and_bad_second_arm_before_writing(self):
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        with self.assertRaisesRegex(ValueError, '一起提供'):
            poster_vio.replay_task(vio_input(self.inputs), request=None, arms=arms, board_seed=seed)
        bad_arm = replace(arms[1], times_s=arms[1].times_s + .1)
        with patch.object(publication, 'write_arm_result') as write, self.assertRaises(ValueError):
            poster_vio.replay_task(vio_input(self.inputs), request=request, arms=(arms[0], bad_arm), board_seed=seed)
        write.assert_not_called()

    def test_invalid_imu_cannot_be_hidden_by_clipping_observations(self):
        recording = self.inputs.recordings['left']
        self.inputs.recordings['left'] = SimpleNamespace(**(recording.__dict__ | {'imu': recording.imu[100:]}))
        with self.assertRaisesRegex(ValueError, '曝光'):
            poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))

    def feature_tracks(self, video, streams, **kwargs):
        result = {}
        for stream in streams:
            nodes = stream.node_indices[::3]
            offset = self.inputs.recordings[video.stem].camera.measurements[stream.camera]['cam_time_offset_ns'] / 1e9
            true_poses = np.linalg.inv(self.board_pose) @ self.poses(video.stem, stream.video_times_s[::3] + offset)
            cameras = true_poses @ np.linalg.inv(stream.camera_from_imu)
            tracks = []
            for track_id in range(3):
                point = cameras[0, :3, :3] @ [.1 * track_id, .1, 1.3] + cameras[0, :3, 3]
                in_camera = np.einsum('nji,nj->ni', cameras[:, :3, :3], point - cameras[:, :3, 3])
                tracks.append(dict(track_id=track_id, node_indices=nodes,
                    pixels=stream.model.project(in_camera), initial_point_m=point, camera=stream.camera))
            result[stream.camera] = tuple(tracks)
        return result

    def test_arm_and_camera_landmarks_with_identical_ids_stay_in_separate_namespaces(self):
        with patch.object(vio_assets, 'track_cameras', side_effect=self.feature_tracks):
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        solved = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(solved.quality.status, 'solved')
        for arm in request.arms:
            evidence = solved.arm_evidence[arm]
            self.assertEqual(evidence['natural_tracks'], 6)
            for lens in ('front', 'rear'):
                camera = evidence['natural_by_camera'][lens]
                self.assertEqual(camera['tracks'], 3)
                self.assertGreater(len(camera['support_imu_times_s']), 0)
                self.assertLess(camera['reprojection_rms_px'], 1e-5)
            with np.load(self.inputs.directory / 'poster_vio' / arm / 'numerical_inputs.npz') as arrays:
                self.assertIn('track_front_0_pixels', arrays)
                self.assertIn('track_rear_0_pixels', arrays)

    def test_route_records_front_and_rear_support_separately(self):
        written = {}
        def write(inputs, arm, trajectory, coordinate):
            written[arm] = trajectory
            return object(), None
        with patch.object(vio_assets, 'track_cameras', side_effect=self.feature_tracks), \
                patch.object(publication, 'write_arm_result', side_effect=write):
            result = poster_vio.execute_task(vio_input(self.inputs))
        self.assertEqual(result.coordinates.axes, 'poster_plane')
        expected_transform = poster_plane_frame_transform(
            poster_layout.load().sheet_size_m,
            gravity_in_board=self.board_pose[:3, :3].T @ [0., 0., -9.81],
        )
        for arm, trajectory in written.items():
            self.assertTrue(trajectory.front_tracked.any())
            self.assertFalse(trajectory.front_tracked.all())
            self.assertTrue(np.all(trajectory.tracked | ~trajectory.front_tracked))
            provenance = trajectory.evidence['frame_provenance']
            self.assertTrue(any('front' in row['visual_lenses'] for row in provenance))
            self.assertTrue(any('rear' in row['visual_lenses'] for row in provenance))
            expected = expected_transform @ np.linalg.inv(self.board_pose) @ self.poses(
                arm, self.inputs.recordings[arm].video_times_s + .023)
            np.testing.assert_allclose(trajectory.T_reference_imu, expected, atol=1e-5)

    def test_rear_features_never_become_front_support(self):
        def rear_only(video, streams, **kwargs):
            return self.feature_tracks(video, streams) | {'front': ()}

        written = {}
        def write(inputs, arm, trajectory, coordinate):
            written[arm] = trajectory
            return object(), None

        with patch.object(vio_assets, 'track_cameras', side_effect=rear_only), \
                patch.object(publication, 'write_arm_result', side_effect=write):
            poster_vio.execute_task(vio_input(self.inputs))
        for trajectory in written.values():
            self.assertTrue(trajectory.tracked.any())
            self.assertFalse(trajectory.front_tracked.any())
            self.assertTrue(all(row['visual_lenses'] in ([], ['rear'])
                                for row in trajectory.evidence['frame_provenance']))

    def test_replay_rejects_front_extrinsic_inconsistent_with_frozen_camera(self):
        with patch.object(vio_assets, 'track_cameras', side_effect=self.feature_tracks):
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        cameras = dict(arms[0].natural_cameras)
        changed_ext = cameras['front'].T_cam_imu.copy()
        changed_ext[0, 3] += .02
        cameras['front'] = replace(cameras['front'], T_cam_imu=changed_ext)
        bad_arm = replace(arms[0], natural_cameras=cameras)
        with self.assertRaisesRegex(ValueError, 'front.*标定'):
            poster_vio.replay_task(vio_input(self.inputs), request=request, arms=(bad_arm, arms[1]), board_seed=seed)

    def test_request_natural_tracks_are_validated_even_when_not_on_arm_input(self):
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        invalid_tracks = (
            dict(track_id=1, node_indices=np.array([0., .5]), pixels=np.zeros((2, 2)), initial_point_m=np.ones(3)),
            dict(track_id=1.5, node_indices=np.array([0, 2]), pixels=np.zeros((2, 2)), initial_point_m=np.ones(3)),
            dict(track_id=2),
        )
        for track in invalid_tracks:
            changed = replace(request, observations=(replace(request.observations[0], natural_tracks=(track,)),
                                                     request.observations[1]))
            with self.subTest(track=track), self.assertRaises(ValueError):
                solve_joint_poster_imu(changed.problem(), arms, seed)

    def test_gyro_and_bad_imu_contracts_fail_before_gtsam(self):
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        for imu in (np.empty((0, 7)), np.full_like(arms[0].imu, np.nan), arms[0].imu[::-1]):
            with self.subTest(imu_shape=imu.shape), self.assertRaisesRegex(ValueError, 'IMU'):
                solve_joint_poster_imu(request.problem(), (replace(arms[0], imu=imu), arms[1]), seed)

    def test_biased_second_arm_gravity_fails_before_joint_graph(self):
        recording = self.inputs.recordings['right']
        imu = recording.imu.copy()
        imu[:, 4:7] = Rotation.from_euler('x', 30., degrees=True).apply(imu[:, 4:7])
        self.inputs.recordings['right'] = SimpleNamespace(**(recording.__dict__ | {'imu': imu}))
        with self.assertRaisesRegex(ValueError, '重力方向'):
            poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))

    def test_finite_optimizer_output_does_not_bypass_pixel_quality_gate(self):
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        pixels = arms[0].pixels.copy()
        pixels[5] += [150., -100.]
        changed_arm = replace(arms[0], observation=replace(arms[0].observation, tag_corners_px=pixels),
                              parameters=arms[0].parameters.with_overrides(
            {'poster_vio.culling.maximum_rounds': 0}))
        changed_request = replace(request, observations=(replace(request.observations[0], tag_corners_px=pixels),
                                                         request.observations[1]))
        solved = solve_joint_poster_imu(changed_request.problem(), (changed_arm, arms[1]), seed)
        self.assertEqual(solved.quality.status, 'rejected')
        self.assertTrue(np.isfinite(solved.trajectories['left']).all())


class PosterVioPublicationTests(unittest.TestCase):
    def test_no_map_workflow_publication_reuse_viewer_and_atomic_failure(self):

        from umi.viewer import maps
        from umi.scene import schedule as workflow
        from umi.scene.maps import binding as lifecycle_binding
        from umi.store.task_results import read_arm_summary

        boundary = self.enterContext(PosterIndependentWorkspace())
        boundary.configure('poster_vio', confirmed=True)
        numerical = self.enterContext(PosterVioWorkspace())
        helper = boundary.helper
        for arm, path in helper.recording_paths.items():
            prepared = numerical.inputs.recordings[arm]
            helper.cameras[path] = replace(helper.cameras[path], measurements=prepared.camera.measurements)
            helper.prepared_recordings[path] = replace(helper.prepared_recordings[path],
                video_times_s=prepared.video_times_s, imu=prepared.imu)
        plan = helper.batch_root / '.pipeline/map_epochs.yaml'
        plan.write_text('invalid: [this map plan must not be read')
        with patch.object(lifecycle_binding, 'bind_map', side_effect=AssertionError('must not bind a map')), \
                patch('umi.scene.episode.run.validate_engines', side_effect=AssertionError('must not require ORB')), \
                patch.object(vio_assets, 'track_cameras', side_effect=numerical.feature_tracks):
            result = workflow.run_episode(helper.episode_path)
        self.assertEqual(result['status'], 'ok')
        output = helper.task_root / 'results'
        manifest = json.loads((output / 'episode.json').read_text())
        run = result_paths(output).evidence
        self.assertEqual(manifest['kind'], 'umi_scene_episode')
        self.assertEqual(manifest['schema_version'], 9)
        self.assertIsNone(manifest['coordinates']['source_map'])
        self.assertIsNone(manifest['inputs']['scene_map_sha256'])
        self.assertIsNone(manifest['inputs']['map_epoch_plan_sha256'])
        self.assertEqual(manifest['coordinates']['backend'], 'poster_vio')
        self.assertFalse(manifest['arm_results']['left']['fusion']['scene_map_priors_used'])
        for arm in ('left', 'right'):
            summary = read_arm_summary(output / arm)
            self.assertEqual(summary['mode'], 'poster')
            self.assertEqual(maps.load(output / arm, summary)['maps'], [])
            with (run / arm / 'details/frames.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row['front_lens_tracked'] == '0' for row in rows))
            self.assertTrue(any('rear' in row['visual_lenses'].split('|') for row in rows))
            for row in rows:
                self.assertEqual(row['front_lens_tracked'] == '1', 'front' in row['visual_lenses'].split('|'))
            with np.load(run / 'poster_vio' / arm / 'numerical_inputs.npz') as arrays:
                self.assertNotIn('track_front_0_pixels', arrays)
                self.assertIn('track_rear_0_pixels', arrays)
        self.assertTrue((run / 'poster_vio/left/numerical_inputs.npz').is_file())
        self.assertIn('poster_vio/left/numerical_inputs.npz', manifest['evidence_assets'])
        self.assertIn('poster_vio/quality.json', manifest['evidence_assets'])
        diagnostics = json.loads((run / manifest['diagnostics']).read_text())
        quality = json.loads((run / diagnostics['poster_vio_quality']).read_text())
        self.assertTrue(quality['arms']['left']['tag_metrics'])
        self.assertNotIn('poster_vio', diagnostics['arms']['left']['fusion'])
        self.assertEqual(workflow.run_episode(helper.episode_path)['status'], 'skipped')
        previous = output.resolve()
        with patch.object(poster_vio, 'prepare_task_inputs', side_effect=ValueError('invalid synthetic inputs')):
            with self.assertRaisesRegex(ValueError, 'invalid synthetic'):
                workflow.run_episode(helper.episode_path, force=True)
        self.assertEqual(output.resolve(), previous)
        (run / 'poster_vio/left/numerical_inputs.npz').write_bytes(b'changed numerical evidence')
        with self.assertRaisesRegex(ValueError, '资产'):
            workflow.run_episode(helper.episode_path)

    def test_recovery_support_gap_and_fallback_input_rewrite(self):
        from umi.reconstruction.backends.poster_vio import recovery

        node_times = np.array([0.0, 1.0, 2.5, 4.0, 5.0])
        tags = SimpleNamespace(
            times=np.array([0.0, 1.0, 4.0]),
            holdout=np.array([False, False, False]),
            initialized=np.array([True, True, True]),
            single_tag=np.array([False, False, False]),
        )
        base = SimpleNamespace(times=np.array([2.5]), target_arms=('right',))
        arm_stub = SimpleNamespace(
            arm='left',
            initial=SimpleNamespace(node_times=node_times, tags=tags),
            base=base,
        )
        events = recovery.support_events(arm_stub, {'rear': (), 'front': ()})
        np.testing.assert_allclose(events, [0.0, 1.0, 2.5, 4.0, 5.0])
        self.assertAlmostEqual(
            recovery.potential_support_gap(arm_stub, {'rear': (), 'front': ()}),
            1.5,
        )
        self.assertAlmostEqual(
            recovery.potential_support_gap(
                SimpleNamespace(arm='left', initial=arm_stub.initial, base=None),
                {'rear': (), 'front': ()},
            ),
            3.0,
        )

        # Verify shared fallback rewrite updates assets, track counts, and frontend diagnostics.
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / 'rewrite_run'
            vio_dir = run_dir / 'poster_vio'
            vio_dir.mkdir(parents=True)
            (vio_dir / 'inputs.json').write_text(json.dumps({
                'assets': {'old': 'hash'},
                'diagnostics': {'left': {'frontend': {'rear': {'flow_backend': 'lk_cpu'}}}},
            }), encoding='utf-8')
            fake_inputs = SimpleNamespace(directory=run_dir)
            fake_arm = SimpleNamespace(
                arm='left',
                natural_tracks=({'camera': 'rear'}, {'camera': 'front'}, {'camera': 'front'}),
            )
            with patch.object(vio_assets, 'write_numerical_inputs', return_value={'new': 'sha'}):
                recovery._rewrite_inputs_after_fallback(
                    fake_inputs,
                    (fake_arm,),
                    extra_fields={'flow_backend_upgrade': {'upgraded_arms': ['left']}},
                    new_frontend_diag={'left': {'rear': {'flow_backend': 'dis_cuda'}}},
                )
            rewritten = json.loads((vio_dir / 'inputs.json').read_text(encoding='utf-8'))
            self.assertEqual(rewritten['assets'], {'new': 'sha'})
            self.assertEqual(rewritten['flow_backend_upgrade'], {'upgraded_arms': ['left']})
            self.assertEqual(rewritten['diagnostics']['left']['feature_tracks'], 3)
            self.assertEqual(rewritten['diagnostics']['left']['feature_tracks_by_camera'], {'front': 2, 'rear': 1})
            self.assertEqual(rewritten['diagnostics']['left']['frontend']['rear']['flow_backend'], 'dis_cuda')



