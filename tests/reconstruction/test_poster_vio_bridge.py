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
from umi.solve.take.inputs import detections as measurements
from umi.solve.take import run as publication
from umi.store import layout
from umi.solve.take.inputs.prepare import EpisodeInputs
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

    def test_replay_rejects_rear_extrinsic_and_model_even_without_natural_tracks(self):
        for with_features in (False, True):
            with self.subTest(with_features=with_features):
                if with_features:
                    with patch.object(vio_assets, 'track_cameras', side_effect=self.feature_tracks):
                        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
                else:
                    request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
                    self.assertFalse(arms[0].natural_tracks)

                shifted = arms[0].T_cam_imu.copy()
                shifted[0, 3] += 0.010
                bad_ext_arm = replace(arms[0], T_cam_imu=shifted)
                with self.assertRaisesRegex(ValueError, 'rear.*标定'):
                    poster_vio.replay_task(
                        vio_input(self.inputs), request=request, arms=(bad_ext_arm, arms[1]), board_seed=seed,
                    )

                bad_model = replace(arms[0].camera_model, fx=arms[0].camera_model.fx + 5.0)
                bad_model_arm = replace(arms[0], camera_model=bad_model)
                with self.assertRaisesRegex(ValueError, 'rear.*标定'):
                    poster_vio.replay_task(
                        vio_input(self.inputs), request=request, arms=(bad_model_arm, arms[1]), board_seed=seed,
                    )

                if 'rear' in (arms[0].natural_cameras or {}):
                    cameras = dict(arms[0].natural_cameras)
                    bad_rear = cameras['rear'].T_cam_imu.copy()
                    bad_rear[0, 3] += 0.010
                    cameras['rear'] = replace(cameras['rear'], T_cam_imu=bad_rear)
                    bad_override_arm = replace(arms[0], natural_cameras=cameras)
                    with self.assertRaisesRegex(ValueError, 'rear.*标定'):
                        poster_vio.replay_task(
                            vio_input(self.inputs), request=request, arms=(bad_override_arm, arms[1]), board_seed=seed,
                        )

    def test_bridge_windows_prevent_reexpansion_localize_holdout_and_cap_budget(self):
        from umi.reconstruction.backends.poster_vio import recovery

        times = np.arange(101) * 0.1
        arm = SimpleNamespace(times_s=times, pixels=np.zeros((0, 4, 2)), tag_indices=np.zeros(0, dtype=int),
                              tag_holdout_mask=np.zeros(0, dtype=bool), natural_tracks=())
        frames = [dict(position_supported=True, video_time_s=float(t)) for t in times]
        base = dict(position_support=dict(frames=frames))
        prev = dict(imu_windows_s=[[3.0, 6.0]])

        # No new anomaly must NOT re-expand [3, 6] to [1.5, 7.5].
        self.assertEqual(
            recovery.arm_bridge_windows(arm, 0.0, base, prev, min_gap_s=0.8, margin_s=1.5),
            [],
        )

        # A new anomaly far away expands ONLY itself, keeping prev [1.0, 2.0] unexpanded.
        natural = dict(status='rejected', observations=[dict(node=80, error_px=15.0)])
        windows_with_prev = recovery.arm_bridge_windows(
            arm, 0.0, dict(base, natural_holdout=natural), dict(imu_windows_s=[[1.0, 2.0]]),
            min_gap_s=0.8, margin_s=1.5,
        )
        self.assertEqual(windows_with_prev, [(1.0, 2.0), (6.5, 9.5)])

        # Rejected holdout without per-frame peaks does not flood the whole clip;
        # with per-frame peaks it localizes strictly around the failing node.
        tag_no_peaks = dict(status='rejected', imu_times_s=times[::5].tolist())
        self.assertEqual(
            recovery.arm_bridge_windows(arm, 0.0, dict(base, holdout=tag_no_peaks), None, min_gap_s=0.8, margin_s=1.5),
            [],
        )
        tag_localized = dict(
            status='rejected',
            maximum_rms_px=5.0,
            imu_times_s=times[::5].tolist(),
            frame_peak_whitened_px={10: 1.2, 50: 12.4, 90: 1.1},
        )
        self.assertEqual(
            recovery.arm_bridge_windows(arm, 0.0, dict(base, holdout=tag_localized), None, min_gap_s=0.8, margin_s=1.5),
            [(3.5, 6.5)],
        )

        # Rejected natural_holdout alone produces a localized bridge window.
        natural_mid = dict(status='rejected', observations=[dict(node=50, error_px=15.0)])
        self.assertEqual(
            recovery.arm_bridge_windows(arm, 0.0, dict(base, natural_holdout=natural_mid), None, min_gap_s=0.8, margin_s=1.5),
            [(3.5, 6.5)],
        )

        # Budget must never exceed maximum_tracks.
        self.assertEqual(recovery.windowed_front_track_budget(16, [(0.0, 1.0)], 0.0, 10.0), 16)
        self.assertEqual(recovery.windowed_front_track_budget(100, [(0.0, 1.0)], 0.0, 10.0), 32)

        # Candidate front replacement is strictly lexicographic: gap first, then node count, then tracks.
        def _tracks_at(nodes, count=3):
            return tuple(
                dict(track_id=tid, camera='front', node_indices=np.array(nodes, dtype=int),
                     holdout_mask=np.zeros(len(nodes), dtype=bool))
                for tid in range(count)
            )

        existing_front = _tracks_at([20, 40, 60, 80], count=3)  # 2, 4, 6, 8 s -> max gap 2.0 s
        worse_new_zone = _tracks_at([10, 20, 30], count=3)      # 1, 2, 3 s -> max gap 7.0 s
        worse_more_tracks = _tracks_at([20, 40, 60], count=8)   # 2, 4, 6 s -> max gap 4.0 s
        better_gap = _tracks_at([10, 20, 30, 40, 50, 60, 70, 80, 90], count=3)  # max gap 1.0 s
        self.assertFalse(recovery._front_candidate_improves(arm, (), existing_front, worse_new_zone))
        self.assertFalse(recovery._front_candidate_improves(arm, (), existing_front, worse_more_tracks))
        self.assertTrue(recovery._front_candidate_improves(arm, (), existing_front, better_gap))
        self.assertFalse(recovery._front_candidate_improves(arm, (), existing_front, existing_front))

        # Multi-window budget apportionment never exceeds total_budget and diagnostics aggregate cleanly.
        alloc = recovery._allocate_window_budgets([(0.0, 2.0), (4.0, 6.0), (8.0, 10.0)], 32)
        self.assertEqual(alloc, [11, 11, 10])
        self.assertEqual(sum(alloc), 32)
        merged_diag: dict = {}
        for count in alloc:
            recovery._merge_front_diagnostics(
                merged_diag,
                {'front': dict(flow_backend='lk_cpu', retained_tracks=count, created_tracks=count * 2)},
            )
        self.assertEqual(merged_diag['front']['retained_tracks'], 32)
        self.assertEqual(merged_diag['front']['created_tracks'], 64)
        self.assertEqual(len(merged_diag['front']['window_segments']), 3)

        # Disjoint windows are tracked as independent segments with unique track_ids.
        seg_calls = []

        def fake_track(video, streams, **kwargs):
            seg_calls.append((float(streams[0].video_times_s[0]), float(streams[0].video_times_s[-1])))
            return {'front': (dict(track_id=0, camera='front', node_indices=streams[0].node_indices[:3]),)}

        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        task_in = vio_input(self.inputs)
        rec = task_in.recordings['left']
        out_times = rec.video_times_s + rec.camera.measurements['front']['cam_time_offset_ns'] * 1e-9
        with patch.object(vio_assets, 'track_cameras', side_effect=fake_track):
            seg_tracks = recovery._track_front_windows(
                task_in,
                'left',
                0,
                rec,
                out_times,
                arms[0].times_s,
                arms[0].seed_poses,
                arms[0].natural_cameras['front'],
                {},
                [(float(out_times[0]), float(out_times[10])), (float(out_times[20]), float(out_times[-1]))],
                arm_options=task_in.options,
                eff_max_features=100,
                budget=32,
                mask_path=rec.camera.files['mask'],
                diagnostics={},
            )
        self.assertEqual(len(seg_calls), 2)
        self.assertEqual([t['track_id'] for t in seg_tracks], [0, 1])

    def test_report_uses_effective_poster_vio_gap_limit_and_whitened_rms(self):
        from umi.solve.take.publish import _format_episode_report

        self.inputs.episode.scene.parameters = self.inputs.episode.scene.parameters.with_overrides({
            'poster_vio.maximum_position_support_gap_s': 0.9,
        })
        task_in = vio_input(self.inputs)
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(task_in)
        solved = poster_vio.replay_task(task_in, request=request, arms=arms, board_seed=seed)
        tracks = {}
        for arm, traj in solved.trajectories.items():
            tracks[arm] = SimpleNamespace(metadata=dict(
                duration_s=1.8,
                path_length_m=0.4,
                constraint_fraction=dict(full=1.0),
                fusion=traj.evidence,
                localization={},
            ))
        coords = SimpleNamespace(backend='poster_vio', scope='task_poster', uses_map=False)
        episode = SimpleNamespace(**(self.inputs.episode.__dict__ | {
            'instruction': 'test',
            'synchronization': {'method': 'single_camera', 'confirmed': True, 'note': ''},
        }))
        report = _format_episode_report(
            episode,
            tracks,
            common_interval_s=[0.1, 1.9],
            coordinates=coords,
            evidence={},
            video_offsets_s={arm: 0.0 for arm in tracks},
            preflight=None,
            tag_distance={},
        )
        self.assertIn('上限 0.9 s', report)
        self.assertNotIn('上限 2 s', report)
        self.assertIn('白化', report)

    def test_per_frame_natural_geometry_and_deterministic_support_diagnostics(self):
        import csv
        from umi.reconstruction.estimation.constraint_quality import position_support
        from umi.solve.take.publish import _write_frame_provenance
        from umi.viewer.trajectory import read_frames

        with patch.object(vio_assets, 'track_cameras', side_effect=self.feature_tracks):
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        solved = poster_vio.replay_task(vio_input(self.inputs), request=request, arms=arms, board_seed=seed)
        left_traj = solved.trajectories['left']
        rear_geom = left_traj.evidence['poster_vio']['natural_by_camera']['rear']['geometry_summary']
        self.assertGreater(rear_geom['frames_with_landmarks'], 0)
        self.assertIsNotNone(rear_geom['median_spatial_spread'])
        self.assertIsNotNone(rear_geom['median_spatial_isotropy'])
        self.assertIsNotNone(rear_geom['median_occupied_grid_ratio'])
        self.assertIsNotNone(rear_geom['zero_landmark_frame_ratio'])
        self.assertIsNotNone(rear_geom['median_depth_m'])

        # Direct unit check: collinear vs cross distribution have identical spatial_spread,
        # but spatial_isotropy cleanly separates collinear (0.0) from isotropic cross (1.0),
        # and zero_landmark_frame_ratio accounts for sampled frames without landmarks.
        from umi.reconstruction.backends.poster_vio.observations.quality import _camera_natural_geometry

        collinear_pts = np.array([[584.0, 960.0], [584.0, 960.0], [1336.0, 960.0], [1336.0, 960.0]])
        cross_pts = np.array([[584.0, 960.0], [1336.0, 960.0], [960.0, 584.0], [960.0, 1336.0]])
        nodes_col = np.zeros(4, dtype=int)
        depths = np.full(4, 2.0)
        t_arr = np.arange(10) * 0.1
        _, _, spr_col, iso_col, occ_col, sum_col = _camera_natural_geometry(
            nodes_col, collinear_pts, depths, t_arr, 960.0, cx=960.0, cy=960.0, total_sampled_frames=10,
        )
        _, _, spr_crs, iso_crs, occ_crs, sum_crs = _camera_natural_geometry(
            nodes_col, cross_pts, depths, t_arr, 960.0, cx=960.0, cy=960.0, total_sampled_frames=10,
        )
        self.assertAlmostEqual(spr_col[0], spr_crs[0], places=4)
        self.assertEqual(iso_col[0], 0.0)
        self.assertEqual(iso_crs[0], 1.0)
        self.assertGreater(occ_crs[0], occ_col[0])
        self.assertAlmostEqual(sum_col['zero_landmark_frame_ratio'], 0.9, places=4)
        self.assertAlmostEqual(sum_crs['zero_landmark_frame_ratio'], 0.9, places=4)
        prov = left_traj.evidence['frame_provenance']
        self.assertIn('natural_front_count', prov[0])
        self.assertIn('natural_rear_count', prov[0])
        self.assertIn('natural_spatial_spread', prov[0])

        # Verify constraint='imu' with poster support is NOT misclassified as IMU outage,
        # cross_arm-only support gets medium tier with nonzero direct gap, and viewer reads all 4 cross_arm sources.
        times = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        tracked = np.array([True, False, False, False, False, False, True, True, False])
        poster = dict(
            status='fused',
            observation_video_times_s=[0.0, 0.5, 3.0, 3.5, 4.0],
            position_support_video_times_s=[0.5, 3.0, 3.5],
            cross_position_support_video_times_s=[2.0, 3.0, 3.5, 4.0],
            natural_support_video_times_s=[0.0, 3.0, 3.5],
        )
        sup = position_support(times, tracked, poster)
        fake_rec = SimpleNamespace(
            video_times_s=times,
            source_frame_start=0,
            parameters=SimpleNamespace(video=SimpleNamespace(frame_step=1)),
        )
        fake_res = SimpleNamespace(
            tracked=tracked,
            front_tracked=np.zeros(len(times), dtype=bool),
            evidence=dict(
                environment_poster=poster,
                frame_provenance=[
                    dict(constraint='full' if tracked[i] else 'imu', visual_lens='rear' if tracked[i] else None,
                         visual_lenses=['rear'] if tracked[i] else [],
                         natural_front_count=0, natural_rear_count=12 if tracked[i] else 0,
                         natural_spatial_spread=0.45 if tracked[i] else 0.0)
                    for i in range(len(times))
                ],
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / 'frames.csv'
            _write_frame_provenance(csv_path, fake_rec, fake_res, times, sup)
            with csv_path.open(encoding='utf-8', newline='') as f:
                rows = list(csv.DictReader(f))
            # Frame 1 (t=0.5): constraint='imu' but poster_position_supported=1 -> time_since=0, tier=high!
            self.assertEqual(rows[1]['constraint'], 'imu')
            self.assertEqual(rows[1]['position_source'], 'poster')
            self.assertEqual(float(rows[1]['time_since_position_support_s']), 0.0)
            self.assertEqual(rows[1]['quality_tier'], 'high')
            # Frame 4 (t=2.0): cross_arm only -> combined time_since=0, direct time_since=1.5, tier=medium!
            self.assertEqual(rows[4]['position_source'], 'cross_arm')
            self.assertEqual(float(rows[4]['time_since_position_support_s']), 0.0)
            self.assertAlmostEqual(float(rows[4]['time_since_direct_support_s']), 1.5, places=3)
            self.assertEqual(rows[4]['quality_tier'], 'medium')
            # Frame 2 (t=1.0): inside 1.5s gap -> low!
            self.assertEqual(rows[2]['position_source'], 'imu')
            self.assertAlmostEqual(float(rows[2]['position_support_gap_s']), 1.5, places=3)
            self.assertEqual(rows[2]['quality_tier'], 'low')
            # Frame 6 (t=3.0): visual + poster + cross_arm!
            self.assertEqual(rows[6]['position_source'], 'visual_and_poster_and_cross_arm')

            parsed, notes = read_frames(csv_path, times.tolist())
            self.assertEqual(notes, [])
            self.assertEqual(parsed[4]['position_source'], 'cross_arm')
            self.assertEqual(parsed[6]['position_source'], 'visual_and_poster_and_cross_arm')
            self.assertEqual(parsed[6]['natural_rear_count'], 12)
            self.assertAlmostEqual(parsed[6]['natural_spatial_spread'], 0.45, places=4)
            self.assertEqual(parsed[4]['quality_tier'], 'medium')

            # Legacy unknown poster evidence must produce quality_tier='unknown' and empty timing columns.
            unknown_sup = position_support(times, tracked, dict(status='fused', position_support_video_times_s=None))
            unknown_csv = Path(tmp) / 'unknown_frames.csv'
            _write_frame_provenance(unknown_csv, fake_rec, fake_res, times, unknown_sup)
            with unknown_csv.open(encoding='utf-8', newline='') as f:
                unknown_rows = list(csv.DictReader(f))
            self.assertEqual(unknown_rows[0]['quality_tier'], 'unknown')
            self.assertEqual(unknown_rows[0]['time_since_position_support_s'], '')
            self.assertEqual(unknown_rows[0]['position_support_gap_s'], '')



class PosterVioPublicationTests(unittest.TestCase):
    def test_no_map_workflow_publication_reuse_viewer_and_atomic_failure(self):

        from umi.viewer import maps
        from umi.solve import schedule as workflow
        from umi.solve.maps import binding as lifecycle_binding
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
                patch('umi.solve.take.run.validate_engines', side_effect=AssertionError('must not require ORB')), \
                patch.object(vio_assets, 'track_cameras', side_effect=numerical.feature_tracks):
            result = workflow.run_episode(helper.episode_path)
        self.assertEqual(result['status'], 'ok')
        output = helper.task_root / 'results'
        manifest = json.loads((output / 'take.json').read_text())
        run = result_paths(output).evidence
        self.assertEqual(manifest['kind'], 'umi_take')
        self.assertEqual(manifest['schema_version'], 10)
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





