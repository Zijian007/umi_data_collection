"""海报 VIO 的前端、初始化、优化和工作流。"""

from __future__ import annotations

from tests.fakes.poster_vio import observation, solve_joint_poster_imu
from tests.fakes.scene_workspace import poster_fusion_fixture
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import gtsam
import numpy as np
from scipy.spatial.transform import Rotation
from umi.devices.x3.factory_geometry import Kb4Model
from umi.reconstruction.backends.poster_vio.assets import track_cameras
from umi.reconstruction.backends.poster_vio.prepare import PosterVioRequest
from umi.reconstruction.backends.poster_vio.track import (
    FeatureCameraInput,
    bearing_inliers,
    match_revisits,
    subsample_observations,
    track_frames,
)
from umi.reconstruction.backends.poster_vio.models import (
    ArmSolveInput,
    PosterVioObservation,
    PosterVioPolicy,
    PosterVioProblem,
    PosterVioQuality,
    PosterVioResult,
    assess_observations,
    validate_problem,
    validate_result,
)
from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_batch
from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_track
from umi.config.reconstruction import load_reconstruction


class PosterVioContractTests(unittest.TestCase):
    def test_holdout_rejection_distinguishes_pixel_error_and_nonpositive_depth(self):
        from umi.reconstruction.backends.poster_vio.task import _quality_rejection_detail

        holdout = dict(status='rejected', metrics=dict(rms_px=43.07, median_px=1.62), invalid_depth_observations=0,
                       depth_summary=dict(min_m=.2, p01_m=.3))
        solution = SimpleNamespace(arm_evidence={'right': dict(holdout=holdout, natural_holdout=dict(holdout))})
        text = _quality_rejection_detail(solution)
        self.assertIn('标签留出重投影误差超限（RMS 43.07px，中位 1.62px）', text)
        self.assertIn('自然点留出重投影误差超限（RMS 43.07px，中位 1.62px）', text)
        for unused in ('非正深度 0', '受影响时刻 0', '最小深度', 'P01'):
            self.assertNotIn(unused, text)

        holdout.update(invalid_depth_observations=3, depth_summary=dict(min_m=-.08, p01_m=-.04),
                       invalid_depth_details=[dict(imu_time_s=2.), dict(imu_time_s=2.), dict(imu_time_s=3.)])
        solution.arm_evidence['right']['natural_holdout']['invalid_depth_observations'] = 4
        text = _quality_rejection_detail(solution)
        self.assertIn('标签留出存在非正深度（3 个观测，受影响时刻 2', text)
        self.assertIn('最小深度 -0.080m，P01 -0.040m', text)
        self.assertIn('自然点留出存在非正深度（4 个观测', text)

    def request(self) -> PosterVioRequest:
        return PosterVioRequest(
            ('left', 'right'), 'board-sha', (observation('left'), observation('right')),
            {'left': {}, 'right': {}}, {'left': {}, 'right': {}},
            {'scope': 'task_poster', 'frame_id': 'poster:run-1'},
        )

    def test_request_requires_task_poster_and_all_assets(self):
        self.request().validate_assets()
        for change in (
            {'coordinate_record': {'scope': 'shared_scene', 'frame_id': 'scene/map'}},
            {'imu_assets': {'left': {}}},
            {'board_asset_hash': ''},
        ):
            with self.subTest(change=change):
                values = self.request().__dict__ | change
                with self.assertRaises(ValueError):
                    PosterVioRequest(**values).validate_assets()

        with self.assertRaisesRegex(ValueError, '观测对象'):
            validate_problem(PosterVioProblem(('left', 'right'), (observation('left'),)))

    def test_result_requires_all_numerical_trajectories(self):
        trajectory = np.tile(np.eye(4), (2, 1, 1))
        result = PosterVioResult(
            {'left': trajectory, 'right': trajectory.copy()},
            PosterVioQuality('solved', {'left': 2, 'right': 2}, 1.2, {'left': 1., 'right': 1.}),
        )
        validate_result(result, ('left', 'right'))
        with self.assertRaises(ValueError):
            validate_result(result, ('left',))

    def test_quality_gate_rejects_sparse_or_discontinuous_observations(self):
        request = self.request().problem()
        quality = assess_observations(request, PosterVioPolicy(minimum_tag_frames=2,
                                                               maximum_observation_gap_s=.2,
                                                               minimum_time_span_s=.1))
        self.assertEqual(quality.status, 'ready')
        sparse = PosterVioProblem(request.arms,
            tuple(PosterVioObservation(item.arm, np.array([0., .1]), item.tag_ids[:2], item.tag_corners_px[:2])
                  for item in request.observations))
        quality = assess_observations(sparse, PosterVioPolicy(minimum_tag_frames=3))
        self.assertEqual(quality.status, 'insufficient_observations')

    def test_joint_poster_imu_solver_optimizes_shared_board_on_synthetic_observations(self):

        from umi.core.geometry import resample_pose_series

        data = poster_fusion_fixture()
        baseline, times, imu, observations, extrinsics, trajectory, parameters, detections, board, measured, truth, board_pose = data
        rear_times = detections.imu_times_s(measured['cam_time_offset_ns'])
        node_times, tag_indices = np.unique(rear_times, return_inverse=True)
        seed = resample_pose_series(times, truth, node_times)
        points = np.array([board.corners_m[int(tag_id)] for tag_id in detections.tag_ids])
        model = __import__('umi.perception.poster.geometry', fromlist=['camera_model']).camera_model(measured)
        world_point = board_pose[:3, :3] @ np.array([.2, .2, 0.]) + board_pose[:3, 3]
        natural_nodes = np.array([0, len(node_times) // 2, len(node_times) - 1])
        natural_pixels = []
        for node in natural_nodes:
            in_body = seed[node, :3, :3].T @ (world_point - seed[node, :3, 3])
            in_camera = extrinsics['rear'][:3, :3] @ in_body + extrinsics['rear'][:3, 3]
            natural_pixels.append(model.project(in_camera[None, ...])[0])
        natural_tracks = (dict(track_id=7, node_indices=natural_nodes,
                               pixels=np.asarray(natural_pixels), initial_point_m=world_point),)
        problem = PosterVioProblem(('left',), (PosterVioObservation('left', rear_times,
            detections.tag_ids, detections.corners_px, natural_tracks),))
        validate_problem(problem)
        result = solve_joint_poster_imu(problem, (ArmSolveInput(
            problem.observations[0], node_times, imu, seed, extrinsics['rear'],
            model, points, tag_indices,
            trajectory.fusion, parameters),), board_pose)
        self.assertEqual(result.quality.status, 'solved')
        self.assertLess(result.quality.reprojection_rms_px, 1e-3)


class PosterVioFrontendTests(unittest.TestCase):
    def setUp(self):
        self.parameters = load_reconstruction().poster_vio
        self.model = Kb4Model(500., 500., 960., 960., 0., 0., 0., 0.)
        self.poses = np.tile(np.eye(4), (4, 1, 1))
        self.poses[:, 0, 3] = np.arange(4) * .05
        self.times = np.arange(4) * .1
        self.points = np.array([[x, y, 2.] for x in np.linspace(-.6, .6, 7)
                                for y in np.linspace(-.5, .5, 6)])
        self.images = []
        for pose in self.poses:
            image = np.zeros((1920, 3840), dtype=np.uint8)
            pixels = self.model.project(self.points - pose[:3, 3])
            for pixel in pixels:
                center = tuple(np.round(pixel).astype(int))
                cv2.rectangle(image, (center[0] - 4, center[1] - 4), (center[0] + 4, center[1] + 4), 255, -1)
            self.images.append(image)

    def container(self, *, truncate=False, changed_time=False):
        images = self.images[:2] if truncate else self.images
        frames = [SimpleNamespace(pts=index + int(changed_time), time_base=Fraction(1, 10),
                                  to_ndarray=lambda format, image=image: image)
                  for index, image in enumerate(images)]
        context = unittest.mock.MagicMock()
        context.__enter__.return_value = SimpleNamespace(
            streams=SimpleNamespace(video=[SimpleNamespace(codec_context=SimpleNamespace(width=3840, height=1920))]),
            decode=lambda stream: iter(frames))
        return context

    def track_cameras(self, video, cameras, **options):
        options.setdefault('parameters', self.parameters)
        return track_cameras(video, cameras, **options)

    def track_rear(self, video, source_frames, times, nodes, poses, camera_from_imu, model, **options):
        stream = FeatureCameraInput('rear', source_frames, times, nodes, poses, camera_from_imu, model)
        return self.track_cameras(video, (stream,), **options)['rear']

    def test_subsample_observations_keeps_endpoints_and_uniform_middle(self):
        nodes = np.arange(11)
        pixels = np.column_stack([nodes, nodes + .5])
        selected_nodes, selected_pixels = subsample_observations(nodes, pixels, 5)
        np.testing.assert_array_equal(selected_nodes, [0, 2, 5, 8, 10])
        np.testing.assert_array_equal(selected_pixels, pixels[[0, 2, 5, 8, 10]])

    def test_subsample_observations_rejects_invalid_limit(self):
        with self.assertRaises(ValueError):
            subsample_observations(np.arange(5), np.zeros((5, 2)), 1)

    def test_actual_optical_flow_preserves_crop_coordinates_and_graph_node_mapping(self):
        node_indices = np.array([1, 3, 5, 7])
        seeds = np.tile(np.eye(4), (8, 1, 1))
        seeds[node_indices] = self.poses
        with patch('av.open', return_value=self.container()):
            tracks = self.track_rear(Path('generated.insv'), np.arange(4), self.times, node_indices,
                                 seeds, np.eye(4), self.model, maximum_tracks=30, max_features=30)
        self.assertGreater(len(tracks), 5)
        self.assertLessEqual(len(tracks), 30)
        for track in tracks:
            self.assertTrue(np.isin(track['node_indices'], node_indices).all())
            self.assertTrue((track['pixels'] > 0).all())
            self.assertTrue((track['pixels'] < 1920).all())
            self.assertGreater(track['initial_point_m'][2], 0.)

    def test_gray_frames_feed_the_same_tracker_without_disk_access(self):
        selected = np.array([0, 1, 3])
        camera = FeatureCameraInput('rear', selected, self.times[selected], selected, self.poses,
                                    np.eye(4), self.model)
        decoded_diagnostics, memory_diagnostics = {}, {}
        with patch('av.open', return_value=self.container()):
            decoded = self.track_cameras(Path('generated.insv'), (camera,), diagnostics=decoded_diagnostics)

        def read_frames(indices):
            self.assertEqual(indices, {0, 1, 3})
            return nullcontext((i, self.images[i], self.times[i]) for i in sorted(indices))

        with (patch('av.open', side_effect=AssertionError('unexpected video access')),
              patch.object(cv2, 'imread', side_effect=AssertionError('unexpected mask access'))):
            memory = track_frames((camera,), read_frames, parameters=self.parameters, diagnostics=memory_diagnostics)
        self.assertGreater(len(memory['rear']), 0)
        self.assertEqual(memory_diagnostics, decoded_diagnostics)
        for offline, online in zip(memory['rear'], decoded['rear'], strict=True):
            self.assertEqual(offline.keys(), online.keys())
            for key in offline:
                np.testing.assert_array_equal(offline[key], online[key])

    def test_changed_pts_and_truncated_video_fail_without_silent_poster_only_fallback(self):
        for options in (dict(truncate=True), dict(changed_time=True)):
            with self.subTest(options=options), patch('av.open', return_value=self.container(**options)):
                with self.assertRaises(ValueError):
                    self.track_rear(Path('generated.insv'), np.arange(4), self.times, np.arange(4),
                                self.poses, np.eye(4), self.model)

    def test_both_raw_halves_are_decoded_once_with_front_mask_and_distinct_node_grids(self):
        from scipy.spatial.transform import Rotation

        front_nodes, rear_nodes = np.arange(0, 8, 2), np.arange(1, 8, 2)
        poses = np.tile(np.eye(4), (8, 1, 1))
        poses[front_nodes, 0, 3] = .5 * (self.times + .023)
        poses[rear_nodes, 0, 3] = .5 * (self.times + .013)
        front_ext = np.eye(4)
        front_ext[:3, :3] = Rotation.from_rotvec([0., np.pi, 0.]).as_matrix()
        front_model = Kb4Model(450., 460., 960., 960., .01, -.001, 0., 0.)
        self.images = []
        for index in range(4):
            image = np.zeros((1920, 3840), dtype=np.uint8)
            for nodes, ext, model, points, x_offset in (
                    (rear_nodes, np.eye(4), self.model, self.points, 0),
                    (front_nodes, front_ext, front_model, self.points * [1., 1., -1.], 1920)):
                camera = poses[nodes[index]] @ np.linalg.inv(ext)
                in_camera = (points - camera[:3, 3]) @ camera[:3, :3]
                for pixel in model.project(in_camera):
                    x, y = np.round(pixel + [x_offset, 0]).astype(int)
                    cv2.rectangle(image, (x - 4, y - 4), (x + 4, y + 4), 255, -1)
            self.images.append(image)
        with tempfile.TemporaryDirectory() as temporary:
            mask_path = Path(temporary) / 'mask.png'
            mask = np.zeros((720, 720), dtype=np.uint8)
            mask[:, 360:] = 255  # Project assets use nonzero=occluded, unlike the OpenCV feature mask.
            cv2.imwrite(str(mask_path), mask)
            streams = (
                FeatureCameraInput('front', np.arange(4), self.times, front_nodes, poses,
                    front_ext, front_model),
                FeatureCameraInput('rear', np.arange(4), self.times, rear_nodes, poses,
                    np.eye(4), self.model),
            )
            with patch('av.open', return_value=self.container()) as opened:
                tracks = self.track_cameras(Path('generated.insv'), streams, masks={'front': mask_path})
            opened.assert_called_once()
        self.assertGreater(len(tracks['front']), 3)
        self.assertGreater(len(tracks['rear']), 3)
        for lens, nodes, sign in (('front', front_nodes, -1), ('rear', rear_nodes, 1)):
            for track in tracks[lens]:
                self.assertEqual(track['camera'], lens)
                self.assertTrue(np.isin(track['node_indices'], nodes).all())
                self.assertGreater(sign * track['initial_point_m'][2], 0.)
                if lens == 'front':
                    self.assertTrue((track['pixels'][:, 0] < 960).all())

    def test_front_missing_or_corrupt_mask_fails_before_video_decode(self):
        stream = FeatureCameraInput('front', np.arange(4), self.times, np.arange(4), self.poses,
                                     np.eye(4), self.model)
        with patch('av.open') as opened, self.assertRaisesRegex(ValueError, '遮手图'):
            self.track_cameras(Path('generated.insv'), (stream,))
        opened.assert_not_called()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'invalid.png'
            path.write_bytes(b'not an image')
            with patch('av.open') as opened, self.assertRaisesRegex(ValueError, '遮手图'):
                self.track_cameras(Path('generated.insv'), (stream,), masks={'front': path})
            opened.assert_not_called()

    def test_front_tracks_stop_when_optical_flow_enters_hand_mask(self):
        # Points start in the allowed half, then cross into the hand region.
        # Compare actual LK tracks so a mask applied only at detection fails.
        points = np.array([[.08, y, 2.] for y in np.linspace(-.5, .5, 6)])
        self.images = []
        for pose in self.poses:
            image = np.zeros((1920, 3840), dtype=np.uint8)
            for pixel in self.model.project(points - pose[:3, 3]):
                x, y = np.round(pixel + [1920, 0]).astype(int)
                cv2.rectangle(image, (x - 4, y - 4), (x + 4, y + 4), 255, -1)
            self.images.append(image)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'mask.png'
            results = []
            for occluded in (False, True):
                mask = np.zeros((1920, 1920), dtype=np.uint8)
                if occluded:
                    mask[:, :960] = 255
                cv2.imwrite(str(path), mask)
                stream = FeatureCameraInput('front', np.arange(4), self.times, np.arange(4),
                    self.poses, np.eye(4), self.model)
                with patch('av.open', return_value=self.container()):
                    results.append(self.track_cameras(Path('generated.insv'), (stream,), masks={'front': path},
                                                    minimum_track_length=2)['front'])
        baseline, masked = results
        self.assertGreater(len(baseline), 3)
        self.assertGreater(len(masked), 3)
        self.assertTrue(any(track['node_indices'][-1] == 3 for track in baseline))
        self.assertTrue(any(np.any(track['pixels'][:, 0] < 960) for track in baseline))
        for track in masked:
            self.assertTrue((track['pixels'][:, 0] >= 960).all())
            self.assertLess(track['node_indices'][-1], 3)

    def test_zero_parallax_and_backward_landmarks_are_rejected(self):
        pixels = np.tile([720., 720.], (4, 1))
        self.assertIsNone(triangulate_track(np.arange(4), pixels, np.tile(np.eye(4), (4, 1, 1)),
                                           np.eye(4), self.model))
        with self.assertRaises(ValueError):
            triangulate_track(np.array([0., .5]), pixels[:2], self.poses, np.eye(4), self.model)

    def test_small_archive_budget_keeps_renewing_tracks_through_end_of_video(self):

        count = 18
        poses = np.tile(np.eye(4), (count, 1, 1))
        poses[:, 0, 3] = np.arange(count) * .015
        self.images = []
        for pose in poses:
            image = np.zeros((1920, 3840), dtype=np.uint8)
            for pixel in self.model.project(self.points - pose[:3, 3]):
                x, y = np.round(pixel).astype(int)
                cv2.rectangle(image, (x - 4, y - 4), (x + 4, y + 4), 255, -1)
            self.images.append(image)
        with patch('av.open', return_value=self.container()):
            tracks = self.track_rear(Path('generated.insv'), np.arange(count), np.arange(count) * .1,
                np.arange(count), poses, np.eye(4), self.model, max_features=12, maximum_tracks=3,
                maximum_track_length=3, parameters=replace(self.parameters,
                    holdout=replace(self.parameters.holdout, natural_stride=0),
                    revisit=replace(self.parameters.revisit, enabled=False)))
        self.assertEqual(len(tracks), 3)
        self.assertLess(tracks[0]['node_indices'][0], 6)
        self.assertGreaterEqual(tracks[-1]['node_indices'][0], 12)
        self.assertGreater(tracks[-1]['track_id'], 3)
        self.assertEqual(len({track['track_id'] for track in tracks}), len(tracks))

    def test_invalid_frontend_budget_rejected_before_decode(self):
        for settings in (dict(maximum_tracks=0), dict(max_features=True),
                         dict(minimum_track_length=1), dict(maximum_track_length=2)):
            with self.subTest(settings=settings), patch('av.open') as opened, self.assertRaises(ValueError):
                self.track_rear(Path('generated.insv'), np.arange(4), self.times, np.arange(4),
                            self.poses, np.eye(4), self.model, **settings)
            opened.assert_not_called()

    def test_actual_orb_and_lk_reassociate_after_texture_disappears(self):
        count = 9
        poses = np.tile(np.eye(4), (count, 1, 1))
        poses[:, 0, 3] = np.arange(count) * .012
        points = np.array([[x, y, 2.] for x in np.linspace(-.5, .5, 5) for y in np.linspace(-.4, .4, 4)])
        rng = np.random.default_rng(512)
        patches = rng.integers(0, 256, (len(points), 25, 25), dtype=np.uint8)
        self.images = []
        for index, pose in enumerate(poses):
            image = np.zeros((1920, 3840), dtype=np.uint8)
            if index not in (3, 4):
                for pixel, texture in zip(self.model.project(points - pose[:3, 3]), patches):
                    x, y = np.round(pixel).astype(int)
                    image[y - 12:y + 13, x - 12:x + 13] = texture
            self.images.append(image)
        diagnostics = {}
        with patch('av.open', return_value=self.container()):
            tracks = self.track_rear(Path('generated.insv'), np.arange(count), np.arange(count) * .1,
                np.arange(count), poses, np.eye(4), self.model, max_features=100, maximum_tracks=100,
                diagnostics=diagnostics)
        joined = [track for track in tracks if track['revisit_count'] > 0]
        self.assertGreater(diagnostics['rear']['reassociations'], 0)
        self.assertGreater(len(joined), 0)
        self.assertTrue(any(track['node_indices'][0] < 3 and track['node_indices'][-1] >= 5 for track in joined))
        self.assertEqual(len({track['track_id'] for track in tracks}), len(tracks))

    def test_natural_factor_jacobians_match_gtsam_pose_retract_and_point_differences(self):
        from scipy.spatial.transform import Rotation

        from umi.reconstruction.estimation.poster_factors import natural_track_error

        body = np.eye(4)
        body[:3, :3] = Rotation.from_euler('xyz', [.2, -.15, .1]).as_matrix()
        body[:3, 3] = [.1, -.1, .3]
        ext = np.eye(4)
        ext[:3, :3] = Rotation.from_euler('xyz', [-.1, .05, -.3]).as_matrix()
        ext[:3, 3] = [.03, -.02, .01]
        pose_key, point_key = gtsam.symbol('x', 0), gtsam.symbol('p', 1)
        point = np.array([.5, -.3, 2.])
        observed = np.array([700., 680.])

        def evaluate(pose, point):
            values = gtsam.Values()
            values.insert(pose_key, pose)
            values.insert(point_key, point)
            return natural_track_error(values, pose_key, point_key, ext, self.model, observed)

        pose = gtsam.Pose3(body)
        _, pose_jacobian, point_jacobian = evaluate(pose, point)
        step = 1e-6
        numerical_pose = np.column_stack([
            (evaluate(pose.retract(axis * step), point)[0]
             - evaluate(pose.retract(-axis * step), point)[0]) / (2 * step) for axis in np.eye(6)])
        numerical_point = np.column_stack([
            (evaluate(pose, point + axis * step)[0] - evaluate(pose, point - axis * step)[0]) / (2 * step)
            for axis in np.eye(3)])
        np.testing.assert_allclose(pose_jacobian, numerical_pose, atol=1e-5)
        np.testing.assert_allclose(point_jacobian, numerical_point, atol=1e-5)

    def test_natural_factor_cost_batches_only_valid_depths_without_derivatives(self):

        from umi.reconstruction.estimation.poster_factors import add_natural_track_factors, natural_track_error

        values, graph = gtsam.Values(), gtsam.NonlinearFactorGraph()
        point = np.array([.2, -.1, 1.])
        # Mixed visibility in the first four-observation batch, then an all-invalid batch.
        depths = [1., -.2, .0005, .6, -.1]
        pixels = np.arange(10, dtype=float).reshape(-1, 2) + 600.
        pose_key = lambda i: gtsam.symbol('x', i)
        point_key = lambda i: gtsam.symbol('p', i)
        for i, depth in enumerate(depths):
            body = np.eye(4)
            body[2, 3] = point[2] - depth
            values.insert(pose_key(i), gtsam.Pose3(body))
        add_natural_track_factors(graph, values, pose_key_fn=pose_key, point_key_fn=point_key,
            T_camera_imu=np.eye(4), model=self.model, tracks=[dict(track_id=0,
                node_indices=np.arange(len(depths)), pixels=pixels, initial_point_m=point)])
        expected = np.concatenate([natural_track_error(values, pose_key(i), point_key(0),
            np.eye(4), self.model, pixel)[0] for i, pixel in enumerate(pixels)])
        with patch.object(type(self.model), 'project_jacobian', side_effect=AssertionError):
            actual = np.concatenate([graph.at(i).unwhitenedError(values) for i in range(graph.size())])
        np.testing.assert_array_equal(actual, expected)

    def test_native_natural_factor_matches_reference_cost_and_linearization(self):
        try:
            from _umi_gtsam_factors import NaturalTrackFactor
        except ModuleNotFoundError as error:
            if error.name != '_umi_gtsam_factors':
                raise
            self.skipTest('Native GTSAM extension is optional')
        from umi.reconstruction.estimation.poster_factors import add_natural_track_factors

        class ReferenceCamera(Kb4Model):
            pass

        intrinsics = (512., 487., 712., 723., -.12, .035, -.004, .0003)
        camera = Kb4Model(*intrinsics)
        point = np.zeros(3)
        pose_key = lambda i: gtsam.symbol('x', i)
        point_key = lambda i: gtsam.symbol('p', i)
        transformed = gtsam.Pose3(gtsam.Rot3.RzRyRx(.1, -.2, .3), [.04, -.03, .01])
        for rotated in (False, True):
            extrinsic = transformed if rotated else gtsam.Pose3()
            body_rotation = transformed.rotation() if rotated else gtsam.Rot3()
            values = gtsam.Values()
            camera_points = [[.3, .5, 1.1], [0., 0., 1.], [1e-10, 2e-10, .8],
                             [.3, .2, -.2], [.2, -.4, .002 if rotated else .001], [.1, .2, .0005], [-.5, .2, 1.4]]
            for i, q in enumerate(camera_points):
                t = -body_rotation.rotate(extrinsic.transformTo(np.array(q)))
                values.insert(pose_key(i), gtsam.Pose3(body_rotation, t))
            pixels = camera.project(camera_points)
            pixels[0] += [28., -12.]  # First batch is downweighted by Huber.
            pixels[-1] += [.2, .1]     # Final partial batch stays in the quadratic region.
            track = dict(track_id=0, node_indices=np.arange(len(pixels)), pixels=pixels,
                         initial_point_m=point)
            graphs = []
            for model in (camera, ReferenceCamera(*intrinsics)):
                graph = gtsam.NonlinearFactorGraph()
                state = gtsam.Values(values)
                add_natural_track_factors(graph, state, pose_key_fn=pose_key, point_key_fn=point_key,
                    T_camera_imu=extrinsic.matrix(), model=model, tracks=[track])
                graphs.append(graph)
            self.assertEqual([g.size() for g in graphs], [2, 2])
            for i in range(2):
                native, reference = (graph.at(i) for graph in graphs)
                self.assertIsInstance(native, NaturalTrackFactor)
                self.assertIsInstance(reference, gtsam.CustomFactor)
                self.assertEqual(native.keys(), reference.keys())
                np.testing.assert_allclose(native.unwhitenedError(state), reference.unwhitenedError(state),
                                           rtol=1e-11, atol=1e-10)
                self.assertAlmostEqual(native.error(state), reference.error(state), places=9)
                for actual, expected in zip(native.linearize(state).jacobian(), reference.linearize(state).jacobian()):
                    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)

    def test_natural_factor_keeps_negative_depth_finite_for_refinement(self):

        from umi.reconstruction.estimation.poster_factors import natural_track_error

        pose_key, point_key = gtsam.symbol('x', 0), gtsam.symbol('p', 1)
        values = gtsam.Values()
        values.insert(pose_key, gtsam.Pose3())
        values.insert(point_key, np.array([0., 0., -1.]))
        residual, pose_jacobian, point_jacobian = natural_track_error(
            values, pose_key, point_key, np.eye(4), self.model, np.array([720., 720.]))
        np.testing.assert_array_equal(residual, np.zeros(2))
        np.testing.assert_array_equal(pose_jacobian, np.zeros((2, 6)))
        np.testing.assert_array_equal(point_jacobian, np.zeros((2, 3)))


"""Bounded joint rejection, frozen holdout and temporal feature-budget tests."""


class FeatureGeometryTests(unittest.TestCase):
    def setUp(self):
        self.model = Kb4Model(500., 510., 720., 720., .01, -.001, 0., 0.)
        self.rng = np.random.default_rng(194)

    def test_calibrated_geometry_rejects_moving_matches_and_is_deterministic(self):
        points = self.rng.uniform([-.6, -.5, 2.], [.6, .5, 4.], (40, 3))
        first, second = np.eye(4), np.eye(4)
        second[:3, :3] = Rotation.from_euler('xyz', [.02, -.03, .01]).as_matrix()
        second[:3, 3] = [.12, .02, .01]
        a = self.model.project(points)
        b = self.model.project((points - second[:3, 3]) @ second[:3, :3])
        b[:7] += [10., 80.]
        kept = bearing_inliers(a, b, self.model, first, second, seed=10)
        self.assertFalse(kept[:7].any())
        self.assertGreater(np.count_nonzero(kept[7:]), 25)
        np.testing.assert_array_equal(kept, bearing_inliers(a, b, self.model, first, second, seed=10))

    def test_pure_rotation_uses_rotation_gate_without_translational_degeneracy(self):
        points = self.rng.uniform([-.6, -.5, 2.], [.6, .5, 4.], (20, 3))
        second = np.eye(4)
        second[:3, :3] = Rotation.from_euler('y', .06).as_matrix()
        a, b = self.model.project(points), self.model.project(points @ second[:3, :3])
        b[-1] += [30., 20.]
        kept = bearing_inliers(a, b, self.model, np.eye(4), second)
        self.assertTrue(kept[:-1].all())
        self.assertFalse(kept[-1])

    def test_batched_triangulation_matches_scalar_and_rejects_bad_geometry(self):
        poses = np.tile(np.eye(4), (8, 1, 1))
        poses[:, 0, 3] = np.arange(8) * .04
        tracks = []
        for index in range(130):
            nodes = np.arange(4 if index % 2 else 8)
            point = self.rng.uniform([-.5, -.5, 1.5], [.5, .5, 3.])
            pixels = self.model.project(point - poses[nodes, :3, 3])
            tracks.append(dict(node_indices=nodes, pixels=pixels))
        tracks.append(dict(node_indices=np.arange(8), pixels=np.tile([720., 720.], (8, 1))))
        actual = triangulate_batch(tracks, poses, np.eye(4), self.model)
        for row, track in zip(actual, tracks):
            expected = triangulate_track(track['node_indices'], track['pixels'], poses, np.eye(4), self.model)
            if expected is None:
                self.assertTrue(np.isnan(row).all())
            else:
                np.testing.assert_allclose(row, expected, atol=1e-8)

    def test_shared_triangulation_preserves_parallax_and_conditioning_thresholds(self):
        depth = 2.
        point = np.array([0., 0., depth])
        for name, threshold, angle in (
            ('parallax', .5, np.deg2rad(.5)),
            ('condition', 0., 2 * np.arctan(.001)),
        ):
            for scale, accepted in ((.9999, False), (1.0001, True)):
                with self.subTest(gate=name, scale=scale):
                    poses = np.repeat(np.eye(4)[None], 2, axis=0)
                    poses[1, 0, 3] = depth * np.tan(angle * scale)
                    nodes = np.arange(2)
                    pixels = self.model.project(point - poses[:, :3, 3])
                    single = triangulate_track(nodes, pixels, poses, np.eye(4), self.model,
                                               minimum_parallax_deg=threshold)
                    batch, = triangulate_batch([dict(node_indices=nodes, pixels=pixels)], poses,
                                               np.eye(4), self.model, minimum_parallax_deg=threshold)
                    if accepted:
                        np.testing.assert_allclose(single, point, atol=1e-8)
                        np.testing.assert_allclose(batch, point, atol=1e-8)
                    else:
                        self.assertIsNone(single)
                        self.assertTrue(np.isnan(batch).all())

    def test_descriptor_revisit_also_requires_metric_position_and_time_consistency(self):
        point = np.array([.1, .05, 2.])
        bank = {3: dict(initial_point_m=point, descriptor=np.zeros(32, dtype=np.uint8), last_time_s=0.),
                4: dict(initial_point_m=point + [1., 0., 0.], descriptor=np.full(32, 255, dtype=np.uint8), last_time_s=0.)}
        pixels = self.model.project(point[None])
        descriptors = {0: np.zeros(32, dtype=np.uint8)}
        self.assertEqual(match_revisits(pixels, descriptors, bank, np.eye(4), self.model, 1., maximum_gap_s=5.), {0: 3})
        self.assertEqual(match_revisits(pixels + 30, descriptors, bank, np.eye(4), self.model, 1., maximum_gap_s=5.), {})
        self.assertEqual(match_revisits(pixels, descriptors, bank, np.eye(4), self.model, 6., maximum_gap_s=5.), {})

    def test_decoded_pts_rounding_does_not_reopen_a_track_on_its_last_node(self):
        from umi.reconstruction.backends.poster_vio.track import _FeatureTracker

        item = FeatureCameraInput('rear', np.array([0]), np.array([1.]), np.array([0]),
                                  np.eye(4)[None], np.eye(4), self.model)
        tracker = _FeatureTracker(item, max_features=10, maximum_tracks=10, minimum_track_length=2,
                                  maximum_track_length=5, parameters=load_reconstruction().poster_vio)
        descriptor = np.zeros(32, np.uint8)
        point = np.array([.1, .05, 2.])
        pixel = self.model.project(point[None]).astype(np.float32)
        for key, value in [(3, descriptor), (4, 255 - descriptor)]:
            tracker.bank[key] = dict(initial_point_m=point, descriptor=value, last_time_s=1.,
                                     node_indices=np.array([0]), pixels=pixel)
        with patch.object(cv2, 'goodFeaturesToTrack', return_value=pixel[:, None]), patch(
                'umi.reconstruction.backends.poster_vio.track.describe', return_value={0: descriptor}):
            tracker.consume(0, np.zeros((1920, 3840), dtype=np.uint8), 1. + 1e-10)
        self.assertEqual(tracker.stats['reassociations'], 0)

    def test_natural_holdout_pixels_do_not_enter_landmark_initialization(self):
        from umi.reconstruction.backends.poster_vio.track import FeatureCameraInput, _FeatureTracker

        poses = np.tile(np.eye(4), (10, 1, 1))
        poses[:, 0, 3] = np.arange(10) * .04
        point = np.array([.2, -.1, 2.])
        pixels = self.model.project(point - poses[:, :3, 3])
        pixels[[4, 9]] += [60., -40.]
        item = FeatureCameraInput('rear', np.arange(10), np.arange(10) * .1, np.arange(10),
                                  poses, np.eye(4), self.model)
        tracker = _FeatureTracker(item, max_features=20, maximum_tracks=20, minimum_track_length=3,
                                  maximum_track_length=40, parameters=load_reconstruction().poster_vio)
        tracker.pending = [dict(track_id=0, node_indices=np.arange(10), pixels=pixels,
                               camera='rear', descriptor=None, revisit_count=0)]
        tracker.selected_index = 10
        tracks = tracker.finish()
        self.assertEqual(len(tracks), 1)
        np.testing.assert_allclose(tracks[0]['initial_point_m'], point, atol=1e-7)
        np.testing.assert_array_equal(np.flatnonzero(tracks[0]['holdout_mask']), [4, 9])
        np.testing.assert_array_equal(tracks[0]['pixels'], pixels)

    def test_failed_reassociation_preserves_previously_retained_track_cpu_and_gpu(self):
        from umi.reconstruction.backends.poster_vio import gpu_tracker, track as vio_track
        from umi.reconstruction.backends.poster_vio.track import FeatureCameraInput, _FeatureTracker

        poses = np.tile(np.eye(4), (10, 1, 1))
        poses[:, 0, 3] = np.arange(10) * 0.05
        point = np.array([0.2, -0.1, 2.0])
        pixels = self.model.project(point - poses[:, :3, 3]).astype(np.float32)
        item = FeatureCameraInput(
            'rear', np.arange(10), np.arange(10) * 0.1, np.arange(10), poses, np.eye(4), self.model,
        )
        params = load_reconstruction().poster_vio

        # 1) CPU tracker: failed reassociation must keep the original retained track intact.
        tracker = _FeatureTracker(
            item, max_features=20, maximum_tracks=20, minimum_track_length=3,
            maximum_track_length=40, parameters=params,
        )
        orig_track = dict(
            track_id=7,
            node_indices=np.array([0, 1, 2, 3], dtype=int),
            pixels=pixels[:4].copy(),
            camera='rear',
            descriptor=np.zeros(32, dtype=np.uint8),
            revisit_count=0,
            holdout_mask=np.zeros(4, dtype=bool),
            initial_point_m=point.copy(),
            last_time_s=0.3,
        )
        tracker.retained[0] = [orig_track]
        tracker.bank[7] = orig_track
        tracker.selected_index = 10

        # Simulate reassociation match on track_id=7 followed by corrupted pixels failing triangulation.
        with patch.object(cv2, 'goodFeaturesToTrack', return_value=pixels[6:7, None]), \
             patch.object(vio_track, 'describe', return_value={0: np.zeros(32, dtype=np.uint8)}), \
             patch.object(vio_track, 'match_revisits', return_value={0: 7}):
            tracker._detect_tracks(np.zeros((1920, 1920), dtype=np.uint8), tracker.mask, 6, 0.6)
        self.assertEqual(tracker.stats['reassociations'], 1)
        # Original track must still be staged in retained before flush succeeds.
        self.assertEqual([t['track_id'] for t in tracker.retained[0]], [7])

        with patch.object(vio_track, 'triangulate_batch', return_value=np.full((1, 3), np.nan)):
            tracks_after_fail = tracker.finish()
        self.assertEqual([t['track_id'] for t in tracks_after_fail], [7])
        self.assertEqual(len(tracks_after_fail[0]['node_indices']), 4)
        self.assertEqual(tracker.stats['reassociation_rollbacks'], 1)

        # 2) CPU tracker: successful reassociation replaces old track with at most one record per track_id.
        tracker_ok = _FeatureTracker(
            item, max_features=20, maximum_tracks=20, minimum_track_length=3,
            maximum_track_length=40, parameters=params,
        )
        tracker_ok.retained[0] = [dict(orig_track)]
        tracker_ok.pending = [dict(
            track_id=7,
            node_indices=np.array([0, 1, 2, 3, 6], dtype=int),
            pixels=np.vstack([pixels[:4], pixels[6:7]]),
            camera='rear',
            descriptor=np.zeros(32, dtype=np.uint8),
            revisit_count=1,
        )]
        tracker_ok.selected_index = 10
        with patch.object(vio_track, 'triangulate_batch', return_value=point[None]):
            tracks_after_ok = tracker_ok.finish()
        self.assertEqual([t['track_id'] for t in tracks_after_ok], [7])
        self.assertEqual(len(tracks_after_ok[0]['node_indices']), 5)
        self.assertEqual(tracks_after_ok[0]['revisit_count'], 1)

        # 3) GPU tracker flush rollback and deduplication without requiring a live CUDA device.
        gpu_stub = object.__new__(gpu_tracker.GpuFeatureTracker)
        gpu_stub.camera_input = item
        gpu_stub.parameters = params
        gpu_stub.minimum_track_length = 3
        gpu_stub.nodes = item.node_indices
        gpu_stub.times = item.video_times_s
        gpu_stub.bin_count = 1
        gpu_stub.bin_quotas = [20]
        gpu_stub.retained = {0: [dict(orig_track)]}
        gpu_stub.bank = {}
        gpu_stub.stats = dict(created_tracks=0, reassociations=1, reassociation_rollbacks=0,
                              geometric_rejections=0, triangulation_batches=0)
        gpu_stub.pending = [dict(
            track_id=7,
            node_indices=np.array([0, 1, 2, 3, 6], dtype=int),
            pixels=np.vstack([pixels[:4], pixels[6:7]]),
            camera='rear',
            descriptor=np.zeros(32, dtype=np.uint8),
            revisit_count=1,
        )]
        with patch.object(gpu_tracker, 'triangulate_batch', return_value=np.full((1, 3), np.nan)):
            gpu_stub.flush()
        self.assertEqual([t['track_id'] for t in gpu_stub.retained[0]], [7])
        self.assertEqual(len(gpu_stub.retained[0][0]['node_indices']), 4)
        self.assertEqual(gpu_stub.stats['reassociation_rollbacks'], 1)

        gpu_stub.pending = [dict(
            track_id=7,
            node_indices=np.array([0, 1, 2, 3, 6], dtype=int),
            pixels=np.vstack([pixels[:4], pixels[6:7]]),
            camera='rear',
            descriptor=np.zeros(32, dtype=np.uint8),
            revisit_count=1,
        )]
        with patch.object(gpu_tracker, 'triangulate_batch', return_value=point[None]):
            gpu_stub.flush()
        self.assertEqual([t['track_id'] for t in gpu_stub.retained[0]], [7])
        self.assertEqual(len(gpu_stub.retained[0][0]['node_indices']), 5)

    def test_spatial_grid_corners_balances_cells_keeps_global_threshold_and_falls_back(self):
        from umi.reconstruction.backends.poster_vio.track import (
            FeatureCameraInput,
            _FeatureTracker,
            select_spatial_grid_corners,
        )

        # 1) Strong-left + weak-right synthetic image: global threshold rejects 1/400th weak-texture corners!
        img = np.full((1920, 1920), 128, dtype=np.uint8)
        for y in range(400, 1500, 40):
            for x in range(300, 880, 40):
                cv2.rectangle(img, (x, y), (x + 12, y + 12), 255, -1)
        for y in range(400, 1500, 40):
            for x in range(1040, 1620, 40):
                cv2.rectangle(img, (x, y), (x + 12, y + 12), 130, -1)  # contrast=2 vs 127 -> ~1/4000 eigenval
        params_grid = load_reconstruction(overrides={'poster_vio': {'frontend': {'spatial_grid_size': 4}}}).poster_vio
        item = FeatureCameraInput(
            'rear', np.array([0]), np.array([0.0]), np.array([0]),
            np.eye(4)[None], np.eye(4), self.model,
        )
        tracker = _FeatureTracker(
            item, max_features=40, maximum_tracks=40, minimum_track_length=3,
            maximum_track_length=20, parameters=params_grid,
        )
        tracker._detect_tracks(img, tracker.mask, 0, 0.0)
        detected_xs = [float(t.point[0]) for t in tracker.active.values()]
        self.assertEqual(len(detected_xs), 40)
        # Every corner must come from the strong-texture left half (x < 960), zero weak-texture junk on right!
        self.assertTrue(all(x < 960.0 for x in detected_xs))

        # 2) Balanced selection across two strong cells + global fallback when remaining cells are empty.
        top_left = np.column_stack([np.linspace(100, 300, 20), np.linspace(100, 300, 20)]).astype(np.float32)
        bottom_right = np.column_stack([np.linspace(1500, 1700, 10), np.linspace(1500, 1700, 10)]).astype(np.float32)
        candidates = np.vstack([top_left, bottom_right])
        # Without grid (0): takes all 16 from top_left (none from bottom_right).
        greedy = select_spatial_grid_corners(
            candidates, np.empty((0, 2), dtype=np.float32),
            need=16, max_features=16, grid_size=0, active_cell_count=4,
        )
        self.assertTrue(np.all(greedy[:, 0] < 500.0))
        # With 4x4 grid (active_cell_count=4 -> quota=4/cell): takes 4 from top_left, 4 from bottom_right,
        # then falls back globally to reach total=16 (4+4+8 -> includes bottom_right!).
        balanced = select_spatial_grid_corners(
            candidates, np.empty((0, 2), dtype=np.float32),
            need=16, max_features=16, grid_size=4, active_cell_count=4,
        )
        self.assertEqual(len(balanced), 16)
        self.assertGreaterEqual(int(np.count_nonzero(balanced[:, 0] > 1000.0)), 4)

        # 3) Config validation rejects spatial_grid_size=1 and > 16.
        with self.assertRaisesRegex(ValueError, 'spatial_grid_size'):
            load_reconstruction(overrides={'poster_vio': {'frontend': {'spatial_grid_size': 1}}})
        with self.assertRaisesRegex(ValueError, 'spatial_grid_size'):
            load_reconstruction(overrides={'poster_vio': {'frontend': {'spatial_grid_size': 17}}})




class PosterVioNaturalFeatureAndKeypointMaskTests(unittest.TestCase):
    def test_valid_fisheye_disc_mask_centers_on_principal_point(self):
        from umi.reconstruction.backends.poster_vio import track as vio_track

        shifted = vio_track._valid_fisheye_disc_mask(900.0, 960.0)
        # At x=30, y=960: dx=870 <= 880 -> inside (255); at x=1790, y=960: dx=890 > 880 -> outside (0).
        self.assertEqual(int(shifted[960, 30]), 255)
        self.assertEqual(int(shifted[960, 1790]), 0)

    def test_natural_corner_sigma_grows_radially_and_triangulation_caps_far_depth(self):
        from umi.reconstruction.estimation.poster_factors import natural_corner_sigma_px
        from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_batch

        model = Kb4Model(fx=520.0, fy=520.0, cx=960.0, cy=960.0, k1=0.0, k2=0.0, k3=0.0, k4=0.0)
        center_uv = np.array([[960.0, 960.0], [1840.0, 960.0]], dtype=np.float64)
        sigmas = natural_corner_sigma_px(center_uv, model, sigma_px=1.5, sigma_per_radius_px=12.0)
        np.testing.assert_allclose(sigmas[0], 1.5, atol=1e-9)
        np.testing.assert_allclose(sigmas[1], np.hypot(1.5, 12.0 * (880.0 / 720.0 - 1.0)), atol=1e-9)
        # Pixel at ~78 deg off-axis in equidistant KB4 (r = f * theta = 520 * deg2rad(78)):
        pts = np.array([[960.0 + 520.0 * np.deg2rad(60.0), 960.0],
                        [960.0 + 520.0 * np.deg2rad(78.0), 960.0]], dtype=np.float64)
        keep_75 = bearing_inliers(pts, pts, model, np.eye(4), np.eye(4), max_half_angle_deg=75.0)
        keep_84 = bearing_inliers(pts, pts, model, np.eye(4), np.eye(4), max_half_angle_deg=84.0)
        np.testing.assert_array_equal(keep_75, [True, False])
        np.testing.assert_array_equal(keep_84, [True, True])

        # Two cameras separated by 0.5 m along +X looking along +Z at a near point (Z=2.5 m) and far point (Z=12.0 m).
        pose0 = np.eye(4)
        pose1 = np.eye(4)
        pose1[0, 3] = 0.5
        poses = np.stack([pose0, pose1], axis=0)
        near_w = np.array([0.2, 0.1, 2.5])
        far_w = np.array([0.2, 0.1, 12.0])

        def _px(pose_wc, pt_w):
            in_cam = np.linalg.inv(pose_wc)[:3, :3] @ (pt_w - pose_wc[:3, 3])
            return model.project(in_cam[None])[0]

        tracks = [
            {'node_indices': np.array([0, 1], dtype=np.int64),
             'pixels': np.array([_px(pose0, near_w), _px(pose1, near_w)])},
            {'node_indices': np.array([0, 1], dtype=np.int64),
             'pixels': np.array([_px(pose0, far_w), _px(pose1, far_w)])},
        ]
        landmarks_capped = triangulate_batch(
            tracks, poses, np.eye(4), model,
            maximum_rms_px=2.0, minimum_parallax_deg=1.0, maximum_depth_m=6.0,
        )
        self.assertTrue(np.isfinite(landmarks_capped[0]).all())
        self.assertTrue(np.isnan(landmarks_capped[1]).all())
        np.testing.assert_allclose(landmarks_capped[0], near_w, atol=1e-4)

    def test_keypoint_mask_capability_enables_masked_localization_and_single_pass_without_stride(self):
        from umi.perception.orb import slam
        from umi.perception.video.lens import LensVideo

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx = slam.OrbContext(
                slam.OrbEngine(root / 'orb', root / 'vocab.txt'),
                {},
                SimpleNamespace(initial_tag=SimpleNamespace(dictionary=0, id=13, size_m=0.16)),
                4,
            )
            video = LensVideo('front', root / 'front.mp4', root / 'front.yaml', root / 'front_mask.png')
            atlas = slam.MapAtlas(video, root / 'map.osa')

            with patch.object(slam, 'supports_keypoint_mask', return_value=True), patch.object(
                    slam, 'run_orb', return_value=()) as run_mock:
                slam.localize_map(atlas, 0, root / 'loc_m0', ctx, root, information_stride=0)
                self.assertEqual(run_mock.call_args.kwargs['mask'], video.mask)

            with patch.object(slam, 'supports_inprocess_localization', return_value=True), patch.object(
                    slam, 'supports_keypoint_mask', return_value=True), patch.object(
                    slam, '_build_atlas', return_value=(atlas, (slam.AtlasMap(0, 10),))) as build_mock, patch.object(
                    slam, '_merge_localized_maps', return_value='merged') as merge_mock:
                slam.build_and_localize_maps((video,), ctx, root / 'single', front_information_stride=0)
                build_mock.assert_called_once()
                self.assertTrue(build_mock.call_args.kwargs['localize_after_mapping'])
                merge_mock.assert_called_once()


