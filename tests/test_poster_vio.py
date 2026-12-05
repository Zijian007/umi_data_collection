"""海报 VIO 的前端、初始化、优化和工作流。"""

from __future__ import annotations

import csv
import json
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

from umi.config.parameter_models import (
    PosterAcceptanceParameters,
    PosterCornerParameters,
    PosterCullingParameters,
    PosterDetectionParameters,
    PosterRearRotationRefinementParameters,
    SharedPosterParameters,
)
from umi.core.geometry import poster_plane_frame_transform
from umi.devices.x3.factory_geometry import Kb4Model
from umi.perception.poster import detection, geometry
from umi.perception.poster import layout as tag_board
from umi.perception.poster.geometry import camera_model, project_observations
from umi.reconstruction.backends.poster_vio.observations import quality as observation_quality
from umi.reconstruction.backends.poster_vio.observations import selection as observation_selection
from umi.reconstruction.backends.poster_vio.constraints import base_tag as base_tags
from umi.reconstruction.backends.poster_vio.constraints import graph
from umi.reconstruction.backends.poster_vio import assets as vio_assets
from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
from umi.reconstruction.backends.poster_vio.assets import track_cameras
from umi.reconstruction.backends.poster_vio.prepare import PosterVioRequest
from umi.reconstruction.backends.poster_vio import task as poster_vio
from umi.reconstruction.backends.poster_vio import solve as refinement
from umi.reconstruction.backends.poster_vio.track import (
    FeatureCameraInput,
    bearing_inliers,
    match_revisits,
    subsample_observations,
    track_frames,
)
from umi.reconstruction.backends.poster_vio.initialize import (
    align_inertial,
    inertial_tail_seed,
    robust_seed_poses,
    single_tag_geometry,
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
    track_key,
)
from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_batch
from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_track
from umi.reconstruction.backends.poster_vio.observations.selection import select_tag_observations
from umi.reconstruction.backends.poster_vio.solve import solve_joint_poster_imu as solve_prepared
from umi.reconstruction.backends.poster_vio.task import _replay_arms
from umi.reconstruction.estimation import poster_factors as factors
from umi.scene.task.inputs import detections as measurements
from umi.scene.task import run as publication
from umi.scene.task import backend_inputs, routing
from umi.config.reconstruction import load_reconstruction
from umi.scene.collection.kit import gripper_paths
from umi.store import layout
from umi.scene.task.inputs.prepare import TaskInputs
from umi.store.task_results import result_paths


def solve_joint_poster_imu(problem, arms, seed, **options):
    arms = _replay_arms(problem, arms)
    problem = replace(problem, observations=tuple(item.observation for item in arms))
    return solve_prepared(problem, arms, seed, **options)


def selected_tag_frames(detections, board, measured, parameters):
    ids, points, pixels, times = select_tag_observations(detections, board, measured['cam_time_offset_ns'], parameters)
    frame_times, indices = np.unique(times, return_inverse=True)
    return frame_times, indices, ids, points, pixels, times


def observation(arm: str) -> PosterVioObservation:
    return PosterVioObservation(
        arm,
        np.array([0., .1]),
        np.array([12, 12]),
        np.zeros((2, 4, 2)),
    )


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
        from test_poster import poster_fusion_fixture as fixture

        from umi.core.geometry import resample_pose_series

        data = fixture()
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


# Frontend crop/time/geometry regressions using generated frames, no real video.


class PosterVioFrontendTests(unittest.TestCase):
    def setUp(self):
        self.parameters = load_reconstruction().backends.poster_vio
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
        from dataclasses import replace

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
                    frontend=replace(self.parameters.frontend, revisit=replace(
                        self.parameters.frontend.revisit, enabled=False))))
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
        import gtsam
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
        import gtsam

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
        import gtsam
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
        import gtsam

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


class PosterVioInitializationTests(unittest.TestCase):
    def test_planar_tag_observations_produce_board_frame_imu_seeds(self):
        from test_poster import poster_fusion_fixture as fixture

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = fixture()
        node_times, tag_indices, tag_ids, points, pixels, raw_times = selected_tag_frames(
            detections, board, measured, parameters)
        retained, seeds, frame_rms, _, _ = robust_seed_poses(
            node_times, tag_indices, points, pixels, extrinsics['rear'], camera_model(measured), parameters)

        np.testing.assert_array_equal(retained, node_times)

        self.assertEqual(seeds.shape, (len(node_times), 4, 4))
        self.assertEqual(frame_rms.shape, (len(node_times),))
        self.assertTrue(np.all(np.diff(node_times) > 0))
        self.assertTrue(np.isfinite(seeds).all())
        self.assertLess(float(np.max(frame_rms)), 1e-3)
        self.assertEqual(len(raw_times), len(tag_ids))

    def test_initializer_rejects_too_few_unique_observation_times(self):
        from test_poster import poster_fusion_fixture as fixture

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = fixture()
        node_times, tag_indices, tag_ids, points, pixels, _ = selected_tag_frames(
            detections, board, measured, parameters)
        with self.assertRaises(ValueError):
            robust_seed_poses(node_times[:2], tag_indices[tag_indices < 2],
                              points[tag_indices < 2], pixels[tag_indices < 2],
                              extrinsics['rear'], camera_model(measured), parameters)

    def test_each_frame_unprojects_once_with_or_without_the_shared_pnp_cache(self):
        from unittest.mock import patch

        from test_poster import poster_fusion_fixture as fixture

        from umi.perception.poster.pnp import FrameCandidateCache, solve_frame_candidates

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = fixture()
        times, indices, _, points, pixels, _ = selected_tag_frames(detections, board, measured, parameters)
        model = camera_model(measured)
        args = times, indices, points, pixels, extrinsics['rear'], model, parameters

        def reference_solver(points, pixels, camera, rms):
            return solve_frame_candidates(points, pixels, camera)

        reference = robust_seed_poses(*args, solve_candidates=reference_solver)
        for solver in (None, FrameCandidateCache()):
            with self.subTest(cached=solver is not None), patch.object(type(model), 'unproject',
                    autospec=True, side_effect=type(model).unproject) as unproject:
                result = robust_seed_poses(*args, solve_candidates=solver)
                self.assertEqual(unproject.call_count, len(times))
                for actual, expected in zip(result[:4], reference[:4]):
                    np.testing.assert_array_equal(actual, expected)
                self.assertEqual(result[4], reference[4])

    def test_robust_initializer_never_seeds_from_single_tag_frames(self):
        from test_poster import poster_fusion_fixture as fixture

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = fixture()
        node_times, tag_indices, _, points, pixels, _ = selected_tag_frames(
            detections, board, measured, parameters)
        # Keep exactly one tag observation per time to model a weak
        # reappearance after an occlusion; this must remain a gap.
        selected = np.array([np.flatnonzero(tag_indices == frame)[0]
                             for frame in range(len(node_times))])
        with self.assertRaisesRegex(ValueError, '单帧标签不足'):
            robust_seed_poses(
                node_times, np.arange(len(node_times)), points[selected], pixels[selected],
                extrinsics['rear'], camera_model(measured), parameters)

    def test_robust_initializer_skips_isolated_single_tag_frame_within_budget(self):
        from test_poster import poster_fusion_fixture as fixture

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = fixture()
        times, indices, _, points, pixels, _ = selected_tag_frames(detections, board, measured, parameters)
        weak_frame = len(times) // 2
        selected = indices != weak_frame
        selected[np.flatnonzero(~selected)[0]] = True
        args = (times, indices[selected], points[selected], pixels[selected],
                extrinsics['rear'], camera_model(measured))

        retained, _, _, keep, diagnostics = robust_seed_poses(*args, parameters)

        np.testing.assert_array_equal(retained, np.delete(times, weak_frame))
        np.testing.assert_array_equal(keep, indices[selected] != weak_frame)
        self.assertEqual(diagnostics['removed'][0]['reason'], 'insufficient_tags')
        self.assertTrue(diagnostics['removed'][0]['single_tag_candidate'])
        self.assertTrue(diagnostics['budget']['allowed'])
        with self.assertRaisesRegex(ValueError, 'count_budget'):
            robust_seed_poses(*args, parameters.with_overrides({'shared.poster.culling.maximum_fraction': 0.}))

    def test_whole_board_fast_path_matches_full_enumeration_and_falls_back_on_outliers(self):
        from test_poster import poster_fusion_fixture as fixture
        from umi.perception.poster.pnp import FrameCandidateCache, solve_frame_candidates

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = fixture()
        times, indices, _, points, pixels, _ = selected_tag_frames(detections, board, measured, parameters)
        model = camera_model(measured)

        calls = 0

        def tracking_solver(pts, pxs, cam, rms):
            nonlocal calls
            calls += 1
            return solve_frame_candidates(pts, pxs, cam)

        fast = robust_seed_poses(times, indices, points, pixels, extrinsics['rear'], model, parameters,
                                 solve_candidates=tracking_solver)
        ref = robust_seed_poses(times, indices, points, pixels, extrinsics['rear'], model, parameters,
                                solve_candidates=FrameCandidateCache())
        # Clean frames only need one whole-board solve instead of enumerating 32 pair hypotheses.
        self.assertEqual(calls, len(times))
        np.testing.assert_allclose(fast[1], ref[1], atol=1e-9)
        np.testing.assert_array_equal(fast[3], ref[3])

        corrupted_pixels = pixels.copy()
        mid_frame = len(times) // 2
        mid_rows = np.flatnonzero(indices == mid_frame)
        corrupted_pixels[mid_rows[0]] += [80.0, -60.0]
        calls_with_outlier = 0

        def outlier_solver(pts, pxs, cam, rms):
            nonlocal calls_with_outlier
            calls_with_outlier += 1
            return solve_frame_candidates(pts, pxs, cam)

        with_outlier = robust_seed_poses(
            times, indices, points, corrupted_pixels, extrinsics['rear'], model, parameters,
            solve_candidates=outlier_solver)
        # The corrupted frame falls back to pair hypotheses and rejects only the outlier tag.
        self.assertGreater(calls_with_outlier, len(times))
        np.testing.assert_array_equal(with_outlier[0], times)
        self.assertFalse(with_outlier[3][mid_rows[0]])
        self.assertTrue(np.all(with_outlier[3][mid_rows[1:]]))
        np.testing.assert_allclose(with_outlier[1], fast[1], atol=1e-4)

    def test_single_tag_checks_orientation_while_leaving_camera_position_free(self):
        from test_poster import poster_fusion_fixture as fixture

        measured = fixture()[9]
        model = camera_model(measured)
        points = np.array([[-.04, -.04, 0.], [.04, -.04, 0.], [.04, .04, 0.], [-.04, .04, 0.]])
        pixels = model.project(points + [.4, -.2, 1.2])
        self.assertIsNone(single_tag_geometry(points, pixels, np.eye(3), model, 3.))
        reversed_orientation = np.diag([-1., -1., 1.])
        self.assertEqual(single_tag_geometry(points, pixels, reversed_orientation, model, 3.),
                         'invalid_depth_or_rank')

    def test_tail_preintegration_uses_board_gravity_bias_and_last_seed_velocity(self):
        from scipy.spatial.transform import Rotation

        poses = np.tile(np.eye(4), (2, 1, 1))
        orientation = Rotation.from_euler('y', 30, degrees=True).as_matrix()
        poses[:, :3, :3] = orientation
        speeds = np.array([[-.2, -.3, .1], [.2, -.3, .1]])
        poses[1, :3, 3] = speeds.mean(axis=0)
        gravity = np.array([0., -9.81, 0.])
        acceleration = np.array([.4, 0., 0.])
        acc_bias, gyro_bias = np.array([.01, -.02, .03]), np.array([.1, .02, -.03])
        imu = np.zeros((31, 7))
        imu[:, 0] = np.linspace(0, 3, len(imu))
        imu[:, 1:4] = gyro_bias
        imu[:, 4:7] = orientation.T @ (acceleration - gravity) + acc_bias
        times = np.array([0., 1., 1.02, 1.73, 3.])
        seed, velocities, evidence = inertial_tail_seed(np.array([0., 1.]), poses, speeds, times,
            imu, gravity, gyro_bias, acc_bias, parameters=load_reconstruction(), fusion=load_reconstruction().fusion)
        self.assertEqual(evidence['method'], 'smoothed_endpoint_preintegration')
        np.testing.assert_allclose(seed[:2], poses, atol=1e-12)
        dt = times[2:, None] - 1.
        np.testing.assert_allclose(seed[2:, :3, 3], poses[-1, :3, 3] + speeds[-1] * dt
                                   + 0.5 * acceleration * dt**2, atol=1e-12)
        np.testing.assert_allclose(velocities[2:], speeds[-1] + acceleration * dt, atol=1e-12)
        np.testing.assert_allclose(seed[-1, :3, :3], orientation, atol=1e-12)

    def test_triangulation_uses_task_poster_seed_without_map_state(self):
        from test_poster import poster_fusion_fixture as fixture

        _, _, _, _, extrinsics, _, _, _, _, measured, _, board_pose = fixture()
        model = camera_model(measured)
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, :3, 3] = [[0., 0., -1.], [.1, 0., -1.], [.2, 0., -1.]]
        point = np.array([.2, .1, 0.])
        pixels = []
        for pose in poses:
            camera_pose = pose @ np.linalg.inv(extrinsics['rear'])
            camera_point = np.linalg.inv(camera_pose)[:3, :3] @ point + np.linalg.inv(camera_pose)[:3, 3]
            pixels.append(model.project(camera_point[None])[0])
        recovered = triangulate_track(np.arange(3), np.asarray(pixels), poses,
                                      extrinsics['rear'], model)
        self.assertIsNotNone(recovered)
        np.testing.assert_allclose(recovered, point, atol=1e-6)

    def test_inertial_alignment_recovers_gravity_in_a_strongly_tilted_poster_frame(self):
        from scipy.spatial.transform import Rotation
        from test_scene import scene_motion as motion

        times, poses, imu = motion()
        board_from_world = np.eye(4)
        board_from_world[:3, :3] = Rotation.from_euler('xyz', [80., -30., 25.], degrees=True).as_matrix()
        board_from_world[:3, 3] = [-1., 2., .3]
        gravity, bias, velocities, evidence = align_inertial(
            times, board_from_world @ poses, imu, load_reconstruction().fusion)
        np.testing.assert_allclose(gravity, board_from_world[:3, :3] @ [0., 0., -9.81], atol=.02)
        self.assertLess(np.linalg.norm(bias), .02)
        self.assertEqual(velocities.shape, (len(times), 3))
        self.assertLess(evidence['acceleration_fit_rms_m_s2'], .02)

    def test_robust_seed_limits_an_isolated_position_jump_without_losing_motion(self):
        from test_scene import scene_motion as motion

        from umi.reconstruction.estimation.metric_initialization import fit_training_seed

        times, truth, imu = motion()
        poses = truth.copy()
        poses[60, :3, 3] += [.4, -.25, 0.]
        original = poses.copy()
        seed, gravity, bias, speeds, report = fit_training_seed(times, poses, imu, load_reconstruction().fusion)
        np.testing.assert_array_equal(original, poses)
        np.testing.assert_allclose(gravity, [0, 0, -9.81], atol=.04)
        self.assertLess(np.linalg.norm(bias), .05)
        np.testing.assert_allclose(seed[:, :3, 3], truth[:, :3, 3], atol=.01)
        np.testing.assert_allclose(speeds[2:-2], np.gradient(truth[:, :3, 3], times, axis=0)[2:-2], atol=.04)
        self.assertIn(times[60], report['downweighted_pose_imu_times_s'])

    def test_imu_bridge_recovers_motion_within_gap_and_preserves_anchors(self):
        from test_scene import scene_motion as motion

        from umi.reconstruction.backends.poster_vio.initialize import bridge_training_gaps

        times, poses, imu = motion()
        velocities = np.gradient(poses[:, :3, 3], times, axis=0)
        anchors = np.array([20, 21, 41, 42])
        seed, speeds = poses.copy(), velocities.copy()
        seed[22:41, :3], speeds[22:41] = np.nan, np.nan
        count = bridge_training_gaps(times[anchors], poses[anchors], velocities[anchors], times,
                                     seed, speeds, imu, np.array([0., 0., -9.81]), np.zeros(3), np.zeros(3))
        self.assertEqual(count, 19)
        np.testing.assert_array_equal(seed[anchors], poses[anchors])
        np.testing.assert_array_equal(speeds[anchors], velocities[anchors])
        np.testing.assert_allclose(seed[22:41], poses[22:41], atol=.001)
        np.testing.assert_array_equal(speeds[anchors], velocities[anchors])
        np.testing.assert_allclose(speeds[22:41], velocities[22:41], atol=.002)

    def test_imu_bridge_without_endpoint_velocity_match_ignores_noisy_far_velocity(self):
        from test_scene import scene_motion as motion

        from umi.reconstruction.backends.poster_vio.initialize import bridge_training_gaps

        times, poses, imu = motion()
        velocities = np.gradient(poses[:, :3, 3], times, axis=0)
        anchors = np.array([20, 21, 41, 42])
        noisy_anchor_velocities = velocities[anchors].copy()
        noisy_anchor_velocities[2] += [2.0, -1.5, 1.0]
        seed, speeds = poses.copy(), velocities.copy()
        seed[22:41, :3], speeds[22:41] = np.nan, np.nan
        count = bridge_training_gaps(times[anchors], poses[anchors], noisy_anchor_velocities, times,
                                     seed, speeds, imu, np.array([0., 0., -9.81]), np.zeros(3), np.zeros(3),
                                     match_endpoint_velocity=False)
        self.assertEqual(count, 19)
        np.testing.assert_allclose(seed[22:41], poses[22:41], atol=.001)
        np.testing.assert_allclose(speeds[22:41], velocities[22:41], atol=.003)

    def test_robust_seed_rejects_weak_excitation_large_bias_and_missing_support(self):
        from test_scene import scene_motion as motion

        from umi.reconstruction.estimation.metric_initialization import fit_training_seed

        times, poses, imu = motion()
        parameters = load_reconstruction().fusion
        bad_imu = imu.copy()
        bad_imu[:, 4] += 1.5
        with self.assertRaisesRegex(ValueError, '零偏.*超限'):
            fit_training_seed(times, poses, bad_imu, parameters)
        with self.assertRaisesRegex(ValueError, '窗口不足'):
            fit_training_seed(times[::15], poses[::15], imu, parameters)
        with self.assertRaisesRegex(ValueError, 'IMU 缺口'):
            fit_training_seed(times, poses, imu[(imu[:, 0] < 2.) | (imu[:, 0] > 2.4)], parameters)
        still = np.tile(np.eye(4), (len(times), 1, 1))
        imu[:, 1:7] = [0., 0., 0., 0., 0., 9.81]
        with self.assertRaisesRegex(ValueError, '运动激励不足'):
            fit_training_seed(times, still, imu, parameters)

    def test_slow_rotation_is_not_mistaken_for_gyro_bias(self):
        from scipy.spatial.transform import Rotation

        times = np.linspace(.1, 1.9, 15)
        imu_times = np.linspace(0., 2., 1001)
        poses = np.tile(np.eye(4), (len(times), 1, 1))
        poses[:, :3, :3] = Rotation.from_rotvec(np.outer(times, [0., .015, 0.])).as_matrix()
        rotations = Rotation.from_rotvec(np.outer(imu_times, [0., .015, 0.]))
        gyro = np.tile([0., .019, 0.], (len(imu_times), 1))  # .015 motion + .004 bias
        acc = rotations.inv().apply(np.tile([0., 0., 9.81], (len(imu_times), 1)))
        imu = np.column_stack((imu_times, gyro, acc))
        gravity, _, _, evidence = align_inertial(times, poses, imu, load_reconstruction().fusion)
        np.testing.assert_allclose(evidence['initial_gyro_bias_rad_s'], [0., .004, 0.], atol=1e-6)
        np.testing.assert_allclose(gravity, [0., 0., -9.81], atol=.005)

    def test_vio_quality_parameters_have_an_independent_expert_namespace(self):
        values = load_reconstruction(overrides=dict(backends=dict(
            poster_vio=dict(minimum_training_observation_times=10, maximum_position_support_gap_s=.75),
            poster_independent=dict(maximum_position_support_gap_s=3.))))
        self.assertEqual(values.backends.poster_vio.minimum_training_observation_times, 10)
        self.assertEqual(values.backends.poster_vio.maximum_position_support_gap_s, .75)
        self.assertEqual(values.backends.poster_independent.maximum_position_support_gap_s, 3.)
        with self.assertRaises(ValueError):
            load_reconstruction(overrides=dict(backends=dict(poster_vio=dict(minimum_training_observation_times=2))))

    def test_vio_frontend_refinement_and_holdout_settings_validate_and_snapshot(self):
        values = load_reconstruction(overrides=dict(backends=dict(poster_vio=dict(
            frontend=dict(maximum_tracks=120, maximum_track_length=20),
            culling=dict(maximum_rounds=0, maximum_natural_fraction=0), holdout=dict(stride=0)))))
        snapshot = values.public_dict()['backends']['poster_vio']
        self.assertEqual(snapshot['frontend']['maximum_tracks'], 120)
        self.assertEqual(snapshot['culling']['maximum_rounds'], 0)
        self.assertEqual(snapshot['holdout']['stride'], 0)
        for settings in (dict(frontend=dict(minimum_track_length=1)),
                         dict(frontend=dict(maximum_track_length=2)),
                         dict(culling=dict(maximum_rounds=-1)),
                         dict(culling=dict(maximum_natural_fraction=1.)),
                         dict(holdout=dict(stride=1)), dict(holdout=dict(stride=True))):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                load_reconstruction(overrides=dict(backends=dict(poster_vio=settings)))

    def test_specialist_inspired_options_validate_in_expert_namespace(self):
        values = load_reconstruction(overrides=dict(backends=dict(poster_vio=dict(keyframes=dict(maximum_dt_s=0.),
            frontend=dict(revisit=dict(enabled=False)), holdout=dict(natural_stride=0)))))
        snapshot = values.public_dict()['backends']['poster_vio']
        self.assertEqual(snapshot['keyframes']['maximum_dt_s'], 0.)
        self.assertFalse(snapshot['frontend']['revisit']['enabled'])
        self.assertEqual(snapshot['holdout']['natural_stride'], 0)
        for settings in (dict(initialization=dict(maximum_hypotheses=2)),
                         dict(frontend=dict(revisit=dict(match_ratio=1.))),
                         dict(keyframes=dict(maximum_dt_s=-1.)),
                         dict(holdout=dict(natural_stride=1)), dict(culling=dict(precull_iterations=0))):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                load_reconstruction(overrides=dict(backends=dict(poster_vio=settings)))


"""Bounded joint rejection, frozen holdout and temporal feature-budget tests."""



def vio_input(task, *, prepare_detections=True):
    inputs = backend_inputs.vio_input(task)
    if not prepare_detections:
        return inputs
    snapshots = measurements.prepare_detection_group(task, inputs.arms, parallel=True)
    return replace(inputs, detections=dict(zip(inputs.arms, snapshots)))


class PosterVioRefinementTests(unittest.TestCase):
    def setUp(self):

        self.helper = PosterVioWorkflowTests('runTest')
        self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)
        self.inputs = self.helper.inputs

    def prepared(self, *, features=False):
        if features:
            with patch.object(vio_assets, 'track_cameras', side_effect=self.helper.feature_tracks):
                return poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        return poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))

    def test_board_prior_uses_world_vertical_in_local_pose_coordinates(self):
        seed = np.eye(4)
        seed[:3, :3] = Rotation.from_euler('xyz', [.4, -.1, .8]).as_matrix()
        gravity = np.array([0., -9.81, 0.])
        prior = graph._board_pose_prior(seed, gravity, True)

        def cost(world_axis):
            pose = seed.copy()
            pose[:3, :3] = Rotation.from_rotvec(.01 * np.array(world_axis)).as_matrix() @ seed[:3, :3]
            values = gtsam.Values()
            values.insert(graph._BOARD_KEY, gtsam.Pose3(pose))
            return prior.error(values)

        self.assertLess(cost([1, 0, 0]), 1e-6)
        self.assertGreater(cost([0, 1, 0]), 100.)

    def test_solver_matches_observations_by_arm(self):
        request, arms, seed = self.prepared()
        problem = request.problem()
        original = solve_joint_poster_imu(problem, arms, seed)
        reordered = solve_joint_poster_imu(replace(problem, observations=problem.observations[::-1]), arms, seed)
        for arm in problem.arms:
            np.testing.assert_array_equal(original.trajectories[arm], reordered.trajectories[arm])

    def test_tilt_trigger_is_shared_and_holdout_uses_refined_board(self):
        request, arms, seed = self.prepared(features=True)
        change = Rotation.from_rotvec([.025, 0., 0.]).as_matrix()
        tilted = []
        for arm in arms:
            tracks = tuple(dict(track, holdout_mask=np.arange(len(track['pixels'])) % 4 == 2)
                           for track in arm.natural_tracks)
            tilted.append(replace(arm, gravity_m_s2=change @ arm.gravity_m_s2,
                                  observation=replace(arm.observation, natural_tracks=tracks),
                                  parameters=arm.parameters.with_overrides({'backends.poster_vio.board_tilt_minimum_gap_s': .01})))
        result = solve_joint_poster_imu(request.problem(), tuple(tilted), seed)
        self.assertEqual(result.quality.status, 'solved')
        for evidence in result.arm_evidence.values():
            self.assertTrue(evidence['board_tilt']['applied'])
            self.assertGreater(evidence['board_tilt']['correction_deg'], .1)
            self.assertEqual(evidence['natural_holdout']['status'], 'passed')
            self.assertLess(evidence['natural_holdout']['metrics']['rms_px'], 1.)
        right = tilted[1]
        tilted[1] = replace(right, parameters=right.parameters.with_overrides({'backends.poster_vio.board_tilt_minimum_gap_s': 5.}))
        fixed = solve_joint_poster_imu(request.problem(), tuple(tilted), seed)
        for evidence in fixed.arm_evidence.values():
            self.assertFalse(evidence['board_tilt']['applied'])
            self.assertAlmostEqual(evidence['board_tilt']['correction_deg'], 0.)

    def corrupted_tags(self, request, arms, indices):
        pixels = arms[0].pixels.copy()
        pixels[indices] += [150., -100.]
        observation = replace(request.observations[0], tag_corners_px=pixels)
        return replace(request, observations=(observation, request.observations[1])), (
            replace(arms[0], observation=replace(arms[0].observation, tag_corners_px=pixels)), arms[1])

    def test_isolated_bad_tag_is_removed_once_with_original_identity_and_metrics(self):
        request, arms, seed = self.prepared()
        request, arms = self.corrupted_tags(request, arms, [5])
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(result.quality.status, 'solved')
        audit = result.arm_evidence['left']['refinement']
        self.assertEqual(audit['solves'], 2)
        self.assertEqual(audit['cumulative_tag_removed'], 1)
        self.assertEqual(audit['rounds'][0]['removed'][0]['observation'], 5)
        self.assertGreater(audit['rounds'][0]['tag_metrics']['rms_px'], 5.)
        self.assertLess(audit['rounds'][1]['tag_metrics']['rms_px'], 1e-4)
        self.assertEqual(result.arm_evidence['left']['holdout']['status'], 'passed')

    def test_possible_training_support_excludes_holdouts_and_keeps_lenses_separate(self):
        from types import SimpleNamespace

        tags = SimpleNamespace(times=np.array([2., 4.]), holdout=np.array([True, False]),
                               initialized=np.array([True, True]), single_tag=np.array([False, False]))
        arm = SimpleNamespace(initial=SimpleNamespace(node_times=np.arange(7.), tags=tags))
        track = dict(node_indices=np.array([1, 2]), holdout_mask=np.array([True, False]))
        lenses = dict(front=[track] * 2, rear=[track])
        self.assertEqual(poster_vio_inputs._potential_support_gap(arm, lenses), 4.)
        lenses['front'].append(track)
        self.assertEqual(poster_vio_inputs._potential_support_gap(arm, lenses), 2.)

    def test_partner_retry_uses_scene_coverage_limit_and_requires_sufficient_training_coverage(self):
        from copy import deepcopy
        from types import SimpleNamespace

        def arm(name):
            tags = SimpleNamespace(times=np.empty(0), holdout=np.empty(0, bool),
                                   initialized=np.empty(0, bool), single_tag=np.empty(0, bool))
            return SimpleNamespace(arm=name, initial=SimpleNamespace(inertial={}, node_times=np.arange(5.), tags=tags))

        track = dict(node_indices=np.array([2]), holdout_mask=np.array([False]))
        params = self.inputs.episode.scene.parameters.backends.poster_vio
        self.assertEqual(params.maximum_position_support_gap_s, 2.)
        for count in (2, 3):
            recovered, original = arm('left'), arm('right')
            recovered.initial.inertial['recovery_trigger'] = dict(acc_bias_norm_m_s2=1.5)
            candidate = deepcopy(original)
            arms, tracked = [recovered, original], [({}, {}), ({}, {})]
            alternative = (dict(front=[track] * count), {})
            with patch.object(poster_vio_inputs, '_prepare_arm', return_value=candidate), \
                    patch.object(poster_vio_inputs, '_track_features', return_value=[alternative]):
                poster_vio_inputs._recover_partner_coverage(
                    vio_input(self.inputs, prepare_detections=False), arms, tracked, [(None, None)] * 2, None, None, None, {})
            self.assertIs(arms[1], candidate if count == 3 else original)
            self.assertEqual(arms[1].initial.inertial['partner_coverage_recovery']['accepted'], count == 3)

    def test_recovered_arm_gets_full_joint_fit_before_culling(self):
        request, arms, seed = self.prepared()
        arms = (arms[0], replace(arms[1], recovered_inertial_seed=True))
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        for evidence in result.arm_evidence.values():
            self.assertEqual(evidence['refinement']['rounds'][0]['stage'], 'full')
        self.assertEqual(result.quality.status, 'solved')

    def test_excessive_tag_outliers_are_rejected_without_partial_budget_trimming(self):
        request, arms, seed = self.prepared()
        candidates = np.flatnonzero(~arms[0].tag_holdout_mask)
        request, arms = self.corrupted_tags(request, arms, candidates[::3])
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(result.quality.status, 'rejected')
        audit = result.arm_evidence['left']['refinement']
        self.assertEqual(audit['solves'], 1)
        self.assertEqual(audit['cumulative_tag_removed'], 0)
        self.assertIn('tag_count_budget', audit['rounds'][0]['reasons'])

    def test_corrupt_holdout_never_changes_initialization_or_training_fit(self):
        request, arms, seed = self.prepared()
        good = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertGreaterEqual(good.arm_evidence['left']['holdout']['independent_frames'], 2)
        detections = self.helper.detections['left']
        held_times = np.unique(arms[0].times_s[arms[0].tag_indices[arms[0].tag_holdout_mask]])
        times = detections.imu_times_s(self.inputs.recordings['left'].camera.measurements['rear']['cam_time_offset_ns'])
        pixels = detections.corners_half_px.copy()
        pixels[np.isin(np.round(times, 9), held_times)] += [60., -40.]
        self.helper.detections['left'] = replace(detections, corners_half_px=pixels)
        self.inputs.detections.clear()
        bad_request, bad_arms, bad_seed = self.prepared()
        for previous, current in zip(arms, bad_arms):
            np.testing.assert_allclose(previous.seed_poses, current.seed_poses, atol=1e-10)
            np.testing.assert_allclose(previous.gravity_m_s2, current.gravity_m_s2, atol=1e-10)
        bad = solve_joint_poster_imu(bad_request.problem(), bad_arms, bad_seed)
        self.assertEqual(bad.quality.status, 'rejected')
        self.assertEqual(bad.arm_evidence['left']['holdout']['status'], 'rejected')
        self.assertLess(bad.arm_evidence['left']['tag_metrics']['rms_px'], 1e-4)
        np.testing.assert_allclose(good.trajectories['left'], bad.trajectories['left'], atol=1e-8)
        with patch.object(publication, 'write_arm_result') as written, \
                self.assertRaisesRegex(ValueError, '联合图质量拒绝') as failure:
            poster_vio.replay_task(vio_input(self.inputs), request=bad_request, arms=bad_arms, board_seed=bad_seed)
        written.assert_not_called()
        self.assertNotIn('rejected；', str(failure.exception))

    def test_natural_outlier_removal_preserves_other_camera_and_original_indices(self):
        request, arms, seed = self.prepared(features=True)
        tracks = list(arms[0].natural_tracks)
        pixels = tracks[0]['pixels'].copy()
        pixels[2] += [100., -80.]
        tracks[0] = dict(tracks[0], pixels=pixels)
        changed = replace(arms[0], observation=replace(arms[0].observation, natural_tracks=tuple(tracks)))
        result = solve_joint_poster_imu(request.problem(), (changed, arms[1]), seed)
        self.assertEqual(result.quality.status, 'solved')
        audit = result.arm_evidence['left']['refinement']
        removed = audit['rounds'][0]['removed']
        self.assertEqual([(row['camera'], row['track_id'], row['observation']) for row in removed], [('front', 0, 2)])
        self.assertEqual(result.arm_evidence['left']['natural_by_camera']['rear']['observations'],
                         sum(len(track['pixels']) for track in tracks if track['camera'] == 'rear'))

    def test_cumulative_budgets_do_not_reset_across_rounds(self):
        _, arms, _ = self.prepared(features=True)
        item = arms[0]
        selection = observation_selection.initial_selection(item)
        evidence = dict(tag_observation_rms_px=np.zeros(np.count_nonzero(selection['tags'])),
            natural_residuals=[dict(key=list(track_key(track)), errors_px=np.zeros(len(track['pixels'])))
                               for track in item.natural_tracks])
        # Front has 33 original pixels: floor(.15 * 33) = 4 removals total.
        front = next(row for row in evidence['natural_residuals'] if row['key'] == ['front', 0])
        front['errors_px'][2:5] = 100.
        first, decision = observation_selection.propose_cull(item, selection, evidence)
        self.assertEqual(decision['status'], 'refine')
        for row in evidence['natural_residuals']:
            key = tuple(row['key'])
            row['errors_px'] = np.zeros(np.count_nonzero(first['tracks'][key]))
        front['errors_px'][1:3] = 100.
        _, decision = observation_selection.propose_cull(item, first, evidence)
        self.assertEqual(decision['status'], 'rejected')
        self.assertIn('front_natural_count_budget', decision['reasons'])

    def test_recover_invalid_natural_projections_with_untouched_holdout(self):
        request, arms, seed = self.prepared(features=True)
        tracks = [dict(track, holdout_mask=np.arange(len(track['pixels'])) % 4 == 2)
                  for track in arms[0].natural_tracks]
        bad = tracks[0]
        self.assertEqual(track_key(bad), ('front', 0))
        pose = arms[0].seed_poses[bad['node_indices'][0]]
        camera_pose = pose @ np.linalg.inv(arms[0].natural_cameras['front'].T_cam_imu)
        bad['initial_point_m'] = (camera_pose @ [0., 0., -10., 1.])[:3]
        changed = replace(arms[0], observation=replace(arms[0].observation, natural_tracks=tuple(tracks)))
        result = solve_joint_poster_imu(request.problem(), (changed, arms[1]), seed)
        self.assertEqual(result.quality.status, 'solved')
        left = result.arm_evidence['left']
        first = left['refinement']['rounds'][0]
        self.assertTrue(first['applied'])
        self.assertEqual(first['natural_recovery_cameras'], ['front'])
        budget = first['natural_budgets']['front']
        self.assertGreater(budget['cumulative_removed'], budget['maximum_removed'])
        self.assertEqual(budget['cumulative_removed'], budget['invalid_projections_removed'])
        self.assertEqual(left['natural_holdout']['status'], 'passed')
        self.assertIn(['front', 0], left['natural_holdout']['removed_tracks'])

        # The recovery must fail closed if that camera cannot still be tested.
        without_holdout = tuple(dict(track, holdout_mask=np.zeros(len(track['pixels']), dtype=bool))
                                if track['camera'] == 'front' else track for track in tracks)
        result = solve_joint_poster_imu(request.problem(), (replace(changed, observation=replace(changed.observation, natural_tracks=without_holdout)), arms[1]), seed)
        self.assertEqual(result.quality.status, 'rejected')
        first = result.arm_evidence['left']['refinement']['rounds'][0]
        self.assertFalse(first['applied'])
        self.assertIn('front_natural_count_budget', first['reasons'])

    def test_holdout_mask_is_frozen_and_partial_frame_masks_are_rejected(self):
        request, arms, seed = self.prepared()
        path = self.inputs.directory / 'poster_vio/left/numerical_inputs.npz'
        with np.load(path) as arrays:
            np.testing.assert_array_equal(arrays['tag_holdout_mask'], arms[0].tag_holdout_mask)
        mask = arms[0].tag_holdout_mask.copy()
        mask[0] = True
        with self.assertRaisesRegex(ValueError, '完整标签时刻'):
            solve_joint_poster_imu(request.problem(), (replace(arms[0], tag_holdout_mask=mask), arms[1]), seed)

    def test_holdout_rear_frames_are_absent_from_tracking_and_exclusion_polygons(self):
        calls = []
        def capture(video, streams, **kwargs):
            calls.append((video.stem, streams))
            return {'front': (), 'rear': ()}
        with patch.object(vio_assets, 'track_cameras', side_effect=capture):
            _, arms, _ = self.prepared()
        for (arm, streams), item in zip(calls, arms):
            rear = next(stream for stream in streams if stream.camera == 'rear')
            held_nodes = item.tag_indices[item.tag_holdout_mask]
            self.assertFalse(np.isin(rear.node_indices, held_nodes).any())
            detections = self.helper.detections[arm]
            time_offset = self.inputs.recordings[arm].camera.measurements['rear']['cam_time_offset_ns'] * 1e-9
            held_times = item.times_s[held_nodes]
            held_frames = detections.source_frame_indices[
                np.isin(np.round(detections.video_times_s + time_offset, 9), held_times)]
            self.assertFalse(set(held_frames) & rear.excluded_polygons.keys())

    def test_disabled_and_unavailable_holdout_are_not_reported_as_passed(self):
        request, arms, seed = self.prepared()
        changed = tuple(replace(item, tag_holdout_mask=None) for item in arms)
        result = solve_joint_poster_imu(request.problem(), changed, seed)
        self.assertEqual(result.arm_evidence['left']['holdout']['status'], 'not_prepared')
        parameters = self.inputs.episode.scene.parameters.with_overrides({
            'backends.poster_vio.minimum_training_observation_times': 100})
        mask = observation_selection.select_holdout_frames(request.observations[0].times_s, parameters)
        self.assertFalse(mask.any())
        for stride, expected in ((0, 'disabled'), (5, 'insufficient_evidence')):
            changed = tuple(replace(item, tag_holdout_mask=np.zeros(len(item.pixels), dtype=bool),
                parameters=item.parameters.with_overrides({'backends.poster_vio.holdout.stride': stride})) for item in arms)
            result = solve_joint_poster_imu(request.problem(), changed, seed)
            self.assertEqual(result.arm_evidence['left']['holdout']['status'], expected)

    def test_replayed_holdout_cannot_remove_endpoints_or_create_training_gaps(self):
        # The gap-rejection contract uses a strict policy, independently of local/default tuning.
        self.inputs.episode.scene.parameters = self.inputs.episode.scene.parameters.with_overrides({
            'backends.poster_vio.maximum_observation_gap_s': .5})
        request, arms, seed = self.prepared()
        nodes = np.unique(arms[0].tag_indices)
        for removed_nodes, reason in ((nodes[:1], '首尾'), (nodes[3:7], '时间覆盖')):
            held = np.isin(arms[0].tag_indices, removed_nodes)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                solve_joint_poster_imu(request.problem(), (replace(arms[0], tag_holdout_mask=held), arms[1]), seed)

    def test_holdout_selection_respects_whole_frames_local_gaps_and_training_capacity(self):
        parameters = self.inputs.episode.scene.parameters
        times = np.repeat(np.arange(17) * .1, 3)
        held = observation_selection.select_holdout_frames(times, parameters)
        np.testing.assert_array_equal(np.flatnonzero(held.reshape(-1, 3).all(axis=1)), [4, 9, 14])
        self.assertEqual(np.count_nonzero(held), 9)
        limited = parameters.with_overrides({'backends.poster_vio.minimum_training_observation_times': 16})
        held = observation_selection.select_holdout_frames(times, limited)
        self.assertEqual(np.count_nonzero(held), 3)
        strict = parameters.with_overrides({'backends.poster_vio.maximum_observation_gap_s': .15})
        self.assertFalse(observation_selection.select_holdout_frames(times, strict).any())

    def test_holdout_selection_skips_single_tag_frames(self):
        parameters = self.inputs.episode.scene.parameters
        multi_times = np.repeat(np.arange(17) * .1, 3)
        single_times = np.array([.45, .85, 1.15])
        times = np.sort(np.r_[multi_times, single_times])
        held = observation_selection.select_holdout_frames(times, parameters)
        for t in single_times:
            self.assertFalse(held[times == t].any())
        self.assertEqual(np.count_nonzero(held), 9)
        held_multi_times = np.unique(times[held])
        np.testing.assert_allclose(held_multi_times, [.4, .9, 1.4], atol=1e-9)

    def test_round_limit_stops_without_applying_more_candidates(self):
        request, arms, seed = self.prepared()
        request, arms = self.corrupted_tags(request, arms, [5])
        changed = tuple(replace(item, parameters=item.parameters.with_overrides(
                        {'backends.poster_vio.culling.maximum_rounds': 0})) for item in arms)
        result = solve_joint_poster_imu(request.problem(), changed, seed)
        audit = result.arm_evidence['left']['refinement']
        self.assertEqual(result.quality.status, 'rejected')
        self.assertEqual(audit['solves'], 1)
        self.assertFalse(audit['rounds'][0]['applied'])
        self.assertEqual(audit['rounds'][0]['reasons'], ['round_limit'])

    def test_round_limit_allows_only_one_extra_solve_for_one_natural_track(self):
        request, arms, seed = self.prepared()
        arms = tuple(replace(item, parameters=item.parameters.with_overrides({'backends.poster_vio.culling.maximum_rounds': 1}))
                     for item in arms)
        natural = dict(kind='natural', camera='rear', track_id=7)
        cases = (
            ('single track clears', [[natural], [natural, natural], []], 'solved', True, 3),
            ('extra round still has outliers', [[natural], [natural], [natural]], 'rejected', True, 3),
            ('several tracks', [[natural], [natural, dict(natural, track_id=8)]], 'rejected', False, 2),
            ('tag observation', [[natural], [dict(kind='tag')]], 'rejected', False, 2),
        )
        for name, rounds, expected, extended, solves in cases:
            def propose(item, selection, evidence, *, poses):
                removed = next(remaining) if item.arm == 'right' else []
                return selection, dict(status='refine' if removed else 'clean', removed=removed,
                                       natural_recovery_cameras=[])

            with self.subTest(name=name), patch.object(refinement, 'propose_cull', side_effect=propose):
                remaining = iter(rounds)
                result = solve_joint_poster_imu(request.problem(), arms, seed)
                audit = result.arm_evidence['right']['refinement']
                self.assertEqual(result.quality.status, expected)
                self.assertEqual(audit['solves'], solves)
                self.assertEqual(audit['rounds'][1].get('round_limit_extended', False), extended)
                self.assertEqual(audit['rounds'][1]['applied'], extended)
                if expected == 'rejected':
                    self.assertEqual(audit['rounds'][-1]['reasons'], ['round_limit'])
                    self.assertFalse(audit['rounds'][-1]['applied'])

    def test_nonfinite_holdout_projection_cannot_pass_comparisons(self):
        request, arms, seed = self.prepared()
        project = observation_quality.project_observations
        held_count = int(np.count_nonzero(arms[0].tag_holdout_mask))
        def nonfinite_holdout(board, cameras, points, model):
            prediction, camera_points = project(board, cameras, points, model)
            if len(points) == held_count:
                prediction[:] = np.nan
            return prediction, camera_points
        with patch.object(observation_quality, 'project_observations', side_effect=nonfinite_holdout), \
                self.assertRaisesRegex(ValueError, '留出投影'):
            solve_joint_poster_imu(request.problem(), arms, seed)


# KB4 regressions for specialist-inspired initialization, tracking and recovery.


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
                                  maximum_track_length=5, parameters=load_reconstruction().backends.poster_vio)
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
                                  maximum_track_length=40, parameters=load_reconstruction().backends.poster_vio)
        tracker.pending = [dict(track_id=0, node_indices=np.arange(10), pixels=pixels,
                               camera='rear', descriptor=None, revisit_count=0)]
        tracker.selected_index = 10
        tracks = tracker.finish()
        self.assertEqual(len(tracks), 1)
        np.testing.assert_allclose(tracks[0]['initial_point_m'], point, atol=1e-7)
        np.testing.assert_array_equal(np.flatnonzero(tracks[0]['holdout_mask']), [4, 9])
        np.testing.assert_array_equal(tracks[0]['pixels'], pixels)


class SpecialistTaskTests(unittest.TestCase):
    def setUp(self):
        self.helper = PosterVioWorkflowTests('runTest')
        self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)
        self.inputs = self.helper.inputs

    def test_production_initializer_removes_isolated_bad_tag_before_inertial_fit(self):
        detections = self.helper.detections['left']
        pixels = detections.corners_half_px.copy()
        pixels[5] += [150., -100.]
        self.helper.detections['left'] = replace(detections, corners_half_px=pixels)
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        self.assertFalse(arms[0].tag_initialization_mask[5])
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(result.quality.status, 'solved')
        self.assertEqual(result.arm_evidence['left']['refinement']['initialization_removed'], 1)
        expected = np.linalg.inv(self.helper.board_pose) @ self.helper.poses('left', arms[0].times_s)
        np.testing.assert_allclose(result.trajectories['left'], expected, atol=1e-5)
        with np.load(self.inputs.directory / 'poster_vio/left/numerical_inputs.npz') as arrays:
            np.testing.assert_array_equal(arrays['pixels'], arms[0].pixels)
            np.testing.assert_array_equal(arrays['tag_initialization_mask'], arms[0].tag_initialization_mask)

    def test_single_tag_after_initialization_enters_graph_only_as_training_pixels(self):
        from umi.reconstruction.backends.poster_vio.observations.selection import initial_selection

        detections = self.helper.detections['left']
        sample = detections.sample_indices[-1]
        rows = np.flatnonzero(detections.sample_indices == sample)
        usable = detections.usable.copy()
        usable[rows[1:]] = False
        self.helper.detections['left'] = replace(detections, usable=usable)
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        item = arms[0]
        single = item.single_tag_factor_mask
        self.assertEqual(int(single.sum()), 1)
        self.assertFalse(item.tag_initialization_mask[single].any())
        self.assertFalse(item.tag_holdout_mask[single].any())
        self.assertTrue(initial_selection(item)['tags'][single].all())
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(result.quality.status, 'solved')

    def test_initializer_rejects_widespread_outliers_without_relaxing_budget(self):
        detections = self.helper.detections['left']
        pixels = detections.corners_half_px.copy()
        pixels[::3] += [150., -100.]
        self.helper.detections['left'] = replace(detections, corners_half_px=pixels)
        with self.assertRaisesRegex(ValueError, '鲁棒初始化'):
            poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))

    def test_initialization_and_joint_rejection_share_the_original_budget(self):
        detections = self.helper.detections['left']
        pixels = detections.corners_half_px.copy()
        pixels[5] += [150., -100.]
        self.helper.detections['left'] = replace(detections, corners_half_px=pixels)
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        item = arms[0]
        budget = int(np.ceil(item.parameters.shared.poster.culling.maximum_fraction * np.count_nonzero(~item.tag_holdout_mask)))
        indices = np.flatnonzero(~item.tag_holdout_mask & item.tag_initialization_mask)[::3][:budget]
        pixels = item.pixels.copy()
        pixels[indices] += [150., -100.]
        request = replace(request, observations=(replace(request.observations[0], tag_corners_px=pixels), request.observations[1]))
        result = solve_joint_poster_imu(request.problem(), (replace(item, observation=replace(item.observation, tag_corners_px=pixels)), arms[1]), seed)
        self.assertEqual(result.quality.status, 'rejected')
        record = result.arm_evidence['left']['refinement']
        self.assertEqual(record['cumulative_tag_removed'], 1)
        self.assertIn('tag_count_budget', record['rounds'][0]['reasons'])

    def test_refinement_warm_starts_remaining_states_and_keeps_time_keys_fixed(self):
        from umi.reconstruction.backends.poster_vio import solve as solver
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        pixels = arms[0].pixels.copy()
        pixels[5] += [150., -100.]
        arms = (replace(arms[0], observation=replace(arms[0].observation, tag_corners_px=pixels)), arms[1])
        request = replace(request, observations=(replace(request.observations[0], tag_corners_px=pixels), request.observations[1]))
        calls = []
        original = solver._solve_once
        def capture(*args, **kwargs):
            calls.append((kwargs['warm'] is not None, {name: nodes.copy() for name, nodes in kwargs['graph_nodes'].items()}))
            return original(*args, **kwargs)
        with patch.object(solver, '_solve_once', side_effect=capture):
            solved = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(solved.quality.status, 'solved')
        self.assertFalse(calls[0][0])
        self.assertTrue(all(warm for warm, _ in calls[1:]))
        for _, grids in calls[1:]:
            for name in grids:
                np.testing.assert_array_equal(grids[name], calls[0][1][name])

    def test_short_precull_solve_continues_warm_without_consuming_a_cull_round(self):
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        changed = []
        for item in arms:
            poses = item.seed_poses.copy()
            poses[:, 0, 3] += .01
            changed.append(replace(item, seed_poses=poses, parameters=item.parameters.with_overrides(
                {'backends.poster_vio.culling.precull_iterations': 1})))
        result = solve_joint_poster_imu(request.problem(), tuple(changed), seed)
        self.assertEqual(result.quality.status, 'solved')
        records = result.arm_evidence['left']['refinement']['rounds']
        self.assertEqual([record['stage'] for record in records], ['precull', 'full'])
        self.assertEqual([record['round'] for record in records], [0, 0])
        self.assertTrue(records[-1]['warm_started'])
        self.assertFalse(any(record['applied'] for record in records))

    def test_short_precull_budget_matches_long_precull_solution(self):
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        long_arms = tuple(replace(item, parameters=item.parameters.with_overrides(
            {'backends.poster_vio.culling.precull_iterations': 8})) for item in arms)
        short_arms = tuple(replace(item, parameters=item.parameters.with_overrides(
            {'backends.poster_vio.culling.precull_iterations': 3})) for item in arms)
        long = solve_joint_poster_imu(request.problem(), long_arms, seed)
        short = solve_joint_poster_imu(request.problem(), short_arms, seed)
        self.assertEqual(long.quality.status, 'solved')
        self.assertEqual(short.quality.status, 'solved')
        self.assertAlmostEqual(long.quality.reprojection_rms_px,
                               short.quality.reprojection_rms_px, delta=1e-8)
        for arm in request.arms:
            np.testing.assert_allclose(short.trajectories[arm], long.trajectories[arm], atol=1e-8)

    def test_short_precull_natural_budget_rejection_continues_to_full_before_rejecting(self):
        from umi.reconstruction.backends.poster_vio import solve as vio_solve

        with patch.object(vio_assets, 'track_cameras', side_effect=self.helper.feature_tracks):
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        changed = tuple(replace(item, parameters=item.parameters.with_overrides(
            {'backends.poster_vio.culling.precull_iterations': 1})) for item in arms)
        real_propose = vio_solve.propose_cull
        calls = []

        def wrapped_propose(item, selection, evidence, *, poses=None):
            calls.append((item.arm, len(calls)))
            if len(calls) <= len(changed):
                return selection, dict(status='rejected', reasons=['front_natural_count_budget'],
                                       natural_budgets={}, natural_recovery_cameras=[],
                                       base_tag_budgets={}, removed=[dict(kind='natural')])
            return real_propose(item, selection, evidence, poses=poses)

        with patch.object(vio_solve, 'propose_cull', side_effect=wrapped_propose):
            result = solve_joint_poster_imu(request.problem(), changed, seed)
        self.assertEqual(result.quality.status, 'solved')
        records = result.arm_evidence['left']['refinement']['rounds']
        self.assertEqual([record['stage'] for record in records], ['precull', 'full'])
        self.assertEqual([record['round'] for record in records], [0, 0])
        self.assertEqual(records[0]['reasons'], ['front_natural_count_budget'])
        self.assertTrue(records[1]['warm_started'])

    def test_short_precull_base_tag_budget_rejection_continues_to_full_before_rejecting(self):
        from umi.reconstruction.backends.poster_vio import solve as vio_solve

        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        changed = tuple(replace(item, parameters=item.parameters.with_overrides(
            {'backends.poster_vio.culling.precull_iterations': 1})) for item in arms)
        real_propose = vio_solve.propose_cull
        calls = []

        def wrapped_propose(item, selection, evidence, *, poses=None):
            calls.append((item.arm, len(calls)))
            if len(calls) <= len(changed):
                return selection, dict(status='rejected', reasons=['right_base_tag_count_budget'],
                                       natural_budgets={}, natural_recovery_cameras=[],
                                       base_tag_budgets={}, removed=[dict(kind='base_tag')])
            return real_propose(item, selection, evidence, poses=poses)

        with patch.object(vio_solve, 'propose_cull', side_effect=wrapped_propose):
            result = solve_joint_poster_imu(request.problem(), changed, seed)
        self.assertEqual(result.quality.status, 'solved')
        records = result.arm_evidence['left']['refinement']['rounds']
        self.assertEqual([record['stage'] for record in records], ['precull', 'full'])
        self.assertEqual([record['round'] for record in records], [0, 0])
        self.assertEqual(records[0]['reasons'], ['right_base_tag_count_budget'])
        self.assertTrue(records[1]['warm_started'])

    def test_holdout_isolates_depth_barrier_and_filters_single_frame_false_positive(self):
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        baseline = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(baseline.quality.status, 'solved')

        left = arms[0]
        selection = observation_selection.initial_selection(left)
        subset = observation_selection.training_subset(left, selection)
        self.assertEqual(len(subset.depth_barrier_points_m), int(np.count_nonzero(selection['tags'])))

        # Corrupt a single tag on one multi-tag holdout frame (>3 tags so rigid-board majority holds)
        # AND place its 3D board point behind the camera to verify neither barrier nor holdout false-rejects.
        held_nodes, counts = np.unique(left.tag_indices[left.tag_holdout_mask], return_counts=True)
        rich_nodes = held_nodes[counts >= 3]
        self.assertGreaterEqual(len(rich_nodes), 1)
        bad_row = int(np.flatnonzero(left.tag_holdout_mask & (left.tag_indices == rich_nodes[0]))[0])
        pixels = left.pixels.copy()
        pixels[bad_row] = np.array([[40., 40.], [58., 40.], [58., 58.], [40., 58.]])
        board_points = left.board_points_m.copy()
        board_points[bad_row] += np.array([0., 0., -5.0])
        corrupted_obs = replace(left.observation, tag_corners_px=pixels)
        corrupted_left = replace(left, observation=corrupted_obs, board_points_m=board_points)
        corrupted_req = replace(request, observations=(corrupted_obs, request.observations[1]))
        solved = solve_joint_poster_imu(corrupted_req.problem(), (corrupted_left, arms[1]), seed)
        self.assertEqual(solved.quality.status, 'solved')
        self.assertEqual(solved.arm_evidence['left']['holdout']['status'], 'passed')
        self.assertEqual(solved.arm_evidence['left']['holdout']['consensus_outliers_removed'], 1)
        np.testing.assert_allclose(baseline.trajectories['left'], solved.trajectories['left'], atol=1e-8)

        # Forward-FOV filter in select_tag_observations drops >=85 deg corner detections when model is provided.
        detections = self.helper.detections['left']
        raw_corners = detections.corners_half_px.copy()
        raw_corners[0] = np.array([[245., 245.], [260., 245.], [260., 260.], [245., 260.]])  # crop [5..20, 5..20] -> >95 deg
        with_corner = replace(detections, corners_half_px=raw_corners)
        offset_ns = self.inputs.recordings['left'].camera.measurements['rear']['cam_time_offset_ns']
        board = tag_board.load()
        unfiltered = select_tag_observations(with_corner, board, offset_ns, left.parameters)
        filtered = select_tag_observations(with_corner, board, offset_ns, left.parameters,
                                           model=left.camera_model)
        self.assertEqual(len(filtered[0]), len(unfiltered[0]) - 1)

    def test_natural_holdout_corruption_rejects_without_changing_training_solution(self):
        with patch.object(vio_assets, 'track_cameras', side_effect=self.helper.feature_tracks):
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        changed = []
        for item in arms:
            tracks = tuple(dict(track, holdout_mask=np.arange(len(track['pixels'])) % 4 == 2)
                           for track in item.natural_tracks)
            changed.append(replace(item, observation=replace(item.observation, natural_tracks=tracks)))
        good = solve_joint_poster_imu(request.problem(), tuple(changed), seed)
        self.assertEqual(good.quality.status, 'solved')
        self.assertEqual(good.arm_evidence['left']['natural_holdout']['status'], 'passed')
        tracks = []
        for track in changed[0].natural_tracks:
            pixels = track['pixels'].copy()
            pixels[track['holdout_mask']] += [60., -40.]
            tracks.append(dict(track, pixels=pixels))
        changed[0] = replace(changed[0], observation=replace(changed[0].observation, natural_tracks=tuple(tracks)))
        bad = solve_joint_poster_imu(request.problem(), tuple(changed), seed)
        self.assertEqual(bad.quality.status, 'rejected')
        self.assertEqual(bad.arm_evidence['left']['natural_holdout']['status'], 'rejected')
        for arm in request.arms:
            np.testing.assert_allclose(good.trajectories[arm], bad.trajectories[arm], atol=1e-8)

    def test_track_observation_cap_is_numerically_equivalent_on_synthetic_scene(self):
        with patch.object(vio_assets, 'track_cameras', side_effect=self.helper.feature_tracks):
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        capped_arms, capped_observations = [], []
        for arm, observation in zip(arms, request.observations):
            tracks = []
            for track in arm.natural_tracks:
                nodes, pixels = subsample_observations(track['node_indices'], track['pixels'], 8)
                tracks.append(dict(track, node_indices=nodes, pixels=pixels))
            capped_arms.append(replace(arm, observation=replace(arm.observation, natural_tracks=tuple(tracks))))
            capped_observations.append(replace(observation, natural_tracks=tuple(tracks)))
        capped_request = replace(request, observations=tuple(capped_observations))
        full = solve_joint_poster_imu(request.problem(), arms, seed)
        capped = solve_joint_poster_imu(capped_request.problem(), tuple(capped_arms), seed)
        self.assertEqual(full.quality.status, 'solved')
        self.assertEqual(capped.quality.status, 'solved')
        self.assertLess(
            sum(capped.arm_evidence[arm]['natural_observations'] for arm in request.arms),
            sum(full.arm_evidence[arm]['natural_observations'] for arm in request.arms))
        self.assertAlmostEqual(full.quality.reprojection_rms_px,
                               capped.quality.reprojection_rms_px, delta=1e-5)
        for arm in request.arms:
            np.testing.assert_allclose(capped.trajectories[arm], full.trajectories[arm], atol=1e-6)

    def test_keyframes_and_conditional_recovery_match_dense_accelerated_motion(self):
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(self.inputs))
        changed, observations, truths = [], [], {}
        for item, observation in zip(arms, request.observations):
            times = np.unique(np.round(np.r_[np.linspace(item.times_s[0], item.times_s[-1], 121),
                                            item.times_s[item.tag_indices]], 9))
            acceleration = .08 if item.arm == 'left' else -.06
            world = np.tile(np.eye(4), (len(times), 1, 1))
            world[:, 0, 3] = .12 * times + .5 * acceleration * times ** 2
            body = np.linalg.inv(self.helper.board_pose) @ world
            indices = np.searchsorted(times, item.times_s[item.tag_indices])
            pixels, _ = project_observations(np.eye(4), body[indices] @ np.linalg.inv(item.T_cam_imu),
                                               item.board_points_m, item.camera_model)
            imu = item.imu.copy()
            imu[:, 4] = acceleration
            velocity = np.column_stack((.12 + acceleration * times, np.zeros((len(times), 2))))
            velocity = velocity @ self.helper.board_pose[:3, :3]
            obs = replace(observation, tag_corners_px=pixels)
            changed.append(replace(item, observation=obs, times_s=times, seed_poses=body, seed_velocities=velocity,
                tag_indices=indices, imu=imu))
            observations.append(obs)
            truths[item.arm] = body
        request = replace(request, observations=tuple(observations))
        sparse = solve_joint_poster_imu(request.problem(), tuple(changed), seed)
        dense_arms = tuple(replace(item, parameters=item.parameters.with_overrides(
            {'backends.poster_vio.keyframes.maximum_dt_s': 0.})) for item in changed)
        dense = solve_joint_poster_imu(request.problem(), dense_arms, seed)
        self.assertEqual(sparse.quality.status, 'solved')
        for item in changed:
            recovery = sparse.arm_evidence[item.arm]['keyframes']
            self.assertGreater(recovery['recovered_nodes'], 60)
            self.assertLess(recovery['global_nodes'], len(item.times_s) // 2)
            np.testing.assert_allclose(sparse.trajectories[item.arm], dense.trajectories[item.arm], atol=2e-5)
            np.testing.assert_allclose(sparse.trajectories[item.arm], truths[item.arm], atol=2e-5)


# Prepared-recording to joint BA regressions, with synthetic pixels and native clocks.


class PosterVioWorkflowTests(unittest.TestCase):
    def setUp(self):
        from test_poster import poster_fusion_fixture as fixture
        self.data = fixture()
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
        parameters = parameters.with_overrides({'backends.poster_vio.frontend.use_front_natural': True})
        scene = SimpleNamespace(parameters=parameters, trajectory=SimpleNamespace(values=trajectory),
            environment_tag_detection=True, tag_layout=tag_board.DEFAULT_LAYOUT,
            name='fixture', reconstruction_mode='poster_vio', poster_vio_base_tag_enabled=True)
        episode = SimpleNamespace(root=self.root / 'take_001', scene=scene,
                                  expected_arms=('left', 'right'), recordings=paths,
                                  recording_refs={arm: dict(sha256=arm) for arm in paths},
                                  session=SimpleNamespace(name='batch'))
        self.inputs = TaskInputs(episode, recordings, dict(left=0., right=.12), self.root / 'run',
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
        board = tag_board.load(episode.scene.tag_layout)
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
        board = tag_board.load(inputs.tag_layout)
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
        board = tag_board.load(inputs.tag_layout)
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
        parameters = inputs.parameters.with_overrides({'backends.poster_vio.maximum_observation_gap_s': 1.0})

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
            tag_board.load().sheet_size_m, gravity_in_board=expected_gravity)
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
            tag_board.load().sheet_size_m,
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
            {'backends.poster_vio.culling.maximum_rounds': 0}))
        changed_request = replace(request, observations=(replace(request.observations[0], tag_corners_px=pixels),
                                                         request.observations[1]))
        solved = solve_joint_poster_imu(changed_request.problem(), (changed_arm, arms[1]), seed)
        self.assertEqual(solved.quality.status, 'rejected')
        self.assertTrue(np.isfinite(solved.trajectories['left']).all())


class PosterVioPublicationTests(unittest.TestCase):
    def test_no_map_workflow_publication_reuse_viewer_and_atomic_failure(self):
        from test_poster import PosterIndependentWorkflowTests

        from umi.viewer import maps
        from umi.scene import schedule as workflow
        from umi.scene.maps import binding as lifecycle_binding
        from umi.store.task_results import read_arm_summary

        boundary = PosterIndependentWorkflowTests('runTest')
        boundary.setUp()
        self.addCleanup(boundary.doCleanups)
        boundary.configure('poster_vio', confirmed=True)
        numerical = PosterVioWorkflowTests('runTest')
        numerical.setUp()
        self.addCleanup(numerical.doCleanups)
        helper = boundary.helper
        for arm, path in helper.recording_paths.items():
            prepared = numerical.inputs.recordings[arm]
            helper.cameras[path] = replace(helper.cameras[path], measurements=prepared.camera.measurements)
            helper.prepared_recordings[path] = replace(helper.prepared_recordings[path],
                video_times_s=prepared.video_times_s, imu=prepared.imu)
        plan = helper.batch_root / '.pipeline/map_epochs.yaml'
        plan.write_text('invalid: [this map plan must not be read')
        with patch.object(lifecycle_binding, 'bind_map', side_effect=AssertionError('must not bind a map')), \
                patch('umi.scene.task.run.validate_engines', side_effect=AssertionError('must not require ORB')), \
                patch.object(vio_assets, 'track_cameras', side_effect=numerical.feature_tracks):
            result = workflow.run_episode(helper.episode_path)
        self.assertEqual(result['status'], 'ok')
        output = helper.task_root / 'results'
        manifest = json.loads((output / 'episode.json').read_text())
        run = result_paths(output).evidence
        self.assertEqual(manifest['kind'], 'umi_scene_episode')
        self.assertEqual(manifest['schema_version'], 8)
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


# Real LM and asynchronous two-arm regressions for the rigid base-tag graph.


class CrossCameraBaseTagTests(unittest.TestCase):
    def setUp(self):
        self.model = Kb4Model(500., 510., 720., 720., .01, -.001, 0., 0.)
        self.params = SimpleNamespace(corners=SimpleNamespace(huber=2., sigma_px=1., sigma_per_radius_px=0.))
        self.observer = gtsam.Pose3(gtsam.Rot3.RzRyRx(.03, -.02, .01), np.array([.1, -.1, .02]))
        self.owner = gtsam.Pose3(gtsam.Rot3.RzRyRx(-.03, .04, -.01), np.array([.2, .03, .1]))
        self.mount = gtsam.Pose3(gtsam.Rot3.RzRyRx(.12, -.09, .03), np.array([.05, -.02, .6]))
        self.ext = gtsam.Pose3(gtsam.Rot3.RzRyRx(.02, .01, -.01), np.array([.03, .01, .02])).matrix()
        self.size = .08

    def test_kit_accepts_metadata_and_rejects_invalid_sizes(self):
        parsed = gripper_paths({'tcp': '/tmp/tcp.json', 'base_tag': {'id': 2, 'size_mm': 20}})
        self.assertEqual(parsed['base_tag']['size_mm'], 20.)
        for size in (True, 0., -1., float('nan'), float('inf')):
            with self.subTest(size=size), self.assertRaises(ValueError):
                gripper_paths({'tcp': '/tmp/tcp.json', 'base_tag': {'id': 2, 'size_mm': size}})

    def test_all_three_pose_jacobians_match_central_retract_differences(self):
        pixels = np.full((4, 2), 700.)
        poses = [self.observer, self.owner, self.mount]
        _, *analytic = factors.cross_base_tag_error(*poses, self.ext, self.model, pixels, self.size)
        for variable, expected in enumerate(analytic):
            columns = []
            for axis in np.eye(6) * 1e-6:
                plus, minus = poses.copy(), poses.copy()
                plus[variable] = plus[variable].retract(axis)
                minus[variable] = minus[variable].retract(-axis)
                columns.append((factors.cross_base_tag_error(*plus, self.ext, self.model, pixels, self.size)[0]
                                - factors.cross_base_tag_error(*minus, self.ext, self.model, pixels, self.size)[0]) / 2e-6)
            np.testing.assert_allclose(expected, np.array(columns).T, atol=2e-5, rtol=2e-6)

    def test_cross_factor_uses_one_projection_for_all_three_jacobians(self):
        from unittest.mock import patch

        original = Kb4Model.project
        with patch.object(Kb4Model, 'project', autospec=True,
                          side_effect=lambda model, points: original(model, points)) as project:
            factors.cross_base_tag_error(self.observer, self.owner, self.mount, self.ext,
                                          self.model, np.zeros((4, 2)), self.size)
        self.assertEqual(project.call_count, 1)

    def test_joint_mount_optimization_converges_from_biased_seed(self):
        observer, owner, tag = [gtsam.symbol(c, 0) for c in ('x', 'y', 't')]
        corners = factors.base_tag_corners_m(self.size)
        cross_pixels = self.model.project(factors.transform_points(
            self.ext @ self.observer.inverse().matrix() @ self.owner.matrix() @ self.mount.matrix(), corners))
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        for key, pose in ((observer, self.observer), (owner, self.owner)):
            values.insert(key, pose)
            graph.add(gtsam.NonlinearEqualityPose3(key, pose))
        biased = self.mount.retract(np.array([.04, -.03, .02, .006, -.004, .008]))
        factors.add_base_tag_prior(graph, values, tag, biased.matrix(),
                                   rotation_sigma_rad=.2, translation_sigma_m=.03)
        for _ in range(8):
            factors.add_cross_base_tag_factor(graph, observer_key=observer, owner_key=owner,
                tag_key=tag, T_cam_imu=self.ext, model=self.model, pixels=cross_pixels,
                parameters={'size_m': self.size, 'scene': self.params})
        final = gtsam.LevenbergMarquardtOptimizer(graph, values).optimize()
        self.assertLess(graph.error(final), graph.error(values) * .001)
        np.testing.assert_allclose(final.atPose3(tag).matrix(), self.mount.matrix(), atol=3e-4)

    def test_nonpositive_depth_guard_and_depth_barrier_jacobians(self):
        behind = gtsam.Pose3(gtsam.Rot3.RzRyRx(.05, -.04, .02), np.array([0., 0., -0.2]))
        pixels = np.full((4, 2), 720.)
        res_cross, j_obs, j_own, j_tag = factors.cross_base_tag_error(
            self.observer, self.observer, behind, np.eye(4), self.model, pixels, self.size)
        np.testing.assert_array_equal(res_cross, 0.)
        for jac in (j_obs, j_own, j_tag):
            np.testing.assert_array_equal(jac, 0.)

        poses = [self.observer, self.owner, gtsam.Pose3(gtsam.Rot3.RzRyRx(.05, -.04, .02), np.array([0., 0., .001]))]
        _, *analytic = factors.cross_base_tag_depth_barrier(*poses, np.eye(4), self.size)
        for variable, expected in enumerate(analytic):
            cols = []
            for d in np.eye(6) * 1e-6:
                plus, minus = poses.copy(), poses.copy()
                plus[variable] = plus[variable].retract(d)
                minus[variable] = minus[variable].retract(-d)
                cols.append((factors.cross_base_tag_depth_barrier(*plus, np.eye(4), self.size)[0]
                             - factors.cross_base_tag_depth_barrier(*minus, np.eye(4), self.size)[0]) / 2e-6)
            np.testing.assert_allclose(expected, np.array(cols).T, atol=1e-5, rtol=1e-5)


class BaseTagWorkflowTests(unittest.TestCase):
    def prepared(self):
        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
        helper = PosterVioWorkflowTests('runTest')
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))
        request = replace(request, clock_offsets_s={'left': -.023, 'right': .12779 - .023})
        specs = {arm: dict(id=i + 2, size_m=.08) for i, arm in enumerate(request.arms)}
        truth_mounts = {}
        for item in arms:
            camera = item.natural_cameras['front']
            mount_camera = gtsam.Pose3(gtsam.Rot3.RzRyRx(.15, -.09, .03), np.array([.05, .03, .5])).matrix()
            truth_mounts[item.arm] = np.linalg.inv(camera.T_cam_imu) @ mount_camera
        observations = []
        for obs in request.observations:
            item = next(item for item in arms if item.arm == obs.arm)
            camera = item.natural_cameras['front']
            rows = []
            # These are real working-lens local exposure times. The other hand
            # generally has no state at the corresponding physical instant yet.
            for time in item.times_s[5:-5:4]:
                for target in request.arms:
                    owner_time = base_tags.observation_times(request, obs.arm, target, time)
                    observer_pose = helper.poses(obs.arm, np.array([time]))[0]
                    owner_pose = helper.poses(target, np.array([owner_time]))[0]
                    camera_tag = camera.T_cam_imu @ np.linalg.inv(observer_pose) @ owner_pose @ truth_mounts[target]
                    pixels = camera.model.project(factors.transform_points(camera_tag, factors.base_tag_corners_m(.08)))
                    rows.append((target, float(time), specs[target]['id'], pixels))
            observations.append(replace(obs, base_tag_target_arms=tuple(r[0] for r in rows),
                base_tag_times_s=np.array([r[1] for r in rows]), base_tag_ids=np.array([r[2] for r in rows]),
                base_tag_corners_px=np.array([r[3] for r in rows])))
        request = replace(request, observations=tuple(observations), base_tag_specs=specs)
        arms = tuple(replace(item, observation=obs, T_imu_base_tag=gtsam.Pose3(truth_mounts[item.arm]).retract(
            np.array([.01, -.01, .01, .001, -.001, .001])).matrix()) for item, obs in zip(arms, observations))
        return request, arms, seed, truth_mounts

    def test_full_vio_joint_optimization_uses_asynchronous_cross_factors_and_warm_start(self):
        request, arms, seed, mounts = self.prepared()
        expanded = base_tags.expand_nodes(request.problem(), arms)
        self.assertTrue(any(len(new.times_s) > len(old.times_s) for old, new in zip(arms, expanded)))
        result = solve_joint_poster_imu(request.problem(), expanded, seed)
        self.assertEqual(result.quality.status, 'solved')
        for arm, evidence in result.arm_evidence.items():
            base = evidence['base_tag']
            self.assertGreater(base['cross']['count'], 0)
            self.assertNotIn('self', base)
            self.assertTrue(all(row['status'] == 'skipped' for row in base['observations']
                                if row['kind'] == 'self'))
            self.assertLess(base['cross']['rms_px'], .01)
            np.testing.assert_allclose(base['corrections']['T_imu_base_tag_optimized'], mounts[arm], atol=1e-3)
            self.assertTrue(evidence['base_tag_extrinsics_optimized'])

    def test_nanosecond_rounding_keeps_original_observations_on_their_state(self):
        request, arms, _, _ = self.prepared()
        arms = tuple(replace(item, times_s=item.times_s + 2e-10) for item in arms)
        expanded = base_tags.expand_nodes(request.problem(), arms)
        for original, current in zip(arms, expanded):
            np.testing.assert_allclose(current.times_s[current.tag_indices],
                                       original.times_s[original.tag_indices], atol=1e-9, rtol=0)

    def test_second_node_expansion_does_not_resample_already_frozen_states(self):
        from unittest.mock import patch

        request, arms, _, _ = self.prepared()
        expanded = base_tags.expand_nodes(request.problem(), arms)
        with patch.object(base_tags, 'resample_pose_series') as resample:
            repeated = base_tags.expand_nodes(request.problem(), expanded)
        resample.assert_not_called()
        for original, same in zip(expanded, repeated):
            self.assertIs(original, same)

    def test_contract_rejects_wrong_id_owner_and_missing_clock(self):
        request, _, _, _ = self.prepared()
        first = replace(request.observations[0], base_tag_ids=np.full_like(request.observations[0].base_tag_ids, 99))
        with self.assertRaisesRegex(ValueError, '归属'):
            validate_problem(replace(request, observations=(first, request.observations[1])).problem())
        with self.assertRaisesRegex(ValueError, '时钟'):
            validate_problem(replace(request, clock_offsets_s={}).problem())
        scalar_time = replace(request.observations[0], base_tag_times_s=np.array(0.))
        with self.assertRaisesRegex(ValueError, '契约'):
            validate_problem(replace(request, observations=(scalar_time, request.observations[1])).problem())

    def test_original_base_tag_cull_budget_never_resets(self):
        request, arms, _, _ = self.prepared()
        item, obs = arms[0], request.observations[0]
        selected = observation_selection.initial_selection(item)
        self.assertTrue(selected['base_tags'].all())
        # More than half of one target's observed pixels are corrupted.
        records = [dict(status='used', observation=i, rms_px=100.) for i in range(0, len(obs.base_tag_times_s), 2)]
        evidence = dict(tag_observation_rms_px=np.zeros(np.count_nonzero(selected['tags'])), natural_residuals=[],
                        base_tag=dict(observations=records))
        _, decision = observation_selection.propose_cull(item, selected, evidence)
        self.assertEqual(decision['status'], 'rejected')
        self.assertTrue(any('base_tag' in reason for reason in decision['reasons']))

    def test_too_large_mount_correction_rejects_the_joint_result(self):
        request, arms, seed, _ = self.prepared()
        arms = tuple(replace(item, parameters=item.parameters.with_overrides(
            {'backends.poster_vio.base_tag.cross_maximum_translation_correction_m': 1e-6})) for item in arms)
        result = solve_joint_poster_imu(request.problem(), base_tags.expand_nodes(request.problem(), arms), seed)
        self.assertEqual(result.quality.status, 'rejected')
        self.assertTrue(any(row['base_tag']['corrections']['status'] == 'rejected'
                            for row in result.arm_evidence.values()))

    def test_base_tag_corner_outlier_is_removed_with_original_row_identity(self):
        request, arms, seed, _ = self.prepared()
        first = request.observations[0]
        corrupted = first.base_tag_corners_px.copy()
        row = first.base_tag_target_arms.index('right')
        corrupted[row] += [90., -80.]
        request = replace(request, observations=(replace(first, base_tag_corners_px=corrupted),
                                                 request.observations[1]))
        result = solve_joint_poster_imu(request.problem(), base_tags.expand_nodes(request.problem(), arms), seed)
        self.assertEqual(result.quality.status, 'solved')
        audit = result.arm_evidence['left']['refinement']
        self.assertEqual(audit['cumulative_base_tag_removed'], 1)
        removed = [row for round_ in audit['rounds'] for row in round_['removed'] if row['kind'] == 'base_tag']
        self.assertEqual([entry['observation'] for entry in removed], [row])

    def production_fixture(self, *, pairs=(), self_frames=None, cross_frames=None,
                           single=False, outside_only=False, poster_gap_arms=()):
        from umi.perception.poster import geometry
        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
        helper = PosterVioWorkflowTests('runTest')
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        if single:
            helper.inputs.episode.expected_arms = ('left',)
            helper.inputs.recordings.pop('right')
        if poster_gap_arms:
            times = np.round(np.arange(.1, 5.91, .06), 6)
            imu_times = np.linspace(0., 6., 3001)
            imu = np.column_stack((imu_times, np.zeros((len(imu_times), 5)), np.full(len(imu_times), 9.81)))
            board = tag_board.load()
            for arm, recording in helper.inputs.recordings.items():
                recording.video_times_s, recording.imu = times, imu
                sample_times = times[1:-1:2]
                sample_indices = np.repeat(np.arange(len(sample_times)), 3)
                tag_ids = np.tile([18, 42, 82], len(sample_times))
                rear = recording.camera.measurements['rear']
                imu_times_s = sample_times[sample_indices] + rear['cam_time_offset_ns'] * 1e-9
                common_times = imu_times_s + helper.inputs.offsets_s[arm]
                usable = np.ones(len(tag_ids), dtype=bool)
                if arm in poster_gap_arms:
                    usable &= (common_times <= 1.5) | (common_times >= 4.3)
                pixels, _ = project_observations(helper.board_pose,
                    helper.poses(arm, imu_times_s) @ poster_vio_inputs.imu_from_camera(rear),
                    np.stack([board.corners_m[int(tag)] for tag in tag_ids]), geometry.camera_model(rear))
                helper.detections[arm] = detection.TagObservations(
                    np.arange(1, len(times) - 1, 2), sample_times, sample_indices, tag_ids, pixels,
                    np.linalg.norm(pixels - np.roll(pixels, 1, axis=1), axis=2).min(axis=1),
                    np.ones(len(tag_ids), dtype=bool), usable,
                    np.zeros(len(sample_times), dtype=int), np.zeros(len(sample_times), dtype=int))
        mounts = {}
        for index, arm in enumerate(helper.inputs.episode.expected_arms):
            camera = helper.inputs.recordings[arm].camera
            camera.base_tag = dict(id=2 + index, size_mm=80., dictionary='DICT_4X4_100')
            camera_tag = gtsam.Pose3(gtsam.Rot3.RzRyRx(.2, -.1, .02), np.array([.06, .04, .45])).matrix()
            ext = np.linalg.inv(poster_vio_inputs.imu_from_camera(camera.measurements['front']))
            mounts[arm] = np.linalg.inv(ext) @ camera_tag
        helper.patch_detection.stop()

        def detect(video, cache, settings, **kwargs):
            if settings.lens != 'front':
                return helper.detect(video, cache, settings, **kwargs)
            arm = video.stem
            data = helper.detections[arm]
            camera = helper.inputs.recordings[arm].camera
            ext = np.linalg.inv(poster_vio_inputs.imu_from_camera(camera.measurements['front']))
            model = geometry.camera_model(camera.measurements['front'])
            rows = []
            for sample, video_time in enumerate(data.video_times_s):
                time = video_time + .023
                for target in mounts:
                    if target == arm:
                        if sample >= (self_frames or {}).get(arm, len(data.video_times_s)):
                            continue
                    elif ((arm, target) not in pairs or (outside_only and sample != 0)
                          or (cross_frames is not None and not 2 <= sample < 2 + cross_frames)):
                        continue
                    owner_time = time + helper.inputs.offsets_s[arm] - helper.inputs.offsets_s[target]
                    camera_tag = (ext @ np.linalg.inv(helper.poses(arm, np.array([time]))[0])
                                  @ helper.poses(target, np.array([owner_time]))[0] @ mounts[target])
                    corners = model.project(factors.transform_points(camera_tag, factors.base_tag_corners_m(.08)))
                    rows.append((sample, helper.inputs.recordings[target].camera.base_tag['id'], corners))
            count = len(rows)
            measured = replace(data, sample_indices=np.array([r[0] for r in rows], dtype=int),
                tag_ids=np.array([r[1] for r in rows], dtype=int),
                corners_half_px=np.array([r[2] for r in rows]).reshape(count, 4, 2),
                side_px=np.full(count, 80.), in_calibrated_crop=np.ones(count, bool),
                usable=np.ones(count, bool))
            cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache / 'observations.npz', **measured.__dict__)
        return helper, mounts, detect

    def test_production_preparation_freezes_working_lens_pixels_and_mounts(self):
        helper, mounts, detect = self.production_fixture(pairs=(('left', 'right'), ('right', 'left')))
        with patch.object(detection, 'cached', side_effect=detect), \
                patch.object(base_tags, 'expand_nodes', wraps=base_tags.expand_nodes) as expand, \
                patch.object(poster_vio, '_run_solver', wraps=poster_vio._run_solver) as solve:
            result = poster_vio.execute_task(vio_input(helper.inputs))
        expand.assert_called_once()
        self.assertEqual(result.coordinates.backend, 'poster_vio')
        _, request, arms, _ = solve.call_args.args
        for item in arms:
            np.testing.assert_allclose(item.T_imu_base_tag, mounts[item.arm], atol=1e-5)
            self.assertAlmostEqual(request.clock_offsets_s[item.arm], helper.inputs.offsets_s[item.arm] - .023)
            path = helper.inputs.directory / 'poster_vio' / item.arm / 'numerical_inputs.npz'
            with np.load(path, allow_pickle=False) as archive:
                self.assertTrue(archive['base_tag_present'])
                self.assertEqual(len(archive['base_tag_times_s']), len(archive['base_tag_ids']))
                self.assertEqual(set(archive['base_tag_target_arms']), set(request.arms) - {item.arm})
                self.assertEqual(archive['base_tag_corners_px'].shape[1:], (4, 2))
            self.assertTrue((path.parent / 'base_tag_observations.npz').is_file())

    def test_failed_mount_reports_which_arm_was_rejected(self):
        helper, _, detect = self.production_fixture(pairs=(('left', 'right'),))
        with (patch.object(detection, 'cached', side_effect=detect),
              patch.object(base_tags, 'estimate_cross_tag_extrinsic', side_effect=ValueError('invalid mount')),
              self.assertRaisesRegex(poster_vio.PosterVioQualityError, 'right base tag 安装拟合失败') as error):
            poster_vio.execute_task(vio_input(helper.inputs))

        self.assertIs(type(error.exception), poster_vio.PosterVioQualityError)
        report = json.loads((helper.inputs.directory / 'poster_vio/inputs_failure.json').read_text())
        self.assertEqual((report['stage'], report['arm'], report['reason']), ('base_tag_mount', 'right', 'invalid mount'))
        self.assertEqual(report['diagnostics']['left']['base_tag_mount_status'], 'no_cross_camera_observations')
        evidence = report['diagnostics']['right']['base_tag_mount_evidence']
        self.assertEqual(evidence['status'], 'rejected')
        self.assertEqual(evidence['prior_source'], 'cross_observation_seed')

    def test_single_hand_skips_base_detection_and_fitting_with_declared_tag(self):
        from unittest.mock import patch

        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
        helper, _, detect = self.production_fixture(single=True)
        with patch.object(detection, 'cached', side_effect=detect) as detector, \
                patch.object(base_tags, 'estimate_cross_tag_extrinsic') as fit:
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))
        self.assertTrue(all(call.args[2].lens != 'front' for call in detector.call_args_list))
        fit.assert_not_called()
        self.assertEqual(request.arms, ('left',))
        self.assertEqual(len(request.observations[0].base_tag_times_s), 0)
        self.assertIsNone(arms[0].T_imu_base_tag)
        self.assertFalse((helper.inputs.directory / 'poster_vio/left/base_tag_observations.npz').exists())
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(result.quality.status, 'solved')
        self.assertFalse(result.arm_evidence['left']['base_tag_extrinsics_optimized'])

    def test_self_only_sparse_observations_do_not_fit_or_reject_trajectories(self):
        from unittest.mock import patch

        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
        helper, _, detect = self.production_fixture(self_frames={'left': 1, 'right': 1})
        with patch.object(detection, 'cached', side_effect=detect), \
                patch.object(base_tags, 'estimate_cross_tag_extrinsic') as fit:
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))
        fit.assert_not_called()
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(result.quality.status, 'solved')
        for item in arms:
            self.assertIsNone(item.T_imu_base_tag)
            self.assertEqual(len(item.base_tag_indices), 0)
            evidence = result.arm_evidence[item.arm]
            self.assertFalse(evidence['base_tag_extrinsics_optimized'])
            self.assertEqual(evidence['base_tag']['observations'], [])
            self.assertTrue(request.base_tag_polygons[item.arm])

    def test_one_way_cross_sighting_only_fits_owner_mount(self):
        from unittest.mock import patch

        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
        helper, mounts, detect = self.production_fixture(pairs=(('left', 'right'),), self_frames={'left': 1})
        with patch.object(detection, 'cached', side_effect=detect), \
                patch.object(base_tags, 'estimate_cross_tag_extrinsic',
                             wraps=base_tags.estimate_cross_tag_extrinsic) as fit:
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))
        self.assertEqual(fit.call_count, 1)
        self.assertIsNone(arms[0].T_imu_base_tag)
        np.testing.assert_allclose(arms[1].T_imu_base_tag, mounts['right'], atol=1e-5)
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(result.quality.status, 'solved')
        self.assertFalse(result.arm_evidence['left']['base_tag_extrinsics_optimized'])
        self.assertTrue(result.arm_evidence['right']['base_tag_extrinsics_optimized'])
        self.assertGreater(result.arm_evidence['left']['base_tag']['cross']['count'], 0)
        self.assertLess(result.arm_evidence['left']['base_tag']['cross']['rms_px'], .01)

    def test_cross_sighting_outside_overlap_does_not_require_mount(self):
        from unittest.mock import patch

        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
        helper, _, detect = self.production_fixture(pairs=(('left', 'right'),), outside_only=True,
                                                   self_frames={'left': 1, 'right': 1})
        with patch.object(detection, 'cached', side_effect=detect), \
                patch.object(base_tags, 'estimate_cross_tag_extrinsic') as fit:
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))
        fit.assert_not_called()
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(result.quality.status, 'solved')
        cross = [r for r in result.arm_evidence['left']['base_tag']['observations'] if r['kind'] == 'cross']
        self.assertEqual([r['reason'] for r in cross], ['outside_common_time_span'])
        self.assertTrue(all(not e['base_tag_extrinsics_optimized'] for e in result.arm_evidence.values()))

    def test_required_owner_needs_calibration_or_poster_anchored_cross_observations(self):
        helper, _, detect = self.production_fixture(pairs=(('left', 'right'),), self_frames={'right': 1},
                                                    cross_frames=2)
        with patch.object(detection, 'cached', side_effect=detect), \
                self.assertRaisesRegex(poster_vio.PosterVioQualityError, 'right.*双端海报'):
            poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))

    def test_cross_seed_keeps_self_sightings_out_of_the_graph(self):
        helper, _, detect = self.production_fixture(pairs=(('left', 'right'),), self_frames={'right': 1})
        with patch.object(detection, 'cached', side_effect=detect):
            result = poster_vio.execute_task(vio_input(helper.inputs))
        base = result.trajectories['right'].evidence['poster_vio']['base_tag']
        self.assertEqual(base['corrections']['prior_source'], 'cross_observation_seed')
        self.assertNotIn('self', base)
        self.assertEqual(base['observations'], [])

    def test_cross_only_base_tag_initializes_mounts_and_bridges_single_arm_poster_gap(self):
        helper, mounts, detect = self.production_fixture(pairs=(('left', 'right'), ('right', 'left')),
            self_frames={'left': 0, 'right': 0}, poster_gap_arms=('left',))
        with patch.object(detection, 'cached', side_effect=detect), \
                patch.object(poster_vio, '_run_solver', wraps=poster_vio._run_solver) as solve:
            result = poster_vio.execute_task(vio_input(helper.inputs))
        self.assertEqual(result.coordinates.backend, 'poster_vio')
        directory = helper.inputs.directory / 'poster_vio'
        report = json.loads((directory / 'quality.json').read_text())
        frozen = json.loads((directory / 'inputs.json').read_text())
        _, _, arms, _ = solve.call_args.args
        for item in arms:
            self.assertEqual(item.base_tag_prior_source, 'cross_observation_seed')
            correction = np.linalg.inv(mounts[item.arm]) @ item.T_imu_base_tag
            self.assertLess(np.linalg.norm(correction[:3, 3]), .002)
            self.assertLess(Rotation.from_matrix(correction[:3, :3]).magnitude(), np.deg2rad(.5))
            evidence = report['arms'][item.arm]['base_tag']
            self.assertEqual(evidence['corrections']['prior_source'], 'cross_observation_seed')
            self.assertNotIn('self', evidence)
            fitted = frozen['diagnostics'][item.arm]['base_tag_mount_evidence']
            anchored = np.array(fitted['anchor_owner_imu_times_s']) + helper.inputs.offsets_s[item.arm]
            self.assertFalse(np.any((anchored > 1.75) & (anchored < 4.05)))
        track = result.trajectories['left']
        self.assertLess(track.evidence['maximum_position_support_gap_s'], 2.)
        support = np.array(track.evidence['poster_vio']['cross_base_tag_support_video_times_s'])
        self.assertTrue(np.any((support > 2.) & (support < 3.8)))
        self.assertFalse(track.tracked.any())
        self.assertFalse(track.front_tracked.any())
        times = helper.inputs.recordings['left'].video_times_s
        gap = (times > 1.5) & (times < 4.3)
        expected = result.coordinates.T_output_board @ np.linalg.inv(helper.board_pose) @ helper.poses('left', times + .023)
        np.testing.assert_allclose(track.T_reference_imu[gap], expected[gap], atol=.002)

    def test_cross_only_base_tag_cannot_bridge_gap_without_direct_support_on_either_arm(self):
        helper, _, detect = self.production_fixture(pairs=(('left', 'right'), ('right', 'left')),
            self_frames={'left': 0, 'right': 0}, poster_gap_arms=('left', 'right'))
        with patch.object(detection, 'cached', side_effect=detect), \
                self.assertRaisesRegex(poster_vio.PosterVioQualityError, '共同位置支持缺口过长'):
            poster_vio.execute_task(vio_input(helper.inputs))

    def test_elimination_ordering_interleaves_dual_arms_by_common_time(self):
        import gtsam
        from umi.reconstruction.backends.poster_vio.constraints.schema import VioKeySpace

        arm_left = SimpleNamespace(arm='left', times_s=np.array([0.0, 1.0, 2.0]))
        arm_right = SimpleNamespace(arm='right', times_s=np.array([10.5, 11.5, 12.5]))
        keys = {'left': VioKeySpace.arm_inertial(0), 'right': VioKeySpace.arm_inertial(1)}
        values = gtsam.Values()
        ordering = VioKeySpace.elimination_ordering(
            values, (arm_left, arm_right), keys, VioKeySpace.BOARD_KEY, {},
            clock_offsets={'left': 0.0, 'right': -10.0})
        pose_keys = [ordering.at(i) for i in range(ordering.size())
                     if chr(gtsam.Symbol(ordering.at(i)).chr()) == 'x']
        self.assertEqual(pose_keys, [
            keys['left'].pose(0), keys['right'].pose(0),
            keys['left'].pose(1), keys['right'].pose(1),
            keys['left'].pose(2), keys['right'].pose(2),
        ])

    def test_native_base_tag_factors_match_python_residuals_and_jacobians(self):
        native = factors.native_factors()
        self.assertIsNotNone(native)
        for name in ('CrossBaseTagFactor', 'CrossBaseTagDepthFactor'):
            self.assertTrue(hasattr(native, name), f'missing native factor {name}')

        class ReferenceCamera(Kb4Model):
            pass

        intrinsics = (504.2, 503.8, 721.5, 718.3, 0.012, -0.004, 0.0005, -0.0001)
        native_model = Kb4Model(*intrinsics)
        python_model = ReferenceCamera(*intrinsics)
        T_cam_imu = np.eye(4)
        T_cam_imu[:3, :3] = Rotation.from_euler('xyz', [0.15, -0.22, 0.31]).as_matrix()
        T_cam_imu[:3, 3] = np.array([0.02, -0.03, 0.04])
        observer_pose = gtsam.Pose3(
            gtsam.Rot3(Rotation.from_euler('xyz', [0.1, -0.2, 0.3]).as_matrix()),
            gtsam.Point3(0.12, -0.08, 0.45))
        owner_pose = gtsam.Pose3(
            gtsam.Rot3(Rotation.from_euler('xyz', [-0.25, 0.18, -0.4]).as_matrix()),
            gtsam.Point3(0.28, 0.05, 0.85))
        tag_pose = gtsam.Pose3(
            gtsam.Rot3(Rotation.from_euler('xyz', [0.08, -0.12, 0.05]).as_matrix()),
            gtsam.Point3(0.01, -0.04, 0.14))
        size_m = 0.013
        corners = factors.base_tag_corners_m(size_m)
        in_owner = factors.transform_points(tag_pose.matrix(), corners)
        _, cross_cam = factors.tag_camera_points(observer_pose.matrix(), owner_pose.matrix(), T_cam_imu, in_owner)
        cross_pixels = native_model.project(cross_cam) + np.array([[0.8, -0.5], [-0.4, 0.9], [0.2, 0.3], [-0.6, -0.7]])
        values = gtsam.Values()
        k_obs, k_own, k_tag = gtsam.symbol('x', 1), gtsam.symbol('x', 2), gtsam.symbol('t', 1)
        values.insert(k_obs, observer_pose)
        values.insert(k_own, owner_pose)
        values.insert(k_tag, tag_pose)
        scene_params = load_reconstruction().shared.poster
        params = dict(size_m=size_m, scene=scene_params, sigma_scale=3.5)

        def compare_graphs(add_fn, state):
            g_native, g_python = gtsam.NonlinearFactorGraph(), gtsam.NonlinearFactorGraph()
            add_fn(g_native, native_model, native)
            with patch.object(factors, 'native_factors', return_value=None):
                add_fn(g_python, python_model, None)
            self.assertAlmostEqual(g_native.error(state), g_python.error(state), places=10)
            a_n, b_n = g_native.linearize(state).jacobian()
            a_p, b_p = g_python.linearize(state).jacobian()
            np.testing.assert_allclose(a_n, a_p, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(b_n, b_p, atol=1e-10, rtol=1e-10)

        compare_graphs(lambda g, m, _: factors.add_cross_base_tag_factor(
            g, observer_key=k_obs, owner_key=k_own, tag_key=k_tag,
            T_cam_imu=T_cam_imu, model=m, pixels=cross_pixels, parameters=params), values)
        # Near-zero depth activates the depth barrier.
        shallow_values = gtsam.Values(values)
        shallow_tag = gtsam.Pose3(tag_pose.rotation(), gtsam.Point3(0.0, 0.0, -0.04))
        shallow_values.update(k_tag, shallow_tag)
        shallow_owner = gtsam.Pose3(owner_pose.rotation(), observer_pose.translation() + np.array([0.0, 0.0, 0.001]))
        shallow_values.update(k_own, shallow_owner)
        compare_graphs(lambda g, _m, _: factors.add_cross_base_tag_depth_barrier(
            g, observer_key=k_obs, owner_key=k_own, tag_key=k_tag, T_cam_imu=T_cam_imu, size_m=size_m), shallow_values)
        # Behind-camera reprojection returns exact zero residuals & Jacobians in both C++ and Python.
        compare_graphs(lambda g, m, _: factors.add_cross_base_tag_factor(
            g, observer_key=k_obs, owner_key=k_own, tag_key=k_tag,
            T_cam_imu=T_cam_imu, model=m, pixels=cross_pixels, parameters=params), shallow_values)
    def test_base_tag_observation_rows_uses_cross_maximum_dt_s(self):
        n = 40
        times = np.arange(n, dtype=float) * 0.05  # 20 Hz over 2.0 s
        self_corners = np.tile(np.array([[700., 700.], [740., 700.], [740., 740.], [700., 740.]]), (n, 1, 1))
        cross_corners = np.tile(np.array([[710., 710.], [750., 710.], [750., 750.], [710., 750.]]), (n, 1, 1))
        fake_det = SimpleNamespace(
            imu_times_s=lambda _off: np.concatenate([times, times]),
            tag_ids=np.array([2] * n + [3] * n, dtype=int),
            corners_px=np.concatenate([self_corners, cross_corners], axis=0),
            source_frame_indices=np.arange(n, dtype=int),
            sample_indices=np.concatenate([np.arange(n, dtype=int), np.arange(n, dtype=int)]),
            usable=np.ones(2 * n, dtype=bool),
        )
        rows = base_tags.observation_rows(
            fake_det, 0, np.array([0.0, 2.0]), {2: 'right', 3: 'left'},
            maximum_dt_s=0.1, cross_maximum_dt_s=0.25,
            minimum_cross_frames=5, observer_arm='right')
        cross_times = rows.times[np.array(rows.target_arms) == 'left']
        self.assertEqual(set(rows.target_arms), {'left'})
        self.assertTrue(all(len(polygons) == 2 for polygons in rows.frame_polygons.values()))
        self.assertGreaterEqual(len(cross_times), 5)
        self.assertGreaterEqual(float(np.min(np.diff(cross_times[:-1]))), 0.25 - 1e-9)

    def test_numerical_replay_ignores_self_only_mounts_and_bad_self_residuals(self):
        request, arms, seed, _ = self.prepared()
        observations = []
        for obs in request.observations:
            keep = np.array([target == obs.arm for target in obs.base_tag_target_arms])
            observations.append(replace(obs, base_tag_target_arms=tuple(np.array(obs.base_tag_target_arms)[keep]),
                base_tag_times_s=obs.base_tag_times_s[keep], base_tag_ids=obs.base_tag_ids[keep],
                base_tag_corners_px=obs.base_tag_corners_px[keep] + 400.))
        result = solve_joint_poster_imu(replace(request, observations=tuple(observations)).problem(), arms, seed)
        self.assertEqual(result.quality.status, 'solved')
        for evidence in result.arm_evidence.values():
            self.assertFalse(evidence['base_tag_extrinsics_optimized'])
            self.assertIsNone(evidence['base_tag']['corrections'])
            self.assertTrue(all(r['status'] == 'skipped' for r in evidence['base_tag']['observations']))

    def test_expand_nodes_snaps_submillisecond_cross_timestamps(self):
        request, arms, _, _ = self.prepared()
        left_times = arms[0].times_s
        near_time = float(left_times[6] + 1.5e-4)
        far_time = float(0.5 * (left_times[10] + left_times[11]))
        corners = request.observations[1].base_tag_corners_px[:2]
        obs_right = replace(
            request.observations[1],
            base_tag_target_arms=('left', 'left'),
            base_tag_times_s=np.array([
                base_tags.observation_times(request, 'left', 'right', near_time),
                base_tags.observation_times(request, 'left', 'right', far_time),
            ]),
            base_tag_ids=np.array([request.base_tag_specs['left']['id']] * 2),
            base_tag_corners_px=corners)
        obs_left = replace(
            request.observations[0],
            base_tag_target_arms=(), base_tag_times_s=np.empty(0, dtype=float),
            base_tag_ids=np.empty(0, dtype=int), base_tag_corners_px=np.empty((0, 4, 2), dtype=float))
        custom_request = replace(request, observations=(obs_left, obs_right))
        expanded = base_tags.expand_nodes(custom_request.problem(), arms)
        self.assertEqual(len(expanded[0].times_s), len(left_times) + 1)
        self.assertEqual(base_tags.matching_node(expanded[0].times_s, near_time), 6)

    def test_observation_rows_decimate_per_target_and_expand_exclusion_polygons(self):
        from umi.perception.poster.detection import TagObservations

        n = 30
        video_times = np.arange(n, dtype=float) / 30.0
        output_times = video_times + 0.023
        corners = np.array([[700., 700.], [740., 700.], [740., 740.], [700., 740.]]) + 240.0
        obs = TagObservations(
            source_frame_indices=np.arange(n, dtype=int),
            video_times_s=video_times,
            sample_indices=np.repeat(np.arange(n, dtype=int), 2),
            tag_ids=np.tile([2, 3], n),
            corners_half_px=np.repeat(corners[None], 2 * n, axis=0),
            side_px=np.full(2 * n, 40.0),
            in_calibrated_crop=np.ones(2 * n, bool),
            usable=np.ones(2 * n, bool),
            duplicate_ids=np.zeros(n, dtype=int),
            unknown_detections=np.zeros(n, dtype=int),
        )
        rows = base_tags.observation_rows(
            obs, 23_000_000, output_times, {2: 'left', 3: 'right'},
            maximum_dt_s=0.1, observer_arm='left')
        self.assertLess(len(rows.times), n)
        self.assertEqual(set(rows.target_arms), {'right'})
        self.assertEqual(len(rows.frame_polygons), n)
        raw_corners = obs.corners_px[0]
        expanded = rows.frame_polygons[0][0]
        self.assertGreater(np.linalg.norm(expanded[0] - raw_corners.mean(axis=0)),
                           np.linalg.norm(raw_corners[0] - raw_corners.mean(axis=0)) + 5.0)

    def test_cull_budget_excludes_skipped_observations_from_denominator(self):
        request, arms, _, _ = self.prepared()
        item = arms[0]
        obs = item.observation
        # Simulate 4 cross observations skipped outside common time span and 4 used observations with 1 outlier.
        keep_idx = np.flatnonzero(np.array([t == 'right' for t in obs.base_tag_target_arms]))[:8]
        sub_obs = replace(
            obs,
            base_tag_target_arms=tuple('right' for _ in keep_idx),
            base_tag_times_s=obs.base_tag_times_s[keep_idx],
            base_tag_ids=obs.base_tag_ids[keep_idx],
            base_tag_corners_px=obs.base_tag_corners_px[keep_idx],
        )
        sub_item = replace(item, observation=sub_obs)
        selected = observation_selection.initial_selection(sub_item)
        records = ([dict(status='skipped', observation=i, rms_px=None) for i in range(4)]
                   + [dict(status='used', observation=4, rms_px=100.)]
                   + [dict(status='used', observation=i, rms_px=0.1) for i in range(5, 8)])
        evidence = dict(tag_observation_rms_px=np.zeros(np.count_nonzero(selected['tags'])),
                        natural_residuals=[], base_tag=dict(observations=records))
        _, decision = observation_selection.propose_cull(sub_item, selected, evidence)
        # 1 out of 4 used observations exceeds maximum_fraction (0.15 -> max 0), whereas 1/8 would pass.
        self.assertEqual(decision['status'], 'rejected')
        self.assertEqual(decision['base_tag_budgets']['right']['original_observations'], 4)
        self.assertEqual(decision['base_tag_budgets']['right']['skipped_observations'], 4)

    def test_insufficient_mount_observations_write_inputs_failure_and_rejection_detail(self):
        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs

        helper, _, detect = self.production_fixture(pairs=(('left', 'right'),), self_frames={'right': 1},
                                                    cross_frames=2)
        with patch.object(detection, 'cached', side_effect=detect), \
                self.assertRaises(poster_vio.PosterVioQualityError):
            poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))
        report = json.loads((helper.inputs.directory / 'poster_vio/inputs_failure.json').read_text())
        self.assertEqual((report['stage'], report['arm']), ('base_tag_mount', 'right'))
        evidence = report['diagnostics']['right']['base_tag_mount_evidence']
        self.assertEqual(evidence['status'], 'rejected')
        self.assertEqual(evidence['anchored_cross_frames'], 2)

        fake_solved = SimpleNamespace(arm_evidence=dict(
            left=dict(
                refinement=dict(rounds=[dict(round=0, status='rejected', reasons=['right_base_tag_count_budget'], removed=[])]),
                base_tag=dict(
                    corrections=dict(status='rejected', rotation_deg=15.2, translation_m=0.08),
                    cross=dict(status='rejected', geometry_valid=False, rms_px=None),
                ),
            ),
        ))
        detail = poster_vio._quality_rejection_detail(fake_solved)
        self.assertIn('基座标签剔除拒绝', detail)
        self.assertIn('基座标签安装修正超限', detail)
        self.assertIn('非正深度或无效投影', detail)

    def test_calibrated_kit_extrinsic_bridges_gap_with_single_cross_frame_and_rejects_large_perturbation(self):
        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs

        # Right hand has a long poster occlusion gap, 0 self sightings, and ONLY 1 cross sighting
        # from left hand during the gap (0 dual-poster-anchored cross frames).
        helper, mounts, _ = self.production_fixture(
            pairs=(('left', 'right'),),
            self_frames={'left': 0, 'right': 0},
            cross_frames=1,
            poster_gap_arms=('right',),
        )
        right_camera = helper.inputs.recordings['right'].camera
        front_ext = np.linalg.inv(poster_vio_inputs.imu_from_camera(right_camera.measurements['front']))
        T_cam_base_tag = front_ext @ mounts['right']
        right_camera.base_tag = dict(right_camera.base_tag, T_camera_base_tag_matrix=T_cam_base_tag.tolist())

        # Synthesize a single cross observation right in the middle of right's poster occlusion gap.
        def detect_single_in_gap(video, cache, settings, **kwargs):
            if settings.lens != 'front':
                return helper.detect(video, cache, settings, **kwargs)
            arm = video.stem
            data = helper.detections[arm]
            rows = []
            if arm == 'left':
                camera = helper.inputs.recordings['left'].camera
                ext = np.linalg.inv(poster_vio_inputs.imu_from_camera(camera.measurements['front']))
                model = geometry.camera_model(camera.measurements['front'])
                # Pick one timestamp inside right's occlusion gap (common_time ~ 2.9s).
                gap_samples = [
                    s for s, vt in enumerate(data.video_times_s)
                    if 2.5 <= (vt + 0.023 + helper.inputs.offsets_s['left']) <= 3.3
                ]
                sample = gap_samples[len(gap_samples) // 2]
                time = data.video_times_s[sample] + 0.023
                owner_time = time + helper.inputs.offsets_s['left'] - helper.inputs.offsets_s['right']
                camera_tag = (
                    ext @ np.linalg.inv(helper.poses('left', np.array([time]))[0])
                    @ helper.poses('right', np.array([owner_time]))[0] @ mounts['right']
                )
                corners = model.project(factors.transform_points(camera_tag, factors.base_tag_corners_m(.08)))
                rows.append((sample, right_camera.base_tag['id'], corners))
            count = len(rows)
            measured = replace(
                data,
                sample_indices=np.array([r[0] for r in rows], dtype=int),
                tag_ids=np.array([r[1] for r in rows], dtype=int),
                corners_half_px=np.array([r[2] for r in rows], dtype=float).reshape(count, 4, 2),
                side_px=np.full(count, 80.),
                in_calibrated_crop=np.ones(count, bool),
                usable=np.ones(count, bool),
            )
            cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache / 'observations.npz', **measured.__dict__)

        with patch.object(detection, 'cached', side_effect=detect_single_in_gap):
            request, arms, board_seed = poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))
        right_item = next(item for item in arms if item.arm == 'right')
        self.assertEqual(right_item.base_tag_prior_source, 'kit_calibrated_extrinsic')
        frozen = json.loads((helper.inputs.directory / 'poster_vio/inputs.json').read_text())
        self.assertEqual(frozen['diagnostics']['right']['base_tag_mount_evidence']['status'], 'calibrated')
        self.assertTrue(frozen['diagnostics']['right']['base_tag_mount_evidence']['independent_mount_measurement'])

        solved = poster_vio.solve_joint_poster_imu(request.problem(), arms, board_seed)
        self.assertEqual(solved.quality.status, 'solved')
        self.assertEqual(solved.arm_evidence['right']['refinement']['rounds'][0]['stage'], 'full')
        corr = solved.arm_evidence['right']['base_tag']['corrections']
        self.assertEqual(corr['prior_source'], 'kit_calibrated_extrinsic')
        self.assertTrue(corr['independent_mount_measurement'])
        self.assertEqual(corr['status'], 'within_limits')

        # Perturb the calibrated extrinsic by 8 deg (> calibrated_maximum_rotation_correction_deg=5 deg)
        # with loose enough prior sigma or strong cross evidence to verify the 5 deg gate triggers rejection.
        perturbed = T_cam_base_tag.copy()
        perturbed[:3, :3] = perturbed[:3, :3] @ Rotation.from_euler('z', 8.0, degrees=True).as_matrix()
        right_perturbed = replace(
            right_item,
            T_imu_base_tag=np.linalg.inv(front_ext) @ perturbed,
            parameters=right_item.parameters.with_overrides({
                'backends.poster_vio.base_tag.calibrated_prior_rotation_sigma_rad': 0.5,
                'backends.poster_vio.base_tag.calibrated_prior_translation_sigma_m': 0.05,
                'backends.poster_vio.base_tag.calibrated_maximum_rotation_correction_deg': 5.0,
            }),
        )
        perturbed_arms = tuple(right_perturbed if item.arm == 'right' else item for item in arms)
        rejected_result = poster_vio.solve_joint_poster_imu(request.problem(), perturbed_arms, board_seed)
        self.assertEqual(rejected_result.quality.status, 'rejected')
        self.assertEqual(rejected_result.arm_evidence['right']['base_tag']['corrections']['status'], 'rejected')


class BaseTagDetectionTests(unittest.TestCase):
    def test_front_detector_reads_working_half_and_never_reads_environment_half(self):
        import cv2

        from umi.perception.poster.detection import DetectionSettings, PosterDetection
        image = np.full((1920, 3840), 255, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        image[700:900, 700:900] = cv2.aruco.generateImageMarker(dictionary, 2, 200)
        image[700:900, 1920 + 700:1920 + 900] = cv2.aruco.generateImageMarker(dictionary, 3, 200)
        frame = SimpleNamespace(pts=1, time_base=.01, to_ndarray=lambda **kwargs: image)
        for lens, expected in (('front', 3), ('rear', 2)):
            detector = PosterDetection(DetectionSettings(border_bits=1, frame_step=1,
                                                         ids=(2, 3), lens=lens))
            detector.consume(0, frame)
            detected = detector.finish()
            np.testing.assert_array_equal(detected.tag_ids, [expected])

    def test_base_tag_detection_disables_roi_double_scan_and_propagates_frame_step(self):
        from umi.perception.poster.detection import DetectionSettings, PosterDetection
        from umi.reconstruction.backends.poster_vio import assets as vio_assets_mod

        consumer = PosterDetection(DetectionSettings(border_bits=1, frame_step=1, full_frame_every=1, ids=(2,), lens='front'))
        polygon = np.array([[700., 700.], [800., 700.], [800., 800.], [700., 800.]])
        with patch.object(consumer.detector, 'detect', return_value=([(2, polygon)], 0, 0)) as detect:
            for index in range(3):
                frame = SimpleNamespace(pts=index + 1, time_base=0.01,
                                        to_ndarray=lambda **kwargs: np.zeros((1920, 3840), np.uint8))
                consumer.consume(index, frame)
        self.assertEqual(detect.call_count, 3)
        self.assertTrue(all(call.kwargs['roi'] is None for call in detect.call_args_list))

        fake_inputs = SimpleNamespace(
            videos={'left': Path('/tmp/left.insv'), 'right': Path('/tmp/right.insv')},
            base_tag_cache=Path('/tmp/base_tag_cache'),
            frame_step=4,
            parameters=SimpleNamespace(shared=SimpleNamespace(poster=SimpleNamespace(
                detection=PosterDetectionParameters(12., 3, 860., 11.)))),
            console=SimpleNamespace(write=lambda *a, **k: None),
            cache_audit=None,
            name='take_001',
        )
        board = SimpleNamespace(ids=(12, 13))
        specs = {'left': dict(id=2, size_m=0.05), 'right': dict(id=3, size_m=0.05)}
        with patch.object(detection, 'cached') as cached:
            vio_assets_mod.detect_base_tags(fake_inputs, ('left', 'right'), board, specs)
        self.assertEqual(cached.call_count, 2)
        for call in cached.call_args_list:
            settings = call.args[2]
            self.assertEqual(settings.frame_step, 4)
            self.assertEqual(settings.full_frame_every, 1)
            self.assertEqual(settings.max_radius_half_px, 860.)
            self.assertEqual(settings.minimum_decision_margin, 11.)
            self.assertEqual(call.kwargs['stage'], 'base_tags')


class PosterVioNumericalParityTests(unittest.TestCase):
    def test_information_transports_camera_motion_without_scaling_lever(self):
        from umi.reconstruction.estimation.map_information import camera_covariance, map_factor_covariance

        R = Rotation.from_euler('zy', [35, -11], degrees=True).as_matrix()
        C = Rotation.from_euler('x', 73, degrees=True).as_matrix()
        lever = np.array([.012, -.02, .03])
        H = np.diag([2., 3., 4., 5., 6., 7.])
        base = camera_covariance(' '.join(str(v) for v in H[np.triu_indices(6)]))
        self.assertIsNone(camera_covariance(''))
        self.assertIsNone(camera_covariance(' '.join(['0'] * 21)))
        scale = .37

        def coordinates(dx):
            turn = Rotation.from_rotvec(dx[:3])
            local_angle = Rotation.from_matrix(C.T @ turn.as_matrix() @ C).as_rotvec()
            return np.r_[local_angle, R @ (dx[3:] + (turn.apply(lever) - lever) / scale)]

        jac = np.column_stack([(coordinates(v) - coordinates(-v)) / 2e-6 for v in 1e-6 * np.eye(6)])
        np.testing.assert_allclose(map_factor_covariance(base, R, C, lever, scale), jac @ base @ jac.T, atol=1e-10)

    def test_vectorized_kb4_inertial_validation_and_position_support_parity(self):
        from umi.core.geometry import validate_transforms
        from umi.perception.poster.geometry import residual_and_jacobians
        from umi.perception.poster.quality import corner_sigma_px, position_support_metrics
        from umi.reconstruction.estimation.inertial import integrate_gyro_rotation, preintegrate_samples

        # 1. KB4 project / unproject round-trip including center & empty input.
        model = Kb4Model(460., 462., 719., 721., -0.02, 0.005, -0.001, 0.0002)
        self.assertEqual(model.project(np.empty((0, 3))).shape, (0, 2))
        self.assertEqual(model.unproject(np.empty((0, 2))).shape, (0, 3))
        sample_uv = np.array([[719., 721.], [400., 500.], [1200., 1150.], [80., 1360.]])
        rays = model.unproject(sample_uv)
        np.testing.assert_allclose(model.project(rays), sample_uv, atol=1e-11)

        # 2. Vectorized SE(3) batch validation accepts valid poses and rejects invalid ones.
        rot = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
        good = np.tile(np.eye(4), (3, 1, 1))
        good[1, :3, :3], good[1, :3, 3] = rot, [0.1, -0.2, 0.3]
        validate_transforms(good)
        for bad in (
            np.where(np.arange(16).reshape(4, 4) == 15, 2., good[0])[None],
            np.array([np.diag([1., 1., -1., 1.])]),
            np.array([np.diag([2., 1., 1., 1.])]),
        ):
            with self.assertRaises(ValueError):
                validate_transforms(bad)

        # 3. Vectorized Rodrigues gyro/IMU preintegration matches scipy per-sample loop.
        rng = np.random.default_rng(11)
        t_imu = np.linspace(0., 0.25, 251)
        gyro = rng.normal(0., 0.8, (len(t_imu), 3))
        acc = rng.normal([0., 0., 9.81], 0.5, (len(t_imu), 3))
        bg, ba = np.array([0.01, -0.02, 0.005]), np.array([0.05, -0.04, 0.03])
        R_fast = integrate_gyro_rotation(t_imu, gyro, bg, 0.0123, 0.2178)
        dR, dV, dP, Jv, Jp, dt_tot = preintegrate_samples(t_imu, gyro, acc, 0.0123, 0.2178, bg, ba)
        # Reference scalar scipy loop
        ref_R, ref_V, ref_P = np.eye(3), np.zeros(3), np.zeros(3)
        ref_Jv, ref_Jp = np.zeros((3, 3)), np.zeros((3, 3))
        prev = 0.0123
        for k in range(max(int(np.searchsorted(t_imu, 0.0123)) - 1, 0), min(int(np.searchsorted(t_imu, 0.2178)) + 1, len(t_imu))):
            nxt = min(t_imu[k + 1], 0.2178) if k + 1 < len(t_imu) else 0.2178
            dt = nxt - max(prev, t_imu[k])
            if dt <= 0:
                continue
            sa = acc[k] - ba
            ref_P = ref_P + ref_V * dt + 0.5 * ref_R @ sa * dt * dt
            ref_Jp = ref_Jp + ref_Jv * dt - 0.5 * ref_R * dt * dt
            ref_V = ref_V + ref_R @ sa * dt
            ref_Jv = ref_Jv - ref_R * dt
            ref_R = ref_R @ Rotation.from_rotvec((gyro[k] - bg) * dt).as_matrix()
            prev = nxt
            if nxt >= 0.2178:
                break
        np.testing.assert_allclose(R_fast, ref_R, atol=1e-13)
        np.testing.assert_allclose(dR, ref_R, atol=1e-13)
        np.testing.assert_allclose(dV, ref_V, atol=1e-13)
        np.testing.assert_allclose(dP, ref_P, atol=1e-13)
        np.testing.assert_allclose(Jv, ref_Jv, atol=1e-13)
        np.testing.assert_allclose(Jp, ref_Jp, atol=1e-13)
        self.assertAlmostEqual(dt_tot, 0.2178 - 0.0123)

        # 4. Vectorized position_support_metrics matches per-sighting reference.
        params = SharedPosterParameters(
            PosterDetectionParameters(12., 3, 880., 8.),
            PosterCornerParameters(1., 10., 1.345),
            PosterAcceptanceParameters(5., 0.05, 5., 1.0),
            PosterCullingParameters(0.15, 0.7),
            PosterRearRotationRefinementParameters(False, 0.1, 2.0),
        )
        board = np.eye(4)
        cam_from_imu = np.eye(4)
        cam_from_imu[:3, :3] = Rotation.from_euler('y', 2., degrees=True).as_matrix()
        cam_from_imu[:3, 3] = [.02, 0., .01]
        body = np.eye(4)
        body[:3, 3] = [0., 0., -1.2]
        points = np.array([
            [[-0.2, -0.2, 0.], [0.0, -0.2, 0.], [0.0, 0.0, 0.], [-0.2, 0.0, 0.]],
            [[0.1, 0.1, 0.], [0.3, 0.1, 0.], [0.3, 0.3, 0.], [0.1, 0.3, 0.]],
            [[-0.3, 0.2, 0.], [-0.1, 0.2, 0.], [-0.1, 0.4, 0.], [-0.3, 0.4, 0.]],
        ])
        bodies = np.tile(body, (3, 1, 1))
        pixels, _ = project_observations(board, bodies @ np.linalg.inv(cam_from_imu), points, model)
        pixels[2] += 4.5  # trigger Huber downweight
        times = np.array([1.0, 1.0, 1.0])
        got = position_support_metrics(bodies, board, cam_from_imu, points, pixels, model, times, params)['frames'][0]
        projected = project_observations(board, bodies @ np.linalg.inv(cam_from_imu), points, model)
        reused = position_support_metrics(
            bodies, board, cam_from_imu, points, pixels, model, times, params, projected=projected)['frames'][0]
        for key in ('position_std_m', 'rotation_std_deg', 'rms_px'):
            self.assertAlmostEqual(got[key], reused[key], places=12)
        self.assertEqual(got['position_supported'], reused['position_supported'])
        jacs, ress, errs = [], [], []
        for i in range(3):
            res, jac, _ = residual_and_jacobians(bodies[i], board, cam_from_imu, points[i], pixels[i], model)
            sig = np.repeat(corner_sigma_px(pixels[i], model, params), 2)
            wh = res / sig
            w = min(1., params.corners.huber / max(np.linalg.norm(wh), 1e-12))
            jacs.append(jac / sig[:, None] * np.sqrt(w))
            ress.append(wh * np.sqrt(w))
            errs.extend(np.linalg.norm(res.reshape(-1, 2), axis=1))
        J = np.concatenate(jacs)
        _, sv, vt = np.linalg.svd(J, full_matrices=False)
        infl = max(1., float(np.sum(np.concatenate(ress) ** 2)) / max(1, len(J) - 6))
        cov = (vt.T / sv ** 2) @ vt * infl
        self.assertAlmostEqual(got['position_std_m'], float(np.sqrt(max(0., np.linalg.eigvalsh(cov[3:, 3:])[-1]))), places=12)
        self.assertAlmostEqual(got['rotation_std_deg'], float(np.degrees(np.sqrt(max(0., np.linalg.eigvalsh(cov[:3, :3])[-1])))), places=12)
        self.assertAlmostEqual(got['rms_px'], float(np.sqrt(np.mean(np.square(errs)))), places=12)

    def test_natural_evidence_parity_and_inertial_cache(self):
        from umi.reconstruction.backends.poster_vio.constraints.graph import (
            _build_arm_inertial, _point_key, graph_indices, graph_input,
        )
        from umi.reconstruction.backends.poster_vio.models import NaturalCamera, natural_camera, track_key
        from umi.reconstruction.backends.poster_vio.observations.quality import (
            _natural_pixel_error, evaluate_natural_training, natural_support_nodes,
        )
        from umi.reconstruction.backends.poster_vio.solve import _solve_once
        from umi.reconstruction.estimation.inertial import InertialGraphKeys

        # Vectorized evaluate_natural_training matches per-observation _natural_pixel_error reference.
        model = Kb4Model(460., 460., 720., 720., -0.02, 0.005, 0., 0.)
        cam_front = NaturalCamera(np.eye(4), model)
        cam_rear = NaturalCamera(np.diag([-1., 1., -1., 1.]), model)
        body_poses = np.repeat(np.eye(4)[None, ...], 5, axis=0)
        body_poses[:, 0, 3] = np.linspace(0., 0.4, 5)
        p_front = np.array([0.2, 0.1, 2.0])
        p_rear = np.array([0.2, -0.1, -2.0])
        p_bad = np.array([0.2, 0.0, -2.0])  # behind front camera!
        tracks = (
            dict(camera='front', track_id=0, node_indices=np.array([0, 1, 2]),
                 pixels=model.project(np.tile(p_front, (3, 1)) - body_poses[:3, :3, 3])),
            dict(camera='rear', track_id=1, node_indices=np.array([1, 2, 3]),
                 pixels=model.project(np.stack([cam_rear.T_cam_imu[:3, :3] @ (p_rear - body_poses[i, :3, 3])
                                                for i in (1, 2, 3)]))),
            dict(camera='front', track_id=2, node_indices=np.array([2, 3, 4]),
                 pixels=np.tile([720., 720.], (3, 1))),  # invalid depth in front cam
        )
        # Inject one large residual (> threshold) on front track 0 node 1
        tracks[0]['pixels'][1] += 12.0
        values = gtsam.Values()
        values.insert(_point_key(0, 'front', 0), p_front)
        values.insert(_point_key(0, 'rear', 1), p_rear)
        values.insert(_point_key(0, 'front', 2), p_bad)
        mock_item = SimpleNamespace(
            arm='left', times_s=np.arange(5, dtype=float) * 0.1,
            natural_tracks=tracks,
            natural_cameras={'front': cam_front, 'rear': cam_rear},
            parameters=SimpleNamespace(shared=SimpleNamespace(poster=SimpleNamespace(
                acceptance=SimpleNamespace(maximum_reprojection_rms_px=5.0)))),
        )
        got_ev = evaluate_natural_training(mock_item, body_poses, lambda camera, track_id: values.atPoint3(_point_key(0, camera, track_id)))
        # Scalar reference check
        ref_residuals = []
        ref_errors_by_cam = {'front': [], 'rear': []}
        ref_nodes_by_cam = {'front': [], 'rear': []}
        for tr in tracks:
            cname = tr['camera']
            cam = natural_camera(mock_item, cname)
            pt = np.asarray(values.atPoint3(_point_key(0, cname, tr['track_id'])))
            t_errs, t_inv = [], []
            for nd, px in zip(tr['node_indices'], tr['pixels']):
                err, inv = _natural_pixel_error(body_poses[int(nd)], pt, cam, px)
                t_errs.append(err)
                t_inv.append(inv)
                ref_errors_by_cam[cname].append(err)
                if err <= 5.0:
                    ref_nodes_by_cam[cname].append(int(nd))
            ref_residuals.append(dict(key=list(track_key(tr)), errors_px=t_errs, invalid_projections=t_inv))
        self.assertEqual([r['key'] for r in got_ev.residuals], [r['key'] for r in ref_residuals])
        for g_r, r_r in zip(got_ev.residuals, ref_residuals):
            np.testing.assert_allclose(g_r['errors_px'], r_r['errors_px'], atol=1e-12)
            self.assertEqual(g_r['invalid_projections'], r_r['invalid_projections'])
        self.assertEqual(got_ev.by_camera['front']['invalid_depth_observations'], 3)
        self.assertEqual(got_ev.by_camera['rear']['invalid_depth_observations'], 0)
        self.assertTrue(got_ev.rejected)
        np.testing.assert_array_equal(got_ev.supported_nodes, natural_support_nodes(ref_nodes_by_cam['rear']))

        # 3. Cached inertial subgraph produces identical _solve_once result and leaves cached Values untouched.
        from umi.reconstruction.backends.poster_vio.models import PosterVioObservation, PosterVioProblem
        from umi.reconstruction.backends.poster_vio.constraints.graph import _board_pose_prior

        vio_params = load_reconstruction()
        fusion = vio_params.fusion
        times_s = np.arange(6, dtype=float) * 0.1
        imu_t = np.linspace(-0.01, 0.55, 120)
        imu_data = np.zeros((len(imu_t), 7))
        imu_data[:, 0] = imu_t
        imu_data[:, 6] = fusion.gravity_m_s2
        seed = np.repeat(np.eye(4)[None, ...], 6, axis=0)
        seed[:, 2, 3] = -1.2
        tag_pts = np.array([
            [[-0.2, -0.2, 0.], [0.0, -0.2, 0.], [0.0, 0.0, 0.], [-0.2, 0.0, 0.]],
            [[0.1, 0.1, 0.], [0.3, 0.1, 0.], [0.3, 0.3, 0.], [0.1, 0.3, 0.]],
        ])
        b_pts = np.concatenate([tag_pts] * 4, axis=0)
        t_idx = np.repeat([0, 2, 4, 5], 2)
        b_pix = model.project((b_pts.reshape(-1, 3) - seed[t_idx, :3, 3][:, None, :].repeat(4, axis=1).reshape(-1, 3))).reshape(-1, 4, 2)
        obs = PosterVioObservation('left', times_s[t_idx], np.zeros(len(t_idx), dtype=int), b_pix)
        arm_in = ArmSolveInput(
            observation=obs, times_s=times_s, imu=imu_data, seed_poses=seed, T_cam_imu=np.eye(4),
            camera_model=model, board_points_m=b_pts, tag_indices=t_idx,
            fusion_parameters=fusion, parameters=vio_params,
            gravity_m_s2=np.array([0., 0., -fusion.gravity_m_s2]),
            initial_acc_bias=np.zeros(3), seed_velocities=np.zeros((6, 3)), initial_gyro_bias=np.zeros(3),
        )
        prob = PosterVioProblem(('left',), (obs,))
        gnodes = {'left': graph_indices(arm_in)}
        bprior = _board_pose_prior(np.eye(4), arm_in.gravity_m_s2, False)
        cache = {'left': _build_arm_inertial(graph_input(arm_in, gnodes['left']), InertialGraphKeys(0))}
        before_pose0 = cache['left'][1].atPose3(InertialGraphKeys(0).pose(0)).matrix().copy()
        res_uncached, _, _, _ = _solve_once(prob, (arm_in,), np.eye(4), board_prior=bprior, graph_nodes=gnodes)
        res_cached, _, _, _ = _solve_once(prob, (arm_in,), np.eye(4), board_prior=bprior, graph_nodes=gnodes,
                                          inertial_cache=cache)
        after_pose0 = cache['left'][1].atPose3(InertialGraphKeys(0).pose(0)).matrix().copy()
        np.testing.assert_allclose(before_pose0, after_pose0, atol=0.)
        np.testing.assert_allclose(res_uncached.trajectories['left'], res_cached.trajectories['left'], atol=1e-12)

    def test_runtime_cancellation_aborts_subprocess(self):
        import sys
        import threading
        import time
        from umi.infra import execution as runtime


        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            event = threading.Event()
            timer = threading.Timer(0.2, event.set)
            timer.start()
            started = time.monotonic()
            try:
                with runtime.cancellation_scope(event):
                    with self.assertRaises(runtime.OperationCancelled):
                        runtime.run_stage_command(
                            [sys.executable, '-c', 'import time; time.sleep(30)'],
                            root / 'sleep.log', stage='睡眠取消测试', environment={},
                        )
            finally:
                timer.cancel()
            self.assertLess(time.monotonic() - started, 2.0)

    def test_inprocess_slam_localization_capabilities_validation_and_fallback(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from umi.perception.orb import install
        from umi.perception.orb import slam
        from umi.infra.execution import ProcessingError
        from umi.perception.video.lens import LensVideo


        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orb_dir = root / 'orb'
            exe = install.orb_executable(orb_dir)
            exe.parent.mkdir(parents=True)

            # 1. orb_capabilities: missing binary -> {}
            self.assertEqual(install.orb_capabilities(orb_dir), {})

            exe.write_text('#!/bin/sh\n')
            install._CAPABILITIES_CACHE.clear()
            capabilities = dict(schema_version=1, inprocess_localization=True,
                                kb4_geometry='forward_v1', maximum_ray_angle_degrees=85)
            engine_env = {'ORB3_DIR': str(orb_dir)}
            cap_json = json.dumps(capabilities)
            with patch.object(install.subprocess, 'run',
                              return_value=SimpleNamespace(stdout=cap_json)) as run_mock:
                self.assertEqual(install.orb_capabilities(orb_dir).get('inprocess_localization'), True)
                self.assertEqual(install.orb_capabilities(orb_dir).get('inprocess_localization'), True)
                self.assertEqual(run_mock.call_count, 1)
                self.assertEqual(install.require_forward_kb4(engine_env), capabilities)
                self.assertEqual(run_mock.call_count, 2)

            # Non-matching context or bad JSON -> False / {}
            exe.write_text('#!/bin/sh\necho changed\n')
            with patch.object(install.subprocess, 'run', return_value=SimpleNamespace(stdout='not-json')):
                self.assertEqual(install.orb_capabilities(orb_dir), {})
                with self.assertRaisesRegex(ValueError, '前向 KB4'):
                    install.require_forward_kb4(engine_env)
            missing = slam.OrbContext(slam.OrbEngine(root / 'missing', root / 'vocab'), {},
                                      SimpleNamespace(), 0)
            self.assertFalse(slam.supports_inprocess_localization(missing))

            # Set up synthetic context with inprocess_localization=True
            vocab = root / 'ORBvoc.txt'
            vocab.write_text('v')
            video_path = root / 'front.mp4'
            video_path.write_bytes(b'video')
            settings_yaml = root / 'front.yaml'
            settings_yaml.write_text('cam')
            mask_png = root / 'mask.png'
            mask_png.write_bytes(b'mask')

            ctx = slam.OrbContext(slam.OrbEngine(orb_dir, vocab), {},
                                  SimpleNamespace(initial_tag=SimpleNamespace(dictionary=0, id=13, size_m=0.16)), 4)
            video = LensVideo('front', video_path, settings_yaml, mask_png)

            def _write_csv(path: Path, with_info: bool):
                path.parent.mkdir(parents=True, exist_ok=True)
                header = 'frame_idx,t,state,ok,tx,ty,tz,qx,qy,qz,qw' + (',camera_information' if with_info else '')
                info = ',1 0 0 0 0 0 1 0 0 0 0 1 0 0 0 1 0 0 1 0 1' if with_info else ''
                rows = [header] + [f'{i},{i * 0.1:.3f},2,1,0,0,0,0,0,0,1{info}' for i in range(4)]
                path.write_text('\n'.join(rows) + '\n')

            commands = []

            def fake_run_stage_command(command, log, *, stage, environment, cwd=None, stderr=None, check=True):
                log.parent.mkdir(parents=True, exist_ok=True)
                commands.append(list(command))
                if './x3_mono_slam' in command:
                    out_csv = Path(command[command.index('--output_frames_csv') + 1])
                    save_map = Path(command[command.index('--save_map') + 1])
                    inproc = Path(command[command.index('--localize_after_mapping_dir') + 1])
                    save_map.write_bytes(b'atlas')
                    _write_csv(out_csv, with_info=False)
                    _write_csv(inproc / 'loc_m0/frames.csv', with_info=True)
                    log.write_text(
                        'atlas_map index 0 id 0 keyframes 12 mappoints 100\n'
                        'TRACKED 4 / 4\nLOCALIZED_MAP 0 TRACKED 4 / 4\n',
                        encoding='utf-8',
                    )
                    if stderr is not None:
                        stderr.write_text('', encoding='utf-8')
                    return 0
                raise AssertionError(f'unexpected command: {command}')

            with patch.object(slam, 'supports_inprocess_localization', return_value=True), patch.object(
                    slam.execution, 'run_stage_command', side_effect=fake_run_stage_command):
                out_dir = root / 'single_pass'
                (out_dir / 'logs').mkdir(parents=True)
                atlases, locs = slam.build_and_localize_maps((video,), ctx, out_dir, front_information_stride=5)
                self.assertEqual(len(atlases), 1)
                self.assertEqual(len(locs), 1)
                slam_cmds = [c for c in commands if './x3_mono_slam' in c]
                self.assertEqual(len(slam_cmds), 1)
                self.assertIn('--localize_after_mapping_dir', slam_cmds[0])
                self.assertIn('--front_information_stride', slam_cmds[0])
                tracking = json.loads((out_dir / 'logs/tracking.json').read_text())
                self.assertEqual(tracking['front/loc_m0']['tracked'], 4)
                self.assertTrue(tracking['front/loc_m0']['inprocess'])

            # Missing LOCALIZED_MAP summary must fail validation
            def fake_missing_loc(command, log, *, stage, environment, cwd=None, stderr=None, check=True):
                log.parent.mkdir(parents=True, exist_ok=True)
                out_csv = Path(command[command.index('--output_frames_csv') + 1])
                save_map = Path(command[command.index('--save_map') + 1])
                save_map.write_bytes(b'atlas')
                _write_csv(out_csv, with_info=False)
                log.write_text('atlas_map index 0 id 0 keyframes 12 mappoints 100\nTRACKED 4 / 4\n', encoding='utf-8')
                if stderr is not None:
                    stderr.write_text('', encoding='utf-8')
                return 0

            with patch.object(slam, 'supports_inprocess_localization', return_value=True), patch.object(
                    slam.execution, 'run_stage_command', side_effect=fake_missing_loc):
                bad_dir = root / 'missing_loc'
                (bad_dir / 'logs').mkdir(parents=True)
                with self.assertRaises(ProcessingError):
                    slam.build_and_localize_maps((video,), ctx, bad_dir, front_information_stride=5)

            # Fallback to 2-pass when mask differs (stride=0 with mask) or capability is False
            with patch.object(slam, 'supports_inprocess_localization', return_value=True), patch.object(
                    slam, 'build_maps', return_value=('a',)) as build_m, patch.object(
                    slam, 'relocalize_all_maps', return_value=('l',)) as reloc_m:
                slam.build_and_localize_maps((video,), ctx, root / 'fb_mask', front_information_stride=0)
                build_m.assert_called_once()
                reloc_m.assert_called_once()

            with patch.object(slam, 'supports_inprocess_localization', return_value=False), patch.object(
                    slam, 'build_maps', return_value=('a',)) as build_m, patch.object(
                    slam, 'relocalize_all_maps', return_value=('l',)) as reloc_m:
                slam.build_and_localize_maps((video,), ctx, root / 'fb_cap', front_information_stride=5)
                build_m.assert_called_once()
                reloc_m.assert_called_once()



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


class BaseTagFullStackPolishTests(unittest.TestCase):
    def _kb4(self, cx=960.0, cy=960.0):
        return Kb4Model(fx=540.0, fy=540.0, cx=cx, cy=cy, k1=0.02, k2=-0.005, k3=0.0, k4=0.0)

    def test_base_tag_observation_rows_aligns_calibrated_principal_disc_and_keeps_exclusion_polygons(self):
        from umi.perception.poster.detection import TagObservations

        # Model optical center shifted to cx=900, cy=960 (max_radius_px = 680).
        model = self._kb4(cx=900.0, cy=960.0)
        size_m = 0.022
        local = factors.base_tag_corners_m(size_m)
        # Tag A on left (theta ~ 68 deg): r_from_900 ~ 655 <= 680, while r_from_960 ~ 715 > 680.
        T_cam_a = np.eye(4)
        T_cam_a[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T_cam_a[:3, 3] = [-0.30, 0.0, 0.12]
        px_a = model.project(factors.transform_points(T_cam_a, local))
        # Tag B on right (theta ~ 74 deg): r_from_900 ~ 705 > 680, while r_from_960 ~ 645 <= 680.
        T_cam_b = np.eye(4)
        T_cam_b[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T_cam_b[:3, 3] = [0.42, 0.0, 0.12]
        px_b = model.project(factors.transform_points(T_cam_b, local))

        obs = TagObservations(
            source_frame_indices=np.array([0, 1], dtype=int),
            video_times_s=np.array([0.10, 0.20], dtype=float),
            sample_indices=np.array([0, 1], dtype=int),
            tag_ids=np.array([3, 3], dtype=int),
            corners_half_px=np.stack([px_a, px_b], axis=0),
            side_px=np.array([20.0, 20.0], dtype=float),
            # Pretend detector cache used (960, 960): A marked False, B marked True!
            in_calibrated_crop=np.array([False, True], dtype=bool),
            usable=np.array([False, True], dtype=bool),
            duplicate_ids=np.zeros(2, dtype=int),
            unknown_detections=np.zeros(2, dtype=int),
        )
        rows = base_tags.observation_rows(
            obs, 0, np.array([0.05, 0.25]), {3: 'right'},
            observer_arm='left', model=model, max_radius_px=680.0, minimum_side_px=5.0,
            tag_sizes_m={'right': size_m},
        )
        # Principal-disc alignment flips eligibility: A is kept, B is dropped!
        np.testing.assert_allclose(rows.times, [0.10], atol=1e-9)
        # Both visible detections still produce expanded optical-flow exclusion polygons.
        self.assertEqual(set(rows.frame_polygons.keys()), {0, 1})

    def test_single_tag_ippe_gate_rejects_distorted_and_grazing_quads_and_selects_sharpest_frame_in_bucket(self):
        from umi.perception.poster.detection import TagObservations

        model = self._kb4()
        size_m = 0.022
        local = factors.base_tag_corners_m(size_m)

        def _project_pose(yaw_deg: float, z_m: float):
            R_front = np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler('y', yaw_deg, degrees=True).as_matrix()
            T = np.eye(4)
            T[:3, :3] = R_front
            T[:3, 3] = [0.0, 0.0, z_m]
            return model.project(factors.transform_points(T, local))

        # Frame 0 (t=0.10s): valid but oblique & farther (55 deg tilt, z=0.35m).
        px_oblique = _project_pose(55.0, 0.35)
        # Frame 1 (t=0.13s, same 0.10s bucket): crisp fronto-parallel & closer (0 deg tilt, z=0.20m) -> highest score!
        px_crisp = _project_pose(0.0, 0.20)
        # Frame 2 (t=0.25s): extreme grazing angle (84 deg > cross_maximum_grazing_deg=80 deg) -> gated out!
        px_grazing = _project_pose(84.0, 0.22)
        # Frame 3 (t=0.40s): false-positive 4x4 non-square warped quad (RMS >> 4 px) -> gated out!
        px_warped = px_crisp.copy()
        px_warped[0] += np.array([18.0, -12.0])

        ok_crisp, score_crisp = base_tags.vet_single_tag_observation(px_crisp, size_m, model, max_grazing_deg=80.0)
        ok_oblique, score_oblique = base_tags.vet_single_tag_observation(px_oblique, size_m, model, max_grazing_deg=80.0)
        ok_grazing, _ = base_tags.vet_single_tag_observation(px_grazing, size_m, model, max_grazing_deg=80.0)
        ok_warped, _ = base_tags.vet_single_tag_observation(px_warped, size_m, model, max_grazing_deg=80.0)
        self.assertTrue(ok_crisp and ok_oblique)
        self.assertGreater(score_crisp, score_oblique)
        self.assertFalse(ok_grazing)
        self.assertFalse(ok_warped)

        video_times = np.array([0.10, 0.13, 0.25, 0.40], dtype=float)
        corners_all = np.stack([px_oblique, px_crisp, px_grazing, px_warped], axis=0)
        sides = np.linalg.norm(corners_all - np.roll(corners_all, -1, axis=1), axis=2).min(axis=1)
        obs = TagObservations(
            source_frame_indices=np.arange(4, dtype=int),
            video_times_s=video_times,
            sample_indices=np.arange(4, dtype=int),
            tag_ids=np.array([3, 3, 3, 3], dtype=int),
            corners_half_px=corners_all,
            side_px=sides,
            in_calibrated_crop=np.ones(4, dtype=bool),
            usable=np.ones(4, dtype=bool),
            duplicate_ids=np.zeros(4, dtype=int),
            unknown_detections=np.zeros(4, dtype=int),
        )
        rows = base_tags.observation_rows(
            obs, 0, np.array([0.05, 0.50]), {3: 'right'},
            maximum_dt_s=0.10, observer_arm='left', model=model,
            max_radius_px=880.0, minimum_side_px=4.0,
            tag_sizes_m={'right': size_m},
            maximum_single_tag_rms_px=4.0,
            cross_maximum_grazing_deg=80.0,
        )
        # Grazing & warped frames were rejected pre-graph, and within [0.10, 0.20) the crisp t=0.13s frame won!
        np.testing.assert_allclose(rows.times, [0.13], atol=1e-9)

    def test_gyro_adaptive_cross_sigma_and_thin_border_local_apriltag_refinement(self):
        import cv2
        from umi.perception.poster.detection import DetectionSettings, PosterDetection, PosterDetector

        params = load_reconstruction()
        imu_static = np.column_stack([np.linspace(0.0, 1.0, 101), np.zeros((101, 6))])
        imu_fast = imu_static.copy()
        imu_fast[:, 1] = 3.0  # 3 rad/s gyro on observer
        obs_static = SimpleNamespace(imu=imu_static, parameters=params)
        own_static = SimpleNamespace(imu=imu_static, parameters=params)
        obs_fast = SimpleNamespace(imu=imu_fast, parameters=params)
        s0 = base_tags.effective_cross_sigma_px(obs_static, own_static, 0.5, 0.5)
        s_fast = base_tags.effective_cross_sigma_px(obs_fast, obs_fast, 0.5, 0.5)
        self.assertAlmostEqual(s0, params.backends.poster_vio.base_tag.cross_reproj_sigma_px)
        expected_fast = np.hypot(s0, params.backends.poster_vio.base_tag.cross_gyro_sigma_px_per_rad_s * 6.0)
        self.assertAlmostEqual(s_fast, expected_fast, places=6)

        # Thin 3 px white quiet zone on dark (intensity=20) gripper housing:
        gray = np.full((1920, 1920), 20, dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        marker = cv2.aruco.generateImageMarker(dictionary, 2, 60, borderBits=1)
        gray[897:963, 897:963] = 240
        gray[900:960, 900:960] = marker
        gray = cv2.GaussianBlur(gray, (3, 3), 0.65)
        det = PosterDetector(DetectionSettings(border_bits=1, ids=(2,), lens='front', thin_border_fallback=True))
        found, dup, unk = det.detect(gray)
        self.assertEqual((len(found), dup, unk), (1, 0, 0))
        gt_corners = np.array([[900.0, 900.0], [960.0, 900.0], [960.0, 960.0], [900.0, 960.0]])
        # Note OpenCV ArUco corners span [x0, x1] pixel centers (899.5..959.5 or 900..960 within < 0.6 px, NOT 897..963!)
        self.assertLess(float(np.max(np.abs(found[0][1] - gt_corners))), 0.8)

        # 1-ID ROI following does NOT double-scan full frame when the single configured tag is found in ROI:
        consumer = PosterDetection(DetectionSettings(border_bits=1, frame_step=1, full_frame_every=3, ids=(2,), lens='front'))
        poly = np.array([[700., 700.], [760., 700.], [760., 760.], [700., 760.]])
        with patch.object(consumer.detector, 'detect', return_value=([(2, poly)], 0, 0)) as mock_det:
            for idx in range(3):
                frame = SimpleNamespace(pts=idx + 1, time_base=0.01,
                                        to_ndarray=lambda **kw: np.zeros((1920, 3840), np.uint8))
                consumer.consume(idx, frame)
        self.assertEqual(mock_det.call_count, 3)
        self.assertIsNone(mock_det.call_args_list[0].kwargs['roi'])
        self.assertIsNotNone(mock_det.call_args_list[1].kwargs['roi'])
        self.assertIsNotNone(mock_det.call_args_list[2].kwargs['roi'])

    def test_scene_map_bimanual_base_tag_fusion_locks_relative_hand_pose_with_async_nodes(self):
        from umi.perception.poster.detection import TagObservations
        from umi.reconstruction.backend_result import FusedTrajectory
        from umi.reconstruction.estimation.fixed_map import base_tag_fusion, fusion
        from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations

        params = load_reconstruction()
        n = 41
        times_left = np.round(np.linspace(0.10, 2.10, n), 6)
        # Right hand video timestamps shifted by +17 ms so cross sightings land between native right nodes!
        times_right = np.round(times_left + 0.017, 6)
        imu_t = np.linspace(0.0, 2.5, 1251)
        # Stationary gravity-compensated IMU in scene Z-up frame (a_z = +9.81 m/s^2)
        imu = np.column_stack([imu_t, np.zeros((len(imu_t), 5)), np.full(len(imu_t), params.fusion.gravity_m_s2)])

        # Ground-truth stationary grippers facing each other across 28 cm along +Z_cam:
        # Left IMU at [0, 0, 0.50], Right IMU at [0, 0, 0.78] rotated 180 deg around Y so front lenses face each other.
        T_true_left = np.tile(np.eye(4), (n, 1, 1))
        T_true_left[:, :3, 3] = [0.0, 0.0, 0.50]
        T_true_right = np.tile(np.eye(4), (n, 1, 1))
        T_true_right[:, :3, :3] = Rotation.from_euler('y', 180.0, degrees=True).as_matrix()
        T_true_right[:, :3, 3] = [0.0, 0.0, 0.78]

        # Inject a +10 mm X-bias on right arm's independent SLAM map localization!
        T_biased_right = T_true_right.copy()
        T_biased_right[:, 0, 3] += 0.010

        T_cam_imu = {'front': np.eye(4)}
        front_measured = dict(
            camera_type='kb4', resolution=[1920, 1920],
            fx=540.0, fy=540.0, cx=960.0, cy=960.0,
            k=[0.02, -0.005, 0.0, 0.0],
            q_xyzw=[0.0, 0.0, 0.0, 1.0], p=[0.0, 0.0, 0.0],
            cam_time_offset_ns=0,
        )
        model = self._kb4()

        obs_left = {'front': VisualObservations(times_left, T_true_left, np.arange(n), 'scene')}
        obs_right = {'front': VisualObservations(times_right, T_biased_right, np.arange(n), 'scene')}
        base_left = fusion.fuse(times_left, imu, obs_left, T_cam_imu, params.fusion, params.shared.zupt, params)
        base_right = fusion.fuse(times_right, imu, obs_right, T_cam_imu, params.fusion, params.shared.zupt, params)

        # Calibrated right base_tag mount (22 mm tag sitting 2 cm below right front lens, facing outward along +Z_right_cam -> -Z_scene, i.e. facing left lens!).
        size_m = 0.022
        T_right_cam_tag = np.eye(4)
        # In right_cam (+X_r = -X_s, +Y_r = +Y_s, +Z_r = -Z_s), tag facing left_cam (+Z_l = +Z_s) has R_right_cam_tag = I:
        # Let's check in left_cam: T_left_cam_tag = inv(T_true_left) @ T_true_right @ T_right_cam_tag
        # = Ry(180) @ I -> R[:, 2] = [0, 0, -1], t = [0, 0.02, 0.28] -> R[:, 2] · t < 0 (front-facing!).
        T_right_cam_tag[:3, 3] = [0.0, 0.02, 0.0]

        # Synthesize cross sightings of right's tag (ID=2) seen by left's front camera on frames 8..28:
        sight_frames = np.arange(8, 29, dtype=int)
        local_corners = factors.base_tag_corners_m(size_m)
        corners_list = []
        for f_idx in sight_frames:
            T_l_tag = np.linalg.inv(T_true_left[f_idx]) @ T_true_right[f_idx] @ T_right_cam_tag
            corners_list.append(model.project(factors.transform_points(T_l_tag, local_corners)))
        corners_arr = np.stack(corners_list, axis=0)
        sides = np.linalg.norm(corners_arr - np.roll(corners_arr, -1, axis=1), axis=2).min(axis=1)
        det_left = TagObservations(
            source_frame_indices=np.arange(n, dtype=int),
            video_times_s=times_left,
            sample_indices=sight_frames,
            tag_ids=np.full(len(sight_frames), 2, dtype=int),
            corners_half_px=corners_arr,
            side_px=sides,
            in_calibrated_crop=np.ones(len(sight_frames), dtype=bool),
            usable=np.ones(len(sight_frames), dtype=bool),
            duplicate_ids=np.zeros(n, dtype=int),
            unknown_detections=np.zeros(n, dtype=int),
        )

        contexts = {
            'left': base_tag_fusion.FixedMapArmContext(
                'left', base_left, times_left, imu, obs_left, T_cam_imu, front_measured, 0
            ),
            'right': base_tag_fusion.FixedMapArmContext(
                'right', base_right, times_right, imu, obs_right, T_cam_imu, front_measured, 0
            ),
        }
        specs = {
            'left': dict(id=3, size_m=size_m, dictionary='DICT_4X4_100'),
            'right': dict(id=2, size_m=size_m, dictionary='DICT_4X4_100', T_camera_base_tag=T_right_cam_tag.tolist()),
        }

        rel_err_before = float(np.mean(np.abs(
            (base_right.T_reference_imu[8:29, 0, 3] - base_left.T_reference_imu[8:29, 0, 3])
            - (T_true_right[8:29, 0, 3] - T_true_left[8:29, 0, 3])
        )))
        self.assertGreater(rel_err_before, 0.009)

        coupled = base_tag_fusion.fuse_bimanual_with_base_tags(
            contexts,
            raw_detections={'left': det_left, 'right': None},
            base_tag_specs=specs,
            offsets_s={'left': 0.0, 'right': 0.0},
            parameters=params,
        )
        self.assertEqual(coupled['left'].evidence['base_tag']['status'], 'fused')
        self.assertEqual(coupled['right'].evidence['base_tag']['status'], 'fused')
        self.assertGreater(coupled['right'].evidence['base_tag']['added_sync_nodes'], 0)
        self.assertEqual(coupled['right'].T_reference_imu.shape, (n, 4, 4))

        rel_err_after = float(np.mean(np.abs(
            (coupled['right'].T_reference_imu[8:29, 0, 3] - coupled['left'].T_reference_imu[8:29, 0, 3])
            - (T_true_right[8:29, 0, 3] - T_true_left[8:29, 0, 3])
        )))
        # Even against 41 dense map priors + 2 mm mount slack, 10 mm map discrepancy drops >3x (< 3.5 mm):
        self.assertLess(rel_err_after, 0.0035)

        # During a realistic handover occlusion window (right loses SLAM map priors on frames 11..26),
        # cross-hand base_tag locks relative hand pose to sub-2mm precision:
        keep_map = np.r_[np.arange(0, 11), np.arange(27, n)]
        obs_right_occ = {
            'front': VisualObservations(times_right[keep_map], T_biased_right[keep_map], keep_map, 'scene')
        }
        base_right_occ = fusion.fuse(
            times_right, imu, obs_right_occ, T_cam_imu, params.fusion, params.shared.zupt, params
        )
        coupled_occ = base_tag_fusion.fuse_bimanual_with_base_tags(
            {**contexts, 'right': replace(contexts['right'], baseline=base_right_occ, observations=obs_right_occ)},
            raw_detections={'left': det_left, 'right': None},
            base_tag_specs=specs,
            offsets_s={'left': 0.0, 'right': 0.0},
            parameters=params,
        )
        rel_err_occ = float(np.mean(np.abs(
            (coupled_occ['right'].T_reference_imu[12:25, 0, 3] - coupled_occ['left'].T_reference_imu[12:25, 0, 3])
            - (T_true_right[12:25, 0, 3] - T_true_left[12:25, 0, 3])
        )))
        self.assertLess(rel_err_occ, 0.0026)
        self.assertLess(rel_err_occ, rel_err_after)

        # Uncalibrated mount with only 1 cross frame gracefully skips without failing scene_map:
        uncal_specs = {
            'left': dict(id=3, size_m=size_m, dictionary='DICT_4X4_100'),
            'right': dict(id=2, size_m=size_m, dictionary='DICT_4X4_100'),
        }
        one_det = replace(
            det_left,
            sample_indices=sight_frames[:1],
            tag_ids=np.array([2], dtype=int),
            corners_half_px=corners_arr[:1],
            side_px=sides[:1],
            in_calibrated_crop=np.ones(1, dtype=bool),
            usable=np.ones(1, dtype=bool),
        )
        skipped = base_tag_fusion.fuse_bimanual_with_base_tags(
            contexts,
            raw_detections={'left': one_det, 'right': None},
            base_tag_specs=uncal_specs,
            offsets_s={'left': 0.0, 'right': 0.0},
            parameters=params,
        )
        self.assertEqual(skipped['right'].evidence['base_tag']['status'], 'skipped_insufficient_mount_seed')
        np.testing.assert_allclose(skipped['right'].T_reference_imu, base_right.T_reference_imu)

        # Asymmetric kit (e.g. right calibrated, left uncalibrated with only 1 fleeting sighting):
        # must prune only the uncalibrated arm's mount while still fusing the calibrated arm's 20 sightings!
        asym_specs = {
            'left': dict(id=3, size_m=size_m, dictionary='DICT_4X4_100'),
            'right': specs['right'],
        }
        one_right_det = replace(
            det_left,
            sample_indices=sight_frames[:1],
            tag_ids=np.array([3], dtype=int),
            corners_half_px=corners_arr[:1],
            side_px=sides[:1],
            in_calibrated_crop=np.ones(1, dtype=bool),
            usable=np.ones(1, dtype=bool),
        )
        asym_fused = base_tag_fusion.fuse_bimanual_with_base_tags(
            contexts,
            raw_detections={'left': det_left, 'right': one_right_det},
            base_tag_specs=asym_specs,
            offsets_s={'left': 0.0, 'right': 0.0},
            parameters=params,
        )
        self.assertEqual(asym_fused['right'].evidence['base_tag']['status'], 'fused')
        self.assertEqual(asym_fused['left'].evidence['base_tag']['mount_seed']['status'], 'skipped_insufficient_mount_seed')
        np.testing.assert_allclose(asym_fused['right'].T_reference_imu, coupled['right'].T_reference_imu)
        np.testing.assert_allclose(asym_fused['left'].T_reference_imu, coupled['left'].T_reference_imu)

        # Proactive single-round outlier cull: 10 sightings spaced by 0.10s (1 corrupted by +45 px ->
        # whitened ~12.8 px > cull_threshold=10 px, while overall diluted RMS ~4.1 px < 5.0 px)
        # -> must still proactively cull that 1 bad sighting!
        sparse_idx = np.arange(0, 20, 2, dtype=int)  # 10 sightings at 0.10 s cadence
        corrupt_corners = corners_arr[sparse_idx].copy()
        corrupt_corners[0] += 45.0
        corrupt_det = replace(
            det_left,
            sample_indices=sight_frames[sparse_idx],
            tag_ids=np.full(len(sparse_idx), 2, dtype=int),
            corners_half_px=corrupt_corners,
            side_px=sides[sparse_idx],
            in_calibrated_crop=np.ones(len(sparse_idx), dtype=bool),
            usable=np.ones(len(sparse_idx), dtype=bool),
        )
        params_no_pregate = params.with_overrides({'backends.poster_vio.base_tag.maximum_single_tag_rms_px': 0.0})
        culled_coupled = base_tag_fusion.fuse_bimanual_with_base_tags(
            contexts,
            raw_detections={'left': corrupt_det, 'right': None},
            base_tag_specs=specs,
            offsets_s={'left': 0.0, 'right': 0.0},
            parameters=params_no_pregate,
        )
        self.assertEqual(culled_coupled['left'].evidence['base_tag']['status'], 'fused')
        self.assertEqual(len(culled_coupled['left'].evidence['base_tag']['culled_observations']), 1)

    def test_orb_localization_cache_decouples_base_tag_extrinsic_and_shared_decode_caches_base_tags(self):
        from umi.infra.files import write_json
        from umi.reconstruction.backends.scene_map import localization as scene_loc
        from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations

        # 1. ORB localization cache key ignores base_tag, base_tag_extrinsic, tcp, and (on front) rear.
        cam_before = SimpleNamespace(
            trajectory_identity=lambda: dict(
                serial='CAM_01',
                assets={'front': 'sha_f', 'mask': 'sha_m', 'tcp': 'sha_tcp_v1', 'rear': 'sha_r1'},
                intrinsics_source='measured',
                calibration_version='v1',
            )
        )
        cam_after_bt = SimpleNamespace(
            trajectory_identity=lambda: dict(
                serial='CAM_01',
                assets={
                    'front': 'sha_f',
                    'mask': 'sha_m',
                    'tcp': 'sha_tcp_v2',
                    'rear': 'sha_r2',
                    'base_tag': 'sha_bt_meta',
                    'base_tag_extrinsic': 'sha_bt_ext',
                },
                intrinsics_source='measured',
                calibration_version='v1',
            )
        )
        self.assertEqual(
            scene_loc._localization_camera_identity(cam_before, 'front'),
            scene_loc._localization_camera_identity(cam_after_bt, 'front'),
        )

        params = load_reconstruction()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loc_cache = root / 'cache/localization'
            rec_before = SimpleNamespace(
                camera=cam_before, full_video_times_s=None, source_frame_start=0, video_times_s=np.array([0.0, 0.1])
            )
            rec_after = SimpleNamespace(
                camera=cam_after_bt, full_video_times_s=None, source_frame_start=0, video_times_s=np.array([0.0, 0.1])
            )
            fake_inputs = SimpleNamespace(
                options=params.backends.scene_map,
                roles={'left': {'front': 'shared_front'}},
                recording_hashes={'left': 'vid_sha'},
                parameters=params,
                localization_cache=loc_cache,
                cache_audit=None,
            )
            manifest = dict(version='v1', maps={'shared_front': dict(placement=dict(scale=1.0))})
            calls = []

            def fake_loc_fn(recording, lens, archive, index, attempt_dir, scale, rev_params):
                calls.append(lens)
                attempt_dir.mkdir(parents=True, exist_ok=True)
                write_json(attempt_dir / 'recovery.json', dict(status='forward_complete'))
                return VisualObservations(
                    np.array([0.0, 0.1]), np.tile(np.eye(4), (2, 1, 1)), np.array([0, 1], dtype=int), 'visual_map'
                )

            obs1 = scene_loc.localize_with_cache(
                fake_inputs, 'left', rec_before, 'front', root / 'm.osa', 0, manifest, localize_fn=fake_loc_fn
            )
            obs2 = scene_loc.localize_with_cache(
                fake_inputs, 'left', rec_after, 'front', root / 'm.osa', 0, manifest, localize_fn=fake_loc_fn
            )
            self.assertEqual(len(calls), 1)
            np.testing.assert_allclose(obs2.T_reference_camera, obs1.T_reference_camera)

            # 2. _episode_base_tag_ids extracts valid bimanual base_tag IDs for shared single-pass decode.
            ep_inputs = SimpleNamespace(
                episode=SimpleNamespace(
                    scene=SimpleNamespace(poster_vio_base_tag_enabled=True, tag_layout=None)
                ),
                recordings={
                    'left': SimpleNamespace(camera=SimpleNamespace(base_tag={'id': 3, 'size_mm': 22.0})),
                    'right': SimpleNamespace(camera=SimpleNamespace(base_tag={'id': 2, 'size_mm': 22.0})),
                },
            )
            self.assertEqual(measurements._episode_base_tag_ids(ep_inputs), (2, 3))

    def test_specialist_rear_only_natural_default_min_depth_and_holdout_vetting(self):
        from umi.reconstruction.backends.poster_vio import assets as vio_assets
        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
        from umi.reconstruction.backends.poster_vio.track import FeatureCameraInput, _FeatureTracker

        default_params = load_reconstruction()
        self.assertFalse(default_params.backends.poster_vio.frontend.use_front_natural)
        self.assertAlmostEqual(default_params.backends.poster_vio.frontend.minimum_landmark_depth_m, 0.15)
        self.assertAlmostEqual(default_params.backends.poster_vio.frontend.minimum_parallax_deg, 0.5)

        # 1. Default use_front_natural=False tracks only rear and does not require front hand mask.
        fixture = PosterVioWorkflowTests('runTest')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.inputs.episode.scene.parameters = fixture.inputs.episode.scene.parameters.with_overrides(
            {'backends.poster_vio.frontend.use_front_natural': default_params.backends.poster_vio.frontend.use_front_natural}
        )
        for rec in fixture.inputs.recordings.values():
            rec.camera.files.pop('mask', None)
        captured_streams = []
        def capture_rear_only(video, streams, **kwargs):
            captured_streams.extend(streams)
            return fixture.feature_tracks(video, streams, **kwargs)
        with patch.object(vio_assets, 'track_cameras', side_effect=capture_rear_only):
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(fixture.inputs))
        self.assertTrue(captured_streams)
        self.assertEqual({s.camera for s in captured_streams}, {'rear'})
        for arm in arms:
            self.assertEqual({t['camera'] for t in arm.natural_tracks}, {'rear'})

        # 2. minimum_landmark_depth_m rejects close (< 0.15 m) clutter while keeping normal scene landmarks.
        model = Kb4Model(500., 510., 720., 720., .01, -.001, 0., 0.)
        poses = np.tile(np.eye(4), (6, 1, 1))
        poses[:, 0, 3] = np.arange(6) * 0.02
        close_point = np.array([0.02, -0.01, 0.08])
        far_point = np.array([0.10, -0.05, 1.20])
        item_cam = FeatureCameraInput('rear', np.arange(6), np.arange(6) * 0.1, np.arange(6), poses, np.eye(4), model)
        tracker = _FeatureTracker(
            item_cam, max_features=20, maximum_tracks=20, minimum_track_length=3,
            maximum_track_length=40, parameters=default_params.backends.poster_vio,
        )
        tracker.pending = [
            dict(track_id=0, node_indices=np.arange(6), pixels=model.project(close_point - poses[:, :3, 3]),
                 camera='rear', descriptor=None, revisit_count=0),
            dict(track_id=1, node_indices=np.arange(6), pixels=model.project(far_point - poses[:, :3, 3]),
                 camera='rear', descriptor=None, revisit_count=0),
        ]
        tracker.selected_index = 6
        kept_tracks = tracker.finish()
        self.assertEqual([t['track_id'] for t in kept_tracks], [1])

        # 3. evaluate_natural_holdout vets <= 15% isolated >10px slips, but rejects > 15% outliers or systematic >5px drift.
        solved = solve_joint_poster_imu(request.problem(), arms, seed)
        item = arms[0]
        rear_cal = observation_quality.natural_camera(item, 'rear')
        T_w_c = solved.trajectories[item.arm] @ np.linalg.inv(rear_cal.T_cam_imu)
        synth_tracks = []
        landmarks = {}
        for tid in range(10):
            nodes = np.array([0, 2, 4, 6], dtype=int)
            pt = T_w_c[0, :3, :3] @ np.array([0.05 * (tid - 4), 0.08, 1.4]) + T_w_c[0, :3, 3]
            in_cam = np.einsum('nji,nj->ni', T_w_c[nodes, :3, :3], pt - T_w_c[nodes, :3, 3])
            px = rear_cal.model.project(in_cam)
            hm = np.array([False, False, True, False]) if tid % 2 else np.array([False, False, False, True])
            if tid == 0:
                px[hm] += np.array([45.0, 0.0])  # 1 / 10 = 10% <= 15% isolated dynamic slip
            synth_tracks.append(dict(track_id=tid, camera='rear', node_indices=nodes, pixels=px, holdout_mask=hm))
            landmarks[('rear', tid)] = pt
        test_item = replace(item, observation=replace(item.observation, natural_tracks=tuple(synth_tracks)))
        ev_ok, failed_ok, rms_ok = observation_quality.evaluate_natural_holdout(
            test_item, solved, lambda cam, tid: landmarks.get((cam, tid)), np.eye(4)
        )
        self.assertFalse(failed_ok)
        self.assertEqual(ev_ok['status'], 'passed')
        self.assertEqual(ev_ok['consensus_outliers_removed'], 1)
        self.assertLess(rms_ok, 1e-4)

        # Corrupt a second track -> 2 / 10 = 20% > 15% budget -> must fail closed!
        synth_tracks_over = [dict(t, pixels=t['pixels'].copy()) for t in synth_tracks]
        synth_tracks_over[1]['pixels'][synth_tracks_over[1]['holdout_mask']] += np.array([45.0, 0.0])
        ev_bad, failed_bad, _ = observation_quality.evaluate_natural_holdout(
            replace(item, observation=replace(item.observation, natural_tracks=tuple(synth_tracks_over))),
            solved, lambda cam, tid: landmarks.get((cam, tid)), np.eye(4),
        )
        self.assertTrue(failed_bad)
        self.assertEqual(ev_bad['status'], 'rejected')
        self.assertEqual(ev_bad['consensus_outliers_removed'], 0)

    def test_front_purification_cauchy_and_window_bridge_fallback(self):
        from umi.config.reconstruction import load_reconstruction
        from umi.devices.x3.factory_geometry import Kb4Model
        from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_batch
        from umi.reconstruction.backends.poster_vio.prepare import _merge_imu_windows

        # 1. Window merging expands by margin and merges overlapping blind-spot intervals.
        merged = _merge_imu_windows([(2.5, 4.8), (5.5, 6.2)], 0.0, 9.0, 1.5)
        self.assertEqual(merged, [(1.0, 7.7)])

        # 2. purify_front rejects camera-attached (carried object) and sliding-object tracks while keeping static landmarks.
        model = Kb4Model(500., 510., 960., 960., .01, -.001, 0., 0.)
        n_frames = 6
        poses = np.tile(np.eye(4), (n_frames, 1, 1))
        for k in range(n_frames):
            poses[k, 0, 3] = k * 0.03  # 15 cm total translation
            poses[k, :3, :3] = Rotation.from_euler('y', np.deg2rad(k * 0.6)).as_matrix()
        static_pt = np.array([0.12, -0.08, 0.85])
        static_px = np.array([
            model.project(((static_pt - poses[k, :3, 3]) @ poses[k, :3, :3])[None])[0]
            for k in range(n_frames)
        ])
        # Carried object rigidly attached to gripper at [0.02, 0.0, 0.30] in camera frame -> constant pixel!
        carried_px = np.tile(model.project(np.array([[0.02, 0.0, 0.30]])), (n_frames, 1))
        # Pushed basket: static in first 3 frames, jumps in second half -> violates split 3D stationarity!
        pushed_px = static_px.copy()
        pushed_pt_b = np.array([0.28, -0.08, 1.15])
        for k in range(3, n_frames):
            pushed_px[k] = model.project(((pushed_pt_b - poses[k, :3, 3]) @ poses[k, :3, :3])[None])[0]

        batch = [
            dict(node_indices=np.arange(n_frames), pixels=static_px),
            dict(node_indices=np.arange(n_frames), pixels=carried_px),
            dict(node_indices=np.arange(n_frames), pixels=pushed_px),
        ]
        tri = triangulate_batch(batch, poses, np.eye(4), model, minimum_parallax_deg=0.5,
                                minimum_depth_m=0.15, maximum_depth_m=6.0, purify_front=True)
        self.assertTrue(np.isfinite(tri[0]).all())
        np.testing.assert_allclose(tri[0], static_pt, atol=1e-4)
        self.assertFalse(np.isfinite(tri[1]).all())
        self.assertFalse(np.isfinite(tri[2]).all())

        # 3. Tier 2 window bridging rescues a >2.0s rear blind-spot gap using front natural tracks.
        bw = BaseTagWorkflowTests()
        bw.setUp()
        self.addCleanup(bw.doCleanups)
        helper, _, detect = bw.production_fixture(
            pairs=(('left', 'right'), ('right', 'left')),
            self_frames={'left': 0, 'right': 0},
            poster_gap_arms=('left', 'right'),
        )
        default_params = load_reconstruction()
        helper.inputs.episode.scene.parameters = helper.inputs.episode.scene.parameters.with_overrides({
            'backends.poster_vio.frontend.use_front_natural': False,
            'backends.poster_vio.frontend.front_natural_fallback': True,
        })
        captured_front_windows = []

        def synth_front_bridge(video, streams, **kwargs):
            out = {'front': (), 'rear': ()}
            for s in streams:
                if s.camera == 'front':
                    captured_front_windows.append((video.stem, float(s.video_times_s[0]), float(s.video_times_s[-1])))
                    # Synthesize clean static front landmarks over the requested bridge window nodes
                    arm_name = video.stem
                    true_poses = helper.poses(arm_name, s.seed_poses.shape[0] and (helper.inputs.recordings[arm_name].video_times_s + .023))
                    # Project onto s.seed_poses (exact in synthetic fixture up to board transform)
                    cam_poses = s.seed_poses @ np.linalg.inv(s.camera_from_imu)
                    tracks = []
                    for tid in range(6):
                        pt = cam_poses[s.node_indices[0], :3, :3] @ np.array([0.08 * (tid - 2.5), 0.05, 0.8]) + cam_poses[s.node_indices[0], :3, 3]
                        nodes = s.node_indices[::2]
                        if len(nodes) < 5:
                            nodes = s.node_indices
                        in_c = np.einsum('nji,nj->ni', cam_poses[nodes, :3, :3], pt - cam_poses[nodes, :3, 3])
                        px = s.model.project(in_c)
                        hm = np.zeros(len(nodes), dtype=bool)
                        hm[-1 if tid % 2 else -2] = True
                        tracks.append(dict(track_id=tid, camera='front', node_indices=nodes, pixels=px,
                                           initial_point_m=pt, revisit_count=0, holdout_mask=hm))
                    out['front'] = tuple(tracks)
            return out

        with patch.object(detection, 'cached', side_effect=detect), \
                patch.object(vio_assets, 'track_cameras', side_effect=synth_front_bridge):
            result = poster_vio.execute_task(vio_input(helper.inputs))
        self.assertEqual(result.coordinates.backend, 'poster_vio')
        self.assertTrue(captured_front_windows)
        sel_file = helper.inputs.directory / 'poster_vio' / 'front_natural_selection.json'
        self.assertTrue(sel_file.is_file())
        sel_record = json.loads(sel_file.read_text())
        self.assertEqual(sel_record['selected'], 'window_bridge')
