"""海报 VIO 的前端、初始化、优化和工作流。"""

from __future__ import annotations

from tests.fakes.poster_vio import selected_tag_frames, solve_joint_poster_imu
from tests.fakes.scene_workspace import (
    PosterVioWorkspace,
    poster_fusion_fixture,
    scene_motion,
    vio_input,
)
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import gtsam
import numpy as np
from scipy.spatial.transform import Rotation
from umi.config.parameter_models import (
    PosterAcceptanceParameters,
    PosterCornerParameters,
    PosterCullingParameters,
    PosterDetectionParameters,
    PosterParameters,
    PosterRearRotationRefinementParameters,
)
from umi.devices.x3.factory_geometry import Kb4Model
from umi.perception.poster import layout as poster_layout
from umi.perception.poster.geometry import camera_model, project_observations
from umi.reconstruction.backends.poster_vio.observations import quality as observation_quality
from umi.reconstruction.backends.poster_vio.observations import selection as observation_selection
from umi.reconstruction.backends.poster_vio.constraints import graph
from umi.reconstruction.backends.poster_vio import assets as vio_assets
from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
from umi.reconstruction.backends.poster_vio import task as poster_vio
from umi.reconstruction.backends.poster_vio import solve as refinement
from umi.reconstruction.backends.poster_vio.track import subsample_observations
from umi.reconstruction.backends.poster_vio.initialize import (
    align_inertial,
    inertial_tail_seed,
    robust_seed_poses,
    single_tag_geometry,
)
from umi.reconstruction.backends.poster_vio.models import (
    ArmSolveInput,
    PosterVioObservation,
    PosterVioProblem,
    track_key,
)
from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_track
from umi.reconstruction.backends.poster_vio.observations.selection import select_tag_observations
from umi.solve.take import run as publication
from umi.config.reconstruction import load_reconstruction


class PosterVioInitializationTests(unittest.TestCase):
    def test_planar_tag_observations_produce_board_frame_imu_seeds(self):

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = poster_fusion_fixture()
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

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = poster_fusion_fixture()
        node_times, tag_indices, tag_ids, points, pixels, _ = selected_tag_frames(
            detections, board, measured, parameters)
        with self.assertRaises(ValueError):
            robust_seed_poses(node_times[:2], tag_indices[tag_indices < 2],
                              points[tag_indices < 2], pixels[tag_indices < 2],
                              extrinsics['rear'], camera_model(measured), parameters)

    def test_each_frame_unprojects_once_with_or_without_the_shared_pnp_cache(self):
        from unittest.mock import patch


        from umi.perception.poster.pnp import FrameCandidateCache, solve_frame_candidates

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = poster_fusion_fixture()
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

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = poster_fusion_fixture()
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

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = poster_fusion_fixture()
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
            robust_seed_poses(*args, parameters.with_overrides({'poster.culling.maximum_fraction': 0.}))

    def test_whole_board_fast_path_matches_full_enumeration_and_falls_back_on_outliers(self):
        from umi.perception.poster.pnp import FrameCandidateCache, solve_frame_candidates

        _, _, _, _, extrinsics, _, parameters, detections, board, measured, _, _ = poster_fusion_fixture()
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

        measured = poster_fusion_fixture()[9]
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

        _, _, _, _, extrinsics, _, _, _, _, measured, _, board_pose = poster_fusion_fixture()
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

        times, poses, imu = scene_motion()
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

        from umi.reconstruction.estimation.metric_initialization import fit_training_seed

        times, truth, imu = scene_motion()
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

        from umi.reconstruction.backends.poster_vio.initialize import bridge_training_gaps

        times, poses, imu = scene_motion()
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

        from umi.reconstruction.backends.poster_vio.initialize import bridge_training_gaps

        times, poses, imu = scene_motion()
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

        from umi.reconstruction.estimation.metric_initialization import fit_training_seed

        times, poses, imu = scene_motion()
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
        values = load_reconstruction(overrides=dict(
            poster_vio=dict(minimum_training_observation_times=10, maximum_position_support_gap_s=.75),
            poster_independent=dict(maximum_position_support_gap_s=3.)))
        self.assertEqual(values.poster_vio.minimum_training_observation_times, 10)
        self.assertEqual(values.poster_vio.maximum_position_support_gap_s, .75)
        self.assertEqual(values.poster_independent.maximum_position_support_gap_s, 3.)
        with self.assertRaises(ValueError):
            load_reconstruction(overrides=dict(poster_vio=dict(minimum_training_observation_times=2)))

    def test_vio_frontend_refinement_and_holdout_settings_validate_and_snapshot(self):
        values = load_reconstruction(overrides=dict(poster_vio=dict(
            frontend=dict(maximum_tracks=120, maximum_track_length=20),
            culling=dict(maximum_rounds=0, maximum_natural_fraction=0), holdout=dict(stride=0))))
        snapshot = values.public_dict()['poster_vio']
        self.assertEqual(snapshot['frontend']['maximum_tracks'], 120)
        self.assertEqual(snapshot['culling']['maximum_rounds'], 0)
        self.assertEqual(snapshot['holdout']['stride'], 0)
        for settings in (dict(frontend=dict(minimum_track_length=1)),
                         dict(frontend=dict(maximum_track_length=2)),
                         dict(culling=dict(maximum_rounds=-1)),
                         dict(culling=dict(maximum_natural_fraction=1.)),
                         dict(holdout=dict(stride=1)), dict(holdout=dict(stride=True))):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                load_reconstruction(overrides=dict(poster_vio=settings))

    def test_specialist_inspired_options_validate_in_expert_namespace(self):
        values = load_reconstruction(overrides=dict(poster_vio=dict(keyframes=dict(maximum_dt_s=0.),
            revisit=dict(enabled=False), holdout=dict(natural_stride=0))))
        snapshot = values.public_dict()['poster_vio']
        self.assertEqual(snapshot['keyframes']['maximum_dt_s'], 0.)
        self.assertFalse(snapshot['revisit']['enabled'])
        self.assertEqual(snapshot['holdout']['natural_stride'], 0)
        for settings in (dict(keyframes=dict(maximum_dt_s=-1.)),
                         dict(revisit=dict(maximum_gap_s=0.)),
                         dict(holdout=dict(natural_stride=1)), dict(culling=dict(precull_iterations=0))):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                load_reconstruction(overrides=dict(poster_vio=settings))


class PosterVioRefinementTests(unittest.TestCase):
    def setUp(self):

        self.helper = self.enterContext(PosterVioWorkspace())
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
        prior = graph.board_pose_prior(seed, gravity, True)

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
                                  parameters=arm.parameters.with_overrides({'poster_vio.board_tilt_minimum_gap_s': .01})))
        result = solve_joint_poster_imu(request.problem(), tuple(tilted), seed)
        self.assertEqual(result.quality.status, 'solved')
        for evidence in result.arm_evidence.values():
            self.assertTrue(evidence['board_tilt']['applied'])
            self.assertGreater(evidence['board_tilt']['correction_deg'], .1)
            self.assertEqual(evidence['natural_holdout']['status'], 'passed')
            self.assertLess(evidence['natural_holdout']['metrics']['rms_px'], 1.)
        right = tilted[1]
        tilted[1] = replace(right, parameters=right.parameters.with_overrides({'poster_vio.board_tilt_minimum_gap_s': 5.}))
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

        from umi.reconstruction.backends.poster_vio import recovery

        tags = SimpleNamespace(times=np.array([2., 4.]), holdout=np.array([True, False]),
                               initialized=np.array([True, True]), single_tag=np.array([False, False]))
        arm = SimpleNamespace(initial=SimpleNamespace(node_times=np.arange(7.), tags=tags))
        track = dict(node_indices=np.array([1, 2]), holdout_mask=np.array([True, False]))
        lenses = dict(front=[track] * 2, rear=[track])
        self.assertEqual(recovery.potential_support_gap(arm, lenses), 4.)
        lenses['front'].append(track)
        self.assertEqual(recovery.potential_support_gap(arm, lenses), 2.)

    def test_partner_retry_uses_scene_coverage_limit_and_requires_sufficient_training_coverage(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from umi.reconstruction.backends.poster_vio import recovery

        def arm(name):
            tags = SimpleNamespace(times=np.empty(0), holdout=np.empty(0, bool),
                                   initialized=np.empty(0, bool), single_tag=np.empty(0, bool))
            return SimpleNamespace(arm=name, initial=SimpleNamespace(inertial={}, node_times=np.arange(5.), tags=tags))

        track = dict(node_indices=np.array([2]), holdout_mask=np.array([False]))
        params = self.inputs.episode.scene.parameters.poster_vio
        self.assertEqual(params.maximum_position_support_gap_s, 2.)
        for count in (2, 3):
            recovered, original = arm('left'), arm('right')
            recovered.initial.inertial['recovery_trigger'] = dict(acc_bias_norm_m_s2=1.5)
            candidate = deepcopy(original)
            arms, tracked = [recovered, original], [({}, {}), ({}, {})]
            alternative = (dict(front=[track] * count), {})
            recovery.recover_partner_coverage(
                vio_input(self.inputs, prepare_detections=False),
                arms,
                tracked,
                retry_arm=lambda _index, _gap, c=candidate, alt=alternative: (c, alt),
            )
            self.assertIs(arms[1], candidate if count == 3 else original)
            self.assertEqual(arms[1].initial.inertial['partner_coverage_recovery']['accepted'], count == 3)

    def test_recovered_arm_gets_full_joint_fit_before_culling(self):
        request, arms, seed = self.prepared()
        arms = (arms[0], replace(arms[1], has_recovered_inertial_seed=True))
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

    def test_isolated_imu_discontinuity_and_tag_holdout_blur_vetting(self):
        from umi.reconstruction.backends.poster_vio.initialize import _validate_initialization_budget
        from umi.reconstruction.backends.poster_vio.observations import quality as obs_quality

        params = load_reconstruction()
        # 1. Single isolated imu_discontinuity frame within 15% cumulative budget passes initialization.
        times = np.arange(20, dtype=float) * 0.1
        tag_indices = np.arange(20, dtype=int)
        keep = np.ones(20, dtype=bool)
        keep[10] = False
        decision = _validate_initialization_budget(
            keep, tag_indices, times, times[keep], {'imu_discontinuity': 1}, 2, params,
        )
        self.assertTrue(decision['allowed'])

        # 2. Isolated whole-frame motion-blur holdout outlier (<= 15% of held obs) with healthy median is vetted out.
        self.inputs.episode.scene.parameters = self.inputs.episode.scene.parameters.with_overrides(
            {'poster_vio.holdout.stride': 2}
        )
        request, arms, seed = self.prepared()
        solved = solve_joint_poster_imu(request.problem(), arms, seed)
        left = arms[0]
        held_rows = np.flatnonzero(left.tag_holdout_mask)
        total_held_frames = len(np.unique(left.tag_indices[held_rows]))
        first_node = left.tag_indices[held_rows[0]]
        first_frame_rows = held_rows[left.tag_indices[held_rows] == first_node]
        self.assertLessEqual(len(first_frame_rows), int(len(held_rows) * 0.15))
        blur_pixels = left.pixels.copy()
        blur_pixels[first_frame_rows] += [35., -25.]
        blurred = replace(left, observation=replace(left.observation, tag_corners_px=blur_pixels))
        ho_ok, failed_ok, _ = obs_quality.evaluate_tag_holdout(blurred, solved)
        self.assertFalse(failed_ok)
        self.assertEqual(ho_ok['status'], 'passed')
        self.assertEqual(ho_ok['motion_blur_outliers_removed'], len(first_frame_rows))
        self.assertEqual(ho_ok['observations'], len(held_rows) - len(first_frame_rows))
        self.assertEqual(ho_ok['independent_frames'], total_held_frames - 1)
        self.assertEqual(len(ho_ok['imu_times_s']), total_held_frames - 1)
        # Systematic drift across all held-out observations is still rejected.
        drift_pixels = left.pixels.copy()
        drift_pixels[held_rows] += [8., -6.]
        drifted = replace(left, observation=replace(left.observation, tag_corners_px=drift_pixels))
        ho_bad, failed_bad, _ = obs_quality.evaluate_tag_holdout(drifted, solved)
        self.assertTrue(failed_bad)
        self.assertEqual(ho_bad['status'], 'rejected')
        self.assertEqual(ho_bad['motion_blur_outliers_removed'], 0)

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
            'poster_vio.minimum_training_observation_times': 100})
        mask = observation_selection.select_holdout_frames(request.observations[0].times_s, parameters)
        self.assertFalse(mask.any())
        for stride, expected in ((0, 'disabled'), (5, 'insufficient_evidence')):
            changed = tuple(replace(item, tag_holdout_mask=np.zeros(len(item.pixels), dtype=bool),
                parameters=item.parameters.with_overrides({'poster_vio.holdout.stride': stride})) for item in arms)
            result = solve_joint_poster_imu(request.problem(), changed, seed)
            self.assertEqual(result.arm_evidence['left']['holdout']['status'], expected)

    def test_replayed_holdout_cannot_remove_endpoints_or_create_training_gaps(self):
        # The gap-rejection contract uses a strict policy, independently of local/default tuning.
        self.inputs.episode.scene.parameters = self.inputs.episode.scene.parameters.with_overrides({
            'poster_vio.maximum_observation_gap_s': .5})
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
        limited = parameters.with_overrides({'poster_vio.minimum_training_observation_times': 16})
        held = observation_selection.select_holdout_frames(times, limited)
        self.assertEqual(np.count_nonzero(held), 3)
        strict = parameters.with_overrides({'poster_vio.maximum_observation_gap_s': .15})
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
                        {'poster_vio.culling.maximum_rounds': 0})) for item in arms)
        result = solve_joint_poster_imu(request.problem(), changed, seed)
        audit = result.arm_evidence['left']['refinement']
        self.assertEqual(result.quality.status, 'rejected')
        self.assertEqual(audit['solves'], 1)
        self.assertFalse(audit['rounds'][0]['applied'])
        self.assertEqual(audit['rounds'][0]['reasons'], ['round_limit'])

    def test_round_limit_allows_only_one_extra_solve_for_one_natural_track(self):
        request, arms, seed = self.prepared()
        arms = tuple(replace(item, parameters=item.parameters.with_overrides({'poster_vio.culling.maximum_rounds': 1}))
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


class SpecialistTaskTests(unittest.TestCase):
    def setUp(self):
        self.helper = self.enterContext(PosterVioWorkspace())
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
        budget = int(np.ceil(item.parameters.poster.culling.maximum_fraction * np.count_nonzero(~item.tag_holdout_mask)))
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
                {'poster_vio.culling.precull_iterations': 1})))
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
            {'poster_vio.culling.precull_iterations': 8})) for item in arms)
        short_arms = tuple(replace(item, parameters=item.parameters.with_overrides(
            {'poster_vio.culling.precull_iterations': 3})) for item in arms)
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
            {'poster_vio.culling.precull_iterations': 1})) for item in arms)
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
            {'poster_vio.culling.precull_iterations': 1})) for item in arms)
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

        # 2-tag holdout frame with 1 valid + 1 false positive (450+ px off): single-frame PnP has no consensus pose,
        # so both conflicting tags on that interior frame are vetted out within the cull budget instead of poisoning RMS.
        from umi.reconstruction.backends.poster_vio.observations.quality import evaluate_tag_holdout

        all_nodes = np.unique(left.tag_indices)
        two_tag_node = int(all_nodes[len(all_nodes) // 2])
        frame_rows = np.flatnonzero(left.tag_indices == two_tag_node)
        keep = np.ones(len(left.pixels), dtype=bool)
        keep[frame_rows[2:]] = False
        pixels_two = left.pixels.copy()
        pixels_two[frame_rows[1]] = pixels_two[frame_rows[1]] + np.array([450.0, 0.0])
        obs_two = replace(
            left.observation,
            times_s=left.observation.times_s[keep],
            tag_ids=left.observation.tag_ids[keep],
            tag_corners_px=pixels_two[keep],
        )
        left_two = replace(
            left,
            observation=obs_two,
            board_points_m=left.board_points_m[keep],
            tag_indices=left.tag_indices[keep],
            tag_holdout_mask=np.ones(int(np.count_nonzero(keep)), dtype=bool),
        )
        holdout_two, failed_two, rms_two = evaluate_tag_holdout(left_two, baseline)
        self.assertFalse(failed_two)
        self.assertEqual(holdout_two['status'], 'passed')
        self.assertEqual(holdout_two['consensus_outliers_removed'], 2)
        self.assertLess(rms_two, 5.0)
        # Budget / coverage guard still blocks culling if the holdout pool is too small (e.g. only 2 frames).
        small_mask = np.isin(left_two.tag_indices, [int(all_nodes[0]), two_tag_node])
        holdout_small, failed_small, _ = evaluate_tag_holdout(replace(left_two, tag_holdout_mask=small_mask), baseline)
        self.assertTrue(failed_small)
        self.assertEqual(holdout_small['consensus_outliers_removed'], 0)

        # OperationCancelled in StageCache records cancelled/skipped instead of printing a false [失败] line.
        import contextlib
        import io
        import tempfile
        from umi.infra.execution import OperationCancelled
        from umi.infra.terminal import Console
        from umi.store.cache import CacheAudit, StageCache

        lines: list[str] = []
        stderr_buf = io.StringIO()
        audit = CacheAudit()
        with tempfile.TemporaryDirectory() as tmpdir, contextlib.redirect_stderr(stderr_buf):
            tmp = Path(tmpdir)
            stage_cache = StageCache(
                tmp / 'cancel_cache',
                audit=audit,
                console=Console('场景', line_sink=lines.append, quiet=False),
            )
            with self.assertRaises(OperationCancelled):
                with stage_cache.stage('lens_video', 'front 镜头视频', {'k': 1}, tmp / 'cancel_work', roots=('front.mp4',)):
                    raise OperationCancelled('准备镜头视频（front） 已取消')
        self.assertEqual(stage_cache.timings[-1]['status'], 'cancelled')
        self.assertEqual(stderr_buf.getvalue(), '')
        self.assertTrue(any('[取消]' in line for line in lines))
        self.assertFalse(any('[失败]' in line for line in lines))
        self.assertEqual(audit.snapshot()[-1]['status'], 'skipped')

        # Forward-FOV filter in select_tag_observations drops >=85 deg corner detections when model is provided.
        detections = self.helper.detections['left']
        raw_corners = detections.corners_half_px.copy()
        raw_corners[0] = np.array([[245., 245.], [260., 245.], [260., 260.], [245., 260.]])  # crop [5..20, 5..20] -> >95 deg
        with_corner = replace(detections, corners_half_px=raw_corners)
        offset_ns = self.inputs.recordings['left'].camera.measurements['rear']['cam_time_offset_ns']
        board = poster_layout.load()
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
            {'poster_vio.keyframes.maximum_dt_s': 0.})) for item in changed)
        dense = solve_joint_poster_imu(request.problem(), dense_arms, seed)
        self.assertEqual(sparse.quality.status, 'solved')
        for item in changed:
            recovery = sparse.arm_evidence[item.arm]['keyframes']
            self.assertGreater(recovery['recovered_nodes'], 60)
            self.assertLess(recovery['global_nodes'], len(item.times_s) // 2)
            np.testing.assert_allclose(sparse.trajectories[item.arm], dense.trajectories[item.arm], atol=2e-5)
            np.testing.assert_allclose(sparse.trajectories[item.arm], truths[item.arm], atol=2e-5)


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
        params = PosterParameters(
            PosterDetectionParameters(12., 3, 8.),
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
            build_arm_inertial, _point_key, graph_indices, graph_input,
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
            parameters=SimpleNamespace(poster=SimpleNamespace(
                acceptance=SimpleNamespace(maximum_reprojection_rms_px=5.0))),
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
        from umi.reconstruction.backends.poster_vio.constraints.graph import board_pose_prior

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
        bprior = board_pose_prior(np.eye(4), arm_in.gravity_m_s2, False)
        cache = {'left': build_arm_inertial(graph_input(arm_in, gnodes['left']), InertialGraphKeys(0))}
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
            install.clear_capabilities_cache()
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


class PosterVioReviewHardeningTests(unittest.TestCase):
    """Regressions for review items 08, 10, and 11."""

    def test_tag_holdout_culls_corroborated_pixel_blur_but_rejects_trajectory_node_jump(self):
        with PosterVioWorkspace() as ws:
            ws.inputs.episode.scene.parameters = ws.inputs.episode.scene.parameters.with_overrides(
                {'poster_vio.holdout.stride': 2}
            )
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(ws.inputs))
            solved = solve_joint_poster_imu(request.problem(), arms, seed)
            left = arms[0]
            held_rows = np.flatnonzero(left.tag_holdout_mask)
            target_node = int(left.tag_indices[held_rows[0]])
            node_rows = held_rows[left.tag_indices[held_rows] == target_node]

            # Case 1: Genuine pixel blur outlier (trajectory continuous) -> culled with full raw audit saved.
            blur_pixels = left.pixels.copy()
            blur_pixels[node_rows] += [35.0, -25.0]
            blurred = replace(left, observation=replace(left.observation, tag_corners_px=blur_pixels))
            ho_blur, failed_blur, _ = observation_quality.evaluate_tag_holdout(blurred, solved)
            self.assertFalse(failed_blur)
            self.assertEqual(ho_blur['status'], 'passed')
            self.assertEqual(ho_blur['motion_blur_outliers_removed'], len(node_rows))
            self.assertGreater(ho_blur['raw_whitened_rms_px'], ho_blur['maximum_rms_px'])
            self.assertLessEqual(ho_blur['whitened_rms_px'], ho_blur['maximum_rms_px'])
            self.assertEqual(ho_blur['motion_blur_culled_nodes'], [target_node])
            self.assertIn(target_node, ho_blur['frame_peak_whitened_px'])
            self.assertGreater(ho_blur['motion_blur_culled_fraction'], 0.0)

            # Case 2: Raw pixels intact, solved trajectory node shifted +100 mm along X -> MUST NOT cull as blur!
            bad_traj = solved.trajectories[left.arm].copy()
            bad_traj[target_node, 0, 3] += 0.100
            shifted_solved = replace(solved, trajectories={**solved.trajectories, left.arm: bad_traj})
            ho_shift, failed_shift, _ = observation_quality.evaluate_tag_holdout(left, shifted_solved)
            self.assertTrue(failed_shift)
            self.assertEqual(ho_shift['status'], 'rejected')
            self.assertEqual(ho_shift['motion_blur_outliers_removed'], 0)
            self.assertEqual(ho_shift['blur_cull_blocked_reason'], 'trajectory_discontinuity_detected')
            self.assertTrue(ho_shift['needs_review'])

    def test_cross_arm_support_is_published_in_direct_cross_and_combined_columns(self):
        import csv
        from umi.reconstruction.estimation.constraint_quality import maximum_support_gap, position_support
        from umi.solve.take import publish

        times = np.arange(5, dtype=float)  # 0, 1, 2, 3, 4 s
        visual = np.array([True, False, False, False, True])
        poster = dict(
            status='fused',
            observation_video_times_s=[0.0, 4.0],
            position_support_video_times_s=[0.0, 4.0],
            cross_position_support_video_times_s=[2.0],
        )
        sup = position_support(times, visual, poster)
        np.testing.assert_array_equal(sup['direct_position_supported'], [True, False, False, False, True])
        np.testing.assert_array_equal(sup['cross_position_supported'], [False, False, True, False, False])
        np.testing.assert_array_equal(sup['position_supported'], [True, False, True, False, True])

        gap = maximum_support_gap(times, visual, np.array([0.0, 2.0, 4.0]))
        self.assertAlmostEqual(gap, 2.0)

        with PosterVioWorkspace() as ws:
            video_t = ws.inputs.recordings['left'].video_times_s
            rec = SimpleNamespace(
                parameters=SimpleNamespace(video=SimpleNamespace(frame_step=2)),
                source_frame_start=0,
                video_times_s=video_t,
            )
            n_frames = len(video_t)
            direct_t = [float(video_t[0]), float(video_t[-1])]
            cross_t = [float(video_t[n_frames // 2])]
            env_poster = dict(
                status='fused',
                observation_video_times_s=direct_t,
                position_support_video_times_s=direct_t,
                cross_position_support_video_times_s=cross_t,
            )
            fake_result = SimpleNamespace(
                tracked=np.zeros(n_frames, dtype=bool),
                front_tracked=np.zeros(n_frames, dtype=bool),
                evidence=dict(environment_poster=env_poster, frame_provenance=[]),
            )
            with tempfile.TemporaryDirectory() as tmp:
                out_csv = Path(tmp) / 'frames.csv'
                publish._write_frame_provenance(out_csv, rec, fake_result, video_t, position_support(video_t, fake_result.tracked, env_poster))
                with out_csv.open(encoding='utf-8', newline='') as fh:
                    rows = list(csv.DictReader(fh))
                self.assertIn('direct_position_supported', rows[0])
                self.assertIn('cross_position_supported', rows[0])
                self.assertIn('position_supported', rows[0])
                mid = rows[n_frames // 2]
                self.assertEqual(mid['direct_position_supported'], '0')
                self.assertEqual(mid['cross_position_supported'], '1')
                self.assertEqual(mid['position_supported'], '1')
                self.assertEqual(mid['position_source'], 'cross_arm')

    def test_execute_task_raises_latest_error_across_no_upgrade_upgrade_and_bridge_paths(self):
        from umi.reconstruction.backends import PosterVioQualityError

        with PosterVioWorkspace() as ws:
            fake_inputs = vio_input(ws.inputs)
            req, arms, seed = poster_vio_inputs.prepare_task_inputs(fake_inputs)
            err_one = PosterVioQualityError('one', rejection_quality={'step': 1})
            err_two = PosterVioQualityError('two', rejection_quality={'step': 2})
            err_three = PosterVioQualityError('three', rejection_quality={'step': 3})

            # Path 1: no upgrade, no bridge -> raises err_one
            with patch.object(poster_vio, 'prepare_task_inputs', return_value=(req, arms, seed)), \
                 patch.object(poster_vio, '_solve_task', side_effect=[err_one]), \
                 patch.object(poster_vio, 'upgrade_flow_backend_on_rejection', return_value=None), \
                 patch.object(poster_vio, 'augment_front_bridge', return_value=None), \
                 self.assertRaises(PosterVioQualityError) as ctx1:
                poster_vio.execute_task(fake_inputs)
            self.assertIs(ctx1.exception, err_one)
            self.assertEqual([f['stage'] for f in ctx1.exception.attempt_failures], ['initial'])

            # Path 2: upgrade fails with err_two, no bridge -> raises err_two (NOT err_one!)
            with patch.object(poster_vio, 'prepare_task_inputs', return_value=(req, arms, seed)), \
                 patch.object(poster_vio, '_solve_task', side_effect=[err_one, err_two]), \
                 patch.object(poster_vio, 'upgrade_flow_backend_on_rejection', return_value=(req, arms)), \
                 patch.object(poster_vio, 'augment_front_bridge', return_value=None) as bridge_mock, \
                 self.assertRaises(PosterVioQualityError) as ctx2:
                poster_vio.execute_task(fake_inputs)
            self.assertEqual(bridge_mock.call_args.kwargs['initial_error'], 'two')
            self.assertIs(ctx2.exception, err_two)
            self.assertEqual([f['error'] for f in ctx2.exception.attempt_failures], ['one', 'two'])

            # Path 3: upgrade fails with err_two AND bridge fails with err_three -> raises err_three
            err_two_fresh = PosterVioQualityError('two', rejection_quality={'step': 2})
            with patch.object(poster_vio, 'prepare_task_inputs', return_value=(req, arms, seed)), \
                 patch.object(poster_vio, '_solve_task', side_effect=[err_one, err_two_fresh, err_three]), \
                 patch.object(poster_vio, 'upgrade_flow_backend_on_rejection', return_value=(req, arms)), \
                 patch.object(poster_vio, 'augment_front_bridge', return_value=(req, arms)), \
                 self.assertRaises(PosterVioQualityError) as ctx3:
                poster_vio.execute_task(fake_inputs)
            self.assertIs(ctx3.exception, err_three)
            self.assertEqual([f['error'] for f in ctx3.exception.attempt_failures], ['one', 'two', 'three'])

    def test_position_support_rejection_attaches_evidence_and_marks_quality_rejected(self):
        from umi.reconstruction.backends.poster_vio import recovery, task as vio_task

        with PosterVioWorkspace() as ws:
            inputs = vio_input(ws.inputs)
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(inputs)
            arm = arms[0]
            solved = solve_joint_poster_imu(request.problem(), arms, seed)
            evidence = solved.arm_evidence[arm.arm]
            support = evidence['position_support']
            for frame in support['frames']:
                if 0.5 < frame['video_time_s'] < 1.55:
                    frame['position_supported'] = False
            support['supported_frames'] = sum(f['position_supported'] for f in support['frames'])
            strict_params = inputs.parameters.with_overrides({'poster_vio.maximum_position_support_gap_s': 0.9})
            strict_inputs = replace(inputs, parameters=strict_params)
            offset = inputs.recordings[arm.arm].camera.measurements['front']['cam_time_offset_ns'] * 1e-9

            with self.assertRaises(vio_task.PosterVioQualityError) as ctx:
                vio_task._arm_trajectory(strict_inputs, arm, solved, request, np.eye(4), np.array([]))
            rejection = ctx.exception.rejection_quality
            self.assertIsNotNone(rejection)
            self.assertEqual(rejection['graph_status'], 'solved')
            self.assertEqual(rejection['acceptance_status'], 'rejected')
            self.assertEqual(rejection['quality']['status'], 'rejected')
            arm_record = rejection['arms'][arm.arm]
            self.assertEqual(arm_record['position_support_time_reference'], 'video_time_s')
            self.assertEqual(arm_record['acceptance_status'], 'rejected')
            self.assertGreater(arm_record['maximum_position_support_gap_s'], 0.9)
            self.assertEqual(len(arm_record['longest_gap_imu_interval_s']), 2)
            windows_from_err = recovery.arm_bridge_windows(
                arm, offset, arm_record, None, min_gap_s=0.8, margin_s=1.5,
            )
            windows_from_direct = recovery.arm_bridge_windows(
                arm, offset, evidence, None, min_gap_s=0.8, margin_s=1.5,
            )
            self.assertTrue(windows_from_err)
            self.assertEqual(windows_from_err, windows_from_direct)

            # _validated_solution must also persist rejected acceptance_status into quality.json.
            quality_path = strict_inputs.directory / 'poster_vio' / 'quality.json'
            with patch.object(vio_task, '_run_solver', return_value=solved), \
                 self.assertRaises(vio_task.PosterVioQualityError) as ctx_sol:
                vio_task._validated_solution(
                    strict_inputs, request, request.problem(), arms, seed, quality_path,
                    sheet_size_m=vio_task.load_board(strict_inputs.tag_layout).sheet_size_m,
                )
            persisted = json.loads(quality_path.read_text(encoding='utf-8'))
            self.assertEqual(persisted['graph_status'], 'solved')
            self.assertEqual(persisted['acceptance_status'], 'rejected')
            self.assertEqual(persisted['quality']['status'], 'rejected')
            self.assertEqual(ctx_sol.exception.rejection_quality['acceptance_status'], 'rejected')

    def test_sampled_holdout_selection_avoids_phase_collision_across_sampling_matrix(self):
        from umi.reconstruction.backends.poster_vio import initialize, task as vio_task

        params = load_reconstruction()
        for fps, interval in ((30, 0.10), (30, 0.15), (50, 0.10), (60, 0.10)):
            times = np.repeat(np.round(np.arange(10 * fps) / fps, 9), 3)
            sampled, held = initialize.select_sampled_holdout_frames(times, params, interval)
            held_frames = int(np.count_nonzero(held & sampled) // 3)
            with self.subTest(fps=fps, interval=interval):
                self.assertGreaterEqual(held_frames, 10)
                self.assertTrue(np.all(sampled[held]))

        # Verify holdout validation summary accurately tracks enabled vs active/insufficient arms.
        summary = vio_task._holdout_validation_summary({
            'left': {'holdout': {'enabled': True, 'active': True, 'status': 'passed'}},
            'right': {'holdout': {'enabled': True, 'active': False, 'status': 'insufficient_evidence'}},
        })
        self.assertEqual(summary['enabled_arms'], ['left', 'right'])
        self.assertEqual(summary['active_arms'], ['left'])
        self.assertEqual(summary['insufficient_arms'], ['right'])
        self.assertAlmostEqual(summary['active_rate'], 0.5)




