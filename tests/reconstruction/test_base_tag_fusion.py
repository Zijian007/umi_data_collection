"""海报 VIO 的前端、初始化、优化和工作流。"""

from __future__ import annotations

from tests.fakes.poster_vio import solve_joint_poster_imu
from tests.fakes.scene_workspace import PosterVioWorkspace, vio_input
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import gtsam
import numpy as np
from scipy.spatial.transform import Rotation
from umi.core.frame import MAX_FISHEYE_RADIUS_HALF_PX
from umi.config.parameter_models import PosterDetectionParameters
from umi.devices.x3.factory_geometry import Kb4Model
from umi.perception.poster import detection, geometry
from umi.perception.poster import layout as poster_layout
from umi.perception.poster.geometry import project_observations
from umi.reconstruction.backends.poster_vio.observations import quality as observation_quality
from umi.reconstruction.backends.poster_vio.observations import selection as observation_selection
from umi.reconstruction.backends.poster_vio.constraints import base_tag as base_tags
from umi.reconstruction.backends.poster_vio.constraints import graph
from umi.reconstruction.backends.poster_vio import assets as vio_assets
from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
from umi.reconstruction.backends.poster_vio import task as poster_vio
from umi.reconstruction.backends.poster_vio.track import FeatureCameraInput
from umi.reconstruction.backends.poster_vio.models import validate_problem
from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_batch
from umi.reconstruction.estimation import poster_factors as factors
from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations
from umi.scene.episode.inputs import detections as measurements
from umi.config.reconstruction import load_reconstruction
from umi.scene.collection.kit import gripper_paths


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
        parsed = gripper_paths({'flange_camera': '/tmp/flange_camera.json', 'base_tag': {'id': 2, 'size_mm': 20}})
        self.assertEqual(parsed['base_tag']['size_mm'], 20.)
        for size in (True, 0., -1., float('nan'), float('inf')):
            with self.subTest(size=size), self.assertRaises(ValueError):
                gripper_paths({'flange_camera': '/tmp/flange_camera.json', 'base_tag': {'id': 2, 'size_mm': size}})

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
        helper = self.enterContext(PosterVioWorkspace())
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
            {'base_tag.cross_maximum_translation_correction_m': 1e-6})) for item in arms)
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
        return self._build_production_fixture(
            self,
            pairs=pairs,
            self_frames=self_frames,
            cross_frames=cross_frames,
            single=single,
            outside_only=outside_only,
            poster_gap_arms=poster_gap_arms,
        )

    @staticmethod
    def _build_production_fixture(owner, *, pairs=(), self_frames=None, cross_frames=None,
                                single=False, outside_only=False, poster_gap_arms=()):
        from umi.perception.poster import geometry
        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
        helper = owner.enterContext(PosterVioWorkspace())
        if single:
            helper.inputs.episode.expected_arms = ('left',)
            helper.inputs.recordings.pop('right')
        if poster_gap_arms:
            times = np.round(np.arange(.1, 5.91, .06), 6)
            imu_times = np.linspace(0., 6., 3001)
            imu = np.column_stack((imu_times, np.zeros((len(imu_times), 5)), np.full(len(imu_times), 9.81)))
            board = poster_layout.load()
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
              patch.object(base_tags, 'estimate_cross_tag_extrinsic', side_effect=ValueError('invalid mount'))):
            result = poster_vio.execute_task(vio_input(helper.inputs))

        self.assertEqual(set(result.trajectories), {'left', 'right'})
        frozen = json.loads((helper.inputs.directory / 'poster_vio/inputs.json').read_text())
        self.assertEqual(frozen['diagnostics']['left']['base_tag_mount_status'], 'no_cross_camera_observations')
        self.assertEqual(frozen['diagnostics']['right']['base_tag_mount_status'], 'skipped')
        evidence = frozen['diagnostics']['right']['base_tag_mount_evidence']
        self.assertEqual(evidence['status'], 'skipped')
        self.assertEqual(evidence['reason'], 'invalid mount')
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
        with patch.object(detection, 'cached', side_effect=detect):
            request, arms, seed = poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))
        frozen = json.loads((helper.inputs.directory / 'poster_vio/inputs.json').read_text())
        self.assertEqual(frozen['diagnostics']['right']['base_tag_mount_status'], 'skipped')
        self.assertIn('双端海报', frozen['diagnostics']['right']['base_tag_mount_evidence']['reason'])
        result = solve_joint_poster_imu(request.problem(), arms, seed)
        self.assertEqual(result.quality.status, 'solved')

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
        scene_params = load_reconstruction().poster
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
        with patch.object(detection, 'cached', side_effect=detect):
            request, arms, _ = poster_vio_inputs.prepare_task_inputs(vio_input(helper.inputs))
        frozen = json.loads((helper.inputs.directory / 'poster_vio/inputs.json').read_text())
        self.assertEqual(frozen['diagnostics']['right']['base_tag_mount_status'], 'skipped')
        evidence = frozen['diagnostics']['right']['base_tag_mount_evidence']
        self.assertEqual(evidence['status'], 'skipped')
        self.assertEqual(evidence['anchored_cross_frames'], 2)
        for item in arms:
            self.assertNotIn('right', item.observation.base_tag_target_arms)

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
                'base_tag.calibrated_prior_rotation_sigma_rad': 0.5,
                'base_tag.calibrated_prior_translation_sigma_m': 0.05,
                'base_tag.calibrated_maximum_rotation_correction_deg': 5.0,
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
            parameters=SimpleNamespace(poster=SimpleNamespace(
                detection=PosterDetectionParameters(12., 3, 11.))),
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
            self.assertEqual(settings.max_radius_half_px, MAX_FISHEYE_RADIUS_HALF_PX)
            self.assertEqual(settings.minimum_decision_margin, 11.)
            self.assertEqual(call.kwargs['stage'], 'base_tags')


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
        self.assertAlmostEqual(s0, params.base_tag.cross_reproj_sigma_px)
        expected_fast = np.hypot(s0, params.base_tag.cross_gyro_sigma_px_per_rad_s * 6.0)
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
        base_left = fusion.fuse(times_left, imu, obs_left, T_cam_imu, params.fusion, params.zupt, params)
        base_right = fusion.fuse(times_right, imu, obs_right, T_cam_imu, params.fusion, params.zupt, params)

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
            times_right, imu, obs_right_occ, T_cam_imu, params.fusion, params.zupt, params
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
        params_no_pregate = params.with_overrides({'base_tag.maximum_single_tag_rms_px': 0.0})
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

        # 1. ORB localization cache key ignores base_tag, base_tag_extrinsic, flange_camera, and (on front) rear.
        cam_before = SimpleNamespace(
            trajectory_identity=lambda: dict(
                serial='CAM_01',
                assets={'front': 'sha_f', 'mask': 'sha_m', 'flange_camera': 'sha_flange_v1', 'rear': 'sha_r1'},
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
                    'flange_camera': 'sha_flange_v2',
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
                options=params.scene_map,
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

        from umi.reconstruction.backends.poster_vio import constants as vio_constants
        default_params = load_reconstruction()
        self.assertFalse(default_params.poster_vio.frontend.use_front_natural)
        self.assertAlmostEqual(vio_constants.MINIMUM_LANDMARK_DEPTH_M, 0.15)
        self.assertAlmostEqual(vio_constants.MINIMUM_PARALLAX_DEG, 0.5)

        # 1. Default use_front_natural=False tracks only rear and does not require front hand mask.
        fixture = self.enterContext(PosterVioWorkspace())
        fixture.inputs.episode.scene.parameters = fixture.inputs.episode.scene.parameters.with_overrides(
            {'poster_vio.frontend.use_front_natural': default_params.poster_vio.frontend.use_front_natural}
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
            maximum_track_length=40, parameters=default_params.poster_vio,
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

        # 4. Single behind-camera (invalid) natural holdout point within 15% budget is vetted out,
        # while excessive invalid projections still reject.
        behind_cam_pt = T_w_c[0, :3, :3] @ np.array([0.0, 0.0, -0.5]) + T_w_c[0, :3, 3]
        landmarks_one_invalid = {**landmarks, ('rear', 0): behind_cam_pt}
        ev_inv_ok, failed_inv_ok, _ = observation_quality.evaluate_natural_holdout(
            replace(item, observation=replace(item.observation, natural_tracks=tuple(synth_tracks))),
            solved, lambda cam, tid: landmarks_one_invalid.get((cam, tid)), np.eye(4),
        )
        self.assertFalse(failed_inv_ok)
        self.assertEqual(ev_inv_ok['status'], 'passed')
        self.assertEqual(ev_inv_ok['invalid_depth_observations'], 0)
        self.assertEqual(ev_inv_ok['raw_invalid_depth_observations'], 1)
        landmarks_many_invalid = {**landmarks, **{('rear', k): behind_cam_pt for k in range(2)}}
        ev_inv_bad, failed_inv_bad, _ = observation_quality.evaluate_natural_holdout(
            replace(item, observation=replace(item.observation, natural_tracks=tuple(synth_tracks))),
            solved, lambda cam, tid: landmarks_many_invalid.get((cam, tid)), np.eye(4),
        )
        self.assertTrue(failed_inv_bad)
        self.assertEqual(ev_inv_bad['status'], 'rejected')
        self.assertEqual(ev_inv_bad['invalid_depth_observations'], 2)

    def test_front_purification_cauchy_and_window_bridge_fallback(self):
        from umi.config.reconstruction import load_reconstruction
        from umi.devices.x3.factory_geometry import Kb4Model
        from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_batch
        from umi.reconstruction.backends.poster_vio.recovery import merge_imu_windows

        # 1. Window merging expands by margin and merges overlapping blind-spot intervals.
        merged = merge_imu_windows([(2.5, 4.8), (5.5, 6.2)], 0.0, 9.0, 1.5)
        self.assertEqual(merged, [(1.0, 7.7)])

        # 2. should_purify_front rejects camera-attached (carried object) and sliding-object tracks while keeping static landmarks.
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
                                minimum_depth_m=0.15, maximum_depth_m=6.0, should_purify_front=True)
        self.assertTrue(np.isfinite(tri[0]).all())
        np.testing.assert_allclose(tri[0], static_pt, atol=1e-4)
        self.assertFalse(np.isfinite(tri[1]).all())
        self.assertFalse(np.isfinite(tri[2]).all())

        # 3. Tier 2 window bridging rescues a >2.0s rear blind-spot gap using front natural tracks.
        helper, _, detect = BaseTagWorkflowTests._build_production_fixture(
            self,
            pairs=(('left', 'right'), ('right', 'left')),
            self_frames={'left': 0, 'right': 0},
            poster_gap_arms=('left', 'right'),
        )
        default_params = load_reconstruction()
        helper.inputs.episode.scene.parameters = helper.inputs.episode.scene.parameters.with_overrides({
            'poster_vio.frontend.use_front_natural': False,
            'poster_vio.frontend.front_natural_fallback': True,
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


