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


class IndependentPosterTests(unittest.TestCase):
    def solve(self, inputs, parameters, *, tag_fusion_enabled=True):
        return fusion_solver.solve(inputs, parameters, tag_fusion_enabled=tag_fusion_enabled, log=lambda *a, **k: None)

    def fragmented_front(self):
        inputs, parameters = independent_poster_fixture(tuple(poster_layout.load().ids))
        front = {k: observation for k, observation in inputs.observations['front'].items() if k % 18 < 15}
        maps = {k: 'one-map' for k in front}
        return replace(inputs, observations=dict(front=front, rear={}), map_ids=dict(front=maps, rear={})), parameters

    def test_poster_initializes_fragments_and_recovers_the_shared_map_scale(self):
        from umi.reconstruction.estimation.fusion.alignment import AlignmentError, align_recording

        inputs, parameters = self.fragmented_front()
        with self.assertRaises(AlignmentError):
            align_recording(inputs, parameters, log=lambda *a, **k: None)
        result = self.solve(inputs, parameters)
        self.assertEqual(result.evidence['init_lens'], 'poster')
        self.assertEqual(result.evidence['poster_initialization']['status'], 'accepted')
        self.assertEqual(result.evidence['environment_poster']['status'], 'fused')
        self.assertGreater(result.evidence['obs']['front'], 0)
        self.assertEqual(result.evidence['segments']['front'], 1)
        self.assertAlmostEqual(result.evidence['seg_scale_range']['front'][1], 2.3, delta=.03)
        np.testing.assert_array_equal(result.video_times_s, inputs.video_times_s)
        self.assertTrue(np.isfinite(result.T_world_imu).all())

    def test_poster_initialization_drops_drifted_same_map_chain_without_polluting_scale_initial(self):
        from scipy.spatial.transform import Rotation

        inputs, parameters = self.fragmented_front()
        front = {
            k: ((pos * (1.0 + 0.4 * k) + np.array([.03 * k, -.02 * k, .01 * k]),
                 Rotation.from_euler('xyz', [0.8 * k, -0.5 * k, 0.4 * k], degrees=True).as_matrix() @ rot)
                if k < 15 else (pos, rot))
            for k, (pos, rot) in inputs.observations['front'].items()
        }
        corrupted = replace(inputs, observations=dict(front=front, rear={}))
        result = self.solve(corrupted, parameters)
        self.assertEqual(result.evidence['init_lens'], 'poster')
        self.assertEqual(result.evidence['segments']['front'], 1)
        self.assertAlmostEqual(result.evidence['seg_scale_range']['front'][1], 2.3, delta=.05)
        scale_check = result.evidence['scale_consistency']
        self.assertEqual(scale_check['status'], 'valid')
        self.assertLess(scale_check['maximum_change_ratio'], 1.1)
        gates = {tuple(g['chain']): g['kind'] for g in result.evidence['gates']}
        self.assertEqual(gates[(0, 14)], 'dropped')

    def test_poster_initialization_rejects_short_coverage_and_conflicting_imu(self):
        from umi.reconstruction.estimation.fusion.alignment import AlignmentError

        inputs, parameters = self.fragmented_front()
        tags = inputs.poster.observations
        short = replace(tags, usable=tags.usable & (tags.video_times_s[tags.sample_indices] < 1.))
        imu = inputs.imu_video_clock.copy()
        imu[:, 1:4] *= -6
        tests = [(replace(inputs, poster=replace(inputs.poster, observations=short)), '位置观测缺口'),
                 (replace(inputs, imu_video_clock=imu), '三帧窗口不足')]
        for bad, reason in tests:
            with self.subTest(reason=reason):
                with self.assertRaises(AlignmentError) as failure:
                    self.solve(bad, parameters)
                evidence = failure.exception.diagnostics['poster_initialization']
                self.assertEqual(evidence['status'], 'rejected')
                self.assertIn(reason, evidence['reason'])
                json.dumps(failure.exception.diagnostics, allow_nan=False)

    def test_poster_only_support_passes_without_an_unestimated_map_scale(self):
        from umi.reconstruction.local_orb.fusion_io import write_solution
        from umi.reconstruction.estimation.models import FusionArtifacts
        from umi.reconstruction.local_orb.attempts import assess_try

        inputs, parameters = self.fragmented_front()
        inputs = replace(inputs, observations=dict(front={}, rear={}), map_ids=dict(front={}, rear={}))
        result = self.solve(inputs, parameters)
        self.assertEqual(result.evidence['init_lens'], 'poster')
        self.assertEqual(result.evidence['chains']['front'], [])
        self.assertEqual(result.evidence['scale_consistency']['status'], 'unavailable')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            output = write_solution(result, path)
            artifacts = FusionArtifacts(path/'traj_tum.txt', path/'fuse_info.json', output)
            quality = assess_try(artifacts, parameters.segment_engine.retry, parameters.poster,
                                 tag_fusion_enabled=True)
            self.assertEqual(quality['coverage_basis'], 'visual_and_poster')
            self.assertTrue(quality['usable'])
            self.assertFalse(quality['suspicious'])
            retry = replace(parameters.segment_engine.retry, use_poster_position_support=False)
            self.assertFalse(assess_try(artifacts, retry, parameters.poster, tag_fusion_enabled=True)['usable'])

    def test_clock_shift_requires_independent_rear_confirmation_and_imu_coverage(self):
        from umi.core.frame import FPS_SRC
        from umi.reconstruction.estimation.fusion.clock_check import correct_recording_clock

        inputs, params = independent_poster_fixture(tag_ids=(12, 18, 40, 48, 74, 88))
        env = params.poster
        for sign in (-1, 1):
            imu = inputs.imu_video_clock.copy()
            imu[:, 0] += sign / FPS_SRC
            shifted = replace(inputs, imu_video_clock=imu)
            corrected, report = correct_recording_clock(shifted, env)
            self.assertEqual(report['decision']['applied_imu_timestamp_shift_ns'], round(-sign*1e9/FPS_SRC))
            np.testing.assert_allclose(corrected.imu_video_clock, inputs.imu_video_clock, rtol=0, atol=1e-9)
            np.testing.assert_array_equal(shifted.imu_video_clock[:, 1:], inputs.imu_video_clock[:, 1:])
            self.assertIs(corrected.video_times_s, inputs.video_times_s)
        # Rear observations now agree with the shifted gyro, while the front requests a correction.
        rear = shifted.poster
        conflict = replace(shifted, poster=replace(rear, measured=dict(rear.measured,
            cam_time_offset_ns=rear.measured['cam_time_offset_ns'] + round(1e9/FPS_SRC))))
        kept, report = correct_recording_clock(conflict, env)
        self.assertIs(kept, conflict)
        self.assertEqual(report['decision']['reason'], 'rear_does_not_confirm_shift')
        trimmed = replace(shifted, imu_video_clock=imu[imu[:, 0] <= inputs.video_times_s[-1]+.001])
        kept, report = correct_recording_clock(trimmed, env)
        self.assertIs(kept, trimmed)
        self.assertEqual(report['decision']['reason'], 'shift_exceeds_imu_coverage')
        kept, report = correct_recording_clock(inputs, env)
        self.assertIs(kept, inputs)
        self.assertEqual(report['decision']['applied_imu_timestamp_shift_ns'], 0)

    def test_clock_keeps_calibration_for_changing_lag_or_larger_than_one_frame(self):
        from umi.core.frame import FPS_SRC
        from umi.reconstruction.estimation.fusion.clock_check import correct_recording_clock

        inputs, params = independent_poster_fixture()
        for shifts, reason in [(np.where(inputs.imu_video_clock[:, 0] < 4., -1., 1.), 'front_does_not_confirm_shift'),
                               (1.7, 'front_lag_outside_one_frame_hypothesis')]:
            imu = inputs.imu_video_clock.copy()
            imu[:, 0] += shifts / FPS_SRC
            shifted = replace(inputs, imu_video_clock=imu)
            kept, report = correct_recording_clock(shifted, params.poster)
            self.assertIs(kept, shifted)
            self.assertEqual(report['decision']['reason'], reason)

    def test_joint_native_graph_preserves_timeline_and_optimizes_scale(self):
        inputs,parameters = independent_poster_fixture()
        result = self.solve(inputs,parameters)
        evidence = result.evidence['environment_poster']
        self.assertEqual(result.evidence['init_lens'], 'front')
        self.assertNotIn('poster_initialization', result.evidence)
        self.assertEqual(evidence['status'],'fused')
        self.assertGreater(evidence['added_nodes'],0)
        self.assertEqual(evidence['frames'],len(inputs.poster.observations.video_times_s))
        np.testing.assert_array_equal(result.video_times_s,inputs.video_times_s)
        self.assertTrue(np.isfinite(result.T_world_imu).all())
        self.assertLess(evidence['final_reprojection_rms_px'],evidence['initial_reprojection_rms_px'])
        self.assertGreater(len(result.segments),0)
        self.assertEqual(evidence['map_scale'],'joint_segment_variables')
        self.assertAlmostEqual(evidence['first_video_clock_time_s'],inputs.poster.observations.video_times_s[0]+.013)

    def test_empty_and_diagnostics_keep_baseline_poses_exact(self):
        inputs, parameters = independent_poster_fixture()
        baseline = self.solve(replace(inputs, poster=None), parameters, tag_fusion_enabled=False)
        diagnosed = self.solve(inputs, parameters, tag_fusion_enabled=False)
        self.assertEqual(diagnosed.evidence['environment_poster']['status'], 'diagnostics_only')
        np.testing.assert_array_equal(diagnosed.T_world_imu, baseline.T_world_imu)
        detections = replace(inputs.poster.observations, usable=np.zeros(len(inputs.poster.observations.usable), bool))
        empty = self.solve(replace(inputs, poster=replace(inputs.poster, observations=detections)), parameters)
        np.testing.assert_array_equal(empty.T_world_imu, baseline.T_world_imu)
        self.assertEqual(empty.evidence['environment_poster']['status'], 'insufficient_observations')

    def test_fixed_rear_rotation_and_correction_limit_use_the_shared_factors(self):
        from umi.core.geometry import imu_from_camera
        inputs, parameters = independent_poster_fixture()
        fixed = parameters.with_overrides({'poster.rear_rotation_refinement.enabled': False})
        evidence = self.solve(inputs, fixed).evidence['environment_poster']
        np.testing.assert_array_equal(evidence['T_rear_camera_imu_optimized'], np.linalg.inv(imu_from_camera(inputs.poster.measured)))
        self.assertEqual(evidence['rear_rotation_correction_deg'], 0.)
        limited = parameters.with_overrides({'poster.rear_rotation_refinement.maximum_correction_deg': 1e-8})
        with self.assertRaisesRegex(poster_pose.PosterGeometryError, '旋转修正超限'):
            self.solve(inputs, limited)

    def test_warm_start_tracks_renumbered_exposures_and_preserves_new_seeds(self):
        import gtsam
        from gtsam.symbol_shorthand import B, V, X

        def states(times):
            values = gtsam.Values()
            for k, t in times.items():
                xyz = np.full(3, t)
                values.insert(X(k), gtsam.Pose3(gtsam.Rot3(), xyz))
                values.insert(V(k), xyz)
                values.insert(B(k), gtsam.imuBias.ConstantBias(xyz, xyz))
            return values

        old_times = {0: 0., 8: .12, 9: .24}
        new_times = {0: 0., 8: .24, 9: .36}
        old = states(old_times)
        initial = states({k: -1. for k in new_times})
        old.insert(fusion_poster.BOARD_KEY, gtsam.Pose3(gtsam.Rot3(), np.ones(3)))
        initial.insert(fusion_poster.BOARD_KEY, gtsam.Pose3())
        fusion_poster.PosterWarmStart(old, old_times).apply(initial, new_times)
        for k, expected in [(0, 0.), (8, .24), (9, -1.)]:
            np.testing.assert_allclose(initial.atPose3(X(k)).translation(), expected)
            np.testing.assert_allclose(initial.atVector(V(k)), expected)
            np.testing.assert_allclose(initial.atConstantBias(B(k)).accelerometer(), expected)
        np.testing.assert_array_equal(initial.atPose3(fusion_poster.BOARD_KEY).translation(), np.ones(3))

    def test_post_solve_cull_reuses_the_initialization_and_keeps_one_budget(self):
        inputs, parameters = independent_poster_fixture()
        corners = inputs.poster.observations.corners_half_px.copy()
        corners[0] += [25., 0.]
        inputs = replace(inputs, poster=replace(inputs.poster,
            observations=replace(inputs.poster.observations, corners_half_px=corners)))
        original = fusion_poster.isolated_cull
        calls = []

        def skip_seed_once(*args, **kwargs):
            calls.append(None)
            return False if len(calls) == 1 else original(*args, **kwargs)

        with patch.object(fusion_poster, 'isolated_cull', side_effect=skip_seed_once), \
                patch.object(fusion_solver, 'align_recording', wraps=fusion_solver.align_recording) as alignment:
            result = self.solve(inputs, parameters)
        self.assertEqual(alignment.call_count, 1)
        evidence = result.evidence['environment_poster']
        self.assertEqual(evidence['culled_observations'], 1)
        self.assertEqual(evidence['culling']['stage'], 'optimization')
        self.assertEqual(evidence['culling']['passes'], 1)

    def test_initial_and_post_solve_culls_use_the_original_budget_and_mask(self):
        inputs, parameters = independent_poster_fixture()
        tags = inputs.poster.observations
        corners = tags.corners_half_px.copy()
        corners[[0, -1]] += [25., 0.]
        inputs = replace(inputs, poster=replace(inputs.poster, observations=replace(tags, corners_half_px=corners)))
        original = fusion_poster.isolated_cull
        for maximum, should_pass in [(0.15, True), (0.9/len(corners), False)]:
            current = parameters.with_overrides({'poster.culling.maximum_fraction': maximum})
            initial = True
            def first_sighting_at_initialization(mask, *args, **kwargs):
                nonlocal initial
                if initial:
                    mask[1:] = False
                    initial = False
                return original(mask, *args, **kwargs)

            with self.subTest(maximum=maximum), patch.object(fusion_poster, 'isolated_cull',
                                                              side_effect=first_sighting_at_initialization):
                if should_pass:
                    evidence = self.solve(inputs, current).evidence['environment_poster']
                    audit = evidence['culling']
                    self.assertEqual(audit['passes'], 2)
                    self.assertEqual([entry['observation'] for entry in audit['removed']], [0, len(corners)-1])
                    self.assertEqual(evidence['observations'], audit['original_observations'] - 2)
                    self.assertTrue(evidence['final_checks']['positive_depth'])
                else:
                    with self.assertRaisesRegex(poster_pose.PosterGeometryError, '累计剔除') as rejected:
                        self.solve(inputs, current)
                    self.assertEqual(rejected.exception.metrics['culling']['reason'], 'count_budget')

    def test_post_solve_culls_require_progress_and_stop_at_two(self):
        inputs, parameters = independent_poster_fixture()
        measure = fusion_poster.PosterContext.measure
        for proposals, accepted in [([2, 1], True), ([2, 2], False), ([3, 2, 1], False)]:
            pending = iter(proposals)
            def propose(context, *args):
                count = next(pending, 0)
                if not count:
                    return measure(context, *args)
                mask = np.arange(len(context.selected)) < count
                audit = fusion_poster.culling_record(mask, context.selected, context.frame_ids, context.tag_ids,
                                                     context.times, context.parameters, stage='optimization')
                audit.update(pre_cull_reprojection_rms_px=1., pre_cull_reprojection_metrics={},
                             pre_cull_invalid_depth_sightings=0)
                raise fusion_poster.PosterCullRequest(audit)

            with self.subTest(proposals=proposals), patch.object(fusion_poster.PosterContext, 'measure', propose):
                if accepted:
                    audit = self.solve(inputs, parameters).evidence['environment_poster']['culling']
                    self.assertEqual([row['observation'] for row in audit['removed']], [0, 1, 2])
                    self.assertEqual([step['observations'] for step in audit['stages']], proposals)
                else:
                    with self.assertRaisesRegex(poster_pose.PosterGeometryError, '有限轮次'):
                        self.solve(inputs, parameters)

    def test_conflicting_board_rejects_and_missing_assets_cannot_silently_disable(self):
        inputs,parameters = independent_poster_fixture()
        with self.assertRaisesRegex(ValueError,'布局'):
            self.solve(replace(inputs,poster=None),parameters)
        pixels = inputs.poster.observations.corners_half_px.copy(); pixels[len(pixels)//2:] += [80.,0.]
        detections = replace(inputs.poster.observations,corners_half_px=pixels)
        with self.assertRaises(poster_pose.PosterGeometryError):
            self.solve(replace(inputs,poster=replace(inputs.poster,observations=detections)),parameters)

    def test_dual_observations_retimed_without_crossing_map_switch_or_gaps(self):
        inputs,_ = independent_poster_fixture()
        times = np.array([0.,.1,.2,.3,.4])
        rear = {k:(np.array([t+.013,0.,0.]),np.eye(3)) for k,t in enumerate(times)}
        inputs = replace(inputs,video_times_s=times,observations=dict(front={},rear=rear),map_ids=dict(front={},rear={0:'a',1:'a',2:'b',3:'b',4:'b'}))
        from umi.reconstruction.estimation.fusion.models import retime_rear
        result = retime_rear(inputs, inputs.poster.measured)
        self.assertNotIn(0,result.observations['rear'])
        self.assertNotIn(2,result.observations['rear'])
        self.assertAlmostEqual(result.observations['rear'][1][0][0],.1)
        self.assertAlmostEqual(result.observations['rear'][3][0][0],.3)


def write_camera(path, measured, *, serial='test-camera', rear=False):
    import json
    document = dict(value0=dict(T_imu_cam=[dict(zip(('px','py','pz','qx','qy','qz','qw'),[*measured['p'],*measured['q_xyzw']]))],
        intrinsics=[dict(camera_type='kb4',intrinsics={**{k:measured[k] for k in ('fx','fy','cx','cy')},**dict(zip(('k1','k2','k3','k4'),measured['k']))})],
        resolution=[[1920,1920]],cam_time_offset_ns=measured['cam_time_offset_ns']))
    if rear: document.update(kind='umi_rear_calibration',camera_serial=serial,lens='rear',validation=dict(verdict='PASS'))
    path.write_text(json.dumps(document))


class IndependentPosterPipelineTests(unittest.TestCase):
    def test_frozen_input_reaches_real_fusion_and_detects_tampering(self):
        import csv
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path

        from umi.reconstruction.local_orb import environment_assets as calibration_assets
        from umi.reconstruction.local_orb import fusion_runner
        inputs,parameters = independent_poster_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video,front,rear = root/'raw.insv',root/'front.json',root/'rear.json'
            video.write_bytes(b'synthetic container; detector mocked')
            write_camera(front,inputs.camera)
            write_camera(rear,inputs.poster.measured,rear=True)
            with patch.object(poster_detection,'detect',return_value=inputs.poster.observations):
                manifest = calibration_assets.prepare_poster(video,root/'poster',poster_layout.DEFAULT_LAYOUT,rear,parameters.poster)
            loaded = calibration_assets.load_poster(manifest)
            self.assertEqual(loaded.measured['cam_time_offset_ns'],30000000)
            frames,imu,times = root/'frames.csv',root/'imu.csv',root/'times.csv'
            with frames.open('w') as stream:
                writer = csv.writer(stream); writer.writerow('frame_idx,t,state,ok,tx,ty,tz,qx,qy,qz,qw,map'.split(','))
                for k,(p,r) in inputs.observations['front'].items():
                    writer.writerow([k,inputs.video_times_s[k],2,1,*p,*Rotation.from_matrix(r).as_quat(),'map0'])
            with imu.open('w') as stream:
                writer=csv.writer(stream);writer.writerow(['#t','wx','wy','wz','ax','ay','az'])
                for row in inputs.imu_video_clock:
                    writer.writerow([round((row[0]+1)*1e9)+17000000,*row[1:]])
            times.write_text('t_canonical_s\n'+''.join(f'{t+1:.12f}\n' for t in inputs.video_times_s))
            parameter_file=root/'parameters.json';parameter_file.write_text(json.dumps(parameters.record()))
            with redirect_stdout(io.StringIO()):
                fusion_runner.fuse(fusion_runner.FusionRequest(frames,frames,imu,17000000,(0,0,0,1),(0,0,0),root/'out',
                    front,parameter_file,times=times,poster=manifest,tag_fusion_enabled=True))
            evidence=json.loads((root/'out/fuse_info.json').read_text())
            self.assertEqual(evidence['environment_poster']['status'],'fused')
            self.assertEqual(np.loadtxt(root/'out/traj_tum.txt').shape,(len(inputs.video_times_s),8))
            (manifest.parent/'rear.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'哈希'):
                calibration_assets.load_poster(manifest)

    def test_single_arm_fallback_carries_scene_tags_to_native_engine(self):
        import json
        from types import SimpleNamespace


        from umi.reconstruction.local_orb import environment_assets as calibration_assets
        helper = self.enterContext(SceneFallbackWorkspace())
        inputs,_=independent_poster_fixture()
        helper.episode.recordings['right'].write_bytes(b'synthetic container')
        rear=helper.root/'rear.json';write_camera(rear,inputs.poster.measured,rear=True)
        helper.episode.scene.tag_layout=poster_layout.DEFAULT_LAYOUT
        helper.episode.scene.environment_tag_detection=True
        helper.episode.scene.parameters=helper.episode.scene.parameters.with_overrides({
            'scene_map.poster.tag_fusion_enabled': True})
        helper.recording=replace(helper.recording,camera=SimpleNamespace(
            files=dict(helper.recording.camera.files,rear=rear),measurements=dict(rear=inputs.poster.measured)))
        def engine(command,**kwargs):
            result=helper.engines(command,**kwargs)
            return result
        from umi.reconstruction.local_orb import fusion_runner
        def fuse(request,**kwargs):
            output = helper.engines.fuse(request,**kwargs)
            calibration_assets.load_poster(request.poster)
            self.assertTrue(request.tag_fusion_enabled)
            evidence=request.output/'fuse_info.json'
            output.evidence['environment_poster'] = dict(status='fused', actual_error='not_measured')
            evidence.write_text(json.dumps(output.evidence))
            return output
        with patch.object(poster_detection,'detect',return_value=inputs.poster.observations),patch("subprocess.run",side_effect=engine),patch.object(fusion_runner,'execute',side_effect=fuse):
            result=helper.run_fallback()
        self.assertEqual(result.evidence['environment_poster']['status'],'fused')
        self.assertEqual(result.evidence['mode'],'independent')

    def test_dual_native_graph_uses_measured_rear_and_distinct_board_key(self):
        from umi.core.geometry import imu_from_camera
        inputs,parameters=independent_poster_fixture()
        # Supply a second independent visual-map scale, in the rear camera's own clock.
        poses=np.tile(np.eye(4),(len(inputs.video_times_s),1,1))
        for k,(position,rotation) in inputs.observations['front'].items():
            poses[k,:3,:3]=rotation;poses[k,:3,3]=position*2.3
        shifted=inputs.video_times_s[:-1]+.013
        rear_poses=resample_pose_series(inputs.video_times_s,poses,shifted) @ imu_from_camera(inputs.poster.measured)
        rear_obs={k:(pose[:3,3]/1.7,pose[:3,:3]) for k,pose in enumerate(rear_poses)}
        inputs=replace(inputs,observations=dict(inputs.observations,rear=rear_obs))
        result=fusion_solver.solve(inputs,parameters,use_rear=True,tag_fusion_enabled=True,log=lambda *a,**k:None)
        self.assertEqual(result.evidence['environment_poster']['status'],'fused')
        self.assertGreater(result.evidence['obs']['rear'],0)
        self.assertIsNotNone(result.evidence['rear_lever_final'])
        self.assertTrue(np.isfinite(result.T_world_imu).all())


class PosterIndependentWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.helper = self.enterContext(SceneWorkflowWorkspace())
        # Workflow fixtures replace the solver and use placeholder INSV files.
        detector = patch.object(measurements, 'prepare_detections', return_value=None)
        detector.start()
        self.addCleanup(detector.stop)

    def configure(self, mode='poster_independent', *, confirmed=False):
        h = self.helper
        collection = h.batch_root / 'collection.yaml'
        doc = read_yaml(collection)
        processing = doc.setdefault('processing', {})
        processing['edge_trim'] = dict(enabled=False)
        processing['backend'] = dict(mode=mode, scene_map=dict(poster_constraint='joint'))
        if mode == 'auto':
            processing['backend']['auto_order'] = ['scene_map', 'poster_vio', 'poster_independent']
        processing['poster'] = dict(layout=str(poster_layout.DEFAULT_LAYOUT), detection=True)
        processing['tasks'] = dict(take_001=dict(instruction='move both grippers', arms=['left', 'right'], sync=dict(
            mode='manual', offsets_s=dict(left=0., right=0.), confirmed=confirmed,
            note='fixture common clock' if confirmed else '')))
        write_yaml(collection, doc)
        for video, camera in list(h.cameras.items()):
            h.cameras[video] = replace(camera, files=dict(camera.files, rear=camera.files['front']),
                                      measurements=dict(camera.measurements, rear=camera.measurements['front']))

    def solved(self, inputs, arm, directory, *, poster_detection=None):
        recording = inputs.recordings[arm]
        raw = self.helper.raw[arm].T_reference_camera.copy()
        raw[:, :3, 3] *= 2.3
        return FusedTrajectory(raw, np.ones(len(raw), bool), np.ones(len(raw), bool), dict(
            mode='poster_independent', scene_map_priors_used=False,
            localization_fraction=1., maximum_visual_gap_s=0.,
            independent=dict(gravity_output_m_s2=[0., 0., -9.81]),
            environment_poster=dict(status='fused', layout=poster_layout.load().record(),
                observation_video_times_s=recording.video_times_s.tolist(),
                position_support_video_times_s=recording.video_times_s.tolist())))

    def run_poster(self):
        with patch.object(independent_reconstruction, 'reconstruct_with_poster', side_effect=self.solved), \
                patch.object(poster_vio, 'execute_task', side_effect=PosterVioQualityError('too few tags')):
            return workflow.run_episode(self.helper.episode_path)

    def test_no_map_bimanual_publication_reuse_and_viewer_contract(self):
        self.configure(confirmed=True)
        h = self.helper
        with patch.object(map_lifecycle_binding, 'bind_map', side_effect=AssertionError('must not bind map')):
            result = self.run_poster()
        self.assertEqual(result['status'], 'ok')
        manifest = json.loads((h.task_root / 'results/episode.json').read_text())
        self.assertEqual(manifest['kind'], 'umi_scene_episode')
        self.assertEqual(manifest['schema_version'], 9)
        self.assertIsNone(manifest['coordinates']['source_map'])
        self.assertIsNone(manifest['inputs']['scene_map_sha256'])
        self.assertEqual(scene_reference(manifest)['scope'], 'task_poster')
        self.assertTrue((h.task_root / 'results/bimanual.csv').is_file())
        summary = read_arm_summary(h.task_root / 'results/left')
        self.assertEqual(summary['mode'], 'poster')
        from umi.viewer import maps
        self.assertEqual(maps.load(h.task_root / 'results/left', summary)['maps'], [])
        from umi.viewer.recordings import RecordingCatalog
        catalog = RecordingCatalog(h.root)
        entries = catalog.scan()['recordings']
        entry = next(item for item in entries if item.get('available') and item['serial'] == '任务海报轨迹')
        loaded = catalog.load(entry['id'])
        self.assertEqual(loaded['summary']['mode'], 'poster')
        self.assertIsNotNone(loaded['companion'])
        self.assertIn('imu', loaded['tracks'])
        self.assertEqual(workflow.run_episode(h.episode_path)['status'], 'skipped')

    def test_explicit_independent_reuses_across_unused_vio_override_and_upgrades_old_identity(self):
        self.configure(confirmed=True)
        h = self.helper
        self.assertEqual(self.run_poster()['status'], 'ok')
        expert = h.root / 'vio-only.yaml'
        write_yaml(expert, {'poster_vio': {'culling': {'precull_iterations': 4}}})
        with patch.object(independent_reconstruction, 'reconstruct_with_poster',
                          side_effect=AssertionError('inactive VIO edit must reuse')):
            effective = SceneOverrides.load(expert)
            self.assertEqual(workflow.run_episode(h.episode_path, overrides=effective)['status'], 'skipped')
        path = h.task_root / 'results/episode.json'
        old = json.loads(path.read_text())
        del old['inputs']['reuse_identity']
        path.write_text(json.dumps(old))
        self.assertEqual(self.run_poster()['status'], 'ok')
        self.assertIn('reuse_identity', json.loads(path.read_text())['inputs'])
        self.assertEqual(workflow.run_episode(h.episode_path)['status'], 'skipped')

    def test_auto_missing_map_falls_back_without_building(self):
        self.configure('auto')
        with patch.object(map_lifecycle_binding, 'build_scene', side_effect=AssertionError('must not build')):
            result = self.run_poster()
        self.assertEqual(result['status'], 'ok')
        manifest = json.loads((self.helper.task_root / 'results/episode.json').read_text())
        scene = scene_reference(manifest)
        self.assertEqual(scene['reconstruction_backend'], 'poster_independent')
        self.assertIn('地图不可用', scene['fallback']['reason'])
        self.assertEqual(scene['fallback']['category'], 'map_unavailable')

    def test_auto_poster_success_does_not_prepare_map_and_survives_map_publication(self):
        self.configure('auto', confirmed=True)
        h = self.helper
        collection = h.batch_root / 'collection.yaml'
        doc = read_yaml(collection)
        doc['processing']['backend']['auto_order'] = ['poster_vio', 'poster_independent', 'scene_map']
        write_yaml(collection, doc)

        def vio(inputs, selection):
            result = routing._run_poster_independent(inputs, selection)
            return replace(result, coordinates=replace(result.coordinates, backend='poster_vio'))

        from unittest.mock import Mock
        solve = Mock(side_effect=vio)
        with patch.object(map_repository_binding, 'bind_map') as bind, patch.object(map_repository, 'load_published') as load, \
                patch.dict(routing.ESTIMATORS, poster_vio=solve), \
                patch.object(independent_reconstruction, 'reconstruct_with_poster', side_effect=self.solved):
            self.assertEqual(workflow.run_episode(h.episode_path, force=True)['status'], 'ok')
        solve.assert_called_once()
        bind.assert_not_called()
        load.assert_not_called()
        manifest = json.loads((h.task_root / 'results/episode.json').read_text())
        self.assertEqual(manifest['coordinates']['backend'], 'poster_vio')
        self.assertNotIn('auto_map_attempted', manifest['inputs'])
        h.build_scene()
        with patch.object(map_repository, 'load_published') as load:
            self.assertEqual(workflow.run_episode(h.episode_path)['status'], 'skipped')
        load.assert_not_called()

        expert_path = h.root / 'independent-only.yaml'
        write_yaml(expert_path, dict(poster_independent=dict(maximum_position_support_gap_s=3.0)))
        with patch.object(poster_vio, 'execute_task', side_effect=AssertionError('inactive settings must reuse')):
            self.assertEqual(workflow.run_episode(h.episode_path, overrides=SceneOverrides.load(expert_path))['status'],
                             'skipped')
        for override in (dict(imu=dict(noise=dict(acc_noise=.003))),
                         dict(visual=dict(map_pose=dict(rear_position_sigma_m=.025)))):
            with self.subTest(override=override):
                write_yaml(expert_path, override)
                with patch.object(poster_vio, 'execute_task', side_effect=RuntimeError('must recompute')), \
                        self.assertRaisesRegex(RuntimeError, 'must recompute'):
                    workflow.run_episode(h.episode_path, overrides=SceneOverrides.load(expert_path))

        doc['processing']['backend']['auto_order'] = ['poster_independent', 'poster_vio', 'scene_map']
        write_yaml(collection, doc)
        with patch.object(map_repository, 'load_published') as load:
            self.assertEqual(self.run_poster()['status'], 'ok')
        load.assert_not_called()
        manifest = json.loads((h.task_root / 'results/episode.json').read_text())
        self.assertEqual([item['backend'] for item in manifest['routing']['attempts']], ['poster_independent'])

    def test_auto_poster_input_error_does_not_build_map(self):
        self.configure('auto')
        h = self.helper
        collection = h.batch_root / 'collection.yaml'
        doc = read_yaml(collection)
        doc['processing']['backend']['auto_order'] = ['poster_vio', 'poster_independent', 'scene_map']
        write_yaml(collection, doc)
        with patch.object(poster_vio, 'execute_task', side_effect=PosterVioQualityError('too few tags')), \
                patch.object(poster_independent, 'execute_task', side_effect=ValueError('bad IMU')), \
                patch.object(map_repository_binding, 'bind_map') as bind, patch.object(map_repository, 'load_published') as load:
            with self.assertRaisesRegex(ValueError, 'bad IMU'):
                workflow.run_episode(h.episode_path)
        bind.assert_not_called()
        load.assert_not_called()

    def test_unexpected_map_reader_errors_do_not_trigger_fallback(self):
        self.configure('auto')
        episode = episode_inputs.read_episode(self.helper.episode_path)
        from umi.scene.maps import binding
        for error in (ValueError('program error'), KeyError('program key'), RuntimeError('engine crash')):
            with self.subTest(error=error), patch.object(map_repository, 'load_published', side_effect=error):
                with self.assertRaises(type(error)):
                    binding.select_map(episode, None)

    def test_map_compatibility_failure_preserves_category_and_error_type(self):
        self.configure('auto')
        episode = episode_inputs.read_episode(self.helper.episode_path)
        from umi.scene.maps import binding
        with patch.object(map_repository, 'load_published', side_effect=MapCompatibilityError('engine changed')):
            _, selection = binding.select_map(episode, None)
        self.assertEqual(selection.failure['category'], 'map_incompatible')
        self.assertEqual(selection.failure['error_type'], 'MapCompatibilityError')

    def test_auto_corrupt_map_falls_back_without_using_any_scene_pose(self):
        h = self.helper
        h.build_scene()
        directory, _ = map_repository.load_published(h.scene)
        (directory / 'maps/shared_front/map.osa').write_bytes(b'corrupt map')
        self.configure('auto')
        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=AssertionError('no scene poses')):
            result = self.run_poster()
        self.assertEqual(result['status'], 'ok')
        manifest = json.loads((h.task_root / 'results/episode.json').read_text())
        self.assertIsNone(manifest['inputs']['scene_map_sha256'])
        self.assertIsNone(manifest['coordinates']['source_map'])

    def test_auto_missing_declared_map_does_not_block_layout_inference(self):
        self.configure('auto')
        h = self.helper
        path = h.batch_root / 'collection.yaml'
        doc = read_yaml(path)
        doc['processing']['map']['layout'] = 'auto'
        doc['processing']['map']['version'] = '20261117_000000-deadbeef'
        write_yaml(path, doc)
        batch = batches.read_inputs(h.batch_root, include_mapping=False)
        self.assertEqual(batch.scene.mode, 'shared_front')
        batches.save_record(batch)
        episode = episode_inputs.read_episode(h.episode_path)
        self.assertEqual(episode.map_version, doc['processing']['map']['version'])
        from umi.scene.maps import binding
        with patch.object(map_repository, 'load_published', side_effect=MapUnavailableError('missing')) as load:
            _, selected = binding.select_map(episode, None)
        self.assertEqual(load.call_args.kwargs['version'],
                         doc['processing']['map']['version'])
        self.assertIsNone(selected.manifest)

    def test_missing_poster_configuration_fails_before_any_engine_call(self):
        self.configure()
        path = self.helper.batch_root / 'collection.yaml'
        doc = read_yaml(path)
        doc['processing']['poster']['detection'] = False
        write_yaml(path, doc)
        with patch.object(independent_reconstruction, 'reconstruct_with_poster') as solve:
            with self.assertRaisesRegex(ValueError, 'poster.detection'):
                workflow.run_episode(self.helper.episode_path)
        solve.assert_not_called()

    def test_auto_scene_quality_failure_recomputes_both_hands(self):
        h = self.helper
        h.build_scene()
        self.configure('auto')
        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene',
                          side_effect=SceneFusionQualityError('scene coverage too low')), \
                patch.object(poster_vio, 'execute_task', side_effect=PosterVioQualityError('too few tags')), \
                patch.object(independent_reconstruction, 'reconstruct_with_poster', side_effect=self.solved) as solve:
            result = workflow.run_episode(h.episode_path)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual({call.args[1] for call in solve.call_args_list}, {'left', 'right'})
        manifest = json.loads((h.task_root / 'results/episode.json').read_text())
        self.assertIsNone(manifest['coordinates']['source_map'])
        self.assertIsNotNone(manifest['inputs']['scene_map_sha256'])
        self.assertEqual(manifest['routing']['fallback']['category'], 'scene_quality')

    def test_auto_input_error_does_not_trigger_poster_fallback(self):
        h = self.helper
        h.build_scene()
        self.configure('auto')
        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=ValueError('bad IMU')), \
                patch.object(independent_reconstruction, 'reconstruct_with_poster') as solve:
            with self.assertRaisesRegex(ValueError, 'bad IMU'):
                workflow.run_episode(h.episode_path)
        solve.assert_not_called()

    def test_auto_success_publishes_scene_candidate_without_local_fallback(self):
        h = self.helper
        h.build_scene()
        self.configure('auto')

        def scene_solve(episode, arm, recording, *args, **kwargs):
            trajectory = self.solved(episode, arm, h.root)
            trajectory.evidence['environment_poster']['T_scene_board'] = np.eye(4).tolist()
            trajectory = replace(trajectory, evidence=dict(trajectory.evidence, scene_map_priors_used=True,
                                                          visual_consistency_rms_m=0.))
            return scene_reconstruction.ArmReconstruction(trajectory)

        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=scene_solve), \
                patch.object(independent_reconstruction, 'reconstruct_with_poster') as solve:
            result = workflow.run_episode(h.episode_path)
        solve.assert_not_called()
        self.assertEqual(result['status'], 'ok')
        manifest = json.loads((h.task_root / 'results/episode.json').read_text())
        self.assertEqual(manifest['kind'], 'umi_scene_episode')
        self.assertIsNotNone(manifest['coordinates']['source_map'])
        self.assertEqual(scene_reference(manifest)['scope'], 'task_poster')
        self.assertEqual(manifest['coordinates']['backend'], 'scene_map')
        self.assertNotEqual(manifest['coordinates']['frame_id'], manifest['inputs']['scene_map_reference']['frame_id'])

    def test_missing_poster_arm_never_replaces_previous_success(self):
        self.configure()
        h = self.helper
        self.run_poster()
        previous = (h.task_root / 'results').resolve()

        def broken(*args, **kwargs):
            result = self.solved(*args, **kwargs)
            if args[1] == 'right':
                return replace(result, evidence=dict(result.evidence, environment_poster=dict(status='insufficient_observations')))
            return result

        with patch.object(independent_reconstruction, 'reconstruct_with_poster', side_effect=broken):
            with self.assertRaisesRegex(ValueError, '未完成海报融合'):
                workflow.run_episode(h.episode_path, force=True)
        self.assertEqual((h.task_root / 'results').resolve(), previous)

    def test_disagreeing_gravity_rejects_bimanual_anchor(self):
        self.configure()

        def broken(*args, **kwargs):
            result = self.solved(*args, **kwargs)
            if args[1] == 'right':
                return replace(result, evidence=dict(result.evidence,
                    independent=dict(gravity_output_m_s2=[9.81, 0., 0.])))
            return result

        with patch.object(independent_reconstruction, 'reconstruct_with_poster', side_effect=broken):
            with self.assertRaisesRegex(ValueError, '重力方向不一致'):
                workflow.run_episode(self.helper.episode_path)

    def test_backend_gravity_gate_uses_its_own_parameter(self):
        self.configure()
        h = self.helper
        episode = episode_inputs.read_episode(h.episode_path)
        parameters = episode.scene.parameters.with_overrides({
            'scene_map.mapping_placement.maximum_rotation_deg': .1,
            'poster_independent.maximum_gravity_difference_deg': 3.,
        })
        episode = replace(episode, session=replace(episode.session,
            scene=replace(episode.scene, parameters=parameters)))

        def tilted(*args, **kwargs):
            result = self.solved(*args, **kwargs)
            if args[1] == 'right':
                gravity = Rotation.from_euler('x', 2., degrees=True).apply([0., 0., -9.81])
                result = replace(result, evidence=dict(result.evidence,
                    independent=dict(gravity_output_m_s2=gravity.tolist())))
            return result

        prepared = {arm: h.prepared_recordings[path] for arm, path in h.recording_paths.items()}
        with patch.object(independent_reconstruction, 'reconstruct_with_poster', side_effect=tilted):
            poster_independent.solve_task(backend_inputs.independent_input(
                    EpisodeInputs(episode, prepared, {}, h.root / 'solve', None, None, None)))
            episode = replace(episode, session=replace(episode.session, scene=replace(episode.scene,
                parameters=parameters.with_overrides({'poster_independent.maximum_gravity_difference_deg': 1.}))))
            with self.assertRaisesRegex(ValueError, '重力方向不一致'):
                poster_independent.solve_task(backend_inputs.independent_input(
                    EpisodeInputs(episode, prepared, {}, h.root / 'solve', None, None, None)))

    def test_solve_task_rotates_tilted_board_outputs_to_unified_z_up_frame(self):
        from umi.core.geometry import poster_plane_frame_transform, relative_pose_series

        self.configure(confirmed=True)
        h = self.helper
        tilted_gravity = Rotation.from_euler('xyz', [75., 12., -18.], degrees=True).apply([0., 0., -9.81])
        raw_results = {}

        def tilted_board(inputs, arm, directory, *, poster_detection=None):
            result = self.solved(inputs, arm, directory, poster_detection=poster_detection)
            raw_results[arm] = result.T_reference_imu.copy()
            return replace(
                result,
                evidence=dict(
                    result.evidence,
                    independent=dict(gravity_output_m_s2=tilted_gravity.tolist()),
                ),
            )

        episode = episode_inputs.read_episode(h.episode_path)
        prepared = {arm: h.prepared_recordings[path] for arm, path in h.recording_paths.items()}
        with patch.object(independent_reconstruction, 'reconstruct_with_poster', side_effect=tilted_board):
            trajectories, coordinate = poster_independent.solve_task(backend_inputs.independent_input(
                EpisodeInputs(episode, prepared, {}, h.root / 'solve', None, None, None)))

        board = poster_layout.load()
        expected_transform = poster_plane_frame_transform(board.sheet_size_m, gravity_in_board=tilted_gravity)
        self.assertEqual(coordinate['axes'], 'poster_plane')
        np.testing.assert_allclose(coordinate['T_output_board'], expected_transform, atol=1e-10)
        T_out = np.asarray(coordinate['T_output_board'], dtype=float)
        np.testing.assert_allclose((T_out @ np.r_[board.center_m, 1.0])[:3], np.zeros(3), atol=1e-10)
        for arm, result in trajectories.items():
            np.testing.assert_allclose(
                result.evidence['independent']['gravity_output_m_s2'],
                expected_transform[:3, :3] @ tilted_gravity, atol=1e-6)
            np.testing.assert_allclose(result.evidence['independent']['gravity_board_m_s2'], tilted_gravity, atol=1e-6)
            np.testing.assert_allclose(result.T_reference_imu, expected_transform @ raw_results[arm], atol=1e-10)
        count = min(len(raw_results['left']), len(raw_results['right']))
        np.testing.assert_allclose(
            relative_pose_series(trajectories['left'].T_reference_imu[:count], trajectories['right'].T_reference_imu[:count]),
            relative_pose_series(raw_results['left'][:count], raw_results['right'][:count]),
            atol=1e-10,
        )

    def test_task_override_and_mapless_batch_input(self):
        self.configure()
        h = self.helper
        collection = h.batch_root / 'collection.yaml'
        doc = read_yaml(collection)
        doc['processing']['map']['layout'] = 'auto'
        write_yaml(collection, doc)
        inputs = batches.read_inputs(h.batch_root)
        self.assertEqual(inputs.mapping_records, {})
        self.assertEqual(inputs.scene.mode, 'shared_front')
        doc['processing']['backend'] = dict(mode='scene_map')
        doc['processing']['tasks']['take_001']['backend'] = dict(mode='poster_independent')
        write_yaml(collection, doc)
        episode = episode_inputs.read_episode(h.episode_path)
        self.assertEqual(episode.scene.reconstruction_mode, 'poster_independent')


class PosterIndependentAdapterTests(unittest.TestCase):
    def setUp(self):
        self.helper = self.enterContext(SceneFallbackWorkspace())
        inputs, _ = independent_poster_fixture()
        h = self.helper
        h.episode.root = h.root / 'take_001'
        h.episode.scene.tag_layout = poster_layout.DEFAULT_LAYOUT
        h.episode.scene.environment_tag_detection = True
        h.episode.scene.parameters = h.episode.scene.parameters.with_overrides({
            'scene_map.poster.tag_fusion_enabled': True,
            'scene_map.poster.tag_fusion_method': 'joint',
        })
        h.episode.recordings['right'].write_bytes(b'fixture')
        rear = h.root / 'rear.json'
        write_camera(rear, inputs.poster.measured, rear=True)
        from types import SimpleNamespace
        h.recording = replace(h.recording, camera=SimpleNamespace(
            files=dict(h.recording.camera.files, rear=rear), measurements=dict(rear=inputs.poster.measured)))
        self.observations = inputs.poster.observations
        self.board_pose = np.eye(4)
        self.board_pose[:3, :3] = Rotation.from_euler('x', 30, degrees=True).as_matrix()
        self.board_pose[:3, 3] = [1., 2., 3.]

    def execute(self, *, status='fused', times=True, sparse_visual=False, sparse_tags=False, weak_tags=False):
        from umi.perception.poster import detection as poster_detection
        h = self.helper

        from umi.reconstruction.local_orb import fusion_runner

        def fuse(request, **options):
            self.assertTrue(request.correct_poster_clock)
            self.assertTrue(request.confirm_zupt_visually)
            output = h.engines.fuse(request, **options)
            evidence = output.evidence
            if sparse_visual:
                evidence['chains']['front'] = [([0, 1], 'full')]
            tag_times = h.recording.video_times_s[:3] if sparse_tags else h.recording.video_times_s
            evidence['environment_poster'] = dict(status=status, T_world_board=self.board_pose.tolist(),
                observation_video_times_s=tag_times.tolist() if times else [],
                position_support_video_times_s=tag_times.tolist() if times and not weak_tags else [])
            (request.output / 'fuse_info.json').write_text(json.dumps(evidence))
            return output

        with patch.object(poster_detection, 'detect', return_value=self.observations), \
                patch.object(fusion_runner, 'execute', side_effect=fuse):
            episode = h.episode
            request = independent_reconstruction.IndependentTaskInput('scene', 'batch', 'poster_independent',
                ('right',), {'right': h.recording}, episode.recordings, {}, episode.scene.tag_layout,
                episode.scene.parameters,
                episode.scene.parameters.poster_independent, h.root, h.root / 'cache', {}, False)
            return independent_reconstruction.reconstruct_with_poster(request, 'right', h.root / 'poster-independent')

    def test_local_world_to_board_rotation_translation_and_gravity(self):
        result = self.execute()
        local = np.tile(np.eye(4), (len(result.tracked), 1, 1))
        local[:, 0, 3] = np.arange(len(local)) * .01
        np.testing.assert_allclose(result.T_reference_imu, np.linalg.inv(self.board_pose) @ local, atol=1e-6)
        np.testing.assert_allclose(result.evidence['independent']['gravity_output_m_s2'],
            self.board_pose[:3, :3].T @ [0., 0., -9.81], atol=1e-6)
        self.assertFalse(result.evidence['scene_map_priors_used'])

    def test_diagnostics_only_does_not_count_as_poster_fusion(self):
        with self.assertRaisesRegex(ValueError, '未实际融合'):
            self.execute(status='diagnostics_only')

    def test_missing_observation_evidence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '时间证据不足'):
            self.execute(times=False)

    def test_continuous_poster_constraints_cover_a_natural_visual_gap(self):
        result = self.execute(sparse_visual=True)
        self.assertGreater(result.evidence['maximum_visual_gap_s'], 2.)
        self.assertLess(result.evidence['independent']['maximum_position_support_gap_s'], .04)

    def test_many_weak_poster_sightings_are_not_position_support(self):
        with self.assertRaisesRegex(ValueError, '几何有效的位置支持不足'):
            self.execute(sparse_visual=True, weak_tags=True)

    def test_missing_natural_and_poster_support_rejects_long_gap(self):
        with self.assertRaisesRegex(ValueError, '共同约束缺口过长'):
            self.execute(sparse_visual=True, sparse_tags=True)


