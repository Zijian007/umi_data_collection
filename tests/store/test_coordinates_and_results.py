"""视觉惯性融合、约束、采样稳定性与坐标转换。"""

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
import contextlib
import copy
import csv
import importlib.util
import io
import json
import os
import tempfile
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Rotation as Rot
from tests.fakes.registry import SAMPLE_CAMERA_JSON
from umi.config.reconstruction import load_reconstruction
from umi.core.geometry import poster_plane_frame_transform
from umi.core.timing import (
    canonical_to_video_seconds,
    euroc_ns_to_seconds,
    video_to_canonical_seconds,
    video_to_imu_seconds,
)
from umi.devices import calibration_assets
from umi.perception.poster.geometry import camera_model, transform_points
from umi.perception.poster.quality import cull_decision, position_support_metrics
from umi.reconstruction.backends.scene_map.diagnostics import visual_gaps
from umi.reconstruction import orb_mapping as mapping
from umi.reconstruction.estimation.constraint_quality import (
    maximum_support_gap,
    position_support,
    scale_consistency,
    scale_failure,
)
from umi.reconstruction.estimation.fixed_map import fusion, geometry
from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations
from umi.reconstruction.estimation.fusion import alignment, graph as fusion_graph
from umi.reconstruction.estimation.fusion.alignment import (
    AlignmentResult,
    AlignmentError,
    align_lenses,
    estimate_lens_alignment,
    sampling_stability,
)
from umi.reconstruction.estimation.fusion.models import MapAnchor, MapPlacements
from umi.reconstruction.estimation.inertial import camera_gyro_rotations
from umi.scene.episode import publish as trajectory_writers
from umi.scene.episode.publish import ArmTrajectory
from umi.store.coordinates import task_poster_frame
import math
from contextlib import redirect_stdout
from dataclasses import replace
from threading import Barrier, Event
from tests.fakes.registry import read_task_configuration, write_batch, write_kit, write_task_configuration
from umi.apps import scene as cli
from umi.viewer.recordings import RecordingCatalog
from umi.viewer.recordings import capture_status
from umi.devices import registry
from umi.infra import provenance as artifact_identity
from umi.infra.cache import mark_used
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.perception.audio.specialist import AudioSyncEstimate
from umi.reconstruction.backends.scene_map import task as episode_execution
from umi.reconstruction.backends.scene_map import task as scene_reconstruction
from umi.reconstruction.estimation.fixed_map import poster
from umi.reconstruction.backend_result import BackendResult
from umi.reconstruction.backend_result import FusedTrajectory
from umi.scene.episode.inputs import detections as measurements
from umi.scene.maps import epochs as map_epoch_selection
from umi.scene.episode import backend_inputs, routing
from umi.store import retention as cleanup, runs as episodes
from umi.scene import schedule as processing
from umi.scene import schedule as workflow
from umi.scene.collection import batch as batch_inputs
from umi.scene.collection import batch as batches
from umi.scene.collection import task as episode_inputs
from umi.scene.collection import batch as processing_batch
from umi.scene.collection import ingest
from umi.scene.collection import kit as kit_inputs
from umi.scene.collection.resolve import read_synchronization
from umi.scene.episode.inputs import preflight
from umi.scene.episode.inputs import prepare as recordings
from umi.scene.episode.inputs import sync as synchronization
from umi.scene.maps import binding as map_lifecycle_binding
from umi.scene.maps import epochs as processing_epochs
from umi.scene.collection.batch import episode_paths as discover_episode_paths
from umi.scene.collection.task import read_episode as read_task_episode
from umi.store.coordinates import OutputCoordinates
from umi.store import layout
from umi.store import layout as processing_layout
from umi.scene.episode.inputs.prepare import EpisodeInputs
from umi.store.task_results import pose_rows
from umi.store.task_results import result_paths
import shutil
import subprocess
import sys
import threading
from tests.fakes.registry import write_batch, write_kit, write_task
from umi.viewer import ViewerDataError
from umi.viewer import cache
from umi.viewer import video as media
from umi.viewer.recordings import read_manifest
from umi.viewer.server import ViewerRequestHandler, byte_range
from umi.viewer.trajectory import derive_body_tracks
from umi.viewer.trajectory import read_flange_trajectory
from umi.viewer.video import decode_frame
from umi.config.collection_schema import normalize_collection
from umi.core.geometry import relative_pose_series
from umi.infra import provenance
from umi.evaluation import evaluate_rigid_pair
from umi.infra.files import publish_link, write_json, write_yaml
from umi.scene.collection import batch as batch_inputs_task_manifest
from umi.scene.collection import recordings as raw_recordings
from umi.devices.x3 import insv_reader as metadata
from umi.store.task_results import arm_evidence
from umi.store.task_results import scene_reference


class CoordinateContractTests(unittest.TestCase):
    def test_poster_frame_follows_raw_recordings_and_layout_across_runs(self):
        def frame(left, layout, backend):
            refs = dict(left=dict(sha256=left, path=f'{backend}/left.insv'), right=dict(sha256='right'))
            return task_poster_frame({arm: ref['sha256'] for arm, ref in refs.items()}, layout)['frame_id']

        expected = frame('left', 'layout', 'scene_map')
        self.assertEqual(expected, frame('left', 'layout', 'poster_vio'))
        self.assertNotEqual(expected, frame('other take', 'layout', 'scene_map'))
        self.assertNotEqual(expected, frame('left', 'other layout', 'scene_map'))

    def test_nonzero_camera_offset_is_applied_once_at_the_clock_boundary(self):
        video_s = np.array([0., .125, 1.5])
        offset_ns = -12_500_000
        canonical_s = video_to_canonical_seconds(video_s)
        imu_ns = canonical_s * 1e9 + offset_ns
        np.testing.assert_array_equal(canonical_to_video_seconds(canonical_s), video_s)
        np.testing.assert_array_equal(euroc_ns_to_seconds(imu_ns, camera_offset_ns=offset_ns), video_s)
        np.testing.assert_allclose(euroc_ns_to_seconds(imu_ns), video_to_imu_seconds(video_s, offset_ns), atol=1e-15)

    def test_map_placement_changes_frame_and_cannot_apply_scale_twice(self):
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, 0, 3] = [1., 2., 3.]
        raw = VisualObservations(np.arange(3.), poses, np.arange(3), 'visual_map')
        placed = raw.placed(dict(scale=2., T_scene_metric_map=np.eye(4)), reference_frame='scene')
        self.assertEqual(placed.reference_frame, 'scene')
        np.testing.assert_array_equal(placed.T_reference_camera[:, 0, 3], [2., 4., 6.])
        with self.assertRaisesRegex(ValueError, '重复'):
            placed.placed(dict(scale=2., T_scene_metric_map=np.eye(4)), reference_frame='scene')
        sampled = fusion.sample_observations(placed, placed.imu_times_s, .2)
        self.assertEqual(sampled.reference_frame, 'scene')

    def test_viewer_places_points_keyframes_and_map_axes_in_board_frame(self):
        from scipy.spatial.transform import Rotation

        from umi.viewer.maps import _place_in_output_frame
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        matrix[:3, 3] = [1, 2, 3]
        item = dict(points=[[2, 0, 0]], bounds=[[0, 0, 0], [2, 1, 0]],
                    keyframes=[dict(position=[2, 0, 0], quaternion=[0, 0, 0, 1])],
                    alignment=dict(rotation=np.eye(3).tolist(), translation=[1, 0, 0], scale=2))
        _place_in_output_frame(item, matrix.tolist())
        np.testing.assert_allclose(item['points'], [[1, 4, 3]])
        np.testing.assert_allclose(item['keyframes'][0]['position'], [1, 4, 3])
        np.testing.assert_allclose(Rotation.from_quat(item['keyframes'][0]['quaternion']).as_matrix(),
                                   matrix[:3, :3], atol=1e-12)
        np.testing.assert_allclose(item['bounds'], [[0, 2, 3], [1, 4, 3]], atol=1e-12)
        np.testing.assert_allclose(item['alignment']['translation'], [1, 3, 3])
        np.testing.assert_allclose(item['alignment']['rotation'], matrix[:3, :3])
        self.assertEqual(item['alignment']['scale'], 2)

    def test_scene_fusion_rejects_raw_visual_map_coordinates(self):
        times = np.arange(3.)
        obs = VisualObservations(times, np.tile(np.eye(4), (3, 1, 1)), np.arange(3), 'visual_map')
        with self.assertRaisesRegex(ValueError, '场景坐标'):
            defaults = load_reconstruction(None)
            fusion.fuse(times, np.zeros((3, 7)), dict(front=obs), dict(front=np.eye(4)),
                        defaults.fusion, defaults.zupt, defaults)

    def test_bimanual_result_rejects_two_different_scene_frames(self):
        track = ArmTrajectory(np.arange(3.), np.tile(np.eye(4), (3, 1, 1)), 'scene:first', {})
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, '同一个'):
                trajectory_writers.write_bimanual_trajectory(dict(left=track, right=replace(track, frame_id='scene:second')), Path(temporary))
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_gravity_rotation_handles_antiparallel_and_parallel_vectors(self):
        for g in (np.array([0.0, 0.0, 9.81]), np.array([0.0, 0.0, -9.81]), np.array([1.2, -3.4, 8.9])):
            rot = geometry.gravity_rotation(g)
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=12)
            np.testing.assert_allclose(rot @ g, [0.0, 0.0, -np.linalg.norm(g)], atol=1e-10)

    def test_poster_plane_frame_transform_option_a_and_validation(self):
        # 1.0 x 1.5 m landscape wall mounting: +X is forward (-Z_board), +Y is operator-left (+Y_board), +Z is up (+X_board)
        T = poster_plane_frame_transform((1.0, 1.5), gravity_in_board=np.array([-9.81, 0.0, 0.0]))
        expected_R = np.array([
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        np.testing.assert_allclose(T[:3, :3], expected_R, atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(T[:3, :3])), 1.0, places=12)
        np.testing.assert_allclose((T @ [0.5, 0.75, 0.0, 1.0])[:3], np.zeros(3), atol=1e-12)
        corners_board = np.array([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 1.5, 0.0, 1.0], [0.0, 1.5, 0.0, 1.0]])
        corners_out = (T @ corners_board.T).T[:, :3]
        np.testing.assert_allclose(corners_out[:, 0], np.zeros(4), atol=1e-12)
        np.testing.assert_allclose(np.sort(np.unique(np.round(corners_out[:, 1], 6))), [-0.75, 0.75])
        np.testing.assert_allclose(np.sort(np.unique(np.round(corners_out[:, 2], 6))), [-0.5, 0.5])

        # Flipped landscape mounting: +X_board points down
        T_flip = poster_plane_frame_transform((1.0, 1.5), gravity_in_board=np.array([9.81, 0.0, 0.0]))
        np.testing.assert_allclose(T_flip[:3, :3], [[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(T_flip[:3, :3])), 1.0, places=12)

        # Wide sheet (width=1.5 > height=1.0): short edge is board +Y; z × x determines right-handed +Y
        T_wide = poster_plane_frame_transform((1.5, 1.0), gravity_in_board=np.array([0.0, -9.81, 0.0]))
        np.testing.assert_allclose(T_wide[:3, :3], [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(T_wide[:3, :3])), 1.0, places=12)
        np.testing.assert_allclose((T_wide @ [0.75, 0.5, 0.0, 1.0])[:3], np.zeros(3), atol=1e-12)

        # Crooked mounting (rolled in-plane, pitched forward/backward, or mounted portrait):
        # +Z must always align strictly with -gravity and +X must be the horizontal projection of poster front normal.
        from umi.store.coordinates import validate_poster_plane_board_transform
        for crooked_g in (
            np.array([-7.5, -5.0, -3.8]),   # rolled + tilted backward
            np.array([0.0, 9.81, 0.0]),     # portrait mounting (long edge vertical)
            np.array([-9.0, 2.0, 3.3]),     # rolled + tilted forward
        ):
            T_crooked = poster_plane_frame_transform((1.0, 1.5), gravity_in_board=crooked_g)
            R = T_crooked[:3, :3]
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            np.testing.assert_allclose(R @ crooked_g, [0.0, 0.0, -np.linalg.norm(crooked_g)], atol=1e-10)
            self.assertGreater(float(R[0] @ np.array([0.0, 0.0, -1.0])), 0.0)
            np.testing.assert_allclose((T_crooked @ [0.5, 0.75, 0.0, 1.0])[:3], np.zeros(3), atol=1e-12)
            validate_poster_plane_board_transform(T_crooked.tolist())

        for bad_size in ((0.0, 1.5), (1.0, float('nan')), (1.0,)):
            with self.assertRaisesRegex(ValueError, '海报尺寸无效'):
                poster_plane_frame_transform(bad_size)
        for bad_gravity in (np.zeros(3), np.array([0.0, np.nan, -9.81]), np.array([0.2, 0.0, 0.0])):
            with self.assertRaisesRegex(ValueError, '重力向量无效'):
                poster_plane_frame_transform((1.0, 1.5), gravity_in_board=bad_gravity)
        for bad_origin in (np.zeros(2), np.array([0.5, np.nan, 0.0])):
            with self.assertRaisesRegex(ValueError, '原点坐标无效'):
                poster_plane_frame_transform((1.0, 1.5), origin_in_board=bad_origin)


class CachePruneTests(unittest.TestCase):
    def test_entries_not_used_since_start_are_removed_and_staging_leftovers_dropped(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            for name in ('prepare/stale', 'prepare/reused', 'prepare/.key-interrupted', 'localization/fresh'):
                (cache / name).mkdir(parents=True)
            old = time.time() - 3600
            for name in ('prepare/stale', 'prepare/reused', 'prepare/.key-interrupted'):
                os.utime(cache / name, (old, old))
            started = time.time()
            mark_used(cache / 'prepare/reused')
            removal = cleanup.Removal()
            cleanup.prune_cache(cache, removal, used_since=started)
            self.assertEqual({path.relative_to(cache).as_posix() for path in removal.paths},
                             {'prepare/stale', 'prepare/.key-interrupted'})
            self.assertTrue((cache / 'prepare/reused').is_dir())
            self.assertTrue((cache / 'localization/fresh').is_dir())


class CompactResultTests(unittest.TestCase):
    def setUp(self):
        self.fixture = self.enterContext(SceneWorkflowWorkspace())

    def test_metadata_has_one_identity_and_records_code_revision(self):
        fixture = self.fixture
        fixture.build_scene()
        workflow.run_episode(fixture.episode_path)
        output = fixture.task_root / 'results'
        metadata = json.loads((output / 'episode.json').read_text())
        self.assertNotIn('frame_id', metadata)
        self.assertNotIn('session', metadata['coordinates'])
        self.assertNotIn('scene', metadata)
        self.assertNotIn('map', metadata)
        self.assertNotIn('tag_distance', metadata)
        for duplicate in ('frame_id', 'scene_version', 'session', 'synchronization', 'trajectory_code'):
            self.assertNotIn(duplicate, metadata['inputs'])
        self.assertFalse({'code', 'engines'} & metadata['inputs'].keys())
        self.assertEqual(set(metadata['code_revision']), {'commit', 'dirty'})
        for filename in ('traj_camera.txt', 'traj_imu.txt'):
            self.assertFalse(arm_evidence(output / 'left', filename).exists())
        catalog = RecordingCatalog(output)
        loaded = catalog.load(catalog.scan()['recordings'][0]['id'])
        self.assertEqual(set(loaded['tracks']), {'flange', 'camera', 'imu'})
        with (output / 'left/trajectory.csv').open() as stream:
            self.assertEqual(csv.DictReader(stream).fieldnames,
                             ['row', 't_video_s', 't_episode_s', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
        (output / 'left/trajectory.csv').unlink()
        (output / 'left/traj_tcp.txt').write_text('0 0 0 0 0 0 0 1\n')
        self.assertEqual(catalog.scan()['recordings'], [])

    def test_retired_results_are_hidden_and_recomputed(self):
        fixture = self.fixture
        fixture.build_scene()
        workflow.run_episode(fixture.episode_path)
        output = fixture.task_root / 'results'
        paths = result_paths(output)
        manifest = json.loads(paths.manifest.read_text())
        for version in (3, 4, 5, 6, 7):
            manifest['schema_version'] = version
            with self.assertRaisesRegex(ValueError, '受支持的结果版本'):
                scene_reference(manifest)
        write_json(paths.manifest, manifest)
        self.assertEqual(RecordingCatalog(output).scan()['recordings'], [])

        write_json(paths.run / 'episode.json', manifest)
        (paths.run / 'left').mkdir()
        (paths.run / 'left/traj_tcp.txt').write_text('0 0 0 0 0 0 0 1\n')
        shutil.rmtree(paths.published)
        publish_link(paths.run, output)

        self.assertEqual(RecordingCatalog(output).scan()['recordings'], [])
        pending, = RecordingCatalog(fixture.batch_root).scan()['recordings']
        self.assertEqual(pending['status'], 'pending')
        self.assertFalse(pending['available'])
        self.assertEqual(workflow.run_episode(fixture.episode_path)['status'], 'ok')
        catalog = RecordingCatalog(output)
        entry, = catalog.scan()['recordings']
        self.assertIn('camera', catalog.load(entry['id'])['tracks'])
        self.assertEqual(catalog.load_map_points(entry['id'])['kind'], 'umi_map_view')
        self.assertNotEqual(result_paths(output).run, paths.run)
        self.assertEqual(json.loads(result_paths(output).manifest.read_text())['schema_version'], 9)


