"""场景结果、视频与轨迹查看、缓存和相对位姿评估。"""

from __future__ import annotations

from tests.fakes.scene_workspace import (
    SceneWorkflowWorkspace,
)
import csv
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tests.fakes.registry import write_batch, write_kit, write_task
from scipy.spatial.transform import Rotation
from umi.core.geometry import poster_plane_frame_transform
from umi.viewer import ViewerDataError
from umi.viewer import cache
from umi.viewer import video as media
from umi.viewer.recordings import RecordingCatalog
from umi.viewer.recordings import capture_status
from umi.viewer.recordings import read_manifest
from umi.viewer.server import ViewerRequestHandler, byte_range
from umi.viewer.trajectory import derive_body_tracks
from umi.viewer.trajectory import read_flange_trajectory
from umi.viewer.video import decode_frame
from umi.config.collection_schema import normalize_collection
from umi.core.geometry import relative_pose_series
from umi.devices import registry
from umi.infra import provenance
from umi.evaluation import evaluate_rigid_pair
from umi.infra import provenance as artifact_identity
from umi.infra.files import write_json, write_yaml
from umi.solve.collection import batch as batch_inputs
from umi.solve.collection import batch as batch_inputs_task_manifest
from umi.solve.collection import batch as batches
from umi.solve.collection import task as episode_inputs
from umi.solve.collection import batch as processing_batch
from umi.solve.collection import ingest
from umi.solve.collection import kit as kit_inputs
from umi.solve.collection import recordings as raw_recordings
from umi.devices.x3 import insv_reader as metadata
from umi.store import layout


def _write_scene_episode(root: Path) -> tuple[Path, Path]:
    arm = root / 'left'
    evidence = root / 'evidence/left/details'
    arm.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    pose_csv = arm / 'trajectory.csv'
    pose_csv.write_text(
        'row,t_video_s,t_episode_s,x,y,z,qx,qy,qz,qw\n'
        '0,0,0,0,0,0,0,0,0,1\n'
        '1,0.5,0.5,0.3,0.4,0,0,0,0,1\n'
        '2,1.0,1.0,0.6,0.8,0,0,0,0,1\n'
    )
    (evidence / 'frames.csv').write_text(
        'row,video_frame,t_episode_s,constraint,front_lens_tracked\n'
        '0,0,0,full,1\n1,2,0.5,rot,1\n2,4,1,imu,0\n'
    )
    video = arm / 'front.mp4'
    video.write_bytes(b'0123456789')
    manifest = dict(
        kind='umi_take', schema_version=10, task_name='test_scene', status='ok',
        name='take_001', session='s1', arms={'left': 'left'}, flange_frames={'left': {'flange_link': 'arm_l_end_link'}},
        common_interval_s=[0.0, 1.0], rows=3,
        assets={'left/trajectory.csv': provenance.file_hash(pose_csv)},
        synchronization={'offsets_s': {'left': 0.0}},
        routing={'requested_mode': 'poster_vio'},
        coordinates={'frame_id': 'poster:abc', 'scope': 'task_poster', 'backend': 'poster_vio',
                     'axes': 'poster_plane', 'units': 'metres', 'source_map': None,
                     'T_output_map': None, 'T_output_board': poster_plane_frame_transform((1.0, 1.5)).tolist()},
        inputs={'cameras': {'left': {'serial': 'camera'}},
                'reconstruction_parameters': {'video': {'frame_step': 2}}},
        arm_results={'left': {
            'rows': 3, 'duration_s': 1.0, 'path_length_m': 1.0,
            'constraint_fraction': {'full': 1.0}, 'calibration_used': {'serial': 'camera', 'id': 'test'},
            'notes': [], 'fusion': {'environment_poster': {'status': 'fused'}, 'scene_map_priors_used': False},
            'measurements': {'front': {'cam_time_offset_ns': 0, 'q_xyzw': [0, 0, 0, 1], 'p': [0, 0, 0]}},
            'extrinsic_status': 'MEASURED_HAND_EYE', 'T_camera_flange': {'R_rows': np.eye(3).tolist(), 't_m': [0, 0, 0]}, 'frame_geometry': {},
        }},
    )
    write_json(root / 'take.json', manifest)
    return root, video


class ViewerDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_published_scene_episode_and_front_video(self):
        episode, video = _write_scene_episode(self.root / 'results')
        catalog = RecordingCatalog(self.root)
        listing = catalog.scan()
        self.assertEqual(len(listing['recordings']), 1)
        key = listing['recordings'][0]['id']
        data = catalog.load(key)
        self.assertEqual(set(data['tracks']), {'flange', 'camera', 'imu'})
        self.assertEqual(data['times'], [0, .5, 1])
        self.assertEqual(data['tracks']['flange']['path_length'], 1)
        self.assertEqual(data['tracks']['flange']['speed'], [0, 1, 1])
        self.assertEqual([f['constraint'] for f in data['frames']], ['full', 'rot', 'imu'])
        self.assertEqual(catalog.video_path(key), video)
        self.assertEqual(episode / 'left/front.mp4', video)

    def test_read_coordinates_requires_modern_poster_axes_and_transform(self):
        from umi.store.task_results import read_coordinates

        episode, _ = _write_scene_episode(self.root / 'results')
        manifest = json.loads((episode / 'take.json').read_text(encoding='utf-8'))
        for axes in ('board_layout', 'z_up'):
            manifest['coordinates']['axes'] = axes
            with self.assertRaisesRegex(ValueError, '坐标声明无效'):
                read_coordinates(manifest)
        manifest['coordinates']['axes'] = 'poster_plane'
        manifest['coordinates'].pop('T_output_board')
        with self.assertRaisesRegex(ValueError, '坐标声明无效'):
            read_coordinates(manifest)
        manifest['coordinates']['T_output_board'] = np.eye(4).tolist()
        with self.assertRaisesRegex(ValueError, r'\+X 朝海报外'):
            read_coordinates(manifest)
        # 旧版 +Y 朝海报外变换同样应被拦截。
        manifest['coordinates']['T_output_board'] = [
            [0.0, -1.0, 0.0, 0.75],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, -0.5],
            [0.0, 0.0, 0.0, 1.0],
        ]
        with self.assertRaisesRegex(ValueError, r'\+X 朝海报外'):
            read_coordinates(manifest)
        valid_board = poster_plane_frame_transform((1.0, 1.5)).tolist()
        manifest['coordinates']['T_output_board'] = valid_board
        coordinates = read_coordinates(manifest)
        self.assertEqual(coordinates.axes, 'poster_plane')
        self.assertEqual(coordinates.T_output_board, valid_board)

    def test_playback_exposes_poster_board_geometry_and_poster_quality_summary(self):
        from umi.core.geometry import poster_plane_frame_transform

        modern_ep, _ = _write_scene_episode(self.root / 'modern/results')
        manifest_path = modern_ep / 'take.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        T_output_board = poster_plane_frame_transform((1.0, 1.5), gravity_in_board=np.array([-9.81, 0.0, 0.0]))
        manifest['coordinates']['axes'] = 'poster_plane'
        manifest['coordinates']['T_output_board'] = T_output_board.tolist()
        manifest['arm_results']['left']['fusion']['environment_poster'] = {
            'status': 'fused', 'final_reprojection_rms_px': 1.25}
        manifest['arm_results']['left']['position_support'] = {
            'fractions': {'position_supported': 0.75}}
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')

        catalog2 = RecordingCatalog(self.root / 'modern')
        modern_listing = catalog2.scan()['recordings']
        modern_data = catalog2.playback(modern_listing[0]['id'])
        board = modern_data['poster_board']
        self.assertEqual(board['size_m'], [1.0, 1.5])
        self.assertEqual(len(board['corners']), 4)
        corners = np.asarray(board['corners'])
        np.testing.assert_allclose(corners[:, 0], np.zeros(4), atol=1e-12)
        np.testing.assert_allclose(np.sort(np.unique(np.round(corners[:, 1], 6))), [-0.75, 0.75])
        np.testing.assert_allclose(np.sort(np.unique(np.round(corners[:, 2], 6))), [-0.5, 0.5])
        np.testing.assert_allclose(board['center'], [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(board['normal'], [1.0, 0.0, 0.0], atol=1e-12)
        self.assertEqual(modern_data['summary']['environment_poster']['final_reprojection_rms_px'], 1.25)
        self.assertEqual(modern_data['summary']['position_support']['fractions']['position_supported'], 0.75)

        local_ep, _ = _write_scene_episode(self.root / 'local/results')
        local_path = local_ep / 'take.json'
        local_manifest = json.loads(local_path.read_text(encoding='utf-8'))
        local_manifest['status'] = 'local_ok'
        local_manifest['coordinates'] = {
            'frame_id': 'local:run-1:left', 'scope': 'local', 'backend': 'independent',
            'axes': 'z_up', 'units': 'metres', 'source_map': None, 'T_output_map': None}
        local_path.write_text(json.dumps(local_manifest), encoding='utf-8')
        catalog3 = RecordingCatalog(self.root / 'local')
        local_data = catalog3.playback(catalog3.scan()['recordings'][0]['id'])
        self.assertIsNone(local_data['poster_board'])

    def test_nonmonotonic_and_nonfinite_trajectories_are_rejected(self):
        path = self.root / 'trajectory.csv'
        header = 'row,t_video_s,t_episode_s,x,y,z,qx,qy,qz,qw\n'
        for body in ('0,0,0,0,0,0,0,0,0,1\n1,0,0,1,1,1,0,0,0,1',
                     '0,0,0,nan,0,0,0,0,0,1\n1,1,1,0,0,0,0,0,0,1',
                     '0,0,0,0,0,0,0,0,0,0\n1,1,1,0,0,0,0,0,0,1'):
            path.write_text(header + body)
            with self.assertRaises(ViewerDataError):
                read_flange_trajectory(path)

    def test_shared_manifest_cache_is_invalidated_and_returns_independent_data(self):
        path = self.root / 'take.json'
        path.write_text('{"arms": {"left": "left"}}')
        first = read_manifest(path)
        first['arms']['left'] = 'changed'
        with patch.object(Path, 'read_text', side_effect=AssertionError('manifest was read again')):
            self.assertEqual(read_manifest(path)['arms'], {'left': 'left'})
        replacement = self.root / 'replacement.json'
        replacement.write_text('{"arms": {"right": "right"}}')
        replacement.replace(path)
        self.assertEqual(read_manifest(path)['arms'], {'right': 'right'})

    def test_capture_manifests_use_the_shared_yaml_version_check(self):
        task = self.root / 'scene/batch/take_001'
        task.mkdir(parents=True)
        write_yaml(task.parent / 'collection.yaml', dict(schema_version=3, capture=dict(kit='test', arms=['left'])))
        write_yaml(layout.metadata(task.parent, 'manifest.yaml'), dict(kit=dict(id='test', arms={'left': {}})))
        manifest = layout.metadata(task, 'take.yaml')
        write_yaml(manifest, {'recordings': {'left': {}}})
        self.assertEqual(capture_status(task)['status'], 'pending')

        manifest.write_text('%YAML 1.1\n---\nrecordings: {left: {}}\n')
        with self.assertRaisesRegex(ViewerDataError, 'YAML 1.2'):
            capture_status(task)

    def test_missing_video_and_unaligned_optional_track(self):
        episode, video = _write_scene_episode(self.root / 'results')
        video.unlink()
        manifest_path = episode / 'take.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['arm_results']['left']['measurements'] = {}
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        catalog = RecordingCatalog(self.root)
        key = catalog.scan()['recordings'][0]['id']
        data = catalog.load(key)
        self.assertIsNone(data['video_url'])
        self.assertNotIn('camera', data['tracks'])
        self.assertTrue(data['notes'])

    def test_outside_summary_symlink_is_not_exposed(self):
        episode, _ = _write_scene_episode(self.root / 'results')
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / 'private.json'
            outside.write_text('{"secret":true}')
            (episode / 'take.json').unlink()
            (episode / 'take.json').symlink_to(outside)
            self.assertEqual(RecordingCatalog(self.root).scan()['recordings'], [])

    def test_frame_reader_retains_poster_support_and_native_source_frame(self):
        episode, _ = _write_scene_episode(self.root / 'results')
        (episode / 'evidence/left/details/frames.csv').write_text(
            'row,video_frame,source_video_frame,t_video_s,t_episode_s,constraint,front_lens_tracked,position_source\n'
            '0,0,120,0,0,imu,0,poster\n1,1,122,0.5,0.5,full,1,visual_and_poster\n2,2,124,1,1,imu,0,imu\n')
        catalog = RecordingCatalog(self.root)
        data = catalog.playback(catalog.scan()['recordings'][0]['id'])
        self.assertEqual([frame['source_video_frame'] for frame in data['frames']], [120, 122, 124])
        self.assertEqual([frame['position_source'] for frame in data['frames']], ['poster', 'visual_and_poster', 'imu'])

    def test_rear_source_requires_frozen_raw_identity_and_original_frame_grid(self):
        from umi.viewer.video import rear_source
        from umi.store.task_results import recording_identity

        take = self.root / 'take_001'
        run = self.root / '.pipeline/takes' / take.name / 'runs/completed'
        arm = run / 'published/left'
        arm.mkdir(parents=True)
        frames = run / 'evidence/left/details/frames.csv'
        frames.parent.mkdir(parents=True)
        frames.write_text('video_frame,source_video_frame\n0,12\n1,14\n2,16\n')
        raw = take / 'left/camera.insv'
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b'fixture')
        metadata = dict(schema_version=10, inputs=dict(recordings=dict(left=recording_identity(raw))),
            arm_results=dict(left=dict(rows=3, frame_geometry=dict(
                profile='x3_360_4k_60', source_px=[3840, 1920], frame_step=2,
                rear_lens=dict(crop_xywh=[240, 240, 1440, 1440])))))
        manifest = arm.parent / 'take.json'
        manifest.write_text(json.dumps(metadata))
        contains = RecordingCatalog(self.root).contains
        source, clip = rear_source(arm, contains)
        self.assertEqual(source, raw)
        self.assertEqual((clip.first_frame, clip.frame_step, clip.frames), (12, 2, 3))
        self.assertIn('trim=start_frame=12', clip.filter())
        self.assertIn('crop=1440:1440:240:240', clip.filter())
        frames.write_text('video_frame,source_video_frame\n0,12\n1,160\n2,180\n')
        self.assertIsNone(rear_source(arm, contains))
        frames.write_text('video_frame,source_video_frame\n0,12\n1,14\n2,16\n')
        raw.write_bytes(b'changed source')
        self.assertIsNone(rear_source(arm, contains))
        (arm / 'rear.mp4').write_bytes(b'exported')
        self.assertEqual(rear_source(arm, contains), (arm / 'rear.mp4', None))

    def test_opening_published_results_can_read_only_matching_task_arm_raw_video(self):
        from umi.store.task_results import recording_identity

        take = self.root / 'take_001'
        run = self.root / '.pipeline' / 'takes' / take.name / 'runs' / 'completed'
        arm = run / 'published/left'
        arm.mkdir(parents=True)
        frames = run / 'evidence/left/details/frames.csv'
        frames.parent.mkdir(parents=True)
        frames.write_text('video_frame,source_video_frame\n0,0\n1,2\n')
        raw = take / 'left' / 'camera.insv'
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b'fixture')
        (take / 'results').symlink_to(run / 'published', target_is_directory=True)
        catalog = RecordingCatalog(take / 'results')
        catalog.directories['left'] = arm
        manifest = arm.parent / 'take.json'
        geometry = dict(profile='x3_360_4k_60', source_px=[3840, 1920], frame_step=2,
                        rear_lens=dict(crop_xywh=[240, 240, 1440, 1440]))

        def record(path):
            manifest.write_text(json.dumps(dict(schema_version=10,
                inputs=dict(recordings=dict(left=recording_identity(path))),
                arm_results=dict(left=dict(rows=2, frame_geometry=geometry)))))

        record(raw)
        self.assertFalse(catalog.contains(raw))
        self.assertEqual(catalog.rear_source('left')[0], raw)

        for outside in (take / 'right' / 'other_arm.insv', self.root / 'take_002' / 'left' / 'different_task.insv'):
            outside.parent.mkdir(parents=True)
            outside.write_bytes(b'same file size')
            record(outside)
            self.assertIsNone(catalog.rear_source('left'))

    def test_rear_source_supports_relative_path_and_relocated_legacy_absolute_path(self):
        from umi.viewer.video import rear_source
        from umi.store.task_results import recording_identity

        take = self.root / 'take_001'
        run = self.root / '.pipeline' / 'takes' / take.name / 'runs' / 'completed'
        arm = run / 'published/left'
        arm.mkdir(parents=True)
        frames = run / 'evidence/left/details/frames.csv'
        frames.parent.mkdir(parents=True)
        frames.write_text('video_frame,source_video_frame\n0,0\n1,2\n')
        raw = take / 'left' / 'camera.insv'
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b'fixture')
        geometry = dict(profile='x3_360_4k_60', source_px=[3840, 1920], frame_step=2,
                        rear_lens=dict(crop_xywh=[240, 240, 1440, 1440]))
        manifest = arm.parent / 'take.json'
        contains = RecordingCatalog(self.root).contains

        # 1. 新格式：相对批次目录路径
        rel_id = recording_identity(raw, relative_to=self.root)
        self.assertEqual(rel_id['path'], 'take_001/left/camera.insv')
        manifest.write_text(json.dumps(dict(
            schema_version=10, inputs=dict(recordings=dict(left=rel_id)),
            arm_results=dict(left=dict(rows=2, frame_geometry=geometry)),
        )))
        self.assertEqual(rear_source(arm, contains)[0], raw.resolve())

        # 2. 路径越界（../）必须拒绝
        traversal_id = dict(rel_id, path='../../etc/passwd.insv')
        manifest.write_text(json.dumps(dict(
            schema_version=10, inputs=dict(recordings=dict(left=traversal_id)),
            arm_results=dict(left=dict(rows=2, frame_geometry=geometry)),
        )))
        self.assertIsNone(rear_source(arm, contains))

        # 3. 老格式：搬家后旧绝对路径已不存在，但尾部 take_001/left/camera.insv 匹配且大小/mtime一致
        legacy_moved_id = dict(rel_id, path='/old/home/scenes/scene_x/batch_1/take_001/left/camera.insv')
        manifest.write_text(json.dumps(dict(
            schema_version=10, inputs=dict(recordings=dict(left=legacy_moved_id)),
            arm_results=dict(left=dict(rows=2, frame_geometry=geometry)),
        )))
        self.assertEqual(rear_source(arm, contains)[0], raw.resolve())

        # 4. 老格式尾部任务或手不匹配，必须拒绝
        wrong_task_id = dict(rel_id, path='/old/home/scenes/scene_x/batch_1/take_002/left/camera.insv')
        manifest.write_text(json.dumps(dict(
            schema_version=10, inputs=dict(recordings=dict(left=wrong_task_id)),
            arm_results=dict(left=dict(rows=2, frame_geometry=geometry)),
        ), indent=2))
        self.assertIsNone(rear_source(arm, contains))

    def test_bad_frame_times_are_unknown_instead_of_misleading(self):
        episode, _ = _write_scene_episode(self.root / 'results')
        path = episode / 'evidence/left/details/frames.csv'
        path.write_text(path.read_text().replace('1,2,0.5', '1,2,0.9'))
        catalog = RecordingCatalog(self.root)
        data = catalog.load(catalog.scan()['recordings'][0]['id'])
        self.assertEqual(data['frames'][1]['constraint'], 'unknown')
        self.assertTrue(data['notes'])

    def test_viewer_preserves_cross_arm_position_sources_and_frame_diagnostics(self):
        from umi.viewer.trajectory import read_frames

        csv_path = self.root / 'cross_frames.csv'
        csv_path.write_text(
            'row,video_frame,source_video_frame,t_video_s,t_episode_s,constraint,front_lens_tracked,'
            'poster_position_supported,direct_position_supported,cross_position_supported,position_source,'
            'natural_front_count,natural_rear_count,natural_spatial_spread,'
            'time_since_direct_support_s,time_since_position_support_s,position_support_gap_s,quality_tier\n'
            '0,0,10,0.0,0.0,imu,0,0,0,1,cross_arm,0,0,0.0000,1.2000,0.0000,0.0000,medium\n'
            '1,1,12,0.5,0.5,full,0,0,1,1,visual_and_cross_arm,0,18,0.4100,0.0000,0.0000,0.0000,high\n'
            '2,2,14,1.0,1.0,imu,0,1,1,1,poster_and_cross_arm,0,0,0.0000,0.0000,0.0000,0.0000,high\n'
            '3,3,16,1.5,1.5,full,1,1,1,1,visual_and_poster_and_cross_arm,6,14,0.5200,0.0000,0.0000,0.0000,high\n',
            encoding='utf-8',
        )
        frames, notes = read_frames(csv_path, [0.0, 0.5, 1.0, 1.5])
        self.assertEqual(notes, [])
        self.assertEqual(
            [f['position_source'] for f in frames],
            ['cross_arm', 'visual_and_cross_arm', 'poster_and_cross_arm', 'visual_and_poster_and_cross_arm'],
        )
        self.assertEqual(frames[0]['cross_position_supported'], True)
        self.assertEqual(frames[0]['direct_position_supported'], False)
        self.assertEqual(frames[0]['quality_tier'], 'medium')
        self.assertEqual(frames[3]['natural_front_count'], 6)
        self.assertEqual(frames[3]['natural_rear_count'], 14)
        self.assertAlmostEqual(frames[3]['natural_spatial_spread'], 0.52, places=4)



class HTTPContractTests(unittest.TestCase):
    def test_request_handler_disables_nagle_algorithm(self):
        self.assertTrue(ViewerRequestHandler.disable_nagle_algorithm)

    def test_video_ranges(self):
        for header, expected in [('bytes=0-3', (0, 3)), ('bytes=8-', (8, 9)), ('bytes=-3', (7, 9)), ('bytes=0-99', (0, 9))]:
            self.assertEqual(byte_range(header, 10), expected)
        for header in ('bytes=10-', 'bytes=3-1', 'bytes=-0', 'bytes=0-1,4-5', 'invalid'):
            with self.assertRaises(ValueError):
                byte_range(header, 10)

    def test_static_listing_and_range_routes_without_socket(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, path = _write_scene_episode(root)
            catalog = RecordingCatalog(root)
            key = catalog.scan()['recordings'][0]['id']
            def request(route, headers=None, head=False):
                handler = object.__new__(ViewerRequestHandler)
                handler.server = SimpleNamespace(catalog=catalog)
                handler.path = route
                handler.command = 'HEAD' if head else 'GET'
                handler.headers = headers or {}
                handler.wfile = io.BytesIO()
                captured = {}
                handler.send_content_headers = lambda status, content_type, length, extra=None: captured.update(status=status, content_type=content_type, length=length, extra=extra)
                handler.do_GET()
                return captured, handler.wfile.getvalue()

            status, body = request('/api/recordings')
            self.assertEqual(status['status'], 200)
            self.assertEqual(len(json.loads(body)['recordings']), 1)
            with patch.object(catalog, 'load_map_points', return_value={'maps': []}) as read_map:
                status, body = request(f'/api/recordings/{key}/map')
                self.assertEqual((status['status'], json.loads(body)), (200, {'maps': []}))
                read_map.assert_called_once_with(key)
            status, body = request(f'/api/recordings/{key}/playback')
            self.assertEqual(status['status'], 200)
            playback = json.loads(body)
            self.assertEqual(playback['times'], [0, .5, 1])
            media_key = playback['video_recording_id']
            status, body = request(f'/api/recordings/{key}/details')
            self.assertEqual(status['status'], 200)
            self.assertEqual(json.loads(body)['episode']['status'], 'ok')
            status, _ = request(f'/api/recordings/{media_key}/rear/preview')
            self.assertEqual(status['status'], 404)
            rear = path.parent / 'rear.mp4'
            rear.write_bytes(b'rear')
            status, body = request(f'/api/recordings/{key}/playback')
            self.assertEqual(json.loads(body)['rear']['preview_url'], f'/api/recordings/{media_key}/rear/preview')
            status, body = request(f'/api/recordings/{media_key}/rear/video', {'Range': 'bytes=1-2'})
            self.assertEqual((status['status'], body), (206, b'ea'))
            with patch('umi.viewer.server.preview_status', return_value={'status': 'ready', 'version': 'rear'}) as prepare:
                status, body = request(f'/api/recordings/{media_key}/rear/preview')
                self.assertEqual(json.loads(body)['url'], f'/api/recordings/{media_key}/rear/preview/video?v=rear')
                prepare.assert_called_once_with(rear, None)
            status, body = request(f'/api/recordings/{key}/video', {'Range': 'bytes=2-5'})
            self.assertEqual((status['status'], body), (206, b'2345'))
            self.assertEqual(status['extra']['Content-Range'], 'bytes 2-5/10')
            status, body = request(f'/api/recordings/{key}/video', head=True)
            self.assertEqual((status['length'], body), (10, b''))
            etag = status['extra']['ETag']
            status, body = request(f'/api/recordings/{key}/video', {'If-None-Match': etag})
            self.assertEqual((status['status'], body), (304, b''))
            with patch('umi.viewer.server.preview_status', return_value={'status': 'ready', 'version': 'test'}):
                status, body = request(f'/api/recordings/{key}/preview')
                self.assertEqual(json.loads(body)['url'], f'/api/recordings/{key}/preview/video?v=test')
            cached = root/'preview.webm'
            cached.write_bytes(b'\x1aE\xdf\xa3preview')
            with patch('umi.viewer.server.preview_file', return_value=cached):
                status, body = request(f'/api/recordings/{key}/preview/video?v=test', {'Range': 'bytes=0-3'})
                self.assertEqual((status['status'], status['content_type'], body), (206, 'video/webm', b'\x1aE\xdf\xa3'))
                self.assertIn('immutable', status['extra']['Cache-Control'])
            with patch('umi.viewer.server.decode_frame', return_value=b'\xff\xd8jpeg') as decode:
                status, body = request(f'/api/recordings/{key}/frame?t=0.5')
                self.assertEqual((status['status'], status['content_type'], body), (200, 'image/jpeg', b'\xff\xd8jpeg'))
                decode.assert_called_once_with(path, .5)
            status, body = request(f'/api/recordings/{key}/frame?t=invalid')
            self.assertEqual(status['status'], 400)
            status, body = request('/../data.py')
            self.assertEqual(status['status'], 404)
            status, body = request('/app.mjs')
            self.assertEqual(status['content_type'], 'text/javascript')


class FrameDecodeTests(unittest.TestCase):
    def setUp(self):
        from umi.viewer import video as media
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        environment = patch.dict('os.environ', {'UMI_VIEW_CACHE': self.temp.name})
        environment.start(); self.addCleanup(environment.stop)
        media._decode_cached.cache_clear()
        self.addCleanup(media._decode_cached.cache_clear)

    def test_invalid_times_are_rejected_before_starting_decoder(self):
        for seconds in (-1, float('nan'), float('inf'), 86401):
            with patch('umi.viewer.video.subprocess.run') as execute:
                with self.assertRaises(ViewerDataError):
                    decode_frame(Path('input.mp4'), seconds)
                execute.assert_not_called()

    def test_decoder_outputs_jpeg_without_writing_video(self):
        with patch('umi.viewer.video.find_ffmpeg', return_value='/ffmpeg'), patch('umi.viewer.video.subprocess.run', return_value=SimpleNamespace(returncode=0, stdout=b'\xff\xd8jpeg', stderr=b'')) as execute:
            self.assertEqual(decode_frame(Path('input.mp4'), 17.35), b'\xff\xd8jpeg')
            command = execute.call_args.args[0]
            self.assertEqual(command[-1], 'pipe:1')
            self.assertEqual(command[command.index('-ss') + 1], '17.350000')

    def test_empty_decoded_frame_reports_error(self):
        with patch('umi.viewer.video.find_ffmpeg', return_value='/ffmpeg'), patch('umi.viewer.video.subprocess.run', return_value=SimpleNamespace(returncode=0, stdout=b'', stderr=b'')):
            with self.assertRaisesRegex(ViewerDataError, '没有可用画面'):
                decode_frame(Path('input.mp4'), 0)


class ViewerCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        environment = patch.dict('os.environ', {'UMI_VIEW_CACHE': str(self.root/'cache')})
        environment.start(); self.addCleanup(environment.stop)
        self.video = self.root/'source.mp4'
        self.video.write_bytes(b'original video')
        media._decode_cached.cache_clear()
        self.addCleanup(media._decode_cached.cache_clear)

    def test_failed_publish_keeps_old_cache_and_removes_partial_file(self):
        target = self.root/'saved.json'
        target.write_bytes(b'complete')
        with self.assertRaises(RuntimeError):
            with cache.atomic_output(target) as temporary:
                temporary.write_bytes(b'partial')
                raise RuntimeError('interrupted')
        self.assertEqual(target.read_bytes(), b'complete')
        self.assertEqual(list(self.root.glob('.building-*')), [])

    def test_first_frame_survives_memory_reset_and_repeated_frames_are_cached(self):
        response = SimpleNamespace(returncode=0, stdout=b'\xff\xd8jpeg', stderr=b'')
        with patch.object(media, 'find_ffmpeg', return_value='/ffmpeg'), patch.object(media.subprocess, 'run', return_value=response) as run:
            media.decode_frame(self.video, 0)
            media._decode_cached.cache_clear()
            media.decode_frame(self.video, 0)
            self.assertEqual(run.call_count, 1)
            media.decode_frame(self.video, 1.5)
            media.decode_frame(self.video, 1.5)
            self.assertEqual(run.call_count, 2)
            self.video.write_bytes(b'changed input')
            media.decode_frame(self.video, 0)
            self.assertEqual(run.call_count, 3)

    def test_preview_work_is_deduplicated_and_ready_file_reused(self):
        entered, release = threading.Event(), threading.Event()
        def encode(video, target):
            entered.set(); release.wait(5)
            with cache.atomic_output(target) as temporary:
                temporary.write_bytes(b'\x1aE\xdf\xa3preview')
        with patch.object(media, 'find_ffmpeg', return_value='/ffmpeg'), patch.object(media, '_encode_preview', side_effect=encode) as encoder:
            try:
                self.assertEqual(media.preview_status(self.video)['status'], 'preparing')
                self.assertTrue(entered.wait(3))
                self.assertEqual(media.preview_status(self.video)['status'], 'preparing')
                self.assertEqual(encoder.call_count, 1)
            finally:
                release.set()
                media.preview_service.wait_for(self.video, timeout=5)
            state = media.preview_status(self.video)
            self.assertEqual(state['status'], 'ready')
            self.assertEqual(media.preview_file(self.video, state['version']).read_bytes(), b'\x1aE\xdf\xa3preview')
            with self.assertRaises(ValueError):
                media.preview_file(self.video, 'stale-version')
            self.assertEqual(encoder.call_count, 1)

    def test_rear_preview_retains_crop_and_frame_grid_in_background_job(self):
        clip = media.RearClip((240, 240, 1440, 1440), 12, 2, 3)

        def run(command, **kwargs):
            video_filter = command[command.index('-vf') + 1]
            self.assertIn('trim=start_frame=12', video_filter)
            self.assertIn('crop=1440:1440:240:240', video_filter)
            self.assertEqual(command[command.index('-frames:v') + 1], '3')
            Path(command[-1]).write_bytes(b'\x1aE\xdf\xa3preview')
            return SimpleNamespace(returncode=0, stderr=b'')

        with patch.object(media, 'find_ffmpeg', return_value='/ffmpeg'), patch.object(media.subprocess, 'run', side_effect=run):
            target = media._preview_target(self.video, clip)
            self.assertNotEqual(target, media._preview_target(self.video))
            media.preview_status(self.video, clip)
            media.preview_service.wait_for(self.video, clip, timeout=5)
            self.assertEqual(media.preview_status(self.video, clip)['status'], 'ready')
            self.assertEqual(media.preview_file(self.video, target.stem, clip), target)

    def test_failed_encoder_never_publishes_partial_preview(self):
        def run(command, **kwargs):
            Path(command[-1]).write_bytes(b'partial')
            return SimpleNamespace(returncode=1, stderr=b'encoder failed')
        with patch.object(media, 'find_ffmpeg', return_value='/ffmpeg'), patch.object(media.subprocess, 'run', side_effect=run):
            target = media._preview_target(self.video)
            with self.assertRaisesRegex(ValueError, 'encoder failed'):
                media._encode_preview(self.video, target)
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.glob('.building-*')), [])
        self.assertEqual(self.video.read_bytes(), b'original video')


class BodyTrackTests(unittest.TestCase):
    def test_derived_tracks_match_rigid_transforms_with_rotating_levers(self):
        rotations = Rotation.from_euler('xyz', [[.1, -.2, .3], [2., -.7, 1.], [-1., .4, -.6]])
        positions = np.array([[1., 2., 3.], [-2., .5, 4.], [0., -3., 2.]])
        camera_rotation = Rotation.from_euler('xyz', [np.pi, .2, -.3])
        camera_translation = np.array([.02, -.04, .1])
        imu_rotation = Rotation.from_euler('xyz', [-.6, .8, 2.])
        imu_translation = np.array([-.01, .03, .02])
        settings = dict(T_camera_flange=dict(R_rows=camera_rotation.as_matrix().tolist(), t_m=camera_translation.tolist()),
            measurements=dict(front=dict(q_xyzw=imu_rotation.as_quat().tolist(), p=imu_translation.tolist())))
        derived = derive_body_tracks([0., .1, .2],
            dict(position=positions.tolist(), quaternion=rotations.as_quat().tolist()), settings)
        camera_expected_rotation = rotations * camera_rotation.inv()
        camera_expected_position = positions - camera_expected_rotation.apply(camera_translation)
        imu_expected_rotation = camera_expected_rotation * imu_rotation.inv()
        imu_expected_position = camera_expected_position - imu_expected_rotation.apply(imu_translation)
        for name, expected_rotation, expected_position in (
                ('camera', camera_expected_rotation, camera_expected_position),
                ('imu', imu_expected_rotation, imu_expected_position)):
            np.testing.assert_allclose(derived[name]['position'], expected_position, atol=1e-12)
            np.testing.assert_allclose(Rotation.from_quat(derived[name]['quaternion']).as_matrix(),
                                       expected_rotation.as_matrix(), atol=1e-12)

    def test_viewer_pose_reader_import_does_not_load_numerical_packages(self):
        command = ('import sys; from umi.viewer.trajectory import derive_body_tracks; assert not ({"numpy", "scipy", "gtsam"} & sys.modules.keys())')
        subprocess.run([sys.executable, '-c', command], check=True)

    def test_invalid_external_rotations_are_rejected(self):
        track = dict(position=[[0., 0., 0.]] * 2, quaternion=[[0., 0., 0., 1.]] * 2)
        for rotation in (np.diag([-1., 1., 1.]), np.diag([1., 1., 1.01]), np.full((3, 3), np.nan)):
            with self.subTest(rotation=rotation):
                settings = dict(T_camera_flange=dict(R_rows=rotation.tolist(), t_m=[0., 0., 0.]))
                with self.assertRaises(ValueError):
                    derive_body_tracks([0., .1], track, settings)


"""场景内原片：先放视频、后登记，保留原片身份并避免重复复制。"""


class SceneVideoLayoutTests(unittest.TestCase):
    def setUp(self):
        self.f = self.enterContext(SceneWorkflowWorkspace())
        for override in (
            patch.object(kit_inputs, 'KITS', self.f.root / 'kits'),
            patch.object(registry, 'get', return_value={}),
            patch.object(registry, 'pin', side_effect=lambda serial: self.f.device_pins[serial]),
            patch.object(registry, 'read_insv_serial', side_effect=lambda path: 'SERIAL_' + Path(path).read_text().split('_')[0]),
        ):
            override.start()
            self.addCleanup(override.stop)
        write_kit('rig', {arm: dict(serial=serial, intrinsics=dict(front='measured', rear='factory'), gripper=dict(flange_camera='flange_camera.json')) for arm, serial in (dict(left='SERIAL_left', right='SERIAL_right')).items()})

    def test_auto_uses_mapping_sources_when_the_batch_has_them(self):
        batch = self.f.scene.root / 'auto_mapping'
        mapping = batch / 'mapping/map.insv'
        mapping.parent.mkdir(parents=True)
        mapping.write_text('mapping')
        collection = normalize_collection(dict(
            schema_version=3,
            processing=dict(backend=dict(mode='auto', auto_order=['scene_map', 'poster_vio'])),
            capture=dict(kit='rig', arms=['left']),
        ))
        for directory, expected in ((batch, True), (self.f.scene.root / 'auto_without_mapping', False)):
            with self.subTest(directory=directory):
                has_mapping = bool(raw_recordings.insv_files(directory / 'mapping'))
                self.assertEqual(batches.mapping_requirements(collection, has_mapping=has_mapping),
                                 (expected, False))

    def test_prepared_scene_and_batch_are_discovered_without_copying_local_videos(self):
        scene = self.f.root / 'scenes/shelf'
        batch = scene / '20261104_001'
        mapping = batch / 'mapping/VID_20261104_090000_00_001.INSV'
        mapping.parent.mkdir(parents=True)
        mapping.write_text('left_mapping')
        infos = []
        for arm in ('left', 'right'):
            path = batch / 'take_001' / arm / 'VID_20261104_100000_00_001.insv'
            path.parent.mkdir(parents=True)
            path.write_text(arm)
            infos.append(ingest.RecordingMetadata(path, 'SERIAL_' + arm, artifact_identity.file_hash(path), 1000., 8.))
        before = {path: (path.read_bytes(), path.stat().st_ino) for path in scene.rglob('*.insv')}
        write_yaml(batch / 'collection.yaml', dict(
            schema_version=3,
            processing=dict(map=dict(layout='auto', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(description='', kit='rig', arms=['left', 'right']),
        ))
        with patch.object(ingest, 'scan_raw_videos', return_value=(infos, [])):
            preview = processing_batch.prepare_batch(batch, dry_run=True)
        self.assertEqual(len(preview['episodes']), 1)
        self.assertEqual(preview['episodes'][0]['name'], 'take_001')
        self.assertFalse((scene / 'collection.yaml').exists())
        self.assertFalse((batch / '.pipeline/manifest.yaml').exists())
        self.assertFalse((scene / '.scene.lock').exists())
        with patch.object(ingest, 'scan_raw_videos', return_value=(infos, [])):
            processing_batch.prepare_batch(batch)
        manifest = batch / '.pipeline/manifest.yaml'
        episode = episode_inputs.read_episode(batch / 'take_001')
        self.assertEqual(episode.recordings, {arm: infos[index].path for index, arm in enumerate(('left', 'right'))})
        self.assertEqual(batch_inputs.read_batch(manifest).scene.recordings['left'], mapping)
        self.assertEqual({path: (path.read_bytes(), path.stat().st_ino) for path in scene.rglob('*.insv')}, before)
        self.assertEqual(episode.recording_refs['left']['path'], 'left/' + infos[0].path.name)

    def test_registering_prepared_batch_preserves_videos_and_rejects_other_content(self):
        batch = self.f.scene.root / 'prepared'
        video = batch / 'take_001/left/VID.insv'
        video.parent.mkdir(parents=True)
        video.write_text('left')
        manifest = write_batch(self.f.scene.root, batch.name, kit='rig')
        self.assertEqual(video.read_text(), 'left')
        self.assertEqual(layout.owner(manifest), batch)
        before = {path: (path.read_bytes(), path.stat().st_ino) for path in batch.rglob('*') if path.is_file()}
        self.assertEqual(batches.save_record(batches.read_inputs(batch, require_mapping=False)), manifest)
        self.assertEqual({path: (path.read_bytes(), path.stat().st_ino) for path in batch.rglob('*') if path.is_file()}, before)
        other = self.f.scene.root / 'other'
        write_yaml(other / 'take_001/.pipeline/take.yaml', dict(schema_version=5))
        with self.assertRaisesRegex(ValueError, '只允许'):
            write_batch(self.f.scene.root, other.name, kit='rig')

    def test_external_same_named_videos_are_separated_by_actual_arm(self):
        manifest = write_batch(self.f.scene.root, 'external', kit='rig')
        session = batch_inputs.read_batch(manifest)
        paths = {}
        for arm in ('left', 'right'):
            path = self.f.root / 'sd' / arm / 'VID.insv'
            path.parent.mkdir(parents=True)
            path.write_text(arm)
            paths[arm] = path
        episode = episode_inputs.read_episode(write_task(session, 'take_001', paths))
        for arm in ('left', 'right'):
            self.assertEqual(episode.recordings[arm], layout.owner(manifest) / 'take_001' / arm / 'VID.insv')
            self.assertEqual(paths[arm].read_bytes(), episode.recordings[arm].read_bytes())

    def test_pending_pair_is_relocated_after_success_and_dry_run_keeps_sources(self):
        manifest = write_batch(self.f.scene.root, 'pair_later', kit='rig')
        infos = [ingest.RecordingMetadata(path, 'SERIAL_' + arm, artifact_identity.file_hash(path), 1000., 8.)
                 for arm, path in self.f.recording_paths.items()]
        with patch.object(ingest, 'scan_raw_videos', return_value=(infos[:1], [])):
            first = ingest.register_recordings(batch_inputs.read_batch(manifest))
        pending = Path(first['pending'][0]['path'])
        self.assertEqual(pending.parent, layout.owner(manifest) / 'pending/left')
        self.assertTrue(pending.is_file())
        self.assertFalse((layout.owner(manifest) / 'take_001').exists())
        with patch.object(ingest, 'scan_raw_videos', return_value=(infos, [])):
            ingest.register_recordings(batch_inputs.read_batch(manifest), dry_run=True)
            self.assertTrue(pending.is_file())
            self.assertFalse((layout.owner(manifest) / 'take_001').exists())
            result = ingest.register_recordings(batch_inputs.read_batch(manifest))
        episode = episode_inputs.read_episode(Path(result['episodes'][0]['path']))
        self.assertFalse((layout.owner(manifest) / 'pending').exists())
        for arm in ('left', 'right'):
            self.assertEqual(episode.recordings[arm].parent, episode.root / arm)
            self.assertTrue(self.f.recording_paths[arm].is_file())

    def test_prearranged_tasks_do_not_mix_even_when_file_times_are_unknown(self):
        batch = self.f.scene.root / 'prearranged'
        infos = []
        for name in ('take_010', 'take_011'):
            for arm in ('left', 'right'):
                path = batch / name / arm / 'VID.insv'
                path.parent.mkdir(parents=True)
                path.write_text(arm + '_' + name)
                infos.append(ingest.RecordingMetadata(path, 'SERIAL_' + arm, artifact_identity.file_hash(path), None, 8.))
        manifest = write_batch(self.f.scene.root, batch.name, kit='rig')
        before = {info.path: info.path.stat().st_ino for info in infos}
        with patch.object(ingest, 'scan_raw_videos', return_value=(infos, [])):
            result = ingest.register_recordings(batch_inputs.read_batch(manifest))
        self.assertEqual(result['status'], 'ok')
        self.assertEqual([item['name'] for item in result['episodes']], ['take_010', 'take_011'])
        for item in result['episodes']:
            episode = episode_inputs.read_episode(Path(item['path']))
            for arm, path in episode.recordings.items():
                self.assertEqual(path.read_text(), arm + '_' + item['name'])
        self.assertEqual({info.path: info.path.stat().st_ino for info in infos}, before)

    def test_multiple_candidates_in_one_task_are_retained_for_confirmation(self):
        for mode in ('flat', 'nested'):
            with self.subTest(mode=mode):
                batch = self.f.scene.root / ('ambiguous_' + mode)
                infos = []
                for arm, name in (('left', 'one'), ('left', 'two'), ('right', 'one')):
                    root = batch / 'take_001'
                    root /= arm
                    if mode == 'nested' and name == 'two':
                        root /= 'extra'
                    path = root / (name + '.insv')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(arm + '_' + name)
                    infos.append(ingest.RecordingMetadata(path, 'SERIAL_' + arm, artifact_identity.file_hash(path), None, 8.))
                manifest = write_batch(self.f.scene.root, batch.name, kit='rig')
                with patch.object(ingest, 'scan_raw_videos', return_value=(infos, [])):
                    result = ingest.register_recordings(batch_inputs.read_batch(manifest))
                self.assertEqual(result['episodes'], [])
                self.assertEqual({item['status'] for item in result['pending']}, {'ambiguous_task'})
                self.assertEqual(len(result['pending']), 3)
                self.assertFalse((batch / 'pending').exists())
                self.assertTrue(all(info.path.exists() for info in infos))

    def test_import_does_not_reference_another_batchs_mutable_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root / 'first/left/VID.insv'
            original.parent.mkdir(parents=True)
            original.write_text('left')
            target = root / 'second/left'
            imported = raw_recordings.import_video(original, target, metadata=metadata.inspect(original))
            self.assertEqual(imported, target / original.name)
            original.write_text('changed')
            self.assertEqual(imported.read_text(), 'left')

    def test_batch_discovery_scans_only_raw_arm_directories_and_pending(self):
        batch = self.f.root / 'discovery'
        wanted = ['take_001/left/a.INSV', 'take_001/right/b.insv',
                  'take_002/left/extra/c.insv', 'pending/right/d.insv']
        ignored = ['take_001/results/left/output.insv', 'take_001/.pipeline/cache/raw.insv',
                   'take_002/videos/left/old.insv',
                   'mapping/left/map.insv', '.hidden/left/hidden.insv',
                   'results/left/result.insv', 'cache/left/cache.insv']
        for name in wanted + ignored:
            path = batch / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        def inspect(path):
            return ingest.RecordingMetadata(path, 'SERIAL_left', artifact_identity.file_hash(path), None, 8.)
        with patch.object(ingest, 'inspect_recording', side_effect=inspect):
            found, errors = ingest.scan_raw_videos(batch_inputs_task_manifest.batch_video_sources(batch))
        self.assertEqual(errors, [])
        self.assertEqual({item.path for item in found}, {batch / name for name in wanted})

    def test_legacy_and_mixed_tasks_are_rejected_without_changing_videos(self):
        for mode in ('legacy', 'mixed'):
            with self.subTest(mode=mode):
                batch = self.f.scene.root / mode
                infos = []
                for arm in ('left', 'right'):
                    root = batch / 'take_001'
                    if mode == 'legacy' or arm == 'left':
                        root /= 'videos'
                    path = root / arm / 'VID.insv'
                    path.parent.mkdir(parents=True)
                    path.write_text(arm)
                    infos.append(ingest.RecordingMetadata(path, 'SERIAL_' + arm, artifact_identity.file_hash(path), None, 8.))
                before = {item.path: (item.path.read_bytes(), item.path.stat().st_ino) for item in infos}
                with self.assertRaisesRegex(ValueError, '未登记任务只允许'):
                    write_batch(self.f.scene.root, batch.name, kit='rig')
                self.assertEqual({item.path: (item.path.read_bytes(), item.path.stat().st_ino) for item in infos}, before)
                self.assertFalse(layout.metadata(batch, 'manifest.yaml').exists())

    def test_incomplete_task_accepts_peer_without_copying_original(self):
        batch = self.f.scene.root / 'supplement'
        left = batch / 'take_001/left/VID.insv'
        left.parent.mkdir(parents=True)
        left.write_text('left')
        manifest = write_batch(self.f.scene.root, batch.name, kit='rig')
        inode = left.stat().st_ino
        session = batch_inputs.read_batch(manifest)
        task = write_task(session, 'take_001', dict(left=left))
        current = episode_inputs.read_episode(task)
        clips = dict(current.recordings, right=self.f.recording_paths['right'])
        metadata = [ingest.RecordingMetadata(clip, 'SERIAL_' + arm, artifact_identity.file_hash(clip), 1000., 8.)
                    for arm, clip in clips.items()]
        with patch.object(ingest, 'scan_raw_videos', return_value=(metadata, [])):
            ingest.register_recordings(session)
        episode = episode_inputs.read_episode(task)
        self.assertEqual(episode.recordings['left'], left)
        self.assertEqual(episode.recordings['right'], batch / 'take_001/right/right.insv')
        self.assertEqual(left.stat().st_ino, inode)
        self.assertFalse((batch / 'take_001/videos').exists())

    def test_flat_right_only_task_preserves_hand_identity_and_has_no_videos_layer(self):
        batch = self.f.scene.root / 'right_only'
        path = batch / 'take_001/right/VID.insv'
        path.parent.mkdir(parents=True)
        path.write_text('right')
        manifest = write_batch(self.f.scene.root, batch.name, kit='rig', arms=('right',))
        info = ingest.RecordingMetadata(path, 'SERIAL_right', artifact_identity.file_hash(path), None, 8.)
        with patch.object(ingest, 'scan_raw_videos', return_value=([info], [])):
            result = ingest.register_recordings(batch_inputs.read_batch(manifest))
        self.assertEqual(result['status'], 'ok')
        task = episode_inputs.read_episode(Path(result['episodes'][0]['path']))
        self.assertEqual(task.expected_arms, ('right',))
        self.assertEqual(task.recording_refs['right']['path'], 'right/VID.insv')
        self.assertFalse((task.root / 'videos').exists())
        self.assertFalse((task.root / 'left').exists())


class RelativeEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root/'run'
        self.run.mkdir()
        self.data = self.run/'published'
        self.times = np.arange(31)/20.
        self.left = np.tile(np.eye(4), (len(self.times), 1, 1))
        self.left[:, :3, :3] = Rotation.from_euler('z', self.times[:, None]).as_matrix()
        self.left[:, :3, 3] = np.column_stack([np.sin(self.times), self.times*.2, self.times*0])
        self.reference_pose = np.eye(4)
        self.reference_pose[:3, 3] = [.3, .1, .05]
        self.reference_pose[:3, :3] = Rotation.from_euler('z', 25., degrees=True).as_matrix()
        self.right = self.left @ self.reference_pose
        self.reference = dict(kind='umi_rigid_pair_reference', schema_version=1,
            measurement_note='synthetic independently specified fixture',
            T_left_flange_right_flange=self.reference_pose.tolist(), interval_s=[.1, 1.4],
            maximum_position_error_m=.01, maximum_rotation_error_deg=1., maximum_interpolation_gap_s=.25)
        self.reference_path = self.root/'reference.json'
        self.reference_path.write_text(json.dumps(self.reference))

    def write(self, *, confirmed=True, keep=None):
        assets = {}
        for arm, matrices in [('left', self.left), ('right', self.right)]:
            path = self.data/arm/'trajectory.csv'
            path.parent.mkdir(parents=True, exist_ok=True)
            indices = np.arange(len(self.times)) if arm == 'left' or keep is None else keep
            with path.open('w') as stream:
                writer = csv.writer(stream)
                writer.writerow(['t_episode_s', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
                for i in indices:
                    writer.writerow([self.times[i], *matrices[i, :3, 3], *Rotation.from_matrix(matrices[i, :3, :3]).as_quat()])
            assets[f'{arm}/trajectory.csv'] = provenance.file_hash(path)
        diagnostics = self.run/'evidence/diagnostics.json'
        diagnostics.parent.mkdir(parents=True, exist_ok=True)
        diagnostics.write_text('{}')
        manifest = dict(kind='umi_take', schema_version=10, status='ok', task_name='fixture',
            routing={},
            coordinates=dict(frame_id='poster:fixture', scope='task_poster', backend='poster_vio',
                             source_map=None, T_output_map=None,
                             T_output_board=poster_plane_frame_transform((1.0, 1.5)).tolist(),
                             axes='poster_plane', units='metres'),
            arms=dict(left='left', right='right'), assets=assets,
            evidence_assets={'diagnostics.json': provenance.file_hash(diagnostics)},
            synchronization=dict(confirmed=confirmed, offsets_s=dict(left=0., right=0.)),
            arm_results={arm: dict(fusion=dict(scene_map_priors_used=False,
                environment_poster=dict(status='fused'))) for arm in ('left', 'right')})
        (self.data/'take.json').write_text(json.dumps(manifest))

    def test_common_motion_and_coordinate_changes_preserve_relative_accuracy(self):
        common = np.eye(4)
        common[:3, :3] = Rotation.from_euler('xyz', [.4, -.2, 1.]).as_matrix()
        common[:3, 3] = [15., -3., 8.]
        self.left = common @ self.left
        self.right = common @ self.right
        self.write()
        result = evaluate_rigid_pair(self.run, self.reference_path)
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['alignment'], 'none')
        self.assertLess(result['position_error_m']['maximum'], 1e-12)
        self.assertLess(result['rotation_error_deg']['maximum'], 1e-10)
        np.testing.assert_allclose(relative_pose_series(self.left, self.right),
                                   np.tile(self.reference_pose, (len(self.times), 1, 1)), atol=1e-12)

    def test_translation_scale_and_yaw_biases_fail_without_fitting(self):
        for kind in ('position', 'scale', 'yaw'):
            with self.subTest(kind=kind):
                wrong = self.reference_pose.copy()
                if kind == 'position':
                    wrong[0, 3] += .03
                elif kind == 'scale':
                    wrong[:3, 3] *= 1.2
                else:
                    wrong[:3, :3] = wrong[:3, :3] @ Rotation.from_euler('z', 3., degrees=True).as_matrix()
                self.right = self.left @ wrong
                self.write()
                self.assertEqual(evaluate_rigid_pair(self.run, self.reference_path)['status'], 'failed')

    def test_unconfirmed_sync_and_sparse_data_cannot_pass(self):
        self.write(confirmed=False)
        result = evaluate_rigid_pair(self.run, self.reference_path)
        self.assertEqual(result['status'], 'not_ready')
        self.assertIn('synchronization_unconfirmed', result['not_ready_reasons'])
        self.write(keep=np.r_[0:5, 14:31])
        self.assertIn('interpolation_gap_exceeded', evaluate_rigid_pair(self.run, self.reference_path)['not_ready_reasons'])

    def test_corrupt_assets_and_out_of_range_interval_are_rejected(self):
        self.write()
        (self.data/'right/trajectory.csv').write_text('corrupt')
        with self.assertRaisesRegex(ValueError, '内容已变'):
            evaluate_rigid_pair(self.run, self.reference_path)
        self.write()
        self.reference['interval_s'] = [0., 2.]
        self.reference_path.write_text(json.dumps(self.reference))
        with self.assertRaisesRegex(ValueError, '完整落在'):
            evaluate_rigid_pair(self.run, self.reference_path)


class TakeExclusionStoreAndServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_exclusions_store_atomic_roundtrip_and_validation(self):
        from umi.store.exclusions import (
            EXCLUSIONS_FILENAME,
            exclusion_file,
            read_excluded_takes,
            set_take_excluded,
            take_exclusion,
        )

        batch = self.root / '20261209_001'
        take = batch / 'take_002'
        take.mkdir(parents=True)

        self.assertEqual(read_excluded_takes(batch), {})
        self.assertIsNone(take_exclusion(take))

        updated = set_take_excluded(batch, 'take_002', excluded=True, reason='  画面晃动  ')
        self.assertIn('take_002', updated)
        self.assertEqual(updated['take_002']['reason'], '画面晃动')
        self.assertTrue(updated['take_002']['excluded_at'])
        self.assertEqual(exclusion_file(batch), batch / EXCLUSIONS_FILENAME)
        self.assertTrue((batch / EXCLUSIONS_FILENAME).is_file())
        self.assertEqual(take_exclusion(take)['reason'], '画面晃动')

        # 恢复最后一条后自动清理空文件
        cleared = set_take_excluded(batch, 'take_002', excluded=False)
        self.assertEqual(cleared, {})
        self.assertFalse((batch / EXCLUSIONS_FILENAME).exists())
        self.assertIsNone(take_exclusion(take))

        # 非法 take 名称与损坏 JSON 均报错
        for bad_name in ('', '../escape', 'a/b', '.hidden', ' take_001'):
            with self.assertRaisesRegex(ValueError, 'take 名称'):
                set_take_excluded(batch, bad_name, excluded=True)
        (batch / EXCLUSIONS_FILENAME).write_text('{bad json', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '无法解析排除清单'):
            read_excluded_takes(batch)

    def test_viewer_http_exclusion_toggle_and_security_checks(self):
        import urllib.error
        import urllib.request
        from umi.viewer.server import ViewerHTTPServer

        with SceneWorkflowWorkspace() as f:
            f.build_scene()
            from umi.solve import schedule as scene_schedule

            scene_schedule.run_episode(f.episode_path)
            catalog = RecordingCatalog(f.root)
            listing = catalog.scan()
            self.assertEqual(len(listing['recordings']), 1)
            entry = listing['recordings'][0]
            key = entry['id']
            self.assertTrue(entry['excludable'])
            self.assertFalse(entry['excluded'])

            server = ViewerHTTPServer(('127.0.0.1', 0), catalog)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.shutdown)
            self.addCleanup(server.server_close)
            base = f'http://127.0.0.1:{server.server_port}'

            def post_json(path: str, payload: dict, *, headers: dict | None = None):
                data = json.dumps(payload).encode('utf-8')
                req = urllib.request.Request(
                    f'{base}{path}',
                    data=data,
                    method='POST',
                    headers={'Content-Type': 'application/json', **(headers or {})},
                )
                with urllib.request.urlopen(req) as resp:
                    return resp.status, json.loads(resp.read().decode('utf-8'))

            # 1. 同源标记废片
            status, body = post_json(
                f'/api/recordings/{key}/exclusion',
                {'excluded': True, 'reason': '误碰夹爪'},
                headers={'Origin': base},
            )
            self.assertEqual(status, 200)
            self.assertTrue(body['excluded'])
            self.assertEqual(body['excluded_reason'], '误碰夹爪')
            self.assertTrue((f.batch_root / 'excluded_takes.json').is_file())

            # 2. GET /api/recordings 与 /playback 同步体现已排除状态
            with urllib.request.urlopen(f'{base}/api/recordings') as resp:
                listed = json.loads(resp.read().decode('utf-8'))['recordings'][0]
            self.assertTrue(listed['excluded'])
            with urllib.request.urlopen(f'{base}/api/recordings/{key}/playback') as resp:
                playback = json.loads(resp.read().decode('utf-8'))
            self.assertTrue(playback['excludable'])
            self.assertTrue(playback['excluded'])

            # 3. 跨源写请求被 403 拦截
            with self.assertRaises(urllib.error.HTTPError) as err:
                post_json(
                    f'/api/recordings/{key}/exclusion',
                    {'excluded': False},
                    headers={'Origin': 'http://evil.example:9999'},
                )
            self.assertEqual(err.exception.code, 403)

            # 4. 非法参数 400、未知录像 ID 404
            with self.assertRaises(urllib.error.HTTPError) as err:
                post_json(f'/api/recordings/{key}/exclusion', {'excluded': 'yes'})
            self.assertEqual(err.exception.code, 400)
            with self.assertRaises(urllib.error.HTTPError) as err:
                post_json('/api/recordings/0123456789abcdef0123/exclusion', {'excluded': True})
            self.assertEqual(err.exception.code, 404)

            # 5. 恢复有效后自动清理 excluded_takes.json
            status, body = post_json(f'/api/recordings/{key}/exclusion', {'excluded': False})
            self.assertEqual(status, 200)
            self.assertFalse(body['excluded'])
            self.assertFalse((f.batch_root / 'excluded_takes.json').exists())



