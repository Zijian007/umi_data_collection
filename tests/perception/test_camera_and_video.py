"""相机模型、帧处理、标签检测与共享解码。"""

from __future__ import annotations

from umi.infra.paths import PROJECT_ROOT
from tests.fakes.registry import FIXTURES_DIR, v2_calibration_bundle
from tests.fakes.poster_vio import observation, selected_tag_frames, solve_joint_poster_imu
from tests.fakes.scene_workspace import (
    PosterIndependentWorkspace, PosterVioWorkspace, ProcessingWorkspace,
    RegistryVersionWorkspace, SceneFallbackWorkspace, SceneWorkflowWorkspace,
    bright_markers, independent_poster_fixture, make_poster_inputs,
    poster_fusion_fixture, poster_layout_fixture, poster_pose,
    poster_recording, scene_motion, vio_input,
)
from tests.fakes.calibration_workspace import calibration_simulation, factory_bundle, native_mei, sample_trajectory
import csv
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from umi.config import reconstruction
from umi.config.collection_schema import normalize_collection
from umi.config.reconstruction import load_reconstruction
from umi.core import frame
from umi.core.frame import output_frame_rate
from umi.core.geometry import (
    camera_from_flange,
    compose_pose_series,
    describe_flange_frame,
    flange_frame_definition,
    imu_from_camera,
)
from umi.devices.x3 import extraction
from umi.infra import provenance
from umi.infra.files import write_yaml
from umi.infra.terminal import Console
from umi.perception.video.decode import VideoDecode
from umi.perception.gripper import sampling
from umi.perception.gripper.detection import FrameDetection, FrameDetector, MarkerDetector, crop_gray
from umi.perception.video.recording import RecordingData, RecordingPaths
from umi.perception.poster import detection as poster_detection
from umi.perception.poster import layout as poster_layout
from umi.perception.orb import merge as merge_frames
from umi.perception.video import lens as make_lens_video
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.estimation.fixed_map.fusion import SceneFusionQualityError
from umi.scene.episode.inputs import detections as measurements
from umi.scene.episode import routing as estimation
from umi.scene.episode.inputs import trim
from umi.scene.episode.inputs import prepare as recordings
from umi.scene.maps import binding as estimation_binding
from umi.store.coordinates import OutputCoordinates
from umi.store import layout
from umi.store.cache import StageCache
from umi.reconstruction.backend_result import BackendResult
from umi.scene.episode.inputs.prepare import EpisodeInputs


class CameraFrameTests(unittest.TestCase):
    def test_calibrated_crop_coordinates_are_preserved(self):
        self.assertEqual(frame.crop_xywh('right'), (1920, 0, 1920, 1920))
        self.assertEqual(frame.crop_xywh('left'), (0, 0, 1920, 1920))
        with self.assertRaises(ValueError):
            frame.crop_xywh('auto')

    def test_recording_mode_recognition_is_preserved(self):
        cases = [
            ([{'w': 3840, 'h': 1920}], frame.PROFILE),
            ([(3840, 1920)], frame.PROFILE),
            ([(5760, 2880)], 'unknown'),
            ([(1920, 960)], 'unknown'),
            ([{'w': 2880, 'h': 2880}], 'x3_360_5k7_30'),
            ([{'w': 1920, 'h': 1080}], 'unknown'),
            ([{'w': 0, 'h': 1920}], 'unknown'),
            ([{'w': 2880, 'h': 2880}] * 2, 'unknown'),
            ([], 'unknown'),
        ]
        for streams, expected in cases:
            with self.subTest(streams=streams):
                self.assertEqual(frame.detect_profile_from_streams(streams), expected)

    def test_pixel_centre_scaling_preserves_normalized_rays(self):
        intrinsics = dict(fx=510.0, fy=512.0, cx=723.0, cy=720.0, k1=.03)
        pixel = (875.0, 413.0)
        for size in (360, 720, 960, 1440):
            with self.subTest(size=size):
                scaled = frame.scale_intrinsics(intrinsics, 1440, size)
                for coordinate, focal, centre in zip(pixel, ('fx', 'fy'), ('cx', 'cy')):
                    resized_coordinate = (coordinate + .5) * size / 1440 - .5
                    self.assertAlmostEqual((resized_coordinate-scaled[centre])/scaled[focal],
                                           (coordinate-intrinsics[centre])/intrinsics[focal])
                self.assertEqual(scaled['k1'], intrinsics['k1'])
        self.assertEqual(frame.scale_intrinsics(intrinsics, 1440, 1440), intrinsics)

    def test_geometry_record_uses_fixed_crop_and_configured_output_size(self):
        geometry = frame.geometry_record(960, mode='dual')
        self.assertEqual(geometry['slam_video_px'], [960, 960])
        self.assertEqual(geometry['front_lens']['crop_xywh'], [1920, 0, 1920, 1920])
        self.assertEqual(geometry['frame_step'], 2)
        self.assertTrue(geometry['rear_lens']['used'])
        self.assertAlmostEqual(geometry['fps_used'], 30000/1001)

    def test_unsupported_recording_is_refused_before_reading_imu(self):
        for width, height in ((2880, 2880), (5760, 2880), (1920, 960)):
            with self.subTest(resolution=(width, height)), \
                    patch.object(extraction, 'video_stream_info', return_value={'video_streams': [{'w': width, 'h': height}]}), \
                    patch.object(extraction, 'read_imu_and_meta') as read_imu:
                with self.assertRaises(extraction.Refused):
                    extraction.extract(Path('unsupported.insv'), Path('/unused'))
                read_imu.assert_not_called()


class CameraGeometryTests(unittest.TestCase):
    def test_flange_frame_definition_and_description(self):
        geometry = {
            'status': 'MEASURED_HAND_EYE',
            'units': 'metres',
            'arm': 'right',
            'flange_link': 'arm_r_end_link',
            'T_camera_flange': {
                'R_rows': Rotation.from_euler('xyz', [0.35, 0.0, np.pi]).as_matrix().tolist(),
                't_m': [0.0004, 0.0758, -0.0477],
            },
        }
        frame = flange_frame_definition(geometry)
        self.assertEqual(frame['flange_link'], 'arm_r_end_link')
        self.assertEqual(frame['arm'], 'right')
        self.assertEqual(frame['status'], 'MEASURED_HAND_EYE')
        text = describe_flange_frame(frame)
        self.assertIn('arm_r_end_link', text)
        self.assertIn('MEASURED_HAND_EYE', text)
        extrinsic = camera_from_flange(geometry)
        np.testing.assert_allclose(extrinsic[:3, :3].T @ extrinsic[:3, :3], np.eye(3), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(extrinsic[:3, :3])), 1.0, places=6)

    def test_pose_chain_matches_homogeneous_transforms_with_nonzero_levers(self):
        measured = dict(q_xyzw=Rotation.from_euler('xyz', [.2, -.4, .7]).as_quat(), p=[.03, -.02, .01])
        flange = dict(T_camera_flange=dict(R_rows=Rotation.from_euler('y', -.3).as_matrix(), t_m=[.02, 0., -.15]))
        extrinsic = imu_from_camera(measured) @ camera_from_flange(flange)
        positions = np.array([[3., -2., 1.], [4., 1., 2.]])
        quaternions = Rotation.from_euler('xyz', [[.1, .2, .3], [-.2, .4, 1.]]).as_quat()
        p, q = compose_pose_series(positions, -quaternions, extrinsic)
        body = np.tile(np.eye(4), (2, 1, 1))
        body[:, :3, :3] = Rotation.from_quat(quaternions).as_matrix()
        body[:, :3, 3] = positions
        expected = body @ extrinsic
        np.testing.assert_allclose(p, expected[:, :3, 3], atol=1e-14)
        np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(), expected[:, :3, :3], atol=1e-14)
        self.assertTrue(np.all(q[:, 3] >= 0))
        self.assertGreater(p[0, 0], 2.)  # 换算不会把场景原点移到本段起点。


class ConversionTrace:
    def __init__(self):
        self.converter = av.video.reformatter.VideoReformatter()
        self.frames = []

    def reformat(self, frame, **kwargs):
        self.frames.append((frame.width, frame.height, frame.format.name, frame.colorspace, frame.color_range))
        return self.converter.reformat(frame, **kwargs)


class FrameProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pixels = np.random.default_rng(42).integers(0, 256, (1920, 3840, 3), dtype=np.uint8)
        cls.rgb = av.VideoFrame.from_ndarray(pixels, format='rgb24')

    def test_planar_semiplanar_and_packed_formats_crop_before_gray_with_identical_pixels(self):
        roi = (601, 981, 1349, 1249)
        for name in ('yuv420p', 'yuvj420p', 'yuv422p', 'yuv444p', 'gray', 'rgb24',
                     'bgr24', 'rgba', 'bgr0', 'nv12', 'p010le', 'yuyv422', 'rgb565le'):
            with self.subTest(format=name):
                frame = self.rgb.reformat(format=name)
                expected = frame.to_ndarray(format='gray')[981:1249, 2521:3269]
                trace = ConversionTrace()
                actual = crop_gray(frame, roi, trace)
                np.testing.assert_array_equal(actual, expected)
                width, height, _, _, _ = trace.frames[0]
                self.assertLessEqual(width, 762)
                self.assertLessEqual(height, 282)
                self.assertEqual(actual.shape, (268, 748))

    def test_default_roi_is_the_only_region_sent_to_gray_converter(self):
        frame = self.rgb.reformat(format='yuv420p')
        trace = ConversionTrace()
        actual = crop_gray(frame, (600, 980, 1350, 1250), trace)
        self.assertEqual(trace.frames[0][:2], (750, 270))
        self.assertEqual(actual.shape, (270, 750))

    def test_colorspace_range_and_source_planes_are_preserved(self):
        frame = self.rgb.reformat(format='yuv420p')
        frame.colorspace, frame.color_range = 1, 1
        original_planes = [bytes(plane) for plane in frame.planes]
        trace = ConversionTrace()
        actual = crop_gray(frame, (600, 980, 1350, 1250), trace)
        self.assertEqual(trace.frames[0][3:], (frame.colorspace, frame.color_range))
        np.testing.assert_array_equal(actual, frame.to_ndarray(format='gray')[980:1250, 2520:3270])
        self.assertEqual([bytes(plane) for plane in frame.planes], original_planes)

    def test_crop_never_requests_a_full_source_image_conversion(self):
        class SourceFrame:
            def __init__(self, frame):
                self.frame = frame

            def __getattr__(self, name):
                return getattr(self.frame, name)

            def to_ndarray(self, *args, **kwargs):
                raise AssertionError('source frame must be cropped before conversion')

        pixels = crop_gray(SourceFrame(self.rgb), (600, 980, 1350, 1250), ConversionTrace())
        self.assertEqual(pixels.shape, (270, 750))

    def test_roi_at_last_pixel_keeps_exact_bounds_with_chroma_alignment(self):
        frame = self.rgb.reformat(format='yuv420p')
        roi = (1917, 1917, 1920, 1920)
        actual = crop_gray(frame, roi, ConversionTrace())
        expected = frame.to_ndarray(format='gray')[1917:1920, 3837:3840]
        np.testing.assert_array_equal(actual, expected)

    def test_detection_restores_native_coordinates_and_ignores_outside_duplicate(self):
        half = bright_markers(((0, 700, 1050), (1, 1000, 1050), (0, 100, 100)), shape=(1920, 1920))
        frame = av.VideoFrame.from_ndarray(np.column_stack((np.zeros_like(half), half)), format='gray')
        for fast in (False, True):
            with self.subTest(fast=fast):
                detector = FrameDetector((600, 980, 1350, 1250), mode='fast' if fast else 'full')
                detected = detector.detect(frame)
                self.assertAlmostEqual(detected.distance_px, 300., delta=.3)
                np.testing.assert_allclose(detected.centres[0], [719.5, 1069.5], atol=.3)
                np.testing.assert_allclose(detected.centres[1], [1019.5, 1069.5], atol=.3)


class SharedDecodingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.video = self.root / 'raw.mkv'
        front = bright_markers(((0, 700, 1050), (1, 1000, 1050)), shape=(1920, 1920))
        poster_recording(self.video, poster_layout_fixture([(12, 500, 500), (88, 900, 500)]), front=front, count=6)
        with av.open(str(self.video)) as container:
            self.frames = list(container.decode(video=0))
        self.times = np.array([float(frame.pts * frame.time_base) for frame in self.frames])
        self.queries = self.times[::2]
        self.digest = provenance.file_hash(self.video)
        self.settings = poster_detection.DetectionSettings(border_bits=1, ids=(12, 88))

    def prepare(self, cache, *, settings=None, queries=None):
        decoder = VideoDecode(self.video)
        sampled = sampling.SampledDetectionCache.open(
            self.video, cache, self.digest, self.queries if queries is None else queries, None, decoder=decoder)
        poster_detection.cached(self.video, cache / 'poster', settings or self.settings, decoder=decoder)
        return decoder, sampled

    def test_shared_outputs_are_byte_identical_to_independent_detection(self):
        cache = self.root / 'shared'
        decoder, sampled = self.prepare(cache)
        with patch('av.open', wraps=av.open) as opened:
            decoder.run()
        self.assertEqual(opened.call_count, 1)
        independent = self.root / 'independent'
        reference = sampling.SampledDetectionCache.open(self.video, independent, self.digest, self.queries, None)
        poster_detection.cached(self.video, independent / 'poster', self.settings)
        for actual, expected in (
            (sampled.directory / 'quick.npz', reference.directory / 'quick.npz'),
            (cache / 'poster/observations.npz', independent / 'poster/observations.npz'),
        ):
            self.assertEqual(actual.read_bytes(), expected.read_bytes())
        self.assertTrue(np.isfinite(sampled.quick_corners).all())
        with patch('av.open', side_effect=AssertionError('warm cache must not open video')):
            warmed, _ = self.prepare(cache)
            self.assertEqual(warmed.run(), [])

    def test_poster_change_does_not_invalidate_gripper_caches(self):
        cache = self.root / 'partial'
        decoder, sampled = self.prepare(cache)
        decoder.run()
        paths = [sampled.directory / 'quick.npz']
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}
        with patch.object(sampling.QuickDetection, 'consume', side_effect=AssertionError('quick cache')), \
                patch('av.open', wraps=av.open) as opened:
            changed, _ = self.prepare(cache, settings=replace(self.settings, frame_step=3))
            changed.run()
        self.assertEqual(opened.call_count, 1)
        self.assertEqual({p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}, before)
        with np.load(cache / 'poster/observations.npz') as observations:
            np.testing.assert_array_equal(observations['source_frame_indices'], [0, 3])

    def test_query_change_only_rescans_sampled_detection(self):
        cache = self.root / 'partial'
        decoder, original = self.prepare(cache)
        decoder.run()
        with patch.object(poster_detection.PosterDetection, 'consume', side_effect=AssertionError('poster cache')), \
                patch('av.open', wraps=av.open) as opened:
            changed, sampled = self.prepare(cache, queries=self.times[1::2])
            changed.run()
        self.assertEqual(opened.call_count, 1)
        self.assertNotEqual(original.directory, sampled.directory)
        np.testing.assert_array_equal(sampled.native_times_s, self.times[1::2])

    def test_shared_nearest_pts_never_extrapolates_and_ties_choose_previous(self):
        # Matroska 时间戳取整到毫秒；使用 16 ms 间隔，使中点在半帧容差内。
        queries = np.array([self.times[0] - .001, (self.times[1] + self.times[2]) / 2,
                            self.times[2], self.times[-1] + .001])
        decoder, sampled = self.prepare(self.root / 'pts', queries=queries)
        decoder.run()
        self.assertTrue(np.isnan(sampled.native_times_s[[0, 3]]).all())
        np.testing.assert_array_equal(sampled.native_times_s[[1, 2]], self.times[[1, 2]])
        self.assertTrue(np.isnan(sampled.quick_corners[[0, 3]]).all())

    def test_decode_failure_does_not_publish_any_detection_cache(self):
        cache = self.root / 'failed'
        decoder, _ = self.prepare(cache)
        container = MagicMock()
        container.__enter__.return_value = container
        container.streams.video = [SimpleNamespace(codec_context=SimpleNamespace(width=3840, height=1920),
                                                  average_rate=poster_detection.FPS_SRC)]

        def broken():
            yield self.frames[0]
            raise RuntimeError('truncated decode')

        container.decode.return_value = broken()
        with patch('av.open', return_value=container), self.assertRaisesRegex(RuntimeError, 'truncated'):
            decoder.run()
        self.assertFalse(list(cache.rglob('*.npz')))
        self.assertFalse(list(cache.rglob('*.json')))

    def test_consumer_validation_failure_does_not_publish_other_caches(self):
        cache = self.root / 'invalid'
        decoder, _ = self.prepare(cache)
        with patch.object(poster_detection.PosterDetection, 'finish', side_effect=ValueError('invalid observations')), \
                self.assertRaisesRegex(ValueError, 'invalid observations'):
            decoder.run()
        self.assertFalse(list(cache.rglob('*.npz')))

    def test_background_detection_failure_does_not_publish_other_caches(self):
        cache = self.root / 'background-failed'
        decoder, _ = self.prepare(cache)
        with patch.object(poster_detection.PosterDetection, 'consume', side_effect=ValueError('worker failed')), \
                self.assertRaisesRegex(ValueError, 'worker failed'):
            decoder.run()
        self.assertFalse(list(cache.rglob('*.npz')))
        self.assertFalse(list(cache.rglob('*.json')))

    def test_scene_prepares_all_caches_then_consumers_need_no_more_decode(self):
        batch = self.root / 'shelf/batch_001'
        write_yaml(batch / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared'), backend=dict(mode='scene_map')),
            capture=dict(kit='fixture', arms=['left'])))
        episode = SimpleNamespace(root=batch / 'take_001', recordings=dict(left=self.video),
            recording_refs=dict(left=dict(sha256=self.digest)),
            scene=SimpleNamespace(tag_layout=poster_layout.DEFAULT_LAYOUT,
                                  environment_tag_detection=True,
                                  poster_vio_base_tag_enabled=False,
                                  parameters=load_reconstruction()))
        prepared = SimpleNamespace(camera=SimpleNamespace(files=dict(tag_distance=Path('tags.json')), base_tag=None),
                                   video_times_s=self.queries, full_video_times_s=None)
        output = []
        inputs = EpisodeInputs(episode, {'left': prepared}, {'left': 0.}, batch, None, None,
                            Console('场景', line_sink=output.append))
        with patch('av.open', wraps=av.open) as opened:
            snapshot, = measurements.prepare_detection_group(inputs, ('left',), parallel=True)
        self.assertEqual(sum('检测完成' in line for line in output), 1)
        self.assertIn('左手 3/3 帧（海报 6 次）', output[-1])
        self.assertFalse(any('快速检测' in line for line in output))
        output.clear()
        with patch('av.open', side_effect=AssertionError('already prepared')):
            cached_snapshot, = measurements.prepare_detection_group(
                replace(inputs, detections={}), ('left',), parallel=True)
        self.assertIn('左手 3/3 帧（海报 6 次，缓存）', output[-1])
        self.assertTrue(cached_snapshot.report['cache_reused'])
        self.assertEqual(opened.call_count, 1)
        self.assertTrue(len(snapshot.observations.video_times_s))
        cache = layout.metadata(episode.root, 'cache')
        full = sampling.SampledDetectionCache.open(self.video, cache, self.digest, self.queries, None)
        with patch('av.open', side_effect=AssertionError('clipped quick scan should reuse source corners')), \
             patch.object(measurements, 'prepare_detections', side_effect=AssertionError('duplicate stage')):
            self.assertIs(measurements.prepare_task_detections(
                replace(inputs, directory=batch / 'fallback', detections={'left': snapshot}), 'left'),
                          snapshot)
            clipped = sampling.SampledDetectionCache.open(
                self.video, cache, self.digest, self.queries[1:], None, quick_source=full)
        np.testing.assert_array_equal(clipped.quick_corners, full.quick_corners[1:])
        np.testing.assert_array_equal(clipped.native_times_s, full.native_times_s[1:])
        with patch('av.open', side_effect=AssertionError('already prepared')):
            measurements.prepare_detections(episode, 'left', prepared)
            sampling.SampledDetectionCache.open(self.video, cache, self.digest, self.queries, None)
            board = poster_layout.load(poster_layout.DEFAULT_LAYOUT)
            result = poster_detection.cached(self.video, cache / 'environment_tags/left',
                poster_detection.DetectionSettings(border_bits=board.border_bits, ids=board.ids, dictionary=board.dictionary,
                                       minimum_side_px=episode.scene.parameters.poster.detection.minimum_side_px,
                                       minimum_decision_margin=0.0), layout=board)
        self.assertTrue(result['cache_reused'])

    def test_scene_map_without_poster_does_not_decode_tags_before_fallback(self):
        scene = SimpleNamespace(tag_layout=poster_layout.DEFAULT_LAYOUT, environment_tag_detection=False,
                                parameters=load_reconstruction())
        episode = SimpleNamespace(root=self.root / 'take_001', recordings={'left': self.video},
                                  recording_refs={'left': {'sha256': self.digest}}, scene=scene)
        recording = SimpleNamespace(camera=SimpleNamespace(files={}), video_times_s=self.times)
        inputs = EpisodeInputs(episode, {'left': recording}, {'left': 0.}, self.root, None, None, None)
        with patch('av.open', side_effect=AssertionError('map without poster should not decode')):
            self.assertIsNone(measurements.prepare_task_detections(inputs, 'left'))
        scene.environment_tag_detection = True
        with patch('av.open', wraps=av.open) as opened:
            snapshot = measurements.prepare_task_detections(inputs, 'left')
            self.assertIs(measurements.prepare_task_detections(replace(inputs, detections={'left': snapshot}), 'left'),
                          snapshot)
        self.assertEqual(opened.call_count, 1)
        self.assertGreater(len(snapshot.observations.tag_ids), 0)


class TagTrimmingTests(unittest.TestCase):
    def test_configuration_defaults_and_invalid_values(self):
        from umi.config.collection_schema import EdgeTrimPolicy

        doc = dict(schema_version=2, capture=dict(kit='rig', arms=['right']), processing=dict(backend=dict(mode='poster_vio')))
        self.assertEqual(normalize_collection(doc).edge_trim, EdgeTrimPolicy(enabled=True, minimum_missing_duration_s=1.0))
        doc['processing']['trim'] = dict(enabled=True)
        with self.assertRaisesRegex(ValueError, '未知字段'):
            normalize_collection(doc)
        doc['processing'].pop('trim')
        doc['processing']['edge_trim'] = dict(enabled=False)
        self.assertEqual(normalize_collection(doc).edge_trim, EdgeTrimPolicy(enabled=False, minimum_missing_duration_s=1.0))
        doc['processing']['edge_trim'] = dict(enabled=True)
        self.assertEqual(normalize_collection(doc).edge_trim, EdgeTrimPolicy(enabled=True, minimum_missing_duration_s=1.0))
        for value in (False, 0, -1, float('nan'), float('inf'), '1'):
            doc['processing']['edge_trim']['minimum_missing_duration_s'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_collection(doc)
        doc['processing']['edge_trim'] = dict(enabled='true')
        with self.assertRaises(ValueError):
            normalize_collection(doc)

    def test_stable_boundaries_ignore_isolated_detections_and_keep_internal_gap(self):
        self.assertEqual(trim.stable_interval([.1, 2., 2.1, 2.2, 7., 7.1, 7.2, 9.]), (2., 7.2))
        for times in ([], [1, 1.1], [1, 2, 3], [1, float('nan')]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                trim.stable_interval(times)
        self.assertEqual(trim.retained_interval((0., 10.), (.5, 9.5), 1.), (0., 10.))
        self.assertEqual(trim.retained_interval((0., 10.), (2., 8.), 1.), (2., 8.))

    def test_geometry_boundary_uses_two_tags_and_lens_clock_offsets(self):
        from scipy.spatial.transform import Rotation

        _, times, imu, _, extrinsics, trajectory, parameters, observations, board, measured, _, _ = poster_fusion_fixture()
        imu_rear = np.linalg.inv(extrinsics['rear'])
        rear = dict(measured, q_xyzw=Rotation.from_matrix(imu_rear[:3, :3]).as_quat().tolist(),
                    p=imu_rear[:3, 3].tolist())
        front = dict(rear, cam_time_offset_ns=23000000)
        recording = SimpleNamespace(camera=SimpleNamespace(measurements=dict(front=front, rear=rear)),
                                    video_times_s=times, imu=imu,
                                    parameters=trajectory)
        accepted, rejected = trim.reliable_times(observations, board, recording, parameters.poster)
        self.assertGreater(len(accepted), 3)
        np.testing.assert_allclose(accepted, observations.video_times_s - .01, atol=1e-9)
        # One tag cannot start/end the work interval, regardless of its pixel quality.
        single = replace(observations, usable=observations.usable & (np.arange(len(observations.tag_ids)) % 3 == 0))
        accepted, rejected = trim.reliable_times(single, board, recording, parameters.poster)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(rejected['insufficient_tags'], len(observations.video_times_s))

    def test_trim_and_vio_share_exact_pnp_hypotheses(self):

        from umi.perception.poster import pnp
        from umi.perception.poster.geometry import camera_model

        _, _, _, _, _, _, parameters, observations, board, measured, _, _ = poster_fusion_fixture()
        rows = observations.sample_indices == 0
        points = np.array([board.corners_m[tag] for tag in observations.tag_ids[rows]]).reshape(-1, 3)
        pixels = observations.corners_px[rows].reshape(-1, 2)
        solve = pnp.FrameCandidateCache()
        with patch.object(pnp, 'solve_frame_candidates', wraps=pnp.solve_frame_candidates) as solver:
            max_rms = parameters.poster.acceptance.maximum_reprojection_rms_px
            pnp.solve_frame(points, pixels, camera_model(measured), max_rms, solve_candidates=solve)
            pnp.solve_frame(points.copy(), pixels.copy(), camera_model(measured), 2 * max_rms, solve_candidates=solve)
            solver.assert_called_once()

    def test_pnp_branch_jump_does_not_form_stable_boundary(self):
        _, times, imu, _, _, trajectory, parameters, observations, board, measured, _, _ = poster_fusion_fixture()
        measured = dict(measured, q_xyzw=[0., 0., 0., 1.], p=[0., 0., 0.])
        recording = SimpleNamespace(camera=SimpleNamespace(measurements=dict(front=measured, rear=measured)),
                                    video_times_s=times, imu=imu,
                                    parameters=trajectory)
        bad = np.eye(4)
        bad[:3, :3] = np.diag([-1., -1., 1.])
        candidates = [(np.eye(4) if i % 2 == 0 else bad, 0.) for i in range(len(observations.video_times_s))]
        with patch.object(trim, 'solve_frame', side_effect=candidates):
            accepted, rejected = trim.reliable_times(observations, board, recording, parameters.poster)
        self.assertGreater(rejected['pnp_branch_jump'], 0)
        with self.assertRaises(ValueError):
            trim.stable_interval(accepted)

    def inputs(self, root, mode='poster_vio', arms=('left', 'right')):
        from umi.config.collection_schema import EdgeTrimPolicy

        scene = SimpleNamespace(edge_trim=EdgeTrimPolicy(enabled=True, minimum_missing_duration_s=1.),
                                scene_map_poster_constraint_enabled=False,
                                auto_order=('scene_map', 'poster_vio', 'poster_independent'),
                                environment_tag_detection=True,
                                reconstruction_mode=mode, tag_layout='board',
                                parameters=load_reconstruction())
        episode = SimpleNamespace(root=root / 'take_001', scene=scene,
                                  recordings={arm: root / f'{arm}.insv' for arm in arms})
        recordings = {arm: SimpleNamespace(video_times_s=np.arange(101) / 10., camera=SimpleNamespace(files={}))
                      for arm in arms}
        return EpisodeInputs(episode, recordings, {arm: (0. if arm == 'left' else .5) for arm in arms},
                          root, None, None, SimpleNamespace(write=lambda *a, **kw: None))

    def test_two_hands_trim_independently_and_preserve_internal_missing_time(self):
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.inputs(Path(temporary))
            board = SimpleNamespace(ids=(12, 13), border_bits=1, dictionary='DICT_4X4_100')
            # Left 2..8 (offset 0), right 1..9 (offset +0.5 => episode 1.5..9.5).
            # Each arm keeps its own valid poster span; common episode overlap is [2.0, 8.0].
            times = [np.array([2., 2.1, 2.2, 7.8, 7.9, 8.]),
                     np.array([1., 1.1, 1.2, 8.8, 8.9, 9.])]
            snapshots = {arm: SimpleNamespace(layout=board, observations=None) for arm in inputs.recordings}
            with patch.object(trim.measurements, 'prepare_task_detections',
                              side_effect=lambda current, arm, **kwargs: snapshots[arm]), \
                 patch.object(trim, 'reliable_times', side_effect=[(t, {}) for t in times]), \
                 patch.object(trim, 'crop_recording', side_effect=lambda r, a, b, **kwargs: (a, b)):
                result, report = trim.prepare(inputs)
            self.assertEqual(result.recordings, dict(left=(20, 81), right=(10, 91)))
            self.assertEqual(report['common_episode_interval_s'], [2., 8.])
            self.assertEqual(inputs.recordings['left'].video_times_s.size, 101)
            self.assertEqual(report['status'], 'applied')
            self.assertEqual(json.loads((Path(temporary) / 'tag_trim.json').read_text()), report)

    def test_sync_offset_alone_does_not_trim_valid_head_or_tail_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.inputs(Path(temporary))
            inputs = replace(inputs, offsets_s={'left': 0.0, 'right': -2.0})
            board = SimpleNamespace(ids=(12, 13), border_bits=1, dictionary='DICT_4X4_100')
            full = np.array([0.0, 0.1, 0.2, 9.8, 9.9, 10.0])
            snapshots = {arm: SimpleNamespace(layout=board, observations=None) for arm in inputs.recordings}
            with patch.object(trim.measurements, 'prepare_task_detections',
                              side_effect=lambda current, arm, **kwargs: snapshots[arm]), \
                 patch.object(trim, 'reliable_times', side_effect=[(full, {}), (full, {})]):
                result, report = trim.prepare(inputs)
            self.assertIs(result.recordings['left'], inputs.recordings['left'])
            self.assertIs(result.recordings['right'], inputs.recordings['right'])
            self.assertEqual(report['arms']['left']['removed_head_s'], 0.0)
            self.assertEqual(report['arms']['left']['removed_tail_s'], 0.0)
            self.assertEqual(report['arms']['right']['removed_head_s'], 0.0)
            self.assertEqual(report['arms']['right']['removed_tail_s'], 0.0)
            self.assertEqual(report['common_episode_interval_s'], [0.0, 8.0])

    def test_disabled_requires_no_detector_and_scene_map_bypasses_trim(self):
        from umi.config.collection_schema import EdgeTrimPolicy

        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.inputs(Path(temporary), mode='scene_map')
            inputs.episode.scene.edge_trim = EdgeTrimPolicy(enabled=False, minimum_missing_duration_s=1.)
            self.assertEqual(trim.prepare(inputs), (inputs, None))
            inputs.episode.scene.edge_trim = EdgeTrimPolicy(enabled=True, minimum_missing_duration_s=1.)
            result = BackendResult({}, {}, OutputCoordinates.from_record({'scope': 'shared_scene'}))
            with patch.object(trim, 'prepare', side_effect=AssertionError('must not trim')), \
                 patch.dict(estimation.ESTIMATORS, scene_map=lambda *args: result):
                self.assertIs(estimation.execute(inputs, estimation_binding.MapSelection.without_map()).result, result)

    def test_auto_prepares_trim_for_each_poster_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.inputs(Path(temporary), mode='auto')
            recordings = {'right': object()}
            candidates = {'right': object()}
            result = BackendResult({}, {}, OutputCoordinates.from_record({'scope': 'shared_scene'}))
            seen = []
            def vio(current, selection):
                seen.append(current)
                raise PosterVioQualityError('quality')
            def independent(current, selection):
                seen.append(current)
                return result
            with patch.object(trim, 'prepare', side_effect=lambda current: (
                    replace(current, recordings=recordings, poster_pnp_candidates=candidates), dict(status='applied'))) as prepare, \
                 patch.dict(estimation.ESTIMATORS, poster_vio=vio, poster_independent=independent):
                selected = estimation.execute(inputs, estimation_binding.MapSelection.without_map())
            self.assertEqual([call.args[0].directory.name for call in prepare.call_args_list],
                             ['00_poster_vio', '01_poster_independent'])
            self.assertEqual(len(seen), 2)
            for current in seen:
                self.assertIs(current.recordings, recordings)
                self.assertIs(current.poster_pnp_candidates, candidates)
            self.assertEqual(selected.trim['status'], 'applied')

    def test_auto_trims_scene_map_when_poster_constraint_is_enabled(self):
        for constraint in (True, False):
            with self.subTest(constraint=constraint), tempfile.TemporaryDirectory() as temporary:
                inputs = self.inputs(Path(temporary), mode='auto')
                scene = inputs.episode.scene
                scene.scene_map_poster_constraint_enabled = constraint
                cropped = replace(inputs, recordings={'left': object(), 'right': object()})
                result = BackendResult({}, {}, OutputCoordinates.from_record({'scope': 'shared_scene'}))
                seen = {}

                def scene_map(current, selection):
                    seen['map'] = current.recordings
                    raise SceneFusionQualityError('map coverage')

                def vio(current, selection):
                    seen['vio'] = current.recordings
                    return result

                with patch.object(trim, 'prepare', side_effect=lambda current: (
                        replace(current, recordings=cropped.recordings), dict(status='applied'))) as prepare, \
                     patch.dict(estimation.ESTIMATORS, scene_map=scene_map, poster_vio=vio):
                    selected = estimation.execute(inputs, estimation_binding.MapSelection.available(Path(temporary), {}))
                self.assertEqual(prepare.call_count, 2 if constraint else 1)
                self.assertIs(seen['map'], cropped.recordings if constraint else inputs.recordings)
                self.assertIs(seen['vio'], cropped.recordings)
                self.assertEqual(selected.trim['status'], 'applied')

    def test_output_frame_provenance_and_viewer_clock_after_head_trim(self):

        from umi.reconstruction.backend_result import FusedTrajectory
        from umi.scene.episode.publish import write_arm_trajectory
        from umi.store.task_results import read_arm_settings, read_arm_summary

        fixture = self.enterContext(SceneWorkflowWorkspace())
        original = fixture.prepared_recordings[fixture.recording_paths['right']]
        step = original.parameters.video.frame_step
        recording = replace(original, video_times_s=original.video_times_s[3:9], source_frame_start=3 * step)
        coordinate = dict(scope='local', frame_id='local:test', version=None)
        result = FusedTrajectory(np.tile(np.eye(4), (6, 1, 1)), np.ones(6, bool), np.ones(6, bool),
                                 dict(maximum_visual_gap_s=0.))
        directory = fixture.root / 'output/right'
        track = write_arm_trajectory(recording, result, .5, coordinate['frame_id'], directory)
        with (directory / 'details/frames.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(row['video_frame']) for row in rows], list(range(6)))
        self.assertEqual([int(row['source_video_frame']) for row in rows], list(range(3 * step, 9 * step, step)))
        np.testing.assert_allclose([float(row['t_video_s']) for row in rows], recording.video_times_s)
        manifest = dict(
            kind='umi_scene_episode', schema_version=9, status='local_ok', scene_name='test',
            coordinates=dict(frame_id='local:test', scope='local', backend='independent',
                             source_map=None, T_output_map=None, axes=None, units='metres'),
            routing=dict(requested_mode='independent', attempts=[dict(backend='scene_map', status='succeeded')]),
            arms=dict(right='right'), arm_results=dict(right=track.metadata),
            flange_frames=dict(right=track.flange_frame), synchronization=dict(offsets_s=dict(right=.5)),
            inputs=dict(cameras=dict(right=dict(serial='SERIAL_right')), reconstruction_parameters=dict(video={})))
        expected = float(recording.video_times_s[0] + .5)
        self.assertEqual(read_arm_summary(directory, manifest)['video_time_offset_s'], expected)
        self.assertEqual(read_arm_settings(directory, manifest)['video_time_offset_s'], expected)
        self.assertEqual(manifest['synchronization']['offsets_s']['right'], .5)

    def test_cropped_vio_features_keep_original_insv_indices(self):

        from umi.reconstruction.backends.poster_vio import assets as vio_assets
        from umi.reconstruction.backends.poster_vio import prepare as poster_vio_inputs
        fixture = self.enterContext(PosterVioWorkspace())
        for recording in fixture.inputs.recordings.values():
            recording.source_frame_start = 60
        captured = []
        def capture(video, streams, *args, **kwargs):
            captured.extend(streams)
            return dict(front=(), rear=())
        with patch.object(vio_assets, 'track_cameras', side_effect=capture):
            poster_vio_inputs.prepare_task_inputs(vio_input(fixture.inputs))
        fronts = [item for item in captured if item.camera == 'front']
        self.assertEqual(len(fronts), 2)
        for item in fronts:
            self.assertGreaterEqual(int(item.source_frames[0]), 60)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires ffmpeg')
    def test_real_video_crop_preserves_original_clock_imu_and_source_frame_numbers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = RecordingPaths(root / 'prepared')
            paths.lens_videos.mkdir(parents=True)
            cam = paths.dataset / 'mav0/cam0'
            cam.mkdir(parents=True)
            from umi.config.reconstruction import load_reconstruction
            parameters = load_reconstruction().with_overrides({
                'video.frame_step': 2,
                'video.codec': 'libx264',
                'video.crf': 12,
                'video.preset': 'ultrafast',
                'video.keep_audio': False,
            })
            rate = output_frame_rate(parameters.video.frame_step)
            times = 5. + np.arange(12) / float(rate)
            rows = [f'{round((t + 1) * 1e9)},unused.png' for t in times]
            (cam / 'data.csv').write_text('# timestamp,filename\n' + '\n'.join(rows) + '\n')
            imu_file = paths.dataset / 'mav0/imu0/data.csv'
            imu_file.parent.mkdir()
            imu_file.write_text('1000000000,0,0,0,0,0,9.81\n11000000000,0,0,0,0,0,9.81\n')
            manifest = dict(source=dict(serial='fixture'), frames=dict(n_frames_used=12, duration_s=1.))
            (paths.dataset / 'extract_manifest.json').write_text(json.dumps(manifest))
            video = root / 'source.insv'
            with av.open(str(video), 'w', format='mp4') as container:
                stream = container.add_stream('libx264', rate=rate * 2)
                stream.width = stream.height = 32
                stream.pix_fmt = 'yuv420p'
                for index in range(24):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), index * 9, np.uint8), format='rgb24')
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            original_bytes = video.read_bytes()
            def render(source, paths, settings, config_values, *, lenses, source_frame_start=0):
                self.assertEqual(lenses, ('front',))
                target = paths.lens_videos / 'front.mp4'
                target.parent.mkdir(parents=True)
                with patch.object(make_lens_video, 'crop_xywh', return_value=(0, 0, 32, 32)), \
                     patch.object(make_lens_video, 'validate_video_parameters'):
                    make_lens_video.render(str(source), str(paths.dataset / 'mav0'), str(target), 'right',
                                           video=replace(parameters.video, size_px=32),
                                           source_frame_start=source_frame_start)

            camera = SimpleNamespace(serial='fixture', measurements={'front': {}, 'rear': {}},
                                     selected=SimpleNamespace(assets=SimpleNamespace(front_mask=None)))
            scene = SimpleNamespace(parameters=parameters, reconstruction_mode='poster_vio')
            settings = make_lens_video.LensSettings({}, root / 'front.yaml', root / 'mask.png', root / 'rear.yaml')
            cache = StageCache(root / 'cache')
            from umi.reconstruction import prepare_recording as preparation
            with patch.object(preparation.recording_data, 'prepare', return_value=RecordingData(manifest, imu_file)), \
                 patch.object(preparation, 'prepare_lens_settings', return_value=settings), \
                 patch.object(preparation, 'slam_settings_text', return_value=''), \
                 patch.object(preparation, 'prepare_lens_videos', side_effect=render) as encode:
                original = recordings.prepare_recording(video, camera, scene.parameters, paths.output,
                                                         cache=cache, defer_lens_videos=True, require_slam=False)
                cropped = trim.crop_recording(original, 3, 9)
                self.assertFalse(cropped.paths.lens_videos.exists())
                self.assertIs(cropped.full_video_times_s, original.video_times_s)
                encode.assert_not_called()
                output_video = cropped.lens_video('front').path
                self.assertEqual(cropped.lens_video('front').path, output_video)
                rerun = recordings.prepare_recording(video, camera, scene.parameters, root / 'rerun',
                                                      cache=cache, defer_lens_videos=True, require_slam=False)
                cached_video = trim.crop_recording(rerun, 3, 9).lens_video('front').path
                self.assertEqual(cached_video.read_bytes(), output_video.read_bytes())
                encode.assert_called_once()
            self.assertFalse((cropped.paths.lens_videos / 'rear.mp4').exists())
            np.testing.assert_allclose(cropped.video_times_s, times[3:9], atol=1e-9, rtol=0)
            self.assertIs(cropped.imu, original.imu)
            self.assertEqual(cropped.source_frame_start, 6)
            self.assertEqual(cropped.frame_count, 6)
            self.assertEqual(video.read_bytes(), original_bytes)
            self.assertEqual(json.loads((paths.dataset / 'extract_manifest.json').read_text()), manifest)
            with av.open(str(output_video)) as container:
                frames = list(container.decode(video=0))
                self.assertEqual(len(frames), 6)
                self.assertAlmostEqual(float(frames[0].pts * frames[0].time_base), 0.)
                for index, frame in enumerate(frames):
                    self.assertAlmostEqual(frame.to_ndarray(format='rgb24').mean(), (index + 3) * 18, delta=3)
            selected = (cropped.paths.dataset / 'mav0/cam0/data.csv').read_text().splitlines()[1:]
            self.assertEqual(selected, rows[3:9])

    def test_decoded_frame_reformatter_matches_gray_to_ndarray(self):
        import av
        from umi.perception.video.decode import _DecodedFrame

        rgb = np.arange(64 * 48 * 3, dtype=np.uint8).reshape(48, 64, 3)
        yuv = av.VideoFrame.from_ndarray(rgb, format='rgb24').reformat(format='yuvj420p')
        expected = yuv.to_ndarray(format='gray')
        actual = _DecodedFrame(
            yuv, reformatter=av.video.reformatter.VideoReformatter(), reformat_threads=4
        ).to_ndarray(format='gray')
        np.testing.assert_array_equal(actual, expected)

    def test_nv12_luma_and_roi_crop_match_yuvj420p_bit_exact(self):
        import av
        from umi.perception.gripper.detection import _crop_gray_uncached
        from umi.perception.video import hwaccel
        from umi.perception.video.decode import _DecodedFrame
        from umi.core.frame import SRC_H, SRC_W

        rng = np.random.default_rng(42)
        luma = rng.integers(0, 256, size=(SRC_H, SRC_W), dtype=np.uint8)
        yuvj = av.VideoFrame(SRC_W, SRC_H, 'yuvj420p')
        yuvj.color_range = 2
        nv12 = av.VideoFrame(SRC_W, SRC_H, 'nv12')
        nv12.color_range = 2
        np.ndarray((SRC_H, yuvj.planes[0].line_size), np.uint8, buffer=yuvj.planes[0])[:, :SRC_W] = luma
        for chroma in (yuvj.planes[1], yuvj.planes[2]):
            np.ndarray((chroma.height, chroma.line_size), np.uint8, buffer=chroma).fill(128)
        np.ndarray((SRC_H, nv12.planes[0].line_size), np.uint8, buffer=nv12.planes[0])[:, :SRC_W] = luma
        np.ndarray((nv12.planes[1].height, nv12.planes[1].line_size), np.uint8, buffer=nv12.planes[1]).fill(128)

        np.testing.assert_array_equal(hwaccel.extract_luma_gray(yuvj), luma)
        np.testing.assert_array_equal(hwaccel.extract_luma_gray(nv12), luma)

        reformatter = av.video.reformatter.VideoReformatter()
        dec_sw = _DecodedFrame(yuvj, reformatter=reformatter, reformat_threads=2).to_ndarray(format='gray')
        dec_hw = _DecodedFrame(nv12, reformatter=reformatter, reformat_threads=2).to_ndarray(format='gray')
        np.testing.assert_array_equal(dec_hw, dec_sw)

        roi = (200, 300, 720, 860)
        crop_sw = _crop_gray_uncached(yuvj, roi, reformatter)
        crop_hw = _crop_gray_uncached(nv12, roi, reformatter)
        np.testing.assert_array_equal(crop_hw, crop_sw)

    def test_hwaccel_resolution_and_iframe_seek_match_sequential_decode(self):
        import os
        import av
        from fractions import Fraction
        from umi.perception.video import hwaccel
        from umi.reconstruction.backends.poster_vio.assets import _selected_exposures, _seeked_selected_exposures

        with patch.object(hwaccel, '_nvidia_driver_ready', return_value=False):
            hwaccel.clear_caches()
            self.assertFalse(hwaccel.use_pyav_cuvid('auto'))
            self.assertEqual(hwaccel.use_ffmpeg_nvenc('auto'), (False, False))
            self.assertEqual(hwaccel.nvidia_gpu_count(), 0)
            with self.assertRaisesRegex(RuntimeError, 'h264_cuvid'):
                hwaccel.use_pyav_cuvid('cuda')
            self.assertEqual(hwaccel.resolve_flow_backend('auto'), 'lk_cpu')
        with patch.object(hwaccel, '_nvidia_driver_ready', return_value=True):
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '1,3'}, clear=False):
                hwaccel.clear_caches()
                self.assertEqual(hwaccel.nvidia_gpu_count(), 2)
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}, clear=False):
                hwaccel.clear_caches()
                self.assertEqual(hwaccel.nvidia_gpu_count(), 0)
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '-1'}, clear=False):
                hwaccel.clear_caches()
                self.assertEqual(hwaccel.nvidia_gpu_count(), 0)
        hwaccel.clear_caches()

        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / 'multi_gop.mp4'
            n_frames = 90
            with av.open(str(clip), 'w') as dst:
                stream = dst.add_stream('libx264', rate=30, options={'g': '15', 'crf': '0', 'preset': 'ultrafast'})
                stream.width = 128
                stream.height = 64
                stream.pix_fmt = 'yuv420p'
                stream.time_base = Fraction(1, 30)
                for idx in range(n_frames):
                    img = np.full((64, 128, 3), (idx * 2) % 255, dtype=np.uint8)
                    vf = av.VideoFrame.from_ndarray(img, format='rgb24')
                    vf.pts = idx
                    for pkt in stream.encode(vf):
                        dst.mux(pkt)
                for pkt in stream.encode():
                    dst.mux(pkt)

            selected = {65, 72, 84}
            with av.open(str(clip)) as c_seq:
                s_seq = c_seq.streams.video[0]
                all_times = {}
                for i, f in enumerate(c_seq.decode(s_seq)):
                    all_times[i] = float(f.pts * f.time_base)
            with av.open(str(clip)) as c_seq:
                s_seq = c_seq.streams.video[0]
                seq_out = list(_selected_exposures(c_seq.decode(s_seq), selected, fast_luma=True))
            with patch.dict(os.environ, {'UMI_VIDEO_HWACCEL': 'cpu'}), av.open(str(clip)) as c_seek:
                s_seek = c_seek.streams.video[0]
                seek_out = list(_seeked_selected_exposures(c_seek, s_seek, selected, all_times, fast_luma=True))

            self.assertEqual([item[0] for item in seek_out], [item[0] for item in seq_out])
            for (_, g_seek, t_seek), (_, g_seq, t_seq) in zip(seek_out, seq_out):
                self.assertAlmostEqual(t_seek, t_seq, places=9)
                np.testing.assert_array_equal(g_seek, g_seq)


