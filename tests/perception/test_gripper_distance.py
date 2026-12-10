"""相机模型、帧处理、标签检测与共享解码。"""

from __future__ import annotations

from tests.fakes.scene_workspace import RegistryVersionWorkspace, SceneWorkflowWorkspace
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import av
import cv2
import numpy as np
from umi.config import reconstruction
from umi.config.reconstruction import load_reconstruction
from umi.perception.gripper.detection import FrameDetection, FrameDetector, MarkerDetector
import io
import os
from contextlib import redirect_stderr
from fractions import Fraction
from unittest.mock import MagicMock, patch
from tests.fakes.registry import write_batch, write_kit
from umi.viewer import ViewerDataError
from umi.viewer.trajectory import read_flange_trajectory
from umi.devices import registry
from umi.infra import provenance as artifact_identity
from umi.infra.cache import recompute
from umi.infra.files import write_json
from umi.perception.gripper import detection, recovery, sampling
from umi.perception.gripper import distance as tag_distance
from umi.perception.gripper.distance import TagDistanceRequest, TagDistanceResult, TagDistanceSeries, TagPoseEstimator, TagPoseQuality
from umi.scene.collection import batch as batch_inputs
from umi.scene.collection import kit as kit_inputs
from umi.devices.camera_selection import snapshot_cameras
from umi.devices.gripper_assets import read_tag_sizes
from umi.scene.episode.inputs import prepare as camera_assets


FULL_SEARCH_INTERVAL = reconstruction.gripper_tag_detection_defaults()['full_search_interval']


def dark_markers(tags: tuple[int, ...], *, size=(24, 14), sigma=.4, positions=(20, 120, 220)) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    gray = np.full((240, 320), 8, np.uint8)
    width, height = size
    for tag, left in zip(tags, positions):
        marker = cv2.aruco.generateImageMarker(dictionary, tag, 96)
        patch = np.pad(marker, 16, constant_values=255)
        patch = np.rint(patch.astype(float) * 17 / 255 + 8).astype(np.uint8)
        patch = cv2.resize(patch, size, interpolation=cv2.INTER_AREA)
        patch = cv2.GaussianBlur(patch, (0, 0), sigma)
        gray[100:100 + height, left:left + width] = patch
    return gray


def bright_markers(positions: tuple[tuple[int, int, int], ...], *, shape=(1200, 1600)) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    gray = np.full(shape, 255, np.uint8)
    for tag, left, top in positions:
        gray[top:top + 40, left:left + 40] = cv2.aruco.generateImageMarker(dictionary, tag, 40)
    return gray


class MarkerDetectionTests(unittest.TestCase):
    def test_fast_recovers_faint_noisy_tags_without_moving_native_centres(self):
        for brightness, gain in ((.25, 2), (.4, 1)):
            gray = cv2.convertScaleAbs(dark_markers((0, 1)), alpha=brightness)
            noise = np.random.default_rng(42).normal(0, .6, gray.shape)
            gray = np.rint(np.clip(gray.astype(float) + noise, 0, 255)).astype(np.uint8)
            expected = np.array([[31.5, 106.5], [131.5, 106.5]])
            for rotation in range(4):
                with self.subTest(brightness=brightness, gain=gain, rotation=rotation):
                    found = MarkerDetector(fast=True, contrast=gain).detect(gray)
                    self.assertAlmostEqual(found.distance_px, 100., delta=.7)
                    for tag in (0, 1):
                        np.testing.assert_allclose(found.centres[tag], expected[tag], atol=.7)
                width = gray.shape[1]
                gray = np.rot90(gray).copy()
                expected = np.column_stack((expected[:, 1], width - 1 - expected[:, 0]))

    def test_fast_low_threshold_rejects_unrelated_codes_and_dark_noise(self):
        negatives = [dark_markers((2, 3)), dark_markers((48, 49))]
        negatives.extend(np.random.default_rng(seed).integers(0, 30, size=(240, 320), dtype=np.uint8)
                         for seed in range(4))
        for gain in (1, 2):
            for index, gray in enumerate(negatives):
                with self.subTest(gain=gain, negative=index):
                    found = MarkerDetector(fast=True, contrast=gain).detect(gray)
                    self.assertEqual(found.centres, {})
                    self.assertFalse(np.isfinite(found.distance_px))

    def test_sharpened_recovery_cannot_relabel_an_existing_physical_marker(self):
        polygon = np.array([[[20., 30.], [40., 30.], [40., 50.], [20., 50.]]], dtype=np.float32)
        for fast in (False, True):
            with self.subTest(fast=fast):
                detector = MarkerDetector(fast=fast)
                detector._primary = Mock()
                detector._primary.detectMarkers.return_value = ([polygon], np.array([[1]], dtype=np.int32), [])
                detector._recovery = Mock()
                detector._recovery.detectMarkers.return_value = ([polygon.copy()], np.array([[0]], dtype=np.int32), [])
                detector._recover_candidates = Mock(return_value=iter(()))
                found = detector.detect(np.zeros((100, 100), np.uint8))
                self.assertEqual(found.ids.flatten().tolist(), [1])
                self.assertNotIn(0, found.centres)
                self.assertFalse(np.isfinite(found.distance_px))

    def test_noisy_small_tags_keep_native_centres_under_rotation(self):
        gray = cv2.convertScaleAbs(dark_markers((0, 1)), alpha=.25)
        noise = np.random.default_rng(42).normal(0, .3, gray.shape)
        gray = np.rint(np.clip(gray.astype(float) + noise, 0, 255)).astype(np.uint8)
        expected = np.array([[31.5, 106.5], [131.5, 106.5]])
        for rotation in range(4):
            with self.subTest(rotation=rotation):
                found = MarkerDetector(fast=True, contrast=2).detect(gray)
                self.assertAlmostEqual(found.distance_px, 100., delta=.4)
                for tag in (0, 1):
                    np.testing.assert_allclose(found.centres[tag], expected[tag], atol=.4)
            width = gray.shape[1]
            gray = np.rot90(gray).copy()
            expected = np.column_stack((expected[:, 1], width - 1 - expected[:, 0]))

    def test_contrast_recovers_underexposed_tags_without_changing_coordinates(self):
        gray = cv2.convertScaleAbs(dark_markers((0, 1)), alpha=.25)
        original = gray.copy()
        self.assertFalse(np.isfinite(MarkerDetector(fast=True).detect(gray).distance_px))
        detected = MarkerDetector(fast=True, contrast=2).detect(gray)
        self.assertAlmostEqual(detected.distance_px, 100., delta=.3)
        np.testing.assert_allclose(detected.centres[0], [31.5, 106.5], atol=.3)
        np.testing.assert_allclose(detected.centres[1], [131.5, 106.5], atol=.3)
        np.testing.assert_array_equal(gray, original)

    def test_contrast_preserves_ambiguity_and_does_not_create_missing_measurements(self):
        duplicated = cv2.convertScaleAbs(dark_markers((0, 0, 1)), alpha=.25)
        detected = MarkerDetector(fast=True, contrast=2).detect(duplicated)
        self.assertEqual(detected.ids.flatten().tolist().count(0), 2)
        self.assertFalse(np.isfinite(detected.distance_px))
        for gray in (np.zeros((240, 320), np.uint8),
                     np.random.default_rng(58).integers(0, 15, size=(240, 320), dtype=np.uint8)):
            detected = MarkerDetector(fast=True, contrast=2).detect(gray)
            self.assertFalse(np.isfinite(detected.distance_px))

    def test_invalid_contrast_is_rejected(self):
        for gain in (0, .5, float('inf'), float('nan')):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                MarkerDetector(contrast=gain)

    def test_fixed_roi_always_crops_and_ignores_targets_outside_declared_range(self):
        detector = MarkerDetector((550, 650, 900, 800))
        native_detect = detector._detect_region
        detector._detect_region = Mock(wraps=native_detect)
        gray = bright_markers(((0, 100, 100), (0, 600, 700), (1, 800, 700)))
        for _ in range(FULL_SEARCH_INTERVAL + 1):
            detected = detector.detect(gray)
            self.assertAlmostEqual(detected.distance_px, 200., delta=.3)
            np.testing.assert_allclose(detected.centres[0], [619.5, 719.5], atol=.3)
        self.assertTrue(all(call.args[0].shape == (150, 350) for call in detector._detect_region.call_args_list))
        self.assertEqual(detector._search_bounds, (550, 650, 900, 800))

    def test_fixed_roi_rejects_empty_negative_and_out_of_image_bounds(self):
        for roi in ((20, 20, 20, 40), (-1, 0, 50, 50), (0, 0, 400, 250)):
            with self.subTest(roi=roi), self.assertRaises(ValueError):
                MarkerDetector(roi).detect(np.zeros((240, 320), np.uint8))

    def test_fast_preview_skips_expensive_candidate_enlargement(self):
        detector = MarkerDetector(fast=True)
        detector._recover_candidates = Mock()
        detected = detector.detect(dark_markers((0, 1), size=(20, 12), sigma=.3))
        detector._recover_candidates.assert_not_called()
        self.assertFalse(np.isfinite(detected.distance_px))

    def test_learned_region_reduces_search_and_retains_native_coordinates(self):
        detector = MarkerDetector()
        initial = bright_markers(((0, 600, 700), (1, 800, 700)))
        self.assertTrue(np.isfinite(detector.detect(initial).distance_px))
        native_detect = detector._detect_region
        detector._detect_region = Mock(wraps=native_detect)
        moved = bright_markers(((0, 620, 710), (1, 810, 710)))
        detected = detector.detect(moved)
        searched = detector._detect_region.call_args.args[0]
        self.assertLess(searched.size, initial.size / 4)
        np.testing.assert_allclose(detected.centres[0], [639.5, 729.5], atol=.3)
        np.testing.assert_allclose(detected.centres[1], [829.5, 729.5], atol=.3)
        self.assertAlmostEqual(detected.distance_px, 190., delta=.3)

    def test_periodic_full_search_recovers_targets_that_leave_region(self):
        detector = MarkerDetector()
        detector.detect(bright_markers(((0, 200, 200), (1, 400, 200))))
        moved = bright_markers(((0, 1200, 900), (1, 1400, 900)))
        for _ in range(FULL_SEARCH_INTERVAL - 1):
            missing = detector.detect(moved)
            self.assertEqual(missing.centres, {})
            self.assertFalse(np.isfinite(missing.distance_px))
        recovered = detector.detect(moved)
        np.testing.assert_allclose(recovered.centres[0], [1219.5, 919.5], atol=.3)
        self.assertAlmostEqual(recovered.distance_px, 200., delta=.3)
        self.assertTrue(np.isfinite(detector.detect(moved).distance_px))

    def test_duplicate_target_inside_search_region_remains_ambiguous(self):
        detector = MarkerDetector()
        detector.detect(bright_markers(((0, 200, 200), (1, 400, 200))))
        detected = detector.detect(bright_markers(((0, 200, 200), (0, 300, 200), (1, 400, 200))))
        self.assertEqual(detected.ids.flatten().tolist().count(0), 2)
        self.assertFalse(np.isfinite(detected.distance_px))

    def test_frame_size_change_restarts_full_search(self):
        detector = MarkerDetector()
        detector.detect(bright_markers(((0, 600, 700), (1, 800, 700))))
        resized = bright_markers(((0, 100, 200), (1, 300, 200)), shape=(500, 700))
        detected = detector.detect(resized)
        np.testing.assert_allclose(detected.centres[0], [119.5, 219.5], atol=.3)
        self.assertAlmostEqual(detected.distance_px, 200., delta=.3)

    def test_candidate_enlargement_recovers_tags_missing_from_both_full_frame_passes(self):
        gray = dark_markers((0, 1), size=(20, 12), sigma=.3, positions=(40, 180))
        detector = MarkerDetector()
        self.assertIsNone(detector._primary.detectMarkers(gray)[1])
        sharpened = cv2.addWeighted(gray, 2, cv2.GaussianBlur(gray, (0, 0), 1), -1, 0)
        self.assertIsNone(detector._recovery.detectMarkers(sharpened)[1])
        detected = detector.detect(gray)
        self.assertEqual(sorted(detected.ids.flatten().tolist()), [0, 1])
        np.testing.assert_allclose(detected.centres[0], [49.5, 105.5], atol=.4)
        np.testing.assert_allclose(detected.centres[1], [189.5, 105.5], atol=.4)
        self.assertAlmostEqual(detected.distance_px, 140., delta=.4)

    def test_candidate_coordinates_handle_crops_clipped_at_image_edge(self):
        detected = MarkerDetector().detect(dark_markers((0, 1), size=(20, 12), sigma=.3, positions=(5, 180)))
        np.testing.assert_allclose(detected.centres[0], [14.5, 105.5], atol=.4)
        self.assertAlmostEqual(detected.distance_px, 175., delta=.4)

    def test_candidate_cannot_relabel_an_existing_physical_marker(self):
        detector = MarkerDetector()
        polygon = np.array([[[20., 30.], [40., 30.], [40., 50.], [20., 50.]]], dtype=np.float32)
        detector._primary = Mock()
        detector._primary.detectMarkers.return_value = ([polygon], np.array([[1]], dtype=np.int32), [])
        detector._recovery = Mock()
        detector._recovery.detectMarkers.return_value = ([], None, [])
        detector._recover_candidates = Mock(return_value=iter([(polygon.copy(), 0)]))
        detected = detector.detect(np.zeros((100, 100), np.uint8))
        self.assertEqual(detected.ids.flatten().tolist(), [1])
        self.assertFalse(np.isfinite(detected.distance_px))

    def test_local_duplicate_tags_remain_ambiguous_after_overlapping_crops(self):
        detected = MarkerDetector().detect(dark_markers((0, 0, 1), size=(20, 12), sigma=.3))
        self.assertEqual(detected.ids.flatten().tolist().count(0), 2)
        self.assertNotIn(0, detected.centres)
        self.assertFalse(np.isfinite(detected.distance_px))

    def test_local_search_does_not_measure_unrelated_ids_or_noise(self):
        for gray in (dark_markers((2, 3), size=(20, 12), sigma=.3),
                     np.random.default_rng(58).integers(0, 30, size=(240, 320), dtype=np.uint8)):
            with self.subTest(mean=float(gray.mean())):
                detected = MarkerDetector().detect(gray)
                self.assertEqual(detected.centres, {})
                self.assertFalse(np.isfinite(detected.distance_px))

    def test_dark_small_tags_are_recovered_in_native_coordinates(self):
        detector = MarkerDetector()
        gray = dark_markers((0, 1))
        original = gray.copy()
        self.assertIsNone(detector._primary.detectMarkers(gray)[1])
        detected = detector.detect(gray)
        self.assertAlmostEqual(detected.distance_px, 100., delta=.2)
        np.testing.assert_allclose(detected.centres[0], [31.5, 106.5], atol=.2)
        np.testing.assert_allclose(detected.centres[1], [131.5, 106.5], atol=.2)
        np.testing.assert_array_equal(gray, original)

    def test_recovery_keeps_duplicate_target_ids_ambiguous(self):
        detected = MarkerDetector().detect(dark_markers((0, 0, 1)))
        self.assertEqual(detected.ids.flatten().tolist().count(0), 2)
        self.assertNotIn(0, detected.centres)
        self.assertFalse(np.isfinite(detected.distance_px))

    def test_missing_tags_are_not_carried_forward(self):
        detector = MarkerDetector()
        self.assertTrue(np.isfinite(detector.detect(dark_markers((0, 1))).distance_px))
        blank = detector.detect(np.full((240, 320), 8, np.uint8))
        self.assertIsNone(blank.ids)
        self.assertEqual(blank.centres, {})
        self.assertFalse(np.isfinite(blank.distance_px))

    def test_successful_native_detection_is_preserved_without_recovery(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        gray = np.full((240, 320), 255, np.uint8)
        for tag, left in ((0, 40), (1, 180)):
            gray[100:160, left:left + 60] = cv2.aruco.generateImageMarker(dictionary, tag, 60)
        detector = MarkerDetector()
        corners, ids, _ = detector._primary.detectMarkers(gray)
        detector._recovery = Mock()
        detected = detector.detect(gray)
        detector._recovery.detectMarkers.assert_not_called()
        np.testing.assert_array_equal(detected.ids.flatten(), ids.flatten())
        for actual, original in zip(detected.corners, corners):
            np.testing.assert_array_equal(actual, original)


"""真实 KB4 投影下的中心间距、拒绝条件、尺寸配置、缓存和场景输出。"""


CAMERA = dict(camera_type='kb4', resolution=[1920, 1920], fx=532., fy=531., cx=964., cy=965.,
              k=[.099, -.066, .032, -.0068])


SIZES = dict(tag_sizes_mm={'0': 6., '1': 6.}, closed_mm=20., open_mm=80.)


def estimator(camera=CAMERA, sizes=SIZES, **kwargs):
    return TagPoseEstimator(camera, sizes, quality=TagPoseQuality(kwargs.get('error', 2.), kwargs.get('ambiguity', 2.)))


def projected(e=None, *, poses=None):
    e = e or estimator()
    poses = poses or [(np.array([2.8, .2, .1]), np.array([-.025, .015, .10])),
                      (np.array([2.6, -.3, .1]), np.array([.025, .017, .11]))]
    corners = np.array([cv2.fisheye.projectPoints(e.object_corners_m_by_tag[tag].reshape(4, 1, 3), r, t, e.camera_matrix, e.distortion_coefficients)[0][:, 0]
                        for tag, (r, t) in enumerate(poses)])
    return corners, float(np.linalg.norm(poses[0][1] - poses[1][1]) * 1000)


class DistanceGeometryTests(unittest.TestCase):
    def test_unequal_sizes_and_depths_recover_euclidean_millimetres(self):
        e = estimator(sizes=dict(tag_sizes_mm={'0': 6., '1': 9.}))
        corners, expected = projected(e)
        actual, source = e.distance(corners)
        self.assertEqual(source, 'two_tags')
        self.assertAlmostEqual(actual, expected, places=6)

    def test_rigid_camera_motion_does_not_change_metric_distance(self):
        e = estimator()
        poses = [(np.array([2.8, .2, .1]), np.array([-.025, .015, .10])),
                 (np.array([2.6, -.3, .1]), np.array([.025, .017, .11]))]
        R = cv2.Rodrigues(np.array([.1, -.1, .2]))[0]
        moved = [(cv2.Rodrigues(R @ cv2.Rodrigues(r)[0])[0], R @ t + np.array([.005, .01, .02])) for r, t in poses]
        corners, expected = projected(e, poses=moved)
        self.assertAlmostEqual(e.distance(corners)[0], expected, places=6)

    def test_physical_size_controls_scale_without_pixel_anchors(self):
        corners, expected = projected()
        changed = estimator(sizes=dict(tag_sizes_mm={'0': 12., '1': 12.}))
        self.assertAlmostEqual(changed.distance(corners)[0], expected * 2, places=6)

    def test_missing_outside_calibration_and_degenerate_corners_remain_invalid(self):
        base, _ = projected()
        for change, expected in [('missing', 'missing'), ('outside', 'outside_calibration'), ('collapsed', 'invalid_geometry')]:
            corners = base.copy()
            if change == 'missing': corners[0] = np.nan
            elif change == 'outside': corners[0, 0, 0] = -10.
            else: corners[0, 1:] = corners[0, 0]
            with self.subTest(change=change):
                value, source = estimator().distance(corners)
                self.assertTrue(np.isnan(value))
                self.assertEqual(source, expected)

    def test_bad_reprojection_is_rejected(self):
        corners, _ = projected()
        corners[0, 0] += [15., -15.]
        value, source = estimator(error=.1).distance(corners)
        self.assertTrue(np.isnan(value))
        self.assertEqual(source, 'high_reprojection_error')

    def test_similar_reprojection_with_disagreeing_centres_is_ambiguous(self):
        corners, _ = projected()
        rotations = [np.zeros((3, 1)), np.zeros((3, 1))]
        translations = [np.array([[0.], [0.], [.1]]), np.array([[.01], [0.], [.1]])]
        with patch.object(cv2, 'solvePnPGeneric', return_value=(2, rotations, translations, None)), \
             patch.object(cv2.fisheye, 'projectPoints', return_value=(corners[0].reshape(4, 1, 2), None)):
            value, source = estimator().distance(corners)
        self.assertTrue(np.isnan(value))
        self.assertEqual(source, 'ambiguous_pose')

    def test_camera_model_resolution_and_quality_parameters_are_checked(self):
        for camera in (dict(CAMERA, camera_type='pinhole'), dict(CAMERA, resolution=[720,720]),
                       dict(CAMERA, fx=float('nan')), dict(CAMERA, k=[0,0])):
            with self.assertRaises(ValueError): estimator(camera=camera)
        for args in (dict(error=0), dict(ambiguity=-1)):
            with self.assertRaises(ValueError): estimator(**args)


class DistanceConfigurationTests(unittest.TestCase):
    def test_kit_selects_and_snapshots_sizes_independently_of_camera_identity(self):
        fixture = self.enterContext(RegistryVersionWorkspace())
        registry.register('CAMERA_B', fixture.bundle)
        scene_root = fixture.root / 'scene'
        scene_root.mkdir()
        path = kit_inputs.KITS / 'rig/tags.json'
        write_json(path, SIZES)
        arms = {
            'left': dict(serial='CAMERA_A', gripper=dict(flange_camera='flange_camera.json', tag_distance='tags.json')),
            'right': dict(serial='CAMERA_B', gripper=dict(flange_camera='flange_camera.json')),
        }
        write_kit('rig', arms)
        batch = batch_inputs.read_batch(write_batch(scene_root, 'tags', kit='rig'))
        scene = replace(batch.scene, devices=batch.devices)
        with patch.object(registry, 'read_insv_serial', return_value='CAMERA_A'):
            camera = camera_assets.select_camera(fixture.root / 'raw.insv', scene)
            frozen = snapshot_cameras({'left': camera}, fixture.root / 'snapshot')['left']
            before = camera.trajectory_identity()
            write_json(path, dict(tag_sizes_mm={'0': 8., '1': 9.}, closed_mm=20., open_mm=80.))
            changed = camera_assets.select_camera(fixture.root / 'raw.insv', scene)
        self.assertEqual(before, changed.trajectory_identity())
        self.assertEqual(frozen.tag_distance_measurement, SIZES)
        self.assertEqual(read_tag_sizes(frozen.files['tag_distance']), SIZES)
        self.assertEqual(changed.tag_distance_measurement['tag_sizes_mm'], {'0': 8., '1': 9.})
        with self.assertRaisesRegex(ValueError, '尺寸.*变化'):
            snapshot_cameras({'left': camera}, fixture.root / 'changed_snapshot')
        with self.assertRaises(ValueError):
            kit_inputs.gripper_paths(dict(flange_camera='flange_camera.json', width='left_width.json'))

    def test_both_tag_sizes_and_range_are_explicit_positive_and_configurable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'tags.json'
            write_json(path, dict(tag_sizes_mm={'0': 6, '1': 8}, closed_mm=16, open_mm=43.5))
            parsed = read_tag_sizes(path)
            self.assertEqual(parsed['tag_sizes_mm'], {'0': 6., '1': 8.})
            self.assertEqual(parsed['closed_mm'], 16.)
            self.assertEqual(parsed['open_mm'], 43.5)

            for invalid in (
                {},
                dict(tag_sizes_mm={'0': 6, '1': 8}),
                dict(tag_sizes_mm={'0': 6}, closed_mm=16, open_mm=43),
                dict(tag_sizes_mm={'0': True, '1': 6}, closed_mm=16, open_mm=43),
                dict(tag_sizes_mm={'0': 0, '1': 6}, closed_mm=16, open_mm=43),
                dict(tag_sizes_mm={'0': float('nan'), '1': 6}, closed_mm=16, open_mm=43),
                dict(tag_sizes_mm={'0': 6, '1': 6}, closed_mm=20),
                dict(tag_sizes_mm={'0': 6, '1': 6}, open_mm=43),
                dict(tag_sizes_mm={'0': 6, '1': 6}, closed_mm=43, open_mm=43),
                dict(tag_sizes_mm={'0': 6, '1': 6}, closed_mm=45, open_mm=43),
                dict(tag_sizes_mm={'0': 6, '1': 6}, closed_mm=0, open_mm=43),
                dict(tag_sizes_mm={'0': 6, '1': 6}, closed_mm=True, open_mm=43),
                dict(tag_sizes_mm={'0': 6, '1': 6}, closed_mm=16, open_mm=43, close_threshold_mm=20),
                dict(tag_sizes_mm={'0': 6, '1': 6}, closed_mm=16, open_mm=43, anchors=[]),
            ):
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    read_tag_sizes(path)

    def test_kit_paths_allow_shared_root_and_reject_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            result=kit_inputs.gripper_paths(dict(flange_camera='flange_camera.json',tag_distance='tags.json'), root)
            self.assertEqual(result['tag_distance'],str(root/'tags.json'))
            shared = kit_inputs.gripper_paths(dict(flange_camera='flange_camera.json', tag_distance='../tags.json'), root)
            self.assertEqual(shared['tag_distance'], str(root.parent/'tags.json'))
            for name in ('../../tags.json','/etc/tags.json','tags.yaml'):
                with self.assertRaises(ValueError):
                    kit_inputs.gripper_paths(dict(flange_camera='flange_camera.json',tag_distance=name), root)


class DistancePipelineTests(unittest.TestCase):
    def test_bimanual_viewer_crops_primary_distance_on_same_clock_as_trajectory(self):
        from umi.viewer import recordings as episodes
        scene=dict(version='v1',frame_id='scene/v1')
        paths={arm:Path('/fixture')/arm for arm in ('left','right')}
        def data(times,values):
            return dict(times=times,summary=dict(scene=scene),frames=[{} for _ in times],
                        tracks=dict(flange=dict(position=[[0.,0.,0.] for _ in times],quaternion=[[0.,0.,0.,1.] for _ in times])),
                        tag_distance=dict(distance_mm=values,valid=[v is not None for v in values],
                                          source=['two_tags' if v is not None else 'missing' for v in values]))
        arms={episodes.recording_key(paths['left']):data([0.,.1,.2,.3],[10.,11.,None,13.]),
              episodes.recording_key(paths['right']):data([.1,.2,.3,.4],[20.,21.,22.,23.])}
        catalog=SimpleNamespace(load=lambda key:arms[key],contains=lambda path:True)
        from umi.store.task_results import scene_map_identity
        source_map = dict(version='v1', frame_id='scene/v1', path='map.json', sha256='map_hash')
        scene_assets = {'map.json': 'map_hash'}
        inputs = dict(
            map_mode='shared_front',
            scene_assets=scene_assets,
            scene_map_reference=dict(version='v1', frame_id='scene/v1'),
            scene_map_sha256=scene_map_identity(dict(source_map, mode='shared_front', assets=scene_assets)),
        )
        coordinates = dict(frame_id='scene/v1', scope='shared_scene', backend='scene_map',
                           source_map=source_map, T_output_map=None, axes=None, units='metres')
        metadata = dict(kind='umi_scene_episode', schema_version=9, status='ok', scene_name='fixture',
                        coordinates=coordinates, routing={}, inputs=inputs)
        with patch.object(episodes, 'read_episode', return_value=(metadata, paths)), \
             patch.object(episodes, 'sample_track', wraps=episodes.sample_track) as interpolate:
            result=episodes.load_episode(catalog,'episode',Path('/fixture/results'))
        self.assertEqual(interpolate.call_count, 1)
        self.assertEqual(interpolate.call_args.args[0], [.1, .2, .3, .4])
        self.assertEqual(result['times'],[.1,.2,.3])
        self.assertEqual(result['tag_distance']['distance_mm'],[11.,None,13.])
        self.assertEqual(result['tag_distance']['valid'],[True,False,True])
        self.assertEqual(result['companion']['tag_distance']['distance_mm'],[20.,21.,22.,23.])

    def test_size_and_camera_changes_reuse_corners_but_recompute_3d_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            corners, expected=projected()
            def measure_tag_distances(sizes=SIZES,camera=CAMERA):
                request=TagDistanceRequest(video=root/'raw.insv',recording_sha256='recording',measurement=sizes,
                    camera=camera,video_times_s=np.arange(2)/30,episode_offset_s=-.12,
                    measurement_sha256=artifact_identity.canonical_hash(sizes),camera_sha256=artifact_identity.canonical_hash(camera),
                    quality=TagPoseQuality(2.,2.))
                return tag_distance.measure_tag_distances(request,root)
            frame = SimpleNamespace(to_ndarray=lambda **kwargs: np.zeros((1,1921),dtype=np.uint8))
            found = detection.FrameDetection(tuple(polygon[None] for polygon in corners),np.array([[0],[1]]),
                                             {tag:corners[tag].mean(axis=0) for tag in (0,1)})
            def frames(video,times,indices):
                return iter((int(index),float(times[index]),frame) for index in indices)
            with patch.object(sampling,'sampled_frames',side_effect=frames) as decode, \
                    patch.object(FrameDetector, 'detect', return_value=found):
                first=measure_tag_distances()
                again=measure_tag_distances()
                wide_range=measure_tag_distances(dict(SIZES,closed_mm=35.,open_mm=106.))
                narrow_range=measure_tag_distances(dict(SIZES,closed_mm=88.,open_mm=96.))
                doubled=measure_tag_distances(dict(tag_sizes_mm={'0':12.,'1':12.}))
                measure_tag_distances(camera=dict(CAMERA,fx=530.))
                self.assertEqual(decode.call_count,1)
            # 仅改 closed_mm / open_mm 不产生新的 3D 距离缓存，但实时重算归一化 closure。
            self.assertEqual(len(list((root/'tag_distance').glob('*/ready.json'))),3)
            np.testing.assert_allclose(first.samples.distance_mm,expected,atol=1e-5)
            np.testing.assert_array_equal(first.samples.distance_mm,again.samples.distance_mm)
            np.testing.assert_array_equal(wide_range.samples.distance_mm,first.samples.distance_mm)
            np.testing.assert_allclose(
                wide_range.samples.closure,
                tag_distance.normalize_gripper_closure(expected, closed_mm=35., open_mm=106.),
                atol=1e-5,
            )
            np.testing.assert_allclose(
                narrow_range.samples.closure,
                tag_distance.normalize_gripper_closure(expected, closed_mm=88., open_mm=96.),
                atol=1e-5,
            )
            np.testing.assert_allclose(doubled.samples.distance_mm,2*expected,atol=1e-5)
            np.testing.assert_allclose(first.samples.times_s,[-.12,1/30-.12])
            # 任一缓存篡改都不能静默当作有效距离。
            for file in (root/'tag_distance').glob('*/distances.npz'): file.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'哈希'): measure_tag_distances()

    def test_viewer_uses_separate_distance_field_and_null_for_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'trajectory.csv'
            path.write_text('t_episode_s,x,y,z,qx,qy,qz,qw,tag_distance_mm,tag_distance_valid,tag_distance_source\n'
                            '0,0,0,0,0,0,0,1,50.25,1,two_tags\n0.1,0,0,0,0,0,0,1,,0,missing\n')
            original_open = Path.open
            opened = []

            def track_open(candidate, *args, **kwargs):
                opened.append(candidate)
                return original_open(candidate, *args, **kwargs)

            with patch.object(Path, 'open', track_open):
                track, result = read_flange_trajectory(path)
            self.assertEqual(opened, [path])
            self.assertEqual(track['times'], [0., .1])
            self.assertEqual(result['distance_mm'],[50.25,None])
            self.assertEqual(result['valid'],[True,False])
            path.write_text(path.read_text().replace('50.25','nan'))
            with self.assertRaisesRegex(ViewerDataError, '标签间距'):
                read_flange_trajectory(path)


class DistanceWorkflowTests(unittest.TestCase):
    def test_scene_publishes_distances(self):

        from umi.scene import schedule as workflow
        f = self.enterContext(SceneWorkflowWorkspace())
        f.build_scene()
        for video,camera in list(f.cameras.items()):
            path=camera.files['front'].parent/'tags.json';write_json(path,SIZES)
            f.cameras[video]=replace(camera, files=dict(camera.files,tag_distance=path),
                                    tag_distance_measurement=read_tag_sizes(path))
        def measure(request,cache,**kwargs):
            times,offset,measurement=request.video_times_s,request.episode_offset_s,request.measurement
            values=np.full(len(times),50.);source=np.full(len(times),'two_tags',dtype='<U32')
            values[2]=np.nan;source[2]='missing'
            return TagDistanceResult(TagDistanceSeries(times+offset,values,source),
                dict(valid_fraction=float(np.isfinite(values).mean()),tag_sizes_mm=measurement['tag_sizes_mm'],
                     closed_mm=measurement['closed_mm'],open_mm=measurement['open_mm']))
        with patch.object(tag_distance,'measure_tag_distances',side_effect=measure) as process, \
                patch('umi.perception.video.decode.VideoDecode.run', return_value=[]):
            workflow.run_episode(f.episode_path)
            self.assertEqual(process.call_count,2)
            self.assertEqual(workflow.run_episode(f.episode_path)['status'],'skipped')
        output=f.task_root/'results'
        data=json.loads((output / 'episode.json').read_text())
        self.assertEqual(set(data['tag_distance']),{'left','right'})
        for arm in ('left','right'):
            path=output / arm/'trajectory.csv'
            with path.open() as stream:
                reader=csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, [
                    'row', 't_video_s', 't_episode_s', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw',
                    'tag_distance_mm', 'tag_distance_valid', 'tag_distance_source', 'gripper_closure',
                ])
                rows=list(reader)
            self.assertEqual(rows[0]['tag_distance_mm'],'50.000000')
            self.assertEqual(rows[0]['gripper_closure'],'0.500000')
            self.assertNotIn('tag_distance',data['arm_results'][arm])
            self.assertEqual(rows[2]['tag_distance_valid'],'0')
            self.assertEqual(rows[2]['tag_distance_mm'],'')
            self.assertEqual(rows[2]['gripper_closure'],'')
            _, distances = read_flange_trajectory(path)
            self.assertIsNone(distances['distance_mm'][2])


class GapRecoveryTests(unittest.TestCase):
    def test_native_code_check_compensates_for_a_brightness_gradient(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 1, 72)
        grid = marker[6::12, 6::12] > 0
        level = np.mgrid[0:6, 0:6][0] * 28. + 20. + grid * 65.
        patch = np.pad(np.repeat(np.repeat(level, 12, axis=0), 12, axis=1), 6, mode='edge').astype('uint8')
        other = cv2.aruco.generateImageMarker(dictionary, 0, 72)[6::12, 6::12] > 0
        self.assertFalse(recovery.reads_tag_code(patch, grid))
        self.assertTrue(recovery.reads_tag_code(patch, grid, local_contrast=True))
        self.assertFalse(recovery.reads_tag_code(patch, other, local_contrast=True))

    def setUp(self):
        self.estimator = estimator()
        self.pair, self.expected = projected()
        self.origin = np.array([600, 860])
        size = (800, 480)
        self.gray = np.full(size[::-1], 155, dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for tag, corners in enumerate(self.pair):
            marker = cv2.aruco.generateImageMarker(dictionary, tag, 72)
            source = np.float32([[0, 0], [71, 0], [71, 71], [0, 71]])
            transform = cv2.getPerspectiveTransform(source, np.float32(corners - self.origin))
            pixels = cv2.warpPerspective(marker, transform, size, borderValue=155)
            mask = cv2.warpPerspective(np.full_like(marker, 255), transform, size)
            self.gray[mask > 128] = pixels[mask > 128]
        times = np.arange(7) / 30.0
        self.valid = np.array([True] + [False] * 5 + [True])
        corners = np.repeat(self.pair[None], len(times), axis=0)
        corners[~self.valid] = np.nan
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = SimpleNamespace(
            directory=Path(folder.name),
            video=Path('video.insv'),
            roi_px=tuple(map(int, [*self.origin, *(self.origin + size)])),
            native_times_s=times,
            query_times_s=times,
            attempted=np.zeros(7, bool),
            blocked=np.zeros(7, bool),
            quick_corners=corners,
            recovered_corners=corners.copy(),
            corners=corners,
        )

    def scan(self, video, times, indices):
        for i in indices:
            yield i, times[i], self.gray

    def run_recovery(self):
        valid = self.valid.copy()
        distances = np.where(valid, self.expected, np.nan)
        sources = np.where(valid, 'two_tags', 'missing').astype('<U32')
        reports = recovery._recover_long(self.cache, [[1, 6]], valid, self.estimator.distance, distances, sources, {}, None)
        return valid, distances, reports

    def test_bidirectional_recovery_accepts_in_memory_exposures_without_cache(self):
        geometry = recovery._VerifiedObservations(
            self.cache.roi_px, self.cache.quick_corners, self.cache.recovered_corners,
            self.cache.attempted, self.cache.blocked)

        def exposures(rows):
            for row in rows:
                yield row, None, self.gray

        with patch.object(sampling, 'sampled_frames', side_effect=AssertionError('unexpected video access')):
            corners, methods = recovery._measure_gap(
                geometry, exposures, None, 1, 6, self.cache.corners[[0, -1]], self.estimator.distance)
        self.assertTrue(np.isfinite(corners).all())
        self.assertTrue(np.isin(methods, (*recovery._DIRECT_METHODS, 'template')).all())
        self.assertEqual(list(self.cache.directory.iterdir()), [])
        distances = []
        for row in corners:
            distance, status = self.estimator.distance(row)
            self.assertEqual(status, 'two_tags')
            distances.append(distance)
        with (patch.object(sampling, 'sampled_frames', side_effect=self.scan),
              patch.object(sampling, 'crop_gray', side_effect=lambda frame, *_: frame)):
            valid, published, _ = self.run_recovery()
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(distances, published[1:6])

    def test_raw_border_refinement_brings_perturbed_corners_back_to_known_edges(self):
        true = np.float32(self.pair - self.origin)
        seed = np.float32(true + [[2., 0.], [1., -2.], [-2., 1.], [0., 1.]])
        raw = cv2.GaussianBlur(self.gray, (3, 3), .65).astype(np.float32)
        fitted = np.asarray([recovery.refine_tag_border(raw, corners) for corners in seed])
        self.assertLess(np.linalg.norm(fitted - true, axis=-1).mean(), .6)
        distance, status = self.estimator.distance(fitted + self.origin)
        self.assertEqual(status, 'two_tags')
        self.assertAlmostEqual(distance, self.expected, delta=.7)

    def test_enhancement_methods_cannot_both_pass_with_disagreeing_corners(self):
        native = self.pair - self.origin
        choices = [FrameDetection.from_target_corners(native), FrameDetection.from_target_corners(native + [4., 0.])]
        detector = recovery._DirectDetector(self.cache.roi_px, self.estimator.distance)
        with (patch.object(detector.detector, 'detect', side_effect=choices),
              patch.object(detector, '_valid', return_value=True),
              patch.object(recovery, 'refine_tag_border', side_effect=lambda image, corners: corners)):
            _, method = detector.detect(self.gray, [])
        self.assertEqual(method, 'conflict')

    def test_short_gap_recovery_keeps_existing_rows_and_reuses_verified_candidates(self):
        rows = np.array([2, 4])

        def recover():
            valid = self.valid.copy()
            distances = np.where(valid, self.expected, np.nan)
            sources = np.where(valid, 'two_tags', 'missing').astype('<U32')
            report = recovery._recover_short(self.cache, rows, valid, self.estimator.distance, distances, sources, {}, None)
            self.assertEqual(report['accepted_rows'], [2, 4])
            np.testing.assert_array_equal(valid, [True, False, True, False, True, False, True])
            np.testing.assert_array_equal(distances[[0, -1]], [self.expected] * 2)
            return distances

        with (patch.object(sampling, 'sampled_frames', side_effect=self.scan),
              patch.object(sampling, 'crop_gray', side_effect=lambda frame, *_: frame)):
            initial = recover()
        with patch.object(sampling, 'sampled_frames', side_effect=AssertionError('unexpected decode')):
            np.testing.assert_array_equal(recover(), initial)

    def test_cached_native_measurements_preserve_anchors_and_reject_blocked_frames(self):
        self.cache.blocked[3] = True
        with (
            patch.object(sampling, 'sampled_frames', side_effect=self.scan),
            patch.object(sampling, 'crop_gray', side_effect=lambda frame, *_: frame),
        ):
            valid, distances, reports = self.run_recovery()
        np.testing.assert_array_equal(valid, [True, True, True, False, True, True, True])
        self.assertEqual(reports[0]['accepted_rows'], [1, 2, 4, 5])
        np.testing.assert_allclose(distances[valid], self.expected, atol=2)
        np.testing.assert_array_equal(distances[[0, -1]], [self.expected] * 2)
        with patch.object(sampling, 'sampled_frames', side_effect=AssertionError('unexpected decode')):
            np.testing.assert_array_equal(self.run_recovery()[1], distances)

    def test_hidden_tag_cannot_be_filled_from_identical_anchors(self):
        centre = np.mean(self.pair[1], axis=0) - self.origin
        x, y = centre.astype(int)
        self.gray[y - 40 : y + 40, x - 40 : x + 40] = 110
        with (
            patch.object(sampling, 'sampled_frames', side_effect=self.scan),
            patch.object(sampling, 'crop_gray', side_effect=lambda frame, *_: frame),
        ):
            valid, _, _ = self.run_recovery()
        np.testing.assert_array_equal(valid, self.valid)

    def test_enhanced_decode_still_requires_correct_cells_on_raw_pixels(self):
        self.gray.fill(100)
        decoded = FrameDetection.from_target_corners(self.pair - self.origin)
        with (
            patch.object(sampling, 'sampled_frames', side_effect=self.scan),
            patch.object(sampling, 'crop_gray', side_effect=lambda frame, *_: frame),
            patch.object(recovery.MarkerDetector, 'detect', return_value=decoded),
        ):
            valid, _, _ = self.run_recovery()
        np.testing.assert_array_equal(valid, self.valid)

    def test_position_conflict_between_two_good_geometries_is_rejected(self):
        native = self.pair - self.origin
        shifted = FrameDetection.from_target_corners(native + [4.0, 0.0])
        with (
            patch.object(sampling, 'sampled_frames', side_effect=self.scan),
            patch.object(sampling, 'crop_gray', side_effect=lambda frame, *_: frame),
            patch.object(recovery.MarkerDetector, 'detect', return_value=shifted),
            patch.object(recovery._Tracker, 'observe', return_value=native),
        ):
            valid, _, reports = self.run_recovery()
        np.testing.assert_array_equal(valid, self.valid)
        self.assertEqual(reports[0]['counts'], {'conflict': 5})

    def test_template_tracking_recovers_shadowed_tag_with_brightness_gradient(self):
        tag0_corners = self.pair[0] - self.origin
        left = max(0, int(np.floor(tag0_corners[:, 0].min())) - 8)
        top = max(0, int(np.floor(tag0_corners[:, 1].min())) - 8)
        right = min(self.gray.shape[1], int(np.ceil(tag0_corners[:, 0].max())) + 8)
        bottom = min(self.gray.shape[0], int(np.ceil(tag0_corners[:, 1].max())) + 8)
        shadowed = self.gray.copy()
        gradient = np.linspace(0.25, 1.0, bottom - top, dtype=np.float32)[:, None]
        region = shadowed[top:bottom, left:right].astype(np.float32)
        region = region * 0.25 + np.linspace(0.0, 140.0, bottom - top, dtype=np.float32)[:, None]
        shadowed[top:bottom, left:right] = np.clip(region * gradient + 25.0, 0, 255).astype(np.uint8)
        grid0 = recovery.tag_grids()[0] > 0
        patch0, _ = recovery.rectify_quad(shadowed, tag0_corners)
        self.assertFalse(recovery.reads_tag_code(patch0, grid0))
        self.assertTrue(recovery.reads_tag_code(patch0, grid0, local_contrast=True))
        tag1_only = FrameDetection.from_target_corners(
            np.stack((np.full((4, 2), np.nan, np.float32), self.pair[1] - self.origin))
        )

        def exposures(rows):
            for row in rows:
                yield row, None, self.gray if row in (0, 6) else shadowed

        geometry = recovery._VerifiedObservations(
            self.cache.roi_px, self.cache.quick_corners, self.cache.recovered_corners,
            self.cache.attempted, self.cache.blocked,
        )
        with (
            patch.object(sampling, 'sampled_frames', side_effect=lambda video, times, rows: (
                (row, times[row], self.gray if row in (0, 6) else shadowed) for row in rows
            )),
            patch.object(sampling, 'crop_gray', side_effect=lambda frame, *_: frame),
            patch.object(recovery.MarkerDetector, 'detect', return_value=tag1_only),
        ):
            corners, methods = recovery._measure_gap(
                geometry, exposures, None, 1, 6, self.cache.corners[[0, -1]], self.estimator.distance,
            )
            valid, distances, reports = self.run_recovery()
        self.assertTrue(np.isfinite(corners).all())
        self.assertTrue(np.all(methods == 'template'))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(distances[1:6], self.expected, atol=1.5)
        self.assertEqual(reports[0]['accepted_rows'], [1, 2, 3, 4, 5])

    def test_single_tag_hybrid_recovery_keeps_native_tag_when_only_missing_tag_tracks_cleanly(self):
        native = self.pair - self.origin
        self.cache.quick_corners[1:6, 1] = self.pair[1]
        self.cache.quick_corners[1:6, 0] = np.nan
        tag1_only = FrameDetection.from_target_corners(
            np.stack((np.full((4, 2), np.nan, np.float32), native[1]))
        )
        call_count = {'n': 0}

        def observe_with_tag1_drift(_tracker, _gray):
            call_count['n'] += 1
            # First 7 calls are forward pass (rows 0..6), remaining calls are backward pass (rows 6..0).
            drifted = native.copy()
            if call_count['n'] <= 7:
                drifted[1] = native[1] + [2.0, 0.0]
            return drifted

        with (
            patch.object(sampling, 'sampled_frames', side_effect=self.scan),
            patch.object(sampling, 'crop_gray', side_effect=lambda frame, *_: frame),
            patch.object(recovery.MarkerDetector, 'detect', return_value=tag1_only),
            patch.object(recovery._Tracker, 'observe', autospec=True, side_effect=observe_with_tag1_drift),
        ):
            valid, distances, reports = self.run_recovery()
        self.assertTrue(valid.all())
        self.assertEqual(reports[0]['accepted_rows'], [1, 2, 3, 4, 5])
        self.assertEqual(reports[0]['counts'], {'template': 5})
        np.testing.assert_allclose(distances[1:6], self.expected, atol=1.5)

        # Even with valid native tag 1 corners, occluding tag 0 must keep the gap unrecovered.
        occluded = self.gray.copy()
        centre0 = np.mean(native[0], axis=0).astype(int)
        occluded[centre0[1] - 40 : centre0[1] + 40, centre0[0] - 40 : centre0[0] + 40] = 110
        fresh_dir = tempfile.TemporaryDirectory()
        self.addCleanup(fresh_dir.cleanup)
        self.cache.directory = Path(fresh_dir.name)
        call_count['n'] = 0

        def observe_occluded(_tracker, gray):
            call_count['n'] += 1
            out = native.copy()
            if gray is occluded:
                out[0] = np.nan
            if call_count['n'] <= 7:
                out[1] = native[1] + [2.0, 0.0]
            return out

        with (
            patch.object(sampling, 'sampled_frames', side_effect=lambda video, times, rows: (
                (row, times[row], self.gray if row in (0, 6) else occluded) for row in rows
            )),
            patch.object(sampling, 'crop_gray', side_effect=lambda frame, *_: frame),
            patch.object(recovery.MarkerDetector, 'detect', return_value=tag1_only),
            patch.object(recovery._Tracker, 'observe', autospec=True, side_effect=observe_occluded),
        ):
            valid_occ, _, _ = self.run_recovery()
        np.testing.assert_array_equal(valid_occ, self.valid)

    def test_boundary_gaps_do_not_extrapolate_and_timestamp_mismatch_fails(self):
        result = recovery._recover_long(
            self.cache, [[0, 2], [4, 7]], self.valid, self.estimator.distance, np.zeros(7), np.full(7, 'missing'), {}, None
        )
        self.assertEqual(result, [])
        self.cache.native_times_s = self.cache.query_times_s + 0.01
        with (
            patch.object(sampling, 'sampled_frames', side_effect=self.scan),
            self.assertRaisesRegex(ValueError, '曝光'),
        ):
            self.run_recovery()

    def test_refine_border_snaps_inward_from_outer_white_border(self):
        true = np.float32(self.pair - self.origin)
        raw = cv2.GaussianBlur(self.gray, (3, 3), .65).astype(np.float32)
        for tag in (0, 1):
            centre = true[tag].mean(axis=0)
            directions = true[tag] - centre
            outer_seed = true[tag] + directions / np.linalg.norm(directions, axis=1, keepdims=True) * 7.0
            fitted = recovery.refine_tag_border(raw, outer_seed)
            self.assertLess(np.linalg.norm(fitted - true[tag], axis=-1).mean(), 1.0)

    def test_inner_black_border_detector_snaps_outer_white_sticker_to_black_square(self):
        size = (800, 480)
        sticker_gray = np.full(size[::-1], 30, dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        true_local = self.pair - self.origin
        for tag, corners in enumerate(true_local):
            marker = cv2.aruco.generateImageMarker(dictionary, tag, 72)
            bordered = np.pad(marker, 6, constant_values=220)
            source = np.float32([[6, 6], [77, 6], [77, 77], [6, 77]])
            transform = cv2.getPerspectiveTransform(source, np.float32(corners))
            pixels = cv2.warpPerspective(bordered, transform, size, borderValue=30)
            mask = cv2.warpPerspective(np.full_like(bordered, 255), transform, size)
            sticker_gray[mask > 128] = pixels[mask > 128]

        detector = MarkerDetector((0, 0, *size), fast=True, inner_black_border=True)
        detected = detector.detect(sticker_gray)
        corners = detected.target_corners()
        self.assertTrue(np.isfinite(corners).all())
        for tag in (0, 1):
            self.assertLess(np.linalg.norm(corners[tag] - true_local[tag], axis=-1).mean(), 1.5)
        distance, status = self.estimator.distance(corners + self.origin)
        self.assertEqual(status, 'two_tags')
        self.assertAlmostEqual(distance, self.expected, delta=1.5)

        duplicated = np.hstack((sticker_gray, sticker_gray))
        dup_detector = MarkerDetector((0, 0, size[0] * 2, size[1]), fast=True, inner_black_border=True)
        self.assertTrue(dup_detector.detect(duplicated).has_duplicate_targets)

    def test_distance_identity_includes_border_mode(self):
        dist_id = tag_distance.identity()
        det_id = detection.identity()
        self.assertEqual(dist_id['border_mode'], 'inner_black_v1')
        self.assertEqual(dist_id['detector'], det_id)
        self.assertEqual(detection.distance_detector_identity(), dict(det_id, border_mode='inner_black_v1'))
        self.assertNotIn('border_mode', det_id)


"""全段快速扫描、按需补检、真实 PTS 与每手有效比例验收。"""


def found_pair():
    corners, _ = projected()
    return detection.FrameDetection(tuple(polygon[None] for polygon in corners), np.array([[0], [1]]),
                                    {tag: corners[tag].mean(axis=0) for tag in (0, 1)})


EMPTY = detection.FrameDetection((), None, {})


class SampledTagTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.request = TagDistanceRequest(self.root / 'raw.insv', 'recording', SIZES, 'sizes', CAMERA, 'camera',
                                          np.arange(4) / 30, -.12, TagPoseQuality(2., 2.))
        self.quick_results = {0: found_pair(), 3: found_pair()}
        self.complete_result = found_pair()
        self.quick_calls, self.recovery_calls = [], []

        def frames(video, times, indices):
            for index in np.sort(indices):
                frame = SimpleNamespace(index=int(index))
                yield int(index), float(times[index]), frame

        def detect(frame_detector, frame):
            index = frame.index
            if frame_detector.detector._fast:
                self.quick_calls.append(index)
                return self.quick_results.get(index, EMPTY)
            self.recovery_calls.append(index)
            return self.complete_result

        self.addCleanup(patch.stopall)
        patch.object(sampling, 'sampled_frames', side_effect=frames).start()
        patch.object(FrameDetector, 'detect', autospec=True, side_effect=detect).start()

    def measure_tag_distances(self, fraction=.5):
        return tag_distance.measure_tag_distances(replace(self.request, min_valid_fraction=fraction), self.root)

    def test_scans_every_output_frame_before_accepting_exactly_fifty_percent(self):
        result = self.measure_tag_distances()
        self.assertEqual(self.quick_calls, [0, 1, 2, 3])
        self.assertEqual(self.recovery_calls, [])
        self.assertEqual(result.report['valid_fraction'], .5)
        self.assertEqual(result.report['closed_mm'], 20.)
        self.assertEqual(result.report['open_mm'], 80.)
        self.assertIsNotNone(result.samples.closure)
        self.assertTrue(result.report['acceptance']['passed'])
        np.testing.assert_array_equal(result.samples.valid, [True, False, False, True])
        np.testing.assert_allclose(result.samples.times_s, self.request.video_times_s - .12)

    def test_recovery_stops_when_required_count_is_reached(self):
        self.quick_results = {0: found_pair()}
        result = self.measure_tag_distances()
        self.assertEqual(len(self.quick_calls), 4)
        self.assertEqual(len(self.recovery_calls), 1)
        self.assertEqual(result.report['acceptance']['valid_rows'], 2)
        self.assertEqual(result.report['detection']['recovery_attempted'], 1)

    def test_increasing_threshold_resumes_recovery_without_rescanning_or_repeating_frames(self):
        self.quick_results = {0: found_pair()}
        self.measure_tag_distances()
        recovered_before = list(self.recovery_calls)
        result = self.measure_tag_distances(.75)
        self.assertEqual(len(self.quick_calls), 4)
        self.assertEqual(len(self.recovery_calls), 2)
        self.assertNotEqual(self.recovery_calls[-1], recovered_before[0])
        self.assertEqual(result.report['acceptance']['valid_rows'], 3)
        self.assertEqual(result.report['acceptance']['minimum_valid_fraction'], .75)
        warmed = self.measure_tag_distances(.75)
        np.testing.assert_array_equal(warmed.samples.distance_mm, result.samples.distance_mm)
        self.assertEqual(len(self.recovery_calls), 2)

    def test_below_threshold_fails_and_reuses_exhausted_detection_cache(self):
        self.quick_results = {}
        self.complete_result = EMPTY
        for _ in range(2):
            with self.assertRaises(tag_distance.TagDistanceAcceptanceError) as raised:
                self.measure_tag_distances()
            self.assertEqual(raised.exception.report['valid_fraction'], 0.)
            self.assertIn('0/4', str(raised.exception))
            self.assertFalse(raised.exception.report['acceptance']['passed'])
        self.assertEqual(len(self.quick_calls), 4)
        self.assertEqual(len(self.recovery_calls), 4)

    def test_duplicate_ids_cannot_be_rescued_by_another_pass_missing_one_duplicate(self):
        pair = found_pair()
        duplicated = detection.FrameDetection((pair.corners[0], pair.corners[0] + 50, pair.corners[1]),
                                              np.array([[0], [0], [1]]), {1: pair.centres[1]})
        self.quick_results = {index: duplicated for index in range(4)}
        with self.assertRaises(tag_distance.TagDistanceAcceptanceError) as raised:
            self.measure_tag_distances()
        self.assertEqual(self.recovery_calls, [])
        self.assertEqual(raised.exception.report['sources'], {'ambiguous_detection': 4})

    def test_detected_pair_with_invalid_geometry_does_not_count_toward_threshold(self):
        corners, _ = projected()
        corners[0, 1:] = corners[0, 0]
        invalid = detection.FrameDetection(tuple(polygon[None] for polygon in corners), np.array([[0], [1]]),
                                           {tag: corners[tag].mean(axis=0) for tag in (0, 1)})
        self.quick_results = {index: invalid for index in range(4)}
        self.complete_result = invalid
        with self.assertRaises(tag_distance.TagDistanceAcceptanceError) as raised:
            self.measure_tag_distances()
        self.assertEqual(raised.exception.report['acceptance']['valid_rows'], 0)
        self.assertNotIn('two_tags', raised.exception.report['sources'])

    def test_changed_output_times_have_a_separate_detection_cache(self):
        self.measure_tag_distances()
        self.request = replace(self.request, video_times_s=np.arange(4) / 40)
        self.measure_tag_distances()
        self.assertEqual(len(self.quick_calls), 8)

    def test_forced_measurement_replaces_stale_completion_marker(self):
        original = self.measure_tag_distances()
        marker, = (self.root / 'tag_distance').glob('*/ready.json')
        os.utime(marker, (1, 1))
        distance = TagPoseEstimator.distance

        def revised(estimator, corners):
            value, source = distance(estimator, corners)
            return value + 1., source

        with recompute(), patch.object(TagPoseEstimator, 'distance', revised):
            recalculated = self.measure_tag_distances()

        np.testing.assert_array_equal(recalculated.samples.distance_mm, original.samples.distance_mm + 1.)
        np.testing.assert_array_equal(self.measure_tag_distances().samples.distance_mm, recalculated.samples.distance_mm)

    def test_clipped_cache_only_reads_full_quick_scan_on_a_miss(self):
        full_times = self.request.video_times_s
        self.quick_results = {index: found_pair() for index in range(len(full_times))}
        self.request = replace(self.request, video_times_s=full_times[1:], detection_times_s=full_times)
        first = self.measure_tag_distances()
        self.assertEqual(self.quick_calls, list(range(len(full_times))))

        read = sampling.SampledDetectionCache._read

        def read_clipped(cache, stage):
            self.assertEqual(len(cache.query_times_s), len(full_times) - 1)
            return read(cache, stage)

        with patch.object(sampling.SampledDetectionCache, '_read', read_clipped):
            reopened = self.measure_tag_distances()
        np.testing.assert_array_equal(first.samples.distance_mm, reopened.samples.distance_mm)
        self.assertEqual(first.report['acceptance'], reopened.report['acceptance'])

    def test_changed_roi_has_a_separate_corner_cache_and_json_safe_identity(self):
        self.measure_tag_distances()
        self.request = replace(self.request, roi_px=(550, 950, 1400, 1300))
        result = self.measure_tag_distances()
        self.assertEqual(len(self.quick_calls), 8)
        self.assertEqual(result.report['inputs']['roi_px'], [550, 950, 1400, 1300])

    def test_tampered_quick_cache_is_rejected(self):
        self.measure_tag_distances()
        next((self.root / 'sampled_tags').glob('*/quick.npz')).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, '哈希'):
            self.measure_tag_distances()

    def test_threshold_uses_ceiling_for_odd_output_count(self):
        self.request = replace(self.request, video_times_s=np.arange(5) / 30)
        result = self.measure_tag_distances()
        self.assertEqual(result.report['acceptance']['valid_rows'], 3)
        self.assertEqual(result.report['valid_fraction'], .6)

    def test_decimal_threshold_at_exact_ratio_does_not_require_an_extra_frame(self):
        self.request = replace(self.request, video_times_s=np.arange(50) / 30, max_missing_frames=50)
        self.quick_results = {index: found_pair() for index in range(7)}
        result = self.measure_tag_distances(.14)
        self.assertEqual(result.report['valid_fraction'], .14)
        self.assertEqual(self.recovery_calls, [])

    def test_coverage_pass_still_recovers_an_overlong_gap_and_stops_after_bridging_it(self):
        self.request = replace(self.request, video_times_s=np.arange(8) / 30, max_missing_frames=2)
        self.quick_results = {index: found_pair() for index in (0, 1, 6, 7)}
        result = self.measure_tag_distances()
        self.assertEqual(len(self.quick_calls), 8)
        self.assertGreater(len(self.recovery_calls), 0)
        self.assertLess(len(self.recovery_calls), 4)
        self.assertLessEqual(result.report['acceptance']['longest_missing_frames'], 2)

    def test_unrecoverable_tail_fails_even_with_more_than_fifty_percent_valid(self):
        self.request = replace(self.request, video_times_s=np.arange(8) / 30, max_missing_frames=2)
        self.quick_results = {index: found_pair() for index in range(5)}
        self.complete_result = EMPTY
        with self.assertRaisesRegex(tag_distance.TagDistanceAcceptanceError, '连续缺失 3 帧.*上限 2 帧') as raised:
            self.measure_tag_distances()
        self.assertEqual(raised.exception.report['valid_fraction'], .625)
        self.assertEqual(raised.exception.report['acceptance']['overlong_gaps'][0]['start_row'], 5)

    def test_stricter_gap_limit_resumes_cached_recovery_without_fast_rescan(self):
        self.request = replace(self.request, video_times_s=np.arange(8) / 30, max_missing_frames=4)
        self.quick_results = {index: found_pair() for index in (0, 1, 6, 7)}
        self.measure_tag_distances()
        self.assertEqual(self.recovery_calls, [])
        self.request = replace(self.request, max_missing_frames=2)
        result = self.measure_tag_distances()
        self.assertEqual(len(self.quick_calls), 8)
        self.assertGreater(len(self.recovery_calls), 0)
        self.assertTrue(result.report['acceptance']['passed'])

    def test_failed_contiguous_window_stops_without_trying_unrelated_missing_frames(self):
        self.request = replace(self.request, video_times_s=np.arange(64) / 30, max_missing_frames=5)
        self.quick_results = {index: found_pair() for index in range(40)}
        self.complete_result = EMPTY
        with self.assertRaises(tag_distance.TagDistanceAcceptanceError) as raised:
            self.measure_tag_distances()
        self.assertEqual(len(self.quick_calls), 64)
        self.assertEqual(len(self.recovery_calls), 6)
        self.assertEqual(raised.exception.report['detection']['stop_reason'], 'unrecoverable_gap')
        self.assertEqual(raised.exception.report['acceptance']['longest_missing_frames'], 24)
        # 已有补检证据已足以证明超限，重跑不再做无关补检。
        with self.assertRaises(tag_distance.TagDistanceAcceptanceError):
            self.measure_tag_distances()
        self.assertEqual(len(self.recovery_calls), 6)


class SourceFrameSelectionTests(unittest.TestCase):
    def source(self, pts):
        frames = [SimpleNamespace(pts=value, time_base=Fraction(1, 60000)) for value in pts]
        stream = SimpleNamespace(codec_context=SimpleNamespace(width=3840, height=1920),
                                 time_base=Fraction(1, 60000))
        container = MagicMock()
        container.__enter__.return_value = container
        container.streams.video = [stream]
        container.decode.return_value = iter(frames)
        return container, frames

    def test_nearest_pts_ties_use_earlier_frame_and_never_extrapolate(self):
        container, frames = self.source([0, 1001, 2002])
        period = 1001 / 60000
        queries = np.array([-.001, period / 2, period, 2 * period + .0001])
        with patch('av.open', return_value=container):
            selected = list(sampling.sampled_frames(Path('raw.insv'), queries, np.arange(4)))
        self.assertIsNone(selected[0][2])
        self.assertIs(selected[1][2], frames[0])
        self.assertIs(selected[2][2], frames[1])
        self.assertIsNone(selected[3][2])

    def test_video_gap_does_not_assign_a_distant_source_frame(self):
        container, _ = self.source([0, 1001, 6000])
        queries = np.array([.05])
        with patch('av.open', return_value=container):
            selected = list(sampling.sampled_frames(Path('raw.insv'), queries, np.array([0])))
        self.assertIsNone(selected[0][2])

    def test_duplicate_source_pts_are_rejected(self):
        container, _ = self.source([0, 1001, 1001])
        with patch('av.open', return_value=container), self.assertRaisesRegex(ValueError, '非递增'):
            list(sampling.sampled_frames(Path('raw.insv'), np.array([.1]), np.array([0])))

    def test_late_recovery_seeks_before_target_and_preserves_nearest_source_pts(self):
        container, frames = self.source([600000, 601001, 602002])
        query = np.array([601001 / 60000])
        with patch('av.open', return_value=container):
            selected = list(sampling.sampled_frames(Path('raw.insv'), query, np.array([0])))
        requested = container.seek.call_args.args[0]
        self.assertLess(requested, frames[0].pts)
        self.assertTrue(container.seek.call_args.kwargs['backward'])
        self.assertIs(selected[0][2], frames[1])
        self.assertEqual(selected[0][1], query[0])

    def test_recovery_prioritizes_known_tags_and_spreads_queries(self):
        corners = np.full((64, 2, 4, 2), np.nan)
        corners[32:, 0] = 1.
        order = recovery.recovery_order(np.arange(64), corners)
        self.assertEqual(set(order), set(range(64)))
        self.assertTrue((order[:32] >= 32).all())
        self.assertGreater(int(np.ptp(order[:8])), 20)


class TagDistanceAcceptanceTests(unittest.TestCase):
    def test_default_threshold_and_configuration_bounds(self):

        def tag_override(payload):
            return dict(gripper_tags=payload)

        self.assertEqual(load_reconstruction().gripper_tags.minimum_valid_fraction, .5)
        self.assertEqual(load_reconstruction().gripper_tags.maximum_missing_frames, 45)
        self.assertEqual(load_reconstruction().gripper_tags.roi_px, [0, 920, 1920, 1360])
        for value in (0., -1., 1.01, float('nan'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_reconstruction(overrides=tag_override({'minimum_valid_fraction': value}))
        for value in (-1, 1.5, True):
            with self.subTest(gap=value), self.assertRaises(ValueError):
                load_reconstruction(overrides=tag_override({'maximum_missing_frames': value}))
        self.assertEqual(load_reconstruction(overrides=tag_override(
            {'maximum_missing_frames': 0})).gripper_tags.maximum_missing_frames, 0)
        for roi in ([1, 2, 3], [600., 980, 1350, 1250], [1350, 980, 600, 1250], [0, 0, 2000, 1920]):
            with self.subTest(roi=roi), self.assertRaises(ValueError):
                load_reconstruction(overrides=tag_override({'roi_px': roi}))

    def test_shared_default_roi_matches_reconstruction_config_and_width_commands_removed(self):
        from umi.apps.calib import build_parser
        from umi.perception.gripper import default_tag_roi
        self.assertEqual(tuple(load_reconstruction().gripper_tags.roi_px), default_tag_roi())
        for command in ('preview-width', 'detect-width'):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                build_parser().parse_args([command, 'raw.insv'])
            self.assertEqual(error.exception.code, 2)

    def test_expert_gripper_tag_settings_override_runtime_detector_and_cache_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            default_cache = sampling.SampledDetectionCache(
                Path('raw.insv'), root, 'recording', np.arange(2) / 30, None
            )
            custom_cache = sampling.SampledDetectionCache(
                Path('raw.insv'), root, 'recording', np.arange(2) / 30, None,
                full_search_interval=10, candidate_limit=48,
                recovery_candidate_limit=12, recovery_batch_size=8,
            )
            self.assertNotEqual(default_cache.directory, custom_cache.directory)
            quick = sampling.QuickDetection(custom_cache)
            self.assertEqual(quick.detector.detector._candidate_limit, 48)
            self.assertEqual(quick.detector.detector._full_search_interval, 10)

    def test_actual_quick_and_recovery_search_do_not_escape_configured_roi(self):
        for positions, succeeds in [(((0, 700, 1050), (1, 1000, 1050), (0, 100, 100)), True),
                                     (((0, 700, 1050), (1, 1000, 1600)), False)]:
            with self.subTest(positions=positions), tempfile.TemporaryDirectory() as folder:
                half = bright_markers(positions, shape=(1920, 1920))
                pixels = np.column_stack((np.zeros_like(half), half))
                frame = av.VideoFrame.from_ndarray(pixels, format='gray')
                request = TagDistanceRequest(Path('raw.insv'), 'recording', SIZES, 'sizes', CAMERA, 'camera',
                                             np.arange(2) / 30, 0., TagPoseQuality(2., 2.))

                def frames(video, times, indices):
                    return iter((int(index), float(times[index]), frame) for index in np.sort(indices))

                with patch.object(sampling, 'sampled_frames', side_effect=frames):
                    if succeeds:
                        result = tag_distance.measure_tag_distances(request, Path(folder))
                        self.assertEqual(result.report['valid_fraction'], 1.)
                        self.assertTrue((result.samples.distance_mm > 20).all())
                    else:
                        with self.assertRaises(tag_distance.TagDistanceAcceptanceError) as raised:
                            tag_distance.measure_tag_distances(request, Path(folder))
                        self.assertEqual(raised.exception.report['acceptance']['valid_rows'], 0)

    def test_gap_boundaries_include_leading_trailing_and_all_missing_frames(self):
        for valid, expected in [([False, False, True, False], [[0, 2], [3, 4]]),
                                ([False, False], [[0, 2]]), ([True, True], [])]:
            with self.subTest(valid=valid):
                np.testing.assert_array_equal(recovery.missing_runs(np.array(valid)),
                                              np.array(expected, dtype=int).reshape(-1, 2))

    def test_exactly_fifteen_missing_frames_pass_and_sixteen_fail_at_high_coverage(self):
        request = TagDistanceRequest(Path('raw.insv'), 'recording', SIZES, 'sizes', CAMERA, 'camera',
                                     np.arange(40) / 30, 0., TagPoseQuality(2., 2.))
        for count, expected in [(15, True), (16, False)]:
            valid = np.ones(40, dtype=bool)
            valid[:count] = False
            report = tag_distance.acceptance_report(valid, request)
            self.assertEqual(report['passed'], expected)
            self.assertEqual(report['longest_missing_frames'], count)

    def test_each_arm_reports_measurement_quality_without_blocking_accepted_tracks(self):

        from umi.scene import schedule as workflow
        fixture = self.enterContext(SceneWorkflowWorkspace())
        fixture.build_scene()
        workflow.run_episode(fixture.episode_path)
        output = fixture.task_root / 'results'
        previous = output.resolve()
        for video, camera in list(fixture.cameras.items()):
            path = camera.files['front'].parent / 'tags.json'
            write_json(path, SIZES)
            fixture.cameras[video] = replace(camera, files=dict(camera.files, tag_distance=path),
                                            tag_distance_measurement=SIZES)
        report = dict(valid_fraction=.4, rows=10, sources={'two_tags': 4, 'missing': 6},
                      acceptance=dict(minimum_valid_fraction=.5, valid_rows=4, passed=False,
                                      maximum_missing_frames=15, longest_missing_frames=6,
                                      longest_missing_interval_s=[0., .2]))
        calls = []

        def measure(request, cache, **kwargs):
            calls.append(request)
            self.assertFalse(kwargs['strict'])
            times = request.video_times_s + request.episode_offset_s
            if request.video == fixture.recording_paths['right']:
                return TagDistanceResult(TagDistanceSeries(times, np.full(len(times), np.nan),
                                                           np.full(len(times), 'missing')), report)
            return TagDistanceResult(TagDistanceSeries(times, np.full(len(times), 50.),
                np.full(len(times), 'two_tags')), dict(valid_fraction=1., acceptance=dict(
                    passed=True, longest_missing_frames=0, maximum_missing_frames=15)))

        with patch.object(tag_distance, 'measure_tag_distances', side_effect=measure), \
                patch('umi.perception.video.decode.VideoDecode.run', return_value=[]):
            result = workflow.run_episode(fixture.episode_path)
        self.assertEqual(result['status'], 'ok')
        self.assertNotEqual(output.resolve(), previous)
        self.assertEqual(len(calls), 2)
        episode = json.loads((output / 'episode.json').read_text())
        self.assertTrue(episode['tag_distance']['left']['acceptance']['passed'])
        self.assertFalse(episode['tag_distance']['right']['acceptance']['passed'])


class SingleTagSymmetryTests(unittest.TestCase):
    @staticmethod
    def _symmetric_detection(width_mm: float, *, keep: tuple[int, ...] = (0, 1),
                             shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
                             shift_tag: int | None = None) -> detection.FrameDetection:
        half = width_mm / 2000.0
        t0 = np.array([-half, 0.024, 0.075])
        t1 = np.array([+half, 0.024, 0.075])
        if shift_tag == 0:
            t0 = t0 + np.asarray(shift_m, dtype=float)
        elif shift_tag == 1:
            t1 = t1 + np.asarray(shift_m, dtype=float)
        poses = [(np.array([2.9, 0.1, 0.05]), t0), (np.array([2.9, -0.1, 0.05]), t1)]
        corners, _ = projected(poses=poses)
        kept_corners = tuple(corners[tag][None] for tag in keep)
        kept_ids = np.array([[tag] for tag in keep], dtype=np.int32) if keep else None
        centres = {tag: corners[tag].mean(axis=0) for tag in keep}
        return detection.FrameDetection(kept_corners, kept_ids, centres)

    def _run_case(self, quick_results: dict[int, detection.FrameDetection], count: int,
                  *, max_missing_frames: int = 3, strict: bool = True):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            request = TagDistanceRequest(
                root / 'raw.insv', 'recording', SIZES, 'sizes', CAMERA, 'camera',
                np.arange(count) / 30.0, 0.0, TagPoseQuality(2.0, 2.0),
                max_missing_frames=max_missing_frames,
            )
            recovery_calls: list[int] = []

            def frames(video, times, indices):
                for index in np.sort(indices):
                    yield int(index), float(times[index]), SimpleNamespace(index=int(index))

            def detect(frame_detector, frame):
                if frame_detector.detector._fast:
                    return quick_results.get(frame.index, EMPTY)
                recovery_calls.append(frame.index)
                return EMPTY

            with patch.object(sampling, 'sampled_frames', side_effect=frames), \
                    patch.object(FrameDetector, 'detect', autospec=True, side_effect=detect):
                result = tag_distance.measure_tag_distances(request, root, strict=strict)
                reopened = tag_distance.measure_tag_distances(request, root, strict=strict)
            return result, reopened, recovery_calls

    def test_single_tag_symmetry_bridges_overlong_gap_with_sub_mm_accuracy(self):
        # 12 symmetric two-tag frames + 6 single-tag-0 frames + 6 single-tag-1 frames (> max_missing_frames=3).
        widths = np.linspace(36.0, 72.0, 24)
        quick = {}
        for idx, width in enumerate(widths):
            if 12 <= idx < 18:
                quick[idx] = self._symmetric_detection(float(width), keep=(0,))
            elif 18 <= idx < 24:
                quick[idx] = self._symmetric_detection(float(width), keep=(1,))
            else:
                quick[idx] = self._symmetric_detection(float(width), keep=(0, 1))
        result, reopened, recovery_calls = self._run_case(quick, len(widths), max_missing_frames=3)
        self.assertTrue(result.report['acceptance']['passed'])
        self.assertEqual(result.report['valid_fraction'], 1.0)
        self.assertEqual(result.report['acceptance']['longest_missing_frames'], 0)
        self.assertEqual(recovery_calls, [])
        self.assertEqual(result.report['sources'], {'two_tags': 12, 'single_tag_0': 6, 'single_tag_1': 6})
        sym = result.report['detection']['single_tag_symmetry']
        self.assertEqual(sym['calibration_pairs'], 12)
        self.assertEqual(sym['filled_rows'], 12)
        self.assertEqual(sym['filled_by_tag'], {'0': 6, '1': 6})
        np.testing.assert_allclose(result.samples.distance_mm, widths, atol=0.2)
        np.testing.assert_array_equal(reopened.samples.distance_mm, result.samples.distance_mm)
        np.testing.assert_array_equal(reopened.samples.source, result.samples.source)

    def test_single_tag_symmetry_rejects_asymmetric_pairs_and_lateral_outliers(self):
        # Asymmetric pairs: tag 0 moves while tag 1 stays fixed -> symmetry self-check RMSE > 2 mm -> disabled.
        asymmetric = {}
        for idx in range(16):
            width = 36.0 + idx * 2.0
            if idx < 12:
                asymmetric[idx] = self._symmetric_detection(
                    width, keep=(0, 1), shift_m=((idx - 6) * 0.002, 0.0, 0.0), shift_tag=0)
            else:
                asymmetric[idx] = self._symmetric_detection(width, keep=(0,))
        with self.assertRaises(tag_distance.TagDistanceAcceptanceError) as raised:
            self._run_case(asymmetric, 16, max_missing_frames=2)
        self.assertEqual(raised.exception.report['acceptance']['valid_rows'], 12)
        self.assertNotIn('single_tag_symmetry', raised.exception.report['detection'])

        # Symmetric pairs, but single-tag frame has a 30 mm out-of-plane outlier (> 20 mm limit) -> rejected.
        quick = {idx: self._symmetric_detection(50.0, keep=(0, 1)) for idx in range(12)}
        quick[12] = self._symmetric_detection(50.0, keep=(0,), shift_m=(0.0, 0.030, 0.0), shift_tag=0)
        result, _, _ = self._run_case(quick, 13, max_missing_frames=2)
        self.assertFalse(result.samples.valid[12])
        self.assertEqual(result.samples.source[12], 'missing')

    def test_viewer_accepts_single_tag_sources_and_rejects_mismatched_validity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'trajectory.csv'
            header = ['row', 't_video_s', 't_episode_s', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw',
                      'tag_distance_mm', 'tag_distance_valid', 'tag_distance_source', 'gripper_closure']
            with path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerow([0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 1, '50.0', '1', 'two_tags', '0.5'])
                writer.writerow([1, 0.1, 0.1, 0, 0, 0, 0, 0, 0, 1, '51.0', '1', 'single_tag_0', '0.48'])
                writer.writerow([2, 0.2, 0.2, 0, 0, 0, 0, 0, 0, 1, '52.0', '1', 'single_tag_1', '0.47'])
                writer.writerow([3, 0.3, 0.3, 0, 0, 0, 0, 0, 0, 1, '', '0', 'missing', ''])
            _, distances = read_flange_trajectory(path)
            self.assertEqual(distances['valid'], [True, True, True, False])
            self.assertEqual(distances['source'], ['two_tags', 'single_tag_0', 'single_tag_1', 'missing'])

            with path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerow([0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 1, '', '0', 'single_tag_0', ''])
            with self.assertRaises(ViewerDataError):
                read_flange_trajectory(path)

    def test_frame_detector_enables_local_auto_shrinking_and_parallel_quick_detection_matches_serial(self):
        roi = (0, 920, 1920, 1360)
        detector = FrameDetector(roi, mode='fast', inner_black_border=True)
        self.assertIsNone(detector.detector._fixed_roi)

        # 用 12 帧合成灰度图验证并行 QuickDetection 与串行结果完全一致、进度严格单调。
        synthetic = bright_markers(((0, 480, 180), (1, 1100, 180)), shape=(440, 1920))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            times = np.arange(12) / 30.0
            progress_counts: list[int] = []
            cache_par = sampling.SampledDetectionCache(
                root / 'raw.insv', root / 'par', 'sha', times, None, roi_px=roi,
                on_progress=lambda scan: progress_counts.append(scan.frames),
            )
            cache_ser = sampling.SampledDetectionCache(
                root / 'raw.insv', root / 'ser', 'sha', times, None, roi_px=roi,
            )
            q_par = sampling.QuickDetection(cache_par)
            q_ser = sampling.QuickDetection(cache_ser)
            q_ser._workers = 1
            fake_frame = SimpleNamespace()
            with patch.object(sampling, 'crop_gray', return_value=synthetic), \
                    patch.object(detection, 'crop_gray', return_value=synthetic):
                try:
                    for idx, ts in enumerate(times):
                        q_par.accept(idx, float(ts), fake_frame)
                        q_ser.accept(idx, float(ts), fake_frame)
                    q_par.flush()
                    q_ser.flush()
                finally:
                    q_par.close()
                    q_ser.close()
            self.assertEqual(progress_counts, list(range(1, 13)))
            np.testing.assert_allclose(cache_par.quick_corners, cache_ser.quick_corners, equal_nan=True)
            np.testing.assert_array_equal(cache_par.blocked, cache_ser.blocked)



