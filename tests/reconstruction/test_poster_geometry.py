"""海报检测、场景约束和独立海报重建。"""

from __future__ import annotations

from umi.infra.paths import PROJECT_ROOT
from tests.fakes.registry import FIXTURES_DIR, v2_calibration_bundle
from tests.fakes.poster_vio import observation, selected_tag_frames, solve_joint_poster_imu
from tests.fakes.scene_workspace import (
    PosterIndependentWorkspace, PosterVioWorkspace, ProcessingWorkspace,
    RegistryVersionWorkspace, SceneFallbackWorkspace, SceneWorkflowWorkspace,
    bright_markers, independent_poster_fixture, make_poster_inputs,
    poster_fusion_fixture, poster_layout_fixture, poster_pose, poster_pose as pose,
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


class TagBoardTests(unittest.TestCase):
    def test_pdf_asset_dimensions_corner_order_and_source(self):
        board = load()
        self.assertEqual(board.ids, tuple(range(12, 89)))
        self.assertEqual((board.dictionary, board.border_bits), ('DICT_4X4_100', 1))
        self.assertEqual(board.geometry_status, 'pdf_design')
        np.testing.assert_allclose(board.corners_m[12], [[.06,.05,0],[.16,.05,0],[.16,.15,0],[.06,.15,0]])
        np.testing.assert_allclose(board.corners_m[88], [[.84,1.35,0],[.94,1.35,0],[.94,1.45,0],[.84,1.45,0]])
        self.assertEqual(provenance.file_hash(DEFAULT_LAYOUT.parent / board.source_pdf['path']), board.source_pdf['sha256'])

    def test_pdf_render_decodes_all_77_ids_in_declared_positions_and_orientations(self):
        renderer = shutil.which('pdftoppm')
        if renderer is None:
            self.skipTest('PDF rasterizer not installed')
        board = load()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'poster'
            subprocess.run([renderer, '-scale-to', '2400', '-png', '-singlefile',
                            str(DEFAULT_LAYOUT.parent / board.source_pdf['path']), str(output)], check=True,
                           capture_output=True, timeout=30)
            image = cv2.imread(str(output.with_suffix('.png')), cv2.IMREAD_GRAYSCALE)
        parameters = cv2.aruco.DetectorParameters()
        parameters.markerBorderBits = board.border_bits
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100), parameters)
        corners, ids, _ = detector.detectMarkers(image)
        self.assertIsNotNone(ids)
        self.assertEqual(sorted(ids.ravel().tolist()), list(board.ids))
        scale = np.array([image.shape[1], image.shape[0]]) / board.sheet_size_m
        for tag_id, detected in zip(ids.ravel().tolist(), corners):
            np.testing.assert_allclose(detected.reshape(4,2), board.corners_m[tag_id][:,:2]*scale, atol=2., rtol=0)

    def test_load_and_freeze_directly_from_poster_pdf(self):
        from umi.perception.poster.layout import freeze

        if shutil.which('pdftoppm') is None or shutil.which('pdfinfo') is None:
            self.skipTest('poppler-utils not installed')
        reference = load()
        self.assertEqual(load(DEFAULT_LAYOUT.parent).asset_hash, reference.asset_hash)
        pdf_path = DEFAULT_LAYOUT.parent / reference.source_pdf['path']
        from_pdf = load(pdf_path)
        self.assertEqual(from_pdf.ids, reference.ids)
        self.assertEqual((from_pdf.dictionary, from_pdf.border_bits), ('DICT_4X4_100', 1))
        self.assertEqual(from_pdf.source_pdf['sha256'], reference.source_pdf['sha256'])
        np.testing.assert_allclose(from_pdf.sheet_size_m, reference.sheet_size_m, atol=1e-4)
        for tag_id in reference.ids:
            np.testing.assert_allclose(from_pdf.corners_m[tag_id], reference.corners_m[tag_id], atol=3e-4)
        with tempfile.TemporaryDirectory() as temporary:
            frozen_path = Path(temporary) / 'devices/environment_poster.json'
            frozen = freeze(pdf_path, frozen_path)
            self.assertTrue(frozen_path.is_file())
            self.assertEqual(frozen.asset_hash, from_pdf.asset_hash)
            self.assertEqual(frozen.geometry_hash, from_pdf.geometry_hash)
            self.assertEqual(load(frozen_path).asset_hash, from_pdf.asset_hash)

    def test_invalid_layouts_are_rejected(self):
        original = json.loads(DEFAULT_LAYOUT.read_text())
        cases = []
        for key, value in [('units','mm'), ('dictionary','DICT_4X4_50'), ('border_bits',True),
                           ('sheet_size_m',[1.,float('nan')]), ('corner_order','unknown')]:
            doc = copy.deepcopy(original); doc[key] = value; cases.append(doc)
        doc=copy.deepcopy(original);doc['markers'][1]['id']=12;cases.append(doc)
        doc=copy.deepcopy(original);doc['markers'][0]['corners_m'][1][0]+=.01;cases.append(doc)
        doc=copy.deepcopy(original);doc['markers'][0]['corners_m'].reverse();cases.append(doc)
        doc=copy.deepcopy(original);doc['markers'][0]['corners_m'][0][2]=.001;cases.append(doc)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'layout.json'
            for i, doc in enumerate(cases):
                with self.subTest(i=i):
                    path.write_text(json.dumps(doc))
                    with self.assertRaises(ValueError): load(path)

    def test_geometry_identity_ignores_marker_serialization_order_but_tracks_dimensions(self):
        doc=json.loads(DEFAULT_LAYOUT.read_text())
        original=load()
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'layout.json'
            doc['markers'].reverse()
            path.write_text(json.dumps(doc))
            self.assertEqual(load(path).geometry_hash,original.geometry_hash)
            for marker in doc['markers']:
                marker['corners_m']=(np.asarray(marker['corners_m'])*.99).tolist()
            path.write_text(json.dumps(doc))
            self.assertNotEqual(load(path).geometry_hash,original.geometry_hash)


class PosterDetectionTests(unittest.TestCase):
    def test_shared_observation_reader_preserves_arrays_and_rejects_bad_archives(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video, archive = root / 'source.mkv', root / 'observations.npz'
            poster_recording(video, poster_layout_fixture([(12, 400, 400)]))
            observations = poster_detection.detect(video, poster_detection.DetectionSettings(border_bits=1))
            payload = {name: getattr(observations, name) for name in observations.__dataclass_fields__}
            np.savez_compressed(archive, **payload)
            loaded = poster_detection.load_observations(archive)
            for name, expected in payload.items():
                np.testing.assert_array_equal(getattr(loaded, name), expected)
                self.assertEqual(getattr(loaded, name).dtype, expected.dtype)
            incomplete = dict(payload)
            incomplete.pop('sample_indices')
            np.savez_compressed(archive, **incomplete)
            with self.assertRaises(KeyError):
                poster_detection.load_observations(archive)
            np.savez_compressed(archive, **dict(payload, sample_indices=np.full_like(
                observations.sample_indices, len(observations.video_times_s))))
            with self.assertRaisesRegex(ValueError, '索引越界'):
                poster_detection.load_observations(archive)
            np.savez_compressed(archive, **dict(payload, tag_ids=np.array([object()], dtype=object)))
            with self.assertRaises(ValueError):
                poster_detection.load_observations(archive)

    def test_detects_ids_beyond_gripper_dictionary_and_rejects_duplicates(self):
        image = poster_layout_fixture([(12, 400, 400), (88, 700, 400), (25, 1000, 400), (25, 1300, 400), (99, 400, 800)])
        found, duplicate, unknown = poster_detection.PosterDetector(poster_detection.DetectionSettings(border_bits=1)).detect(image)
        self.assertEqual([item[0] for item in found], [12, 88])
        self.assertEqual((duplicate, unknown), (1, 1))
        np.testing.assert_allclose(found[0][1], [[400, 400], [519, 400], [519, 519], [400, 519]], atol=1)

    def test_decision_margin_rejects_bad_cells_before_duplicate_counting(self):
        settings = poster_detection.DetectionSettings(border_bits=1, ids=(12,))
        detector = poster_detection.PosterDetector(settings)
        image = poster_layout_fixture([(12, 400, 400), (12, 650, 400),
                                       (12, 830, 400), (12, 1010, 400), (12, 1190, 400)])
        image[400:520, 400:520] = np.rot90(image[400:520, 400:520]).copy()
        found, _, _ = detector.detect(image, roi=(300, 300, 550, 550))
        self.assertEqual([tag for tag, _ in found], [12])
        self.assertGreater(poster_detection._marker_decision_margin(
            image, found[0][1], detector.expected_grids[12]), 100.)

        image[400:520, 830:950] = 120 + image[400:520, 830:950] // 25
        image[420:440, 1030:1050] = 255 - image[420:440, 1030:1050]
        checkerboard = np.indices((6, 6)).sum(axis=0) % 2 * 255
        image[400:520, 1190:1310] = checkerboard.repeat(20, axis=0).repeat(20, axis=1)
        # Pin the IDs so the margin check sees patches OpenCV may already reject.
        roi = (600, 300, 1350, 550)
        candidates = [np.array([[[x, 100], [x + 119, 100], [x + 119, 219], [x, 219]]], np.float32)
                      for x in (50, 230, 410, 590)]
        detector.detector = SimpleNamespace(detectMarkers=lambda _: (candidates, np.full((4, 1), 12), []))
        found, duplicates, unknowns = detector.detect(image, roi=roi)
        self.assertEqual((len(found), duplicates, unknowns, detector.last_low_margin_rejected), (1, 0, 0, 3))
        np.testing.assert_array_equal(found[0][1][0], [650, 400])
        detector.detect(image, roi=(0, 0, 0, 0))
        self.assertEqual(detector.last_low_margin_rejected, 0)

    def test_circular_domain_accepts_axial_periphery_and_rejects_diagonal_corner(self):
        image = poster_layout_fixture([(12, 900, 1680), (88, 260, 260)])
        packed = np.concatenate((image, np.full_like(image, 255)), axis=1)
        consumer = poster_detection.PosterDetection(poster_detection.DetectionSettings(border_bits=1))
        frame = SimpleNamespace(pts=1, time_base=.01, to_ndarray=lambda **_: packed)
        consumer.consume(0, frame)
        result = consumer.finish()
        np.testing.assert_array_equal(result.tag_ids, [12, 88])
        np.testing.assert_array_equal(result.in_calibrated_crop, [True, False])
        np.testing.assert_array_equal(result.usable, [True, False])
        np.testing.assert_array_equal(result.corners_px, result.corners_half_px)

    def test_real_video_left_half_pts_partial_visibility_and_crop(self):
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / 'packed.mkv'
            poster_recording(video, poster_layout_fixture([(12, 400, 400), (88, 100, 100)]), front=poster_layout_fixture([(55, 700, 700)]))
            settings = poster_detection.DetectionSettings(border_bits=1)
            result = poster_detection.detect(video, settings)
            np.testing.assert_array_equal(result.source_frame_indices, [0, 2])
            self.assertGreater(result.video_times_s[0], 1.)
            self.assertEqual(result.tag_ids.tolist(), [12, 88, 12, 88])
            self.assertEqual(result.usable.tolist(), [True, False, True, False])
            np.testing.assert_allclose(result.corners_px[0, 0], [400, 400], atol=1)
            np.testing.assert_allclose(result.imu_times_s(12000000), result.video_times_s[result.sample_indices]+.012)
            report = poster_detection.report(result, settings)
            self.assertEqual(report['sampled_frames'], 2)
            self.assertEqual(report['at_least_one_usable']['frames'], 2)
            self.assertEqual(report['usable_ids_per_frame'], [1, 1])
            self.assertEqual(report['outside_calibrated_crop_fraction'], .5)
            self.assertEqual(report['per_id']['55']['detected']['frames'], 0)

    def test_blank_video_and_sampled_gap_include_start_and_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / 'blank.mkv'
            poster_recording(video, poster_layout_fixture([]))
            settings = poster_detection.DetectionSettings(border_bits=1)
            result = poster_detection.detect(video, settings)
            self.assertEqual(result.corners_px.shape, (0, 4, 2))
            report = poster_detection.report(result, settings)
            self.assertEqual(report['at_least_one_usable']['fraction'], 0)
            self.assertIsNone(report['outside_calibrated_crop_fraction'])
            self.assertAlmostEqual(report['at_least_one_usable']['maximum_sampled_gap_s'],
                result.video_times_s[-1]-result.video_times_s[0]+2/poster_detection.FPS_SRC)

    def test_cache_checks_source_parameters_and_payload_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video, output = root / 'source.mkv', root / 'detection'
            poster_recording(video, poster_layout_fixture([(88, 500, 500)]))
            settings = poster_detection.DetectionSettings(border_bits=1)
            first = poster_detection.cached(video, output, settings)
            self.assertFalse(first['cache_reused'])
            with patch.object(poster_detection, 'detect', side_effect=AssertionError('cache must avoid decoding')):
                second = poster_detection.cached(video, output, settings)
            self.assertTrue(second['cache_reused'])
            self.assertEqual(first['identity_hash'], second['identity_hash'])
            changed = poster_detection.cached(video, output, replace(settings, minimum_side_px=200.))
            self.assertFalse(changed['cache_reused'])
            self.assertEqual(changed['at_least_one_usable']['fraction'], 0.)
            (output / 'observations.npz').write_bytes(b'broken')
            self.assertFalse(poster_detection.cached(video, output, replace(settings, minimum_side_px=200.))['cache_reused'])
            poster_recording(video, poster_layout_fixture([(12, 500, 500)]))
            latest = poster_detection.cached(video, output, settings)
            self.assertFalse(latest['cache_reused'])
            self.assertNotEqual(first['identity_hash'], latest['identity_hash'])
            self.assertEqual(latest['per_id']['88']['usable']['frames'], 0)

    def test_rejects_bad_settings(self):
        for kwargs in (dict(border_bits=0), dict(border_bits=True), dict(border_bits=1, frame_step=0),
                       dict(border_bits=1, full_frame_every=0),
                       dict(border_bits=1, minimum_side_px=float('nan')), dict(border_bits=1, ids=(100,)),
                       dict(border_bits=1, ids=(12, 12)), dict(border_bits=1, dictionary='DICT_4X4_50')):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                poster_detection.DetectionSettings(**kwargs)

    def test_follow_window_is_periodically_reset_by_full_frame_scan(self):
        settings = poster_detection.DetectionSettings(border_bits=1, full_frame_every=2)
        consumer = poster_detection.PosterDetection(settings)
        polygon = np.array([[400., 400.], [519., 400.], [519., 519.], [400., 519.]])
        with patch.object(consumer.detector, 'detect', side_effect=[
                ([(12, polygon)], 0, 0), ([(12, polygon)], 0, 0),
                ([(12, polygon)], 0, 0), ([(12, polygon)], 0, 0)]) as detect:
            for index in range(3):
                frame = type('Frame', (), {
                    'pts': index, 'time_base': 1,
                    'to_ndarray': lambda self, format: np.zeros((1920, 1920), np.uint8),
                })()
                consumer.consume(index * 2, frame)
        self.assertEqual(detect.call_args_list[0].kwargs['roi'], None)
        self.assertIsNotNone(detect.call_args_list[1].kwargs['roi'])
        self.assertEqual(detect.call_args_list[2].kwargs['roi'], None)

    def test_parallel_full_frame_detection_matches_serial_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / 'front_base_tags.mkv'
            poster_recording(
                video,
                poster_layout_fixture([]),
                front=poster_layout_fixture([(2, 700, 700), (3, 1100, 700)]),
            )
            settings = poster_detection.DetectionSettings(
                border_bits=1,
                frame_step=1,
                full_frame_every=1,
                ids=(2, 3),
                lens='front',
                thin_border_fallback=True,
            )
            serial = poster_detection.detect(video, settings, workers=1)
            parallel = poster_detection.detect(video, settings, workers=4)
            for field in serial.__dataclass_fields__:
                np.testing.assert_array_equal(getattr(parallel, field), getattr(serial, field))
            self.assertEqual(parallel.tag_ids.tolist(), [2, 3] * 4)

    def test_edge_ippe_centering_is_nonsingular_at_top_and_bottom_fisheye_poles(self):
        from umi.devices.x3.factory_geometry import Kb4Model
        from umi.perception.poster.pnp import solve_frame_candidates

        model = Kb4Model(fx=500., fy=500., cx=960., cy=960., k1=0.05, k2=0.0, k3=0.0, k4=0.0)
        tag = np.array([[-0.05, 0.05, 0.], [0.05, 0.05, 0.], [0.05, -0.05, 0.], [-0.05, -0.05, 0.]])
        # Place planar tag near bottom fisheye pole (y >> z > 0, x ~ 0) so mean ray z ~ [0, 0.98, 0.2].
        R_true = np.eye(3)
        t_true = np.array([0.0, 0.85, 0.18])
        cam_pts = tag @ R_true.T + t_true
        pixels = model.project(cam_pts)
        cands = solve_frame_candidates(tag, pixels, model)
        self.assertTrue(cands)
        best_rms, best_pose = cands[0]
        self.assertLess(best_rms, 0.5)
        np.testing.assert_allclose(best_pose[:3, 3], t_true, atol=5e-3)


class FusionBeforeTagsTests(unittest.TestCase):
    def test_refactoring_preserves_saved_prechange_solution(self):
        with np.load(FIXTURES_DIR / 'scene_fusion_before_tags.npz', allow_pickle=False) as data:
            times, poses, imu, expected = (data[key] for key in ('times', 'poses', 'imu', 'expected'))
        observation = VisualObservations(times, poses, np.arange(len(times)), 'scene')
        result = fusion.fuse(times, imu, {'front': observation}, {'front': np.eye(4)},
                             load_reconstruction(None).fusion, load_reconstruction(None).zupt, load_reconstruction(None))
        np.testing.assert_allclose(result.T_reference_imu, expected, rtol=0, atol=1e-10)
        self.assertTrue(result.tracked.all())
        self.assertEqual(result.evidence['actual_error'], 'not_measured')


class PosterGeometryTests(unittest.TestCase):
    def test_whitened_corner_errors_match_raw_errors_at_center_and_radial_noise_at_edge(self):
        parameters = load_reconstruction().poster
        model = SimpleNamespace(cx=721., cy=725.)
        observed = np.array([[[721., 725.], [1441., 725.], [1481., 725.], [1601., 725.]]])
        predicted = observed + [6., -8.]
        raw = np.linalg.norm(predicted - observed, axis=-1)
        errors = whitened_corner_errors_px(predicted, observed, model, parameters)
        np.testing.assert_array_equal(errors[:, :2], raw[:, :2])
        np.testing.assert_allclose(errors, raw * parameters.corners.sigma_px /
                                   corner_sigma_px(observed, model, parameters))
        self.assertTrue(np.all(np.diff(errors[0, 1:]) < 0.))
        per_tag, overall = whitened_tag_rms_px(predicted, observed, model, parameters)
        np.testing.assert_allclose(per_tag, [np.sqrt(np.mean(errors ** 2))])
        self.assertEqual(overall, per_tag[0])
        self.assertEqual(whitened_tag_rms_px(predicted[:0], observed[:0], model, parameters)[1], 0.0)

    def test_kb4_jacobian_optical_axis_and_fisheye(self):
        model = poster_pose.camera_model(poster_fusion_fixture()[9])
        points = np.array([[0.,0.,2.], [1e-10,0.,2.], [.4,-.7,1.2], [1.,.2,-.1]])
        numeric = np.stack([(model.project(points+np.eye(3)[i]*1e-6)-model.project(points-np.eye(3)[i]*1e-6))/2e-6 for i in range(3)], axis=2)
        np.testing.assert_allclose(model.project_jacobian(points), numeric, atol=2e-6, rtol=1e-6)

    def test_corner_factor_jacobians_match_gtsam_retract(self):
        data = poster_fusion_fixture()
        body = pose((.1,-.2,.03), (.2,-.1,.04))
        board = data[-1]
        points = data[8].corners_m[48]
        model = poster_pose.camera_model(data[9])
        ext = data[4]['rear']
        pixels = np.full((4,2), 700.)
        _, jb, jp = poster_pose.residual_and_jacobians(body, board, ext, points, pixels, model)
        for variable, analytic in ((0,jb), (1,jp)):
            numerical = []
            for axis in np.eye(6)*1e-6:
                plus, minus = [body, board], [body, board]
                plus[variable] = gtsam.Pose3(plus[variable]).retract(axis).matrix()
                minus[variable] = gtsam.Pose3(minus[variable]).retract(-axis).matrix()
                a = poster_pose.residual_and_jacobians(*plus, ext, points, pixels, model)[0]
                b = poster_pose.residual_and_jacobians(*minus, ext, points, pixels, model)[0]
                numerical.append((a-b)/2e-6)
            np.testing.assert_allclose(analytic, np.array(numerical).T, atol=2e-5, rtol=2e-6)

    def test_rear_seat_jacobian_matches_gtsam_retract(self):
        data = poster_fusion_fixture()
        detections, board, measured = data[7:10]
        body = pose((.1, -.2, .03), (.2, -.1, .04))
        board_pose = data[-1]
        base_ext = data[4]['rear']
        model = poster_pose.camera_model(measured)
        tag_id = int(detections.tag_ids[0])
        points = board.corners_m[tag_id]
        pixels = detections.corners_px[0]
        pose_key, board_key, seat_key = (gtsam.symbol('x', 0), gtsam.symbol('b', 0),
                                         gtsam.symbol('s', 0))
        correction = gtsam.Rot3(Rotation.from_rotvec((.03, -.04, .02)).as_matrix())
        state = gtsam.Values()
        state.insert(pose_key, gtsam.Pose3(body))
        state.insert(board_key, gtsam.Pose3(board_pose))
        state.insert(seat_key, correction)
        analytic = poster_factors.rear_rotation_error(
            state, pose_key, board_key, seat_key, base_ext, points, pixels, model)[3]
        numerical = []
        for axis in np.eye(3):
            plus = gtsam.Values(state)
            minus = gtsam.Values(state)
            plus.update(seat_key, correction.retract(1e-6 * axis))
            minus.update(seat_key, correction.retract(-1e-6 * axis))
            plus_residual = poster_factors.rear_rotation_error(
                plus, pose_key, board_key, seat_key, base_ext, points, pixels, model)[0]
            minus_residual = poster_factors.rear_rotation_error(
                minus, pose_key, board_key, seat_key, base_ext, points, pixels, model)[0]
            numerical.append((plus_residual - minus_residual) / 2e-6)
        np.testing.assert_allclose(analytic, np.array(numerical).T, atol=2e-4, rtol=2e-6)

    def test_batched_tag_cost_preserves_corner_order_without_derivatives(self):
        data = poster_fusion_fixture()
        body, board = pose((.1, -.2, .03), (.2, -.1, .04)), data[-1]
        model, ext = poster_pose.camera_model(data[9]), data[4]['rear']
        corners = np.array([data[8].corners_m[tag] for tag in (12, 48, 88) * 3])
        observed = np.arange(corners.shape[0] * 8).reshape(-1, 4, 2) + 650.
        body_key, board_key, rear_key = (gtsam.symbol(char, 0) for char in 'xbs')
        correction = gtsam.Rot3(Rotation.from_rotvec((.03, -.04, .02)).as_matrix())
        state = gtsam.Values()
        state.insert(body_key, gtsam.Pose3(body))
        state.insert(board_key, gtsam.Pose3(board))
        state.insert(rear_key, correction)
        for enabled in (False, True):
            with self.subTest(refine_rotation=enabled):
                graph = gtsam.NonlinearFactorGraph()
                poster_factors.add_tag_factors(graph, pose_key=lambda i: body_key,
                    board_key=board_key, rear_key=rear_key, base_ext=ext, model=model,
                    points=corners, pixels=observed, tag_indices=np.zeros(len(corners), int),
                    parameters=replace(data[6].poster, rear_rotation_refinement=replace(
                        data[6].poster.rear_rotation_refinement, enabled=enabled)))
                calibrated = ext.copy()
                if enabled:
                    calibrated[:3, :3] = correction.matrix() @ ext[:3, :3]
                expected = np.concatenate([poster_pose.residual_and_jacobians(
                    body, board, calibrated, pts, px, model)[0] for pts, px in zip(corners, observed)])
                self.assertEqual(graph.size(), 2)
                with patch.object(type(model), 'project_jacobian', side_effect=AssertionError):
                    actual = np.concatenate([graph.at(i).unwhitenedError(state) for i in range(graph.size())])
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)

    def test_native_poster_factors_match_python_linearization(self):
        native = poster_factors.native_factors()
        if not hasattr(native, 'PosterCornerFactor'):
            self.skipTest('Optional native poster factors are unavailable')
        data = poster_fusion_fixture()
        model = poster_pose.camera_model(data[9])
        body = pose((.1, -.2, .03), (.2, -.1, .04))
        board = pose((-.2, .3, -.1), (-.3, .2, .1))
        ext = data[4]['rear']
        body_key, board_key, rear_key = (gtsam.symbol(char, 0) for char in 'xbs')
        state = gtsam.Values()
        state.insert(body_key, gtsam.Pose3(body))
        state.insert(board_key, gtsam.Pose3(board))
        correction = gtsam.Rot3.RzRyRx(.03, -.04, .02)
        state.insert(rear_key, correction)
        # Exercise off-axis negative depth, an active barrier on each side of
        # its minimum, and an inactive barrier. Nine sightings span two batches.
        camera_points = np.array([[.1, -.2, -.03], [.03, .02, .0008],
                                  [-.02, .04, .0013], [.05, -.14, .9]])
        camera_from_board = ext @ np.linalg.inv(body) @ board
        corners = poster_pose.transform_points(np.linalg.inv(camera_from_board), camera_points)
        points = np.tile(corners, (9, 1, 1))
        pixels = np.tile(model.project(camera_points), (9, 1, 1))
        pixels[1:8] += [10., -16.]  # Mixed inlier/outliers in one batch, then a partial batch.
        modes = [False, True]
        for refine in modes:
            graphs = []
            for extension in (None, native):
                graph = gtsam.NonlinearFactorGraph()
                common = dict(pose_key=lambda _: body_key, board_key=board_key, base_ext=ext,
                              points=points, tag_indices=np.zeros(9, int), native=extension)
                poster_factors.add_tag_factors(graph, **common, rear_key=rear_key, model=model,
                    pixels=pixels, parameters=replace(data[6].poster, rear_rotation_refinement=replace(
                        data[6].poster.rear_rotation_refinement, enabled=refine)))
                poster_factors.add_tag_depth_barrier_factors(graph, **common)
                graphs.append(graph)
            self.assertEqual([g.size() for g in graphs], [3, 3])
            for i, cls in enumerate((native.PosterCornerFactor, native.PosterCornerFactor, native.PosterDepthFactor)):
                reference, optimized = (g.at(i) for g in graphs)
                self.assertIsInstance(optimized, cls)
                self.assertEqual(reference.keys(), optimized.keys())
                np.testing.assert_allclose(optimized.unwhitenedError(state), reference.unwhitenedError(state),
                                           atol=2e-10)
                np.testing.assert_allclose(optimized.error(state), reference.error(state), atol=1e-9)
                for actual, expected in zip(optimized.linearize(state).jacobian(), reference.linearize(state).jacobian()):
                    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-8)

    def test_seed_recovers_pose_with_changing_visible_ids(self):
        data = poster_fusion_fixture()
        detections, board, measured, truth, expected = data[7:]
        cameras = resample_pose_series(data[1], truth, detections.imu_times_s(measured['cam_time_offset_ns'])) @ np.linalg.inv(data[4]['rear'])
        points = np.array([board.corners_m[i] for i in detections.tag_ids])
        actual, rms = poster_pose.estimate_board(cameras, points, detections.corners_px, poster_pose.camera_model(measured), 5.)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        self.assertLess(rms, 1e-7)

    def test_seed_reports_sparse_frame_and_id_residuals(self):
        data = poster_fusion_fixture()
        detections, board, measured, truth, _ = data[7:]
        cameras = resample_pose_series(data[1], truth, detections.imu_times_s(measured['cam_time_offset_ns'])) @ np.linalg.inv(data[4]['rear'])
        points = np.array([board.corners_m[i] for i in detections.tag_ids])
        actual, rms, metrics = poster_pose.estimate_board(
            cameras, points, detections.corners_px, poster_pose.camera_model(measured), 5.,
            frame_ids=detections.sample_indices, tag_ids=detections.tag_ids, return_metrics=True)
        self.assertEqual(len(metrics['frame_rms_px']), len(np.unique(detections.sample_indices)))
        self.assertEqual(set(metrics['id_rms_px']), {str(i) for i in np.unique(detections.tag_ids)})
        self.assertAlmostEqual(metrics['rms_px'], rms)
        self.assertLess(metrics['median_px'], 1e-7)
        self.assertLess(metrics['p95_px'], 1e-7)


class PosterFusionTests(unittest.TestCase):
    def test_joint_method_solves_from_visual_imu_seeds(self):
        data = poster_fusion_fixture()
        baseline, times, imu, observations, extrinsics, trajectory, parameters, detections, board, measured = data[:10]
        parameters = parameters.with_overrides({
            'scene_map.poster.tag_fusion_enabled': True,
            'scene_map.poster.tag_fusion_method': 'joint',
        })
        result = poster.fuse_poster(make_poster_inputs(
            'left', baseline, times, imu, observations, extrinsics, trajectory, parameters,
            detections, board, measured))
        evidence = result.evidence['environment_poster']
        self.assertEqual(evidence['status'], 'fused')
        self.assertEqual(evidence['method'], 'joint')
        self.assertLess(evidence['final_reprojection_rms_px'], 1.)
        # 报告从顶层读融合级指标，与 staged 形状一致。
        self.assertEqual(result.evidence['visual_consistency_rms_m'], evidence['visual_consistency_rms_m'])
        self.assertEqual(result.T_reference_imu.shape, baseline.T_reference_imu.shape)

    def test_joint_without_observations_keeps_baseline_with_evidence(self):
        data = list(poster_fusion_fixture()[:10])
        data[6] = data[6].with_overrides({
            'scene_map.poster.tag_fusion_enabled': True,
            'scene_map.poster.tag_fusion_method': 'joint',
        })
        data[7] = replace(data[7], usable=np.zeros(len(data[7].usable), bool))
        result = poster.fuse_poster(make_poster_inputs('left', *data))
        self.assertIs(result.T_reference_imu, data[0].T_reference_imu)
        evidence = result.evidence['environment_poster']
        self.assertEqual((evidence['status'], evidence['method']), ('insufficient_observations', 'joint'))

    def test_joint_post_solve_cull_reoptimizes_without_the_bad_sighting(self):
        data = list(poster_fusion_fixture()[:10])
        data[6] = data[6].with_overrides({
            'scene_map.poster.tag_fusion_enabled': True,
            'scene_map.poster.tag_fusion_method': 'joint',
        })
        corners = data[7].corners_half_px.copy()
        corners[0] += [20., 0.]
        data[7] = replace(data[7], corners_half_px=corners)
        # 跳过求解前剔除，让坏观测留到求解后的剔除分支。
        with patch.object(poster, '_initial_sighting_errors', return_value=np.zeros(len(corners))):
            result = poster.fuse_poster(make_poster_inputs('left', *data))
        evidence = result.evidence['environment_poster']
        self.assertEqual((evidence['status'], evidence['method']), ('fused', 'joint'))
        self.assertGreaterEqual(evidence['culled_observations'], 1)

    def test_joint_map_inconsistency_is_a_poster_error_not_a_localization_failure(self):
        data = list(poster_fusion_fixture()[:10])
        data[6] = data[6].with_overrides({
            'scene_map.poster.tag_fusion_enabled': True,
            'scene_map.poster.tag_fusion_method': 'joint',
        })
        with patch.object(poster.fusion, 'measure_map_consistency',
                          side_effect=poster.fusion.SceneFusionQualityError('不一致')), \
                self.assertRaises(poster_pose.PosterGeometryError) as caught:
            poster.fuse_poster(make_poster_inputs('left', *data))
        self.assertNotIsInstance(caught.exception, poster.fusion.SceneFusionQualityError)

    def test_final_cull_cannot_remove_over_budget_even_if_overall_rms_is_small(self):
        data = poster_fusion_fixture()
        project = poster.project_observations

        def biased_prediction(*args):
            pixels, points = project(*args)
            pixels[:int(np.ceil(.16*len(pixels)))] += [11., 0.]
            return pixels, points

        with patch.object(poster, '_initial_sighting_errors', return_value=np.zeros(len(data[7].tag_ids))), \
                patch.object(poster, 'project_observations', side_effect=biased_prediction), \
                self.assertRaises(poster_pose.PosterGeometryError) as caught:
            poster.fuse_poster(make_poster_inputs('left', *data[:10]))
        self.assertEqual(caught.exception.metrics['culling']['reason'], 'count_budget')
        self.assertLess(caught.exception.metrics['rms_px'], data[6].poster.acceptance.maximum_reprojection_rms_px)

    def test_disabling_rear_refinement_fixes_the_exact_calibrated_rotation(self):
        data = list(poster_fusion_fixture()[:10])
        data[6] = data[6].with_overrides({'poster.rear_rotation_refinement.enabled': False})
        result = poster.fuse_poster(make_poster_inputs('left', *data))
        evidence = result.evidence['environment_poster']
        self.assertEqual(evidence['rear_rotation_correction_deg'], 0.)
        self.assertFalse(evidence['rear_rotation_refinement']['enabled'])
        np.testing.assert_array_equal(evidence['T_rear_camera_imu_optimized'], data[4]['rear'])

    def test_large_rear_correction_is_rejected_by_the_actual_solver(self):
        data = list(poster_fusion_fixture()[:10])
        data[6] = data[6].with_overrides({'poster.rear_rotation_refinement.maximum_correction_deg': 1e-8})
        with self.assertRaisesRegex(poster_pose.PosterGeometryError, '旋转修正超限'):
            poster.fuse_poster(make_poster_inputs('left', *data))

    def test_disabled_fusion_only_diagnoses_whatever_the_method(self):
        for method in poster.FUSION_METHODS:
            with self.subTest(method=method):
                data = list(poster_fusion_fixture()[:10])
                data[6] = data[6].with_overrides({
                    'scene_map.poster.tag_fusion_enabled': False,
                    'scene_map.poster.tag_fusion_method': method,
                })
                result = poster.fuse_poster(make_poster_inputs('left', *data))
                self.assertIs(result.T_reference_imu, data[0].T_reference_imu)
                self.assertEqual(result.evidence['environment_poster']['status'], 'diagnostics_only')

    def test_unknown_method_is_rejected_by_registry(self):
        data = list(poster_fusion_fixture()[:10])
        data[6] = data[6].with_overrides({
            'scene_map.poster.tag_fusion_enabled': True,
            'scene_map.poster.tag_fusion_method': 'nope',
        })
        with self.assertRaisesRegex(ValueError, 'staged'):
            poster.fuse_poster(make_poster_inputs('left', *data))

    def test_joint_method_matches_staged_relative_motion_on_fixture(self):
        data = poster_fusion_fixture()
        baseline, times, imu, observations, extrinsics, trajectory, parameters, detections, board, measured, truth = data[:11]
        staged, joint = (poster.fuse_poster(make_poster_inputs(
            'left', baseline, times, imu, observations, extrinsics, trajectory,
            parameters.with_overrides({
                'scene_map.poster.tag_fusion_enabled': True,
                'scene_map.poster.tag_fusion_method': method,
            }),
            detections, board, measured)) for method in ('staged', 'joint'))

        def centered_position_error(result):
            error = result.T_reference_imu[:, :3, 3] - truth[:, :3, 3]
            error -= error.mean(axis=0)
            return float(np.linalg.norm(error))

        self.assertLessEqual(centered_position_error(joint), centered_position_error(staged) * 1.1)

    def test_joint_method_culls_a_bad_tag_sighting(self):
        data = list(poster_fusion_fixture())
        detections = data[7]
        corners = detections.corners_half_px.copy()
        corners[0] += [20., 0.]
        data[7] = replace(detections, corners_half_px=corners)
        parameters = data[6].with_overrides({
            'scene_map.poster.tag_fusion_enabled': True,
            'scene_map.poster.tag_fusion_method': 'joint',
        })
        result = poster.fuse_poster(make_poster_inputs('left', *data[:6], parameters, data[7], data[8], data[9]))
        evidence = result.evidence['environment_poster']
        self.assertEqual(evidence['status'], 'fused')
        self.assertGreaterEqual(evidence['culled_observations'], 1)

    def test_joint_fusion_improves_relative_motion_and_uses_exact_rear_times(self):
        data = poster_fusion_fixture()
        baseline, times = data[:2]
        result = poster.fuse_poster(make_poster_inputs('left', *data[:10]))
        before = baseline.T_reference_imu[:, :3, 3]-data[10][:, :3, 3]
        after = result.T_reference_imu[:, :3, 3]-data[10][:, :3, 3]
        # An unknown board cannot establish absolute world translation; assess motion.
        before -= before.mean(axis=0); after -= after.mean(axis=0)
        self.assertLess(np.linalg.norm(after), np.linalg.norm(before)*.75)
        evidence = result.evidence['environment_poster']
        self.assertEqual(evidence['status'], 'fused')
        self.assertEqual(evidence['added_nodes'], len(data[7].video_times_s))
        self.assertLess(evidence['final_reprojection_rms_px'], evidence['initial_reprojection_rms_px'])
        self.assertEqual(result.T_reference_imu.shape, baseline.T_reference_imu.shape)
        np.testing.assert_array_equal(result.tracked, baseline.tracked)

    def test_diagnostics_and_empty_data_leave_baseline_exact(self):
        data = list(poster_fusion_fixture()[:10])
        data[6] = data[6].with_overrides({'scene_map.poster.tag_fusion_enabled': False})
        diagnosed = poster.fuse_poster(make_poster_inputs('left', *data))
        self.assertEqual(diagnosed.evidence['environment_poster']['status'], 'diagnostics_only')
        self.assertIs(diagnosed.T_reference_imu, data[0].T_reference_imu)
        data[6] = data[6].with_overrides({'scene_map.poster.tag_fusion_enabled': True})
        data[7] = replace(data[7], usable=np.zeros(len(data[7].usable), bool))
        with patch.object(poster, 'estimate_board', side_effect=AssertionError('must skip empty evidence')):
            empty = poster.fuse_poster(make_poster_inputs('left', *data))
        self.assertEqual(empty.evidence['environment_poster']['status'], 'insufficient_observations')
        self.assertIs(empty.T_reference_imu, data[0].T_reference_imu)

    def test_diagnostics_culls_an_isolated_bad_tag_sighting(self):
        data = list(poster_fusion_fixture()[:10])
        detections = data[7]
        corners = detections.corners_half_px.copy()
        corners[0] += [20., 0.]
        data[7] = replace(detections, corners_half_px=corners)
        data[6] = data[6].with_overrides({'scene_map.poster.tag_fusion_enabled': False})
        result = poster.fuse_poster(make_poster_inputs('left', *data))
        evidence = result.evidence['environment_poster']
        self.assertEqual(evidence['status'], 'diagnostics_only')
        self.assertGreaterEqual(evidence['culled_observations'], 1)
        self.assertGreater(evidence['pre_cull_reprojection_rms_px'],
                           evidence['initial_reprojection_rms_px'])
        self.assertIs(result.T_reference_imu, data[0].T_reference_imu)

    def test_moved_poster_is_not_silently_swallowed_as_localization_failure(self):
        data = list(poster_fusion_fixture()[:10])
        corners = data[7].corners_half_px.copy()
        corners[len(corners)//2:] += [50., 0.]
        data[7] = replace(data[7], corners_half_px=corners)
        with self.assertRaises(poster_pose.PosterGeometryError) as caught:
            poster.fuse_poster(make_poster_inputs('left', *data))
        self.assertNotIsInstance(caught.exception, fusion.SceneFusionQualityError)
        data[6] = data[6].with_overrides({'scene_map.poster.tag_fusion_enabled': False})
        diagnostic = poster.fuse_poster(make_poster_inputs('left', *data))
        self.assertEqual(diagnostic.evidence['environment_poster']['status'], 'rejected_diagnostics')
        self.assertIn('reprojection_metrics', diagnostic.evidence['environment_poster'])
        self.assertIn('median_px', diagnostic.evidence['environment_poster']['reprojection_metrics'])
        self.assertIs(diagnostic.T_reference_imu, data[0].T_reference_imu)

    def test_new_recording_reinitializes_poster_position(self):
        data = list(poster_fusion_fixture())
        detections, board, measured = data[7:10]
        moved = data[-1].copy(); moved[:3,3] += [.2, .1, .1]
        cameras = resample_pose_series(data[1], data[10], detections.imu_times_s(measured['cam_time_offset_ns'])) @ np.linalg.inv(data[4]['rear'])
        pixels, _ = poster_pose.project_observations(moved, cameras, np.array([board.corners_m[i] for i in detections.tag_ids]), poster_pose.camera_model(measured))
        data[7] = replace(detections, corners_half_px=pixels)
        refined = poster.fuse_poster(make_poster_inputs('left', *data[:10]))
        self.assertEqual(refined.evidence['environment_poster']['status'], 'fused')
        np.testing.assert_allclose(np.array(refined.evidence['environment_poster']['T_scene_board'])[:3,3], moved[:3,3], atol=.03)

    def test_shared_fusion_accepts_different_ids_on_each_arm(self):
        data = poster_fusion_fixture()
        baseline, times, imu, observations, extrinsics, trajectory, parameters, detections, board, measured = data[:10]
        common = dict(times=times, imu=imu, observations=observations, T_cam_imu=extrinsics,
                      trajectory_parameters=trajectory,
                      parameters=parameters.with_overrides({'scene_map.poster.tag_fusion_enabled': True}),
                      board=board, measured=measured)
        keep = [i for i, tag_id in enumerate(detections.tag_ids) if int(tag_id) in {18, 42, 82}]
        partial = replace(detections,
            sample_indices=detections.sample_indices[keep], tag_ids=detections.tag_ids[keep],
            corners_half_px=detections.corners_half_px[keep], side_px=detections.side_px[keep],
            in_calibrated_crop=detections.in_calibrated_crop[keep], usable=detections.usable[keep])
        contexts = [make_poster_inputs(**common, arm='left', baseline=baseline, detections=detections),
                    make_poster_inputs(**common, arm='right', baseline=replace(baseline, T_reference_imu=baseline.T_reference_imu.copy()),
                         detections=partial)]
        result = poster.refine_shared_poster_pose(contexts)
        self.assertEqual(result['left'].evidence['environment_poster']['status'], 'fused')
        self.assertEqual(result['right'].evidence['environment_poster']['status'], 'fused')
        self.assertEqual(result['right'].evidence['environment_poster']['visible_ids'], [18, 42, 82])

    def test_shared_fusion_keeps_distinct_camera_models_and_partial_tag_sets(self):
        data = poster_fusion_fixture()
        left = make_poster_inputs('left', *data[:10])
        detections = left.detections
        selected = np.flatnonzero(np.isin(detections.tag_ids, [18, 42, 82]))
        measured = dict(left.measured, fx=561.6, fy=488.25, cam_time_offset_ns=18000000)
        samples, ids = detections.sample_indices[selected], detections.tag_ids[selected]
        times = detections.video_times_s[samples] + .018
        cameras = resample_pose_series(left.times, data[10], times) @ np.linalg.inv(left.T_cam_imu['rear'])
        points = np.array([left.board.corners_m[int(tag)] for tag in ids])
        pixels, _ = poster_pose.project_observations(data[11], cameras, points, poster_pose.camera_model(measured))
        partial = replace(detections, sample_indices=samples, tag_ids=ids, corners_half_px=pixels,
            side_px=np.linalg.norm(pixels-np.roll(pixels, -1, axis=1), axis=2).min(axis=1),
            in_calibrated_crop=detections.in_calibrated_crop[selected], usable=detections.usable[selected])
        right = replace(left, arm='right', measured=measured, detections=partial)
        results = poster.refine_shared_poster_pose([left, right])
        for result in results.values():
            evidence = result.evidence['environment_poster']
            self.assertEqual(evidence['status'], 'fused')
            self.assertLess(evidence['final_reprojection_rms_px'], 1.)
        self.assertEqual(results['right'].evidence['environment_poster']['visible_ids'], [18, 42, 82])

    def test_shared_post_solve_cull_happens_before_the_overall_rms_gate(self):
        data = poster_fusion_fixture()
        context = make_poster_inputs('right', *data[:10])
        pixels = context.detections.corners_half_px.copy()
        pixels[0] += [60., 0.]
        left = replace(context, arm='left', detections=replace(context.detections, corners_half_px=pixels))
        with patch.object(poster, '_initial_sighting_errors', return_value=np.zeros(len(pixels))):
            results = poster.refine_shared_poster_pose([left, context])
        evidence = results['left'].evidence['environment_poster']
        self.assertEqual(evidence['culling']['stage'], 'optimization')
        self.assertEqual(evidence['culled_observations'], 1)
        self.assertGreater(evidence['pre_cull_reprojection_rms_px'], context.parameters.poster.acceptance.maximum_reprojection_rms_px)
        self.assertLess(evidence['final_reprojection_rms_px'], context.parameters.poster.acceptance.maximum_reprojection_rms_px)
        self.assertEqual(len(evidence['culling']['removed']), 1)
        self.assertNotIn('culling', results['right'].evidence['environment_poster'])

    def test_shared_two_stage_culling_uses_original_per_arm_budget(self):
        data = poster_fusion_fixture()
        right = make_poster_inputs('right', *data[:10])
        pixels = right.detections.corners_half_px.copy()
        pixels[:2] += [60., 0.]
        left = replace(right, arm='left', detections=replace(right.detections, corners_half_px=pixels))
        # Only the first bad sighting is detected by initialization.
        initial_errors = poster._initial_sighting_errors
        def mark_first(*args):
            errors = initial_errors(*args)
            errors[1:] = 0.
            return errors

        with patch.object(poster, '_initial_sighting_errors', side_effect=mark_first):
            result = poster.refine_shared_poster_pose([left, right])
            evidence = result['left'].evidence['environment_poster']
            self.assertEqual(evidence['culled_observations'], 2)
            audit = evidence['culling']
            self.assertEqual(audit['passes'], 2)
            self.assertEqual(audit['original_observations'], len(pixels))
            self.assertEqual([r['observation'] for r in audit['removed']], [0, 1])
            self.assertNotIn('culling', result['right'].evidence['environment_poster'])
            # Both single-stage proposals fit a one-observation budget. Their union does not.
            limited = replace(left, parameters=left.parameters.with_overrides(
                {'poster.culling.maximum_fraction': .9/len(pixels)}))
            with self.assertRaisesRegex(poster.PosterGeometryError, '累计剔除') as rejected:
                poster.refine_shared_poster_pose([limited, right])
            self.assertEqual(rejected.exception.metrics['culling']['reason'], 'count_budget')

    def test_shared_fusion_with_fixed_rear_extrinsics(self):
        data = list(poster_fusion_fixture()[:10])
        data[6] = data[6].with_overrides({'poster.rear_rotation_refinement.enabled': False})
        context = make_poster_inputs('left', *data)
        results = poster.refine_shared_poster_pose([context, replace(context, arm='right')])
        for result in results.values():
            evidence = result.evidence['environment_poster']
            self.assertEqual(evidence['rear_rotation_correction_deg'], 0.)
            np.testing.assert_array_equal(evidence['T_rear_camera_imu_optimized'], data[4]['rear'])

    def test_shared_poster_map_conflict_is_not_a_map_fallback_signal(self):
        data = poster_fusion_fixture()
        context = make_poster_inputs('left', *data[:10])
        with patch.object(poster.fusion, 'measure_map_consistency',
                          side_effect=poster.fusion.SceneFusionQualityError('不一致')), \
                self.assertRaises(poster_pose.PosterGeometryError) as caught:
            poster.refine_shared_poster_pose([context, replace(context, arm='right')])
        self.assertNotIsInstance(caught.exception, poster.fusion.SceneFusionQualityError)

    def test_shared_fusion_seed_follows_configured_method(self):
        data = poster_fusion_fixture()
        baseline, times, imu, observations, extrinsics, trajectory, parameters, detections, board, measured, truth = data[:11]
        common = dict(times=times, imu=imu, observations=observations, T_cam_imu=extrinsics,
                      trajectory_parameters=trajectory,
                      parameters=parameters.with_overrides({'scene_map.poster.tag_fusion_enabled': True}),
                      board=board, measured=measured, detections=detections)
        seeded = []
        for name, method in poster.FUSION_METHODS.items():
            def record(inputs, seed=method, name=name):
                seeded.append(name)
                return seed(inputs)
            configured = dict(common, parameters=common['parameters'].with_overrides({
                'scene_map.poster.tag_fusion_method': name}))
            with patch.dict(poster.FUSION_METHODS, {name: record}):
                result = poster.refine_shared_poster_pose([
                    make_poster_inputs(**configured, arm='left', baseline=baseline),
                    make_poster_inputs(**configured, arm='right',
                                        baseline=replace(baseline, T_reference_imu=baseline.T_reference_imu.copy()))])
            for arm in ('left', 'right'):
                evidence = result[arm].evidence['environment_poster']
                self.assertEqual((evidence['status'], evidence['method']), ('fused', name))
            error = result['left'].T_reference_imu[:, :3, 3] - truth[:, :3, 3]
            self.assertLess(np.linalg.norm(error - error.mean(axis=0)), .05)
        self.assertEqual(seeded, ['staged', 'staged', 'joint', 'joint'])

    def test_shared_fusion_keeps_arm_without_poster_observations_on_baseline(self):
        data = poster_fusion_fixture()
        baseline, times, imu, observations, extrinsics, trajectory, parameters, detections, board, measured = data[:10]
        empty = replace(detections,
            sample_indices=np.empty(0, dtype=int), tag_ids=np.empty(0, dtype=int),
            corners_half_px=np.empty((0, 4, 2), dtype=float), side_px=np.empty(0),
            in_calibrated_crop=np.empty(0, dtype=bool), usable=np.empty(0, dtype=bool))
        common = dict(times=times, imu=imu, observations=observations, T_cam_imu=extrinsics,
                      trajectory_parameters=trajectory,
                      parameters=parameters.with_overrides({'scene_map.poster.tag_fusion_enabled': True}),
                      board=board, measured=measured)
        right_baseline = replace(baseline, T_reference_imu=baseline.T_reference_imu.copy())
        result = poster.refine_shared_poster_pose([
            make_poster_inputs(**common, arm='left', baseline=baseline, detections=detections),
            make_poster_inputs(**common, arm='right', baseline=right_baseline, detections=empty),
        ])
        self.assertEqual(result['left'].evidence['environment_poster']['status'], 'fused')
        self.assertEqual(result['right'].evidence['environment_poster']['status'], 'not_observed_shared_board')
        self.assertIs(result['right'].T_reference_imu, right_baseline.T_reference_imu)

    def test_fusion_culls_one_bad_environment_sighting_and_reoptimizes(self):
        data = list(poster_fusion_fixture())
        detections = data[7]
        corners = detections.corners_half_px.copy()
        corners[0] += [20., 0.]
        data[7] = replace(detections, corners_half_px=corners)
        result = poster.fuse_poster(make_poster_inputs('left', *data[:10]))
        evidence = result.evidence['environment_poster']
        self.assertEqual(evidence['status'], 'fused')
        self.assertEqual(evidence['culled_observations'], 1)
        self.assertLess(evidence['final_reprojection_rms_px'], .2)


class PosterWorkflowTests(unittest.TestCase):
    def test_configuration_requires_layout_and_valid_thresholds(self):
        import tempfile

        from umi.infra.files import write_yaml
        from umi.scene.collection import resolve as scene_inputs
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'batch/collection.yaml'
            write_yaml(path, dict(
                schema_version=2,
                processing=dict(
                    poster=dict(detection=True),
                    map=dict(layout='shared', reference_arm='left'),
                    backend=dict(mode='scene_map'),
                ),
                capture=dict(kit='rig', arms=['left', 'right'], description=''),
            ))
            with self.assertRaisesRegex(ValueError, 'poster.layout 是必需字段'):
                scene_inputs.read_scene(path)
            write_yaml(path, dict(
                schema_version=2,
                processing=dict(
                    map=dict(layout='shared', reference_arm='left'),
                    poster=dict(layout=str(poster_layout.DEFAULT_LAYOUT), detection=True),
                    backend=dict(mode='scene_map', scene_map=dict(poster_constraint='staged')),
                ),
                capture=dict(kit='rig', arms=['left', 'right'], description=''),
            ))
            expert = Path(temporary)/'expert.yaml'
            write_yaml(expert, dict(standalone=dict(poster_fusion=True)))
            with self.assertRaisesRegex(ValueError, '未知字段'):
                SceneOverrides.load(expert)
            self.assertTrue(scene_inputs.read_scene(path).scene_map_poster_constraint_enabled)
            for override in (
                dict(poster=dict(detection=dict(minimum_pose_observation_times=2))),
                dict(poster=dict(corners=dict(sigma_px=0.))),
                dict(scene_map=dict(poster=dict(tag_fusion_enabled=True))),
            ):
                with self.subTest(override=override), self.assertRaises(ValueError):
                    load_reconstruction(overrides=override)

    def test_workflow_freezes_layout_and_reports_missing_rear_without_localizing_it(self):
        import json
        import shutil


        from umi.infra.files import read_yaml, write_yaml
        from umi.scene import schedule as workflow
        from umi.store.task_results import read_arm_summary
        helper = self.enterContext(SceneWorkflowWorkspace())
        helper.build_scene()
        original = helper.root/'poster.json'
        shutil.copyfile(poster_layout.DEFAULT_LAYOUT, original)
        declaration_path = helper.batch_root / 'collection.yaml'
        declaration = read_yaml(declaration_path)
        declaration['processing']['poster'] = dict(layout=str(original), detection=True)
        declaration['processing']['backend']['scene_map'] = dict(poster_constraint='off')
        write_yaml(declaration_path, declaration)
        identities = []

        def cached(video, output, settings, **kwargs):
            identities.append(kwargs['layout'].asset_hash)
            # Simulate the live asset being edited after the first arm starts.
            original.write_text('{}')
            report = dict(status='fixture', observations=0)
            kwargs['on_ready'](None, report)
            return report

        with patch.object(poster_detection, 'cached', side_effect=cached):
            workflow.run_episode(helper.episode_path)
        output = helper.task_root/'results'
        frozen = result_paths(output).evidence / 'devices/environment_poster.json'
        self.assertEqual(poster_layout.load(frozen).asset_hash, poster_layout.load().asset_hash)
        self.assertEqual(identities, [poster_layout.load().asset_hash]*2)
        for arm in ('left', 'right'):
            summary = read_arm_summary(output / arm)
            self.assertEqual(summary['fusion']['environment_poster']['status'], 'missing_rear_calibration')
        metadata = json.loads((output / 'episode.json').read_text())
        self.assertIn('devices/environment_poster.json', metadata['evidence_assets'])
        provenance.validate_assets(output.resolve(), metadata['assets'])

    def test_nanosecond_equivalent_times_merge_but_real_lens_offsets_do_not(self):
        front = np.array([.1, .2, .3, .4])
        rear = np.array([.1+1e-15, .2-1e-15, .313, .313])
        nodes, output, sightings = poster.observation_nodes(front, rear)
        np.testing.assert_array_equal(nodes[output], front)
        np.testing.assert_array_equal(sightings, [0, 1, 3, 3])
        self.assertEqual(len(nodes), 5)
        self.assertGreater(np.min(np.diff(nodes)), .01)

    def test_result_distinguishes_rear_localization_from_poster_fusion(self):

        from umi.reconstruction.backend_result import FusedTrajectory
        from umi.scene.episode import publish as trajectory_writers
        helper = self.enterContext(SceneWorkflowWorkspace())
        recording = helper.prepared_recordings[helper.recording_paths['left']]
        count = len(recording.video_times_s)
        for status in ('fused', 'diagnostics_only', 'insufficient_observations'):
            fused = FusedTrajectory(np.tile(np.eye(4), (count,1,1)), np.ones(count,bool), np.ones(count,bool),
                                    dict(environment_poster=dict(status=status)))
            track = trajectory_writers.write_arm_trajectory(recording, fused, 0., 'test', helper.root/status)
            rear = track.metadata['frame_geometry']['rear_lens']
            self.assertFalse(rear['used_for_localization'])
            self.assertEqual(rear['used_for_poster_fusion'], status == 'fused')
            self.assertEqual(rear['used'], status == 'fused')


class LocalizationPolishTests(unittest.TestCase):
    def test_principal_disc_re_evaluates_shifted_principal_point_preserving_explicit_culls(self):
        # Marker 12 near x=40..100 (left edge), marker 13 near x=930..990 (center), marker 14 near x=1790..1850 (right edge).
        corners = np.array([
            [[40., 930.], [100., 930.], [100., 990.], [40., 990.]],
            [[930., 930.], [990., 930.], [990., 990.], [930., 990.]],
            [[1790., 930.], [1850., 930.], [1850., 990.], [1790., 990.]],
        ], dtype=np.float64)
        obs = poster_detection.TagObservations(
            source_frame_indices=np.array([0], dtype=np.int64),
            video_times_s=np.array([0.0], dtype=np.float64),
            sample_indices=np.zeros(3, dtype=np.int64),
            tag_ids=np.array([12, 13, 14], dtype=np.int32),
            corners_half_px=corners,
            side_px=np.full(3, 60.0, dtype=np.float64),
            in_calibrated_crop=np.array([False, True, False]),
            usable=np.array([False, False, False]),  # marker 13 was explicitly culled earlier!
            duplicate_ids=np.array([0], dtype=np.int32),
            unknown_detections=np.array([0], dtype=np.int32),
        )
        # Shift principal point left to cx=890: left marker (max dx=850 <= 880) enters disc;
        # right marker (max dx=960 > 880) stays outside; explicitly culled center marker stays usable=False.
        shifted = obs.with_principal_disc(890.0, 960.0, max_radius_px=880.0, minimum_side_px=20.0)
        np.testing.assert_array_equal(shifted.in_calibrated_crop, [True, True, False])
        np.testing.assert_array_equal(shifted.usable, [True, False, False])

    def test_parallel_roi_following_matches_single_worker_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / 'moving_poster.mkv'
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
            marker_12 = cv2.aruco.generateImageMarker(dictionary, 12, 120)
            marker_25 = cv2.aruco.generateImageMarker(dictionary, 25, 120)
            with av.open(str(video), 'w') as container:
                stream = container.add_stream('ffv1', rate=Fraction(60000, 1001))
                stream.width, stream.height, stream.pix_fmt = 3840, 1920, 'gray'
                for i in range(11):
                    rear = np.full((1920, 1920), 255, np.uint8)
                    front = np.full((1920, 1920), 255, np.uint8)
                    rear[500 + i * 8:620 + i * 8, 600 + i * 10:720 + i * 10] = marker_12
                    rear[700 + i * 6:820 + i * 6, 900 - i * 5:1020 - i * 5] = marker_25
                    packed = np.concatenate([rear, front], axis=1)
                    frame = av.VideoFrame.from_ndarray(packed, format='gray')
                    frame.pts, frame.time_base = i + 60, Fraction(1001, 60000)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)

            settings = poster_detection.DetectionSettings(border_bits=1, frame_step=1, full_frame_every=3)
            serial = poster_detection.detect(video, settings, workers=1)
            parallel = poster_detection.detect(video, settings, workers=3)
            self.assertEqual(len(serial.tag_ids), 22)
            for field in serial.__dataclass_fields__:
                np.testing.assert_array_equal(getattr(serial, field), getattr(parallel, field), err_msg=field)

    def test_visual_factor_thinning_preserves_segment_endpoints_and_front_seed_priority(self):
        # Two contiguous tracking segments: [0,1,2,3,4] at 30 Hz (dt=1/30s) and [10,11,12].
        indices = np.array([0, 1, 2, 3, 4, 10, 11, 12], dtype=np.int64)
        times = indices.astype(np.float64) / 30.0
        transforms = np.tile(np.eye(4), (len(indices), 1, 1))
        obs = VisualObservations(imu_times_s=times, T_reference_camera=transforms, indices=indices, reference_frame='scene')
        thinned = fusion.thin_visual_observations(obs, 0.08, 0.5)
        # Segment 1 (0.00, 0.033, 0.067, 0.100, 0.133): keeps 0 (start), 3 (0.100 >= 0.08), 4 (end).
        # Segment 2 (0.333, 0.367, 0.400): keeps 10 (start) and 12 (end).
        np.testing.assert_array_equal(thinned.indices, [0, 3, 4, 10, 12])

        # Seed priority: even if dict inserts 'rear' before 'front', 'front' pose must win on shared states.
        t_grid = np.array([0.0, 0.1, 0.2], dtype=np.float64)
        rear_tf = np.tile(np.eye(4), (3, 1, 1))
        rear_tf[:, 0, 3] = [9.0, 9.5, 10.0]
        front_tf = np.tile(np.eye(4), (3, 1, 1))
        front_tf[:, 0, 3] = [1.0, 1.5, 2.0]
        rear_obs = VisualObservations(t_grid, rear_tf, np.array([0, 1, 2]), 'scene')
        front_obs = VisualObservations(t_grid, front_tf, np.array([0, 1, 2]), 'scene')
        params = load_reconstruction(None)
        seed = fusion.seed_states(
            t_grid,
            {'rear': rear_obs, 'front': front_obs},
            {'front': np.eye(4), 'rear': np.eye(4)},
            params,
        )
        np.testing.assert_allclose(seed.positions[:, 0], [1.0, 1.5, 2.0], atol=1e-9)


