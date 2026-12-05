"""标定输入、阶段产物、验收与报告。"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from umi.calibration import acceptance, reports
from umi.calibration.pipeline import inputs
from umi.calibration.pipeline.board_detection import GridDetector
from umi.calibration.solve import board_pnp
from umi.config import loader as config
from umi.devices import calibration_assets as calibration
import copy
from unittest.mock import patch
from tests.fakes.registry import SAMPLE_CAMERA_JSON
from umi.calibration.models import Decision, IntrinsicsResult
from umi.calibration.validation import factory_comparison as factory
from umi.devices import calibration_assets as tcal
from umi.devices.x3 import factory_geometry as optical
from umi.devices.x3 import factory_kb4 as fit
from umi.devices.x3.factory_geometry import Kb4Model, Mei


class CoverageMetricTests(unittest.TestCase):
    grid = dict(tagCols=6, tagRows=6, tagSize=.024, tagSpacing=.3)
    kb4 = Kb4Model(500., 500., 720., 720., 0., 0., 0., 0.)

    def found(self):
        # Three frames, farthest corner at r = 0.3, 0.6, 0.9 (radius 960 px), all to the right of the principal point.
        def frame(r):
            x = 720 + r * 960
            return {0: np.array([[x, 720.], [x - 1, 720.], [x - 1, 721.], [x, 721.]])}
        return dict(n_frames=3, video_time_s=np.arange(3)/30, shape=(1920, 1920), dets={0: frame(.3), 1: frame(.6), 2: frame(.9)})

    def test_metric_names_do_not_encode_parameter_values(self):
        board = replace(config.load('calibration').values.board, coverage_percentile=50.0, coverage_reach=0.7)
        metrics = board_pnp.measure_board_coverage(self.found(), self.kb4, self.grid, parameters=board)
        self.assertAlmostEqual(metrics['reach_radius_percentile'], 0.6, places=2)
        self.assertEqual(metrics['coverage_percentile'], 50.0)
        self.assertEqual(metrics['coverage_radius_px'], 960.0)
        self.assertEqual(metrics['coverage_reach_threshold'], 0.7)
        self.assertEqual(metrics['frames_reaching_by_direction'], dict(right=1, left=0, down=0, up=0))
        rows = []
        acceptance.coverage_checks(rows, metrics, 0.5)
        self.assertIn('第 50 百分位', rows[0]['check'])
        self.assertIn('达到 0.7 的帧数', rows[1]['check'])
        self.assertEqual(rows[1]['value'], '1 / 0 / 0 / 0')


class Kb4Tests(unittest.TestCase):
    def test_named_access_and_json_list(self):
        from dataclasses import astuple

        kb4 = board_pnp.read_kb4(SAMPLE_CAMERA_JSON)
        self.assertIsInstance(kb4, Kb4Model)
        self.assertEqual(kb4.principal_point, (kb4.cx, kb4.cy))
        self.assertEqual(json.loads(json.dumps(list(astuple(kb4)))), list(astuple(kb4)))
        stored = IntrinsicsResult(Path('unused'), json.loads(json.dumps(list(astuple(kb4)))), {}, {})
        self.assertEqual(stored.kb4, kb4)
        self.assertEqual(stored.kb4.fx, kb4.fx)


class BoardLayoutTests(unittest.TestCase):
    def test_repository_prints_match_layout(self):
        self.assertEqual(inputs.board_layout_problems(), [])

    def test_measured_sizes_produce_the_existing_basalt_geometry(self):
        for size_mm in (24.0, 36.0, 23.9):
            with self.subTest(size_mm=size_mm):
                self.assertEqual(inputs.load_board(size_mm), dict(
                    tagCols=6, tagRows=6, tagSpacing=.3, tagSize=size_mm / 1000.0))
        for size_mm in (0, -1, float('nan'), float('inf')):
            with self.subTest(size_mm=size_mm), self.assertRaises(ValueError):
                inputs.load_board(size_mm)

    def test_shipped_print_images_decode_with_the_actual_detector(self):
        import cv2
        detector = GridDetector()
        for path in sorted((inputs.BOARD_JSON.parent / 'prints').glob('*.png')):
            with self.subTest(path=path.name):
                found = detector.detect(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
                self.assertEqual(set(found), set(range(36)))
                # Grid IDs increase rightwards, then upwards from the lower left.
                self.assertGreater(found[1][:, 0].mean(), found[0][:, 0].mean())
                self.assertLess(found[6][:, 1].mean(), found[0][:, 1].mean())

    def test_print_with_other_geometry_or_missing_asset_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reference = directory / 'aprilgrid.json'
            reference.write_bytes(inputs.BOARD_JSON.read_bytes())
            prints = directory / 'prints'
            prints.mkdir()
            metadata = json.loads((inputs.BOARD_JSON.parent / 'prints/A3_36mm_meta.json').read_text())
            record = prints / 'A3_36mm_meta.json'
            record.write_text(json.dumps(metadata))
            for name in metadata['files']:
                (prints / name).touch()
            with patch.object(inputs, 'BOARD_JSON', reference):
                self.assertEqual(inputs.board_layout_problems(), [])
                metadata['layout']['rows'] = 7
                record.write_text(json.dumps(metadata))
                problems = inputs.board_layout_problems()
                self.assertEqual(len(problems), 1)
                self.assertIn(record.name, problems[0])
                self.assertIn('行列或间距不同', problems[0])
                metadata['layout']['rows'] = 6
                record.write_text(json.dumps(metadata))
                (prints / metadata['files'][0]).unlink()
                self.assertIn('打印资产不存在', inputs.board_layout_problems()[0])

    def test_incompatible_layout_is_rejected_before_solving(self):
        original = json.loads(inputs.BOARD_JSON.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / 'aprilgrid.json'
            for change in (dict(family='tag25h9'), dict(black_border_bits=1), dict(tagSize=.024),
                           dict(tagRows=0), dict(tagSpacing=float('nan'))):
                with self.subTest(change=change), patch.object(inputs, 'BOARD_JSON', reference):
                    reference.write_text(json.dumps(original | change))
                    with self.assertRaises(ValueError):
                        inputs.load_board(24.)
                    self.assertTrue(inputs.board_layout_problems())


class FisheyeRefinementAndMaskTests(unittest.TestCase):
    def test_radial_weighted_pnp_resists_outer_pupil_shift(self):
        kb4 = Kb4Model(520.0, 520.0, 960.0, 960.0, 0.04, 0.002, -0.001, 0.0)
        model = kb4
        grid = dict(tagCols=6, tagRows=6, tagSpacing=0.3, tagSize=0.04)
        pts3d = board_pnp.grid_points_3d(grid)
        # Place board close enough (z=0.12 m) and shifted so tags span paraxial center to >760 px outer rim.
        T_cb_true = np.eye(4)
        T_cb_true[:3, 3] = np.array([-0.02, -0.09, 0.12])
        T_bc_true = np.linalg.inv(T_cb_true)

        dets = {}
        for tid, corners in pts3d.items():
            pts_cam = corners @ T_cb_true[:3, :3].T + T_cb_true[:3, 3]
            uv_ideal = model.project(pts_cam)
            r = np.hypot(uv_ideal[:, 0] - kb4.cx, uv_ideal[:, 1] - kb4.cy)
            # Simulate 2.5 mm forward entrance-pupil shift on outer-rim rays (r > 700 px).
            shift_z = np.where(r > 700.0, 0.0025, 0.0)
            pts_shifted = pts_cam.copy()
            pts_shifted[:, 2] -= shift_z
            dets[tid] = model.project(pts_shifted)

        solved = board_pnp.pnp_from_detections(dets, kb4, pts3d)
        self.assertIsNotNone(solved)
        err_mm = float(np.linalg.norm(solved['T_bc'][:3, 3] - T_bc_true[:3, 3]) * 1000.0)
        self.assertLess(err_mm, 0.6)
        # Also verify board_corner_sigma_px stays flat inside 680 px and grows smoothly outside.
        s_in = float(board_pnp.board_corner_sigma_px(np.array([960.0, 960.0 + 400.0]), kb4))
        s_out = float(board_pnp.board_corner_sigma_px(np.array([960.0, 960.0 + 820.0]), kb4))
        self.assertAlmostEqual(s_in, 0.6, places=4)
        self.assertGreater(s_out, 4.0)

    def test_bare_ring_mask_tracks_principal_point_without_gripper_cutout(self):
        import cv2
        from umi.config.reconstruction import load_reconstruction
        from umi.perception.video import lens

        measured = dict(cx=988.0, cy=935.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ring_path = lens.write_bare_ring_mask(measured, root / 'bare_ring.png', radius_px=880.0)
            ring = cv2.imread(str(ring_path), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(ring.shape, (1920, 1920))
            self.assertEqual(set(np.unique(ring)), {0, 255})
            # Bare-camera bottom-center region (where gripper silhouette would be 255) remains unmasked (0)!
            self.assertEqual(int(ring[1750, 988]), 0)
            # Asymmetry around (960, 960) proves the disc follows (cx=988, cy=935):
            # (988 + 875 = 1863, 935) is inside (0), while (988 - 885 = 103, 935) is outside (255).
            self.assertEqual(int(ring[935, 1863]), 0)
            self.assertEqual(int(ring[935, 103]), 255)

            # Rear mask flows through prepare_lens_settings when explicitly supplied.
            settings = lens.prepare_lens_settings(
                {},
                lens_settings={'rear': 'rear-yaml'},
                rear_mask=ring_path,
                output=root / 'settings',
                video=load_reconstruction().video,
            )
            rear_vid = settings.for_video('rear', root / 'rear.mp4')
            self.assertIsNotNone(rear_vid.mask)
            self.assertTrue(rear_vid.mask.is_file())

            # compose_gripper_ring_mask preserves gripper cutout while shifting outer ring to (cx, cy).
            fake_gripper = np.zeros((1920, 1920), dtype=np.uint8)
            fake_gripper[1700:1850, 900:1050] = 255
            fg_path = root / 'gripper.png'
            cv2.imwrite(str(fg_path), fake_gripper)
            combined_path = lens.compose_gripper_ring_mask(fg_path, measured, root / 'combined.png', radius_px=880.0)
            combined = cv2.imread(str(combined_path), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(int(combined[1750, 988]), 255)
            self.assertEqual(int(combined[935, 103]), 255)
            self.assertEqual(int(combined[935, 988]), 0)

    def test_intrinsics_monotonicity_gate_and_fov_band_diagnostics(self):
        from umi.calibration.models import Decision
        from umi.devices import calibration_assets as tcal

        reference = tcal.read_basalt(SAMPLE_CAMERA_JSON)
        checks_cfg = config.load('calibration').values.checks
        board_metrics = dict(
            reach_radius_percentile=0.85,
            coverage_percentile=99.0,
            coverage_reach_threshold=0.75,
            board_pose_fraction=0.95,
            board_distance_m=[0.22, 0.45],
            frames_reaching_by_direction=dict(right=8, left=8, down=8, up=8),
            reprojection_by_fov_band=[
                dict(lo_deg=0.0, hi_deg=40.0, corners=400, rms_px=0.19, p95_px=0.35),
                dict(lo_deg=40.0, hi_deg=60.0, corners=300, rms_px=0.25, p95_px=0.48),
                dict(lo_deg=60.0, hi_deg=75.0, corners=180, rms_px=0.34, p95_px=0.66),
                dict(lo_deg=75.0, hi_deg=85.0, corners=60, rms_px=0.46, p95_px=0.88),
            ],
        )
        good_kb4 = [reference['fx'], reference['fy'], reference['cx'], reference['cy'], *reference['k']]
        good_res = IntrinsicsResult(
            Path('unused'),
            good_kb4,
            dict(corners_per_frame=80, mean_reprojection_px=0.25, rms_reprojection_px=0.31),
            board_metrics,
        )
        rows = acceptance.assess_intrinsics(good_res, parameters=checks_cfg)
        by_id = {r['id']: r for r in rows}
        self.assertEqual(by_id['intrinsics.radial_monotonicity']['result'], 'OK')
        self.assertEqual(by_id['intrinsics.fov_band_rms']['result'], 'OK')
        self.assertIn('75–85°: 0.46', by_id['intrinsics.fov_band_rms']['value'])
        self.assertEqual(acceptance.decision(rows), Decision.ACCEPTED)

        # A folded KB4 curve (dr/dtheta <= 0 inside 85 deg) must be rejected with FAIL.
        folded_kb4 = [reference['fx'], reference['fy'], reference['cx'], reference['cy'], -0.35, 0.0, 0.0, 0.0]
        folded_res = IntrinsicsResult(
            Path('unused'),
            folded_kb4,
            dict(corners_per_frame=80, mean_reprojection_px=0.25, rms_reprojection_px=0.31),
            board_metrics,
        )
        folded_rows = acceptance.assess_intrinsics(folded_res, parameters=checks_cfg)
        folded_by_id = {r['id']: r for r in folded_rows}
        self.assertEqual(folded_by_id['intrinsics.radial_monotonicity']['result'], 'FAIL')
        self.assertEqual(acceptance.decision(folded_rows), Decision.REJECTED)


class FactoryKb4Tests(unittest.TestCase):
    def test_forward_conversion_rejects_nonmonotonic_or_inaccurate_fit(self):
        mei = Mei(3000., 2995., 958., 963., 1., 0., 0., 0., .002, -.003)
        fitted = dict(kb4=dict(fx=20., fy=20., cx=960., cy=960., k1=0., k2=0., k3=0., k4=0.),
                      views={'1920': dict(minimum_radial_derivative=-1.)})
        limits = SimpleNamespace(maximum_fit_rms_px=2., maximum_fit_p99_px=3.)
        with patch.object(fit, 'fit', return_value=fitted):
            with self.assertRaisesRegex(ValueError, '单调'):
                fit.fit_forward(mei, limits)
            fitted['views']['1920']['minimum_radial_derivative'] = 1.
            with self.assertRaisesRegex(ValueError, '误差超限'):
                fit.fit_forward(mei, limits)

    def test_fit_uses_heldout_domain_and_records_tangential_approximation_error(self):
        mei = Mei(3000., 2995., 958., 963., 1., 0., 0., 0., .002, -.003)
        result = fit.fit(mei)
        self.assertEqual(result['status'], 'ok')
        self.assertTrue(result['diagnostic_only'])
        self.assertEqual(result['acceptance'], 'not_evaluated')
        self.assertEqual(result['resolution'], [1920, 1920])
        self.assertEqual(len(result['attempts']), 2)
        validation = result['views']['1920']
        self.assertIn('1440', result['views'])
        self.assertGreater(validation['regions']['all']['pixels']['rms'], .01)
        self.assertGreater(validation['minimum_radial_derivative'], 0.)
        self.assertEqual(validation['regions']['all']['pixels']['invalid'], 0)
        self.assertEqual(validation['rectangle_samples'], validation['disc_samples']+validation['outside_nominal_disc'])
        self.assertGreater(validation['outside_nominal_disc'], 0)
        self.assertGreater(validation['boundary']['pixels']['count'], 100)
        training = set(map(tuple, fit.grid(1920, fit.FIT_SIDE, .5)))
        heldout = set(map(tuple, fit.grid(1920, fit.VALIDATION_SIDE, .37)))
        self.assertFalse(training & heldout)
        self.assertLess(validation['opencv']['projection_agreement_pixels']['maximum'], 1e-9)
        json.dumps(result, allow_nan=False)

    def test_unproject_preserves_backward_rays_and_board_pnp_does_not_fold_them(self):
        kb = Kb4Model(450., 451., 720., 719., .04, -.005, .001, 0.)
        theta = np.radians([0., 35., 89., 90., 95., 110., 140.])
        rays = np.column_stack((np.sin(theta), np.zeros(len(theta)), np.cos(theta)))
        pixels = kb.project(rays)
        np.testing.assert_allclose(kb.unproject(pixels), rays, atol=1e-10)
        actual = board_pnp.kb4_unproject(pixels, kb)
        np.testing.assert_allclose(actual, rays, atol=1e-10)
        self.assertTrue((actual[4:, 2] < 0).all())
        # A tag seen entirely behind the lens cannot seed the forward PnP stage.
        grid = board_pnp.grid_points_3d(dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024))
        detections = {i: kb.project(points+[.2, .1, -.2]) for i, points in grid.items()}
        self.assertIsNone(board_pnp.pnp_from_detections(detections, kb, grid))

    def test_opencv_is_diagnostic_not_spherical_ground_truth(self):
        # The same model at both ends makes conversion error exactly zero,
        # but a 960 px disc with f=500 crosses the 90 degree ray angle.
        kb = Kb4Model(500., 500., 719.5, 719.5, 0., 0., 0., 0.)
        validation = fit.validate(kb, kb, 1440)
        self.assertLess(validation['regions']['all']['pixels']['maximum'], 1e-9)
        self.assertGreater(validation['theta_max_degrees'], 90.)
        self.assertGreater(validation['opencv']['inverse_mismatch_samples'], 0)
        self.assertGreater(validation['orb_slam3_inverse_limits']['clipped_radius_samples'], 0)
        self.assertGreater(validation['orb_slam3_inverse_limits']['backward_or_horizon_reference_samples'], 0)

    def test_forward_board_pose_survives_distorted_radius_above_opencv_clip(self):
        kb = Kb4Model(150., 151., 720., 719., .6, 0., 0., 0.)
        grid = board_pnp.grid_points_3d(dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024))
        translation = np.array([.5, -.1, .3])
        detections = {i: kb.project(points+translation) for i, points in grid.items()}
        radius = np.linalg.norm((np.concatenate(list(detections.values()))-[kb.cx, kb.cy])/[kb.fx, kb.fy], axis=1)
        self.assertGreater(radius.max(), np.pi/2)
        pose = board_pnp.pnp_from_detections(detections, kb, grid)
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(pose['T_bc'][:3, 3], -translation, atol=1e-7)

    def test_narrow_rays_still_match_opencv_and_crop_resize_conventions(self):
        kb = Kb4Model(1000., 1001., 719.5, 719.5, .02, -.001, 0., 0.)
        validation = fit.validate(kb, kb, 1440)
        self.assertEqual(validation['opencv']['inverse_mismatch_samples'], 0)
        self.assertLess(validation['roundtrip_pixels']['maximum'], 1e-9)
        pixels = np.array([[0., 0.], [720., 600.], [1439., 1439.]])
        np.testing.assert_allclose(kb.unproject(pixels), kb.full_view().unproject(pixels+240), atol=1e-12)
        from umi.core.frame import scale_intrinsics
        scaled = scale_intrinsics(vars(kb), 1440, 720)
        np.testing.assert_allclose(Kb4Model(**scaled).unproject((pixels+.5)*.5-.5), kb.unproject(pixels), atol=1e-12)

    def test_folds_and_invalid_domains_cannot_be_silently_accepted(self):
        kb = Kb4Model(500., 500., 720., 720., -1., 0., 0., 0.)
        self.assertLess(fit.minimum_radial_derivative(kb, 1.), 0.)
        self.assertTrue(np.isnan(kb.project([[0., 0., -1.]])).all())
        self.assertEqual(fit.stats([1., np.nan])['invalid'], 1)
        mei = Mei(.001, .001, -10000., -10000., 2., 0., 0., 0., 0., 0.)
        with self.assertRaisesRegex(ValueError, '有效射线不足'):
            fit.fit(mei)


def offset():
    first = [1.94817, 4625., 4624., 2970., 2990., 1., 2., 90., 0., 0., 0.,
             .39, 1.24, -3.86, -.0001, -.002, 11904., 5952., 71.]
    second = first.copy()
    second[3] += 5952
    second[8:11] = [.001, -.0001, -.026]
    return '_'.join(map(str, [2., *first, *second, 199424.]))


class FactoryGeometryTests(unittest.TestCase):
    def test_metadata_blocks_preserve_identity_and_unsupported_formats_are_refused(self):
        parsed = optical.parse_offset(offset())
        self.assertEqual(parsed['mapping_status'], 'fixed')
        self.assertEqual(parsed['lens_assignment'], {'working': 1, 'environment': 0})
        self.assertEqual([lens['role'] for lens in parsed['lenses']], ['environment', 'working'])
        self.assertEqual(parsed['lenses'][1]['lens_type'], 71)
        self.assertEqual(parsed['lenses'][1]['tz'], -.026)
        self.assertEqual(parsed['lenses'][0]['roll'], 90.)
        for raw in (None, '2_bad', offset()+'_0', offset().replace('4625.0', 'nan'),
                    offset().replace('11904.0', '11903.0'), '1_'+offset().split('_', 1)[1]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                optical.parse_offset(raw)

    def test_half_offset_and_crop_preserve_rays(self):
        native = optical.parse_offset(offset())
        a = optical.lens_model(native['lenses'][0], 1920)
        b = optical.lens_model(native['lenses'][1], 1920)
        crop = optical.lens_model(native['lenses'][0], 1440)
        np.testing.assert_allclose([a.cx, a.cy], [b.cx, b.cy])
        rays = np.array([[0., 0., 1.], [.4, -.2, 1.], [-.6, .7, 1.]])
        np.testing.assert_allclose(a.project(rays)-240, crop.project(rays))
        np.testing.assert_allclose(a.unproject(a.project(rays)), rays/np.linalg.norm(rays, axis=1)[:, None], atol=1e-9)
        self.assertEqual(a.fx, 4625*1920/5952)

    def test_kb4_matches_opencv_and_invalid_rays_are_masked(self):
        model = optical.Kb4Model(530., 531., 720., 721., .1, -.05, .02, -.003)
        rays = np.array([[0., 0., 1.], [.6, .2, 1.], [-1., .5, 1.]])
        K = np.array([[model.fx, 0, model.cx], [0, model.fy, model.cy], [0, 0, 1.]])
        expected = cv2.fisheye.projectPoints(rays[:, None], np.zeros(3), np.zeros(3), K,
            np.array([model.k1, model.k2, model.k3, model.k4]))[0][:, 0]
        np.testing.assert_allclose(model.project(rays), expected)
        np.testing.assert_allclose(model.unproject(expected), rays/np.linalg.norm(rays, axis=1)[:, None], atol=1e-10)
        mei = optical.lens_model(optical.parse_offset(offset())['lenses'][0], 1920)
        self.assertTrue(np.isnan(mei.project([[0., 0., -1.]])).all())
        self.assertTrue(np.isnan(mei.unproject([[1e9, 1e9]])).all())

    def test_full_view_separates_extrapolation_and_exports_heatmap(self):
        native = optical.parse_offset(offset())
        mei = optical.lens_model(native['lenses'][0], 1920)
        kb = optical.Kb4Model(530., 530., 720., 720., .1, -.05, .02, -.003)
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp)/'rays.png'
            result = factory.ray_comparison(kb.full_view(), mei, 1920, image)
            self.assertGreater(result['regions']['outside_measured_crop']['sampled_points'], 0)
            self.assertGreater(result['regions']['measured_crop']['angular_degrees']['count'], 0)
            self.assertEqual(cv2.imread(str(image)).shape, (520, 520, 3))
            json.dumps(result, allow_nan=False)


class HeldoutComparisonTests(unittest.TestCase):
    def setUp(self):
        self.model = optical.Kb4Model(530., 531., 960., 961., .1, -.05, .02, -.003)
        self.grid = board_pnp.grid_points_3d(dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024))
        R = cv2.Rodrigues(np.array([.12, -.25, .07]))[0]
        self.detections = {i: self.model.project(p@R.T+[-.09, -.08, .45]) for i, p in self.grid.items()}

    def test_heldout_tags_are_not_used_to_fit_pose(self):
        perfect = factory.fit_board(self.model, self.detections, self.grid)
        self.assertLess(perfect['errors'].max(), 1e-5)
        changed = copy.deepcopy(self.detections)
        for tag in sorted(changed)[::3]:
            changed[tag] += [5., 0.]
        result = factory.fit_board(self.model, changed, self.grid)
        np.testing.assert_allclose(result['errors'], 5., atol=1e-5)
        np.testing.assert_allclose(result['fit_errors'], perfect['fit_errors'], atol=1e-5)

    def test_statistics_use_common_frames_and_report_failures(self):
        class Invalid:
            def unproject(self, pixels):
                return np.full((len(pixels), 3), np.nan)
        summary, _, common = factory.board_comparison({0: self.detections},
            dict(kb4=self.model, bad=Invalid()), self.grid, 1440)
        self.assertEqual(common, [])
        self.assertEqual(summary['models']['kb4']['successful_frames'], 1)
        self.assertEqual(summary['models']['kb4']['heldout_pixels']['count'], 0)
        self.assertTrue(summary['models']['bad']['failures'])

    def test_comparison_artifacts_survive_work_cleanup_and_corruption_invalidates_reuse(self):
        native = optical.parse_offset(offset())
        native['lenses'].reverse()  # Select metadata identity, not the list position.
        native.update(serial='camera', firmware='test', camera_model='Insta360 X3')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration = root/'calibration.json'
            calibration.write_text('{}')
            (root/'factory').mkdir()
            for size in (1440, 1920):
                (root/f'factory/{size}_mei_lens0_rays.png').write_bytes(b'old v1 plot')
            obs = {1920: {0: self.detections}, 1440: {0: {k: p-240 for k, p in self.detections.items()}}}
            with patch.object(board_pnp, 'read_kb4', return_value=self.model), \
                 patch.object(factory, '_observations', return_value=(obs, {0: np.full((1920, 1920), 80, np.uint8)}, {0: 1.}, [])):
                result = factory.compare(Path('C.insv'), dict(consistent=True, recordings=dict(C=native)),
                    calibration, {}, dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024), None, root)
            self.assertEqual(result['status'], 'ok')
            self.assertEqual(result['fits']['lens0']['status'], 'ok')
            self.assertEqual(result['fits']['lens1']['status'], 'ok')
            self.assertTrue((root/'factory/kb4_fit.json').is_file())
            self.assertEqual(calibration.read_text(), '{}')
            self.assertTrue(factory.is_reusable(root, result))
            self.assertEqual(result['views']['1920']['role'], 'measured_full_view')
            self.assertEqual(result['views']['1440']['role'], 'centred_1440_subcrop')
            self.assertEqual(result['mapping_status'], 'fixed')
            self.assertEqual(result['lens_assignment'], {'working': 1, 'environment': 0})
            self.assertEqual(len(result['native']['recordings']['C']['lenses']), 2)
            for size, view in result['views'].items():
                self.assertEqual(set(view['candidates']), {'mei_lens1'})
                self.assertEqual(set(view['board']['models']), {'kb4', 'mei_lens1', 'factory_fitted_kb4'})
                self.assertAlmostEqual(view['candidates']['mei_lens1']['parameters']['fx'], 4625*1920/5952)
                self.assertFalse((root/f'factory/{size}_mei_lens0_rays.png').exists())
            self.assertFalse(factory.is_reusable(root, dict(result, method_version=1)))
            text = '\n'.join(reports.factory_comparison_lines(result))
            self.assertIn('不参与标定验收', text)
            self.assertIn('1920×1920', text)
            self.assertIn('lens1 = 工作镜头', text)
            self.assertIn('未替代实测 A', text)
            self.assertIn('历史报告', '\n'.join(reports.factory_comparison_lines(
                dict(result, mapping_status='unverified_candidates'))))
            fit_path = root/'factory/kb4_fit.json'
            original_fit = fit_path.read_bytes()
            fit_path.write_bytes(b'broken')
            self.assertFalse(factory.is_reusable(root, result))
            fit_path.write_bytes(original_fit)
            self.assertTrue(factory.is_reusable(root, result))
            (root/'factory/1440_mei_lens1_rays.png').write_bytes(b'broken')
            self.assertFalse(factory.is_reusable(root, result))

    def test_fitted_parameters_survive_unavailable_board_video(self):
        native = optical.parse_offset(offset())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration = root/'calibration.json'
            calibration.write_text('{}')
            with patch.object(board_pnp, 'read_kb4', return_value=self.model), \
                 patch.object(factory, '_observations', side_effect=ValueError('bad video')):
                result = factory.compare(Path('C.insv'), dict(consistent=True, recordings=dict(C=native)),
                    calibration, {}, dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024), None, root)
            self.assertEqual(result['status'], 'partial')
            self.assertEqual(result['fits']['lens0']['status'], 'ok')
            self.assertEqual(result['fits']['lens1']['status'], 'ok')
            self.assertEqual(result['views']['1440']['board']['common_frames'], 0)
            self.assertIn('bad video', '\n'.join(reports.factory_comparison_lines(result)))
            self.assertFalse(factory.is_reusable(root, result))

    def test_environment_fit_failure_does_not_remove_working_lens_board_evidence(self):
        native = optical.parse_offset(offset())
        native['lenses'][0]['fx'] = 1.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration = root/'calibration.json'
            calibration.write_text('{}')
            (root/'factory').mkdir()
            stale = root/'factory/1440_lens0_kb4_fit_pixels.png'
            stale.write_bytes(b'old successful diagnostic')
            obs = {1920: {0: self.detections}, 1440: {0: {k: p-240 for k, p in self.detections.items()}}}
            with patch.object(board_pnp, 'read_kb4', return_value=self.model), \
                 patch.object(factory, '_observations', return_value=(obs, {}, {0: 1.}, [])):
                result = factory.compare(Path('C.insv'), dict(consistent=True, recordings=dict(C=native)),
                    calibration, {}, dict(tagCols=6, tagRows=6, tagSpacing=.3, tagSize=.024), None, root)
            self.assertEqual(result['status'], 'partial')
            self.assertEqual(result['fits']['lens0']['status'], 'failed')
            self.assertEqual(result['fits']['lens1']['status'], 'ok')
            self.assertEqual(result['views']['1440']['board']['common_frames'], 1)
            self.assertFalse(stale.exists())
            self.assertFalse(factory.is_reusable(root, result))


