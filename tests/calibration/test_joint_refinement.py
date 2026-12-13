import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from umi.apps import calib as calib_cli
from umi.calibration import acceptance, devices, joint, precheck, result_io, workflow
from umi.calibration.joint import _candidate_document, decide
from umi.calibration.models import Step
from umi.calibration.pipeline import inputs
from umi.calibration.pipeline.joint_observations import _refine_kb4_pose, observe
from umi.calibration.pipeline.inputs import c_validation_parameters
from umi.calibration.solve.board_pnp import grid_points_3d
from umi.calibration.solve.joint_rig import InertialWindows, aligned_pairs, fit
from umi.calibration.validation.joint_trajectory import (
    compare_map_and_fusion,
    load_visual_observations,
    save_visual_observations,
    visual_cache_identity,
)
from umi.calibration.validation.visual_scale import estimate_scale
from umi.config import loader
from umi.core.geometry import transform
from umi.devices import calibration_assets, registry
from umi.devices.x3.factory_geometry import Kb4Model
from umi.infra.files import write_json
from umi.infra.provenance import canonical_hash, file_hash
from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations


class JointRigTests(unittest.TestCase):
    @staticmethod
    def scene_motion(t):
        phase = t[:, None] * [1.1, 1.7, 2.3] + [0.2, -0.3, 0.5]
        r = Rotation.from_euler('xyz', np.sin(phase) * [0.45, 0.27, 0.37])
        p = np.cos(phase) * [0.17, 0.13, 0.1]
        w = np.tile(np.eye(4), (len(t), 1, 1))
        w[:, :3, 3], w[:, :3, :3] = p, r.as_matrix()
        return w

    def test_joint_fit_recovers_separate_mounts_and_board_transform(self):
        t = np.arange(0.0, 9.0, 0.002)
        ts = np.arange(0.1, 8.9, 0.1)
        W = self.scene_motion(t)
        rot = Rotation.from_matrix(W[:, :3, :3])
        omega = (rot[:-1].inv() * rot[1:]).as_rotvec() / 0.002
        acc = -W[:, :3, 3] * np.square([1.1, 1.7, 2.3])
        imu = dict(t_s=t, gyr=np.vstack([omega, omega[-1]]), acc=rot.inv().apply(acc - [0.0, 0.0, -9.81]))
        initial, terms, poses, truth = {}, {}, {}, {}
        for i, lens in enumerate(('front', 'rear')):
            IC = transform(Rotation.from_euler('y', i * 2.9).as_matrix(), [0.01, 0.02 * i, 0.03])
            truth[lens] = np.linalg.inv(IC)
            offset = (i + 1) * 0.006
            poses[lens] = self.scene_motion(ts + offset) @ IC
            terms[lens] = InertialWindows(dict(t=ts, poses=poses[lens]), imu, round(offset * 1e9))
            perturb = transform(Rotation.from_rotvec([0.02, -0.01, 0.03]).as_matrix(), [0.004 * (i + 1), -0.005, 0.008])
            initial[lens] = perturb @ truth[lens]
        X = transform(Rotation.from_euler('x', 0.42).as_matrix(), [0.2, 0.35, 0.6])
        F = X @ self.scene_motion(ts) @ np.linalg.inv(truth['front'])
        rear = self.scene_motion(ts) @ np.linalg.inv(truth['rear'])
        solved, board, _ = fit(initial, terms, F, rear)
        for lens in truth:
            self.assertLess(np.linalg.norm(solved[lens][:3, 3] - truth[lens][:3, 3]), 0.002)
            self.assertLess(Rotation.from_matrix(solved[lens][:3, :3] @ truth[lens][:3, :3].T).magnitude(), 0.006)
        np.testing.assert_allclose(X, board, atol=0.003)

    def test_visual_attitude_scale_recovers_metric_motion_and_rejects_a_gap(self):
        ti = np.arange(0, 15, 0.002)
        t = ti[::16]
        world = self.scene_motion(ti)
        rot = Rotation.from_matrix(world[:, :3, :3])
        gyr = (rot[:-1].inv() * rot[1:]).as_rotvec() / 0.002
        acc = -world[:, :3, 3] * np.square([1.1, 1.7, 2.3])
        imu = np.column_stack((ti, np.vstack((gyr, gyr[-1])), rot.inv().apply(acc - [0, 0, -9.81])))
        poses = self.scene_motion(t)
        poses[:, :3, 3] /= 2.4
        raw = VisualObservations(t, poses, np.arange(len(t)), 'visual_map')
        placement = dict(
            T_scene_metric_map=np.eye(4),
            evidence=dict(
                acc_bias_m_s2=[0, 0, 0], alignment=dict(shared=dict(chains=[dict(k=[0, len(t) - 1], good=True)]))
            ),
        )
        from umi.config.reconstruction import load_reconstruction

        fp = load_reconstruction().fusion
        mp = c_validation_parameters()
        args = t, imu, np.eye(4), np.zeros(3), fp, mp, placement
        self.assertAlmostEqual(estimate_scale(raw, *args), 2.4, delta=0.025)
        with self.assertRaisesRegex(ValueError, '缺口'):
            estimate_scale(
                replace(raw, indices=raw.indices[1:], imu_times_s=t[1:], T_reference_camera=poses[1:]), *args
            )

    def test_map_to_fusion_displacement_uses_only_common_optical_centers(self):
        times = np.arange(60, dtype=float) * 0.1
        positions = self.scene_motion(times)[:, :3, 3]
        indices = np.arange(0, len(times), 2)
        fused = positions.copy()
        fused[indices, 0] += 0.003
        fused[1::2] += 10
        fused[4, 0] = np.nan
        ref = dict(video_time_s=times[2:], p=positions[2:])
        score = compare_map_and_fusion(ref, times, indices, positions[indices], fused)
        self.assertEqual(score['common_frames'], len(indices) - 2)
        self.assertAlmostEqual(score['map_to_fused_center_rms_mm'], 3.0)
        self.assertAlmostEqual(score['map_to_fused_center_p95_mm'], 3.0)

    def test_c_visual_cache_is_invariant_to_extrinsics_and_sensitive_to_intrinsics(self):
        cfg = loader.load('calibration')
        traj_cfg = cfg.load_trajectory_validation(tag_size_m=0.024)
        options = c_validation_parameters()
        measured = dict(
            camera_type='kb4', resolution=[1920, 1920],
            fx=508.0, fy=508.0, cx=960.0, cy=960.0, k=[0.07, -0.01, 0.0, 0.0],
            p=[0.01, 0.01, 0.015], q_xyzw=[0.0, 0.0, 0.0, 1.0], cam_time_offset_ns=5000000,
        )
        shifted_ext = dict(measured, p=[0.02, -0.01, 0.02], q_xyzw=[0.0, 0.0, 0.1, 0.995])
        changed_fx = dict(measured, fx=512.0)

        id1 = visual_cache_identity('vid_sha', 'rear', measured, traj_cfg.values, options, mask_sha256=None)
        id2 = visual_cache_identity('vid_sha', 'rear', shifted_ext, traj_cfg.values, options, mask_sha256=None)
        id3 = visual_cache_identity('vid_sha', 'rear', changed_fx, traj_cfg.values, options, mask_sha256=None)
        self.assertEqual(id1, id2)
        self.assertNotEqual(id1, id3)

        times = np.arange(10, dtype=float) * 0.1
        imu = np.zeros((50, 7), dtype=float)
        poses = self.scene_motion(times)
        raw = VisualObservations(times + 0.005, poses, np.arange(10, dtype=np.int64), 'visual_map')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_visual_observations(root, id1, video_times_s=times, imu=imu, raw=raw)
            hit = load_visual_observations([root], id2)
            self.assertIsNotNone(hit)
            got_t, got_imu, got_raw = hit
            np.testing.assert_allclose(got_t, times)
            np.testing.assert_allclose(got_imu, imu)
            np.testing.assert_allclose(got_raw.T_reference_camera, poses)
            self.assertEqual(got_raw.reference_frame, 'visual_map')
            self.assertIsNone(load_visual_observations([root], id3))

    def test_fixed_offsets_do_not_bridge_detection_dropouts(self):
        t = np.r_[np.arange(15) * 0.1, np.arange(15) * 0.1 + 5.0]
        poses = self.scene_motion(t)
        data = dict(t=t, poses=poses, rear=poses)
        ids, rear, front = aligned_pairs(data, dict(front=1000000, rear=0))
        self.assertFalse(set(ids) & {0, 14, 15, 29})
        np.testing.assert_allclose(
            rear[:, :3, 3], poses[ids, :3, 3] + 0.01 * (poses[ids + 1, :3, 3] - poses[ids, :3, 3])
        )
        np.testing.assert_allclose(
            front[:, :3, 3], poses[ids, :3, 3] + 0.01 * (poses[ids - 1, :3, 3] - poses[ids, :3, 3])
        )
        # Sub-millisecond time offset difference (<= 0.5 ms) keeps all frames instead of dropping dropout neighbors.
        ids_subms, rear_subms, front_subms = aligned_pairs(data, dict(front=150000, rear=0))
        self.assertEqual(len(ids_subms), len(t))
        np.testing.assert_allclose(rear_subms, poses)
        np.testing.assert_allclose(front_subms, poses)

    def test_stationary_b_is_rejected(self):
        t = np.arange(100) * 0.1
        pose = np.tile(np.eye(4), (len(t), 1, 1))
        ti = np.arange(10000) * 0.001
        imu = dict(t_s=ti, acc=np.tile([0, 0, 9.81], (len(ti), 1)), gyr=np.zeros((len(ti), 3)))
        with self.assertRaisesRegex(ValueError, '退化'):
            InertialWindows(dict(t=t, poses=pose), imu, 0)

    def test_c_must_pass_both_absolute_limits_and_paired_comparison(self):
        checks = loader.load('calibration').values.checks
        good = dict(
            status='ok',
            ate_se3_rmse_mm=4.0,
            scale_board_over_trajectory=1.0,
            board_frames=1000,
            board_extent_m=1.0,
            chord_1s_rmse_mm=3.0,
        )
        report = dict(
            optical=dict(cross_pixel_rmse=dict(measured=dict(front=2.4, rear=2.1), candidate=dict(front=0.85, rear=0.90))),
            C={lens: dict(measured=good.copy(), candidate=good.copy()) for lens in ('front', 'rear')},
        )
        decide(report, checks)
        self.assertEqual(report['status'], 'passed')
        # Small random C jitter (within +1.5 mm / 1.15x tolerance) must not cause false rejection.
        report['C']['front']['candidate']['ate_se3_rmse_mm'] = 4.8
        report['C']['rear']['candidate']['chord_1s_rmse_mm'] = 3.8
        decide(report, checks)
        self.assertEqual(report['status'], 'passed')
        # Good monocular baseline (<= 1.5 px) allows <= 0.1 px jitter.
        report['optical']['cross_pixel_rmse'] = dict(measured=dict(front=1.1, rear=1.2), candidate=dict(front=1.18, rear=1.25))
        decide(report, checks)
        self.assertEqual(report['status'], 'passed')
        # Realistic X3 dual-AprilGrid floor (~4.2 px) passes when improved and 3D center error <= 2.5 mm.
        report['optical']['cross_pixel_rmse'] = dict(measured=dict(front=4.8, rear=4.5), candidate=dict(front=4.19, rear=4.33))
        report['optical']['cross_front_center_rmse_mm'] = dict(measured=1.42, candidate=1.17)
        decide(report, checks)
        self.assertEqual(report['status'], 'passed')
        # Coupled rig trade-off: pooled dual-lens pixels and 3D center (<= 1.5 mm) both improve while one lens has <= 0.1 px jitter.
        report['optical']['cross_pixel_rmse'] = dict(measured=dict(front=4.41, rear=4.52), candidate=dict(front=3.97, rear=4.55))
        report['optical']['cross_front_center_rmse_mm'] = dict(measured=1.33, candidate=1.17)
        decide(report, checks)
        self.assertEqual(report['status'], 'passed')
        # Exceeding 0.1 px jitter on a lens still rejects even when pooled pixels improve.
        report['optical']['cross_pixel_rmse'] = dict(measured=dict(front=4.41, rear=4.52), candidate=dict(front=3.80, rear=4.70))
        decide(report, checks)
        self.assertEqual(report['status'], 'rejected')
        # Real regression, excessive pixel/center error, and C absolute limit violation must reject.
        report['optical']['cross_pixel_rmse'] = dict(measured=dict(front=5.8, rear=4.5), candidate=dict(front=5.2, rear=0.9))
        report['optical']['cross_front_center_rmse_mm'] = dict(measured=3.1, candidate=2.8)
        report['C']['rear']['candidate']['chord_1s_rmse_mm'] += 2.0
        report['C']['front']['candidate']['scale_board_over_trajectory'] = 2.0
        decide(report, checks)
        self.assertEqual(report['status'], 'rejected')
        self.assertEqual(len(report['failures']), 4)

        # Out-of-range spatial cross-lens (e.g. axial 20.1 mm) must reject even if lateral improved.
        bad_spatial_report = dict(
            optical=dict(
                cross_pixel_rmse=dict(measured=dict(front=3.96, rear=3.80), candidate=dict(front=3.00, rear=3.78)),
                cross_front_center_rmse_mm=dict(measured=1.97, candidate=1.55),
            ),
            cross_lens=dict(
                before=dict(
                    checks=[
                        dict(id='cross_lens.axial_baseline', result='WARN', value=23.76, limit='25.5–33.5'),
                        dict(id='cross_lens.lateral_offset', result='OK', value=3.61, limit='<= 4.5'),
                    ],
                    metrics=dict(axial_baseline_mm=23.76, lateral_offset_mm=3.61, optical_tilt_deg=0.76),
                ),
                after=dict(
                    checks=[
                        dict(id='cross_lens.axial_baseline', result='WARN', value=20.1, limit='25.5–33.5'),
                        dict(id='cross_lens.lateral_offset', result='OK', value=0.58, limit='<= 4.5'),
                    ],
                    metrics=dict(axial_baseline_mm=20.1, lateral_offset_mm=0.58, optical_tilt_deg=0.91),
                ),
            ),
            C={lens: dict(measured=good.copy(), candidate=good.copy()) for lens in ('front', 'rear')},
        )
        decide(bad_spatial_report, checks)
        self.assertEqual( bad_spatial_report['status'] if False else bad_spatial_report['status'], 'rejected')
        self.assertTrue(any('轴向基线' in reason for reason in bad_spatial_report['failures']))

        # X3 hardware optical tilt WARN (~1.34 deg <= 1.8 deg, mild delta from 0.82 deg) passes when baseline is OK,
        # while excessive tilt (> 1.8 deg) or large angular regression (> 0.75 deg) is rejected.
        hw_tilt_report = dict(
            optical=dict(
                cross_pixel_rmse=dict(measured=dict(front=3.87, rear=5.34), candidate=dict(front=3.50, rear=3.69)),
                cross_front_center_rmse_mm=dict(measured=1.10, candidate=1.06),
            ),
            cross_lens=dict(
                before=dict(
                    checks=[
                        dict(id='cross_lens.axial_baseline', result='OK', value=28.4, limit='25.5–33.5'),
                        dict(id='cross_lens.optical_tilt', result='OK', value=0.82, limit='<= 1'),
                    ],
                    metrics=dict(axial_baseline_mm=28.4, lateral_offset_mm=1.2, optical_tilt_deg=0.82),
                ),
                after=dict(
                    checks=[
                        dict(id='cross_lens.axial_baseline', result='OK', value=28.9, limit='25.5–33.5'),
                        dict(id='cross_lens.optical_tilt', result='WARN', value=1.34, limit='<= 1'),
                    ],
                    metrics=dict(axial_baseline_mm=28.9, lateral_offset_mm=1.1, optical_tilt_deg=1.34),
                ),
            ),
            C={lens: dict(measured=good.copy(), candidate=good.copy()) for lens in ('front', 'rear')},
        )
        decide(hw_tilt_report, checks)
        self.assertEqual(hw_tilt_report['status'], 'passed')

        hw_tilt_report['cross_lens']['after']['checks'][1]['value'] = 1.95
        hw_tilt_report['cross_lens']['after']['metrics']['optical_tilt_deg'] = 1.95
        decide(hw_tilt_report, checks)
        self.assertEqual(hw_tilt_report['status'], 'rejected')
        self.assertIn('0.82°→1.95°', joint.format_failure_summary(hw_tilt_report))

        # Bare 190-deg fisheye paraxial entrance-pupil baseline (~22.97 mm vs 26.5 mm factory MEI) passes
        # when 3-fold 3D center RMSE <= 1.5 mm, and rejects if 3D center RMSE > 1.5 mm (noisy/unconverged clip).
        guard_report = dict(
            optical=dict(
                cross_pixel_rmse=dict(measured=dict(front=4.09, rear=4.63), candidate=dict(front=3.24, rear=3.51)),
                cross_front_center_rmse_mm=dict(measured=1.01, candidate=0.96),
            ),
            cross_lens=dict(
                before=dict(
                    checks=[dict(id='cross_lens.axial_baseline', result='OK', value=26.05, limit='25.5–33.5')],
                    metrics=dict(axial_baseline_mm=26.05, lateral_offset_mm=1.9, optical_tilt_deg=0.76),
                ),
                after=dict(
                    checks=[
                        dict(id='cross_lens.axial_baseline', result='WARN', value=22.97, limit='25.5–33.5'),
                        dict(id='cross_lens.optical_tilt', result='WARN', value=1.26, limit='<= 1'),
                    ],
                    metrics=dict(axial_baseline_mm=22.97, lateral_offset_mm=0.81, optical_tilt_deg=1.26),
                ),
            ),
            C={lens: dict(measured=good.copy(), candidate=good.copy()) for lens in ('front', 'rear')},
        )
        decide(guard_report, checks)
        self.assertEqual(guard_report['status'], 'passed')

        guard_report['optical']['cross_front_center_rmse_mm'] = dict(measured=1.90, candidate=1.65)
        decide(guard_report, checks)
        self.assertEqual(guard_report['status'], 'rejected')

        # Paraxial baseline down to 20.0 mm passes when 3D center RMSE <= 1.5 mm, but < 20.0 mm still rejects.
        guard_report['optical']['cross_front_center_rmse_mm'] = dict(measured=1.16, candidate=1.01)
        guard_report['cross_lens']['after']['checks'][0]['value'] = 21.3
        guard_report['cross_lens']['after']['metrics']['axial_baseline_mm'] = 21.3
        decide(guard_report, checks)
        self.assertEqual(guard_report['status'], 'passed')

        guard_report['cross_lens']['after']['checks'][0]['value'] = 19.5
        guard_report['cross_lens']['after']['metrics']['axial_baseline_mm'] = 19.5
        decide(guard_report, checks)
        self.assertEqual(guard_report['status'], 'rejected')

        # 3D center regression beyond jitter tolerance must reject even if <= 2.5 mm.
        bad_center_report = dict(
            optical=dict(
                cross_pixel_rmse=dict(measured=dict(front=4.5, rear=4.4), candidate=dict(front=4.0, rear=4.1)),
                cross_front_center_rmse_mm=dict(measured=1.10, candidate=1.50),
            ),
            C={lens: dict(measured=good.copy(), candidate=good.copy()) for lens in ('front', 'rear')},
        )
        decide(bad_center_report, checks)
        self.assertEqual(bad_center_report['status'], 'rejected')
        self.assertTrue(any('相机中心误差退化' in reason for reason in bad_center_report['failures']))

        # Physically impossible paired-batch monocular cross-lens metrics must FAIL directly.
        front_p = dict(p=[0.0, 0.0, 0.0], q_xyzw=[0.0, 0.0, 0.0, 1.0], cam_time_offset_ns=5_000_000)
        q_rear = Rotation.from_matrix(np.diag([-1.0, 1.0, -1.0])).as_quat().tolist()
        rear_impossible = dict(p=[0.0, 0.0, -0.018], q_xyzw=q_rear, cam_time_offset_ns=5_100_000)
        rows_imp, _ = acceptance.assess_cross_lens(
            'front',
            front_p,
            dict(lens='rear', version='v', origin='batch', intrinsics_source='measured', parameters=rear_impossible),
            checks,
        )
        self.assertFalse(acceptance.decision(rows_imp).installable)

    def test_synthetic_dual_aprilgrid_fit_recovers_baseline_and_tilt_with_noise_and_outliers(self):
        rng = np.random.default_rng(42)
        t = np.arange(0.0, 12.0, 0.002)
        ts = np.arange(0.2, 11.8, 0.1)
        W = self.scene_motion(t)
        rot = Rotation.from_matrix(W[:, :3, :3])
        omega = (rot[:-1].inv() * rot[1:]).as_rotvec() / 0.002
        acc = -W[:, :3, 3] * np.square([1.1, 1.7, 2.3])
        imu = dict(
            t_s=t,
            gyr=np.vstack([omega, omega[-1]]) + rng.normal(0.0, 0.002, (len(t), 3)),
            acc=rot.inv().apply(acc - [0.0, 0.0, -9.81]) + rng.normal(0.0, 0.01, (len(t), 3)),
        )
        # True back-to-back X3 rig: axial baseline 30.0 mm, optical tilt 0.2 deg.
        R_imu_front = np.eye(3)
        R_front_rear = np.diag([-1.0, 1.0, -1.0]) @ Rotation.from_euler('x', np.deg2rad(0.2)).as_matrix()
        T_imu_front = transform(R_imu_front, [0.002, 0.001, 0.015])
        T_front_rear_true = transform(R_front_rear, [0.0005, -0.0004, -0.030])
        T_imu_rear = T_imu_front @ T_front_rear_true
        truth = dict(front=np.linalg.inv(T_imu_front), rear=np.linalg.inv(T_imu_rear))

        # Inject +5.0 mm translation and 1.2 deg rotation error into initial monocular extrinsics.
        perturb_f = transform(Rotation.from_rotvec(np.deg2rad([0.6, -0.5, 0.4])).as_matrix(), [0.0015, -0.001, 0.003])
        perturb_r = transform(Rotation.from_rotvec(np.deg2rad([-0.5, 0.4, -0.3])).as_matrix(), [-0.001, 0.0012, -0.0025])
        initial = dict(front=perturb_f @ truth['front'], rear=perturb_r @ truth['rear'])

        terms = {}
        for lens, offset in (('front', 0.006), ('rear', 0.0062)):
            poses_b = self.scene_motion(ts + offset) @ np.linalg.inv(truth[lens])
            terms[lens] = InertialWindows(dict(t=ts, poses=poses_b), imu, round(offset * 1e9))

        X_boards = transform(Rotation.from_euler('xyz', [0.15, -0.25, 0.35]).as_matrix(), [0.05, -0.04, 0.65])
        F = X_boards @ self.scene_motion(ts) @ np.linalg.inv(truth['front'])
        R_poses = self.scene_motion(ts) @ np.linalg.inv(truth['rear'])
        # Add realistic PnP noise + 2 gross outlier frames to verify soft_l1 robustness.
        for arr in (F, R_poses):
            arr[:, :3, 3] += rng.normal(0.0, 0.00025, (len(ts), 3))
        F[10, :3, 3] += [0.025, -0.015, 0.020]
        R_poses[45, :3, 3] += [-0.020, 0.022, -0.018]

        solved, _, diag = fit(initial, terms, F, R_poses)
        T_fr_solved = solved['front'] @ np.linalg.inv(solved['rear'])
        axial_mm = abs(T_fr_solved[2, 3]) * 1000.0
        tilt_deg = float(np.degrees(np.arccos(np.clip(-T_fr_solved[2, 2], -1.0, 1.0))))
        self.assertLess(abs(axial_mm - 30.0), 0.5)
        self.assertLess(abs(tilt_deg - 0.2), 0.1)
        self.assertLess(diag['closure_rms_mm_after'], diag['closure_rms_mm_before'])

    def test_candidate_writes_inverse_extrinsic_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'calibration.json'
            original = dict(value0=dict(T_imu_cam=[{}], cam_time_offset_ns=6431000, intrinsics=['unchanged']))
            path.write_text(json.dumps(original))
            ext = transform(Rotation.from_euler('z', 0.5).as_matrix(), [0.01, -0.02, 0.03])
            result = _candidate_document(path, ext)['value0']
            self.assertEqual(result['intrinsics'], original['value0']['intrinsics'])
            self.assertEqual(result['cam_time_offset_ns'], 6431000)
            mount = result['T_imu_cam'][0]
            np.testing.assert_allclose([mount[k] for k in ('px', 'py', 'pz')], np.linalg.inv(ext)[:3, 3])
            self.assertEqual(json.loads(path.read_text()), original)


class DualDiscoveryAndObservationTests(unittest.TestCase):
    def test_discover_dual_recording_handles_absent_empty_single_and_multiple(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            self.assertIsNone(inputs.discover_dual_recording(session))
            dual_dir = session / 'dual'
            dual_dir.mkdir()
            self.assertIsNone(inputs.discover_dual_recording(session))
            first = dual_dir / 'VID_001.insv'
            first.write_bytes(b'fake1')
            self.assertEqual(inputs.discover_dual_recording(session), first)
            (dual_dir / 'VID_002.insv').write_bytes(b'fake2')
            with self.assertRaisesRegex(ValueError, '只能放 1 个'):
                inputs.discover_dual_recording(session)

    def test_refine_kb4_pose_recovers_pose_with_outlier_and_rejects_bad_rms(self):
        model = Kb4Model(580.0, 580.0, 960.0, 960.0, 0.01, -0.005, 0.0, 0.0)
        grid = dict(tagCols=6, tagRows=6, tagSpacing=0.3, tagSize=0.024)
        pts = grid_points_3d(grid)
        xyz = np.concatenate([pts[i] for i in range(16)], axis=0)
        T_cb_true = transform(Rotation.from_euler('xyz', [0.1, -0.15, 0.05]).as_matrix(), [-0.08, -0.08, 0.35])
        uv = model.project((T_cb_true[:3, :3] @ xyz.T + T_cb_true[:3, 3:4]).T)
        uv_noisy = uv.copy()
        uv_noisy[0] += [12.0, -9.0]  # single gross outlier corner
        seed = transform(Rotation.from_rotvec([0.03, -0.02, 0.01]).as_matrix(), [0.005, -0.004, 0.006]) @ T_cb_true
        T_bc = _refine_kb4_pose(seed, xyz, uv_noisy, model, max_rms_px=2.5)
        self.assertIsNotNone(T_bc)
        T_bc_true = np.linalg.inv(T_cb_true)
        self.assertLess(np.linalg.norm(T_bc[:3, 3] - T_bc_true[:3, 3]), 0.0015)
        self.assertLess(np.degrees(Rotation.from_matrix(T_bc[:3, :3] @ T_bc_true[:3, :3].T).magnitude()), 0.25)
        # Non-rigidly corrupted corners -> cannot be explained by any rigid pose -> rejected.
        rng = np.random.default_rng(7)
        uv_bad = uv + rng.normal(0.0, 6.0, uv.shape)
        self.assertIsNone(_refine_kb4_pose(seed, xyz, uv_bad, model, max_rms_px=2.5))

    def test_observe_dual_aprilgrid_extracts_both_halves_supports_rear_grid_and_caches(self):
        kb_front = dict(fx=580.0, fy=580.0, cx=960.0, cy=960.0, k1=0.01, k2=-0.005, k3=0.0, k4=0.0)
        kb_rear = dict(fx=575.0, fy=575.0, cx=955.0, cy=965.0, k1=0.008, k2=-0.004, k3=0.0, k4=0.0)
        model_f = Kb4Model(*kb_front.values())
        model_r = Kb4Model(*kb_rear.values())
        grid_f = dict(tagCols=6, tagRows=6, tagSpacing=0.3, tagSize=0.024)
        grid_r = dict(tagCols=6, tagRows=6, tagSpacing=0.3, tagSize=0.036)
        pts_f = grid_points_3d(grid_f)
        pts_r = grid_points_3d(grid_r)
        T_cb_f = transform(Rotation.from_euler('xyz', [0.05, -0.08, 0.02]).as_matrix(), [-0.07, -0.07, 0.35])
        T_cb_r = transform(Rotation.from_euler('xyz', [-0.06, 0.09, -0.03]).as_matrix(), [-0.11, -0.11, 0.48])
        dets_f = {i: model_f.project((T_cb_f[:3, :3] @ pts_f[i].T + T_cb_f[:3, 3:4]).T) for i in range(16)}
        dets_r = {i: model_r.project((T_cb_r[:3, :3] @ pts_r[i].T + T_cb_r[:3, 3:4]).T) for i in range(16)}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibs = {}
            for lens, kb in (('front', kb_front), ('rear', kb_rear)):
                p = root / f'{lens}.json'
                write_json(p, dict(value0=dict(intrinsics=[dict(camera_type='kb4', intrinsics=kb)])))
                calibs[lens] = p
            video = root / 'dual.insv'
            video.write_bytes(b'dummy')
            cache = root / 'cache'
            board = loader.load('calibration').values.board

            class _FakeFrame:
                def __init__(self, idx: int):
                    self.pts = idx * 12
                    self.time_base = 1.0 / 60.0
                    self.height = 1920
                    self.width = 3840
                    self.format = SimpleNamespace(name='yuv420p')
                    buf = np.zeros((1920, 3840), dtype=np.uint8)
                    buf[:, :1920] = 10  # marker for rear half
                    buf[:, 1920:] = 20  # marker for front half
                    self.planes = [memoryview(buf.tobytes())]

            class _FakeContainer:
                def __init__(self, count: int):
                    self.streams = SimpleNamespace(video=[SimpleNamespace(width=3840, height=1920, average_rate=60.0)])
                    self._count = count

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def decode(self, stream):
                    del stream
                    for i in range(self._count):
                        yield _FakeFrame(i)

            open_calls = []

            def fake_open(path):
                open_calls.append(path)
                return _FakeContainer(15 * 12)

            def fake_detect_up(gray, det, up=None):
                del det, up
                return dets_f if int(gray[0, 0]) == 20 else dets_r

            with patch('umi.calibration.pipeline.joint_observations.av.open', side_effect=fake_open), \
                 patch('umi.calibration.pipeline.joint_observations.configure_decoder'), \
                 patch('umi.calibration.pipeline.joint_observations.detect_up', side_effect=fake_detect_up):
                data1 = observe(
                    video, 'sig1', 'dual', calibs, grid_f, None, board, cache, 2,
                    dual_target='aprilgrid', rear_grid=grid_r,
                )
                self.assertEqual(len(open_calls), 1)
                self.assertEqual(len(data1['t']), 15)
                np.testing.assert_allclose(data1['poses'][0], np.linalg.inv(T_cb_f), atol=1e-3)
                np.testing.assert_allclose(data1['rear'][0], np.linalg.inv(T_cb_r), atol=1e-3)
                # Second identical call hits cache without decoding video again.
                data2 = observe(
                    video, 'sig1', 'dual', calibs, grid_f, None, board, cache, 2,
                    dual_target='aprilgrid', rear_grid=grid_r,
                )
                self.assertEqual(len(open_calls), 1)
                np.testing.assert_allclose(data2['rear'], data1['rear'])
                # Different rear_grid creates an isolated cache entry.
                observe(
                    video, 'sig1', 'dual', calibs, grid_f, None, board, cache, 2,
                    dual_target='aprilgrid', rear_grid=grid_f,
                )
                self.assertEqual(len(open_calls), 2)
                # Updating KB4 intrinsics reuses cached 2D detections without re-decoding video!
                kb_front_updated = dict(kb_front, fx=508.0, fy=508.0)
                write_json(calibs['front'], dict(value0=dict(intrinsics=[dict(camera_type='kb4', intrinsics=kb_front_updated)])))
                data_recalib = observe(
                    video, 'sig1', 'dual', calibs, grid_f, None, board, cache, 2,
                    dual_target='aprilgrid', rear_grid=grid_r,
                )
                self.assertEqual(len(open_calls), 2)
                self.assertFalse(np.allclose(data_recalib['poses'][0, :3, 3], data1['poses'][0, :3, 3]))


def _make_basalt_doc(p, q_xyzw, toff_ns=6000000):
    return dict(
        value0=dict(
            T_imu_cam=[dict(px=p[0], py=p[1], pz=p[2], qx=q_xyzw[0], qy=q_xyzw[1], qz=q_xyzw[2], qw=q_xyzw[3])],
            intrinsics=[dict(camera_type='kb4', intrinsics=dict(fx=580.0, fy=580.0, cx=960.0, cy=960.0, k1=0.01, k2=-0.005, k3=0.0, k4=0.0))],
            resolution=[[1920, 1920]],
            cam_time_offset_ns=int(toff_ns),
        )
    )


def _create_monocular_session(
    root: Path,
    serial: str = 'CAM_JOINT_01',
    *,
    front_p=(0.002, 0.001, 0.018),
    rear_p=(0.002, 0.001, -0.018),
    front_toff_ns: int = 6000000,
    rear_toff_ns: int = 6100000,
    with_base_tag: bool = False,
) -> Path:
    session = root / serial / '20261203'
    cfg = loader.load('calibration')
    grid = inputs.load_board(cfg.values.board.tag_size_mm)
    traj_cfg = cfg.load_trajectory_validation(tag_size_m=grid['tagSize'])
    comp = workflow.parameter_record(cfg, traj_cfg)
    comp['intrinsics_source'] = 'measured'
    q_front = [0.0, 0.0, 0.0, 1.0]
    q_rear = Rotation.from_matrix(np.diag([-1.0, 1.0, -1.0])).as_quat().tolist()

    for lens, p, q, toff in (('front', front_p, q_front, front_toff_ns), ('rear', rear_p, q_rear, rear_toff_ns)):
        lens_dir = session / lens
        recs = {}
        for stage in ('A', 'B', 'C', 'D'):
            sdir = lens_dir / stage
            sdir.mkdir(parents=True, exist_ok=True)
            v = sdir / f'{lens}_{stage}.insv'
            v.write_bytes(f'{serial}-{lens}-{stage}'.encode())
            recs[stage] = dict(path=str(v.resolve()), sha256=file_hash(v))
        out = lens_dir / 'calibration_result'
        out.mkdir(parents=True, exist_ok=True)
        cal = out / 'calibration.json'
        write_json(cal, _make_basalt_doc(p, q, toff))
        parsed = calibration_assets.read_basalt(cal)
        calibration_assets.make_result(
            cal,
            out,
            provenance=dict(
                created_by='umi-calib',
                camera_serial=serial,
                lens=lens,
                board=grid,
                recordings=recs,
                intrinsics_source='measured',
                b_intrinsics_sha256=calibration_assets.optical_hash(parsed),
                extrinsics_source='measured_with_selected_intrinsics',
            ),
        )
        comp_lens = dict(comp, backend=dict(kind=lens))
        intr_data = dict(
            calibration_snapshot=cal.read_text(encoding='utf-8'),
            solver=dict(corners_per_frame=100.0, mean_reprojection_px=0.55, rms_reprojection_px=0.65),
            coverage=dict(
                reach_radius_percentile=0.84,
                coverage_percentile=99.0,
                coverage_reach_threshold=0.75,
                frames_reaching_by_direction=dict(right=10, left=10, down=10, up=10),
                board_pose_fraction=0.95,
                board_distance_m=[0.2, 0.4],
            ),
        )
        b_prep_data = dict(imu=dict(gyro_norm_p95_rad_s=1.4, accel_norm_std_m_s2=0.8))
        b_data = dict(solver=dict(corners_per_frame=90.0, mean_reprojection_px=0.72, rms_reprojection_px=0.85, selection=dict(max_board_gap_s=0.1)))
        d_data = dict(status='REPORT_ONLY', max_residual=0.09, directions=6, windows=12)
        c_data = dict(
            status='ok',
            ate_se3_rmse_mm=4.2,
            ate_se3_p95_mm=6.1,
            ate_sim3_rmse_mm=3.8,
            scale_board_over_trajectory=1.005,
            board_frames=180,
            board_extent_m=0.45,
            n=180,
            frames=600,
            map_position_fraction=0.98,
        )
        measurements = {}
        steps = {}
        for step_key, data in (
            (str(Step.INTRINSICS), intr_data),
            (str(Step.PREPARE_CAMERA_IMU), b_prep_data),
            (str(Step.CAMERA_IMU), b_data),
            (str(Step.GRAVITY), d_data),
            (str(Step.TRAJECTORY), c_data),
        ):
            ih = canonical_hash(dict(step=step_key, lens=lens))
            measurements[step_key] = dict(input_hash=ih, data=data, sha256=canonical_hash(data))
            steps[step_key] = dict(input_hash=ih, artifacts={})

        bt_input = None
        if lens == 'front' and with_base_tag:
            bt_data = dict(
                status='PASS',
                tag_id=42,
                tag_size_mm=22.0,
                inlier_frames=40,
                viewpoint_span_deg=35.0,
                reprojection_rms_px=0.6,
                reprojection_p95_px=1.1,
                translation_median_dev_mm=0.8,
                rotation_median_dev_deg=0.4,
            )
            ih = canonical_hash(dict(step=str(Step.BASE_TAG), lens=lens))
            measurements[str(Step.BASE_TAG)] = dict(input_hash=ih, data=bt_data, sha256=canonical_hash(bt_data))
            steps[str(Step.BASE_TAG)] = dict(input_hash=ih, artifacts={})
            bt_input = dict(tag_id=42, base_tag_size_mm=22.0)
            write_json(
                out / 'base_tag_extrinsic.json',
                dict(
                    kind='umi_base_tag_camera_extrinsic',
                    schema_version=1,
                    units='metres',
                    camera_serial=serial,
                    lens='front',
                    tag_id=42,
                    tag_size_mm=22.0,
                    T_camera_base_tag=dict(R_rows=np.eye(3).tolist(), t_m=[0.0, 0.05, 0.02]),
                    provenance=dict(reprojection_rms_px=0.6, inlier_frames=40),
                ),
            )
            write_json(out / 'base_tag_report.json', bt_data)

        doc = dict(
            operation='calibrate',
            output=str(out.resolve()),
            subject=dict(
                serial=serial,
                lens=lens,
                parameter_file='calibration.json',
                parameter_sha256=file_hash(cal),
                intrinsics_source='measured',
            ),
            inputs=dict(grid=grid, recordings=recs, base_tag=bt_input),
            computation=comp_lens,
            measurements=measurements,
            execution=dict(status='complete', steps=steps, timings={}, details={}),
            diagnostics={},
        )
        result_io.write(out, doc)
    workflow.evaluate_pair(session / 'front/calibration_result', session / 'rear/calibration_result', emit_summary=False)
    return session


class JointSessionWorkflowAndInstallTests(unittest.TestCase):
    def test_refine_session_isolation_reuse_cache_preservation_base_tag_and_install_staleness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = _create_monocular_session(root, serial='CAM_ISO_01', with_base_tag=True)
            front_mono_cal = session / 'front/calibration_result/calibration.json'
            rear_mono_cal = session / 'rear/calibration_result/calibration.json'
            front_mono_sha = file_hash(front_mono_cal)
            rear_mono_sha = file_hash(rear_mono_cal)

            dual_dir = session / 'dual'
            dual_dir.mkdir()
            dual_video = dual_dir / 'VID_dual_v1.insv'
            dual_video.write_bytes(b'dual-video-v1')

            T_imu_front_ref = transform(np.eye(3), [0.001, 0.0, 0.015])
            T_imu_rear_ref = transform(np.diag([-1.0, 1.0, -1.0]), [0.001, 0.0, -0.015])
            refined_cams = dict(front=np.linalg.inv(T_imu_front_ref), rear=np.linalg.inv(T_imu_rear_ref))
            fake_optical = dict(
                folds=[],
                fit=dict(closure_rms_mm_before=6.0, closure_rms_mm_after=0.6),
                cross_pixel_rmse=dict(measured=dict(front=2.8, rear=3.1), candidate=dict(front=0.72, rear=0.78)),
                cross_front_center_rmse_mm=dict(measured=5.5, candidate=0.6),
                n_pairs=30,
            )
            fake_c = dict(
                measured=dict(status='ok', ate_se3_rmse_mm=4.2, scale_board_over_trajectory=1.005, board_frames=180, board_extent_m=0.45, chord_1s_rmse_mm=2.4, frames=600, map_position_fraction=0.98),
                candidate=dict(status='ok', ate_se3_rmse_mm=4.1, scale_board_over_trajectory=1.002, board_frames=180, board_extent_m=0.45, chord_1s_rmse_mm=2.2, frames=600, map_position_fraction=0.99),
            )

            def fake_inspect(path):
                return dict(serial='CAM_ISO_01', sha256=file_hash(Path(path)))

            def fake_observe(video, signature, lens, calibrations, grid, layout, board, cache, workers, **kwargs):
                del video, calibrations, grid, layout, board, workers, kwargs
                cache.mkdir(parents=True, exist_ok=True)
                (cache / f'{lens}_{signature[:8]}.npz').write_bytes(b'cached')
                return dict(t=np.arange(12, dtype=float) * 0.1, poses=np.tile(np.eye(4), (12, 1, 1)))

            with patch.object(joint, 'inspect', side_effect=fake_inspect), \
                 patch.object(joint, 'observe', side_effect=fake_observe), \
                 patch.object(joint, 'read_imu_and_meta', return_value={}), \
                 patch.object(joint, 'InertialWindows', return_value=SimpleNamespace()), \
                 patch.object(joint, 'motion_noise_report', return_value={}), \
                 patch.object(joint, '_optical_checks', return_value=(refined_cams, np.eye(4), fake_optical)), \
                 patch.object(joint, 'compare_c', return_value=fake_c):
                res1 = joint.refine_session(session, dual_video, parallel=False)
                self.assertEqual(res1['status'], 'passed')
                self.assertFalse(res1['reused'])
                # Monocular calibration.json files remain 100% untouched!
                self.assertEqual(file_hash(front_mono_cal), front_mono_sha)
                self.assertEqual(file_hash(rear_mono_cal), rear_mono_sha)
                # Standard refined outputs exist, including copied base_tag_extrinsic.json and rear_calibration.json.
                self.assertTrue((res1['front_output'] / 'base_tag_extrinsic.json').is_file())
                self.assertTrue((res1['rear_output'] / 'rear_calibration.json').is_file())
                front_manifest = json.loads((res1['front_output'] / 'manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(front_manifest['provenance']['extrinsics_source'], 'dual_aprilgrid_joint')

                # Second call with identical inputs reuses immediately.
                res2 = joint.refine_session(session, dual_video, parallel=False)
                self.assertTrue(res2['reused'])

                # Replace dual video -> recomputes while preserving observations/ cache!
                obs_sentinel = session / 'dual/calibration_result/observations/front_keep.npz'
                obs_sentinel.write_bytes(b'keep-me')
                dual_video.write_bytes(b'dual-video-v2')
                res3 = joint.refine_session(session, dual_video, parallel=False)
                self.assertEqual(res3['status'], 'passed')
                self.assertFalse(res3['reused'])
                self.assertTrue(obs_sentinel.is_file())

            # Install into isolated registry and verify devices inventory shows "双板精修" and summary metrics!
            reg_root = root / '.registry'
            reg_root.mkdir(parents=True)
            write_json(reg_root / 'index.json', dict(kind='umi_device_registry', version=3, devices={}))
            with patch.object(registry, 'ROOT', reg_root), \
                 patch.object(registry, 'CAMERAS', reg_root / 'cameras'), \
                 patch.object(registry, 'INDEX', reg_root / 'index.json'):
                code = devices.install(session)
                self.assertEqual(code, 0)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    inv_code = devices.list_devices()
                self.assertEqual(inv_code, 0)
                text = buf.getvalue()
                self.assertIn('双板精修', text)
                self.assertIn('A=0.55px', text)
                self.assertIn('B=0.72px', text)
                self.assertIn('C=4.10mm', text)
                self.assertIn('toff=6.00ms', text)

                # Mutate monocular front -> dual refinement becomes stale -> install(session) must fail, NOT fall back!
                front_doc = json.loads(front_mono_cal.read_text(encoding='utf-8'))
                front_doc['value0']['T_imu_cam'][0]['pz'] = 0.019
                write_json(front_mono_cal, front_doc)
                stale_code = devices.install(session)
                self.assertNotEqual(stale_code, 0)

    def test_refine_session_precheck_rejects_large_time_offset_diff_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = _create_monocular_session(root, serial='CAM_TOFF', front_toff_ns=6000000, rear_toff_ns=12000000)
            dual_dir = session / 'dual'
            dual_dir.mkdir()
            dual_video = dual_dir / 'VID_dual.insv'
            dual_video.write_bytes(b'dual-video')

            with patch.object(joint, 'inspect', side_effect=lambda p: dict(serial='CAM_TOFF', sha256=file_hash(Path(p)))), \
                 patch.object(joint, 'observe') as observe_mock:
                res = joint.refine_session(session, dual_video, parallel=False)
            self.assertEqual(res['status'], 'rejected')
            observe_mock.assert_not_called()
            self.assertIn('时间差之差过大', res['report']['failures'][0])

    def test_batch_run_blocks_install_on_dual_failure_and_skips_dual_for_factory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = _create_monocular_session(root, serial='CAM_BATCH')
            dual_dir = session / 'dual'
            dual_dir.mkdir()
            (dual_dir / 'VID_dual.insv').write_bytes(b'dual-video')

            # 1. Dual failure blocks --install.
            with patch.object(calib_cli.workflow, 'run', return_value=0), \
                 patch.object(joint, 'refine_session', return_value=dict(status='rejected', report=dict(failures=['双板退化']))), \
                 patch.object(calib_cli.devices, 'install') as install_mock:
                code = calib_cli.main(['run', str(session), '--install'], parallel=False)
            self.assertEqual(code, 1)
            install_mock.assert_not_called()

            # 2. --intrinsics factory skips dual/ cleanly without invoking joint.refine_session.
            with patch.object(calib_cli.workflow, 'run', return_value=0), \
                 patch.object(joint, 'refine_session') as refine_mock, \
                 patch.object(calib_cli.workflow, 'evaluate_pair', return_value=0):
                code_factory = calib_cli.main(['run', str(session), '--intrinsics', 'factory'], parallel=False)
            self.assertEqual(code_factory, 0)
            refine_mock.assert_not_called()

    def test_e_segment_polish_blur_filter_se3_interp_grazing_gate_and_joint_refresh(self):
        from umi.calibration import base_tag as bt
        from umi.calibration.models import Step

        # 1. Observer IMU blur filter removes fast handheld jerk frames (> 28 deg/s) when calm frames >= 15.
        raw_obs = [(float(i) * 0.1, np.eye(4), np.zeros((4, 2))) for i in range(22)]
        imu_t = np.linspace(0.0, 2.5, 251)
        imu_gyr = np.full(len(imu_t), 12.0)
        # Spike gyro to 48 deg/s around frames 3, 7, 11 (t = 0.3, 0.7, 1.1 s):
        for spike_t in (0.3, 0.7, 1.1):
            imu_gyr[np.abs(imu_t - spike_t) <= 0.045] = 48.0
        kept_obs, n_filtered = bt._filter_observer_blur_frames(raw_obs, (imu_t, imu_gyr, 32.0))
        self.assertEqual(n_filtered, 3)
        self.assertEqual(len(kept_obs), 19)

        # 2. Dynamic-mode SE(3) interpolation eliminates +-50ms 10Hz staircase error.
        p0 = transform(np.eye(3), [0.0, 0.0, 0.30])
        p1 = transform(Rotation.from_euler('z', 4.0, degrees=True).as_matrix(), [0.020, 0.0, 0.30])
        p_mid = bt._interpolate_target_pose_at(np.array([1.0, 1.1]), [p0, p1], 1.05)
        self.assertIsNotNone(p_mid)
        np.testing.assert_allclose(p_mid[:3, 3], [0.010, 0.0, 0.30], atol=1e-6)

        # 3. Offline grazing gate (75 deg) filters 82 deg extreme foreshortening & radial weights favor optical center.
        kb4 = Kb4Model(540.0, 540.0, 920.0, 970.0, 0.02, -0.005, 0.0, 0.0)
        w_center_edge = bt._observer_corner_weights(
            np.array([[920.0, 970.0], [1740.0, 970.0]], dtype=float), kb4
        )
        self.assertAlmostEqual(float(w_center_edge[0]), 1.0, places=6)
        self.assertLess(float(w_center_edge[1]), 0.5)

        local = bt.base_tag_corners_m(0.022)
        T_steep = transform(
            np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler('y', 82.0, degrees=True).as_matrix(),
            [0.0, 0.0, 0.22],
        )
        uv_steep = kb4.project(local @ T_steep[:3, :3].T + T_steep[:3, 3])
        steep_obs = [bt.BaseTagFrameObservation(float(i) * 0.1, np.eye(4), np.eye(4), uv_steep) for i in range(20)]
        with self.assertRaisesRegex(ValueError, '无法求得有效|内点帧数不足'):
            bt.solve_base_tag_extrinsic(steep_obs, kb4, 0.022)

        # 4. Precheck warns when handheld observer sweeps too rapidly (P95 > 35 deg/s).
        obs_frames = [(float(i), np.zeros((32, 32), np.uint8)) for i in range(6)]
        grid_dets = [(float(i), {k: np.zeros((4, 2)) for k in range(16)}, 10.0, False) for i in range(6)]
        quad = np.array([[100.0, 100.0], [140.0, 100.0], [140.0, 140.0], [100.0, 140.0]])
        with patch.object(precheck.registry, 'read_insv_serial', side_effect=['CAM_TARGET', 'CAM_OBS']), \
             patch.object(precheck.bt_module, 'identify_static_target_role', return_value=(Path('t.insv'), Path('o.insv'), False, (0.4, 42.0))), \
             patch.object(precheck.inputs, 'load_default_base_tag_config', return_value=((7,), 22.0)), \
             patch.object(precheck, '_decode_sparse_luma', return_value=obs_frames), \
             patch.object(precheck, '_detect_sparse_aprilgrid', return_value=grid_dets), \
             patch.object(precheck, 'PosterDetector') as poster_cls:
            poster_cls.return_value.detect.side_effect = [([(7, quad + i * 30.0)], None, None) for i in range(6)]
            res_fast = precheck.check_e_segment((Path('t.insv'), Path('o.insv')), 'CAM_TARGET', workers=1)
        self.assertEqual(res_fast['status'], 'WARN')
        self.assertTrue(any('手持扫拍偏快' in tip for tip in res_fast['advice']))

        # 5. joint._refresh_refined_base_tag re-solves against refined front calibration when raw E videos exist.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mono_dir = root / 'mono_front'
            lens_out = root / 'refined_front'
            mono_dir.mkdir()
            lens_out.mkdir()
            cal_path = lens_out / 'calibration.json'
            cal_path.write_text('{"refined": true}', encoding='utf-8')
            tgt_vid = root / 'tgt.insv'
            obs_vid = root / 'obs.insv'
            tgt_vid.write_bytes(b'tgt')
            obs_vid.write_bytes(b'obs')
            doc = dict(
                inputs=dict(
                    grid=dict(tagSize=0.024),
                    base_tag=dict(
                        tag_id=2,
                        base_tag_size_mm=22.0,
                        target_video=dict(path=str(tgt_vid)),
                        observer_video=dict(path=str(obs_vid)),
                    ),
                ),
                measurements={str(Step.BASE_TAG): dict(data=dict(reprojection_rms_px=0.9), sha256='old')},
            )

            def fake_recal(**kwargs):
                self.assertEqual(kwargs['target_calib_path'], cal_path)
                new_ext = dict(
                    kind='umi_base_tag_camera_extrinsic',
                    provenance=dict(target_calibration_id=file_hash(cal_path)[:12]),
                )
                new_rep = dict(status='PASS', reprojection_rms_px=0.41, inlier_frames=32)
                write_json(kwargs['output_path'], new_ext)
                write_json(kwargs['report_path'], new_rep)
                return new_ext, new_rep

            with patch.object(joint.base_tag, 'calibrate_from_paths', side_effect=fake_recal) as recal_mock:
                joint._refresh_refined_base_tag(mono_dir, lens_out, cal_path, doc)
            recal_mock.assert_called_once()
            self.assertAlmostEqual(doc['measurements'][str(Step.BASE_TAG)]['data']['reprojection_rms_px'], 0.41)
            written_ext = json.loads((lens_out / 'base_tag_extrinsic.json').read_text(encoding='utf-8'))
            self.assertEqual(written_ext['provenance']['target_calibration_id'], file_hash(cal_path)[:12])

            # 6. Genuine acceptance failure on refined calibration marks Step.BASE_TAG failed instead of copying stale mono extrinsic.
            write_json(mono_dir / 'base_tag_extrinsic.json', dict(kind='umi_base_tag_camera_extrinsic'))
            with patch.object(joint.base_tag, 'calibrate_from_paths', side_effect=ValueError('重投影超限')):
                joint._refresh_refined_base_tag(mono_dir, lens_out, cal_path, doc)
            self.assertEqual(doc['measurements'][str(Step.BASE_TAG)]['data']['status'], 'failed')
            self.assertFalse((lens_out / 'base_tag_extrinsic.json').exists())

            # 7. Adding/updating front/calibration_result/base_tag_extrinsic.json marks existing joint result stale.
            session_bt = _create_monocular_session(root / 'sess_bt', serial='CAM_STALE_BT')
            dual_bt = session_bt / 'dual'
            dual_bt.mkdir()
            dual_vid = dual_bt / 'VID_dual.insv'
            dual_vid.write_bytes(b'dual-video')
            res_dir = dual_bt / 'calibration_result'
            shutil.copytree(session_bt / 'front/calibration_result', res_dir / 'front')
            shutil.copytree(session_bt / 'rear/calibration_result', res_dir / 'rear')
            write_json(
                res_dir / 'joint_report.json',
                dict(
                    status='passed',
                    input_identity=dict(
                        front_sha256=file_hash(session_bt / 'front/calibration_result/calibration.json'),
                        rear_sha256=file_hash(session_bt / 'rear/calibration_result/calibration.json'),
                        dual_sha256=file_hash(dual_vid),
                    ),
                ),
            )
            self.assertEqual(joint.inspect_session_refinement(session_bt)['state'], 'valid')
            write_json(session_bt / 'front/calibration_result/base_tag_extrinsic.json', dict(kind='umi_base_tag_camera_extrinsic'))
            stale_check = joint.inspect_session_refinement(session_bt)
            self.assertEqual(stale_check['state'], 'stale')
            self.assertIn('base_tag', stale_check['reason'])

            # 8. E-segment 2D corner cache & static sparse sampling avoid video re-decoding across KB4 updates.
            e_cache = root / 'e_2d_cache'
            e_cache.mkdir()
            fake_tgt_vid = root / 'fake_tgt.insv'
            fake_obs_vid = root / 'fake_obs.insv'
            fake_tgt_vid.write_bytes(b'tgt-video-bytes')
            fake_obs_vid.write_bytes(b'obs-video-bytes')

            board_cfg = loader.load('calibration').values.board
            grid_spec = joint.inputs.load_board(24.0)
            grid_pts = bt.board_pnp.grid_points_3d(grid_spec)
            kb_m1 = Kb4Model(520.0, 520.0, 960.0, 960.0, 0.01, -0.002, 0.0, 0.0)
            kb_tuple_1 = kb_m1
            kb_tuple_2 = Kb4Model(528.0, 528.0, 960.0, 960.0, 0.01, -0.002, 0.0, 0.0)

            T_cam_grid = transform(np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, 0.35])
            synth_det = {
                tid: kb_m1.project(pts3d @ T_cam_grid[:3, :3].T + T_cam_grid[:3, 3])
                for tid, pts3d in list(grid_pts.items())[:16]
            }
            bt_quad = np.array([[930.0, 930.0], [970.0, 930.0], [970.0, 970.0], [930.0, 970.0]], dtype=float)

            class _FakePlane(bytes):
                height = 1920
                line_size = 3840

            shared_plane = _FakePlane(bytes(1920 * 3840))

            def _make_fake_container(n_frames=600):
                class _Frame:
                    def __init__(self, idx):
                        self.pts = idx
                        self.time_base = 1.0 / 60.0
                        self.format = SimpleNamespace(name='yuv420p')
                        self.planes = [shared_plane]

                class _Container:
                    streams = SimpleNamespace(video=[SimpleNamespace(width=3840, height=1920, average_rate=60.0)])

                    def decode(self, _s):
                        for idx in range(n_frames):
                            yield _Frame(idx)

                    def __enter__(self):
                        return self

                    def __exit__(self, *a):
                        return False

                return _Container()

            open_count = []

            def fake_av_open(_path):
                open_count.append(_path)
                return _make_fake_container(600)  # 10.0 s at 60 fps

            static_imu = (np.linspace(0.0, 10.0, 101), np.full(101, 0.3), 0.4)
            with patch.object(bt.av, 'open', side_effect=fake_av_open), \
                 patch.object(bt, 'configure_decoder'), \
                 patch.object(bt, 'detect_up', return_value=synth_det), \
                 patch.object(bt, 'PosterDetector') as pdet_cls:
                pdet_cls.return_value.detect.return_value = ([(2, bt_quad)], 0, 0)
                t1, poses1 = bt._extract_target_poses(
                    fake_tgt_vid, lens='front', kb4=kb_tuple_1, grid_points=grid_pts,
                    board_params=board_cfg, workers=2, imu_info=static_imu, cache_dir=e_cache,
                )
                obs1 = bt._extract_observer_frames(
                    fake_obs_vid, tag_id=2, kb4=kb_tuple_1, grid_points=grid_pts,
                    board_params=board_cfg, workers=2, cache_dir=e_cache,
                )
            self.assertEqual(len(open_count), 2)
            # Static target sampled sparsely (~2 Hz interior of 10s clip -> <= 20 frames instead of 100 frames at 10 Hz)
            self.assertLessEqual(len(t1), 20)
            self.assertGreaterEqual(len(t1), 10)
            self.assertGreater(len(obs1), 50)

            # Second call with updated KB4 intrinsics hits 2D .npz cache with ZERO av.open calls!
            with patch.object(bt.av, 'open', side_effect=AssertionError('must hit 2D npz cache')):
                t2, poses2 = bt._extract_target_poses(
                    fake_tgt_vid, lens='front', kb4=kb_tuple_2, grid_points=grid_pts,
                    board_params=board_cfg, workers=2, imu_info=static_imu, cache_dir=e_cache,
                )
                obs2 = bt._extract_observer_frames(
                    fake_obs_vid, tag_id=2, kb4=kb_tuple_2, grid_points=grid_pts,
                    board_params=board_cfg, workers=2, cache_dir=e_cache,
                )
            np.testing.assert_allclose(t2, t1)
            self.assertFalse(np.allclose(poses2[0][:3, 3], poses1[0][:3, 3]))
            self.assertEqual(len(obs2), len(obs1))

            # 9. Distance-aware metric + pixel acceptance passes close-range 0.41 mm (1.62 px @ 12.8 cm),
            # while rejecting 1.62 px at far range (1.10 mm) or anything above the 2.0 px hard ceiling.
            self.assertTrue(bt.reprojection_rms_accepted(1.624, 0.41))
            self.assertTrue(bt.reprojection_p95_accepted(2.576, 0.65))
            self.assertFalse(bt.reprojection_rms_accepted(1.624, 1.10))
            self.assertFalse(bt.reprojection_rms_accepted(2.05, 0.45))


class JointReviewHardeningTests(unittest.TestCase):
    """Regressions for review items 01 (joint), 02, and 07."""

    def test_clean_stale_outputs_and_refine_session_refuse_session_dir_and_raw_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = _create_monocular_session(root, serial='CAM_PROTECT')
            dual_dir = session / 'dual'
            dual_dir.mkdir(exist_ok=True)
            dual_vid = dual_dir / 'VID_dual.insv'
            dual_vid.write_bytes(b'dual-raw-video')
            front_raw = (session / 'front' / 'B' / 'front_B.insv').read_bytes()
            rear_raw = (session / 'rear' / 'B' / 'rear_B.insv').read_bytes()

            with self.assertRaisesRegex(ValueError, '未识别内容|原始录像|输出标记|包含关系'):
                joint._clean_stale_outputs(session)
            self.assertTrue((session / 'front' / 'B' / 'front_B.insv').is_file())
            self.assertEqual((session / 'front' / 'B' / 'front_B.insv').read_bytes(), front_raw)
            self.assertEqual((session / 'rear' / 'B' / 'rear_B.insv').read_bytes(), rear_raw)

            for bad_out in (session, dual_dir, session / 'front'):
                with self.assertRaisesRegex(ValueError, '重合|包含关系|输出标记|未识别内容|原始录像'):
                    joint.refine_session(session, dual_vid, output=bad_out)
            self.assertEqual((session / 'front' / 'B' / 'front_B.insv').read_bytes(), front_raw)
            self.assertEqual((session / 'rear' / 'B' / 'rear_B.insv').read_bytes(), rear_raw)

    def test_cache_recheck_and_inspect_enforce_new_thresholds_and_c_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Time offset diff = 2.5 ms: passes <= 3.0 ms default, fails <= 2.0 ms tightened rule.
            session = _create_monocular_session(
                root,
                serial='CAM_THRESH',
                front_p=(0.0, 0.0, 0.014),
                rear_p=(0.0, 0.0, -0.015),
                front_toff_ns=4000000,
                rear_toff_ns=6500000,
            )
            dual_dir = session / 'dual'
            dual_dir.mkdir(exist_ok=True)
            dual_vid = dual_dir / 'VID_dual.insv'
            dual_vid.write_bytes(b'dual-video-bytes')
            out_dir = dual_dir / 'calibration_result'
            (out_dir / 'observations').mkdir(parents=True, exist_ok=True)
            shutil.copytree(session / 'front/calibration_result', out_dir / 'front')
            shutil.copytree(session / 'rear/calibration_result', out_dir / 'rear')

            cfg3 = root / 'cfg_3ms.yaml'
            cfg3.write_text('checks:\n  cross_lens_time_offset_diff_fail_ms: 3.0\n', encoding='utf-8')
            cfg2 = root / 'cfg_2ms.yaml'
            cfg2.write_text('checks:\n  cross_lens_time_offset_diff_fail_ms: 2.0\n', encoding='utf-8')

            c3 = loader.load('calibration', cfg3)
            grid = inputs.load_board(c3.values.board.tag_size_mm)
            traj3 = c3.load_trajectory_validation(tag_size_m=grid['tagSize'])
            paths = {lens: session / lens / 'calibration_result/calibration.json' for lens in ('front', 'rear')}
            sigs = {
                'dual': dict(serial='CAM_THRESH', sha256=file_hash(dual_vid), path=str(dual_vid)),
                'front_B': dict(serial='CAM_THRESH', sha256=file_hash(session / 'front/B/front_B.insv')),
                'rear_B': dict(serial='CAM_THRESH', sha256=file_hash(session / 'rear/B/rear_B.insv')),
                'front_C': dict(serial='CAM_THRESH', sha256=file_hash(session / 'front/C/front_C.insv')),
                'rear_C': dict(serial='CAM_THRESH', sha256=file_hash(session / 'rear/C/rear_C.insv')),
            }
            ident = joint._input_identity(
                paths, sigs, dual_target='aprilgrid', grid=grid, rear_grid=grid,
                poster_layout_sha256=None, config=c3, trajectory=traj3,
            )
            front_c_cand = dict(
                status='ok', ate_se3_rmse_mm=3.9, scale_board_over_trajectory=1.002,
                board_frames=180, n=180, coverage_fraction=1.0, board_extent_m=0.45, chord_1s_rmse_mm=2.1,
            )
            rear_c_cand = dict(front_c_cand)
            cand_front = out_dir / 'front_candidate.json'
            cand_rear = out_dir / 'rear_candidate.json'
            shutil.copyfile(paths['front'], cand_front)
            shutil.copyfile(paths['rear'], cand_rear)
            front_p = calibration_assets.read_basalt(paths['front'])
            rear_p = calibration_assets.read_basalt(paths['rear'])
            cross_before = joint._cross_lens_snapshot(front_p, rear_p, c3.values.checks)
            cross_after = joint._cross_lens_snapshot(front_p, rear_p, c3.values.checks)
            report = dict(
                schema_version=3, status='passed', serial='CAM_THRESH', dual_target='aprilgrid',
                extrinsics_source='dual_aprilgrid_joint', input_identity=ident, sources=sigs,
                grid=grid, rear_grid=grid, poster_layout_sha256=None,
                calibrations={
                    'front': dict(candidate_sha256=file_hash(cand_front)),
                    'rear': dict(candidate_sha256=file_hash(cand_rear)),
                },
                cross_lens=dict(before=cross_before, after=cross_after),
                B_motion_noise={},
                optical=dict(
                    cross_pixel_rmse=dict(measured=dict(front=1.1, rear=1.2), candidate=dict(front=0.9, rear=1.0)),
                    cross_front_center_rmse_mm=dict(measured=1.3, candidate=0.8),
                ),
                C={
                    'front': dict(measured=front_c_cand, candidate=front_c_cand),
                    'rear': dict(measured=rear_c_cand, candidate=rear_c_cand),
                },
                failures=[],
            )
            write_json(out_dir / 'joint_report.json', report)

            with patch.object(joint, 'inspect', side_effect=lambda p: sigs['dual'] if p == dual_vid else sigs[f'{p.parent.parent.name}_{p.parent.name}']), \
                 patch.object(joint.workflow, 'evaluate_pair', return_value=0):
                self.assertEqual(joint.inspect_session_refinement(session, config_path=cfg3)['state'], 'valid')
                cached_ok = joint.refine_session(session, dual_vid, config_path=cfg3, force=False)
                self.assertEqual(cached_ok['status'], 'passed')
                self.assertTrue(cached_ok['reused'])

                # Tightening threshold to 2 ms rejects BOTH inspect_session_refinement and refine_session(force=False)!
                insp_2 = joint.inspect_session_refinement(session, config_path=cfg2)
                self.assertEqual(insp_2['state'], 'rejected')
                res_2 = joint.refine_session(session, dual_vid, config_path=cfg2, force=False)
                self.assertEqual(res_2['status'], 'rejected')
                self.assertFalse(res_2['reused'])
                self.assertIn('2.500 ms > 2 ms', res_2['report']['failures'][0])

                # Restore cfg3 and mutate front/C video -> inspect reports stale without changing calibration.json!
                write_json(out_dir / 'joint_report.json', report)
                shutil.copytree(session / 'front/calibration_result', out_dir / 'front', dirs_exist_ok=True)
                shutil.copytree(session / 'rear/calibration_result', out_dir / 'rear', dirs_exist_ok=True)
                (session / 'front/C/front_C.insv').write_bytes(b'new-front-C-clip')
                sigs['front_C'] = dict(serial='CAM_THRESH', sha256=file_hash(session / 'front/C/front_C.insv'))
                stale_c = joint.inspect_session_refinement(session, config_path=cfg3)
                self.assertEqual(stale_c['state'], 'stale')
                self.assertIn('C', stale_c['reason'])

    def test_install_pair_rolls_back_atomically_when_registry_write_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_root = root / 'registry'
            write_json(reg_root / 'index.json', dict(kind='umi_device_registry', version=3, devices={}))
            session = _create_monocular_session(root / 'sess', serial='CAM_ATOMIC', with_base_tag=True)
            for patch_ctx in (
                patch.object(registry, 'ROOT', reg_root),
                patch.object(registry, 'INDEX', reg_root / 'index.json'),
                patch.object(registry, 'CAMERAS', reg_root / 'cameras'),
            ):
                patch_ctx.start()
                self.addCleanup(patch_ctx.stop)

            front_out = session / 'front/calibration_result'
            rear_out = session / 'rear/calibration_result'
            # Initial clean pair install succeeds.
            self.assertEqual(devices.install_pair(front_out, rear_out), 0)
            idx_before = json.loads((reg_root / 'index.json').read_text(encoding='utf-8'))

            # Corrupt rear calibration output and verify install_pair leaves front & base_tag untouched.
            bad_rear = session / 'rear_bad'
            shutil.copytree(rear_out, bad_rear)
            (bad_rear / 'rear_calibration.json').write_text('{"corrupt": true}', encoding='utf-8')
            self.assertNotEqual(devices.install_pair(front_out, bad_rear), 0)
            idx_after_bad = json.loads((reg_root / 'index.json').read_text(encoding='utf-8'))
            self.assertEqual(idx_after_bad, idx_before)

            # Inject failure inside registry transaction before save_index -> index stays atomic.
            with patch.object(registry, 'store_version', side_effect=[None, None, OSError('disk full')]):
                self.assertEqual(devices.install_pair(front_out, rear_out), 2)
            idx_after_io = json.loads((reg_root / 'index.json').read_text(encoding='utf-8'))
            self.assertEqual(idx_after_io, idx_before)



