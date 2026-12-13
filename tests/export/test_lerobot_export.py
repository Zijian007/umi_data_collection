"""场景结果到 LeRobot G2 20 维格式（xyz + rot6d + gripper）的对齐和发布回归。"""

import csv
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
import av
import numpy as np
from scipy.spatial.transform import Rotation
from umi.core.geometry import poster_plane_frame_transform
from umi.export.dataset import ACTION_KEY, CAMERAS, POSE_NAMES, STATE_KEY, export_dataset
from umi.export.episode import ArmRecording, build_speed_capped_times, discover_results, load_episode
from umi.export.frames import IDENTITY_ARM_POSE
from umi.infra.provenance import artifact_hashes
from umi.store.task_results import POSE_COLUMNS, TAKE_RESULT_VERSION


def write_video(path, count):
    with av.open(str(path), 'w') as video:
        stream = video.add_stream('mpeg4', rate=10)
        stream.width, stream.height, stream.pix_fmt = 32, 24, 'yuv420p'
        for index in range(count):
            pixels = np.full((24, 32, 3), (20 + index * 50) % 256, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format='rgb24')):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)


def _rotation_from_rot6d(rot6d: np.ndarray) -> np.ndarray:
    x = rot6d[:3]
    y = rot6d[3:6]
    return np.column_stack((x, y, np.cross(x, y)))


def write_take(
    batch,
    name='take_001',
    *,
    arms=('left', 'right'),
    scope='task_poster',
    short_video=False,
    version=TAKE_RESULT_VERSION,
    instruction='把盒子放到货架上',
    flange_frames=None,
    poses_fn=None,
    tag_distances_fn=None,
    gripper_closures_fn=None,
    include_tag_columns=True,
    include_closure_column=True,
    include_tag_report=True,
    closed_mm=10.0,
    open_mm=30.0,
):
    take = batch / name
    take.mkdir()
    run = batch / '.pipeline/takes' / name / 'runs/example'
    published = run / 'published'
    evidence = run / 'evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / 'diagnostics.json').write_text('{}')

    specs = {'left': (0.0, 0.0), 'right': (0.04, 5.0)}
    for arm in arms:
        offset, shift = specs[arm]
        directory = published / arm
        directory.mkdir(parents=True)
        write_video(directory / 'front.mp4', 3 if short_video and arm == 'right' else 4)
        with (directory / 'trajectory.csv').open('w', newline='') as stream:
            rows = csv.writer(stream)
            header = ('row', *POSE_COLUMNS)
            if include_tag_columns:
                header = (*header, 'tag_distance_mm', 'tag_distance_valid', 'tag_distance_source')
                if include_closure_column:
                    header = (*header, 'gripper_closure')
            rows.writerow(header)
            for index in range(4):
                time = index / 10 + offset
                if poses_fn is not None:
                    pos, q = poses_fn(arm, index, time)
                else:
                    pos = (time + shift, 0, 0)
                    q = Rotation.from_euler('z', time * 180, degrees=True).as_quat() * (-1) ** index
                record = [index, f'{time:.9f}', *pos, *q]
                if include_tag_columns:
                    if gripper_closures_fn is not None:
                        closure, valid = gripper_closures_fn(arm, index, time)
                        distance_mm = open_mm - closure * (open_mm - closed_mm) if valid else np.nan
                    else:
                        if tag_distances_fn is not None:
                            distance_mm, valid = tag_distances_fn(arm, index, time)
                        else:
                            distance_mm, valid = (30.0 - index * 5.0, True)
                        closure = float(np.clip((open_mm - distance_mm) / (open_mm - closed_mm), 0.0, 1.0)) if valid else np.nan
                    record.extend([
                        f'{distance_mm:.6f}' if valid else '',
                        int(valid),
                        'two_tags' if valid else 'missing',
                    ])
                    if include_closure_column:
                        record.append(f'{closure:.6f}' if valid else '')
                rows.writerow(record)
    frame = dict(
        scope=scope,
        frame_id=f'local:{name}' if scope == 'local' else f'poster:{name}',
        axes='z_up' if scope == 'local' else 'poster_plane',
        units='metres',
    )
    if scope != 'local':
        frame['T_output_board'] = poster_plane_frame_transform((1.0, 1.5)).tolist()
    fusion = dict(scene_map_priors_used=False, environment_poster=dict(status='fused'))
    default_flange_frames = {
        arm: dict(
            flange_link='arm_l_end_link' if arm == 'left' else 'arm_r_end_link',
            arm=arm,
            status='MEASURED_HAND_EYE',
        )
        for arm in arms
    }
    manifest = dict(
        schema_version=version,
        status='local_ok' if scope == 'local' else 'ok',
        instruction=instruction,
        common_interval_s=[0.04, 0.30],
        arms={arm: arm for arm in arms},
        arm_results={arm: dict(fusion=fusion) for arm in arms},
        flange_frames=default_flange_frames if flange_frames is None else flange_frames,
        assets=artifact_hashes(published, tuple(arms)),
        evidence_assets=artifact_hashes(evidence, ('diagnostics.json',)),
        kind='umi_take',
        task_name='shelf',
        routing={},
        coordinates=dict(backend='independent' if scope == 'local' else 'poster_vio', **frame),
        inputs=dict(cameras={arm: dict(serial=f'SERIAL_{arm}') for arm in arms}),
    )
    if include_tag_report:
        arm_report = dict(closed_mm=closed_mm, open_mm=open_mm)
        manifest['tag_distance'] = {arm: dict(arm_report) for arm in arms}
    (published / 'take.json').write_text(json.dumps(manifest))
    (take / 'results').symlink_to(published, target_is_directory=True)
    return take


class ExportTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.batch = self.root / 'batch'
        self.batch.mkdir()
        (self.batch / 'collection.yaml').touch()

    def test_offset_interpolates_20d_poses_rot6d_gripper_and_shifted_action(self):
        take = write_take(self.batch)
        (self.batch / 'take_002').mkdir()
        results, skipped = discover_results([self.batch])
        self.assertEqual(skipped, (self.batch / 'take_002',))
        self.assertEqual(results[0][0], take / 'results')
        episode = load_episode(*results[0], fps=20)
        self.assertEqual(episode.state.shape, (6, 20))
        self.assertEqual(episode.action.shape, (6, 20))
        self.assertEqual(episode.state.dtype, np.float32)
        self.assertEqual(episode.action.dtype, np.float32)

        np.testing.assert_allclose(episode.state[:, 0], np.arange(6) / 20 + 0.04, atol=1e-6)
        np.testing.assert_allclose(episode.state[:, 10] - episode.state[:, 0], 5, atol=1e-6)
        expected_rot = Rotation.from_euler('z', 0.14 * 180, degrees=True).as_matrix()
        expected_rot6d = np.concatenate((expected_rot[:, 0], expected_rot[:, 1]))
        np.testing.assert_allclose(episode.state[2, 3:9], expected_rot6d, atol=1e-6)

        # 归一化闭合度（[10, 30] mm）：left t=[0.04..0.29] -> d=[28, 25.5, 23, 20.5, 18, 15.5]
        # -> closure=[0.1, 0.225, 0.35, 0.475, 0.6, 0.725]；
        # right t=[0.04..0.29] -> d=[30, 27.5, 25, 22.5, 20, 17.5] -> closure=[0.0, 0.125, 0.25, 0.375, 0.5, 0.625]。
        expected_left = np.array([0.1, 0.225, 0.35, 0.475, 0.6, 0.725])
        expected_right = np.array([0.0, 0.125, 0.25, 0.375, 0.5, 0.625])
        np.testing.assert_allclose(episode.state[:, 9], expected_left, atol=1e-6)
        np.testing.assert_allclose(episode.state[:, 19], expected_right, atol=1e-6)
        self.assertEqual(episode.provenance['gripper']['left']['action_close_threshold'], 0.25)

        # Pose columns shift forward by 1 frame and clamp the final frame;
        # gripper action shifts forward by 1 frame and binarizes against gripper_action_close_threshold (0.25).
        pose_cols = [*range(0, 9), *range(10, 19)]
        np.testing.assert_array_equal(episode.action[:-1, pose_cols], episode.state[1:, pose_cols])
        np.testing.assert_array_equal(episode.action[-1, pose_cols], episode.state[-1, pose_cols])
        # Left shifted=[0.225, 0.35, 0.475, 0.6, 0.725, 0.725] >= 0.25 -> [0, 1, 1, 1, 1, 1]
        np.testing.assert_array_equal(episode.action[:, 9], [0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        # Right shifted=[0.125, 0.25, 0.375, 0.5, 0.625, 0.625] >= 0.25 -> [0, 1, 1, 1, 1, 1]
        np.testing.assert_array_equal(episode.action[:, 19], [0.0, 1.0, 1.0, 1.0, 1.0, 1.0])

        # 自定义导出阈值可直接切换二值化判定点。
        high_th_episode = load_episode(*results[0], fps=20, gripper_action_close_threshold=0.5)
        np.testing.assert_array_equal(high_th_episode.action[:, 9], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(high_th_episode.action[:, 19], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

        # 自定义错帧数：0 不错帧、2 前移 2 帧并夹持尾 2 帧、超出长度全夹持末帧。
        zero_shift = load_episode(*results[0], fps=20, action_shift_frames=0)
        np.testing.assert_array_equal(zero_shift.action[:, pose_cols], episode.state[:, pose_cols])
        np.testing.assert_array_equal(zero_shift.action[:, 9], [0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        shift2 = load_episode(*results[0], fps=20, action_shift_frames=2)
        np.testing.assert_array_equal(shift2.action[:-2, pose_cols], episode.state[2:, pose_cols])
        np.testing.assert_array_equal(shift2.action[-2:, pose_cols], np.broadcast_to(episode.state[-1, pose_cols], (2, len(pose_cols))))
        np.testing.assert_array_equal(shift2.action[:, 9], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        shift_huge = load_episode(*results[0], fps=20, action_shift_frames=99)
        np.testing.assert_array_equal(shift_huge.action[:, pose_cols], np.broadcast_to(episode.state[-1, pose_cols], (6, len(pose_cols))))
        with self.assertRaisesRegex(ValueError, 'action_shift_frames'):
            load_episode(*results[0], fps=20, action_shift_frames=-1)
        with self.assertRaisesRegex(ValueError, 'action_shift_frames'):
            load_episode(*results[0], fps=20, action_shift_frames=True)

        self.assertEqual(episode.provenance['pose_frame'], 'world')
        self.assertEqual(episode.provenance['video_rows'], dict(left=[0, 1, 1, 2, 2, 3], right=[0, 0, 1, 1, 2, 2]))
        for arm, images in zip(CAMERAS, zip(*episode.images(), strict=True), strict=True):
            expected = 20 + np.asarray(episode.provenance['video_rows'][arm]) * 50
            np.testing.assert_allclose([image.mean() for image in images], expected, atol=4)

    def test_gripper_interpolation_and_valid_interval_shrinking_and_rejections(self):
        # Head gap on left (idx 0 invalid -> starts at t=0.10 s), tail gap on right (idx 3 invalid -> ends at t=0.24 s),
        # plus internal gap on right (idx 1 invalid -> interpolates linearly between (0.04, 0.0) and (0.24, 1.0)).
        def custom_tags(arm, index, _t):
            if arm == 'left':
                return {
                    0: (np.nan, False),
                    1: (25.0, True),
                    2: (15.0, True),
                    3: (10.0, True),
                }[index]
            return {
                0: (30.0, True),
                1: (np.nan, False),
                2: (10.0, True),
                3: (np.nan, False),
            }[index]

        take = write_take(self.batch, tag_distances_fn=custom_tags, closed_mm=10.0, open_mm=30.0)
        results, _ = discover_results([take / 'results'])
        episode = load_episode(*results[0], fps=20)
        # Shrunk interval: [0.10, 0.24] at 20 Hz -> t = [0.10, 0.15, 0.20]
        self.assertEqual(episode.provenance['sampled_interval_s'], [0.1, 0.2])
        self.assertEqual(episode.state.shape, (3, 20))
        # Continuous [10, 30]: Left d=[25, 20, 15] -> [0.25, 0.5, 0.75]
        np.testing.assert_allclose(episode.state[:, 9], [0.25, 0.5, 0.75], atol=1e-6)
        # Right linear interp (0.04->0.0, 0.24->1.0): [0.3, 0.55, 0.8]
        np.testing.assert_allclose(episode.state[:, 19], [0.3, 0.55, 0.8], atol=1e-6)

        no_tag_cols = write_take(self.batch, 'take_002', include_tag_columns=False)
        with self.assertRaisesRegex(ValueError, '夹爪测距列'):
            load_episode(*discover_results([no_tag_cols / 'results'])[0][0], fps=20)

        no_closure_col = write_take(self.batch, 'take_003', include_closure_column=False)
        with self.assertRaisesRegex(ValueError, 'gripper_closure'):
            load_episode(*discover_results([no_closure_col / 'results'])[0][0], fps=20)

        all_invalid = write_take(self.batch, 'take_004', tag_distances_fn=lambda *_: (np.nan, False))
        with self.assertRaisesRegex(ValueError, '缺少有效的夹爪观测'):
            load_episode(*discover_results([all_invalid / 'results'])[0][0], fps=20)

        with self.assertRaisesRegex(ValueError, 'gripper_action_close_threshold'):
            load_episode(*results[0], fps=20, gripper_action_close_threshold=1.0)
        with self.assertRaisesRegex(ValueError, 'gripper_action_close_threshold'):
            load_episode(*results[0], fps=20, gripper_action_close_threshold=0.0)

    def test_gripper_median_filter_action_threshold_and_saturation_warning(self):
        import io
        from contextlib import redirect_stderr
        from umi.export.dataset import _summarize_exported_grippers, _warn_gripper_clipping

        # 左手第 1 帧注入单帧毛刺 0.0（其余均为 1.0），3 帧中值滤波应将其完全抹平为 1.0；
        # 右手测试平滑闭合过程：[0.0, 0.25, 0.75, 1.0]。
        def spiked_closures(arm, index, _t):
            if arm == 'left':
                return ([1.0, 0.0, 1.0, 1.0][index], True)
            return ([0.0, 0.25, 0.75, 1.0][index], True)

        take = write_take(self.batch, 'take_spike', gripper_closures_fn=spiked_closures)
        results, _ = discover_results([take / 'results'])
        # 10 Hz 采样网格 t = [0.04, 0.14, 0.24]：
        # Left 滤波后=[1, 1, 1, 1] -> 全程 1.0
        # Right 有效点 t=[0.04, 0.14, 0.24, 0.34] -> [0.0, 0.25, 0.75]
        ep = load_episode(*results[0], fps=10, gripper_action_close_threshold=0.15)
        np.testing.assert_allclose(ep.state[:, 9], [1.0, 1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(ep.state[:, 19], [0.0, 0.25, 0.75], atol=1e-6)
        # Right action shifted=[0.25, 0.75, 0.75] >= 0.15 -> [1, 1, 1]
        np.testing.assert_array_equal(ep.action[:, 19], [1.0, 1.0, 1.0])
        self.assertEqual(ep.provenance['gripper']['left']['filter'], 'median_3')

        # 导出完全不依赖 hardware/grippers/gripper.yaml（即使该文件不存在也正常加载）。
        self.assertNotIn('closed_mm', ep.provenance['gripper']['left'])
        self.assertNotIn('open_mm', ep.provenance['gripper']['left'])

        # 全程被截断为 1.0 时 diagnostics['saturated'] 为 True 且汇总告警打印闭合度范围。
        sat_take = write_take(
            self.batch,
            'take_sat',
            arms=('right',),
            gripper_closures_fn=lambda _arm, _idx, _t: (1.0, True),
        )
        ep_sat = load_episode(*discover_results([sat_take / 'results'])[0][0], fps=10)
        diag = ep_sat.provenance['gripper']['right']['diagnostics']
        self.assertTrue(diag['saturated'])
        self.assertEqual(diag['clipped_high_fraction'], 1.0)
        with redirect_stderr(io.StringIO()) as err_buf:
            _warn_gripper_clipping([ep_sat.provenance])
        warning_text = err_buf.getvalue()
        self.assertIn('超过 95% 帧被截断为单一端值', warning_text)
        self.assertIn('1.000~1.000', warning_text)

        # 双端各截断约一半（如 closed_mm / open_mm 过窄）时，both_ends_clipped 为 True 且发出专门告警。
        both_take = write_take(
            self.batch,
            'take_both_ends',
            arms=('right',),
            gripper_closures_fn=lambda _arm, idx, _t: (0.0 if idx < 2 else 1.0, True),
        )
        ep_both = load_episode(*discover_results([both_take / 'results'])[0][0], fps=10)
        both_diag = ep_both.provenance['gripper']['right']['diagnostics']
        self.assertFalse(both_diag['saturated'])
        self.assertTrue(both_diag['both_ends_clipped'])
        self.assertGreaterEqual(both_diag['clipped_both_ends_fraction'], 0.9)
        self.assertIn('distance_mm_p05', both_diag)
        self.assertIn('distance_mm_p95', both_diag)
        with redirect_stderr(io.StringIO()) as both_err:
            _warn_gripper_clipping([ep_both.provenance])
        both_warning = both_err.getvalue()
        self.assertIn('超过 90% 帧被双端截断为 0 或 1', both_warning)
        self.assertIn('gripper_action_close_threshold', both_warning)
        self.assertIn('实测指尖距 P05–P95', both_warning)

        summary = _summarize_exported_grippers([ep_both.provenance])
        self.assertIn('right', summary)
        self.assertAlmostEqual(
            summary['right']['clipped_low_fraction']
            + summary['right']['continuous_fraction']
            + summary['right']['clipped_high_fraction'],
            1.0,
            places=3,
        )

    def test_flange_poses_pass_through_to_rot6d_and_cli_defaults(self):
        from umi.apps.export import build_parser

        r_l = Rotation.from_euler('xyz', [0.3, -0.4, 0.25]).as_matrix()
        p_l = np.array([0.42, 0.31, 0.95])
        r_r = Rotation.from_euler('xyz', [-0.2, 0.5, -0.4]).as_matrix()
        p_r = np.array([0.42, -0.31, 0.95])
        q_l = Rotation.from_matrix(r_l).as_quat()
        q_r = Rotation.from_matrix(r_r).as_quat()

        take = write_take(
            self.batch,
            poses_fn=lambda arm, _idx, _t: (p_l, q_l) if arm == 'left' else (p_r, q_r),
        )
        results, _ = discover_results([take / 'results'])
        episode = load_episode(*results[0], fps=20)
        self.assertEqual(episode.provenance['flange_frames']['left']['flange_link'], 'arm_l_end_link')
        self.assertEqual(episode.provenance['flange_frames']['right']['flange_link'], 'arm_r_end_link')

        # 导出直接保留已发布的实测法兰位姿，不做额外右乘换算。
        p_fl = episode.state[0, 0:3]
        r_fl = _rotation_from_rot6d(episode.state[0, 3:9])
        p_fr = episode.state[0, 10:13]
        r_fr = _rotation_from_rot6d(episode.state[0, 13:19])
        np.testing.assert_allclose(p_fl, p_l, atol=1e-6)
        np.testing.assert_allclose(p_fr, p_r, atol=1e-6)
        np.testing.assert_allclose(r_fl, r_l, atol=1e-6)
        np.testing.assert_allclose(r_fr, r_r, atol=1e-6)

        parser = build_parser()
        default_args = parser.parse_args(['batch'])
        self.assertIsNone(default_args.output)
        self.assertFalse(default_args.full)
        self.assertIsNone(default_args.fps)
        self.assertIsNone(default_args.lerobot_version)
        self.assertIsNone(default_args.gripper_action_close_threshold)
        self.assertIsNone(default_args.action_shift_frames)
        self.assertFalse(default_args.show_config)
        custom_args = parser.parse_args([
            'batch', '--output', 'out', '--full',
            '--gripper-action-close-threshold', '0.25',
            '--action-shift-frames', '2',
        ])
        self.assertTrue(custom_args.full)
        self.assertEqual(custom_args.gripper_action_close_threshold, 0.25)
        self.assertEqual(custom_args.action_shift_frames, 2)

    def test_supported_coordinate_versions_and_rejects_legacy_versions(self):
        take = write_take(self.batch, 'take_009', version=TAKE_RESULT_VERSION)
        results, _ = discover_results([take / 'results'])
        loaded = load_episode(*results[0], fps=20)
        self.assertEqual(loaded.state.shape, (6, 20))
        self.assertEqual(loaded.action.shape, (6, 20))
        for legacy_version in (5, 6, 7, 8):
            with self.subTest(legacy_version=legacy_version):
                take = write_take(self.batch, f'take_{legacy_version:03}', version=legacy_version)
                results, _ = discover_results([take / 'results'])
                with self.assertRaisesRegex(ValueError, '结果版本'):
                    load_episode(*results[0], fps=20)

    def test_mismatched_video_frames(self):
        take = write_take(self.batch, short_video=True)
        results, _ = discover_results([take])
        with self.assertRaisesRegex(ValueError, 'right/front.mp4.*帧数.*不符'):
            load_episode(*results[0], fps=20)

    def test_duplicate_and_explicit_unpublished_take(self):
        take = write_take(self.batch)
        with self.assertRaisesRegex(ValueError, '重复输入'):
            discover_results([self.batch, take / 'results'])
        unpublished = self.batch / 'take_002'
        unpublished.mkdir()
        with self.assertRaisesRegex(ValueError, '找不到已发布的结果清单'):
            discover_results([unpublished])

    def test_existing_unrelated_output_is_preserved(self):
        output = self.root / 'datasets'
        output.mkdir()
        (output / 'existing').write_text('keep')
        with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
            export_dataset([self.batch], output)
        self.assertEqual((output / 'existing').read_text(), 'keep')

    def test_single_arm_export_fills_identity_pose_and_rejects_mixed_or_local(self):
        right_take = write_take(self.batch, 'take_right', arms=('right',))
        results, skipped = discover_results([self.batch])
        self.assertEqual(skipped, ())
        self.assertEqual([pub for pub, _ in results], [right_take / 'results'])
        episode = load_episode(*results[0], fps=20)
        self.assertEqual(episode.active_arms, ('right',))
        self.assertEqual(episode.state.shape, (6, 20))
        self.assertEqual(episode.action.shape, (6, 20))
        np.testing.assert_allclose(episode.state[:, :10], np.broadcast_to(IDENTITY_ARM_POSE, (6, 10)), atol=1e-6)
        np.testing.assert_allclose(episode.action[:, :10], np.broadcast_to(IDENTITY_ARM_POSE, (6, 10)), atol=1e-6)
        np.testing.assert_allclose(episode.state[2, 10], 5.14, atol=1e-6)
        np.testing.assert_allclose(episode.state[2, 12], 0.0, atol=1e-6)
        self.assertEqual(episode.provenance['arms'], ['right'])
        self.assertEqual(episode.provenance['inactive_arm_fill'], 'identity_pose')
        self.assertEqual(list(episode.provenance['gripper']), ['right'])
        self.assertEqual(list(episode.provenance['video_rows']), ['right'])
        frames = list(episode.images())
        self.assertEqual(len(frames), 6)
        self.assertTrue(all(len(step) == 1 for step in frames))

        left_only = self.root / 'left_batch'
        left_only.mkdir()
        write_take(left_only, 'take_left', arms=('left',))
        left_ep = load_episode(*discover_results([left_only])[0][0], fps=20)
        self.assertEqual(left_ep.active_arms, ('left',))
        np.testing.assert_allclose(left_ep.state[:, 10:], np.broadcast_to(IDENTITY_ARM_POSE, (6, 10)), atol=1e-6)
        np.testing.assert_allclose(left_ep.state[2, 0], 0.14, atol=1e-6)

        local_only = self.root / 'local_batch'
        local_only.mkdir()
        write_take(local_only, 'take_local', arms=('right',), scope='local')
        with self.assertRaisesRegex(ValueError, '非局部坐标系'):
            load_episode(*discover_results([local_only])[0][0], fps=20)

        dual_take = write_take(self.batch, 'take_dual', arms=('left', 'right'))
        with patch('umi.export.dataset._load_lerobot', return_value=unittest.mock.MagicMock()):
            with self.assertRaisesRegex(ValueError, '有效手集合.*不一致'):
                export_dataset([dual_take / 'results', right_take / 'results'], self.root / 'mixed_out')

    @unittest.skipUnless(find_spec('lerobot'), '需要对应版本的 LeRobot 环境')
    def test_v21_single_arm_round_trip(self):
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        except ModuleNotFoundError as error:
            if error.name not in (
                'lerobot.common',
                'lerobot.common.datasets',
                'lerobot.common.datasets.lerobot_dataset',
            ):
                raise
            self.skipTest('需要 LeRobot v2.1 环境')
        from datasets import config as dataset_config

        with patch.object(dataset_config, 'HF_DATASETS_CACHE', self.root / 'arrow-cache-single'):
            write_take(self.batch, 'take_001', arms=('right',))
            write_take(self.batch, 'take_002', arms=('right',), instruction='抓取水杯')
            output = self.root / 'dataset_right'
            result = export_dataset([self.batch], output, fps=20, workers=1)
            self.assertEqual((result.episodes, result.frames), (2, 12))
            dataset = LeRobotDataset(repo_id='local/dataset_right', root=output, video_backend='pyav')
            info = json.loads((output / 'meta/info.json').read_text())
            self.assertIn(CAMERAS['right'], info['features'])
            self.assertNotIn(CAMERAS['left'], info['features'])
            sample = dataset[2]
            np.testing.assert_allclose(sample[STATE_KEY].numpy()[:10], IDENTITY_ARM_POSE, atol=1e-6)
            np.testing.assert_allclose(sample[ACTION_KEY].numpy()[:10], IDENTITY_ARM_POSE, atol=1e-6)
            provenance = json.loads((output / 'meta/umi_export.json').read_text())
            self.assertEqual(provenance['arms'], ['right'])
            self.assertEqual(provenance['inactive_arm_fill'], 'identity_pose')
            if find_spec('g2_policy_protocol') is not None:
                from g2_policy_protocol.contracts.dataset import validate_dataset_contract

                policy = {
                    'state': {
                        'joint': {'enabled': False},
                        'pose': {
                            'enabled': True,
                            'coordinates': {'parent_frame': 'base_link', 'ee_frame': 'flange', 'rotation': 'rot6d'},
                            'delta': False,
                            'method': None,
                            'reference': {'source': None, 'scope': None},
                        },
                    },
                    'action': {
                        'joint': {'enabled': False},
                        'pose': {
                            'enabled': True,
                            'quantity': 'pose',
                            'source': 'action',
                            'coordinates': {'parent_frame': 'base_link', 'ee_frame': 'flange', 'rotation': 'rot6d'},
                            'delta': False,
                            'method': None,
                            'reference': {'source': None, 'scope': None},
                        },
                    },
                }
                validate_dataset_contract(
                    dataset.meta.features,
                    dataset.meta.info,
                    policy,
                    (CAMERAS['right'],),
                )

    @unittest.skipUnless(find_spec('lerobot'), '需要对应版本的 LeRobot 环境')
    def test_v21_round_trip_and_interrupted_write(self):
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        except ModuleNotFoundError as error:
            if error.name not in (
                'lerobot.common',
                'lerobot.common.datasets',
                'lerobot.common.datasets.lerobot_dataset',
            ):
                raise
            self.skipTest('需要 LeRobot v2.1 环境')
        self.check_round_trip(LeRobotDataset, 'v2.1', {})

    @unittest.skipUnless(find_spec('lerobot'), '需要对应版本的 LeRobot 环境')
    def test_v30_round_trip_and_interrupted_write(self):
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ModuleNotFoundError as error:
            if error.name != 'lerobot.datasets':
                raise
            self.skipTest('需要 LeRobot v3.0 环境')
        self.check_round_trip(LeRobotDataset, 'v3.0', {'lerobot_version': 'v3.0'})

    def check_round_trip(self, dataset_class, version, format_args):
        from datasets import config as dataset_config

        cache = patch.object(dataset_config, 'HF_DATASETS_CACHE', self.root / 'arrow-cache')
        cache.start()
        self.addCleanup(cache.stop)
        write_take(self.batch)
        write_take(self.batch, 'take_002', instruction='拿起盒子')
        output = self.root / 'dataset'
        if version == 'v2.1':
            interrupt_patch = patch('umi.export.dataset._write_v21_episode', side_effect=KeyboardInterrupt)
        else:
            interrupt_patch = patch.object(dataset_class, 'save_episode', side_effect=KeyboardInterrupt)
        with interrupt_patch:
            with self.assertRaises(KeyboardInterrupt):
                export_dataset([self.batch], output, fps=20, **format_args)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob('.dataset.*')))

        extra_kwargs = {'workers': 2} if version == 'v2.1' else {}
        result = export_dataset([self.batch], output, fps=20, **format_args, **extra_kwargs)
        self.assertEqual((result.episodes, result.frames), (2, 12))
        dataset = dataset_class(repo_id='local/dataset', root=output, video_backend='pyav')
        info = json.loads((output / 'meta/info.json').read_text())
        self.assertEqual(info['codebase_version'], version)
        self.assertEqual(info['features'][STATE_KEY]['names'], POSE_NAMES)
        self.assertEqual(info['features'][ACTION_KEY]['names'], POSE_NAMES)
        if version == 'v2.1':
            for camera in CAMERAS.values():
                self.assertEqual(info['features'][camera]['info']['video.codec'], 'h264')
                ep_stats = dataset.meta.episodes_stats[0][camera]
                for stat_name in ('min', 'max', 'mean', 'std'):
                    self.assertEqual(ep_stats[stat_name].shape, (3, 1, 1))
                    self.assertTrue(np.all(np.isfinite(ep_stats[stat_name])))
                self.assertEqual(ep_stats['count'].tolist(), [6])
        self.assertEqual((dataset.num_episodes, len(dataset)), (2, 12))
        self.assertEqual(int(dataset[5]['episode_index']), 0)
        self.assertEqual(int(dataset[6]['episode_index']), 1)
        self.assertEqual(dataset[6]['task'], '拿起盒子')
        sample = dataset[2]
        next_sample = dataset[3]
        last_sample = dataset[5]
        self.assertEqual(sample['task'], '把盒子放到货架上')
        self.assertEqual(tuple(sample[STATE_KEY].shape), (20,))
        self.assertEqual(tuple(sample[ACTION_KEY].shape), (20,))
        np.testing.assert_allclose(sample[STATE_KEY][[0, 10]], [0.14, 5.14], atol=1e-6)
        np.testing.assert_allclose(sample[STATE_KEY][[2, 12]], [0.0, 0.0], atol=1e-6)
        pose_cols = [*range(0, 9), *range(10, 19)]
        np.testing.assert_allclose(sample[ACTION_KEY].numpy()[pose_cols], next_sample[STATE_KEY].numpy()[pose_cols], atol=1e-6)
        np.testing.assert_allclose(last_sample[ACTION_KEY].numpy()[pose_cols], last_sample[STATE_KEY].numpy()[pose_cols], atol=1e-6)
        self.assertIn(float(sample[ACTION_KEY].numpy()[9]), (0.0, 1.0))
        self.assertIn(float(sample[ACTION_KEY].numpy()[19]), (0.0, 1.0))
        if find_spec('g2_policy_protocol') is not None:
            from g2_policy_protocol.contracts.dataset import G2
            from g2_policy_protocol.processing.geometry import rotation_to_matrix

            self.assertEqual(tuple(G2.pose.names), tuple(POSE_NAMES))
            restored_left = rotation_to_matrix(sample[STATE_KEY].numpy()[3:9], 'rot6d')
            np.testing.assert_allclose(restored_left, _rotation_from_rot6d(sample[STATE_KEY].numpy()[3:9]), atol=1e-6)
        for camera in CAMERAS.values():
            np.testing.assert_allclose(sample[camera].mean(), 70 / 255, atol=5 / 255)
        provenance = json.loads((output / 'meta/umi_export.json').read_text())
        self.assertEqual(provenance['schema_version'], 2)
        self.assertEqual(provenance['schema_id'], 'g2_lerobot_keys_v3')
        self.assertEqual(provenance['pose_frame'], 'world')
        self.assertEqual(provenance['pose_semantics'], 'flange')
        self.assertEqual(provenance['gripper_filter'], 'median_3')
        self.assertEqual(provenance['gripper_state_representation'], 'continuous_0_1')
        self.assertEqual(provenance['gripper_action_representation'], 'binary_0_1')
        from umi.config import operational_settings as settings

        expected_threshold = settings.values('export')['gripper_action_close_threshold']
        self.assertEqual(provenance['gripper_action_close_threshold'], expected_threshold)
        self.assertEqual(provenance['action_shift_frames'], 1)
        self.assertEqual(provenance['episodes'][0]['pose_frame'], 'world')
        self.assertEqual(provenance['episodes'][0]['coordinates']['frame_id'], 'poster:take_001')
        self.assertEqual(provenance['episodes'][0]['gripper']['left']['action_close_threshold'], expected_threshold)
        self.assertEqual(
            provenance['episodes'][1]['video_rows'], {'left': [0, 1, 1, 2, 2, 3], 'right': [0, 0, 1, 1, 2, 2]}
        )

    def test_default_export_output_task_aggregation_and_show_config(self):
        import io
        from contextlib import redirect_stdout
        from umi.apps import export as export_cli
        from umi.export import resolve_default_export_targets

        task_dir = self.root / 'takes' / 'test_shelf'
        batch_dir = task_dir / '20261109_002'
        batch_dir.mkdir(parents=True)
        take_dir = write_take(batch_dir)
        out_root = self.root / 'datasets'

        # 单批次、单 take 或任务目录统一推导为 (datasets/<任务名>, [task_dir])
        expected = [(out_root / 'test_shelf', [task_dir.resolve()])]
        self.assertEqual(resolve_default_export_targets([batch_dir], out_root), expected)
        self.assertEqual(resolve_default_export_targets([take_dir], out_root), expected)
        self.assertEqual(resolve_default_export_targets([take_dir / 'results'], out_root), expected)
        self.assertEqual(resolve_default_export_targets([task_dir], out_root), expected)

        second_batch = task_dir / '20261110_001'
        second_batch.mkdir(parents=True)
        (second_batch / 'collection.yaml').write_text('schema_version: 2\n', encoding='utf-8')
        self.assertEqual(resolve_default_export_targets([batch_dir, second_batch], out_root), expected)

        other_task = self.root / 'takes' / 'other_task'
        other_batch = other_task / '20261111_001'
        other_batch.mkdir(parents=True)
        (other_batch / 'collection.yaml').write_text('schema_version: 2\n', encoding='utf-8')
        self.assertEqual(
            resolve_default_export_targets([batch_dir, other_batch], out_root),
            [
                (out_root / 'test_shelf', [task_dir.resolve()]),
                (out_root / 'other_task', [other_task.resolve()]),
            ],
        )

        with redirect_stdout(io.StringIO()) as stdout_buf:
            self.assertEqual(
                export_cli.main([
                    str(batch_dir), '--show-config', '--fps', '15', '--image-size', '224',
                    '--gripper-action-close-threshold', '0.2', '--action-shift-frames', '3',
                ]),
                0,
            )
        report = json.loads(stdout_buf.getvalue())
        self.assertEqual(report['program'], 'umi-export')
        self.assertEqual(report['effective']['fps'], 15)
        self.assertEqual(report['effective']['gripper_action_close_threshold'], 0.2)
        self.assertEqual(report['effective']['action_shift_frames'], 3)
        self.assertEqual(report['effective']['image_size_px'], 224)
        self.assertTrue(report['effective']['output'].endswith('datasets/test_shelf'))
        self.assertNotIn('repo_id', report['effective'])
        self.assertEqual(report['configuration']['origins']['fps'], 'command_line:--fps')
        self.assertEqual(report['configuration']['origins']['action_shift_frames'], 'command_line:--action-shift-frames')
        self.assertEqual(report['configuration']['origins']['image_size_px'], 'command_line:--image-size')

        with self.assertRaisesRegex(ValueError, '输入路径不存在'):
            resolve_default_export_targets([self.root / 'missing'], out_root)

        take_two = write_take(second_batch, 'take_002')
        (second_batch / 'take_003').mkdir()
        sources, skipped = discover_results([task_dir])
        self.assertEqual([pub for pub, _ in sources], [take_dir / 'results', take_two / 'results'])
        self.assertEqual(skipped, (second_batch / 'take_003',))
        with self.assertRaisesRegex(ValueError, '重复输入'):
            discover_results([task_dir, batch_dir])

    @unittest.skipUnless(find_spec('lerobot'), '需要对应版本的 LeRobot 环境')
    def test_export_resized_images_v21(self):
        import os
        from unittest.mock import patch

        take = write_take(self.root, 'take_resize')
        output = self.root / 'exported_resized'
        with patch.dict(os.environ, {'HF_DATASETS_CACHE': str(self.root / 'hf_cache')}):
            result = export_dataset(
                [take],
                output,
                fps=10,
                lerobot_version='v2.1',
                image_size=16,
                workers=1,
            )
            self.assertEqual(result.frames, 3)
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

            dataset = LeRobotDataset('local/exported_resized', root=output, video_backend='pyav')
            sample = dataset[0]
            for arm, camera in CAMERAS.items():
                self.assertEqual(tuple(sample[camera].shape), (3, 16, 16))
                self.assertEqual(tuple(dataset.meta.info['features'][camera]['shape']), (16, 16, 3))
                np.testing.assert_allclose(sample[camera].mean(), 20 / 255, atol=5 / 255)
        provenance = json.loads((output / 'meta/umi_export.json').read_text())
        self.assertEqual(provenance['image_size_px'], 16)

    @unittest.skipUnless(find_spec('lerobot'), '需要对应版本的 LeRobot 环境')
    def test_v21_custom_action_shift_frames(self):
        import os
        from unittest.mock import patch

        if find_spec('lerobot.common.datasets.lerobot_dataset') is None:
            self.skipTest('需要 LeRobot v2.1 环境')

        take = write_take(self.root, 'take_shift')
        output = self.root / 'exported_shift'
        with patch.dict(os.environ, {'HF_DATASETS_CACHE': str(self.root / 'hf_cache')}):
            result = export_dataset(
                [take],
                output,
                fps=20,
                lerobot_version='v2.1',
                action_shift_frames=2,
                workers=1,
            )
            self.assertEqual(result.frames, 6)
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

            dataset = LeRobotDataset('local/exported_shift', root=output, video_backend='pyav')
            pose_cols = [*range(0, 9), *range(10, 19)]
            states = np.stack([dataset[i][STATE_KEY].numpy() for i in range(6)])
            actions = np.stack([dataset[i][ACTION_KEY].numpy() for i in range(6)])
            np.testing.assert_allclose(actions[:-2, pose_cols], states[2:, pose_cols], atol=1e-6)
            np.testing.assert_allclose(actions[-2:, pose_cols], np.broadcast_to(states[-1, pose_cols], (2, len(pose_cols))), atol=1e-6)
        provenance = json.loads((output / 'meta/umi_export.json').read_text())
        self.assertEqual(provenance['action_shift_frames'], 2)

    def test_batch_discover_skips_stale_failed_attempt_and_rejects_legacy_poster_board(self):
        good = write_take(self.batch, 'take_001', arms=('right',))
        stale_failed = write_take(self.batch, 'take_002', arms=('right',))
        state_path = self.batch / '.pipeline/takes/take_002/state.json'
        state_path.write_text(json.dumps({
            'attempt': {'status': 'failed', 'run': '../.pipeline/takes/take_002/runs/failed_run'},
            'published_run': '../.pipeline/takes/take_002/runs/example',
        }))
        stale_mismatch = write_take(self.batch, 'take_003', arms=('right',))
        (self.batch / '.pipeline/takes/take_003/state.json').write_text(json.dumps({
            'attempt': {'status': 'ok', 'run': '../.pipeline/takes/take_003/runs/newer_run'},
            'published_run': '../.pipeline/takes/take_003/runs/example',
        }))

        sources, skipped = discover_results([self.batch])
        self.assertEqual([pub for pub, _ in sources], [good / 'results'])
        self.assertEqual(skipped, (stale_failed, stale_mismatch))

        # 直接传入 take / results / run 时同样会拦截已失效或失败的批次结果；
        # 独立（无状态记录的合成）结果中的旧版 +Y 朝海报外仍在加载阶段拦截。
        with self.assertRaisesRegex(ValueError, '已失效'):
            discover_results([stale_failed / 'results'])
        with self.assertRaisesRegex(ValueError, '已失效'):
            discover_results([stale_mismatch])

        legacy_manifest_path = good / 'results/take.json'
        legacy_manifest = json.loads(legacy_manifest_path.read_text())
        legacy_manifest['coordinates']['T_output_board'] = [
            [0.0, -1.0, 0.0, 0.75],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, -0.5],
            [0.0, 0.0, 0.0, 1.0],
        ]
        legacy_manifest_path.write_text(json.dumps(legacy_manifest))
        with self.assertRaisesRegex(ValueError, r'\+X 朝海报外'):
            load_episode(*discover_results([good / 'results'])[0][0], fps=20)

    def test_speed_capped_retiming_slows_only_fast_segments_and_cli_overrides(self):
        import io
        from contextlib import redirect_stdout
        from umi.apps import export as export_cli

        # 构造 3 秒双臂轨迹：0..1s 慢（0.05 m/s），1..2s 右手快（0.60 m/s），2..3s 慢（0.05 m/s）。
        times = np.linspace(0.0, 3.0, 91)
        x_right = np.where(
            times <= 1.0,
            0.05 * times,
            np.where(times <= 2.0, 0.05 + 0.60 * (times - 1.0), 0.65 + 0.05 * (times - 2.0)),
        )
        x_left = 0.05 * times
        ident_q = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(times), 1))
        grip = np.linspace(0.0, 1.0, len(times))
        valid = np.ones(len(times), dtype=bool)
        arms = {
            'left': ArmRecording(Path('/tmp/l.mp4'), (16, 16, 3), times, np.column_stack((x_left, np.zeros_like(times), np.zeros_like(times))), ident_q, grip, valid),
            'right': ArmRecording(Path('/tmp/r.mp4'), (16, 16, 3), times, np.column_stack((x_right, np.zeros_like(times), np.zeros_like(times))), ident_q, grip, valid),
        }

        sampled, meta = build_speed_capped_times(arms, 0.0, 3.0, fps=30, max_linear_speed_m_s=0.20, max_angular_speed_deg_s=60.0)
        self.assertIsNotNone(meta)
        self.assertEqual(meta['mode'], 'speed_capped')
        self.assertGreater(meta['duration_scale'], 1.5)
        self.assertLess(meta['duration_scale'], 2.2)
        self.assertTrue(np.all(np.diff(sampled) > 0))
        # 验证重采样后右手线速度被压到上限附近（允许平滑核轻微余量）。
        x_out = np.interp(sampled, times, x_right)
        v_out = np.abs(np.diff(x_out)) * 30.0
        self.assertLessEqual(float(v_out.max()), 0.22)
        # 慢速段首尾基本保持原速（约 0.05 m/s）。
        self.assertAlmostEqual(float(v_out[0]), 0.05, delta=0.01)
        self.assertAlmostEqual(float(v_out[-1]), 0.05, delta=0.01)

        # 全程低于上限时不拉伸。
        slow_only = {'left': arms['left']}
        sampled_slow, meta_slow = build_speed_capped_times(slow_only, 0.0, 3.0, fps=30, max_linear_speed_m_s=0.20)
        self.assertEqual(len(sampled_slow), 91)
        self.assertEqual(meta_slow['duration_scale'], 1.0)

        # load_episode 端到端透传及参数校验。
        take = write_take(self.batch, 'take_retime')
        results, _ = discover_results([take / 'results'])
        ep_raw = load_episode(*results[0], fps=30)
        ep_capped = load_episode(*results[0], fps=30, max_linear_speed_m_s=0.20, max_angular_speed_deg_s=60.0)
        self.assertNotIn('retiming', ep_raw.provenance)
        self.assertIn('retiming', ep_capped.provenance)
        self.assertGreater(len(ep_capped.state), len(ep_raw.state))
        with self.assertRaisesRegex(ValueError, 'max_linear_speed_m_s'):
            load_episode(*results[0], fps=30, max_linear_speed_m_s=0.0)
        with self.assertRaisesRegex(ValueError, 'max_angular_speed_deg_s'):
            load_episode(*results[0], fps=30, max_angular_speed_deg_s=-10.0)

        # CLI --max-linear-speed / --max-angular-speed=0 关闭语义。
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            self.assertEqual(
                export_cli.main([
                    '--show-config', '--max-linear-speed', '0.25', '--max-angular-speed', '0',
                ]),
                0,
            )
        report = json.loads(stdout_buf.getvalue())
        self.assertEqual(report['effective']['max_linear_speed_m_s'], 0.25)
        self.assertIsNone(report['effective']['max_angular_speed_deg_s'])
        self.assertEqual(report['configuration']['origins']['max_linear_speed_m_s'], 'command_line:--max-linear-speed')
        self.assertEqual(report['configuration']['origins']['max_angular_speed_deg_s'], 'command_line:--max-angular-speed')

    def test_default_incremental_target_validation_and_cli_forwarding(self):
        from unittest.mock import patch
        from umi.apps import export as export_cli
        from umi.export import validate_export_target
        from umi.export.dataset import ExportResult

        # 1. 不存在路径、已存在合法导出数据集与空目录均默认允许增量写入。
        missing = self.root / 'not_yet'
        validate_export_target(missing)

        existing_ds = self.root / 'existing_dataset'
        (existing_ds / 'meta').mkdir(parents=True)
        (existing_ds / 'meta/info.json').write_text('{}')
        validate_export_target(existing_ds)

        empty_dir = self.root / 'empty_dir'
        empty_dir.mkdir()
        validate_export_target(empty_dir)

        # 2. 非空无关目录与符号链接无条件拒绝覆盖。
        unrelated = self.root / 'unrelated_dir'
        unrelated.mkdir()
        (unrelated / 'notes.txt').write_text('keep me')
        with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
            validate_export_target(unrelated)

        link = self.root / 'link_ds'
        link.symlink_to(existing_ds)
        with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
            validate_export_target(link)

        # 3. umi-export CLI 透传 --full 并打印复用统计、任务指令、夹爪摘要与下游训练配置片段。
        import io
        from contextlib import redirect_stdout

        take = write_take(self.batch, 'take_full_cli')
        fake_result = ExportResult(
            existing_ds,
            2,
            20,
            (),
            instructions=('Pick up the drink and drop it into the basket.',),
            gripper_summary={
                'right': dict(
                    clipped_low_fraction=0.6,
                    continuous_fraction=0.3,
                    clipped_high_fraction=0.1,
                    distance_mm_p05=56.0,
                    distance_mm_p95=106.5,
                )
            },
            arms=('right',),
            reused_episodes=1,
        )
        with (
            patch.object(export_cli, '_run_export_with_cache', return_value=fake_result) as run_mock,
            redirect_stdout(io.StringIO()) as out_buf,
        ):
            self.assertEqual(export_cli.main([str(take / 'results'), '--output', str(existing_ds), '--full']), 0)
        self.assertTrue(run_mock.call_args.kwargs['full'])
        cli_out = out_buf.getvalue()
        self.assertIn('复用视频 1 个，新编码 1 个', cli_out)
        self.assertIn('任务指令（1 种）：', cli_out)
        self.assertIn('Pick up the drink and drop it into the basket.', cli_out)
        self.assertIn('夹爪 state（右手）：0 占 60.0% · 连续 (0,1) 占 30.0% · 1 占 10.0%', cli_out)
        self.assertIn('实测 P05–P95 56.0–106.5 mm', cli_out)
        self.assertIn('cameras: [hand_right_color]', cli_out)

    def test_excluded_takes_skipped_in_batch_and_rejected_when_explicit(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from umi.apps import export as export_cli
        from umi.export.dataset import ExportResult
        from umi.export.episode import discover_results_detailed
        from umi.store.exclusions import set_take_excluded

        take1 = write_take(self.batch, 'take_001')
        take2 = write_take(self.batch, 'take_002')
        set_take_excluded(self.batch, 'take_002', excluded=True, reason='废片')

        # 批次扫描自动跳过已排除的 take_002，并单独记录在 excluded 列表中
        sources, skipped, excluded = discover_results_detailed([self.batch])
        self.assertEqual([pub for pub, _ in sources], [take1 / 'results'])
        self.assertEqual(skipped, ())
        self.assertEqual(excluded, (take2,))
        compat_sources, compat_skipped = discover_results([self.batch])
        self.assertEqual(compat_sources, sources)
        self.assertEqual(compat_skipped, ())

        # 显式传入单个已排除 take（或其 results 目录）时明确报错提醒
        for target in (take2, take2 / 'results'):
            with self.assertRaisesRegex(ValueError, 'excluded_takes.json.*umi-view'):
                discover_results([target])

        # 全部排除时报错并说明已排除
        set_take_excluded(self.batch, 'take_001', excluded=True)
        with self.assertRaisesRegex(ValueError, '没有可导出的已发布 take.*已排除'):
            discover_results([self.batch])

        # 恢复有效后重新参与导出
        set_take_excluded(self.batch, 'take_001', excluded=False)
        set_take_excluded(self.batch, 'take_002', excluded=False)
        restored, _, restored_excluded = discover_results_detailed([self.batch])
        self.assertEqual([pub for pub, _ in restored], [take1 / 'results', take2 / 'results'])
        self.assertEqual(restored_excluded, ())

        # CLI 输出展示跳过已排除的 take 明细与汇总计数
        fake_result = ExportResult(self.root / 'out_excl', 1, 10, (), excluded=(take2,))
        with (
            patch.object(export_cli, '_run_export_with_cache', return_value=fake_result),
            redirect_stdout(io.StringIO()) as out_buf,
        ):
            self.assertEqual(export_cli.main([str(self.batch), '--output', str(self.root / 'out_excl')]), 0)
        cli_out = out_buf.getvalue()
        self.assertIn(f'跳过已排除的 take · {take2}', cli_out)
        self.assertIn('跳过已排除 1 个', cli_out)

    @unittest.skipUnless(find_spec('lerobot'), '需要对应版本的 LeRobot 环境')
    def test_incremental_update_reuses_mp4_and_preserves_old_on_failure(self):
        import os
        from unittest.mock import patch
        from umi.export import video as export_video

        if find_spec('lerobot.common.datasets.lerobot_dataset') is None:
            self.skipTest('需要 LeRobot v2.1 环境')

        take1 = write_take(self.root, 'take_inc_1', arms=('right',))
        take2 = write_take(self.root, 'take_inc_2', arms=('right',), instruction='Pick second')
        output = self.root / 'exported_incremental'
        with patch.dict(os.environ, {'HF_DATASETS_CACHE': str(self.root / 'hf_cache')}):
            first = export_dataset([take1], output, fps=10, workers=1)
            self.assertEqual((first.episodes, first.reused_episodes, first.frames), (1, 0, 3))
            marker = output / 'meta/old_marker.txt'
            marker.write_text('old')

            # 中途校验失败时，保留原目录完好无损。
            with patch('umi.export.dataset._verify_exported_dataset', side_effect=RuntimeError('boom')):
                with self.assertRaisesRegex(RuntimeError, 'boom'):
                    export_dataset([take1, take2], output, fps=10, workers=1)
            self.assertTrue(marker.is_file())

            # 增量添加 take2：take1 直接复用历史 MP4（不重跑编码器），仅对 take2 调用 1 次编码。
            with patch.object(
                export_video, 'encode_arm_video_and_stats', wraps=export_video.encode_arm_video_and_stats
            ) as encode_spy:
                second = export_dataset([take1, take2], output, fps=10, workers=1)
            self.assertEqual((second.episodes, second.reused_episodes, second.frames), (2, 1, 6))
            self.assertEqual(encode_spy.call_count, 1)
            self.assertFalse(marker.exists())

            # full=True 强制跳过缓存全量重编码。
            with patch.object(
                export_video, 'encode_arm_video_and_stats', wraps=export_video.encode_arm_video_and_stats
            ) as full_spy:
                third = export_dataset([take1, take2], output, fps=10, workers=1, full=True)
            self.assertEqual((third.episodes, third.reused_episodes), (2, 0))
            self.assertEqual(full_spy.call_count, 2)

    def test_nvenc_worker_pool_shards_gpus_round_robin(self):
        import multiprocessing
        from unittest.mock import patch
        from umi.export import video as export_video
        from umi.perception.video import hwaccel

        mp_ctx = multiprocessing.get_context('spawn')
        with patch.object(hwaccel, 'use_pyav_nvenc', return_value=True), patch.object(
            hwaccel, 'nvidia_gpu_count', return_value=4
        ):
            with export_video.nvenc_worker_pool_kwargs(16, mp_ctx) as kwargs:
                self.assertIn('initializer', kwargs)
                gpu_queue = kwargs['initargs'][0]
                assigned = []
                for _ in range(16):
                    export_video.init_nvenc_worker(gpu_queue)
                    assigned.append(export_video._WORKER_GPU_INDEX)
                self.assertEqual(assigned, [0, 1, 2, 3] * 4)
        export_video._WORKER_GPU_INDEX = None

        with patch.object(hwaccel, 'use_pyav_nvenc', return_value=True), patch.object(
            hwaccel, 'nvidia_gpu_count', return_value=1
        ):
            with export_video.nvenc_worker_pool_kwargs(16, mp_ctx) as kwargs:
                self.assertEqual(kwargs, {})

    def test_multi_task_batch_export_without_output_and_partial_failure(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from unittest.mock import patch
        from umi.apps import export as export_cli
        from umi.config import operational_settings as settings
        from umi.export import resolve_default_export_targets
        from umi.export.dataset import ExportResult

        task_a = self.root / 'takes' / 'task_alpha'
        batch_a1 = task_a / '20261209_001'
        batch_a2 = task_a / '20261210_001'
        batch_a1.mkdir(parents=True)
        batch_a2.mkdir(parents=True)
        (batch_a1 / 'collection.yaml').write_text('schema_version: 2\n', encoding='utf-8')
        (batch_a2 / 'collection.yaml').write_text('schema_version: 2\n', encoding='utf-8')

        task_b = self.root / 'takes' / 'task_beta'
        batch_b1 = task_b / '20261211_001'
        batch_b1.mkdir(parents=True)
        (batch_b1 / 'collection.yaml').write_text('schema_version: 2\n', encoding='utf-8')

        out_root = self.root / 'datasets'
        targets = resolve_default_export_targets([batch_a1, batch_b1, batch_a2], out_root)
        self.assertEqual(
            targets,
            [
                (out_root / 'task_alpha', [task_a.resolve()]),
                (out_root / 'task_beta', [task_b.resolve()]),
            ],
        )

        # 同名但路径不同的任务目录拒绝隐式推导，避免互相覆盖
        dup_batch = self.root / 'other_tasks' / 'task_alpha' / '20261212_001'
        dup_batch.mkdir(parents=True)
        (dup_batch / 'collection.yaml').write_text('schema_version: 2\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '同名'):
            resolve_default_export_targets([batch_a1, dup_batch], out_root)

        # --show-config 传入多个任务时输出 outputs 列表
        with (
            patch.object(settings, 'resolve_datasets_root', return_value=out_root),
            redirect_stdout(io.StringIO()) as show_buf,
        ):
            self.assertEqual(export_cli.main([str(task_a), str(task_b), '--show-config']), 0)
        report = json.loads(show_buf.getvalue())
        self.assertEqual(
            report['effective']['outputs'],
            [str(out_root / 'task_alpha'), str(out_root / 'task_beta')],
        )
        self.assertNotIn('output', report['effective'])

        # 省略 --output 时按任务分别增量导出，并在末尾给出多数据源训练配置
        def fake_run(inputs, output, **_kwargs):
            return ExportResult(
                output=output,
                episodes=3 if output.name == 'task_alpha' else 2,
                frames=30 if output.name == 'task_alpha' else 20,
                skipped=(),
                instructions=(f'instruction for {output.name}',),
                arms=('right',),
                reused_episodes=1 if output.name == 'task_alpha' else 0,
            )

        with (
            patch.object(settings, 'resolve_datasets_root', return_value=out_root),
            patch.object(export_cli, '_run_export_with_cache', side_effect=fake_run) as run_mock,
            redirect_stdout(io.StringIO()) as out_buf,
        ):
            self.assertEqual(export_cli.main([str(batch_a1), str(batch_b1)]), 0)
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(run_mock.call_args_list[0].args, ([task_a.resolve()], out_root / 'task_alpha'))
        self.assertEqual(run_mock.call_args_list[1].args, ([task_b.resolve()], out_root / 'task_beta'))
        batch_out = out_buf.getvalue()
        self.assertIn('提示：未指定 --output，已自动聚合任务全部批次', batch_out)
        self.assertIn('[1/2] 导出任务 task_alpha', batch_out)
        self.assertIn('[2/2] 导出任务 task_beta', batch_out)
        self.assertIn('批量导出完成：成功 2/2 个任务 · 共 5 个 episode（复用视频 1 个，新编码 4 个） · 50 帧', batch_out)
        self.assertIn('sources:', batch_out)
        self.assertIn(f'- {out_root / "task_alpha"}', batch_out)
        self.assertIn(f'- {out_root / "task_beta"}', batch_out)

        # 混手别多任务批量导出时，明确提醒不可跨手别混训并按手别分组打印配置
        def mixed_arm_run(inputs, output, **_kwargs):
            return ExportResult(
                output=output,
                episodes=2,
                frames=20,
                skipped=(),
                instructions=(f'instruction for {output.name}',),
                arms=('right',) if output.name == 'task_alpha' else ('left',),
            )

        with (
            patch.object(settings, 'resolve_datasets_root', return_value=out_root),
            patch.object(export_cli, '_run_export_with_cache', side_effect=mixed_arm_run),
            redirect_stdout(io.StringIO()) as mixed_buf,
        ):
            self.assertEqual(export_cli.main([str(task_a), str(task_b)]), 0)
        mixed_out = mixed_buf.getvalue()
        self.assertNotIn('提示：未指定 --output，已自动聚合任务全部批次', mixed_out)
        self.assertIn('包含不同手别，训练不可跨手别混用；已按手别分组列出配置', mixed_out)
        self.assertIn('[右手]', mixed_out)
        self.assertIn('[左手]', mixed_out)
        self.assertIn('cameras: [hand_right_color]', mixed_out)
        self.assertIn('cameras: [hand_left_color]', mixed_out)

        # 显式传入 --output 时仍合并导出到单一目录
        merged_dir = out_root / 'merged_ab'
        with (
            patch.object(settings, 'resolve_datasets_root', return_value=out_root),
            patch.object(export_cli, '_run_export_with_cache', side_effect=fake_run) as merge_mock,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(export_cli.main([str(task_a), str(task_b), '--output', str(merged_dir)]), 0)
        self.assertEqual(merge_mock.call_count, 1)
        self.assertEqual(merge_mock.call_args.args, ([task_a, task_b], merged_dir))

        # 单个任务失败时继续导出其余任务，返回非零退出码并汇总失败数量
        def partial_fail(inputs, output, **_kwargs):
            if output.name == 'task_alpha':
                raise ValueError('没有可导出的已发布结果')
            return fake_run(inputs, output)

        with (
            patch.object(settings, 'resolve_datasets_root', return_value=out_root),
            patch.object(export_cli, '_run_export_with_cache', side_effect=partial_fail),
            redirect_stdout(io.StringIO()) as partial_out,
            redirect_stderr(io.StringIO()) as partial_err,
        ):
            self.assertEqual(export_cli.main([str(task_a), str(task_b)]), 1)
        self.assertIn('[task_alpha] 没有可导出的已发布结果', partial_err.getvalue())
        self.assertIn('成功 1/2 个任务 · 失败 1 个', partial_out.getvalue())

    def test_invalidation_and_instruction_edit_block_batch_and_direct_export(self):
        from umi.infra.files import write_yaml
        from umi.infra.provenance import file_hash
        from umi.store import layout, runs

        take = write_take(self.batch, 'take_001', arms=('right',))
        write_yaml(self.batch / 'collection.yaml', {
            'schema_version': 3,
            'capture': {'kit': 'k', 'arms': ['right'], 'instruction': '旧指令', 'mapping': {}, 'takes': {}},
        })
        manifest_path = self.batch / '.pipeline' / 'manifest.yaml'
        write_yaml(manifest_path, {'schema_version': 6, 'collection': 'collection.yaml'})
        take_yaml = self.batch / '.pipeline' / 'takes' / 'take_001' / 'take.yaml'
        write_yaml(take_yaml, {'schema_version': 5, 'recordings': {}})
        run_ref = '../.pipeline/takes/take_001/runs/example'
        state_path = self.batch / '.pipeline' / 'takes' / 'take_001' / 'state.json'

        def mark_solved():
            state_path.write_text(json.dumps({
                'attempt': {
                    'status': 'ok',
                    'run': run_ref,
                    'manifest_sha256': file_hash(take_yaml),
                    'batch_sha256': file_hash(manifest_path),
                    'take_configuration_sha256': layout.task_configuration_hash(take),
                },
                'published_run': run_ref,
            }))

        mark_solved()
        self.assertEqual(len(discover_results([self.batch])[0]), 1)
        self.assertEqual(len(discover_results([take])[0]), 1)
        self.assertEqual(len(discover_results([take / 'results'])[0]), 1)

        # 1. 原片清单失效后：显式记录 invalidated，整批和单条入口均拦截旧发布
        runs.invalidate_task_state(take)
        self.assertEqual(json.loads(state_path.read_text())['attempt']['status'], 'invalidated')
        with self.assertRaisesRegex(ValueError, '没有可导出的已发布 take'):
            discover_results([self.batch])
        with self.assertRaisesRegex(ValueError, '已失效'):
            discover_results([take])
        with self.assertRaisesRegex(ValueError, '已失效'):
            discover_results([take / 'results'])

        # 2. 重新求解恢复后可用；随后修改指令未重跑也应拦截
        mark_solved()
        self.assertEqual(len(discover_results([take])[0]), 1)
        write_yaml(self.batch / 'collection.yaml', {
            'schema_version': 3,
            'capture': {'kit': 'k', 'arms': ['right'], 'instruction': '新指令', 'mapping': {}, 'takes': {}},
        })
        with self.assertRaisesRegex(ValueError, '没有可导出的已发布 take'):
            discover_results([self.batch])
        with self.assertRaisesRegex(ValueError, '已变更'):
            discover_results([take / 'results'])

        # 3. 脱离批次的独立历史结果目录仍可按兼容规则读取
        standalone = self.root / 'standalone_results'
        import shutil
        shutil.copytree(take / 'results', standalone)
        self.assertEqual(len(discover_results([standalone])[0]), 1)

    def test_gripper_crossing_gap_records_provenance_and_optional_block(self):
        # 构造第 0 帧全开 (30mm -> 0.0)、第 1..12 帧缺失、第 13..15 帧全闭 (10mm -> 1.0)
        run = self.batch / '.pipeline/takes/take_gap/runs/example'
        published = run / 'published'
        evidence = run / 'evidence'
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / 'diagnostics.json').write_text('{}')
        take = self.batch / 'take_gap'
        take.mkdir()
        arm_dir = published / 'right'
        arm_dir.mkdir(parents=True)
        write_video(arm_dir / 'front.mp4', 16)
        with (arm_dir / 'trajectory.csv').open('w', newline='') as stream:
            rows = csv.writer(stream)
            rows.writerow(('row', *POSE_COLUMNS, 'tag_distance_mm', 'tag_distance_valid', 'tag_distance_source', 'gripper_closure'))
            q = Rotation.identity().as_quat()
            for idx in range(16):
                t = idx * 0.1
                valid = 1 if (idx == 0 or idx >= 13) else 0
                dist = 30.0 if idx == 0 else 10.0
                closure = 0.0 if idx == 0 else 1.0
                rows.writerow([
                    idx, f'{t:.9f}', 0.0, 0.0, 0.0, *q,
                    f'{dist:.6f}' if valid else '', valid, 'two_tags' if valid else 'missing',
                    f'{closure:.6f}' if valid else '',
                ])
        from umi.core.geometry import poster_plane_frame_transform
        manifest = dict(
            schema_version=TAKE_RESULT_VERSION,
            status='ok',
            instruction='gap',
            common_interval_s=[0.0, 1.5],
            arms={'right': 'right'},
            arm_results={'right': {'fusion': {'scene_map_priors_used': False, 'environment_poster': {'status': 'fused'}}}},
            flange_frames={'right': {'flange_link': 'arm_r_end_link', 'arm': 'right', 'status': 'MEASURED_HAND_EYE'}},
            assets=artifact_hashes(published, ('right',)),
            evidence_assets=artifact_hashes(evidence, ('diagnostics.json',)),
            kind='umi_take',
            task_name='shelf',
            routing={},
            coordinates={'backend': 'poster_vio', 'scope': 'task_poster', 'frame_id': 'poster:gap',
                         'axes': 'poster_plane', 'units': 'metres',
                         'T_output_board': poster_plane_frame_transform((1.0, 1.5)).tolist()},
            inputs={'cameras': {'right': {'serial': 'SERIAL_right'}}},
        )
        (published / 'take.json').write_text(json.dumps(manifest))
        (take / 'results').symlink_to(published, target_is_directory=True)
        pub, paths = discover_results([take / 'results'])[0][0]
        ep = load_episode(pub, paths, fps=20, gripper_action_close_threshold=0.25)
        diag = ep.provenance['gripper']['right']['diagnostics']
        self.assertEqual(diag['observed_valid_frames'], 4)
        self.assertEqual(diag['interpolated_frames'], 12)
        self.assertEqual(len(diag['crossing_gaps']), 1)
        self.assertEqual(diag['crossing_gaps'][0]['missing_frames'], 12)
        with self.assertRaisesRegex(ValueError, '跨越开闭阈值'):
            load_episode(pub, paths, fps=20, gripper_action_close_threshold=0.25, max_gripper_crossing_gap_frames=8)




