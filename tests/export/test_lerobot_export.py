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
from umi.export.episode import discover_results, load_episode
from umi.export.frames import G2_END_TO_TCP_Z_M, G2_OMNIPICKER_TCP_CONVENTION, IDENTITY_ARM_POSE
from umi.infra.provenance import artifact_hashes
from umi.store.task_results import TCP_COLUMNS


def write_video(path, count):
    with av.open(str(path), 'w') as video:
        stream = video.add_stream('mpeg4', rate=10)
        stream.width, stream.height, stream.pix_fmt = 32, 24, 'yuv420p'
        for index in range(count):
            pixels = np.full((24, 32, 3), 20 + index * 50, dtype=np.uint8)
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
    version=8,
    instruction='把盒子放到货架上',
    tcp_frames=None,
    poses_fn=None,
    tag_distances_fn=None,
    include_tag_columns=True,
    include_tag_report=True,
    close_threshold_mm=20.0,
    closed_mm=None,
    open_mm=None,
    evidence_threshold_mm=None,
    evidence_range_mm=None,
    kit_tag_json=None,
):
    take = batch / name
    take.mkdir()
    run = batch / '.pipeline/tasks' / name / 'runs/example'
    published = run / 'published'
    evidence = run / 'evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / 'diagnostics.json').write_text('{}')
    if evidence_threshold_mm is not None or evidence_range_mm is not None:
        for arm in arms:
            device_dir = evidence / 'devices' / f'SERIAL_{arm}'
            device_dir.mkdir(parents=True, exist_ok=True)
            payload = dict(
                tag_sizes_mm={'0': 6.0, '1': 6.0},
                close_threshold_mm=20.0 if evidence_threshold_mm is None else evidence_threshold_mm,
            )
            if evidence_range_mm is not None:
                payload['closed_mm'], payload['open_mm'] = evidence_range_mm
            (device_dir / 'tag_distance.json').write_text(json.dumps(payload))

    specs = {'left': (0.0, 0.0), 'right': (0.04, 5.0)}
    for arm in arms:
        offset, shift = specs[arm]
        directory = published / arm
        directory.mkdir(parents=True)
        write_video(directory / 'front.mp4', 3 if short_video and arm == 'right' else 4)
        with (directory / 'trajectory.csv').open('w', newline='') as stream:
            rows = csv.writer(stream)
            header = ('row', *TCP_COLUMNS)
            if include_tag_columns:
                header = (*header, 'tag_distance_mm', 'tag_distance_valid', 'tag_distance_source')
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
                    if tag_distances_fn is not None:
                        distance_mm, valid = tag_distances_fn(arm, index, time)
                    else:
                        distance_mm, valid = (30.0 - index * 5.0, True)
                    record.extend([
                        f'{distance_mm:.6f}' if valid else '',
                        int(valid),
                        'two_tags' if valid else 'missing',
                    ])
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
    default_tcp_frames = {
        arm: dict(
            convention=G2_OMNIPICKER_TCP_CONVENTION,
            origin='closed-fingertip contact midpoint',
            axes={'x': 'outer to inner', 'y': 'z cross x', 'z': 'body to fingertips'},
            handedness='right-handed',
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
        tcp_frames=default_tcp_frames if tcp_frames is None else tcp_frames,
        assets=artifact_hashes(published, tuple(arms)),
        evidence_assets=artifact_hashes(evidence, ('diagnostics.json',)),
        kind='umi_scene_episode',
        scene_name='shelf',
        routing={},
        coordinates=dict(backend='independent' if scope == 'local' else 'poster_vio', **frame),
        inputs=dict(cameras={arm: dict(serial=f'SERIAL_{arm}') for arm in arms}),
    )
    if include_tag_report:
        arm_report = dict(close_threshold_mm=close_threshold_mm)
        if closed_mm is not None:
            arm_report['closed_mm'] = closed_mm
        if open_mm is not None:
            arm_report['open_mm'] = open_mm
        manifest['tag_distance'] = {arm: dict(arm_report) for arm in arms}
    if kit_tag_json is not None:
        manifest['kit'] = dict(
            id='rig',
            arms={arm: dict(gripper=dict(tag_distance=str(kit_tag_json))) for arm in arms},
        )
    (published / 'episode.json').write_text(json.dumps(manifest))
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
        episode = load_episode(*results[0], fps=20, pose_target='tcp')
        self.assertEqual(episode.state.shape, (6, 20))
        self.assertEqual(episode.action.shape, (6, 20))
        self.assertEqual(episode.state.dtype, np.float32)
        self.assertEqual(episode.action.dtype, np.float32)

        np.testing.assert_allclose(episode.state[:, 0], np.arange(6) / 20 + 0.04, atol=1e-6)
        np.testing.assert_allclose(episode.state[:, 10] - episode.state[:, 0], 5, atol=1e-6)
        expected_rot = Rotation.from_euler('z', 0.14 * 180, degrees=True).as_matrix()
        expected_rot6d = np.concatenate((expected_rot[:, 0], expected_rot[:, 1]))
        np.testing.assert_allclose(episode.state[2, 3:9], expected_rot6d, atol=1e-6)

        # 默认 continuous 模式（回退 gripper.yaml 的 closed_mm=16.0, open_mm=34.0）：
        # tag_distance = 30 - 50 * (t - offset)，单调下降故 3 帧中值滤波不改变数值：
        # Left (offset=0.0): t=[0.04..0.29] -> d=[28.0, 25.5, 23.0, 20.5, 18.0, 15.5]
        # Right (offset=0.04): d=[30.0, 27.5, 25.0, 22.5, 20.0, 17.5]
        expected_left = np.clip((34.0 - np.array([28.0, 25.5, 23.0, 20.5, 18.0, 15.5])) / 18.0, 0.0, 1.0)
        expected_right = np.clip((34.0 - np.array([30.0, 27.5, 25.0, 22.5, 20.0, 17.5])) / 18.0, 0.0, 1.0)
        np.testing.assert_allclose(episode.state[:, 9], expected_left, atol=1e-6)
        np.testing.assert_allclose(episode.state[:, 19], expected_right, atol=1e-6)
        self.assertEqual(episode.provenance['gripper_mode'], 'continuous')
        self.assertEqual(episode.provenance['gripper']['left']['range_source'], 'default:hardware/grippers/gripper.yaml')

        # Pose columns shift forward by 1 frame and clamp the final frame; active gripper action is inferred binary 0/1.
        pose_cols = [*range(0, 9), *range(10, 19)]
        np.testing.assert_array_equal(episode.action[:-1, pose_cols], episode.state[1:, pose_cols])
        np.testing.assert_array_equal(episode.action[-1, pose_cols], episode.state[-1, pose_cols])
        self.assertTrue(set(episode.action[:, 9].tolist()).issubset({0.0, 1.0}))
        self.assertTrue(set(episode.action[:, 19].tolist()).issubset({0.0, 1.0}))
        np.testing.assert_array_equal(episode.action[:, 9], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(episode.action[:, 19], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

        # binary 兼容模式保持原有 0/1 行为（state 与 action 均按 close_threshold_mm 二值化且错 1 帧）。
        binary_episode = load_episode(*results[0], fps=20, pose_target='tcp', gripper_mode='binary')
        np.testing.assert_array_equal(binary_episode.state[:, 9], [0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(binary_episode.state[:, 19], [0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(binary_episode.action[:-1], binary_episode.state[1:])
        np.testing.assert_array_equal(binary_episode.action[-1], binary_episode.state[-1])
        self.assertEqual(binary_episode.provenance['gripper_mode'], 'binary')

        self.assertEqual(episode.provenance['pose_target'], 'tcp')
        self.assertEqual(episode.provenance['pose_frame'], 'world')
        self.assertEqual(episode.provenance['video_rows'], dict(left=[0, 1, 1, 2, 2, 3], right=[0, 0, 1, 1, 2, 2]))
        for arm, images in zip(CAMERAS, zip(*episode.images(), strict=True), strict=True):
            expected = 20 + np.asarray(episode.provenance['video_rows'][arm]) * 50
            np.testing.assert_allclose([image.mean() for image in images], expected, atol=4)

    def test_gripper_interpolation_and_valid_interval_shrinking_and_rejections(self):
        # Head gap on left (idx 0 invalid -> starts at t=0.10 s), tail gap on right (idx 3 invalid -> ends at t=0.24 s),
        # plus internal gap on right (idx 1 invalid -> interpolates linearly between (0.04, 30.0) and (0.24, 10.0)).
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
        episode = load_episode(*results[0], fps=20, pose_target='tcp')
        # Shrunk interval: [0.10, 0.24] at 20 Hz -> t = [0.10, 0.15, 0.20]
        self.assertEqual(episode.provenance['sampled_interval_s'], [0.1, 0.2])
        self.assertEqual(episode.state.shape, (3, 20))
        # Continuous [10, 30]: Left d=[25, 20, 15] -> [0.25, 0.5, 0.75]
        np.testing.assert_allclose(episode.state[:, 9], [0.25, 0.5, 0.75], atol=1e-6)
        # Right linear interp (0.04->30, 0.24->10 => 100 mm/s drop): d=[24, 19, 14] -> [0.3, 0.55, 0.8]
        np.testing.assert_allclose(episode.state[:, 19], [0.3, 0.55, 0.8], atol=1e-6)

        binary_episode = load_episode(*results[0], fps=20, pose_target='tcp', gripper_mode='binary')
        # Left: t=0.10 (25 -> 0), t=0.15 (20 -> <=20 -> 1), t=0.20 (15 -> 1)
        np.testing.assert_array_equal(binary_episode.state[:, 9], [0, 1, 1])
        # Right: t=0.10 -> 24 (>20 -> 0), t=0.15 -> 19 (<=20 -> 1), t=0.20 -> 14 (<=20 -> 1)
        np.testing.assert_array_equal(binary_episode.state[:, 19], [0, 1, 1])

        no_tag_cols = write_take(self.batch, 'take_002', include_tag_columns=False)
        with self.assertRaisesRegex(ValueError, '夹爪测距列'):
            load_episode(*discover_results([no_tag_cols / 'results'])[0][0], fps=20)

        all_invalid = write_take(self.batch, 'take_003', tag_distances_fn=lambda *_: (np.nan, False))
        with self.assertRaisesRegex(ValueError, '缺少有效的 tag_distance_mm'):
            load_episode(*discover_results([all_invalid / 'results'])[0][0], fps=20)

        no_threshold = write_take(self.batch, 'take_004', include_tag_report=False)
        with self.assertRaisesRegex(ValueError, 'close_threshold_mm'):
            load_episode(*discover_results([no_threshold / 'results'])[0][0], fps=20, gripper_mode='binary')

    def test_close_threshold_resolution_fallbacks(self):
        evidence_take = write_take(
            self.batch,
            'take_001',
            include_tag_report=False,
            evidence_threshold_mm=25.0,
        )
        ep_evidence = load_episode(
            *discover_results([evidence_take / 'results'])[0][0], fps=20, pose_target='tcp', gripper_mode='binary'
        )
        self.assertEqual(ep_evidence.provenance['gripper']['left']['close_threshold_mm'], 25.0)
        self.assertEqual(ep_evidence.provenance['gripper']['left']['threshold_source'], 'evidence:SERIAL_left')

        kit_json = self.root / 'tag_distance.json'
        kit_json.write_text(json.dumps(dict(tag_sizes_mm={'0': 6.0, '1': 6.0}, close_threshold_mm=18.0)))
        kit_take = write_take(self.batch, 'take_002', include_tag_report=False, kit_tag_json=kit_json)
        ep_kit = load_episode(
            *discover_results([kit_take / 'results'])[0][0], fps=20, pose_target='tcp', gripper_mode='binary'
        )
        self.assertEqual(ep_kit.provenance['gripper']['right']['close_threshold_mm'], 18.0)
        self.assertTrue(ep_kit.provenance['gripper']['right']['threshold_source'].startswith('kit:'))

    def test_continuous_gripper_median_filter_clipping_and_range_precedence(self):
        from umi.export import episode as episode_mod

        # 左手第 1 帧注入单帧毛刺 96.0 mm（其余均为 20.0 mm），3 帧中值滤波应将其完全抹平为 20.0 mm；
        # 右手测试单调变化与超界截断：idx 0 为 50.0 (>40 -> 0.0)，idx 3 为 10.0 (<20 -> 1.0)。
        def spiked_tags(arm, index, _t):
            if arm == 'left':
                return ([20.0, 96.0, 20.0, 20.0][index], True)
            return ([50.0, 35.0, 25.0, 10.0][index], True)

        take = write_take(
            self.batch,
            'take_spike',
            tag_distances_fn=spiked_tags,
            closed_mm=20.0,
            open_mm=40.0,
        )
        results, _ = discover_results([take / 'results'])
        # 10 Hz 采样网格 t = [0.04, 0.14, 0.24]：
        # Left 有效点 t=[0.0, 0.1, 0.2, 0.3], 滤波后=[20, 20, 20, 20] -> 全程 1.0
        # Right 有效点 t=[0.04, 0.14, 0.24, 0.34], 单调下降滤波后不变=[50, 35, 25, 10] -> [0.0, 0.25, 0.75]
        ep = load_episode(*results[0], fps=10, pose_target='tcp')
        np.testing.assert_allclose(ep.state[:, 9], [1.0, 1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(ep.state[:, 19], [0.0, 0.25, 0.75], atol=1e-6)
        self.assertEqual(ep.provenance['gripper']['left']['range_source'], 'episode.tag_distance')
        self.assertEqual(ep.provenance['gripper']['left']['filter'], 'median_3')

        # CLI 覆盖优先级最高（覆盖 episode.json 的 20..40）。
        ep_cli = load_episode(
            *results[0], fps=10, pose_target='tcp', gripper_closed_mm=15.0, gripper_open_mm=45.0
        )
        self.assertEqual(ep_cli.provenance['gripper']['left']['range_source'], 'command_line')
        self.assertEqual(ep_cli.provenance['gripper']['left']['closed_mm'], 15.0)
        self.assertEqual(ep_cli.provenance['gripper']['left']['open_mm'], 45.0)

        # evidence 回退优先级。
        ev_take = write_take(
            self.batch, 'take_ev', include_tag_report=False, evidence_range_mm=(16.0, 36.0)
        )
        ep_ev = load_episode(*discover_results([ev_take / 'results'])[0][0], fps=10, pose_target='tcp')
        self.assertEqual(ep_ev.provenance['gripper']['left']['closed_mm'], 16.0)
        self.assertEqual(ep_ev.provenance['gripper']['left']['open_mm'], 36.0)
        self.assertEqual(ep_ev.provenance['gripper']['left']['range_source'], 'evidence:SERIAL_left')

        # kit.tag_distance 回退优先级。
        kit_json = self.root / 'kit_range.json'
        kit_json.write_text(
            json.dumps(dict(tag_sizes_mm={'0': 6.0, '1': 6.0}, close_threshold_mm=20.0, closed_mm=18.0, open_mm=38.0))
        )
        kit_take = write_take(self.batch, 'take_kit', include_tag_report=False, kit_tag_json=kit_json)
        ep_kit = load_episode(*discover_results([kit_take / 'results'])[0][0], fps=10, pose_target='tcp')
        self.assertEqual(ep_kit.provenance['gripper']['right']['closed_mm'], 18.0)
        self.assertEqual(ep_kit.provenance['gripper']['right']['open_mm'], 38.0)
        self.assertTrue(ep_kit.provenance['gripper']['right']['range_source'].startswith('kit:'))

        # 旧批次缺失 closed_mm/open_mm 时回退读取默认 hardware/grippers/gripper.yaml；若默认文件也缺失则报错。
        legacy_take = write_take(self.batch, 'take_legacy', include_tag_report=False)
        ep_legacy = load_episode(*discover_results([legacy_take / 'results'])[0][0], fps=10, pose_target='tcp')
        self.assertEqual(ep_legacy.provenance['gripper']['left']['closed_mm'], 16.0)
        self.assertEqual(ep_legacy.provenance['gripper']['left']['open_mm'], 34.0)
        self.assertEqual(
            ep_legacy.provenance['gripper']['left']['range_source'], 'default:hardware/grippers/gripper.yaml'
        )
        missing_yaml = self.root / 'no_gripper.yaml'
        with patch.object(episode_mod, 'DEFAULT_GRIPPER_CONFIG', missing_yaml):
            with self.assertRaisesRegex(ValueError, 'closed_mm / open_mm'):
                load_episode(*discover_results([legacy_take / 'results'])[0][0], fps=10, pose_target='tcp')

        # 参数非法组合校验。
        with self.assertRaisesRegex(ValueError, '必须同时指定'):
            load_episode(*results[0], fps=10, gripper_closed_mm=16.0)
        with self.assertRaisesRegex(ValueError, 'binary 模式不支持'):
            load_episode(*results[0], fps=10, gripper_mode='binary', gripper_closed_mm=16.0, gripper_open_mm=36.0)
        with self.assertRaisesRegex(ValueError, '必须小于'):
            load_episode(*results[0], fps=10, gripper_closed_mm=40.0, gripper_open_mm=40.0)

    def test_continuous_action_inference_hysteresis_onset_lead_and_saturation(self):
        import io
        from contextlib import redirect_stderr
        from umi.export.dataset import _warn_saturated_grippers
        from umi.export.episode import infer_binary_gripper_action

        # 30 Hz 下：0..9 张开 (0.05) -> 10..16 平滑闭合至厚物停在 0.72 -> 17..24 稳态 0.72（含中间死区小抖动不误触）
        # -> 25..31 平滑松开至 0.05 -> 32..37 稳态 0.05。
        series = np.array(
            [0.05] * 10
            + [0.10, 0.20, 0.35, 0.50, 0.62, 0.70, 0.72]
            + [0.72, 0.71, 0.55, 0.52, 0.68, 0.72, 0.72, 0.72]  # 0.52 在死区 (0.4, 0.6) 内，不应触发张开
            + [0.65, 0.55, 0.45, 0.35, 0.22, 0.12, 0.05]
            + [0.05] * 6,
            dtype=float,
        )
        # lead_s=0.1 -> 3 frames before onset (close onset=9 -> trigger=6; open onset=24 -> trigger=21)
        action = infer_binary_gripper_action(series, fps=30, close_threshold=0.6, open_threshold=0.4, lead_s=0.1)
        self.assertEqual(set(action.tolist()), {0.0, 1.0})
        np.testing.assert_array_equal(action[:6], np.zeros(6))
        np.testing.assert_array_equal(action[6:21], np.ones(15))
        np.testing.assert_array_equal(action[21:], np.zeros(len(series) - 21))

        # lead_s=0.0 时在起跳点本身触发。
        action_zero_lead = infer_binary_gripper_action(series, fps=30, close_threshold=0.6, open_threshold=0.4, lead_s=0.0)
        np.testing.assert_array_equal(action_zero_lead[:9], np.zeros(9))
        np.testing.assert_array_equal(action_zero_lead[9:24], np.ones(15))
        np.testing.assert_array_equal(action_zero_lead[24:], np.zeros(len(series) - 24))

        # 全程死区内部不抛错，按中点决定稳态。
        np.testing.assert_array_equal(
            infer_binary_gripper_action(np.full(5, 0.45), fps=30, close_threshold=0.6, open_threshold=0.4, lead_s=0.1),
            np.zeros(5),
        )

        # 全程被截断为 1.0 时 diagnostics['saturated'] 为 True 且汇总告警打印实测 p1/p99。
        sat_take = write_take(
            self.batch,
            'take_sat',
            arms=('right',),
            tag_distances_fn=lambda _arm, idx, _t: (16.0 + idx * 5.0, True),  # 16..31 mm
            closed_mm=38.0,
            open_mm=43.0,
        )
        ep_sat = load_episode(*discover_results([sat_take / 'results'])[0][0], fps=10, pose_target='tcp')
        diag = ep_sat.provenance['gripper']['right']['diagnostics']
        self.assertTrue(diag['saturated'])
        self.assertEqual(diag['clipped_high_fraction'], 1.0)
        self.assertLess(diag['raw_p99_mm'], 32.0)
        with redirect_stderr(io.StringIO()) as err_buf:
            _warn_saturated_grippers([ep_sat.provenance])
        warning_text = err_buf.getvalue()
        self.assertIn('超过 95% 帧被截断为单一端值', warning_text)
        self.assertIn('38, 43', warning_text)

    def test_g2_flange_alignment_and_mirror_symmetry(self):
        r_tcp_l = Rotation.from_euler('xyz', [0.3, -0.4, 0.25]).as_matrix()
        p_tcp_l = np.array([0.42, 0.31, 0.95])
        mirror = np.diag([1.0, -1.0, 1.0])
        r_tcp_r = mirror @ r_tcp_l @ np.diag([-1.0, 1.0, 1.0])
        p_tcp_r = mirror @ p_tcp_l
        q_tcp_l = Rotation.from_matrix(r_tcp_l).as_quat()
        q_tcp_r = Rotation.from_matrix(r_tcp_r).as_quat()

        take = write_take(
            self.batch,
            poses_fn=lambda arm, _idx, _t: (p_tcp_l, q_tcp_l) if arm == 'left' else (p_tcp_r, q_tcp_r),
        )
        results, _ = discover_results([take / 'results'])
        episode = load_episode(*results[0], fps=20)
        self.assertEqual(episode.provenance['pose_target'], 'g2_flange')
        self.assertEqual(
            episode.provenance['pose_frame_alignment']['target_links'],
            {'left': 'arm_l_end_link', 'right': 'arm_r_end_link'},
        )

        # Verify exact flange poses reconstructed from 20-D rot6d columns.
        p_fl = episode.state[0, 0:3]
        r_fl = _rotation_from_rot6d(episode.state[0, 3:9])
        p_fr = episode.state[0, 10:13]
        r_fr = _rotation_from_rot6d(episode.state[0, 13:19])
        np.testing.assert_allclose(p_fl, p_tcp_l + r_tcp_l @ np.array([0.0, 0.0, -G2_END_TO_TCP_Z_M]), atol=1e-6)
        np.testing.assert_allclose(p_fr, p_tcp_r + r_tcp_r @ np.array([0.0, 0.0, -G2_END_TO_TCP_Z_M]), atol=1e-6)
        np.testing.assert_allclose(r_fl, r_tcp_l, atol=1e-6)
        np.testing.assert_allclose(r_fr, r_tcp_r @ np.diag([-1.0, -1.0, 1.0]), atol=1e-6)

        self.assertAlmostEqual(np.linalg.det(r_fl), 1.0, places=6)
        self.assertAlmostEqual(np.linalg.det(r_fr), 1.0, places=6)
        np.testing.assert_allclose(p_fr, mirror @ p_fl, atol=1e-6)
        np.testing.assert_allclose(r_fr, mirror @ r_fl @ np.diag([1.0, -1.0, 1.0]), atol=1e-6)

    def test_g2_flange_requires_matching_tcp_convention_and_cli_defaults(self):
        from umi.apps.export import build_parser

        parser = build_parser()
        default_args = parser.parse_args(['batch'])
        self.assertIsNone(default_args.output)
        self.assertIsNone(default_args.repo_id)
        self.assertIsNone(default_args.fps)
        self.assertIsNone(default_args.lerobot_version)
        self.assertIsNone(default_args.pose_target)
        self.assertIsNone(default_args.gripper_mode)
        self.assertIsNone(default_args.gripper_closed_mm)
        self.assertIsNone(default_args.gripper_open_mm)
        self.assertFalse(default_args.show_config)
        tcp_args = parser.parse_args([
            'batch', '--output', 'out', '--repo-id', 'local/test',
            '--pose-target', 'tcp', '--gripper-mode', 'binary',
        ])
        self.assertEqual(tcp_args.pose_target, 'tcp')
        self.assertEqual(tcp_args.gripper_mode, 'binary')

        missing_take = write_take(self.batch, 'take_002', tcp_frames={})
        results, _ = discover_results([missing_take / 'results'])
        with self.assertRaisesRegex(ValueError, 'tcp_frames.convention'):
            load_episode(*results[0], fps=20)
        self.assertEqual(load_episode(*results[0], fps=20, pose_target='tcp').provenance['pose_target'], 'tcp')

        wrong_take = write_take(
            self.batch,
            'take_003',
            tcp_frames={'left': {'convention': G2_OMNIPICKER_TCP_CONVENTION}, 'right': {'convention': 'other'}},
        )
        wrong_results, _ = discover_results([wrong_take / 'results'])
        with self.assertRaisesRegex(ValueError, 'right.*tcp_frames.convention'):
            load_episode(*wrong_results[0], fps=20)

    def test_supported_coordinate_versions_and_rejects_legacy_versions(self):
        take = write_take(self.batch, 'take_008', version=8)
        results, _ = discover_results([take / 'results'])
        loaded = load_episode(*results[0], fps=20)
        self.assertEqual(loaded.state.shape, (6, 20))
        self.assertEqual(loaded.action.shape, (6, 20))
        for legacy_version in (5, 6, 7):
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

    def test_existing_output_is_preserved(self):
        output = self.root / 'exports'
        output.mkdir()
        (output / 'existing').write_text('keep')
        with self.assertRaisesRegex(ValueError, '目标目录已存在'):
            export_dataset([self.batch], output, repo_id='local/test')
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
        np.testing.assert_allclose(episode.state[2, 12], -G2_END_TO_TCP_Z_M, atol=1e-6)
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
                export_dataset([dual_take / 'results', right_take / 'results'], self.root / 'mixed_out', repo_id='local/mixed')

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
            result = export_dataset([self.batch], output, repo_id='local/right_test', fps=20, workers=1)
            self.assertEqual((result.episodes, result.frames), (2, 12))
            dataset = LeRobotDataset(repo_id='local/right_test', root=output, video_backend='pyav')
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
                export_dataset([self.batch], output, repo_id='local/test', fps=20, **format_args)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob('.dataset.*')))

        extra_kwargs = {'workers': 2} if version == 'v2.1' else {}
        result = export_dataset([self.batch], output, repo_id='local/test', fps=20, **format_args, **extra_kwargs)
        self.assertEqual((result.episodes, result.frames), (2, 12))
        dataset = dataset_class(repo_id='local/test', root=output, video_backend='pyav')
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
        np.testing.assert_allclose(sample[STATE_KEY][[2, 12]], [-G2_END_TO_TCP_Z_M, -G2_END_TO_TCP_Z_M], atol=1e-6)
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
        self.assertEqual(provenance['pose_target'], 'g2_flange')
        self.assertEqual(provenance['gripper_mode'], 'continuous')
        self.assertEqual(provenance['gripper_filter'], 'median_3')
        self.assertEqual(provenance['gripper_state_representation'], 'continuous_0_1')
        self.assertEqual(provenance['gripper_action_representation'], 'binary_0_1')
        self.assertEqual(provenance['gripper_action_inference']['method'], 'hysteresis_onset_lead')
        self.assertEqual(provenance['action_shift_frames'], 1)
        self.assertEqual(provenance['episodes'][0]['pose_frame'], 'world')
        self.assertEqual(provenance['episodes'][0]['coordinates']['frame_id'], 'poster:take_001')
        self.assertEqual(provenance['episodes'][0]['gripper']['left']['closed_mm'], 16.0)
        self.assertEqual(provenance['episodes'][0]['gripper']['left']['open_mm'], 34.0)
        self.assertEqual(
            provenance['episodes'][1]['video_rows'], {'left': [0, 1, 1, 2, 2, 3], 'right': [0, 0, 1, 1, 2, 2]}
        )

    def test_default_export_output_and_show_config(self):
        import io
        from contextlib import redirect_stdout
        from umi.apps import export as export_cli
        from umi.export import default_export_output

        scene_dir = self.root / 'scenes' / 'test_shelf'
        batch_dir = scene_dir / '20261109_002'
        batch_dir.mkdir(parents=True)
        take_dir = write_take(batch_dir)
        out_root = self.root / 'exports'

        self.assertEqual(default_export_output([batch_dir], out_root), out_root / 'test_shelf_20261109_002')
        self.assertEqual(default_export_output([take_dir], out_root), out_root / 'test_shelf_20261109_002')
        self.assertEqual(default_export_output([take_dir / 'results'], out_root), out_root / 'test_shelf_20261109_002')
        self.assertEqual(default_export_output([scene_dir], out_root), out_root / 'test_shelf_20261109_002')

        second_batch = scene_dir / '20261110_001'
        second_batch.mkdir(parents=True)
        (second_batch / 'collection.yaml').write_text('schema_version: 2\n', encoding='utf-8')
        self.assertEqual(default_export_output([scene_dir], out_root), out_root / 'test_shelf')

        other_batch = self.root / 'scenes' / 'other_scene' / '20261111_001'
        other_batch.mkdir(parents=True)
        (other_batch / 'collection.yaml').write_text('schema_version: 2\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '多个场景'):
            default_export_output([batch_dir, other_batch], out_root)

        with redirect_stdout(io.StringIO()) as stdout_buf:
            self.assertEqual(
                export_cli.main([
                    str(batch_dir), '--show-config', '--fps', '15', '--image-size', '224',
                    '--gripper-closed-mm', '16', '--gripper-open-mm', '35',
                ]),
                0,
            )
        report = json.loads(stdout_buf.getvalue())
        self.assertEqual(report['program'], 'umi-export')
        self.assertEqual(report['effective']['fps'], 15)
        self.assertEqual(report['effective']['gripper_mode'], 'continuous')
        self.assertEqual(report['effective']['gripper_closed_mm'], 16.0)
        self.assertEqual(report['effective']['gripper_open_mm'], 35.0)
        self.assertEqual(report['effective']['image_size_px'], 224)
        self.assertEqual(report['effective']['output'].endswith('exports/test_shelf_20261109_002'), True)
        self.assertEqual(report['effective']['repo_id'], 'local/test_shelf_20261109_002')
        self.assertEqual(report['configuration']['origins']['fps'], 'command_line:--fps')
        self.assertEqual(report['configuration']['origins']['image_size_px'], 'command_line:--image-size')

        with self.assertRaisesRegex(ValueError, '输入路径不存在'):
            default_export_output([self.root / 'missing'], out_root)

        take_two = write_take(second_batch, 'take_002')
        (second_batch / 'take_003').mkdir()
        sources, skipped = discover_results([scene_dir])
        self.assertEqual([pub for pub, _ in sources], [take_dir / 'results', take_two / 'results'])
        self.assertEqual(skipped, (second_batch / 'take_003',))
        with self.assertRaisesRegex(ValueError, '重复输入'):
            discover_results([scene_dir, batch_dir])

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
                repo_id='local/resized',
                fps=10,
                lerobot_version='v2.1',
                image_size=16,
                workers=1,
            )
            self.assertEqual(result.frames, 3)
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

            dataset = LeRobotDataset('local/resized', root=output, video_backend='pyav')
            sample = dataset[0]
            for arm, camera in CAMERAS.items():
                self.assertEqual(tuple(sample[camera].shape), (3, 16, 16))
                self.assertEqual(tuple(dataset.meta.info['features'][camera]['shape']), (16, 16, 3))
                np.testing.assert_allclose(sample[camera].mean(), 20 / 255, atol=5 / 255)
        provenance = json.loads((output / 'meta/umi_export.json').read_text())
        self.assertEqual(provenance['image_size_px'], 16)

    def test_batch_discover_skips_stale_failed_attempt_and_rejects_legacy_poster_board(self):
        good = write_take(self.batch, 'take_001', arms=('right',))
        stale_failed = write_take(self.batch, 'take_002', arms=('right',))
        state_path = self.batch / '.pipeline/tasks/take_002/state.json'
        state_path.write_text(json.dumps({
            'attempt': {'status': 'failed', 'run': '../.pipeline/tasks/take_002/runs/failed_run'},
            'published_run': '../.pipeline/tasks/take_002/runs/example',
        }))
        stale_mismatch = write_take(self.batch, 'take_003', arms=('right',))
        (self.batch / '.pipeline/tasks/take_003/state.json').write_text(json.dumps({
            'attempt': {'status': 'ok', 'run': '../.pipeline/tasks/take_003/runs/newer_run'},
            'published_run': '../.pipeline/tasks/take_003/runs/example',
        }))

        sources, skipped = discover_results([self.batch])
        self.assertEqual([pub for pub, _ in sources], [good / 'results'])
        self.assertEqual(skipped, (stale_failed, stale_mismatch))

        # 旧版 +Y 朝海报外的 T_output_board 在加载阶段即被拦截。
        legacy_manifest_path = stale_failed / 'results/episode.json'
        legacy_manifest = json.loads(legacy_manifest_path.read_text())
        legacy_manifest['coordinates']['T_output_board'] = [
            [0.0, -1.0, 0.0, 0.75],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, -0.5],
            [0.0, 0.0, 0.0, 1.0],
        ]
        legacy_manifest_path.write_text(json.dumps(legacy_manifest))
        with self.assertRaisesRegex(ValueError, r'\+X 朝海报外'):
            load_episode(*discover_results([stale_failed / 'results'])[0][0], fps=20)


