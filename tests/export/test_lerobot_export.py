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
    evidence_threshold_mm=None,
    kit_tag_json=None,
):
    take = batch / name
    take.mkdir()
    run = batch / '.pipeline/tasks' / name / 'runs/example'
    published = run / 'published'
    evidence = run / 'evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / 'diagnostics.json').write_text('{}')
    if evidence_threshold_mm is not None:
        for arm in arms:
            device_dir = evidence / 'devices' / f'SERIAL_{arm}'
            device_dir.mkdir(parents=True, exist_ok=True)
            (device_dir / 'tag_distance.json').write_text(
                json.dumps(dict(tag_sizes_mm={'0': 6.0, '1': 6.0}, close_threshold_mm=evidence_threshold_mm))
            )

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
        frame['T_output_board'] = np.eye(4).tolist()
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
        manifest['tag_distance'] = {arm: dict(close_threshold_mm=close_threshold_mm) for arm in arms}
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

        # tag_distance = 30 - 50 * (t - offset), threshold = 20.0:
        # Left (offset=0.0): valid at [0.04..0.29], crosses 20 mm at t = 0.20 s -> indices 0..3 open (0), 4..5 closed (1).
        # Right (offset=0.04): crosses 20 mm at t = 0.24 s -> indices 0..3 open (0), 4..5 closed (1).
        np.testing.assert_array_equal(episode.state[:, 9], [0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(episode.state[:, 19], [0, 0, 0, 0, 1, 1])

        # Action shifts forward by 1 frame and clamps the final frame.
        np.testing.assert_array_equal(episode.action[:-1], episode.state[1:])
        np.testing.assert_array_equal(episode.action[-1], episode.state[-1])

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

        take = write_take(self.batch, tag_distances_fn=custom_tags)
        results, _ = discover_results([take / 'results'])
        episode = load_episode(*results[0], fps=20, pose_target='tcp')
        # Shrunk interval: [0.10, 0.24] at 20 Hz -> t = [0.10, 0.15, 0.20]
        self.assertEqual(episode.provenance['sampled_interval_s'], [0.1, 0.2])
        self.assertEqual(episode.state.shape, (3, 20))
        # Left: t=0.10 (25 -> 0), t=0.15 (20 -> <=20 -> 1), t=0.20 (15 -> 1)
        np.testing.assert_array_equal(episode.state[:, 9], [0, 1, 1])
        # Right linear interp (0.04->30, 0.24->10 => 100 mm/s drop):
        # t=0.10 -> 24 (>20 -> 0), t=0.15 -> 19 (<=20 -> 1), t=0.20 -> 14 (<=20 -> 1)
        np.testing.assert_array_equal(episode.state[:, 19], [0, 1, 1])

        no_tag_cols = write_take(self.batch, 'take_002', include_tag_columns=False)
        with self.assertRaisesRegex(ValueError, '夹爪测距列'):
            load_episode(*discover_results([no_tag_cols / 'results'])[0][0], fps=20)

        all_invalid = write_take(self.batch, 'take_003', tag_distances_fn=lambda *_: (np.nan, False))
        with self.assertRaisesRegex(ValueError, '缺少有效的 tag_distance_mm'):
            load_episode(*discover_results([all_invalid / 'results'])[0][0], fps=20)

        no_threshold = write_take(self.batch, 'take_004', include_tag_report=False)
        with self.assertRaisesRegex(ValueError, 'close_threshold_mm'):
            load_episode(*discover_results([no_threshold / 'results'])[0][0], fps=20)

    def test_close_threshold_resolution_fallbacks(self):
        evidence_take = write_take(
            self.batch,
            'take_001',
            include_tag_report=False,
            evidence_threshold_mm=25.0,
        )
        ep_evidence = load_episode(*discover_results([evidence_take / 'results'])[0][0], fps=20, pose_target='tcp')
        self.assertEqual(ep_evidence.provenance['gripper']['left']['close_threshold_mm'], 25.0)
        self.assertEqual(ep_evidence.provenance['gripper']['left']['threshold_source'], 'evidence:SERIAL_left')

        kit_json = self.root / 'tag_distance.json'
        kit_json.write_text(json.dumps(dict(tag_sizes_mm={'0': 6.0, '1': 6.0}, close_threshold_mm=18.0)))
        kit_take = write_take(self.batch, 'take_002', include_tag_report=False, kit_tag_json=kit_json)
        ep_kit = load_episode(*discover_results([kit_take / 'results'])[0][0], fps=20, pose_target='tcp')
        self.assertEqual(ep_kit.provenance['gripper']['right']['close_threshold_mm'], 18.0)
        self.assertTrue(ep_kit.provenance['gripper']['right']['threshold_source'].startswith('kit:'))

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
        self.assertFalse(default_args.show_config)
        tcp_args = parser.parse_args(['batch', '--output', 'out', '--repo-id', 'local/test', '--pose-target', 'tcp'])
        self.assertEqual(tcp_args.pose_target, 'tcp')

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
        np.testing.assert_allclose(sample[ACTION_KEY].numpy(), next_sample[STATE_KEY].numpy(), atol=1e-6)
        np.testing.assert_allclose(last_sample[ACTION_KEY].numpy(), last_sample[STATE_KEY].numpy(), atol=1e-6)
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
        self.assertEqual(provenance['action_shift_frames'], 1)
        self.assertEqual(provenance['episodes'][0]['pose_frame'], 'world')
        self.assertEqual(provenance['episodes'][0]['coordinates']['frame_id'], 'poster:take_001')
        self.assertEqual(provenance['episodes'][0]['gripper']['left']['close_threshold_mm'], 20.0)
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
            self.assertEqual(export_cli.main([str(batch_dir), '--show-config', '--fps', '15', '--image-size', '224']), 0)
        report = json.loads(stdout_buf.getvalue())
        self.assertEqual(report['program'], 'umi-export')
        self.assertEqual(report['effective']['fps'], 15)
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


