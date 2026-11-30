"""场景结果到 LeRobot 的对齐和发布回归。"""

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

from umi.export.dataset import CAMERAS, STATE_KEY, export_dataset
from umi.export.episode import discover_results, load_episode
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


def write_take(batch, name='take_001', *, short_video=False, version=8, instruction='把盒子放到货架上'):
    take = batch / name
    take.mkdir()
    run = batch / '.pipeline/tasks' / name / 'runs/example'
    published = run / 'published'
    evidence = run / 'evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / 'diagnostics.json').write_text('{}')
    for arm, offset, shift in (('left', 0, 0), ('right', 0.04, 5)):
        directory = published / arm
        directory.mkdir(parents=True)
        write_video(directory / 'front.mp4', 3 if short_video and arm == 'right' else 4)
        with (directory / 'trajectory.csv').open('w', newline='') as stream:
            rows = csv.writer(stream)
            rows.writerow(('row', *TCP_COLUMNS))
            for index in range(4):
                time = index / 10 + offset
                q = Rotation.from_euler('z', time * 180, degrees=True).as_quat() * (-1) ** index
                rows.writerow((index, f'{time:.9f}', time + shift, 0, 0, *q))
    frame = dict(scope='task_poster', frame_id=f'poster:{name}', axes='board_layout', units='metres')
    fusion = dict(scene_map_priors_used=False, environment_poster=dict(status='fused'))
    manifest = dict(
        schema_version=version,
        status='ok',
        instruction=instruction,
        common_interval_s=[0.04, 0.30],
        arms=dict(left='left', right='right'),
        arm_results={arm: dict(fusion=fusion) for arm in CAMERAS},
        assets=artifact_hashes(published, ('left', 'right')),
        evidence_assets=artifact_hashes(evidence, ('diagnostics.json',)),
        kind='umi_scene_episode',
        scene_name='shelf',
        routing={},
        coordinates=dict(backend='poster_vio', **frame),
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

    def test_offset_interpolates_poses_and_selects_each_cameras_frames(self):
        take = write_take(self.batch)
        (self.batch / 'take_002').mkdir()
        results, skipped = discover_results([self.batch])
        self.assertEqual(skipped, (self.batch / 'take_002',))
        self.assertEqual(results[0][0], take / 'results')
        episode = load_episode(*results[0], fps=20)
        np.testing.assert_allclose(episode.state[:, 0], np.arange(6) / 20 + 0.04, atol=1e-6)
        np.testing.assert_allclose(episode.state[:, 7] - episode.state[:, 0], 5, atol=1e-6)
        np.testing.assert_allclose(
            episode.state[2, 3:7], Rotation.from_euler('z', 0.14 * 180, degrees=True).as_quat(), atol=1e-6
        )
        self.assertEqual(episode.provenance['video_rows'], dict(left=[0, 1, 1, 2, 2, 3], right=[0, 0, 1, 1, 2, 2]))
        for arm, images in zip(CAMERAS, zip(*episode.images(), strict=True), strict=True):
            expected = 20 + np.asarray(episode.provenance['video_rows'][arm]) * 50
            np.testing.assert_allclose([image.mean() for image in images], expected, atol=4)

    def test_supported_coordinate_versions_and_rejects_legacy_versions(self):
        for version in (7, 8):
            with self.subTest(version=version):
                take = write_take(self.batch, f'take_{version:03}', version=version)
                results, _ = discover_results([take / 'results'])
                self.assertEqual(load_episode(*results[0], fps=20).state.shape, (6, 14))
        for legacy_version in (5, 6):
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
        with patch.object(dataset_class, 'save_episode', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                export_dataset([self.batch], output, repo_id='local/test', fps=20, **format_args)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob('.dataset.*')))

        result = export_dataset([self.batch], output, repo_id='local/test', fps=20, **format_args)
        self.assertEqual((result.episodes, result.frames), (2, 12))
        dataset = dataset_class(repo_id='local/test', root=output, video_backend='pyav')
        self.assertEqual(json.loads((output / 'meta/info.json').read_text())['codebase_version'], version)
        self.assertEqual((dataset.num_episodes, len(dataset)), (2, 12))
        self.assertEqual(int(dataset[5]['episode_index']), 0)
        self.assertEqual(int(dataset[6]['episode_index']), 1)
        self.assertEqual(dataset[6]['task'], '拿起盒子')
        sample = dataset[2]
        self.assertEqual(sample['task'], '把盒子放到货架上')
        np.testing.assert_allclose(sample[STATE_KEY][[0, 7]], [0.14, 5.14], atol=1e-6)
        for camera in CAMERAS.values():
            np.testing.assert_allclose(sample[camera].mean(), 70 / 255, atol=5 / 255)
        provenance = json.loads((output / 'meta/umi_export.json').read_text())
        self.assertEqual(provenance['episodes'][0]['coordinates']['frame_id'], 'poster:take_001')
        self.assertEqual(
            provenance['episodes'][1]['video_rows'], {'left': [0, 1, 1, 2, 2, 3], 'right': [0, 0, 1, 1, 2, 2]}
        )
