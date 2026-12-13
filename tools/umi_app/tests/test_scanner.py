from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from umi.store.exclusions import set_take_excluded
from umi_app.scanner import DataRoots, WorkspaceScanner, validate_name

try:
    from .fixtures import make_batch
except ImportError:
    from fixtures import make_batch  # type: ignore[no-redef]


class ScannerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)
        self.roots = DataRoots.from_data_root(self.data)
        self.scanner = WorkspaceScanner(self.roots)

    def test_task_discovery_merges_raw_tasks_and_datasets(self):
        (self.data / 'raw' / 'only_raw').mkdir(parents=True)
        (self.data / 'datasets' / 'only_dataset').mkdir(parents=True)
        make_batch(self.data, 'solved', '20261201_001', {'take_001': {'status': 'ok', 'published': True}})
        (self.data / 'raw' / '.hidden').mkdir()
        self.assertEqual(self.scanner.task_ids(), ['only_dataset', 'only_raw', 'solved'])

    def test_raw_unarchived_estimate_uses_archived_original_names(self):
        make_batch(self.data, 'cup', '20261201_001', {'take_001': {'status': 'ok', 'published': True, 'raw_name': 'VID_A.insv'}})
        raw = self.data / 'raw' / 'cup'
        raw.mkdir(parents=True)
        for name in ('VID_A.insv', 'VID_B.insv', 'VID_B.LRV', '.VID_C.insv'):
            (raw / name).write_bytes(b'x')
        task = self.scanner.task('cup', include_takes=False)
        self.assertEqual((task['raw']['files'], task['raw']['unarchived']), (2, 1))
        self.assertEqual(task['next_step'], 'organize')

    def test_take_categories_attention_and_live_exclusion_overlay(self):
        batch = make_batch(self.data, 'cup', '20261201_001', {
            'take_001': {'status': 'skipped', 'published': True},
            'take_002': {'status': 'failed', 'reason': 'boom'},
            'take_003': {'status': 'ok', 'published': True, 'suspicious': ['夹爪无明显开合']},
            'take_004': {'status': 'ok', 'published': True,
                         'quality': {'tag_distance_passed': False, 'tag_distance_valid_fraction': 0.8}},
        })
        set_take_excluded(batch, 'take_001', excluded=True, reason='blurry')
        task = self.scanner.task('cup', include_takes=True)
        self.assertEqual(task['takes'], {'total': 4, 'succeeded': 2, 'local': 0, 'failed': 1, 'pending': 0,
                                         'excluded': 1, 'attention': 3})
        takes = {take['name']: take for take in task['batches'][0]['takes']}
        self.assertEqual(takes['take_001']['excluded_reason'], 'blurry')
        self.assertTrue(takes['take_003']['attention'])
        self.assertIsNotNone(takes['take_003']['recording_id'])
        self.assertIsNone(takes['take_002']['recording_id'])
        self.assertEqual(task['next_step'], 'solve')

    def test_unsolved_batch_lists_collection_takes_as_pending(self):
        make_batch(self.data, 'fresh', '20261201_001', {'take_001': {'status': 'ok'}, 'take_002': {'status': 'ok'}},
                   solved=False)
        task = self.scanner.task('fresh', include_takes=True)
        self.assertEqual(task['takes']['pending'], 2)
        self.assertEqual([take['status'] for take in task['batches'][0]['takes']], ['pending', 'pending'])

    def test_dataset_freshness_compares_published_manifests(self):
        batch = make_batch(self.data, 'cup', '20261201_001', {
            'take_001': {'status': 'ok', 'published': True},
            'take_002': {'status': 'ok', 'published': True},
        })
        self.assertEqual(self.scanner.task('cup', include_takes=False)['dataset']['state'], 'not_exported')
        manifests = [str((batch / name / 'results' / 'take.json').resolve()) for name in ('take_001', 'take_002')]
        meta = self.data / 'datasets' / 'cup' / 'meta' / 'umi_export.json'
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps({'arms': ['right'], 'fps': 30,
                                    'episodes': [{'manifest': path} for path in manifests]}), encoding='utf-8')
        task = self.scanner.task('cup', include_takes=True)
        self.assertEqual((task['dataset']['state'], task['next_step']), ('up_to_date', 'done'))
        self.assertIn('hand_right_color', task['openpi_snippet'])
        set_take_excluded(batch, 'take_002', excluded=True)
        dataset = self.scanner.task('cup', include_takes=False)['dataset']
        self.assertEqual((dataset['state'], dataset['to_add'], dataset['to_remove']), ('stale', 0, 1))

    def test_names_and_logs_reject_path_traversal(self):
        for bad in ('', '..', 'a/b', '.hidden', ' x', '-y', '--export'):
            with self.assertRaises(ValueError):
                validate_name(bad, '任务')
        (self.data / 'raw' / '--solve').mkdir(parents=True)
        self.assertNotIn('--solve', self.scanner.task_ids())
        make_batch(self.data, 'cup', '20261201_001', {'take_001': {'status': 'ok', 'published': True}})
        self.assertIn('log of take_001', self.scanner.take_log('cup', '20261201_001', 'take_001')['content'])
        with self.assertRaises(ValueError):
            self.scanner.take_log('cup', '..', 'take_001')
    def test_orphan_dataset_without_batches_is_not_offered_for_export(self):
        meta = self.data / 'datasets' / 'renamed' / 'meta' / 'umi_export.json'
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps({'arms': ['right'], 'episodes': [{'manifest': '/x/take.json'}]}), encoding='utf-8')
        task = self.scanner.task('renamed', include_takes=True)
        self.assertEqual((task['dataset']['state'], task['next_step'], task['dataset']['episodes']), ('orphan', 'orphan', 1))
        self.assertEqual(task['openpi_snippet'], '')
        overview = self.scanner.overview()
        self.assertEqual(overview['totals']['episodes'], 0)
        self.assertEqual(overview['totals']['tasks'], 0)
        self.assertEqual(overview['totals']['other_tasks'], 1)

    def test_task_summary_is_cached_until_files_change_or_invalidated(self):
        batch = make_batch(self.data, 'cup', '20261201_001', {'take_001': {'status': 'ok', 'published': True}})
        first = self.scanner.task('cup', include_takes=True)
        self.assertIs(self.scanner.task('cup', include_takes=True), first)
        set_take_excluded(batch, 'take_001', excluded=True)
        second = self.scanner.task('cup', include_takes=True)
        self.assertIsNot(second, first)
        self.assertEqual(second['takes']['excluded'], 1)
        self.scanner.invalidate()
        self.assertIsNot(self.scanner.task('cup', include_takes=True), second)

    def test_recursive_raw_discovery_no_exportable_corrupt_exclusions_and_param_diffs(self):
        # 1. DCIM 子目录递归发现与隐藏目录忽略
        nested = self.data / 'raw' / 'cup' / 'DCIM' / 'Camera01'
        nested.mkdir(parents=True)
        (nested / 'VID_nested.insv').write_bytes(b'x')
        (self.data / 'raw' / 'cup' / '.Trash').mkdir()
        (self.data / 'raw' / 'cup' / '.Trash' / 'VID_trash.insv').write_bytes(b'x')
        batch = make_batch(self.data, 'cup', '20261201_001', {'take_001': {'status': 'ok', 'published': True}})
        task = self.scanner.task('cup', include_takes=True)
        self.assertEqual((task['raw']['files'], task['raw']['unarchived']), (1, 1))

        # 2. 参数与当前 export.yaml 预设不一致时，样本与参数分开报告
        manifest_path = str((batch / 'take_001' / 'results' / 'take.json').resolve())
        meta = self.data / 'datasets' / 'cup' / 'meta' / 'umi_export.json'
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps({
            'schema_version': 2,
            'arms': ['right'],
            'fps': 15,
            'action_shift_frames': 0,
            'gripper_action_close_threshold': 0.25,
            'episodes': [{'manifest': manifest_path}],
        }), encoding='utf-8')
        nested_file = nested / 'VID_nested.insv'
        nested_file.unlink()
        self.scanner.invalidate()
        synced_with_diff = self.scanner.task('cup', include_takes=True)
        self.assertEqual(synced_with_diff['dataset']['state'], 'up_to_date')
        self.assertFalse(synced_with_diff['dataset']['params_match'])
        diff_keys = {item['key'] for item in synced_with_diff['dataset']['param_diffs']}
        self.assertTrue({'fps', 'action_shift_frames'}.issubset(diff_keys))

        # 3. 唯一导出 take 被排除 -> no_exportable 且禁用 OpenPI snippet
        set_take_excluded(batch, 'take_001', excluded=True)
        excluded_task = self.scanner.task('cup', include_takes=True)
        self.assertEqual((excluded_task['dataset']['state'], excluded_task['next_step']), ('no_exportable', 'no_exportable'))
        self.assertEqual(excluded_task['openpi_snippet'], '')

        # 4. excluded_takes.json 损坏 -> dataset state=error 且 next_step=error
        (batch / 'excluded_takes.json').write_text('{bad json', encoding='utf-8')
        self.scanner.invalidate()
        corrupt_task = self.scanner.task('cup', include_takes=True)
        self.assertEqual((corrupt_task['dataset']['state'], corrupt_task['next_step']), ('error', 'error'))
        self.assertEqual(corrupt_task['openpi_snippet'], '')


    def test_raw_subdirectory_change_invalidates_cache_and_refresh_bypasses(self):
        nested = self.data / 'raw' / 'cup' / 'DCIM' / 'Camera01'
        nested.mkdir(parents=True)
        (nested / 'VID_001.insv').write_bytes(b'1')
        first = self.scanner.task('cup', include_takes=False)
        self.assertEqual(first['raw']['files'], 1)
        # 在嵌套子目录新增原片（不改动 raw/cup 顶层 mtime），缓存签名应立即感知
        (nested / 'VID_002.insv').write_bytes(b'2')
        second = self.scanner.task('cup', include_takes=False)
        self.assertEqual(second['raw']['files'], 2)
        refreshed = self.scanner.overview(refresh=True)
        cup = next(item for item in refreshed['tasks'] if item['id'] == 'cup')
        self.assertEqual(cup['raw']['files'], 2)

if __name__ == '__main__':
    unittest.main()
