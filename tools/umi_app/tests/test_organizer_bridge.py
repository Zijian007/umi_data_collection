from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from umi_app.organizer_bridge import build_preview, organize_command, organize_defaults
from umi_app.scanner import DataRoots

try:
    from .fixtures import write_yaml
except ImportError:
    from fixtures import write_yaml  # type: ignore[no-redef]

CLIPS = {
    'VID_20261201_100000_00_001.insv': ('RIGHT_SERIAL', 10.0),
    'VID_20261201_100100_00_002.insv': ('RIGHT_SERIAL', 12.0),
    'VID_20261201_100200_00_003.insv': ('OTHER_SERIAL', 9.0),
}


class OrganizerBridgeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / 'data'
        self.roots = DataRoots.from_data_root(self.data)
        kit = self.root / 'hardware/kits/single_right_test/kit.yaml'
        kit.parent.mkdir(parents=True)
        kit.write_text('arms:\n  right:\n    serial: RIGHT_SERIAL\n', encoding='utf-8')
        self.config = self.root / 'organize.yaml'
        write_yaml(self.config, {
            'task': {'id': 'demo', 'arm': 'right', 'instruction': 'Pick up the cup.'},
            'run': {'mode': 'auto', 'confirm': True},
            'paths': {'output_root': str(self.data), 'workspace': str(self.root / 'workspace'), 'kit': [str(kit)]},
        })
        raw = self.data / 'raw' / 'demo'
        raw.mkdir(parents=True)
        for name in CLIPS:
            (raw / name).write_bytes(name.encode())
        for target, fake in (('read_camera_serial', lambda path: CLIPS[path.name][0]),
                             ('probe_video', lambda path: (CLIPS[path.name][1], None))):
            patcher = mock.patch(f'insv_organizer.recordings.scanner.{target}', side_effect=fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_preview_plans_batches_and_reports_other_kit_without_writing(self):
        progress = []
        preview = build_preview(self.roots, 'demo', config_path=self.config,
                                progress=lambda done, total, message: progress.append((done, total)))
        self.assertTrue(preview['can_commit'], preview)
        self.assertEqual(preview['task']['arm'], 'right')
        self.assertEqual([batch['batch_id'] for batch in preview['batches']], ['20261201_001'])
        self.assertEqual(preview['batches'][0]['take_count'], 2)
        self.assertEqual(preview['warnings']['other_kit'][0]['serial'], 'OTHER_SERIAL')
        self.assertTrue(progress)
        self.assertFalse((self.data / 'tasks').exists(), '预览不得写入归档目录')
        self.assertEqual(preview['commit']['command'][1:], ['demo', '-y', '--arm=right'] if preview['commit']['arm']
                         else ['demo', '-y'])

    def test_new_task_requires_arm_and_instruction_and_defaults_report_history(self):
        (self.data / 'raw' / 'other').mkdir()
        with self.assertRaisesRegex(ValueError, '--arm'):
            build_preview(self.roots, 'other', config_path=self.config)
        defaults = organize_defaults(self.roots, 'demo', config_path=self.config)
        self.assertFalse(defaults['existing'])
        self.assertEqual(defaults['suggested'], {'arm': 'right', 'instruction': 'Pick up the cup.'})
        self.assertEqual([option['value'] for option in defaults['arm_options']], ['left', 'right', 'dual'])

    def test_web_mode_is_rejected_and_command_is_explicit(self):
        write_yaml(self.config, {**self._document(), 'run': {'mode': 'web', 'confirm': True}})
        with self.assertRaisesRegex(ValueError, 'run.mode'):
            build_preview(self.roots, 'demo', config_path=self.config)
        self.assertEqual(organize_command('t', arm='left', instruction='-Do it.')[1:],
                         ['t', '-y', '--arm=left', '--instruction=-Do it.'])

    def _document(self) -> dict:
        from ruamel.yaml import YAML

        return YAML(typ='safe').load(self.config.read_text(encoding='utf-8'))


    def test_preview_manager_marks_unexpected_exception_as_failed(self):
        from unittest import mock
        from umi_app.organizer_bridge import PreviewManager
        manager = PreviewManager(self.roots, is_organize_running=lambda: False, config_path=self.config)
        with mock.patch('umi_app.organizer_bridge._build_preview_bundle', side_effect=RuntimeError('boom')):
            started = manager.start('cup', arm='right', instruction='Pick')
            deadline = time.monotonic() + 5.0
            while manager.get(started['id'])['status'] == 'running' and time.monotonic() < deadline:
                time.sleep(0.02)
        final = manager.get(started['id'])
        self.assertEqual(final['status'], 'failed')
        self.assertIn('boom', final['error'])

if __name__ == '__main__':
    unittest.main()
