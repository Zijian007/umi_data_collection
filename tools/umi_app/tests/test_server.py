from __future__ import annotations

import json
import tempfile
import threading
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from umi_app import server as server_module
from umi_app.jobs import JobManager
from umi_app.scanner import DataRoots
from umi_app.server import WorkbenchApplication, WorkbenchServer

try:
    from .fixtures import make_batch
except ImportError:
    from fixtures import make_batch  # type: ignore[no-redef]


class ServerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.data = root / 'data'
        self.batch = make_batch(self.data, 'cup', '20261201_001', {
            'take_001': {'status': 'ok', 'published': True},
            'take_002': {'status': 'failed', 'reason': 'boom'},
        })
        fake = root / 'fake.sh'
        fake.write_text('#!/bin/sh\necho "[1/1] fake $*"\n', encoding='utf-8')
        fake.chmod(0o755)
        for name in ('SOLVE_SCRIPT', 'EXPORT_SCRIPT'):
            patcher = mock.patch.object(server_module, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.jobs = JobManager(root / 'cache', cwd=root)
        self.jobs.start()
        application = WorkbenchApplication(DataRoots.from_data_root(self.data), self.jobs, cache_dir=root / 'cache')
        self.server = WorkbenchServer(('127.0.0.1', 0), application)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.close)
        self.base = f'http://127.0.0.1:{self.server.server_port}'

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.jobs.shutdown(timeout=5)

    def request(self, path: str, payload: dict | None = None, *, origin: str | None = None) -> tuple[int, dict | str]:
        headers = {'Content-Type': 'application/json'}
        if origin:
            headers['Origin'] = origin
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(self.base + path, data=data, headers=headers, method='POST' if data else 'GET')
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                body = response.read().decode()
                status = response.status
                kind = response.headers.get('Content-Type', '')
        except urllib.error.HTTPError as error:
            body, status, kind = error.read().decode(), error.code, error.headers.get('Content-Type', '')
        return status, json.loads(body) if 'json' in kind else body

    def test_overview_task_detail_and_static_routes(self):
        status, overview = self.request('/api/workbench/overview')
        self.assertEqual(status, 200)
        self.assertEqual(overview['totals']['failed'], 1)
        status, task = self.request('/api/workbench/tasks/cup')
        self.assertEqual((status, task['batches'][0]['id']), (200, '20261201_001'))
        self.assertIn(self.request('/api/workbench/tasks/..%2Fetc')[0], (400, 404))
        self.assertEqual(self.request('/api/workbench/tasks/.hidden')[0], 400)
        status, html = self.request('/')
        self.assertIn('/static/app.mjs', html)
        status, viewer = self.request('/viewer/')
        self.assertIn('src="/viewer/app.mjs"', viewer)
        self.assertEqual(self.request('/static/../server.py')[0], 404)

    def test_exclusion_toggle_and_cross_origin_rejection(self):
        path = '/api/workbench/tasks/cup/batches/20261201_001/takes/take_001/exclusion'
        self.assertEqual(self.request(path, {'excluded': True}, origin='http://evil.example')[0], 403)
        status, result = self.request(path, {'excluded': True, 'reason': 'blurry'})
        self.assertEqual((status, result['excluded']), (200, True))
        self.assertIn('take_001', json.loads((self.batch / 'excluded_takes.json').read_text())['takes'])
        status, result = self.request(path, {'excluded': False})
        self.assertEqual((status, result['excluded']), (200, False))
        self.assertEqual(self.request(path.replace('take_001', 'take_999'), {'excluded': True})[0], 404)

    def test_enqueue_builds_real_commands_and_streams_log(self):
        status, body = self.request('/api/workbench/jobs', {'action': 'solve', 'targets': ['cup/20261201_001/take_002'],
                                                           'jobs': 2, 'force': True})
        self.assertEqual(status, 201, body)
        job = body['jobs'][0]
        self.assertEqual(job['command'][1:], [str(self.batch / 'take_002'), '--jobs', '2', '--force'])
        for bad in ({'action': 'solve', 'targets': ['missing']}, {'action': 'export', 'tasks': ['../x']},
                    {'action': 'train'}, {'action': 'export', 'tasks': ['cup'], 'then': ['solve']},
                    {'action': 'solve', 'targets': 'cup'}, {'action': 'solve', 'targets': ['cup'], 'jobs': 'abc'},
                    {'action': 'export', 'tasks': ['-y']},
                    {'action': 'organize', 'task': 'cup', 'instruction': ['not', 'text']},
                    {'action': 'organize', 'task': 'cup', 'arm': 'both'}):
            self.assertEqual(self.request('/api/workbench/jobs', bad)[0], 400, bad)
        with urllib.request.urlopen(f'{self.base}/api/workbench/jobs/{job["id"]}/stream', timeout=15) as response:
            stream = response.read().decode()
        self.assertIn('event: done', stream)
        self.assertIn('fake', stream)
        deadline = time.monotonic() + 5
        while self.jobs.get(job['id'])['status'] != 'succeeded' and time.monotonic() < deadline:
            time.sleep(0.05)
        status, detail = self.request('/api/workbench/jobs')
        self.assertEqual(next(item for item in detail['jobs'] if item['id'] == job['id'])['status'], 'succeeded')
        self.assertIn('[1/1] fake', self.jobs.read_log(job['id'])[0])
        status, body = self.request('/api/workbench/jobs', {'action': 'solve', 'targets': ['cup'], 'then': ['export']})
        self.assertEqual([job['kind'] for job in body['jobs']], ['solve', 'export'])
        self.assertEqual(body['jobs'][1]['command'][1:], ['cup'])

    def test_foreign_host_header_is_rejected_against_dns_rebinding(self):
        request = urllib.request.Request(self.base + '/api/workbench/overview', headers={'Host': 'evil.example:80'})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(caught.exception.code, 403)
        request = urllib.request.Request(self.base + '/api/workbench/overview',
                                         headers={'Host': f'localhost:{self.server.server_port}'})
        with urllib.request.urlopen(request, timeout=10) as response:
            self.assertEqual(response.status, 200)

    def test_non_finite_metrics_do_not_break_json_responses(self):
        summary = self.batch / '.pipeline' / 'summary.json'
        summary.write_text(summary.read_text().replace('1.4', 'NaN'))
        status, task = self.request('/api/workbench/tasks/cup')
        self.assertEqual(status, 200)
        self.assertIsNone(task['batches'][0]['takes'][0]['quality']['right']['poster_rms_px'])

    def test_take_log_and_settings(self):
        status, log = self.request('/api/workbench/tasks/cup/batches/20261201_001/takes/take_002/log')
        self.assertEqual((status, log['content']), (200, 'log of take_002\n'))
        status, report = self.request('/api/workbench/settings')
        self.assertEqual(status, 200)
        self.assertIn('app', report['operations'])
        self.assertEqual(report['roots']['data'], str(self.data.resolve()))

    def test_organize_enqueue_requires_fresh_preview_binding(self):
        raw_dir = self.data / 'raw' / 'cup'
        raw_dir.mkdir(parents=True)
        clip = raw_dir / 'VID_20261201_100000_00_001.insv'
        clip.write_bytes(b'original')
        kit = self.data.parent / 'hardware/kits/single_right_test/kit.yaml'
        kit.parent.mkdir(parents=True)
        kit.write_text('arms:\n  right:\n    serial: RIGHT_SERIAL\n', encoding='utf-8')
        cfg = self.data.parent / 'organize.yaml'
        cfg.write_text(
            f'task:\n  id: cup\n  arm: right\n  instruction: Pick\nrun:\n  mode: auto\n  confirm: true\n'
            f'paths:\n  output_root: {self.data}\n  workspace: {self.data.parent / "ws"}\n  kit: [{kit}]\n',
            encoding='utf-8',
        )
        app_obj = WorkbenchApplication(DataRoots.from_data_root(self.data), self.jobs,
                                       cache_dir=self.data.parent / 'cache', config_path=cfg)
        with (
            mock.patch('insv_organizer.recordings.scanner.read_camera_serial', return_value='RIGHT_SERIAL'),
            mock.patch('insv_organizer.recordings.scanner.probe_video', return_value=(12.0, None)),
        ):
            preview = app_obj.previews.start('cup', arm='right', instruction='Pick')
            deadline = time.monotonic() + 10
            while app_obj.previews.get(preview['id'])['status'] == 'running' and time.monotonic() < deadline:
                time.sleep(0.05)
            done = app_obj.previews.get(preview['id'])
            self.assertEqual(done['status'], 'done')
            preview_id = done['result']['preview_id']

            # 未传 preview_id 拒绝入队
            with self.assertRaisesRegex(ValueError, 'preview_id'):
                app_obj.enqueue({'action': 'organize', 'task': 'cup', 'arm': 'right'})

            # 预览后原片发生替换 / 新增时拒绝按旧预览入队
            clip.write_bytes(b'replaced-payload')
            with self.assertRaisesRegex(ValueError, '重新扫描预览'):
                app_obj.enqueue({'action': 'organize', 'task': 'cup', 'arm': 'right', 'preview_id': preview_id})


    def test_batch_exclusions_job_detail_and_negative_stream_offset(self):
        status, body = self.request(
            '/api/workbench/tasks/cup/exclusions',
            {'items': [{'batch': '20261201_001', 'take': 'take_001'}, {'batch': '20261201_001', 'take': 'take_002'}],
             'excluded': True, 'reason': '批量清理'},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body['count'], 2)
        status, task = self.request('/api/workbench/tasks/cup?refresh=1')
        self.assertEqual(status, 200)
        self.assertEqual(task['takes']['excluded'], 2)

        status, body = self.request(
            '/api/workbench/tasks/cup/exclusions',
            {'items': [{'batch': '20261201_001', 'take': 'take_001'}], 'excluded': False, 'reason': ''},
        )
        self.assertEqual((status, body['count']), (200, 1))

        created = self.jobs.enqueue([{'kind': 'solve', 'title': '求解 cup', 'tasks': ['cup'],
                                      'params': {}, 'command': [sys.executable, '-c', 'print("ok")']}])
        job_id = created[0]['id']
        status, detail = self.request(f'/api/workbench/jobs/{job_id}')
        self.assertEqual(status, 200)
        self.assertEqual(detail['job']['id'], job_id)
        self.assertEqual(len(detail['pipeline']), 1)

        status, _ = self.request('/api/workbench/jobs/999999')
        self.assertEqual(status, 404)

        status, err = self.request(f'/api/workbench/jobs/{job_id}/stream?offset=-5')
        self.assertEqual(status, 400)
        self.assertIn('offset', err['error'])

if __name__ == '__main__':
    unittest.main()
