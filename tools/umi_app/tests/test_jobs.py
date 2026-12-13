from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from umi_app import jobs as jobs_module
from umi_app.jobs import JobManager, clean_line, parse_progress, proc_identity

PY = sys.executable


def step(kind: str, code: str, title: str = 'step') -> dict:
    return {'kind': kind, 'title': title, 'tasks': ['demo'], 'params': {}, 'command': [PY, '-c', code]}


class JobManagerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name)
        self.manager = JobManager(self.cache, cwd=self.cache)
        self.addCleanup(self.manager.shutdown, timeout=5)

    def start(self):
        self.manager.start()
        self.addCleanup(self.manager.shutdown, timeout=5)

    def wait(self, job_id: int, statuses=('succeeded', 'partial', 'failed', 'cancelled'), timeout: float = 20.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.manager.get(job_id)
            if job['status'] in statuses:
                return job
            time.sleep(0.05)
        self.fail(f'job {job_id} stuck in {self.manager.get(job_id)["status"]}')

    def test_progress_parsing_and_line_cleaning(self):
        self.assertEqual(parse_progress('12:00 [求解][总进度] 45/104 · take_030 · 成功'), (45, 104))
        self.assertEqual(parse_progress('[3/10] take_003 · 500 帧'), (3, 10))
        self.assertIsNone(parse_progress('普通输出 1/0'))
        self.assertEqual(clean_line(b'\x1b[33;1mwarn\x1b[0m\r\n'), 'warn')
        self.assertEqual(clean_line(b'[1/3] a\r[2/3] b\n'), '[2/3] b')

    def test_pipeline_runs_in_order_and_logs_output(self):
        finished = []
        self.manager.add_listener(lambda job: finished.append((job['id'], job['status'])))
        self.start()
        created = self.manager.enqueue([step('organize', 'import os; print("[1/2] copy"); print("plain=" + os.environ["UMI_PLAIN_PROGRESS"])'),
                                        step('solve', 'print("[求解][总进度] 2/2 ok")'),
                                        step('export', 'print("export ok")')])
        self.assertEqual([job['depends_on'] for job in created], [None, created[0]['id'], created[1]['id']])
        final = self.wait(created[2]['id'])
        self.assertEqual(final['status'], 'succeeded')
        solve = self.manager.get(created[1]['id'])
        self.assertEqual((solve['progress_done'], solve['progress_total']), (2, 2))
        log, _ = self.manager.read_log(created[0]['id'])
        self.assertIn('[1/2] copy', log)
        self.assertIn('plain=1', log)
        self.assertIn('[作业结束] 退出码 0', log)
        deadline = time.monotonic() + 5  # 回调在状态落库之后执行
        while len(finished) < len(created) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(finished, [(job['id'], 'succeeded') for job in created])

    def test_solve_partial_failure_still_runs_export_but_failure_cascades(self):
        self.start()
        partial = self.manager.enqueue([step('solve', 'raise SystemExit(1)'), step('export', 'print(1)')])
        self.assertEqual(self.wait(partial[0]['id'])['status'], 'partial')
        self.assertEqual(self.wait(partial[1]['id'])['status'], 'succeeded')
        failed = self.manager.enqueue([step('organize', 'raise SystemExit(3)'), step('solve', 'print(1)'),
                                       step('export', 'print(1)')])
        self.assertEqual(self.wait(failed[0]['id'])['status'], 'failed')
        for job in failed[1:]:
            downstream = self.wait(job['id'])
            self.assertEqual(downstream['status'], 'cancelled')
            self.assertIn('前置作业', downstream['error'])

    def test_heavy_lane_is_serial_while_light_lane_runs_in_parallel(self):
        self.start()
        first = self.manager.enqueue([step('solve', 'import time; time.sleep(1.5)')])[0]
        second = self.manager.enqueue([step('solve', 'print(2)')])[0]
        export = self.manager.enqueue([step('export', 'print(3)')])[0]
        self.wait(first['id'], statuses=('running',))
        self.assertEqual(self.wait(export['id'])['status'], 'succeeded')
        self.assertEqual(self.manager.get(second['id'])['status'], 'queued')
        self.wait(second['id'])
        self.assertGreaterEqual(self.manager.get(second['id'])['started_at'], self.manager.get(first['id'])['finished_at'])

    def test_cancel_running_job_kills_process_group_and_retry_requeues_chain(self):
        original = jobs_module.CANCEL_ESCALATION_S
        jobs_module.CANCEL_ESCALATION_S = (0.5, 0.5)
        self.addCleanup(setattr, jobs_module, 'CANCEL_ESCALATION_S', original)
        self.start()
        created = self.manager.enqueue([step('solve', 'import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)'),
                                        step('export', 'print(1)')])
        self.wait(created[0]['id'], statuses=('running',))
        self.manager.cancel(created[0]['id'])
        self.assertEqual(self.wait(created[0]['id'], timeout=10)['status'], 'cancelled')
        self.assertEqual(self.wait(created[1]['id'])['status'], 'cancelled')
        queued = self.manager.enqueue([step('solve', 'print(1)')])
        retried = self.manager.retry(created[0]['id'])
        self.assertEqual([job['retry_of'] for job in retried], [created[0]['id'], created[1]['id']])
        self.assertEqual(retried[1]['depends_on'], retried[0]['id'])
        self.wait(queued[0]['id'])
        with self.assertRaises(ValueError):
            self.manager.retry(queued[0]['id'])

    def test_cancel_queued_job_and_recover_interrupted_running_jobs(self):
        created = self.manager.enqueue([step('solve', 'print(1)'), step('export', 'print(2)')])
        self.manager.cancel(created[0]['id'])
        self.assertEqual(self.manager.get(created[1]['id'])['status'], 'cancelled')
        orphan = self.manager.enqueue([step('solve', 'print(1)'), step('export', 'print(2)')])
        self.manager._db.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (orphan[0]['id'],))
        self.assertEqual(self.manager.recover(), 1)
        self.assertEqual(self.manager.get(orphan[0]['id'])['status'], 'failed')
        self.assertEqual(self.manager.get(orphan[1]['id'])['status'], 'cancelled')

    def test_cancel_kills_grandchildren_that_outlive_the_leader(self):
        original = jobs_module.CANCEL_ESCALATION_S
        jobs_module.CANCEL_ESCALATION_S = (0.5, 0.5)
        self.addCleanup(setattr, jobs_module, 'CANCEL_ESCALATION_S', original)
        pid_file = self.cache / 'grandchild.pid'
        grandchild = 'import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)'
        leader = (f'import subprocess, sys, time; p = subprocess.Popen([sys.executable, "-c", {grandchild!r}]); '
                  f'open({str(pid_file)!r}, "w").write(str(p.pid)); time.sleep(60)')
        self.start()
        job = self.manager.enqueue([step('solve', leader)])[0]
        deadline = time.monotonic() + 10
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        grandchild_pid = int(pid_file.read_text())
        time.sleep(0.3)  # 确保孙进程已安装 SIGINT 忽略
        self.manager.cancel(job['id'])
        self.assertEqual(self.wait(job['id'], timeout=10)['status'], 'cancelled')
        self.assertIsNone(proc_identity(grandchild_pid), '孙进程应随进程组一起被终止')

    def test_recover_kills_only_the_recorded_orphan_session(self):
        import subprocess

        survivor = subprocess.Popen([PY, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        self.addCleanup(survivor.kill)
        orphan = subprocess.Popen([PY, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        self.addCleanup(orphan.kill)
        time.sleep(0.2)
        jobs = self.manager.enqueue([step('solve', 'print(1)'), step('export', 'print(1)')])
        for job, process, start_shift in ((jobs[0], orphan, 0), (jobs[1], survivor, 10 ** 9)):
            # 启动时刻对不上（模拟 PID 已被复用）的会话不得被终止
            self.manager._db.execute("UPDATE jobs SET status = 'running', pid = ?, pid_start = ? WHERE id = ?",
                                     (process.pid, proc_identity(process.pid)[2] + start_shift, job['id']))
        self.assertEqual(self.manager.recover(), 2)
        self.assertIsNotNone(orphan.wait(timeout=10))
        self.assertIsNone(survivor.poll())

    def test_recover_prunes_old_finished_jobs_and_logs(self):
        with mock.patch.object(jobs_module, 'KEEP_FINISHED_JOBS', 2):
            created = [self.manager.enqueue([step('export', 'print(1)')])[0] for _ in range(4)]
            for job in created:
                Path(job['log_path']).write_text('x\n')
                self.manager._db.execute("UPDATE jobs SET status = 'succeeded' WHERE id = ?", (job['id'],))
            self.manager.recover()
        self.assertEqual([job['id'] for job in self.manager.list()], [created[3]['id'], created[2]['id']])
        self.assertFalse(Path(created[0]['log_path']).exists())

    def test_read_log_returns_whole_lines_and_tail_offset_skips_to_line_start(self):
        job = self.manager.enqueue([step('export', 'print(1)')])[0]
        Path(job['log_path']).write_bytes('第一行\n半行'.encode())
        text, offset = self.manager.read_log(job['id'], 0)
        self.assertEqual((text, offset), ('第一行\n', len('第一行\n'.encode())))
        self.assertEqual(self.manager.read_log(job['id'], offset), ('', offset))
        Path(job['log_path']).write_bytes(b'aaaa\nbbbb\ncccc\n')
        self.assertEqual(self.manager.tail_offset(job['id'], 8), 10)
        self.assertEqual(self.manager.tail_offset(job['id'], 100), 0)

    def test_invalid_steps_are_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.enqueue([])
        with self.assertRaises(ValueError):
            self.manager.enqueue([{**step('solve', ''), 'kind': 'train'}])

    def test_second_job_manager_on_same_cache_is_rejected_without_touching_running_job(self):
        marker = self.cache / 'ran.txt'
        self.start()
        running = self.manager.enqueue([step('solve', f'import time; time.sleep(0.4); open({str(marker)!r}, "w").write("ok")')])[0]
        self.wait(running['id'], statuses=('running',))
        with self.assertRaisesRegex(ValueError, '已有工作台实例'):
            JobManager(self.cache, cwd=self.cache)
        self.assertEqual(self.wait(running['id'])['status'], 'succeeded')
        self.assertEqual(marker.read_text(), 'ok')
        self.manager.shutdown(timeout=5)
        second = JobManager(self.cache, cwd=self.cache)
        self.addCleanup(second.shutdown, timeout=5)
        self.assertEqual(second.recover(), 0)

    def test_cancel_before_process_registration_prevents_subcommand_side_effects(self):
        import subprocess
        import threading

        marker = self.cache / 'side_effect.txt'
        entered = threading.Event()
        release = threading.Event()
        real_popen = subprocess.Popen

        def delayed_popen(*args, **kwargs):
            entered.set()
            release.wait(timeout=5)
            return real_popen(*args, **kwargs)

        self.start()
        with mock.patch.object(jobs_module.subprocess, 'Popen', side_effect=delayed_popen):
            job = self.manager.enqueue([step('export', f'import time; time.sleep(0.3); open({str(marker)!r}, "w").write("wrote")')])[0]
            self.assertTrue(entered.wait(timeout=5))
            cancelled = self.manager.cancel(job['id'])
            self.assertTrue(cancelled['cancel_requested'])
            release.set()
            final = self.wait(job['id'], timeout=10)
        self.assertEqual(final['status'], 'cancelled')
        self.assertFalse(marker.exists())


    def test_organize_retry_is_rejected_and_unreferenced_plans_are_pruned(self):
        plans_dir = self.cache / 'plans'
        plans_dir.mkdir(parents=True)
        stale_plan = plans_dir / 'orphan_preview.json'
        stale_plan.write_text('{}', encoding='utf-8')
        active_plan = plans_dir / 'keep_preview.json'
        active_plan.write_text('{}', encoding='utf-8')
        created = self.manager.enqueue([{
            'kind': 'organize', 'title': '归档 cup', 'tasks': ['cup'],
            'params': {'preview_id': 'keep_preview'}, 'command': [sys.executable, '-c', 'raise SystemExit(1)'],
        }])
        self.start()
        self.assertEqual(self.wait(created[0]['id'])['status'], 'failed')
        with self.assertRaisesRegex(ValueError, '归档预览'):
            self.manager.retry(created[0]['id'])
        self.manager._prune()
        self.assertFalse(stale_plan.exists())
        self.assertTrue(active_plan.exists())
        self.assertEqual(len(self.manager.pipeline(created[0]['pipeline_id'])), 1)

if __name__ == '__main__':
    unittest.main()
