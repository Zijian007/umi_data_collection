"""SQLite 持久化的双车道作业队列：托管 ./umi-organize.sh / ./umi-solve.sh / ./umi-export.sh 子进程。

- heavy 车道（solve）严格串行，避免多路求解抢满 CPU；light 车道（organize / export）独立串行。
- 串联作业用 depends_on 衔接：前置成功（或 solve 部分失败）才启动；前置失败/取消则级联取消下游。
- 子进程各自独占一个会话/进程组：取消时依次发送 SIGINT → SIGTERM → SIGKILL，
  直到整个进程组（含 SLAM / ffmpeg 等孙进程）都退出才停止升级。
- 合并 stdout/stderr 逐行写入 <cache>/logs/<id>.log，并解析 “[N/M]” / “总进度 N/M” 进度。
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import sqlite3
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

LANES = {'organize': 'light', 'export': 'light', 'solve': 'heavy'}
PARTIAL_EXIT_CODES = {'solve': frozenset({1})}  # 1：部分 take 失败，已成功的结果仍可导出
FINAL_STATUSES = frozenset({'succeeded', 'partial', 'failed', 'cancelled'})
PROCEED_STATUSES = frozenset({'succeeded', 'partial'})
CANCEL_ESCALATION_S = (10.0, 10.0)  # 手动取消：SIGINT 后等待→SIGTERM，再等待→SIGKILL
SHUTDOWN_ESCALATION_S = (5.0, 3.0)  # 服务停止：更快升级，保证退出前不留孤儿进程
KEEP_FINISHED_JOBS = 300  # 启动时只保留最近的已结束作业及其日志
PROGRESS_FLUSH_S = 0.5
CHILD_ENVIRONMENT = {'PYTHONUNBUFFERED': '1', 'NO_COLOR': '1', 'TERM': 'dumb', 'UMI_PLAIN_PROGRESS': '1'}
ANSI = re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]')
PROGRESS_PATTERNS = (re.compile(r'总进度\]?\s*(\d+)/(\d+)'), re.compile(r'^\[(\d+)/(\d+)\]'))

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pipeline_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    depends_on INTEGER,
    retry_of INTEGER,
    kind TEXT NOT NULL,
    lane TEXT NOT NULL,
    title TEXT NOT NULL,
    tasks_json TEXT NOT NULL,
    params_json TEXT NOT NULL,
    command_json TEXT NOT NULL,
    status TEXT NOT NULL,
    progress_text TEXT NOT NULL DEFAULT '',
    progress_done INTEGER,
    progress_total INTEGER,
    exit_code INTEGER,
    error TEXT NOT NULL DEFAULT '',
    log_path TEXT NOT NULL,
    pid INTEGER,
    pid_start INTEGER,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, lane);
"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def clean_line(raw: bytes) -> str:
    text = raw.decode('utf-8', errors='replace').rstrip('\r\n')
    text = text.rsplit('\r', 1)[-1]  # 终端原地刷新的进度行只保留最后一段
    return ANSI.sub('', text)


def parse_progress(line: str) -> tuple[int, int] | None:
    for pattern in PROGRESS_PATTERNS:
        match = pattern.search(line)
        if match and int(match.group(2)) > 0:
            return int(match.group(1)), int(match.group(2))
    return None


# ---------------------------------------------------------------------- 进程组工具
def proc_identity(pid: int) -> tuple[int, int, int] | None:
    """读取 /proc/<pid>/stat 的 (进程组, 会话, 启动时刻)；进程不存在时返回 None。"""
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
    except OSError:
        return None
    fields = raw[raw.rfind(')') + 2:].split()
    return int(fields[2]), int(fields[3]), int(fields[19])


def session_members(session: int, started_after: int) -> list[int]:
    """属于当前用户、会话号为 session 且不早于会话首进程启动的进程（排除 PID 复用）。"""
    if not Path('/proc').is_dir():
        return []
    members = []
    uid = os.getuid()
    with os.scandir('/proc') as entries:
        for entry in entries:
            if not entry.name.isdigit():
                continue
            identity = proc_identity(int(entry.name))
            try:
                owned = entry.stat().st_uid == uid
            except OSError:
                continue
            if owned and identity is not None and identity[1] == session and identity[2] >= started_after:
                members.append(int(entry.name))
    return members


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False  # 进程组号已被其他用户复用，不属于我们
    return True


def terminate_group(pgid: int, waits: tuple[float, float], *, reap: Callable[[], Any] = lambda: None) -> None:
    """SIGINT → SIGTERM → SIGKILL，每级等待整个进程组退出；reap 用于回收组长避免僵尸占住进程组。"""
    for sig, wait_s in ((signal.SIGINT, waits[0]), (signal.SIGTERM, waits[1]), (signal.SIGKILL, 0.0)):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            reap()
            if not _group_alive(pgid):
                return
            time.sleep(0.1)


class JobManager:
    def __init__(self, cache_dir: Path, *, cwd: Path, environment: dict[str, str] | None = None) -> None:
        self.cache_dir = cache_dir
        self.logs_dir = cache_dir / 'logs'
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.cwd = cwd
        self.environment = dict(os.environ if environment is None else environment)
        self._lock_fd: int | None = self._acquire_cache_lock()
        try:
            self._db = sqlite3.connect(cache_dir / 'jobs.db', check_same_thread=False, isolation_level=None)
            self._db.row_factory = sqlite3.Row
            self._db.execute('PRAGMA journal_mode=WAL')
            self._db.executescript(SCHEMA)
        except BaseException:
            self._release_cache_lock()
            raise
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._processes: dict[int, subprocess.Popen] = {}
        self._cancel_requested: set[int] = set()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self._stopping = False
        self._closed = False
        self._threads: list[threading.Thread] = []

    def _acquire_cache_lock(self) -> int:
        lock_path = self.cache_dir / '.workbench.lock'
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            owner = ''
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                owner = os.read(fd, 64).decode('utf-8', errors='replace').strip()
            except OSError:
                pass
            os.close(fd)
            detail = f'（PID {owner}）' if owner else ''
            raise ValueError(
                f'已有工作台实例正在使用缓存目录 {self.cache_dir}{detail}；'
                '同一缓存目录同时只允许运行一个实例，如需多开请指定不同 --cache-dir'
            ) from error
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f'{os.getpid()}\n'.encode('ascii'))
        return fd

    def _release_cache_lock(self) -> None:
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(self._lock_fd)
                self._lock_fd = None

    @property
    def is_stopping(self) -> bool:
        with self._lock:
            return self._stopping or self._closed

    def add_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """作业结束（含失败/取消）后在工作线程中回调，参数为最终作业记录。"""
        self._listeners.append(callback)

    # ------------------------------------------------------------------ 生命周期
    def recover(self) -> int:
        """上次服务异常退出：终止仍存活的子进程会话，残留 running 作业记为失败，再清理过旧记录。"""
        with self._lock:
            rows = self._db.execute("SELECT id, pid, pid_start FROM jobs WHERE status = 'running'").fetchall()
            for row in rows:
                if row['pid'] and row['pid_start'] is not None:
                    self._terminate_orphan_session(row['pid'], row['pid_start'])
                self._finish(row['id'], 'failed', None, '工作台服务重启导致作业中断，请重试')
                self._cascade_cancel(row['id'])
            for row in self._db.execute(
                    "SELECT j.id FROM jobs j JOIN jobs d ON d.id = j.depends_on "
                    "WHERE j.status = 'queued' AND d.status IN ('failed','cancelled')").fetchall():
                self._finish(row['id'], 'cancelled', None, '前置作业未成功，已自动取消')
                self._cascade_cancel(row['id'])
            self._prune()
        return len(rows)

    @staticmethod
    def _terminate_orphan_session(session: int, started: int) -> None:
        if not session_members(session, started):
            return
        try:
            os.killpg(session, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and session_members(session, started):
            time.sleep(0.2)
        if session_members(session, started):
            try:
                os.killpg(session, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def _prune(self) -> None:
        rows = self._db.execute(
            "SELECT id, log_path FROM jobs WHERE status IN ('succeeded','partial','failed','cancelled') "
            'ORDER BY id DESC LIMIT -1 OFFSET ?', (KEEP_FINISHED_JOBS,)).fetchall()
        for row in rows:
            Path(row['log_path']).unlink(missing_ok=True)
        self._db.executemany('DELETE FROM jobs WHERE id = ?', [(row['id'],) for row in rows])
        self._prune_plans()

    def _prune_plans(self) -> None:
        plans_dir = self.cache_dir / 'plans'
        if not plans_dir.is_dir():
            return
        referenced: set[str] = set()
        for row in self._db.execute("SELECT params_json FROM jobs WHERE kind = 'organize'").fetchall():
            try:
                preview_id = json.loads(row['params_json']).get('preview_id')
            except (TypeError, ValueError):
                preview_id = None
            if isinstance(preview_id, str) and preview_id:
                referenced.add(f'{preview_id}.json')
        for plan_file in plans_dir.glob('*.json'):
            if plan_file.name not in referenced:
                plan_file.unlink(missing_ok=True)

    def start(self) -> None:
        for lane in sorted(set(LANES.values())):
            thread = threading.Thread(target=self._worker, args=(lane,), name=f'jobs-{lane}', daemon=True)
            thread.start()
            self._threads.append(thread)

    def shutdown(self, *, timeout: float = 15.0) -> None:
        """停止调度并同步终止运行中的子进程组，确保服务退出后不留孤儿进程。"""
        with self._lock:
            self._stopping = True
            running = dict(self._processes)
            self._cancel_requested.update(running)
            self._wake.notify_all()
        stoppers = [threading.Thread(target=terminate_group, args=(process.pid, SHUTDOWN_ESCALATION_S),
                                     kwargs={'reap': process.poll}) for process in running.values()]
        for thread in stoppers:
            thread.start()
        deadline = time.monotonic() + timeout
        for thread in (*stoppers, *self._threads):
            thread.join(max(0.0, deadline - time.monotonic()))
        with self._lock:
            self._closed = True
            self._db.close()
            self._release_cache_lock()

    # ------------------------------------------------------------------ 入队与控制
    def enqueue(self, steps: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """steps: [{kind, title, tasks, params, command}]，按顺序串联；返回新建作业。"""
        steps = list(steps)
        if not steps:
            raise ValueError('没有可入队的作业步骤')
        for step in steps:
            if step['kind'] not in LANES:
                raise ValueError(f'未知作业类型：{step["kind"]}')
            if not step['command']:
                raise ValueError('作业命令不能为空')
        pipeline_id = uuid.uuid4().hex[:10]
        created: list[int] = []
        with self._lock:
            previous: int | None = None
            for index, step in enumerate(steps):
                previous = self._insert(pipeline_id, index, previous, step, retry_of=step.get('retry_of'))
                created.append(previous)
            self._wake.notify_all()
        return [self.get(job_id) for job_id in created]

    def _insert(self, pipeline_id: str, index: int, depends_on: int | None, step: dict[str, Any], *,
                retry_of: int | None) -> int:
        cursor = self._db.execute(
            'INSERT INTO jobs (pipeline_id, step_index, depends_on, retry_of, kind, lane, title, tasks_json, '
            'params_json, command_json, status, log_path, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (pipeline_id, index, depends_on, retry_of, step['kind'], LANES[step['kind']], step['title'],
             json.dumps(list(step.get('tasks') or ()), ensure_ascii=False),
             json.dumps(step.get('params') or {}, ensure_ascii=False),
             json.dumps([str(part) for part in step['command']], ensure_ascii=False), 'queued', '', now_iso()))
        job_id = int(cursor.lastrowid)
        self._db.execute('UPDATE jobs SET log_path = ? WHERE id = ?', (str(self.logs_dir / f'{job_id}.log'), job_id))
        return job_id

    def cancel(self, job_id: int, *, reason: str = '已手动取消') -> dict[str, Any]:
        with self._lock:
            job = self._row(job_id)
            if job['status'] == 'queued':
                self._finish(job_id, 'cancelled', None, reason)
                self._cascade_cancel(job_id)
                return self.get(job_id)
            if job['status'] != 'running':
                raise ValueError(f'作业 #{job_id} 已结束（{job["status"]}），无需取消')
            if job_id in self._cancel_requested:
                return self.get(job_id)
            process = self._processes.get(job_id)
            self._cancel_requested.add(job_id)
        if process is not None:
            threading.Thread(target=terminate_group, args=(process.pid, CANCEL_ESCALATION_S),
                             kwargs={'reap': process.poll}, daemon=True).start()
        return self.get(job_id)

    def retry(self, job_id: int) -> list[dict[str, Any]]:
        """从失败/取消的步骤重新排队，并带上同一串联中被级联取消的后续步骤。"""
        with self._lock:
            job = self._row(job_id)
            if job['status'] not in ('failed', 'cancelled', 'partial'):
                raise ValueError(f'作业 #{job_id} 状态为 {job["status"]}，只有失败、部分失败或已取消的作业可以重试')
            if job['kind'] == 'organize':
                raise ValueError('归档作业绑定了当时的原片扫描快照，请回到任务的「归档预览」重新扫描后再提交')
            later = self._db.execute(
                "SELECT * FROM jobs WHERE pipeline_id = ? AND step_index > ? AND status = 'cancelled' "
                'ORDER BY step_index', (job['pipeline_id'], job['step_index'])).fetchall()
            steps = [self._step_from_row(row) for row in (job, *later)]
        return self.enqueue(steps)

    @staticmethod
    def _step_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {'kind': row['kind'], 'title': row['title'], 'tasks': json.loads(row['tasks_json']),
                'params': json.loads(row['params_json']), 'command': json.loads(row['command_json']),
                'retry_of': row['id']}

    # ------------------------------------------------------------------ 查询
    def _row(self, job_id: int) -> sqlite3.Row:
        row = self._db.execute('SELECT * FROM jobs WHERE id = ?', (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return row

    def _public(self, row: sqlite3.Row) -> dict[str, Any]:
        job = dict(row)
        for key in ('tasks', 'params', 'command'):
            job[key] = json.loads(job.pop(f'{key}_json'))
        job.pop('pid_start')
        job['cancel_requested'] = job['id'] in self._cancel_requested
        return job

    def get(self, job_id: int) -> dict[str, Any]:
        with self._lock:
            return self._public(self._row(job_id))

    def list(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM jobs ORDER BY CASE WHEN status IN ('running','queued') THEN 0 ELSE 1 END, id DESC "
                'LIMIT ?', (limit,)).fetchall()
            return [self._public(row) for row in rows]

    def pipeline(self, pipeline_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                'SELECT * FROM jobs WHERE pipeline_id = ? ORDER BY step_index, id', (pipeline_id,)
            ).fetchall()
            return [self._public(row) for row in rows]

    def has_active(self, kind: str) -> bool:
        with self._lock:
            return self._db.execute(
                "SELECT 1 FROM jobs WHERE kind = ? AND status IN ('queued','running') LIMIT 1", (kind,)
            ).fetchone() is not None

    def read_log(self, job_id: int, offset: int = 0, *, limit_bytes: int = 512 * 1024) -> tuple[str, int]:
        """从 offset 读取完整的行；末尾未写完的半行留到下次，避免截断多字节字符。"""
        path = Path(self.get(job_id)['log_path'])
        if not path.is_file():
            return '', offset
        with path.open('rb') as stream:
            stream.seek(offset)
            data = stream.read(limit_bytes)
        cut = data.rfind(b'\n') + 1
        if cut == 0 and len(data) == limit_bytes:
            cut = len(data)  # 超长单行：整段返回
        return data[:cut].decode('utf-8', errors='replace'), offset + cut

    def tail_offset(self, job_id: int, max_bytes: int) -> int:
        """日志超过 max_bytes 时返回最后 max_bytes 内第一个整行的起点，否则返回 0。"""
        path = Path(self.get(job_id)['log_path'])
        try:
            size = path.stat().st_size
        except OSError:
            return 0
        if size <= max_bytes:
            return 0
        with path.open('rb') as stream:
            stream.seek(size - max_bytes)
            head = stream.read(64 * 1024)
        newline = head.find(b'\n')
        return size - max_bytes + (newline + 1 if newline >= 0 else 0)

    # ------------------------------------------------------------------ 调度
    def _next_runnable(self, lane: str) -> sqlite3.Row | None:
        return self._db.execute(
            "SELECT j.* FROM jobs j LEFT JOIN jobs d ON d.id = j.depends_on "
            "WHERE j.status = 'queued' AND j.lane = ? AND (j.depends_on IS NULL OR d.status IN ('succeeded','partial')) "
            'ORDER BY j.id LIMIT 1', (lane,)).fetchone()

    def _worker(self, lane: str) -> None:
        while True:
            with self._lock:
                job = None
                while not self._stopping:
                    job = self._next_runnable(lane)
                    if job is not None:
                        break
                    self._wake.wait(timeout=2.0)
                if self._stopping:
                    return
                self._db.execute("UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?",
                                 (now_iso(), job['id']))
            self._run(job)

    def _run(self, job: sqlite3.Row) -> None:
        job_id = int(job['id'])
        command = json.loads(job['command_json'])
        log_path = Path(job['log_path'])
        env = dict(self.environment, **CHILD_ENVIRONMENT)
        exit_code: int | None = None
        error = ''
        with self._lock:
            if self._closed:
                return
            if self._stopping or job_id in self._cancel_requested:
                self._cancel_requested.discard(job_id)
                reason = '工作台服务停止，作业已中断' if self._stopping else '已手动取消'
                with log_path.open('a', encoding='utf-8') as log:
                    log.write(f'$ {" ".join(command)}\n[已取消] 启动子进程前收到取消请求：{reason}\n')
                self._finish(job_id, 'cancelled', None, reason)
                self._cascade_cancel(job_id)
                self._wake.notify_all()
                final = self._public(self._row(job_id))
                cancelled_before_spawn = True
            else:
                cancelled_before_spawn = False
        if cancelled_before_spawn:
            for callback in self._listeners:
                callback(final)
            return

        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'$ {" ".join(command)}\n')
            log.flush()
            try:
                process = subprocess.Popen(command, cwd=self.cwd, env=env, stdin=subprocess.DEVNULL,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as failure:
                error = f'无法启动命令：{failure}'
                log.write(error + '\n')
            else:
                identity = proc_identity(process.pid)
                with self._lock:
                    self._processes[job_id] = process
                    self._db.execute('UPDATE jobs SET pid = ?, pid_start = ? WHERE id = ?',
                                     (process.pid, identity[2] if identity else None, job_id))
                    cancel_now = self._stopping or job_id in self._cancel_requested
                if cancel_now:
                    waits = SHUTDOWN_ESCALATION_S if self._stopping else CANCEL_ESCALATION_S
                    threading.Thread(target=terminate_group, args=(process.pid, waits),
                                     kwargs={'reap': process.poll}, daemon=True).start()
                self._pump(job_id, process, log)
                exit_code = process.wait()
                process.stdout.close()
                with self._lock:
                    self._processes.pop(job_id, None)
                log.write(f'\n[作业结束] 退出码 {exit_code}\n')
        with self._lock:
            if self._closed:
                return
            cancelled = job_id in self._cancel_requested
            self._cancel_requested.discard(job_id)
            if cancelled:
                status, error = 'cancelled', error or ('工作台服务停止，作业已中断' if self._stopping else '已手动取消')
            elif exit_code == 0:
                status = 'succeeded'
            elif exit_code is not None and exit_code in PARTIAL_EXIT_CODES.get(job['kind'], ()):
                status, error = 'partial', '部分条目失败，已成功的结果保留；下游步骤继续'
            else:
                status = 'failed'
                error = error or f'退出码 {exit_code}'
            self._finish(job_id, status, exit_code, error)
            if status not in PROCEED_STATUSES:
                self._cascade_cancel(job_id)
            self._wake.notify_all()
            final = self._public(self._row(job_id))
        for callback in self._listeners:
            callback(final)

    def _pump(self, job_id: int, process: subprocess.Popen, log) -> None:
        last_flush = 0.0
        text, progress = '', None
        assert process.stdout is not None
        for raw in iter(process.stdout.readline, b''):
            line = clean_line(raw)
            log.write(line + '\n')
            log.flush()
            if line.strip():
                text = line.strip()[:300]
                progress = parse_progress(text) or progress
            if time.monotonic() - last_flush >= PROGRESS_FLUSH_S:
                last_flush = time.monotonic()
                self._store_progress(job_id, text, progress)
        self._store_progress(job_id, text, progress)

    def _store_progress(self, job_id: int, text: str, progress: tuple[int, int] | None) -> None:
        done, total = progress if progress else (None, None)
        with self._lock:
            if self._closed:
                return
            self._db.execute('UPDATE jobs SET progress_text = ?, progress_done = ?, progress_total = ? WHERE id = ?',
                             (text, done, total, job_id))

    def _finish(self, job_id: int, status: str, exit_code: int | None, error: str) -> None:
        self._db.execute('UPDATE jobs SET status = ?, exit_code = ?, error = ?, finished_at = ? WHERE id = ?',
                         (status, exit_code, error, now_iso(), job_id))

    def _cascade_cancel(self, job_id: int) -> None:
        pending = [job_id]
        while pending:
            upstream = pending.pop()
            rows = self._db.execute("SELECT id FROM jobs WHERE depends_on = ? AND status = 'queued'",
                                    (upstream,)).fetchall()
            for row in rows:
                self._finish(row['id'], 'cancelled', None, f'前置作业 #{upstream} 未成功，已自动取消')
                pending.append(row['id'])
