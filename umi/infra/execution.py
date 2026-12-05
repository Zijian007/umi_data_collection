"""并发任务、外部进程执行与取消。"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import traceback
from collections.abc import Callable, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from pathlib import Path


class ProcessingError(RuntimeError):
    """阶段名和退出码供重试与报告使用；原因中保留具体日志位置。"""

    def __init__(self, stage: str, reason: str, *, return_code: int = 1):
        super().__init__(reason)
        self.stage = stage
        self.return_code = return_code


def write_error_log(path: Path, error: BaseException) -> None:
    path.write_text(''.join(traceback.format_exception(error)), encoding='utf-8')


class OperationCancelled(RuntimeError):
    """后台子进程因主流程中止而被主动取消。"""


def available_cpu_count(default: int = 1) -> int:
    """Return usable CPU count respecting OS scheduling affinity."""
    if hasattr(os, 'sched_getaffinity'):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or default)


_CANCEL_STATE = threading.local()


@contextmanager
def cancellation_scope(event: threading.Event | None):
    """在当前线程作用域内挂载取消事件，使 run_stage_command 可在等待时中止子进程组。"""
    previous = getattr(_CANCEL_STATE, 'event', None)
    _CANCEL_STATE.event = event
    try:
        yield
    finally:
        _CANCEL_STATE.event = previous


def _terminate_process_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=2.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    process.wait()


def run_stage_command(
    command: list[str],
    log: Path,
    *,
    stage: str,
    environment: dict[str, str],
    cwd: Path | None = None,
    stderr: Path | None = None,
    check: bool = True,
    failure_code: int | None = None,
) -> int:
    """将子进程的 stdout/stderr 写入日志，失败时保留阶段和退出码。"""
    cancel_event = getattr(_CANCEL_STATE, 'event', None)

    def check_cancelled():
        if cancel_event.is_set():
            raise OperationCancelled(f'{stage} 已取消')

    log.parent.mkdir(parents=True, exist_ok=True)
    if cancel_event is not None:
        check_cancelled()
    try:
        returncode = run_to_log(
            command,
            log,
            environment=environment,
            cwd=cwd,
            stderr=stderr,
            monitor=check_cancelled if cancel_event is not None else None,
            poll_interval_s=0.1,
            process_group=cancel_event is not None,
        )
    except OSError as error:
        raise ProcessingError(stage, f'{error}；日志：{log}') from error
    if check and returncode:
        raise ProcessingError(
            stage, f'外部程序退出码 {returncode}；日志：{log}', return_code=failure_code or returncode
        )
    return returncode


def run_to_log(
    command: list[str],
    log: Path,
    *,
    environment: dict[str, str],
    cwd: Path | None = None,
    stderr: Path | None = None,
    append: bool = False,
    header: str = '',
    monitor: Callable[[], None] | None = None,
    poll_interval_s: float = 0.2,
    process_group: bool = False,
) -> int:
    """Redirect child output, optionally polling a callback that may interrupt it."""
    with ExitStack() as files:
        output = files.enter_context(log.open('a' if append else 'w', encoding='utf-8'))
        errors = subprocess.STDOUT if stderr is None else files.enter_context(stderr.open('w', encoding='utf-8'))
        if header:
            output.write(header)
            output.flush()
        options = dict(stdout=output, stderr=errors, env=environment, cwd=cwd)
        if monitor is None:
            return subprocess.run(command, **options).returncode
        monitor()
        with subprocess.Popen(command, **options, start_new_session=process_group) as child:
            try:
                while True:
                    monitor()
                    code = child.poll()
                    if code is not None:
                        return code
                    try:
                        child.wait(timeout=poll_interval_s)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if child.poll() is None:
                    if process_group:
                        _terminate_process_group(child)
                    else:
                        child.terminate()
                        child.wait()


def daemon_map(
    function: Callable[[object], object], values: Sequence[object], *, max_workers: int | None = None
) -> list[object]:
    """Run independent items concurrently without non-daemon shutdown waits.

    The standard ``ThreadPoolExecutor`` joins workers during interpreter exit,
    which can make Ctrl-C wait inside a native video decoder.  These workers are
    daemon threads: a confirmed interrupt can return control to the CLI without
    waiting for a decoder that cannot observe Python signals.  ``max_workers``
    bounds task-level concurrency while preserving input order in the result.
    """
    results: list[object] = [None] * len(values)
    errors: list[BaseException] = []
    lock = threading.Lock()
    next_index = 0

    def invoke() -> None:
        nonlocal next_index
        while True:
            with lock:
                if next_index >= len(values):
                    return
                index = next_index
                next_index += 1
            try:
                results[index] = function(values[index])
            except BaseException as error:
                with lock:
                    errors.append(error)

    worker_count = len(values) if max_workers is None else max_workers
    if worker_count < 1:
        raise ValueError('max_workers 必须 >= 1')
    worker_count = min(len(values), worker_count)
    workers = [
        threading.Thread(target=copy_context().run, args=(invoke,), name=f'umi-worker-{index}', daemon=True)
        for index in range(worker_count)
    ]
    for worker in workers:
        worker.start()
    while any(worker.is_alive() for worker in workers):
        for worker in workers:
            worker.join(0.1)
    if errors:
        raise errors[0]
    return results
