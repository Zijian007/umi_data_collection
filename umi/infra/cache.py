"""文件缓存的复用范围、使用标记与 NPZ 读写协议。"""

from __future__ import annotations

import functools
import json
import os
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from umi.infra.files import atomic_file, write_json
from umi.infra.provenance import file_hash


# --force：本次运行开始之前生成的缓存一律视为失效；本次运行中新生成的仍可复用（例如建图时
# 解码的录像随后被任务复用）。同一次运行的工作线程继承入口的截止时间。
_reuse_since: ContextVar[int | None] = ContextVar('cache_reuse_since', default=None)


@contextmanager
def recompute(enabled: bool = True):
    """在此范围内只复用范围开始之后完成的缓存；嵌套时沿用最外层的起点。"""
    if not enabled or _reuse_since.get() is not None:
        yield
        return
    token = _reuse_since.set(_filesystem_now())
    try:
        yield
    finally:
        _reuse_since.reset(token)


def recompute_when_forced(function):
    """命令入口装饰器：``force=True``（且非 ``dry_run``）时整个调用处于 recompute 范围。"""

    @functools.wraps(function)
    def wrapper(*args, force: bool = False, dry_run: bool = False, **kwargs):
        with recompute(force and not dry_run):
            return function(*args, force=force, dry_run=dry_run, **kwargs)

    return wrapper


def _filesystem_now() -> int:
    """等待文件时钟跨过当前刻度，区分边界前后的写入。"""
    with tempfile.TemporaryFile() as stamp:
        fd = stamp.fileno()
        started = os.fstat(fd).st_mtime_ns
        while True:
            time.sleep(0.001)
            os.write(fd, b'\0')
            cutoff = os.fstat(fd).st_mtime_ns
            if cutoff > started:
                return cutoff


def is_current(marker: Path) -> bool:
    """缓存完成标记存在，且文件时间戳达到本次重算起点。"""
    try:
        modified = marker.stat().st_mtime_ns
    except FileNotFoundError:
        return False
    reuse_since = _reuse_since.get()
    return reuse_since is None or modified >= reuse_since


def mark_used(directory: Path) -> None:
    """命中缓存条目时刷新目录时间；成功处理后据此删除本次未用到的条目。"""
    try:
        os.utime(directory)
    except FileNotFoundError:
        pass


def read_npz_cache(path: Path, marker: Path, inputs: dict, *, mismatch: str | None = None) -> tuple[dict, str] | None:
    """读取已发布的数组缓存，并核对输入身份与文件内容。

    未命中（无标记、--force 之前生成）返回 None；身份或内容不符时，给了 ``mismatch`` 则报错，
    否则同样视为未命中。
    """
    if not is_current(marker):
        return None
    import numpy as np

    try:
        record = json.loads(marker.read_text(encoding='utf-8'))
        # 按 JSON 规范形式比较：元组与列表、整数键等在落盘后不再区分。
        expected = json.loads(json.dumps(inputs, allow_nan=False))
        valid = record['inputs'] == expected and path.is_file() and file_hash(path) == record['sha256']
    except (OSError, ValueError, KeyError, TypeError):
        valid = False
    if not valid:
        if mismatch is None:
            return None
        raise ValueError(mismatch)
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays), record['sha256']


def write_npz_cache(path: Path, marker: Path, inputs: dict, **arrays) -> str:
    """先原子保存数组，再发布包含内容哈希的完成标记。"""
    import numpy as np

    with atomic_file(path) as temporary, temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    digest = file_hash(path)
    write_json(marker, dict(inputs=inputs, sha256=digest))
    return digest
