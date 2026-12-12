"""Content identity and persistent mtime-guarded SHA-256 cache for INSV recordings."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

CHUNK_SIZE = 8 * 1024 * 1024
# 类似 Git 的 racy-git 防护：只对最近 1 秒内未被修改的稳定文件启用缓存。
_STABLE_AGE_NS = 1_000_000_000
DEFAULT_FLUSH_EVERY = 8

_DEVICE_GUARD = threading.Lock()
_DEVICE_LOCKS: dict[int, threading.Lock] = {}
_ROTATIONAL_DEVICES: dict[int, bool] = {}


def _is_rotational_device(dev: int) -> bool:
    with _DEVICE_GUARD:
        cached = _ROTATIONAL_DEVICES.get(dev)
        if cached is not None:
            return cached
    major, minor = os.major(dev), os.minor(dev)
    rotational = False
    for candidate in (
        Path(f"/sys/dev/block/{major}:{minor}/queue/rotational"),
        Path(f"/sys/dev/block/{major}:{minor}/../queue/rotational"),
    ):
        try:
            if candidate.is_file():
                rotational = candidate.read_text(encoding="utf-8").strip() == "1"
                break
        except OSError:
            continue
    with _DEVICE_GUARD:
        _ROTATIONAL_DEVICES[dev] = rotational
    return rotational


@contextlib.contextmanager
def _sequential_if_rotational(dev: int) -> Iterator[None]:
    """机械硬盘（ROTA=1）按块设备串行化全量文件读取，避免多线程抢磁头导致吞吐暴跌。"""
    if not _is_rotational_device(dev):
        yield
        return
    with _DEVICE_GUARD:
        lock = _DEVICE_LOCKS.setdefault(dev, threading.Lock())
    with lock:
        yield


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


class FileHashCache:
    """线程安全的持久化 SHA-256 缓存，按 (路径, 大小, mtime_ns, ctime_ns, inode) 命中。"""

    def __init__(self, cache_path: Path, *, flush_every: int = DEFAULT_FLUSH_EVERY) -> None:
        self.cache_path = cache_path
        self._flush_every = max(1, flush_every)
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = self._load()
        self._dirty = False
        self._unsaved_writes = 0

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.is_file():
            return {}
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            return {}
        entries = payload.get("files")
        return dict(entries) if isinstance(entries, dict) else {}

    def _lookup_locked(self, key: str, stat: os.stat_result) -> str | None:
        cached = self._entries.get(key)
        if (
            isinstance(cached, dict)
            and cached.get("size") == stat.st_size
            and cached.get("mtime_ns") == stat.st_mtime_ns
            and cached.get("ctime_ns") == stat.st_ctime_ns
            and cached.get("ino") == stat.st_ino
            and isinstance(cached.get("sha256"), str)
        ):
            return cached["sha256"]
        return None

    def _store_stat(self, key: str, stat: os.stat_result, digest: str) -> bool:
        with self._lock:
            self._entries[key] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "ctime_ns": stat.st_ctime_ns,
                "ino": stat.st_ino,
                "sha256": digest,
            }
            self._dirty = True
            self._unsaved_writes += 1
            return self._unsaved_writes >= self._flush_every

    def hash_file(self, path: Path) -> str:
        resolved = path.resolve()
        stat = resolved.stat()
        key = str(resolved)
        stable = (time.time_ns() - stat.st_mtime_ns) >= _STABLE_AGE_NS
        if stable:
            with self._lock:
                hit = self._lookup_locked(key, stat)
                if hit is not None:
                    return hit

        with _sequential_if_rotational(stat.st_dev):
            if stable:
                with self._lock:
                    hit = self._lookup_locked(key, stat)
                    if hit is not None:
                        return hit
            digest = file_hash(resolved)

        if stable and self._store_stat(key, stat, digest):
            self.save()
        return digest

    def record(self, path: Path, digest: str) -> None:
        """记录已知 SHA-256（如归档复制阶段已算出的哈希），下次扫描直接免读盘命中。"""
        resolved = path.resolve()
        stat = resolved.stat()
        if (time.time_ns() - stat.st_mtime_ns) < _STABLE_AGE_NS:
            return
        self._store_stat(str(resolved), stat, digest)

    def save(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            snapshot = dict(self._entries)
            self._dirty = False
            self._unsaved_writes = 0
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps({"schema_version": 1, "files": snapshot}, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.cache_path.parent),
            prefix=f".{self.cache_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(serialized)
                stream.flush()
            os.replace(tmp_path, self.cache_path)
        except OSError:
            tmp_path.unlink(missing_ok=True)
            raise
