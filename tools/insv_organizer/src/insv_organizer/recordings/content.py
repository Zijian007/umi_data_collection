"""Content identity and persistent mtime-guarded SHA-256 cache for INSV recordings."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

CHUNK_SIZE = 8 * 1024 * 1024
# 类似 Git 的 racy-git 防护：只对最近 1 秒内未被修改的稳定文件启用缓存。
_STABLE_AGE_NS = 1_000_000_000


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


class FileHashCache:
    """线程安全的持久化 SHA-256 缓存，按 (路径, 大小, mtime_ns, ctime_ns, inode) 命中。"""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = self._load()
        self._dirty = False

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

    def hash_file(self, path: Path) -> str:
        resolved = path.resolve()
        stat = resolved.stat()
        key = str(resolved)
        now_ns = time.time_ns()
        stable = (now_ns - stat.st_mtime_ns) >= _STABLE_AGE_NS
        if stable:
            with self._lock:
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

        digest = file_hash(resolved)
        if stable:
            with self._lock:
                self._entries[key] = {
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "ctime_ns": stat.st_ctime_ns,
                    "ino": stat.st_ino,
                    "sha256": digest,
                }
                self._dirty = True
        return digest

    def save(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            snapshot = dict(self._entries)
            self._dirty = False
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
