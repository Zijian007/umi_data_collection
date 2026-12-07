"""场景阶段缓存与运行审计。"""

from __future__ import annotations

import json
import os
import shutil
import stat
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Iterator

from umi.infra import provenance as artifact_identity
from umi.infra.cache import is_current, mark_used
from umi.infra.execution import OperationCancelled
from umi.infra.files import write_json
from umi.infra.terminal import Console


console = Console('场景')


def ready_assets(directory: Path, *, identity: dict | None = None) -> dict | None:
    marker = directory / 'ready.json'
    if not is_current(marker):
        return None
    manifest = json.loads(marker.read_text())
    if identity is not None and manifest.get('inputs') != identity:
        raise ValueError('缓存输入身份不匹配')
    assets = manifest['assets']
    artifact_identity.validate_assets(directory, assets)
    return assets


def publish_ready(staging: Path, directory: Path, assets: dict, *, identity: dict | None = None) -> None:
    """Publish a fully populated sibling entry while the caller holds the owner lock."""
    artifact_identity.validate_assets(staging, assets)
    marker = dict(assets=assets)
    if identity is not None:
        marker['inputs'] = identity
    write_json(staging / 'ready.json', marker)
    displaced = directory.with_name(f'.{directory.name}-previous-{uuid.uuid4().hex}')
    if directory.exists():
        directory.rename(displaced)
    try:
        staging.rename(directory)
    except BaseException:
        if displaced.exists() and not directory.exists():
            displaced.rename(directory)
        raise
    finally:
        if directory.exists() and displaced.exists():
            shutil.rmtree(displaced)


class StageCache:
    def __init__(self, root: Path, *, audit=None, console: Console | None = None):
        self.root = root
        self.audit = audit
        self._console = console
        self.timings: list[dict] = []

    @contextmanager
    def measure(self, stage: str, label: str) -> Iterator[dict]:
        started = time.monotonic()
        record = dict(stage=stage, label=label, status='computed')
        target = self._console or console
        target.write(label, state='开始', visible=False)
        try:
            yield record
        except OperationCancelled:
            record['status'] = 'cancelled'
            raise
        except BaseException:
            record['status'] = 'failed'
            raise
        finally:
            record['elapsed_s'] = time.monotonic() - started
            self.timings.append(record)
            visible = (
                record['status'] != 'cancelled'
                and (record['status'] != 'cached' or record['elapsed_s'] >= 0.5)
            )
            target.write(
                f'{label} · {record["elapsed_s"]:.1f}s',
                state={'cached': '复用', 'computed': '完成', 'failed': '失败', 'cancelled': '取消'}[record['status']],
                visible=visible,
            )

    @contextmanager
    def stage(self, stage: str, label: str, identity: dict, directory: Path,
              *, roots: tuple[str, ...], refresh: bool = False, link: bool = False) -> Iterator[bool]:
        """只发布完整阶段；缓存命中复制到本次工作目录，避免写穿缓存。

        link=True 仅用于之后只读的产物（如解码视频）：同盘硬链接并设为只读，
        省去整份复制；误写会直接报错，跨盘时回退为复制。
        """
        place = _link_read_only if link else _copy
        key = artifact_identity.canonical_hash(identity)
        cache_dir = self.root / stage / key
        target = self._console or console
        with self.measure(stage, label) as timing:
            timing['cache_key'] = key
            assets = None
            if not refresh:
                try:
                    assets = ready_assets(cache_dir, identity=identity)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    target.write(f'{label}缓存无效，将重新计算 · {error}', state='提醒')
                    if self.audit is not None:
                        self.audit.record(stage=stage, key=key, path=str(cache_dir), status='invalidated',
                                          reason=f'缓存校验失败：{error}')
                    assets = None
            if assets is not None:
                mark_used(cache_dir)
                for name in assets:
                    place(cache_dir / name, directory / name)
                yield True
                timing['status'] = 'cached'
                if self.audit is not None:
                    self.audit.record(stage=stage, key=key, path=str(cache_dir), status='reused',
                                      reason='ready.json 输入身份与资产哈希校验通过')
                return

            try:
                yield False
                assets = artifact_identity.artifact_hashes(directory, roots)
                if not assets:
                    raise ValueError(f'{label}未生成可缓存的产物')
                staging = cache_dir.with_name(f'.{key}-{uuid.uuid4().hex}')
                try:
                    for name in assets:
                        place(directory / name, staging / name)
                    publish_ready(staging, cache_dir, assets, identity=identity)
                    if self.audit is not None:
                        self.audit.record(stage=stage, key=key, path=str(cache_dir), status='computed',
                                          reason='未命中可用 ready.json，完成计算并发布缓存')
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
            except OperationCancelled as error:
                if self.audit is not None:
                    self.audit.record(stage=stage, key=key, path=str(cache_dir), status='skipped',
                                      reason=f'阶段已取消：{error}')
                raise
            except BaseException as error:
                if self.audit is not None:
                    self.audit.record(stage=stage, key=key, path=str(cache_dir), status='failed',
                                      reason=f'缓存计算失败：{error}')
                raise


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _link_read_only(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)
    mode = target.stat().st_mode
    target.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


class CacheAudit:
    STATUSES = frozenset({'reused', 'computed', 'invalidated', 'failed', 'skipped', 'not_applicable'})

    def __init__(self):
        self._lock = Lock()
        self._events: list[dict] = []

    def record(self, *, stage: str, key: str, path: str, status: str, reason: str) -> None:
        if status not in self.STATUSES:
            raise ValueError(f'未知缓存状态：{status}')
        with self._lock:
            self._events.append(dict(stage=stage, cache_key=key, path=path,
                                     status=status, reason=reason))

    def snapshot(self) -> list[dict]:
        with self._lock:
            return list(self._events)
