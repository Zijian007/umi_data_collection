"""批次级软排除清单（excluded_takes.json）：纯标准库，供 viewer / export / scene 共用。"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

EXCLUSIONS_FILENAME = 'excluded_takes.json'
EXCLUSIONS_LOCK_FILENAME = '.excluded_takes.lock'
SCHEMA_VERSION = 1


def exclusion_file(batch: Path) -> Path:
    """返回批次根目录下的 excluded_takes.json 路径。"""
    return Path(batch).expanduser().resolve() / EXCLUSIONS_FILENAME


def _validate_take_name(take_name: str) -> str:
    if not isinstance(take_name, str) or not take_name:
        raise ValueError('take 名称不能为空')
    if take_name != take_name.strip() or take_name.startswith('.'):
        raise ValueError(f'非法 take 名称：{take_name!r}')
    if '/' in take_name or '\\' in take_name or '..' in take_name:
        raise ValueError(f'非法 take 名称：{take_name!r}')
    return take_name


@contextmanager
def _lock_batch(batch: Path):
    lock_path = batch / EXCLUSIONS_LOCK_FILENAME
    with lock_path.open('a+', encoding='utf-8') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_excluded_takes(batch: Path) -> dict[str, dict[str, str]]:
    """读取批次的排除清单；文件不存在时返回空字典。"""
    path = exclusion_file(batch)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f'无法解析排除清单 {path}：{error}') from error
    if not isinstance(payload, dict):
        raise ValueError(f'排除清单格式无效（顶层应为对象）：{path}')
    if payload.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(
            f'排除清单 schema_version 不受支持（期望 {SCHEMA_VERSION}）：{path}')
    raw_takes = payload.get('takes')
    if not isinstance(raw_takes, dict):
        raise ValueError(f'排除清单缺少 takes 映射：{path}')
    takes: dict[str, dict[str, str]] = {}
    for name, entry in raw_takes.items():
        clean_name = _validate_take_name(name)
        if not isinstance(entry, dict):
            raise ValueError(f'排除清单条目无效（{clean_name}）：{path}')
        excluded_at = entry.get('excluded_at', '')
        reason = entry.get('reason', '')
        if not isinstance(excluded_at, str) or not isinstance(reason, str):
            raise ValueError(f'排除清单字段类型无效（{clean_name}）：{path}')
        takes[clean_name] = {'excluded_at': excluded_at, 'reason': reason}
    return takes


def take_exclusion(take_path: Path) -> dict[str, str] | None:
    """查询单个 take 目录是否已被其所属批次排除；未排除返回 None。"""
    resolved = Path(take_path).expanduser().resolve()
    return read_excluded_takes(resolved.parent).get(resolved.name)


def set_take_excluded(
    batch: Path,
    take_name: str,
    *,
    excluded: bool,
    reason: str = '',
) -> dict[str, dict[str, str]]:
    """原子更新批次内指定 take 的排除状态，返回更新后的完整排除映射。"""
    resolved_batch = Path(batch).expanduser().resolve()
    if not resolved_batch.is_dir():
        raise ValueError(f'批次目录不存在：{resolved_batch}')
    clean_name = _validate_take_name(take_name)
    if not isinstance(reason, str):
        raise ValueError('reason 必须是字符串')
    clean_reason = reason.strip()

    with _lock_batch(resolved_batch):
        takes = read_excluded_takes(resolved_batch)
        if excluded:
            takes[clean_name] = {
                'excluded_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'reason': clean_reason,
            }
        else:
            takes.pop(clean_name, None)

        target = exclusion_file(resolved_batch)
        if not takes:
            if target.exists():
                target.unlink()
            return {}

        payload = {
            'schema_version': SCHEMA_VERSION,
            'takes': dict(sorted(takes.items())),
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + '\n'
        fd, tmp_name = tempfile.mkstemp(
            dir=str(resolved_batch),
            prefix='.excluded_takes.',
            suffix='.tmp',
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                stream.write(serialized)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return dict(sorted(takes.items()))
