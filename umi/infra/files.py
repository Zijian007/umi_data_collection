"""通用文件读写、锁和原子发布。"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from ruamel.yaml import YAML


def read_yaml(path: Path) -> dict:
    """读取一个 YAML 1.2 映射；拒绝重复键、可执行标签和其他版本指令。"""
    parser = YAML(typ='safe', pure=True)
    parser.version = (1, 2)
    parser.allow_duplicate_keys = False
    with path.open(encoding='utf-8') as stream:
        document = parser.load(stream)
    if parser.version != (1, 2) or not isinstance(document, dict):
        raise ValueError(f'{path} 需要 YAML 1.2 映射（键: 值）；空内容请写 {{}}')
    return document


def write_yaml(path: Path, document: dict) -> None:
    writer = YAML()
    writer.default_flow_style = False
    writer.allow_unicode = True
    writer.width = 4096
    with atomic_file(path) as temporary, temporary.open('w', encoding='utf-8') as stream:
        writer.dump(document, stream)


def write_json(path: Path, document: dict) -> None:
    with atomic_file(path) as temporary:
        temporary.write_text(
            json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8'
        )


@contextmanager
def atomic_file(path: Path, *, prefix: str | None = None, suffix: str = ''):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name if prefix is None else prefix, suffix=suffix, dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def locked(directory: Path, name: str, *, blocking: bool = False):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise ValueError(f'已有写入操作正在运行：{directory}') from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def publish_link(source: Path, target: Path, *, target_is_directory: bool = True) -> None:
    """在目标目录原子更新指向源路径的相对符号链接。"""
    temporary = target.with_name('.' + target.name + '.link')
    temporary.unlink(missing_ok=True)
    if target.exists() and not target.is_symlink():
        raise ValueError(f'发布目标不是本工具的版本指针，请先移走：{target}')
    temporary.symlink_to(os.path.relpath(source, target.parent), target_is_directory=target_is_directory)
    temporary.replace(target)
