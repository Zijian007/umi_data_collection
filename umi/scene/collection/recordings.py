"""发现、导入和校验采集批次的原片。"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from pathlib import Path

from umi.infra import provenance as artifact_identity


def insv_files(directory: Path) -> list[Path]:
    """所有目录入口共用原片发现规则，包括大写扩展名。"""
    return sorted(path for path in directory.rglob('*') if path.is_file() and path.suffix.lower() == '.insv')


def import_video(video: Path, directory: Path, *, metadata: dict, link: bool = False,
                 owned_root: Path | None = None) -> Path:
    """本场景指定原片目录内直接引用；外部原片复制或显式硬链接到目标目录。"""
    video = video.expanduser().resolve()
    directory = directory.expanduser().resolve()
    if video.is_relative_to((owned_root or directory).resolve()):
        if artifact_identity.file_hash(video) != metadata['sha256']:
            raise ValueError(f'原片在导入前发生变化：{video}')
        return video
    target = directory / video.name
    if target.exists():
        if artifact_identity.file_hash(target) != metadata['sha256']:
            raise ValueError(f'同名录像内容不同，拒绝覆盖：{target}')
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(video, target)
            return target
        except OSError:
            pass  # 跨文件系统或无硬链接权限时平滑回退至安全复制
    fd, name = tempfile.mkstemp(prefix='.import-', dir=target.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        shutil.copy2(video, temporary)
        if artifact_identity.file_hash(temporary) != metadata['sha256']:
            raise ValueError(f'录像复制校验失败：{video}')
        # link 的排他创建语义保证并发导入也不能覆盖已有原片。
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


_SHA256 = re.compile(r'[0-9a-f]{64}')


def validate_original(path: Path, digest: object, *, verify: bool, label: str = '') -> None:
    """Validate a resolved original reference before consuming its recording."""
    if path.suffix.lower() != '.insv' or (verify and not path.is_file()):
        message = f'{label}.path 不存在：{path}' if label else f'需要原始 .insv 文件：{path}'
        raise ValueError(message)
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise ValueError(f'{label}.sha256 必须是 64 位小写 SHA256' if label else '录像引用需要完整 SHA256')
    if verify and artifact_identity.file_hash(path) != digest:
        message = f'{label} 的 SHA256 与原片不一致' if label else '录像已变化：SHA256 与导入记录不一致'
        raise ValueError(f'{message}：{path}')
