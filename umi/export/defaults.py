"""导出默认输出目录（exports/<场景>_<批次>）与 repo_id 推导。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path


def is_batch_directory(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (path / 'collection.yaml').is_file() or (path / '.pipeline').is_dir():
        return True
    try:
        return any(
            (child / 'results' / 'episode.json').is_file()
            for child in path.iterdir()
            if child.is_dir()
        )
    except OSError:
        return False


def _is_take_directory(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (
        (path / 'results' / 'episode.json').is_file()
        or (path.parent / 'collection.yaml').is_file()
        or (path.parent / '.pipeline').is_dir()
    )


def _scene_batch_pairs(raw: Path) -> list[tuple[str, str]]:
    path = raw.expanduser().resolve()
    if path.is_file():
        if path.name == 'collection.yaml':
            path = path.parent
        elif (
            path.name == 'episode.yaml'
            and path.parent.parent.name == 'tasks'
            and path.parent.parent.parent.name == '.pipeline'
        ):
            path = path.parent.parent.parent.parent
        elif path.name == 'episode.json':
            path = path.parent
        else:
            return []

    if (path / 'episode.json').is_file() or path.name == 'results':
        if path.name == 'results' and len(path.parents) >= 3 and path.parent.parent.parent.name:
            return [(path.parent.parent.parent.name, path.parent.parent.name)]
        if path.name == 'published' and path.parent.parent.name == 'runs':
            for ancestor in path.parents:
                if ancestor.name == '.pipeline' and ancestor.parent.parent.name:
                    return [(ancestor.parent.parent.name, ancestor.parent.name)]
        return []

    if is_batch_directory(path):
        return [(path.parent.name, path.name)] if path.parent.name else []

    if _is_take_directory(path):
        if len(path.parents) >= 2 and path.parent.parent.name:
            return [(path.parent.parent.name, path.parent.name)]
        return []

    if path.is_dir():
        try:
            child_batches = sorted(
                (child for child in path.iterdir() if is_batch_directory(child)),
                key=lambda item: item.name,
            )
        except OSError:
            return []
        if child_batches:
            return [(path.name, child.name) for child in child_batches]
    return []


def default_export_output(inputs: Sequence[Path], output_root: Path) -> Path:
    """Derive default output directory (``<output_root>/<scene>_<batch>``) from scene/batch/take inputs."""
    for raw in inputs:
        if not raw.expanduser().absolute().exists():
            raise ValueError(f'输入路径不存在：{raw}')
    pairs = list(dict.fromkeys(pair for raw in inputs for pair in _scene_batch_pairs(raw)))
    if not pairs:
        raise ValueError('无法从输入路径推导默认导出目录（exports/<场景>_<批次>），请显式指定导出目录')
    if len(pairs) == 1:
        scene_name, batch_name = pairs[0]
        return output_root / f'{scene_name}_{batch_name}'
    scenes = {scene_name for scene_name, _ in pairs}
    if len(scenes) == 1:
        return output_root / next(iter(scenes))
    raise ValueError('输入包含多个场景，无法自动推导默认导出目录，请显式指定导出目录')


def default_repo_id(output: Path, namespace: str) -> str:
    """Build default LeRobot ``repo_id`` from namespace and normalized output directory name."""
    if not output.name:
        raise ValueError('无法从导出目录名推导默认 repo_id，请显式传入 --repo-id')
    return f'{namespace}/{output.name}'


def validate_export_target(output: Path, *, force: bool = False) -> None:
    """校验导出目标目录：默认拒绝已存在路径；force=True 时仅允许安全覆盖空目录或已有导出数据集。"""
    if not output.exists() and not output.is_symlink():
        return
    if not force:
        raise ValueError(f'目标目录已存在：{output}（如需覆盖旧数据集，请加 --force）')
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f'拒绝覆盖非目录或符号链接路径：{output}')
    resolved = output.resolve()
    if resolved == resolved.parent or resolved == Path.home().resolve():
        raise ValueError(f'拒绝覆盖根目录或用户主目录：{output}')
    has_entries = any(output.iterdir())
    is_dataset = (output / 'meta' / 'info.json').is_file() or (output / 'meta' / 'umi_export.json').is_file()
    if has_entries and not is_dataset:
        raise ValueError(
            f'目标目录非空且不含导出元数据（meta/info.json 或 meta/umi_export.json），--force 拒绝覆盖：{output}'
        )
