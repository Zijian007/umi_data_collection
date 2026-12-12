"""导出默认输出目录（datasets/<任务名>）、全批次聚合与目标校验。"""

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


def _task_directory_for(raw: Path) -> Path | None:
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
            return None

    if (path / 'episode.json').is_file() or path.name == 'results':
        if path.name == 'results' and len(path.parents) >= 3 and path.parent.parent.parent.name:
            return path.parent.parent.parent
        if path.name == 'published' and path.parent.parent.name == 'runs':
            for ancestor in path.parents:
                if ancestor.name == '.pipeline' and ancestor.parent.parent.name:
                    return ancestor.parent.parent
        return None

    if is_batch_directory(path):
        return path.parent if path.parent.name else None

    if _is_take_directory(path):
        if len(path.parents) >= 2 and path.parent.parent.name:
            return path.parent.parent
        return None

    if path.is_dir():
        try:
            has_batches = any(is_batch_directory(child) for child in path.iterdir())
        except OSError:
            return None
        if has_batches and path.name:
            return path
    return None


def resolve_default_export_targets(inputs: Sequence[Path], datasets_root: Path) -> list[tuple[Path, list[Path]]]:
    """Resolve task/batch/take inputs to ordered per-task default targets ``(datasets/<task>, [task_dir])``."""
    for raw in inputs:
        if not raw.expanduser().absolute().exists():
            raise ValueError(f'输入路径不存在：{raw}')
    by_name: dict[str, Path] = {}
    for raw in inputs:
        task_dir = _task_directory_for(raw)
        if task_dir is None:
            raise ValueError(f'无法从输入路径推导默认导出目录（datasets/<任务名>）：{raw}，请显式指定 --output')
        resolved = task_dir.resolve()
        existing = by_name.get(task_dir.name)
        if existing is not None and existing != resolved:
            raise ValueError(f'输入包含同名但路径不同的任务目录：{existing} 与 {resolved}，请显式指定 --output')
        by_name[task_dir.name] = resolved
    if not by_name:
        raise ValueError('无法从输入路径推导默认导出目录（datasets/<任务名>），请显式指定 --output')
    return [(datasets_root / name, [task_dir]) for name, task_dir in by_name.items()]


def default_export_output(inputs: Sequence[Path], datasets_root: Path) -> Path:
    """Derive single-task default output directory (``<datasets_root>/<task_name>``) from task/batch/take inputs."""
    targets = resolve_default_export_targets(inputs, datasets_root)
    if len(targets) > 1:
        raise ValueError('输入包含多个任务，无法自动推导默认导出目录，请显式指定 --output')
    return targets[0][0]


def expand_task_inputs(inputs: Sequence[Path]) -> list[Path]:
    """Expand batch/take inputs to their enclosing task directories so default exports aggregate all batches."""
    expanded: list[Path] = []
    for raw in inputs:
        task_dir = _task_directory_for(raw)
        target = task_dir if task_dir is not None else raw.expanduser().resolve()
        if target not in expanded:
            expanded.append(target)
    return expanded


def internal_repo_id(output: Path) -> str:
    """Build internal LeRobot ``repo_id`` (`local/<dir_name>`) without exposing HF namespace concepts."""
    if not output.name:
        raise ValueError(f'导出目录名无效：{output}')
    return f'local/{output.name}'


def validate_export_target(output: Path) -> None:
    """校验导出目标目录：允许新建、覆盖空目录或增量更新已有导出数据集；拒绝符号链接与非数据集非空目录。"""
    if not output.exists() and not output.is_symlink():
        return
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f'拒绝覆盖非目录或符号链接路径：{output}')
    resolved = output.resolve()
    if resolved == resolved.parent or resolved == Path.home().resolve():
        raise ValueError(f'拒绝覆盖根目录或用户主目录：{output}')
    has_entries = any(output.iterdir())
    is_dataset = (output / 'meta' / 'info.json').is_file() or (output / 'meta' / 'umi_export.json').is_file()
    if has_entries and not is_dataset:
        raise ValueError(
            f'目标目录非空且不含导出元数据（meta/info.json 或 meta/umi_export.json），拒绝覆盖：{output}'
        )
