"""读取归档的交接清单，用于扫描去重、历史手别校验与补采自动继承。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError


@dataclass(frozen=True)
class TaskArchiveHistory:
    arms_by_batch: dict[tuple[str, ...], list[str]]
    latest_instruction: str | None
    latest_batch: str | None

    @property
    def has_batches(self) -> bool:
        return bool(self.arms_by_batch)

    @property
    def arms(self) -> tuple[str, ...] | None:
        if len(self.arms_by_batch) == 1:
            return next(iter(self.arms_by_batch))
        return None


def _entries(group: Any) -> Iterator[dict[str, Any]]:
    if isinstance(group, dict):
        yield from (item for item in group.values() if isinstance(item, dict))


def _recording_references(item: dict[str, Any]) -> Iterator[tuple[str, str]]:
    for recording in _entries(item.get("recordings")):
        path, digest = recording.get("path"), recording.get("sha256")
        if isinstance(path, str) and isinstance(digest, str):
            yield path, digest


def _read_capture(collection: Path) -> dict[str, Any] | None:
    try:
        document = YAML(typ="safe").load(collection.read_text(encoding="utf-8"))
    except (OSError, ValueError, YAMLError):
        return None
    if not isinstance(document, dict):
        return None
    if "schema_version" in document:
        if type(document["schema_version"]) is not int or document["schema_version"] != 3:
            return None
        document = document.get("capture")
    if not isinstance(document, dict):
        return None
    return document


def archived_recordings(collection: Path) -> Iterator[tuple[str, str]]:
    document = _read_capture(collection)
    if document is None or "mapping" not in document:
        return
    for section in ("mapping", "takes"):
        for item in _entries(document.get(section)):
            yield from _recording_references(item)


def inspect_task_history(output_root: Path, task_id: str) -> TaskArchiveHistory:
    task_dir = output_root / "tasks" / task_id
    if not task_dir.is_dir():
        return TaskArchiveHistory(arms_by_batch={}, latest_instruction=None, latest_batch=None)
    arms_by_batch: dict[tuple[str, ...], list[str]] = {}
    latest_instruction: str | None = None
    latest_batch: str | None = None
    for collection in sorted(task_dir.glob("*/collection.yaml"), key=lambda item: item.parent.name):
        capture = _read_capture(collection)
        if capture is None:
            continue
        batch_name = collection.parent.name
        raw_arms = capture.get("arms")
        if isinstance(raw_arms, list):
            arms = tuple(sorted({item for item in raw_arms if item in {"left", "right"}}))
            if arms:
                arms_by_batch.setdefault(arms, []).append(batch_name)
                latest_batch = batch_name
        raw_instruction = capture.get("instruction")
        if isinstance(raw_instruction, str) and raw_instruction.strip():
            latest_instruction = raw_instruction.strip()
            latest_batch = batch_name
    return TaskArchiveHistory(
        arms_by_batch=arms_by_batch,
        latest_instruction=latest_instruction,
        latest_batch=latest_batch,
    )
