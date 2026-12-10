"""读取归档的交接清单，用于扫描时识别已提交的原片。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError


def _entries(group: Any) -> Iterator[dict[str, Any]]:
    if isinstance(group, dict):
        yield from (item for item in group.values() if isinstance(item, dict))


def _recording_references(item: dict[str, Any]) -> Iterator[tuple[str, str]]:
    for recording in _entries(item.get("recordings")):
        path, digest = recording.get("path"), recording.get("sha256")
        if isinstance(path, str) and isinstance(digest, str):
            yield path, digest


def archived_recordings(collection: Path) -> Iterator[tuple[str, str]]:
    try:
        document = YAML(typ="safe").load(collection.read_text(encoding="utf-8"))
    except (OSError, ValueError, YAMLError):
        return
    if not isinstance(document, dict):
        return
    if "schema_version" in document:
        if type(document["schema_version"]) is not int or document["schema_version"] != 2:
            return
        document = document.get("capture")
    if not isinstance(document, dict) or "mapping" not in document:
        return
    for section in ("mapping", "tasks"):
        for item in _entries(document.get(section)):
            yield from _recording_references(item)
