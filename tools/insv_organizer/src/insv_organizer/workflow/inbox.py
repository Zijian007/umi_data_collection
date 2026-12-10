"""Scan new originals using the existing Organizer handoff as archive history."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from insv_organizer.configuration.kit import KitCatalog, KitDefinition
from insv_organizer.recordings.content import FileHashCache, file_hash
from insv_organizer.recordings.scanner import scan
from insv_organizer.recordings.store import RecordingStore
from insv_organizer.workflow.history import archived_recordings


def _archived_recordings(output_root: Path, scene_id: str | None) -> dict[int, list[tuple[Path, str]]]:
    scenes = output_root / "scenes"
    collections = ((scenes / scene_id).glob("*/collection.yaml") if scene_id is not None
                   else scenes.glob("*/*/collection.yaml"))
    recordings: dict[int, list[tuple[Path, str]]] = defaultdict(list)
    for collection in collections:
        batch = collection.parent.resolve()
        for name, digest in archived_recordings(collection):
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() != ".insv":
                continue
            target = batch / relative
            try:
                if target.resolve() != target or not target.is_file():
                    continue
                size = target.stat().st_size
            except OSError:
                continue
            recordings[size].append((target, digest))
    return recordings


def scan_inbox(store: RecordingStore, config: dict[str, Any], kit: KitDefinition | KitCatalog | None,
               progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    scene_id = config["scene"]["id"] if config["archive"]["dedup_scope"] == "scene" else None
    archive = _archived_recordings(Path(config["paths"]["output_root"]), scene_id)
    workspace_raw = config.get("paths", {}).get("workspace")
    hash_cache = FileHashCache(Path(workspace_raw) / "hash_cache.json") if workspace_raw else None
    hasher = hash_cache.hash_file if hash_cache is not None else file_hash

    def is_archived(source: Path, size: int) -> bool:
        candidates = archive.get(size, ())
        if not candidates:
            return False
        digest = None
        for target, expected in candidates:
            try:
                if target.resolve() != target or not target.is_file() or target.stat().st_size != size:
                    continue
            except OSError:
                continue
            if digest is None:
                digest = hasher(source)
            if digest == expected:
                try:
                    if source == target or hasher(target) == expected:
                        return True
                except OSError:
                    continue
        return False

    mapping = config["suggestions"]["mapping"]
    threshold = mapping["duration_threshold_seconds"] if mapping["enabled"] else None
    try:
        return scan(store, Path(config["paths"]["inbox"]), kit=kit, mapping_duration_threshold_seconds=threshold,
                    is_archived=is_archived, hash_file=hasher, progress=progress)
    finally:
        if hash_cache is not None:
            hash_cache.save()
