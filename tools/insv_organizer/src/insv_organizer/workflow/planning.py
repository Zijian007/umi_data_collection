"""把一次收件箱扫描结果编排成按（套件, 日期）拆分的待提交批次计划；命令行与工作台共用。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from insv_organizer.configuration.app import OrganizerConfig
from insv_organizer.configuration.kit import KitCatalog, load_kits
from insv_organizer.recordings.store import RecordingStore
from insv_organizer.workflow.auto import (
    group_recordings_by_kit,
    inbox_recordings,
    new_batch_id,
    stage_recordings,
)
from insv_organizer.workflow.commit import build_plan
from insv_organizer.workflow.timeline import organize


@dataclass
class PlannedTask:
    loaded: OrganizerConfig
    document: dict[str, Any]
    kits: KitCatalog
    store: RecordingStore
    scan_result: dict[str, Any]
    planned_batches: list[tuple[Any, tuple[str, str], list[dict[str, Any]], dict[str, Any]]]


def prepare_task_plan(
    loaded: OrganizerConfig,
    store: RecordingStore,
    scan_result: dict[str, Any] | None,
) -> PlannedTask:
    document = loaded.resolved_document()
    kits = load_kits(loaded.kit_yamls)
    records = inbox_recordings(store)
    if not records:
        return PlannedTask(loaded, document, kits, store, scan_result or {}, [])
    task_id = document["task"]["id"]
    groups = group_recordings_by_kit(records, kits)
    staged_groups: list[tuple[Any, tuple[str, str], list[dict[str, Any]]]] = []
    allocated: set[str] = set()
    for group_kit, group_records in groups:
        batch_id = new_batch_id(document, store, group_records, extra_reserved=allocated)
        allocated.add(batch_id)
        key = (task_id, batch_id)
        stage_recordings(store, group_records, task_id, batch_id)
        staged_groups.append((group_kit, key, group_records))
    organize(store, document)
    planned_batches = [
        (group_kit, key, group_records, build_plan(store, document, scope=key, kit_override=group_kit))
        for group_kit, key, group_records in staged_groups
    ]
    return PlannedTask(loaded, document, kits, store, scan_result or {}, planned_batches)


def plan_entry_signatures(planned: PlannedTask) -> list[dict[str, Any]]:
    """提取用于核验预览与提交一致性的文件身份与配对签名。"""
    entries: list[dict[str, Any]] = []
    for _, key, _, plan in planned.planned_batches:
        for entry in plan.get("entries") or ():
            entries.append({
                "task": entry.get("task"),
                "batch": entry.get("batch") or key[1],
                "role": entry.get("role"),
                "take": entry.get("take"),
                "mapping_epoch": entry.get("mapping_epoch"),
                "arm": entry.get("arm"),
                "source": entry.get("source"),
                "serial": entry.get("serial"),
                "size_bytes": entry.get("size_bytes"),
                "mtime_ns": entry.get("mtime_ns"),
                "ctime_ns": entry.get("ctime_ns"),
                "dev": entry.get("dev"),
                "inode": entry.get("inode"),
            })
    entries.sort(key=lambda item: (str(item["batch"]), str(item["role"]), str(item["source"]), str(item["arm"])))
    return entries
