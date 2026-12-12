"""批次时间线：按录制时间自动编排建图轮次和任务，并整理成页面使用的事件序列。"""

from __future__ import annotations

from typing import Any

from insv_organizer.recordings.clock import batch_aligner, batch_offsets
from insv_organizer.recordings.preview import media_key
from insv_organizer.workflow.pairing import assign_takes, pairing_limits
from insv_organizer.recordings.store import RecordingStore


def _labelled_batches(store: RecordingStore) -> set[tuple[str, str]]:
    return {(str(record["task_id"]), str(record["batch_id"])) for record in store.list_recordings("all")
            if record.get("role") in {"mapping", "work"} and record.get("task_id") and record.get("batch_id")
            and record.get("status") not in {"committed", "ignored"}}


def organize(store: RecordingStore, config: dict[str, Any], *, reset_batch: tuple[str, str] | None = None) -> None:
    """补齐所有批次的结构：缺编号的任务按各相机顺序配对后编号，缺轮次的建图按时间生成 epoch。

    先配对任务：已配对的双手 take 给出两台相机的时钟偏差，建图轮次合并和排序都需要它。
    只填缺失值，人工改过的轮次和 take 都保留。reset_batch 先清空该批次未提交视频的
    轮次与 take，再完整地重新编排。
    """
    limits = pairing_limits(config)
    if reset_batch is not None:
        for record in store.list_recordings("all"):
            if ((record.get("task_id"), record.get("batch_id")) == reset_batch
                    and record.get("status") not in {"committed", "ignored"}
                    and record.get("role") in {"mapping", "work"}):
                store.update_recording(record["id"], {"mapping_epoch": None, "take_id": None})
    batches = sorted(_labelled_batches(store))
    for task_id, batch_id in batches:
        assign_takes(store, task_id, batch_id, **limits)
    records = store.list_recordings("all")
    missing_epochs = [record["id"] for record in records
                      if record.get("role") == "mapping" and not record.get("mapping_epoch")
                      and record.get("status") not in {"committed", "ignored"}]
    if missing_epochs:
        store.infer_mapping_epochs(
            missing_epochs, limits["spread_seconds"],
            clock_offsets=batch_offsets(records))


def _recording_view(record: dict[str, Any], issues: dict[int, list[str]]) -> dict[str, Any]:
    return {
        "id": record["id"], "name": record["source_name"], "captured_at": record.get("captured_at"),
        "duration_seconds": record.get("duration_seconds"), "size_bytes": record.get("size_bytes"),
        "camera_serial": record.get("camera_serial"), "arm": record.get("arm"), "role": record.get("role"),
        "status": record.get("status"), "take_id": record.get("take_id"), "mapping_epoch": record.get("mapping_epoch"),
        "review_note": record.get("review_note"),
        "suggestion_role": record.get("suggestion_role"), "suggestion_reason": record.get("suggestion_reason"),
        "issues": issues.get(record["id"], []), "media_key": media_key(record),
    }


def _lanes(members: list[dict[str, Any]]) -> dict[str, Any]:
    """把同一事件的视频放进 left/right 泳道；只有一段时标记为 shared（共享建图横跨两列）。"""
    lanes: dict[str, Any] = {"left": None, "right": None, "extra": []}
    for member in members:
        if member["arm"] in {"left", "right"} and lanes[member["arm"]] is None:
            lanes[member["arm"]] = member
        else:
            lanes["extra"].append(member)
    return lanes


def _batch_events(records: list[dict[str, Any]], issues: dict[int, list[str]],
                  offsets: dict[tuple[str, str], float]) -> list[dict[str, Any]]:
    aligned = batch_aligner(offsets)
    order: dict[int, float] = {record["id"]: aligned(record) for record in records if aligned(record) is not None}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        if record.get("role") == "mapping":
            key = ("map", record.get("mapping_epoch") or f"#{record['id']}")
        else:
            key = ("take", record.get("take_id") or f"#{record['id']}")
        groups.setdefault(key, []).append(_recording_view(record, issues))
    events = []
    for (kind, label), members in groups.items():
        members.sort(key=lambda member: (order.get(member["id"], 0.0), member["name"]))
        event = {
            "kind": kind, "label": None if label.startswith("#") else label,
            "captured_at": members[0]["captured_at"],
            "aligned_at": min((order[member["id"]] for member in members if member["id"] in order), default=None),
            "committed": all(member["status"] == "committed" for member in members),
            "shared": kind == "map" and len(members) == 1,
            **_lanes(members),
        }
        events.append(event)
    events.sort(key=lambda event: (event["aligned_at"] is None, event["aligned_at"] or 0.0, event["kind"] != "map"))
    return events


def build_timeline(store: RecordingStore, plan: dict[str, Any]) -> dict[str, Any]:
    issues = {int(item["id"]): item["errors"] for item in plan["errors"]}
    offsets = {tuple(key.split("/", 1)): value for key, value in plan.get("clock_offsets", {}).items()}
    records = store.list_recordings("all")
    inbox, ignored, batches = [], [], {}
    for record in records:
        if record.get("status") == "ignored":
            ignored.append(_recording_view(record, issues))
        elif record.get("role") in {"mapping", "work"} and record.get("task_id") and record.get("batch_id"):
            batches.setdefault((str(record["task_id"]), str(record["batch_id"])), []).append(record)
        else:
            inbox.append(_recording_view(record, issues))

    def by_time(item: dict[str, Any]) -> tuple[bool, str, str]:
        return (item["captured_at"] is None, item["captured_at"] or "", item["name"])

    return {
        "batches": [
            {"task_id": task_id, "batch_id": batch_id,
             "events": _batch_events(scoped, issues, offsets),
             "issues": sum(1 for record in scoped if record["id"] in issues),
             "pending": sum(1 for record in scoped if record.get("status") != "committed")}
            for (task_id, batch_id), scoped in sorted(batches.items())
        ],
        "inbox": sorted(inbox, key=by_time),
        "ignored": sorted(ignored, key=by_time),
    }
