"""不开网页的自动整理：接受收件箱的全部建议，按时间编排批次，生成提交计划。

与网页上“按建议加入当前批次”完全相同：长视频为建图、其余为操作录制，左右手取自 kit，
再由 organize 按各相机自身的顺序配对左右手、为 take 编号并生成建图轮次。
配对检查不通过时不编号，build_plan 会报告原因，整批不提交。
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from insv_organizer.configuration.kit import KitCatalog, KitDefinition
from insv_organizer.recordings.store import RecordingStore

MIDNIGHT_CONTINUITY_SECONDS = 1800.0


def inbox_recordings(store: RecordingStore) -> list[dict[str, Any]]:
    """收件箱中尚未处理的视频（与网页收件箱一致）。"""
    return sorted((record for record in store.list_recordings("all")
                   if record.get("status") not in {"committed", "ignored", "missing"}
                   and not (record.get("task_id") and record.get("batch_id"))),
                  key=lambda record: (record.get("captured_at") or "", record["source_name"]))


def _parse_captured_at(record: dict[str, Any]) -> datetime | None:
    raw = record.get("captured_at")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def capture_dates(records: list[dict[str, Any]]) -> list[str]:
    dates = set()
    for record in records:
        parsed = _parse_captured_at(record)
        if parsed is not None:
            dates.add(parsed.strftime("%Y%m%d"))
    return sorted(dates)


def split_records_by_date(
    records: list[dict[str, Any]],
    *,
    continuity_seconds: float = MIDNIGHT_CONTINUITY_SECONDS,
) -> list[list[dict[str, Any]]]:
    """按录制日期拆分同套件录像；跨午夜连续拍摄或双手轻微跨 0 点时钟差（间隔 <= continuity_seconds）不误拆。"""
    if len(records) <= 1:
        return [list(records)] if records else []
    dated: list[tuple[datetime, dict[str, Any]]] = []
    undated: list[dict[str, Any]] = []
    for record in records:
        parsed = _parse_captured_at(record)
        if parsed is None:
            undated.append(record)
        else:
            dated.append((parsed, record))
    if not dated:
        return [list(undated)]
    dated.sort(key=lambda item: (item[0], item[1]["source_name"]))
    chunks: list[list[dict[str, Any]]] = []
    current_chunk: list[dict[str, Any]] = [dated[0][1]]
    chunk_date = dated[0][0].date()
    prev_dt = dated[0][0]
    for cur_dt, record in dated[1:]:
        same_day = cur_dt.date() == chunk_date
        continuous_midnight = (cur_dt - prev_dt).total_seconds() <= continuity_seconds
        if same_day or continuous_midnight:
            current_chunk.append(record)
        else:
            chunks.append(current_chunk)
            current_chunk = [record]
            chunk_date = cur_dt.date()
        prev_dt = cur_dt
    chunks.append(current_chunk)
    if undated:
        chunks[0].extend(undated)
    return chunks


def next_batch_id(output_root: Path, task_id: str, date: str, *, reserved: set[str] | None = None) -> str:
    """<日期>_<三位序号>，序号取该任务下同一天已有批次的最大值 + 1。"""
    task_root = output_root / "tasks" / task_id
    pattern = re.compile(rf"{re.escape(date)}_(\d{{3,}})")
    names = {entry.name for entry in task_root.iterdir()} if task_root.is_dir() else set()
    used = [int(match.group(1)) for name in names | (reserved or set()) if (match := pattern.fullmatch(name))]
    return f"{date}_{max(used, default=0) + 1:03d}"


def new_batch_id(config: dict[str, Any], store: RecordingStore, records: list[dict[str, Any]], *,
                 extra_reserved: set[str] | None = None) -> str:
    dates = capture_dates(records)
    if not dates:
        raise ValueError("无法从文件名读取录制日期，请核对并恢复相机生成的原始文件名")
    task_id = config["task"]["id"]
    reserved = {row["batch_id"] for row in store.list_recordings("all")
                if row["task_id"] == task_id and row["batch_id"]}
    if extra_reserved:
        reserved |= set(extra_reserved)
    return next_batch_id(Path(config["paths"]["output_root"]), task_id, dates[0], reserved=reserved)


def group_recordings_by_kit(
    records: list[dict[str, Any]],
    kits: KitCatalog | None,
) -> list[tuple[KitDefinition | None, list[dict[str, Any]]]]:
    """按「候选 kit + 录制日期」分组待整理视频（CLI 与网页共用）；按最早录制时间与候选 kit 顺序排列。"""
    if not records:
        return []
    if kits is None:
        return [(None, chunk) for chunk in split_records_by_date(records)]
    if len(kits.kits) == 1:
        return [(kits.kits[0], chunk) for chunk in split_records_by_date(records)]
    kit_by_source = {kit.source: kit for kit in kits.kits}
    kit_order = {kit.source: idx for idx, kit in enumerate(kits.kits)}
    grouped: dict[Path | None, list[dict[str, Any]]] = {}
    for record in records:
        matched = kits.kit_for_serial(record.get("camera_serial"))
        grouped.setdefault(matched.source if matched is not None else None, []).append(record)

    expanded: list[tuple[Path | None, list[dict[str, Any]]]] = []
    for source, members in grouped.items():
        for chunk in split_records_by_date(members):
            expanded.append((source, chunk))

    def sort_key(item: tuple[Path | None, list[dict[str, Any]]]) -> tuple[bool, str, int]:
        source, members = item
        earliest = min((row.get("captured_at") or "" for row in members), default="")
        return (source is None, earliest, kit_order.get(source, len(kit_order)) if source is not None else len(kit_order))

    return [(kit_by_source.get(source) if source is not None else None, members)
            for source, members in sorted(expanded, key=sort_key)]


def stage_recordings(store: RecordingStore, records: list[dict[str, Any]], task_id: str, batch: str) -> None:
    for record in records:
        role = "mapping" if record.get("suggestion_role") == "mapping" else "work"
        store.update_recording(record["id"], {"role": role, "task_id": task_id, "batch_id": batch})


def _format_member_file(entry: dict[str, Any]) -> str:
    arm = entry.get("arm") or "共享"
    name = Path(entry["source"]).name
    duration = entry.get("duration_seconds")
    if isinstance(duration, (int, float)) and duration > 0:
        return f"{arm}={name} ({duration:.1f}s)"
    return f"{arm}={name}"


def describe_plan(plan: dict[str, Any], output_root: Path, kit_arms: set[str]) -> list[str]:
    """按批次列出建图轮次和 take（含左右手、时长与目标路径），供命令行确认。"""
    lines: list[str] = []
    single_arm_takes: list[str] = []
    batches: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in plan["entries"]:
        batches.setdefault((entry["task"], entry["batch"]), []).append(entry)
    for (task_id, batch), entries in sorted(batches.items()):
        kit_name = (plan.get("batches", {}).get(f"{task_id}/{batch}") or {}).get("kit")
        kit_tag = f" [kit: {kit_name}]" if kit_name else ""
        lines.append(f"批次 {task_id}/{batch}{kit_tag}：{output_root / 'tasks' / task_id / batch}")
        offset = plan.get("clock_offsets", {}).get(f"{task_id}/{batch}")
        if offset is not None:
            lines.append(f"  右手相机比左手相机的文件名时间{'晚' if offset >= 0 else '早'} {abs(offset):.1f}s"
                         "（时钟偏差 + 按键间隔），采集顺序已按此换算")
        events: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for entry in entries:
            key = ("map", entry["mapping_epoch"]) if entry["role"] == "mapping" else ("take", entry["take"])
            events.setdefault(key, []).append(entry)
        ordered = sorted(events.items(), key=lambda item: (min(e["aligned_at"] for e in item[1]), item[0][0] != "map"))
        for (kind, label), members in ordered:
            members.sort(key=lambda entry: entry.get("arm") or "")
            files = "  ".join(_format_member_file(entry) for entry in members)
            if kind == "map":
                shape = "双手建图" if len(members) == 2 else "共享建图"
                lines.append(f"  [建图] {label}（{shape}）  {files}")
            else:
                arms = {entry.get("arm") for entry in members}
                shape = "双手" if arms == {"left", "right"} else "单手"
                if shape == "单手" and len(kit_arms) == 2:
                    single_arm_takes.append(f"{batch}/{label}")
                shape_tag = f"（{shape}）" if len(kit_arms) > 1 else ""
                lines.append(f"  [录制] {label}{shape_tag}  {files}")
    if single_arm_takes:
        lines.append(f"注意：{len(single_arm_takes)} 个 take 找不到另一只手配对，将按单手录制提交："
                     + "、".join(single_arm_takes))
    return lines


def describe_errors(plan: dict[str, Any]) -> list[str]:
    return [f"  {item['name']}：{'；'.join(item['errors'])}" for item in plan["errors"]]
