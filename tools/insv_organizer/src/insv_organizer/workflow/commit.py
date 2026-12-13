"""Validate and commit reviewed recordings into the organized layout."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import tempfile
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from insv_organizer.configuration.app import default_data_root
from insv_organizer.configuration.kit import (
    KitCatalog,
    KitDefinition,
    arm_label_zh,
    as_kit_catalog,
    load_kit,
    load_kits,
)
from insv_organizer.configuration.names import validate_batch_id
from insv_organizer.recordings.clock import batch_aligner, batch_offsets, take_offsets
from insv_organizer.recordings.content import CHUNK_SIZE, FileHashCache, file_hash
from insv_organizer.recordings.store import RecordingStore
from insv_organizer.workflow.history import inspect_task_history
from insv_organizer.workflow.pairing import pair_in_order, pairing_limits, pending_work

_SAFE_NAME = re.compile(r"[^\w.-]+")


def safe_name(value: str, fallback: str) -> str:
    normalized = _SAFE_NAME.sub("_", value.strip()).strip(".")
    return normalized or fallback


def copy_with_hash(source: Path, target: Path) -> str:
    """复制的同时计算源文件 SHA-256：原片只读一遍，扫描阶段因此不必预先读完整张卡。"""
    digest = hashlib.sha256()
    with source.open("rb") as reader, target.open("wb") as writer:
        while chunk := reader.read(CHUNK_SIZE):
            digest.update(chunk)
            writer.write(chunk)
    shutil.copystat(source, target)
    return digest.hexdigest()


def timeline_sequence(captured_at: str | None) -> int | None:
    """录制开始的 Unix 秒（该相机自己的时钟）；无法解析时返回 None。"""
    if not captured_at:
        return None
    try:
        return int(datetime.fromisoformat(captured_at).timestamp())
    except ValueError:
        return None


def recording_issues(recording: dict[str, Any], task_id: str,
                     take_problem: str | None = None,
                     kit: KitDefinition | KitCatalog | None = None) -> list[dict[str, str]]:
    """单段视频自身的阻塞问题；批次级问题（建图结构、地图轮次、目标路径）在 build_plan 中检查。"""
    issues: list[dict[str, str]] = []

    def add(code: str, message: str) -> None:
        issues.append({"code": code, "message": message})

    role = recording.get("role")
    task = recording.get("task_id")
    if recording.get("status") == "missing":
        add("missing", "源文件不在 inbox；找回文件后重新扫描")
    if role not in {"mapping", "work", "ignore"}:
        add("role", "必须选择视频用途")
    if not task:
        add("task", "必须填写任务")
    elif task != task_id:
        add("task", f"录像任务 {task} 与配置的 task.id {task_id} 不一致")
    if not recording.get("batch_id"):
        add("batch", "录像尚未编入批次")
    else:
        try:
            validate_batch_id(recording["batch_id"])
        except ValueError as error:
            add("batch", str(error))
    if role == "mapping" and not recording.get("mapping_epoch"):
        add("mapping_epoch", "建图视频必须有建图轮次（可按时间自动生成）")
    if role == "work":
        arm = recording.get("arm")
        arm_missing = arm not in {"left", "right"}
        serial = recording.get("camera_serial")
        kits = as_kit_catalog(kit)
        if kits is not None and serial:
            resolved = kits.resolve_serial(serial)
            if resolved is None:
                bound = ", ".join(f"{a}={s}" for s, a in sorted(kits.serial_to_arm.items(), key=lambda kv: kv[1])) or "无"
                kit_label = f"{kits.kits[0].name}/kit.yaml" if len(kits.kits) == 1 else f"候选 kit（{'、'.join(kits.names)}）"
                add("arm", f"相机序列号 {serial} 未在当前 {kit_label} 中配置夹爪侧别（已绑定：{bound}）")
            else:
                matched_kit, expected_arm = resolved
                if arm != expected_arm:
                    add(
                        "arm",
                        f"相机序列号 {serial} 在当前 {matched_kit.name}/kit.yaml 中绑定为 {expected_arm}，"
                        f"与当前标注侧别 {arm or '未选择'} 不一致（请重新扫描）",
                    )
        elif arm_missing:
            if not serial:
                add("arm", "无法从视频读取相机序列号，且未手动选择夹爪侧别")
            else:
                add("arm", "操作任务必须选择夹爪侧别")
        if not recording.get("take_id"):
            if take_problem:
                add("take", take_problem)
            elif arm_missing:
                add("take", "因夹爪侧别未知，无法自动分配任务编号 take")
            else:
                add("take", "操作任务必须填写任务编号 take")
        else:
            try:
                validate_batch_id(recording["take_id"])
            except ValueError:
                add("take", "任务编号只能使用字母、数字、中文、下划线和连字符，且不能占用内部目录名")
    if role in {"mapping", "work"} and timeline_sequence(recording.get("captured_at")) is None:
        add("captured_at", "无法从文件名读取录制时间（需要 VID_YYYYMMDD_HHMMSS），不能确定与地图的先后顺序")
    return issues


def target_path(recording: dict[str, Any], output_root: Path, *, mapping_dual: bool = False) -> Path:
    task = safe_name(recording["task_id"], "task")
    batch = safe_name(recording.get("batch_id") or "batch", "batch")
    source_name = safe_name(Path(recording["source_name"]).stem, "recording") + ".insv"
    if recording["role"] == "mapping":
        mapping_root = output_root / "tasks" / task / batch / "mapping"
        epoch = safe_name(recording.get("mapping_epoch") or "epoch_001", "epoch_001")
        if mapping_dual:
            arm = recording.get("arm") or "unknown"
            return mapping_root / epoch / arm / source_name
        return mapping_root / epoch / source_name
    arm = recording.get("arm") or "unknown"
    take = safe_name(recording.get("take_id") or "take_001", "take_001")
    # UMI's current batch contract keeps takes directly under the batch root.
    return output_root / "tasks" / task / batch / take / arm / source_name


def _batch_maps(records: list[dict[str, Any]], aligned) -> dict[tuple[str, str], dict[str, float]]:
    """每个批次的建图轮次及对齐到左手相机时钟的录制时间。"""
    maps: dict[tuple[str, str], dict[str, float]] = {}
    for record in records:
        if record.get("role") == "mapping" and record.get("mapping_epoch") and record.get("status") != "ignored":
            key = (str(record.get("task_id")), str(record.get("batch_id")))
            epochs = maps.setdefault(key, {})
            started = aligned(record)
            if started is not None:
                epoch = record["mapping_epoch"]
                epochs[epoch] = min(epochs.get(epoch, started), started)
    return maps


def _take_problems(records: list[dict[str, Any]], limits: dict[str, float | bool]) -> dict[tuple[str, str], str]:
    scoped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        if record.get("task_id") and record.get("batch_id"):
            scoped.setdefault((record["task_id"], record["batch_id"]), []).append(record)
    problems = {}
    for key, members in scoped.items():
        result = pair_in_order(pending_work(members), **limits, reference_offsets=take_offsets(members))
        if result.problem:
            problems[key] = result.problem
    return problems


def _load_configured_kits(config: dict[str, Any]) -> KitCatalog:
    paths = config.get("paths", {})
    raw_paths = paths.get("kit_yamls")
    if isinstance(raw_paths, list) and raw_paths:
        return load_kits(raw_paths)
    return load_kits([paths["kit_yaml"]])


def build_plan(store: RecordingStore, config: dict[str, Any], *,
               scope: tuple[str, str] | None = None,
               kit_override: KitDefinition | None = None) -> dict[str, Any]:
    errors: dict[int, dict[str, Any]] = {}
    entries: list[dict[str, Any]] = []
    output_root = Path(config["paths"]["output_root"]).expanduser().resolve()
    task = config["task"]
    records = store.list_recordings("all")
    if scope is not None:
        records = [row for row in records if (row.get("task_id"), row.get("batch_id")) == scope]
    offsets = batch_offsets(records)
    aligned = batch_aligner(offsets)
    batch_maps = _batch_maps(records, aligned)
    take_problems = _take_problems(records, pairing_limits(config))

    def reject(recording: dict[str, Any], code: str, message: str) -> None:
        item = errors.setdefault(recording["id"], {
            "id": recording["id"], "name": recording["source_name"], "errors": [], "issues": []})
        item["errors"].append(message)
        item["issues"].append(code)

    kits = as_kit_catalog(kit_override) if kit_override is not None else _load_configured_kits(config)
    assert kits is not None
    candidates: list[dict[str, Any]] = []
    for recording in records:
        if recording.get("status") in {"committed", "ignored"}:
            continue
        issues = recording_issues(recording, task["id"],
                                  take_problems.get((str(recording.get("task_id")), str(recording.get("batch_id")))),
                                  kit=kits)
        for issue in issues:
            reject(recording, issue["code"], issue["message"])
        if not issues:
            candidates.append(recording)
    scoped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for recording in candidates:
        scoped.setdefault((recording["task_id"], recording["batch_id"]), []).append(recording)
    dual_mapping_ids: set[int] = set()
    decisions: dict[str, dict[str, Any]] = {}
    for key, members in scoped.items():
        task_id, batch = key
        batch_root = output_root / "tasks" / task_id / safe_name(batch, "batch")
        maps = _group_by([row for row in members if row["role"] == "mapping"], "mapping_epoch")
        takes = _group_by([row for row in members if row["role"] == "work"], "take_id")
        epochs = batch_maps.get(key, {})
        matched_kits = []
        for candidate_kit in kits.kits:
            if any(kits.kit_for_serial(row.get("camera_serial")) == candidate_kit for row in members):
                matched_kits.append(candidate_kit)
        mixed_kits = len(matched_kits) > 1
        batch_kit = kit_override or (matched_kits[0] if len(matched_kits) == 1 else kits.kits[0])
        conflict = batch_root.exists() or batch_root.is_symlink()
        decisions[f"{task_id}/{batch}"] = {
            "path": str(batch_root),
            "kit": None if mixed_kits else batch_kit.name,
            "kit_yaml": None if mixed_kits else str(batch_kit.source),
            "batch_conflict": conflict,
            "instruction": task.get("instruction"),
        }
        if mixed_kits:
            names = "、".join(item.name for item in matched_kits)
            for member in members:
                reject(member, "kit", f"同一批次不能混用多个 kit（{names}），请拆分为独立批次")
            continue
        history = inspect_task_history(output_root, task_id)
        if history.has_batches and history.arms is not None and batch_kit.arms != history.arms:
            hist_batches = "、".join(history.arms_by_batch[history.arms])
            for member in members:
                reject(
                    member,
                    "arm",
                    f"手别冲突：任务 {task_id} 的历史批次（{hist_batches}）为 {arm_label_zh(history.arms)}，"
                    f"与当前 kit（{batch_kit.name}，{arm_label_zh(batch_kit.arms)}）不一致",
                )
            continue
        if conflict:
            for member in members:
                reject(member, "target", f"批次目录已存在，请重新生成批次编号：{batch_root}")
            continue
        epoch_sequences: dict[int, set[str]] = {}
        for epoch, start in epochs.items():
            epoch_sequences.setdefault(int(start), set()).add(epoch)
        for epoch, group in maps.items():
            arms = {row.get("arm") for row in group}
            if len(group) > 2 or (len(group) == 2 and arms != {"left", "right"}):
                problem = f"{epoch} 只能是一段共享建图，或 left/right 各一段双手建图"
            elif len(epoch_sequences[int(epochs[epoch])]) > 1:
                problem = f"{epoch} 与其他建图轮次开始时间相同，请核对录像或合并为同一轮"
            else:
                if len(group) == 2:
                    dual_mapping_ids.update(row["id"] for row in group)
                continue
            for row in group:
                reject(row, "mapping_group", problem)
        for take, group in takes.items():
            arms = {row["arm"] for row in group}
            issues = []
            if len(arms) != len(group):
                issues.append(("take", f"{take} 每只手只能有一段原片"))
            if batch_kit and not arms.issubset(batch_kit.serial_to_arm.values()):
                issues.append(("arm", f"{take} 使用了当前 kit 未配置的手"))
            for row in group:
                for code, message in issues:
                    reject(row, code, message)
    for recording in candidates:
        if recording["id"] in errors:
            continue
        target = target_path(recording, output_root, mapping_dual=recording["id"] in dual_mapping_ids)
        if target.resolve() != target:
            reject(recording, "target", "目标路径经过符号链接，请检查目标目录")
            continue
        entries.append({
            "id": recording["id"], "source": recording["source_path"], "target": str(target),
            "role": recording["role"], "task": recording["task_id"], "batch": recording.get("batch_id"),
            "mapping_epoch": recording.get("mapping_epoch"),
            "take": recording.get("take_id"),
            "arm": recording.get("arm"),
            "duration_seconds": recording.get("duration_seconds"),
            "serial": recording.get("camera_serial"), "captured_at": recording.get("captured_at"),
            "aligned_at": aligned(recording),
            "size_bytes": recording.get("size_bytes"),
            "mtime_ns": recording.get("mtime_ns"),
            "ctime_ns": recording.get("ctime_ns"),
            "dev": recording.get("dev"),
            "inode": recording.get("inode"),
            "source_sha256": recording.get("source_sha256"),
        })
    issue_counts: dict[str, int] = {}
    target_entries: dict[Path, list[dict[str, Any]]] = {}
    for entry in entries:
        target_entries.setdefault(Path(entry["target"]).resolve(), []).append(entry)
    by_id = {recording["id"]: recording for recording in candidates}
    for shared in target_entries.values():
        if len(shared) > 1:
            for entry in shared:
                reject(by_id[entry["id"]], "target", f"多个原片指向同一目标：{entry['target']}")
    for error in errors.values():
        for code in set(error["issues"]):
            issue_counts[code] = issue_counts.get(code, 0) + 1
    return {
        "ready": not errors and bool(entries),
        "entries": entries,
        "errors": list(errors.values()),
        "issue_counts": issue_counts,
        "batches": decisions,
        "clock_offsets": {f"{task_id}/{batch}": offset for (task_id, batch), offset in offsets.items()},
    }


def _verify_source_stat(source: Path, stat: os.stat_result, expected: dict[str, Any]) -> None:
    checks = (
        ("size_bytes", stat.st_size),
        ("mtime_ns", stat.st_mtime_ns),
        ("ctime_ns", stat.st_ctime_ns),
        ("dev", stat.st_dev),
        ("inode", stat.st_ino),
    )
    for field, actual in checks:
        recorded = expected.get(field)
        if recorded is not None and actual != recorded:
            raise ValueError(f"原片在扫描后发生变化，请重新扫描后再提交：{source}")


def commit(store: RecordingStore, config: dict[str, Any],
           progress: Callable[[int, int, str], None] | None = None, *,
           scope: tuple[str, str] | None = None,
           kit_override: KitDefinition | None = None) -> dict[str, Any]:
    plan = build_plan(store, config, scope=scope, kit_override=kit_override)
    if plan["errors"]:
        raise ValueError(plan["errors"][0]["errors"][0])
    entries = sorted(plan["entries"], key=lambda entry: entry["role"] != "mapping")
    if not entries:
        raise ValueError("没有可提交的视频")
    batches = {(entry["task"], entry["batch"]) for entry in entries}
    if len(batches) != 1:
        raise ValueError("请一次提交一个批次")
    task_id, batch = batches.pop()
    decision = plan["batches"][f"{task_id}/{batch}"]
    batch_root = Path(decision["path"])
    batch_kit_path = Path(decision["kit_yaml"] or config["paths"]["kit_yaml"])
    for entry in entries:
        source_path = Path(entry["source"])
        if not source_path.is_file():
            raise ValueError(f"原片不存在：{entry['source']}")
        _verify_source_stat(source_path.resolve(), source_path.resolve().stat(), entry)

    commit_id = uuid.uuid4().hex
    journal = []
    batch_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".organizer-", dir=batch_root.parent) as directory:
        staged = Path(directory) / batch
        for index, entry in enumerate(entries):
            source = Path(entry["source"]).resolve()
            target = staged / Path(entry["target"]).relative_to(batch_root)
            if progress:
                progress(index, len(entries), f"复制 {source.name}")
            before_stat = source.stat()
            _verify_source_stat(source, before_stat, entry)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = copy_with_hash(source, target)
            after_stat = source.stat()
            if (after_stat.st_dev, after_stat.st_ino, after_stat.st_size, after_stat.st_mtime_ns, after_stat.st_ctime_ns) != (
                before_stat.st_dev, before_stat.st_ino, before_stat.st_size, before_stat.st_mtime_ns, before_stat.st_ctime_ns
            ):
                raise ValueError(f"原片在复制期间发生变化，请等待写完并重新扫描后再提交：{source}")
            if entry.get("source_sha256") is not None and digest != entry["source_sha256"]:
                raise ValueError(f"原片内容与扫描时摘要不一致，请重新扫描后再提交：{source}")
            if file_hash(target) != digest:
                raise ValueError(f"SHA-256 校验失败：{source}")
            journal.append({**entry, "source": str(source), "sha256": digest})
        _write_collection(staged, journal, config, batch_root, kit_path=batch_kit_path)
        try:
            batch_root.mkdir()
        except FileExistsError as error:
            raise ValueError(f"批次目录已存在，请重新生成批次编号：{batch_root}") from error
        try:
            os.replace(staged, batch_root)
        except OSError:
            batch_root.rmdir()
            raise

    journal_path = Path(config["paths"]["workspace"]) / "journals" / f"{commit_id}.json"
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(journal_path, lambda stream: json.dump(
        {"commit_id": commit_id, "entries": journal}, stream, ensure_ascii=False, indent=2))
    workspace_raw = config.get("paths", {}).get("workspace")
    if workspace_raw:
        hash_cache = FileHashCache(Path(workspace_raw) / "hash_cache.json")
        for entry in journal:
            for candidate in (Path(entry["source"]), Path(entry["target"])):
                try:
                    hash_cache.record(candidate, entry["sha256"])
                except OSError:
                    continue
        hash_cache.save()
    for entry in journal:
        store.update_artifact(entry["id"], committed_path=entry["target"], commit_id=commit_id, status="committed")
    umi_root = batch_kit_path.resolve().parents[3]
    configured_data_root = default_data_root()
    if configured_data_root is not None and batch_root.resolve().is_relative_to(configured_data_root / "tasks"):
        argument: Path | str = f"{task_id}/{batch}"
    elif batch_root.is_relative_to(umi_root):
        argument = batch_root.relative_to(umi_root)
    else:
        argument = batch_root
    result = {"task": task_id, "batch": batch, "kit": batch_kit_path.parent.name, "path": str(batch_root),
              "working_directory": str(umi_root),
              "takes": len(_group_by(entries, "take")), "recordings": len(entries),
              "command": shlex.join(["./umi-solve.sh", str(argument)])}
    if progress:
        progress(len(entries), len(entries), "提交完成")
    return {"commit_id": commit_id, "committed": len(entries), "journal": str(journal_path), "batches": [result]}


def _collection_recordings(entries: list[dict[str, Any]], batch_root: Path, *,
                           shared: bool = False) -> dict[str, Any]:
    # 建图与任务共用对齐后的相机时钟，以便 UMI 按同一时间轴选图。
    recordings = {}
    for entry in entries:
        reference = {
            "path": Path(entry["target"]).relative_to(batch_root).as_posix(),
            "sha256": entry["sha256"],
        }
        for field in ("serial", "captured_at"):
            if entry[field] is not None:
                reference[field] = entry[field]
        recordings["shared" if shared else entry["arm"]] = reference
    return {"sequence": int(min(entry["aligned_at"] for entry in entries)), "recordings": recordings}


def _write_collection(staged: Path, entries: list[dict[str, Any]], config: dict[str, Any],
                      batch_root: Path, *, kit_path: Path | None = None) -> None:
    resolved_kit_path = kit_path or Path(config["paths"]["kit_yaml"])
    kit = load_kit(resolved_kit_path)
    assert kit is not None
    task_meta = {}
    if value := config["task"].get("instruction"):
        task_meta["instruction"] = value
    mapping_entries = [entry for entry in entries if entry["role"] == "mapping"]
    work_entries = [entry for entry in entries if entry["role"] == "work"]
    mapping = {
        epoch: _collection_recordings(group, batch_root, shared=len(group) == 1)
        for epoch, group in sorted(_group_by(mapping_entries, "mapping_epoch").items())
    }
    capture = {
        "kit": resolved_kit_path.parent.name,
        "arms": sorted(set(kit.serial_to_arm.values())),
        **task_meta,
        "mapping": mapping,
        "takes": {take: _collection_recordings(group, batch_root)
                  for take, group in sorted(_group_by(work_entries, "take").items())},
    }
    document = {"schema_version": 3, "capture": capture}
    yaml = YAML()
    yaml.width = 4096
    _atomic_write(staged / "collection.yaml", lambda stream: yaml.dump(document, stream))


def _atomic_write(path, write) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            write(stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _group_by(entries: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        value = entry.get(key)
        if value:
            grouped.setdefault(str(value), []).append(entry)
    return grouped
