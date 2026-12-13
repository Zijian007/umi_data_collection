"""Discover INSV files and collect stable metadata.

扫描读取文件尾部和容器头部（序列号、时长）。已归档原片可由调用方识别并跳过。
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from insv_organizer.configuration.kit import KitCatalog, KitDefinition, as_kit_catalog
from insv_organizer.recordings.camera_identity import read_camera_serial
from insv_organizer.recordings.content import file_hash
from insv_organizer.recordings.store import RecordingStore

_CAPTURE_TIME = re.compile(r"VID_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})")
EXPECTED_WIDTH = 3840
EXPECTED_HEIGHT = 1920
EXPECTED_FPS = float(Fraction("60000/1001"))
FPS_TOLERANCE = 0.05
DEFAULT_SCAN_WORKERS = 8


def capture_time_from_name(name: str) -> str | None:
    match = _CAPTURE_TIME.search(name)
    if not match:
        return None
    try:
        return datetime(*(int(value) for value in match.groups())).isoformat(timespec="seconds")
    except ValueError:
        return None


def _parse_fps(raw: Any) -> float | None:
    if raw in (None, "", "0/0", "0", 0):
        return None
    try:
        value = float(Fraction(str(raw)))
    except (ValueError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def validate_x3_4k60(streams: Any, *, filename: str = "") -> str | None:
    """校验视频流是否符合 UMI 要求的 Insta360 X3 360 4K60（单路 3840×1920 @ 59.94 fps）。"""
    if not isinstance(streams, list):
        return "无法读取视频流元数据（文件可能损坏）"
    video_streams = [item for item in streams if isinstance(item, dict) and item.get("codec_type") == "video"]
    if not video_streams:
        return "未检测到视频流（文件可能损坏）"
    if len(video_streams) != 1:
        return f"检测到 {len(video_streams)} 路视频流（需单路 {EXPECTED_WIDTH}×{EXPECTED_HEIGHT} @ 59.94 fps）"
    stream = video_streams[0]
    try:
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
    except (TypeError, ValueError):
        width, height = 0, 0
    fps = _parse_fps(stream.get("avg_frame_rate")) or _parse_fps(stream.get("r_frame_rate"))
    if width <= 0 or height <= 0 or fps is None:
        return "无法解析视频分辨率或帧率（文件可能损坏）"
    if (width, height) == (EXPECTED_WIDTH, EXPECTED_HEIGHT) and abs(fps - EXPECTED_FPS) <= FPS_TOLERANCE:
        return None
    hint = ""
    if width == height:
        hint = "（疑似 5.7K 30fps 副镜头分离文件）" if "_10_" in filename else "（疑似 5.7K 30fps 模式）"
    return f"实测 {width}×{height} @ {fps:.2f} fps{hint}，需 {EXPECTED_WIDTH}×{EXPECTED_HEIGHT} @ 59.94 fps"


def probe_video(path: Path) -> tuple[float | None, str | None, str | None]:
    """读取时长、可选序列号并校验 X3 360 4K60 视频流，无需额外 Python 视频库。"""
    try:
        completed = subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            check=True, capture_output=True, text=True, timeout=60,
        )
        payload = json.loads(completed.stdout)
    except FileNotFoundError:
        return None, None, None
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return None, None, "无法解析视频容器（文件可能损坏或非有效录像）"
    duration = None
    format_data = payload.get("format", {})
    try:
        if format_data.get("duration") is not None:
            duration = float(format_data["duration"])
    except (TypeError, ValueError):
        duration = None
    tags = format_data.get("tags", {})
    serial = tags.get("serial") or tags.get("camera_serial") or tags.get("device_serial")
    format_error = validate_x3_4k60(payload.get("streams", []), filename=path.name)
    return duration, serial, format_error


def _unpack_probe(result: tuple[Any, ...]) -> tuple[float | None, str | None, str | None]:
    if len(result) == 2:
        return result[0], result[1], None
    return result[0], result[1], result[2]


def discover_invs(inbox: Path, *, recursive: bool, extensions: list[str], ignore_hidden: bool) -> list[Path]:
    iterator = inbox.rglob("*") if recursive else inbox.glob("*")
    normalized = {extension.lower() for extension in extensions}
    paths = set()
    for path in iterator:
        if not path.is_file() or path.suffix.lower() not in normalized:
            continue
        if ignore_hidden and any(part.startswith(".") for part in path.relative_to(inbox).parts):
            continue
        paths.add(path.resolve())
    return sorted(paths, key=lambda item: (item.name.lower(), str(item)))


def stat_identity(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    """返回用于校验源文件未被替换或追加的底层文件身份元组。"""
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def inbox_snapshot(
    inbox: Path,
    *,
    recursive: bool = True,
    extensions: list[str] | None = None,
    ignore_hidden: bool = True,
) -> list[dict[str, Any]]:
    """捕获收件箱内所有候选原片的文件路径与精确 stat 身份快照。"""
    if not inbox.is_dir():
        return []
    snapshot: list[dict[str, Any]] = []
    for path in discover_invs(
        inbox,
        recursive=recursive,
        extensions=extensions or [".insv"],
        ignore_hidden=ignore_hidden,
    ):
        try:
            st = path.stat()
        except OSError:
            continue
        snapshot.append({
            "path": str(path),
            "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "ctime_ns": st.st_ctime_ns,
            "dev": st.st_dev,
            "inode": st.st_ino,
        })
    return snapshot


def _inspect_file(
    path: Path,
    *,
    kits: KitCatalog | None,
    is_archived: Callable[[Path, int], bool] | None,
) -> tuple[str, Path, Any]:
    """线程安全的只读单文件探测：识别相机、已归档与 X3 4K60 格式。"""
    try:
        stat = path.stat()
        serial = read_camera_serial(path)
        if kits is not None and serial and kits.resolve_serial(serial) is None:
            return ("other_kit", path, serial)
        if is_archived and is_archived(path, stat.st_size):
            return ("archived", path, None)
        duration, ffprobe_serial, format_error = _unpack_probe(probe_video(path))
        serial = serial or ffprobe_serial
        after_stat = path.stat()
        if stat_identity(after_stat) != stat_identity(stat):
            return ("error", path, "扫描期间源文件发生变化，请等待写完后重新扫描")
        if kits is not None and serial and kits.resolve_serial(serial) is None:
            return ("other_kit", path, serial)
        if format_error:
            return (
                "invalid_format",
                path,
                {"path": str(path), "name": path.name, "reason": format_error, "camera_serial": serial},
            )
        return ("candidate", path, (after_stat, duration, serial))
    except (OSError, ValueError) as error:
        return ("error", path, str(error))


def scan(
    store: RecordingStore,
    inbox: Path,
    *,
    recursive: bool = True,
    extensions: list[str] | None = None,
    ignore_hidden: bool = True,
    kit: KitDefinition | KitCatalog | None = None,
    mapping_duration_threshold_seconds: float | None = None,
    is_archived: Callable[[Path, int], bool] | None = None,
    hash_file: Callable[[Path], str] | None = None,
    workers: int | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    if not inbox.is_dir():
        raise ValueError(f"扫描目录不存在：{inbox}")
    kits = as_kit_catalog(kit)
    hasher = hash_file or file_hash
    files = discover_invs(inbox, recursive=recursive, extensions=extensions or [".insv"], ignore_hidden=ignore_hidden)
    worker_count = min(
        len(files),
        workers if workers is not None else min(DEFAULT_SCAN_WORKERS, max(1, os.cpu_count() or 4)),
    )

    inspected: list[tuple[str, Path, Any] | None] = [None] * len(files)
    if worker_count <= 1:
        for index, path in enumerate(files, start=1):
            inspected[index - 1] = _inspect_file(path, kits=kits, is_archived=is_archived)
            if progress:
                progress(index, len(files), f"扫描 {path.name}")
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = {
                pool.submit(_inspect_file, path, kits=kits, is_archived=is_archived): (index, path)
                for index, path in enumerate(files)
            }
            done_count = 0
            for future in as_completed(futures):
                index, path = futures[future]
                inspected[index] = future.result()
                done_count += 1
                if progress:
                    progress(done_count, len(files), f"扫描 {path.name}")

    scanned_paths: set[str] = set()
    archived = 0
    indexed = 0
    duplicates: list[dict[str, str]] = []
    skipped_other_kit: dict[str, int] = {}
    invalid_format: list[dict[str, Any]] = []
    seen_by_size: dict[int, list[list[Any]]] = {}
    errors: list[dict[str, str]] = []

    for item in inspected:
        assert item is not None
        kind, path, payload = item
        if kind == "error":
            errors.append({"path": str(path), "reason": payload})
            continue
        if kind == "other_kit":
            store.discard_source_record(path, committed=False)
            scanned_paths.add(str(path))
            skipped_other_kit[payload] = skipped_other_kit.get(payload, 0) + 1
            continue
        if kind == "archived":
            store.discard_source_record(path, committed=False)
            scanned_paths.add(str(path))
            archived += 1
            continue
        if kind == "invalid_format":
            store.discard_source_record(path, committed=False)
            scanned_paths.add(str(path))
            invalid_format.append(payload)
            continue

        stat, duration, serial = payload
        try:
            bucket = seen_by_size.setdefault(stat.st_size, [])
            duplicate_of: Path | None = None
            current_digest: str | None = None
            if bucket:
                current_digest = hasher(path)
                for entry in bucket:
                    if entry[1] is None:
                        entry[1] = hasher(entry[0])
                    if entry[1] == current_digest:
                        duplicate_of = entry[0]
                        break
            if duplicate_of is not None:
                store.discard_source_record(path, committed=False)
                scanned_paths.add(str(path))
                duplicates.append({"path": str(path), "duplicate_of": str(duplicate_of)})
                continue
            bucket.append([path, current_digest])
            suggestion_role = None
            suggestion_reason = None
            if mapping_duration_threshold_seconds is not None and duration is not None and duration >= mapping_duration_threshold_seconds:
                suggestion_role = "mapping"
                suggestion_reason = f"时长 {duration:.1f}s ≥ 阈值 {mapping_duration_threshold_seconds:.1f}s"
            if is_archived:
                # A reused filename or an unavailable archived copy belongs in the inbox again.
                store.discard_source_record(path, committed=True)
            recording_id = store.upsert_recording({
                "source_path": str(path), "source_name": path.name, "size_bytes": stat.st_size,
                "modified_at": stat.st_mtime,
                "mtime_ns": stat.st_mtime_ns,
                "ctime_ns": stat.st_ctime_ns,
                "dev": stat.st_dev,
                "inode": stat.st_ino,
                "source_sha256": current_digest,
                "duration_seconds": duration,
                "camera_serial": serial,
                "captured_at": capture_time_from_name(path.name),
                "suggestion_role": suggestion_role,
                "suggestion_reason": suggestion_reason,
            })
            if kits is not None and serial:
                store.set_inferred_arm(recording_id, kits.arm_for_serial(serial))
            scanned_paths.add(str(path))
            indexed += 1
        except (OSError, ValueError) as error:
            errors.append({"path": str(path), "reason": str(error)})
    store.mark_missing_sources(scanned_paths)
    if progress:
        progress(len(files), len(files), "扫描完成")
    return {
        "discovered": len(files),
        "indexed": indexed,
        "archived": archived,
        "duplicates": duplicates,
        "skipped_other_kit": dict(sorted(skipped_other_kit.items())),
        "invalid_format": invalid_format,
        "errors": errors,
        "inbox_snapshot": inbox_snapshot(
            inbox,
            recursive=recursive,
            extensions=extensions,
            ignore_hidden=ignore_hidden,
        ),
    }
