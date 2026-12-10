"""两台相机的时钟不对齐：文件名时间只在同一台相机内可比。

跨相机比较先把右手相机的时间换算到左手相机的时钟。换算量取本批次已配对 take 的
“右手开始 − 左手开始”中位数，它包含时钟偏差和按两次录制键的间隔。
"""

from __future__ import annotations

from datetime import datetime
from statistics import median
from typing import Any, Iterable


def capture_seconds(record: dict[str, Any]) -> float | None:
    """文件名中的录制开始时间（该相机自己的时钟），Unix 秒。"""
    value = record.get("captured_at")
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def take_offsets(records: Iterable[dict[str, Any]]) -> list[float]:
    """每个已编号的双手 take 的“右手开始 − 左手开始”。"""
    starts: dict[str, dict[str, float]] = {}
    for record in records:
        seconds = capture_seconds(record)
        if (record.get("role") == "work" and record.get("take_id") and record.get("arm") in {"left", "right"}
                and record.get("status") != "ignored" and seconds is not None):
            starts.setdefault(str(record["take_id"]), {})[record["arm"]] = seconds
    return [arms["right"] - arms["left"] for arms in starts.values() if {"left", "right"} <= arms.keys()]


def batch_offsets(records: Iterable[dict[str, Any]]) -> dict[tuple[str, str], float]:
    """每个有双手 take 的批次对应的相机时钟偏差。"""
    scoped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        if record.get("scene_id") and record.get("batch_id"):
            scoped.setdefault((str(record["scene_id"]), str(record["batch_id"])), []).append(record)
    offsets = {}
    for key, members in scoped.items():
        values = take_offsets(members)
        if values:
            offsets[key] = median(values)
    return offsets


def aligned_seconds(record: dict[str, Any], offset: float | None) -> float | None:
    """换算到左手相机时钟的录制开始时间；偏差未知时按 0 处理。"""
    seconds = capture_seconds(record)
    if seconds is None:
        return None
    return seconds - (offset or 0.0) if record.get("arm") == "right" else seconds


def batch_aligner(offsets: dict[tuple[str, str], float]):
    """返回 record → 对齐后秒数 的函数，每条记录按自己所在批次的偏差换算。"""

    def aligned(record: dict[str, Any]) -> float | None:
        return aligned_seconds(record, offsets.get((str(record.get("scene_id")), str(record.get("batch_id")))))

    return aligned
