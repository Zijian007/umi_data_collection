"""左右手配对：两台相机时钟不对齐，只信任每台相机自身的先后顺序。

每台相机的任务视频按各自时钟排序后，第 i 段左手与第 i 段右手配成一个 take。
多一段或少一段会让之后的 take 全部错位，所以必须同时满足：
  1. 两台相机的待配对段数相等（一侧没有任何任务视频时按单手 take 处理）；
  2. 每对的“右手开始 − 左手开始”基本一致（时钟偏差恒定，只差按两次录制键的间隔），
     波动不超过 suggestions.pairing.offset_spread_seconds，并与本批次已有双手 take 一致；
  3. 这个差值的绝对值不超过 suggestions.pairing.max_clock_offset_seconds。只有一对时第 2 条无从比较，
     靠这一条拦住把相隔很久的两段单手视频配成一对。
不满足时不编号，由人工在网页处理（或改用网页忽略多余的试拍）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from statistics import median
from typing import Any

from insv_organizer.recordings.clock import aligned_seconds, capture_seconds, take_offsets
from insv_organizer.recordings.store import RecordingStore

def pairing_limits(config: dict[str, Any]) -> dict[str, float | bool]:
    pairing = config["suggestions"]["pairing"]
    return {
        "spread_seconds": pairing["offset_spread_seconds"],
        "max_offset_seconds": pairing["max_clock_offset_seconds"],
        "enabled": pairing["enabled"],
    }


@dataclass
class OrderedPairing:
    left: list[dict[str, Any]]
    right: list[dict[str, Any]]
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = field(default_factory=list)
    offset_seconds: float | None = None  # 右手相机时钟 − 左手相机时钟（含按键间隔）
    problem: str | None = None

    def report(self) -> list[str]:
        """两台相机各自的序列；配对失败时用来定位从哪一段开始错位。"""
        def clock(record: dict[str, Any]) -> str:
            seconds = capture_seconds(record)
            return datetime.fromtimestamp(seconds).strftime("%H:%M:%S") if seconds is not None else "--:--:--"

        lines = []
        for index in range(max(len(self.left), len(self.right))):
            left = self.left[index] if index < len(self.left) else None
            right = self.right[index] if index < len(self.right) else None
            delta = ""
            if left and right and capture_seconds(left) is not None and capture_seconds(right) is not None:
                delta = f"  差 {capture_seconds(right) - capture_seconds(left):+.0f}s"
            describe = lambda record: f"{clock(record)} {record['source_name']}" if record else "（无）"  # noqa: E731
            lines.append(f"  {index + 1:>3}. 左 {describe(left):<40} 右 {describe(right)}{delta}")
        return lines


def pair_in_order(records: list[dict[str, Any]], *, spread_seconds: float, max_offset_seconds: float,
                  enabled: bool = True, reference_offsets: list[float] | None = None) -> OrderedPairing:
    """按各自相机内的顺序配对待编号的任务视频；参考偏差来自本批次已有的双手 take。"""
    order = lambda record: (capture_seconds(record) or 0.0, record["source_name"])  # noqa: E731
    left = sorted((record for record in records if record.get("arm") == "left"), key=order)
    right = sorted((record for record in records if record.get("arm") == "right"), key=order)
    result = OrderedPairing(left, right)
    if not left or not right:
        return result  # 只有一侧有任务视频：单手 take，不存在错位
    if not enabled:
        result.problem = "已关闭双手任务自动配对，请在网页手动给左右手指定 take"
        return result
    if any(capture_seconds(record) is None for record in left + right):
        result.problem = "有视频无法从文件名读取录制时间，不能按顺序配对左右手"
        return result
    if len(left) != len(right):
        result.problem = (f"左手 {len(left)} 段、右手 {len(right)} 段任务视频，数量不等，无法按顺序配对；"
                          "通常是某台相机多了试拍或少录了一段，请忽略多余视频或手动指定 take")
        return result
    pairs = list(zip(left, right))
    offsets = [capture_seconds(right_clip) - capture_seconds(left_clip) for left_clip, right_clip in pairs]
    offsets.extend(reference_offsets or [])
    if max(offsets) - min(offsets) > spread_seconds:
        result.problem = (f"按顺序配对后，左右手开始时间差在 {min(offsets):+.0f}s 到 {max(offsets):+.0f}s 之间，"
                          f"波动超过 {spread_seconds:g}s，可能从某一段开始错位；请核对两台相机的视频序列")
        return result
    if max(abs(value) for value in offsets) > max_offset_seconds:
        result.problem = (f"按顺序配对后，左右手开始时间差达到 {max(offsets, key=abs):+.0f}s，"
                          f"超过 {max_offset_seconds:g}s，可能不是同一次操作；如果两台相机时钟确实差这么多，"
                          "请先给相机对时，或调大 suggestions.pairing.max_clock_offset_seconds")
        return result
    result.pairs = pairs
    result.offset_seconds = median(offsets)
    return result


def _take_number(take_id: str | None) -> int:
    if take_id and take_id.startswith("take_") and take_id[5:].isdigit():
        return int(take_id[5:])
    return 0


def pending_work(scoped: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [record for record in scoped
            if record.get("role") == "work" and not record.get("take_id") and record.get("arm") in {"left", "right"}
            and record.get("status") not in {"committed", "ignored"}]


def batch_pairing(store: RecordingStore, scene_id: str, batch_id: str, *, spread_seconds: float,
                  max_offset_seconds: float, enabled: bool = True) -> OrderedPairing:
    scoped = [record for record in store.list_recordings("all")
              if record.get("scene_id") == scene_id and record.get("batch_id") == batch_id]
    reference = take_offsets(scoped)
    return pair_in_order(pending_work(scoped), spread_seconds=spread_seconds, max_offset_seconds=max_offset_seconds,
                         enabled=enabled, reference_offsets=reference)


def assign_takes(store: RecordingStore, scene_id: str, batch_id: str, *, spread_seconds: float,
                 max_offset_seconds: float, enabled: bool = True) -> OrderedPairing:
    """为本批次还没有 take 的任务视频编号；配对检查不通过时不编号，返回原因。

    保留本批已分配的编号，待编号的任务按对齐后的时间继续编号。
    """
    scoped = [record for record in store.list_recordings("all")
              if record.get("scene_id") == scene_id and record.get("batch_id") == batch_id]
    pending = pending_work(scoped)
    reference = take_offsets(scoped)
    result = pair_in_order(pending, spread_seconds=spread_seconds, max_offset_seconds=max_offset_seconds,
                           enabled=enabled, reference_offsets=reference)
    if not pending or result.problem:
        return result
    if result.pairs:
        groups = [[left, right] for left, right in result.pairs]
        offset = result.offset_seconds
    else:
        groups = [[record] for record in pending]
        offset = median(reference) if reference else None
    groups.sort(key=lambda members: (min(aligned_seconds(record, offset) or 0.0 for record in members),
                                     members[0]["source_name"]))
    next_number = max((_take_number(record.get("take_id")) for record in scoped), default=0) + 1
    for index, members in enumerate(groups):
        for record in members:
            store.update_recording(record["id"], {"take_id": f"take_{next_number + index:03d}"})
    return result
