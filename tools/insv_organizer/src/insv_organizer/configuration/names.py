"""Directory names used in the Organizer and UMI layouts."""

from __future__ import annotations

import re

# 与 UMI 的批次命名规则一致：只允许字母、数字、中文、下划线和连字符，且不能占用 UMI 的内部目录名。
BATCH_NAME = re.compile(r"[\w-]+")
RESERVED_BATCH_NAMES = {"archive", "cache", "runs", "versions", "maps", "mapping", "videos", "pending", "imports",
                        "results", "local_results", "kits", "sessions", "raw", "tasks", "datasets"}


def validate_batch_id(batch_id: str) -> None:
    if not BATCH_NAME.fullmatch(str(batch_id)) or batch_id in RESERVED_BATCH_NAMES:
        raise ValueError(f"名称只能包含字母、数字、中文、下划线和连字符，且不能是 UMI 内部目录名：{batch_id}")
