"""Load and validate the standalone INSV Organizer configuration."""

from __future__ import annotations

import math
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from insv_organizer.configuration.kit import (
    ARM_MODES,
    arm_label_zh,
    arm_mode_for_arms,
    catalog_arm_sets,
    discover_kits_for_arm,
    load_kits,
)
from insv_organizer.configuration.names import validate_batch_id
from insv_organizer.workflow.history import inspect_task_history

REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CONFIG = REPO_ROOT / "organize.yaml"
DEFAULT_WORKSPACE = REPO_ROOT / "tools/insv_organizer/.workspace"
STORAGE_YAML = REPO_ROOT / "config/operations/storage.yaml"


def default_data_root() -> Path | None:
    env_root = os.environ.get("UMI_DATA_ROOT", "").strip()
    if env_root:
        path = Path(env_root).expanduser()
        return (path if path.is_absolute() else (REPO_ROOT / path)).resolve()
    if STORAGE_YAML.is_file():
        with STORAGE_YAML.open("r", encoding="utf-8") as stream:
            doc = YAML(typ="safe").load(stream)
        if isinstance(doc, dict) and isinstance(doc.get("data_root"), str) and doc["data_root"].strip():
            path = Path(doc["data_root"].strip()).expanduser()
            return (path if path.is_absolute() else (REPO_ROOT / path)).resolve()
    return None


def _is_path_like_kit(value: str) -> bool:
    return "/" in value or value.endswith((".yaml", ".yml")) or value.startswith("~")


@dataclass(frozen=True)
class OrganizerConfig:
    source: Path
    document: dict[str, Any]
    inherited_from_batch: str | None = None
    inherited_fields: tuple[str, ...] = ()

    @property
    def task_id(self) -> str:
        return str(self.document["task"]["id"])

    @property
    def arm(self) -> str | None:
        raw = self.document.get("task", {}).get("arm")
        return str(raw) if isinstance(raw, str) and raw else None

    @property
    def inbox(self) -> Path:
        configured = self.document.get("paths", {}).get("inbox")
        if configured not in (None, ""):
            return self._path("paths", "inbox", required=True)
        return self.output_root / "raw" / self.task_id

    @property
    def output_root(self) -> Path:
        configured = self.document.get("paths", {}).get("output_root")
        if configured not in (None, ""):
            return self._path("paths", "output_root", required=True)
        root = default_data_root()
        if root is None:
            raise ValueError("配置项 paths.output_root 未填写，且未找到 config/operations/storage.yaml 的 data_root")
        return root

    @property
    def workspace(self) -> Path:
        configured = self.document.get("paths", {}).get("workspace")
        if configured not in (None, ""):
            return self._path("paths", "workspace", required=True)
        if self.source == DEFAULT_CONFIG.resolve():
            return DEFAULT_WORKSPACE.resolve()
        return (self.source.parent / ".workspace").resolve()

    @property
    def kits_root(self) -> Path:
        relative = Path("hardware/kits")
        candidates = (
            (self.output_root / relative).resolve(),
            (self.source.parent / relative).resolve(),
            (self.source.parent / "../.." / relative).resolve(),
            (self.source.parent / "../../../" / relative).resolve(),
            (self.source.parent / "../../umi_data_collection" / relative).resolve(),
            (REPO_ROOT / relative).resolve(),
        )
        for candidate in candidates:
            if candidate.is_dir() and any(candidate.glob("*/kit.yaml")):
                return candidate
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        return (self.output_root / relative).resolve()

    @property
    def kit_yamls(self) -> tuple[Path, ...]:
        paths = self.document.get("paths", {})
        if "kit" in paths:
            raw = paths["kit"]
            if isinstance(raw, str):
                items = [raw]
            elif isinstance(raw, list) and raw:
                items = raw
            else:
                raise ValueError("配置项 paths.kit 必须是非空套件名/路径或非空列表")
            resolved: list[Path] = []
            for item in items:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("配置项 paths.kit 中的每一项都必须是非空套件名或路径")
                entry = item.strip()
                if _is_path_like_kit(entry):
                    path = Path(entry).expanduser()
                    resolved.append(path if path.is_absolute() else (self.source.parent / path).resolve())
                else:
                    try:
                        validate_batch_id(entry)
                    except ValueError as error:
                        raise ValueError(f"配置项 paths.kit 无效，须为套件目录名或 .yaml 路径：{entry}") from error
                    resolved.append(self._resolve_kit_shorthand(entry))
            return tuple(resolved)
        arm = self.arm
        if arm is None:
            raise ValueError("必须填写 task.arm（left | right | dual）或 paths.kit")
        return discover_kits_for_arm(self.kits_root, arm)

    def _resolve_kit_shorthand(self, kit_name: str) -> Path:
        relative = Path("hardware/kits") / kit_name / "kit.yaml"
        primary = (self.output_root / relative).resolve()
        if primary.is_file():
            return primary
        fallbacks = (
            (self.source.parent / relative).resolve(),
            (self.source.parent / "../.." / relative).resolve(),
            (self.source.parent / "../../../" / relative).resolve(),
            (self.source.parent / "../../umi_data_collection" / relative).resolve(),
            (REPO_ROOT / relative).resolve(),
        )
        for candidate in fallbacks:
            if candidate.is_file():
                return candidate
        return primary

    @property
    def kit_yaml(self) -> Path:
        return self.kit_yamls[0]

    @property
    def run(self) -> dict[str, Any]:
        settings = self.document.get("run", {})
        return {
            "mode": settings.get("mode", "auto"),
            "confirm": settings.get("confirm", True),
        }

    @property
    def archive(self) -> dict[str, Any]:
        settings = self.document.get("archive", {})
        return {
            "dedup_scope": settings.get("dedup_scope", "all"),
            "pairing": {
                "enabled": True,
                "offset_spread_seconds": 3.0,
                "max_clock_offset_seconds": 120.0,
                **settings.get("pairing", {}),
            },
            "mapping": {
                "enabled": False,
                "duration_threshold_seconds": 120.0,
                **settings.get("mapping", {}),
            },
        }

    @property
    def web(self) -> dict[str, Any]:
        settings = self.document.get("web", {})
        preview = settings.get("preview", {})
        logging_cfg = settings.get("logging", {})
        raw_log_path = logging_cfg.get("file_path")
        if raw_log_path in (None, ""):
            log_path = self.workspace / "logs/organizer.log"
        else:
            candidate = Path(str(raw_log_path)).expanduser()
            log_path = candidate if candidate.is_absolute() else (self.source.parent / candidate).resolve()
        return {
            "host": settings.get("host", "127.0.0.1"),
            "port": settings.get("port", 9088),
            "open_browser": settings.get("open_browser", True),
            "preview": {
                "enabled": preview.get("enabled", True),
                "quick_duration_seconds": preview.get("quick_duration_seconds", 12),
            },
            "logging": {
                "enabled": logging_cfg.get("enabled", True),
                "file_path": str(log_path),
            },
        }

    def _path(self, section: str, key: str, *, required: bool = False, default: str | None = None) -> Path:
        value = self.document.get(section, {}).get(key, default)
        if value in (None, ""):
            if required:
                raise ValueError(f"配置项 {section}.{key} 必须填写")
            raise ValueError(f"配置项 {section}.{key} 没有可用路径")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"配置项 {section}.{key} 必须是非空路径字符串")
        path = Path(value).expanduser()
        return path if path.is_absolute() else (self.source.parent / path).resolve()

    def resolved_document(self) -> dict[str, Any]:
        """Return the runtime document with every filesystem path absolute."""
        document = deepcopy(self.document)
        document["paths"] = {
            "inbox": str(self.inbox),
            "output_root": str(self.output_root),
            "workspace": str(self.workspace),
            "kit_yaml": str(self.kit_yaml),
            "kit_yamls": [str(path) for path in self.kit_yamls],
        }
        document["run"] = self.run
        document["archive"] = self.archive
        document["web"] = self.web
        if self.inherited_from_batch:
            document["inherited"] = {
                "from_batch": self.inherited_from_batch,
                "fields": list(self.inherited_fields),
            }
        return document


def _apply_overrides(document: dict[str, Any], overrides: dict[str, Any]) -> None:
    if "task" in overrides and "id" in overrides["task"] and "inbox" not in (overrides.get("paths") or {}):
        if isinstance(document.get("paths"), dict):
            document["paths"].pop("inbox", None)
    if "task" in overrides and "arm" in overrides["task"] and "kit" not in (overrides.get("paths") or {}):
        if isinstance(document.get("paths"), dict):
            document["paths"].pop("kit", None)
    if "paths" in overrides and "kit" in overrides["paths"] and "arm" not in (overrides.get("task") or {}):
        if isinstance(document.get("task"), dict):
            document["task"].pop("arm", None)
    for section in ("task", "paths"):
        values = overrides.get(section)
        if not values:
            continue
        existing = document.get(section)
        if existing is None:
            existing = {}
            document[section] = existing
        elif not isinstance(existing, dict):
            raise ValueError(f"配置项 {section} 必须是映射对象")
        existing.update(values)


def _preview_output_root(source: Path, document: dict[str, Any]) -> Path:
    configured = (document.get("paths") or {}).get("output_root") if isinstance(document.get("paths"), dict) else None
    if isinstance(configured, str) and configured.strip():
        path = Path(configured.strip()).expanduser()
        return path if path.is_absolute() else (source.parent / path).resolve()
    root = default_data_root()
    if root is None:
        raise ValueError("配置项 paths.output_root 未填写，且未找到 config/operations/storage.yaml 的 data_root")
    return root


def load_config(path: str | Path, *, overrides: dict[str, Any] | None = None) -> OrganizerConfig:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"配置文件不存在：{source}")
    with source.open("r", encoding="utf-8") as stream:
        document = YAML(typ="safe").load(stream)
    if not isinstance(document, dict):
        raise ValueError("配置文件顶层必须是 YAML 对象")

    original_task = document.get("task") if isinstance(document.get("task"), dict) else {}
    original_task_id = original_task.get("id")
    cli_task = (overrides or {}).get("task") or {}
    cli_paths = (overrides or {}).get("paths") or {}
    cli_inbox_overridden = bool(cli_paths.get("inbox"))
    cli_task_overridden = bool(cli_task.get("id"))
    cli_arm_overridden = bool(cli_task.get("arm"))
    cli_kit_overridden = bool(cli_paths.get("kit"))
    cli_instruction_overridden = bool(cli_task.get("instruction"))

    if overrides:
        _apply_overrides(document, overrides)

    _validate_fields(document, "", {"task", "run", "archive", "web", "paths"})
    task = document.get("task", {})
    _validate_fields(task, "task", {"id", "arm", "instruction"})
    _text(task.get("id"), "task.id")
    try:
        validate_batch_id(task["id"])
    except ValueError as error:
        raise ValueError(f"配置项 task.id 无效，须为可用的目录名：{task['id']}") from error

    paths_cfg = document.get("paths", {})
    _validate_fields(paths_cfg, "paths", {"kit", "inbox", "output_root", "workspace"})

    switched_task = bool(cli_task_overridden and original_task_id and task["id"] != original_task_id)
    preview_root = _preview_output_root(source, document)
    history = inspect_task_history(preview_root, str(task["id"]))
    inherited_from_batch: str | None = None
    inherited_fields: list[str] = []

    if switched_task:
        if not cli_kit_overridden and isinstance(document.get("paths"), dict):
            document["paths"].pop("kit", None)
        if history.has_batches:
            if not cli_arm_overridden and not cli_kit_overridden:
                if len(history.arms_by_batch) > 1:
                    detail = "；".join(
                        f"{arm_label_zh(arms)}（{'、'.join(batches)}）"
                        for arms, batches in sorted(history.arms_by_batch.items())
                    )
                    raise ValueError(f"任务 {task['id']!r} 的历史批次存在不同手别（{detail}），无法自动继承手别，请先核对历史批次")
                inherited_mode = arm_mode_for_arms(history.arms or ())
                if inherited_mode is not None:
                    task["arm"] = inherited_mode
                    inherited_from_batch = history.latest_batch
                    inherited_fields.append("arm")
            if not cli_instruction_overridden:
                if history.latest_instruction:
                    task["instruction"] = history.latest_instruction
                    inherited_from_batch = history.latest_batch
                    inherited_fields.append("instruction")
                else:
                    raise ValueError(
                        f"任务 {task['id']!r} 的历史批次未记录任务指令，请在命令行补充 --instruction 或更新 organize.yaml"
                    )
        else:
            missing_parts: list[str] = []
            if not cli_arm_overridden and not cli_kit_overridden:
                missing_parts.append("--arm left|right|dual")
            if not cli_instruction_overridden:
                missing_parts.append('--instruction "<指令>"')
            if missing_parts:
                raise ValueError(
                    f"新任务 {task['id']!r} 与 organize.yaml 的 task.id {original_task_id!r} 不一致"
                    f"（防止旧任务手别/指令串台）；请更新根目录 organize.yaml，或在命令行补充 {' 与 '.join(missing_parts)}"
                )

    if "arm" in task:
        _text(task["arm"], "task.arm")
        if task["arm"] not in ARM_MODES:
            raise ValueError(f"配置项 task.arm 无效：{task['arm']!r}，可选 left / right / dual")
    if "instruction" in task:
        _text(task["instruction"], "task.instruction")

    _validate_run(document.get("run", {}))
    _validate_archive(document.get("archive", {}))
    _validate_web(document.get("web", {}))

    config = OrganizerConfig(
        source,
        document,
        inherited_from_batch=inherited_from_batch,
        inherited_fields=tuple(inherited_fields),
    )
    if not cli_task_overridden and config.inbox.name != config.task_id:
        if cli_inbox_overridden or config.inbox.parent.name == "raw":
            raise ValueError(
                f"扫描目录名 {config.inbox.name!r} 与当前配置的 task.id {config.task_id!r} 不一致"
                "（防止原片与任务配置串台）；请同步更新根目录 organize.yaml，或直接传入任务名/原片目录"
            )
    if not config.inbox.exists() or not config.inbox.is_dir():
        raise ValueError(f"paths.inbox 不是可读目录：{config.inbox}")

    kits = load_kits(config.kit_yamls)
    arm_sets = catalog_arm_sets(kits)
    if len(arm_sets) != 1:
        labels = "、".join(arm_label_zh(arms) for arms in sorted(arm_sets))
        raise ValueError(f"候选套件包含多种手别（{labels}），同一任务不能混用不同手别的套件")
    effective_arms = next(iter(arm_sets))
    if config.arm is not None and ARM_MODES[config.arm] != effective_arms:
        raise ValueError(
            f"配置冲突：task.arm 为 {config.arm}（{arm_label_zh(ARM_MODES[config.arm])}），"
            f"但 paths.kit（{'、'.join(kits.names)}）的手别为 {arm_label_zh(effective_arms)}"
        )
    if history.has_batches:
        if len(history.arms_by_batch) > 1:
            detail = "；".join(
                f"{arm_label_zh(arms)}（{'、'.join(batches)}）"
                for arms, batches in sorted(history.arms_by_batch.items())
            )
            raise ValueError(f"任务 {config.task_id!r} 的历史批次存在多种手别（{detail}），请先核对历史目录")
        if history.arms is not None and effective_arms != history.arms:
            batches = "、".join(history.arms_by_batch[history.arms])
            raise ValueError(
                f"手别冲突：任务 {config.task_id!r} 的历史批次（{batches}）手别为 {arm_label_zh(history.arms)}，"
                f"与当前配置的 {arm_label_zh(effective_arms)} 不一致；同一任务不可混用手别，"
                "请核对 organize.yaml 的 task.arm / paths.kit 或更换 task.id"
            )
    resolved_arm_mode = arm_mode_for_arms(effective_arms)
    if resolved_arm_mode is not None:
        document["task"]["arm"] = resolved_arm_mode

    for field, target_path in (("output_root", config.output_root), ("workspace", config.workspace)):
        if target_path.exists() and not target_path.is_dir():
            raise ValueError(f"配置项 paths.{field} 应指向目录：{target_path}")
    return config


def _text(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"配置项 {label} 必须是非空字符串")


def _number(value: Any, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"配置项 {label} 必须是正数")


def _validate_fields(settings: Any, label: str, allowed: set[str]) -> None:
    if not isinstance(settings, dict):
        raise ValueError(f"配置项 {label} 必须是 YAML 对象")
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError(f"配置项 {label or '配置文件顶层'} 含未知字段：{sorted(unknown, key=str)}")
    for key, value in settings.items():
        if value is None:
            field = f"{label}.{key}" if label else key
            raise ValueError(f"配置项 {field} 不接受 null，如需默认值请省略或注释该字段")


def _validate_switch(settings: Any, label: str, parameters: set[str]) -> None:
    _validate_fields(settings, label, {"enabled"} | parameters)
    if not isinstance(settings.get("enabled", True), bool):
        raise ValueError(f"配置项 {label}.enabled 必须是 true 或 false")


def _validate_run(run: Any) -> None:
    _validate_fields(run, "run", {"mode", "confirm"})
    mode = run.get("mode", "auto")
    if mode not in {"auto", "web"}:
        raise ValueError("配置项 run.mode 必须是 auto 或 web")
    if "confirm" in run and not isinstance(run["confirm"], bool):
        raise ValueError("配置项 run.confirm 必须是 true 或 false")


def _validate_archive(archive: Any) -> None:
    _validate_fields(archive, "archive", {"dedup_scope", "pairing", "mapping"})
    if archive.get("dedup_scope", "all") not in ("all", "task"):
        raise ValueError("配置项 archive.dedup_scope 必须是 all 或 task")
    for section, parameters in (
        ("mapping", {"duration_threshold_seconds"}),
        ("pairing", {"offset_spread_seconds", "max_clock_offset_seconds"}),
    ):
        settings = archive.get(section, {})
        label = f"archive.{section}"
        _validate_switch(settings, label, parameters)
        for key in parameters & settings.keys():
            _number(settings[key], f"{label}.{key}")


def _validate_web(web: Any) -> None:
    _validate_fields(web, "web", {"host", "port", "open_browser", "preview", "logging"})
    if "host" in web and (not isinstance(web["host"], str) or not web["host"].strip()):
        raise ValueError("配置项 web.host 必须是非空字符串")
    if "port" in web and (type(web["port"]) is not int or not 1 <= web["port"] <= 65535):
        raise ValueError("配置项 web.port 必须是 1 到 65535 之间的整数")
    if "open_browser" in web and not isinstance(web["open_browser"], bool):
        raise ValueError("配置项 web.open_browser 必须是 true 或 false")
    preview = web.get("preview", {})
    logging_cfg = web.get("logging", {})
    _validate_switch(preview, "web.preview", {"quick_duration_seconds"})
    _validate_switch(logging_cfg, "web.logging", {"file_path"})
    if "quick_duration_seconds" in preview:
        _number(preview["quick_duration_seconds"], "web.preview.quick_duration_seconds")
    if "file_path" in logging_cfg:
        _text(logging_cfg["file_path"], "web.logging.file_path")
