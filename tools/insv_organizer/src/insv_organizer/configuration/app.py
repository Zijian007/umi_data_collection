"""Load and validate the standalone INSV Organizer configuration."""

from __future__ import annotations

import math
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from insv_organizer.configuration.kit import load_kits
from insv_organizer.configuration.names import validate_batch_id

AUTO_OPTIONS = {"confirm"}
WEB_OPTIONS = {"host", "port", "open_browser"}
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


@dataclass(frozen=True)
class OrganizerConfig:
    source: Path
    document: dict[str, Any]

    @property
    def task_id(self) -> str:
        return str(self.document["task"]["id"])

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
    def kit_yamls(self) -> tuple[Path, ...]:
        paths = self.document.get("paths", {})
        if "kit" in paths:
            raw = paths["kit"]
            if isinstance(raw, str):
                items = [raw]
            elif isinstance(raw, list) and raw:
                items = raw
            else:
                raise ValueError("配置项 paths.kit 必须是非空套件目录名或非空列表")
            resolved: list[Path] = []
            for item in items:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("配置项 paths.kit 中的每一项都必须是非空套件目录名")
                kit_name = item.strip()
                try:
                    validate_batch_id(kit_name)
                except ValueError as error:
                    raise ValueError(f"配置项 paths.kit 无效，须为套件目录名：{kit_name}") from error
                resolved.append(self._resolve_kit_shorthand(kit_name))
            return tuple(resolved)
        return (self._path("paths", "kit_yaml", required=True),)

    def _resolve_kit_shorthand(self, kit_name: str) -> Path:
        relative = Path("hardware/kits") / kit_name / "kit.yaml"
        primary = (self.output_root / relative).resolve()
        if primary.is_file():
            return primary
        fallbacks = (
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
            "web": {"enabled": False, "host": "127.0.0.1", "port": 9088, "open_browser": True,
                    **settings.get("web", {})},
            "auto": {"enabled": True, "confirm": True, **settings.get("auto", {})},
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
            "inbox": str(self.inbox), "output_root": str(self.output_root),
            "workspace": str(self.workspace),
            "kit_yaml": str(self.kit_yaml),
            "kit_yamls": [str(path) for path in self.kit_yamls],
        }
        document["run"] = self.run
        document["archive"] = {"dedup_scope": "all", **document.get("archive", {})}
        suggestions = document.get("suggestions", {})
        document["suggestions"] = {
            "mapping": {"enabled": False, "duration_threshold_seconds": 120.0, **suggestions.get("mapping", {})},
            "pairing": {"enabled": True, "offset_spread_seconds": 3.0, "max_clock_offset_seconds": 120.0,
                        **suggestions.get("pairing", {})},
        }
        document["preview"] = {"enabled": True, "quick_duration_seconds": 12, **document.get("preview", {})}
        document["logging"] = {
            "enabled": document.get("logging", {}).get("enabled", True),
            "file_path": str(self._path("logging", "file_path", default=str(self.workspace / "logs/organizer.log"))),
        }
        return document


def _apply_overrides(document: dict[str, Any], overrides: dict[str, Any]) -> None:
    if "task" in overrides and "id" in overrides["task"] and "inbox" not in (overrides.get("paths") or {}):
        if isinstance(document.get("paths"), dict):
            document["paths"].pop("inbox", None)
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
        if section == "paths" and "kit" in values:
            existing.pop("kit_yaml", None)
        existing.update(values)


def load_config(path: str | Path, *, overrides: dict[str, Any] | None = None) -> OrganizerConfig:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"配置文件不存在：{source}")
    with source.open("r", encoding="utf-8") as stream:
        document = YAML(typ="safe").load(stream)
    if not isinstance(document, dict):
        raise ValueError("配置文件顶层必须是 YAML 对象")
    original_task_id = document.get("task", {}).get("id") if isinstance(document.get("task"), dict) else None
    cli_inbox_overridden = bool((overrides or {}).get("paths", {}).get("inbox"))
    cli_task_overridden = bool((overrides or {}).get("task", {}).get("id"))
    cli_instruction_overridden = bool((overrides or {}).get("task", {}).get("instruction"))
    if overrides:
        _apply_overrides(document, overrides)
    _validate_fields(document, "", {"run", "paths", "task", "archive", "suggestions", "preview", "logging"})
    task = document.get("task", {})
    _validate_fields(task, "task", {"id", "name", "instruction"})
    _text(task.get("id"), "task.id")
    try:
        validate_batch_id(task["id"])
    except ValueError as error:
        raise ValueError(f"配置项 task.id 无效，须为可用的目录名：{task['id']}") from error
    for key in ("name", "instruction"):
        if key in task:
            _text(task[key], f"task.{key}")
    paths_cfg = document.get("paths", {})
    _validate_fields(paths_cfg, "paths", {"inbox", "output_root", "workspace", "kit", "kit_yaml"})
    if "kit" in paths_cfg and "kit_yaml" in paths_cfg:
        raise ValueError("配置项 paths.kit 与 paths.kit_yaml 不能同时填写，请二选一")
    archive = document.get("archive", {})
    _validate_fields(archive, "archive", {"dedup_scope"})
    if archive.get("dedup_scope", "all") not in ("all", "task"):
        raise ValueError("配置项 archive.dedup_scope 必须是 all 或 task")
    _validate_suggestions(document.get("suggestions", {}))
    _validate_run(document.get("run", {}))
    preview = document.get("preview", {})
    logging = document.get("logging", {})
    _validate_switch(preview, "preview", {"quick_duration_seconds"})
    _validate_switch(logging, "logging", {"file_path"})
    if "file_path" in logging:
        _text(logging["file_path"], "logging.file_path")
    _number(preview.get("quick_duration_seconds", 12), "preview.quick_duration_seconds")

    config = OrganizerConfig(source, document)
    if cli_task_overridden and original_task_id and config.task_id != original_task_id and not cli_instruction_overridden:
        raise ValueError(
            f"目标任务 {config.task_id!r} 与配置文件的 task.id {original_task_id!r} 不一致"
            "（防止旧任务指令串台）；请更新根目录 organize.yaml 的 task.id 与 task.instruction，"
            "或在命令行补充 --instruction"
        )
    if not cli_task_overridden and config.inbox.name != config.task_id:
        if cli_inbox_overridden or config.inbox.parent.name == "raw":
            raise ValueError(
                f"扫描目录名 {config.inbox.name!r} 与当前配置的 task.id {config.task_id!r} 不一致"
                "（防止原片与任务指令串台）；请同步更新根目录 organize.yaml 的 task.id 与 task.instruction，"
                "或在命令行补充 --instruction"
            )
    if not config.inbox.exists() or not config.inbox.is_dir():
        raise ValueError(f"paths.inbox 不是可读目录：{config.inbox}")
    load_kits(config.kit_yamls)  # UMI 的 collection.yaml 要求 kit；左右手也只以 kit 为准
    for field, path in (("output_root", config.output_root), ("workspace", config.workspace)):
        if path.exists() and not path.is_dir():
            raise ValueError(f"配置项 paths.{field} 应指向目录：{path}")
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
            raise ValueError(f"配置项 {field} 不接受 null，如需默认值请省略该字段")


def _validate_switch(settings: Any, label: str, parameters: set[str]) -> None:
    _validate_fields(settings, label, {"enabled"} | parameters)
    if not isinstance(settings.get("enabled", True), bool):
        raise ValueError(f"配置项 {label}.enabled 必须是 true 或 false")


def _validate_suggestions(suggestions: Any) -> None:
    _validate_fields(suggestions, "suggestions", {"mapping", "pairing"})
    for section, parameters in (
        ("mapping", {"duration_threshold_seconds"}),
        ("pairing", {"offset_spread_seconds", "max_clock_offset_seconds"}),
    ):
        settings = suggestions.get(section, {})
        label = f"suggestions.{section}"
        _validate_switch(settings, label, parameters)
        for key in parameters & settings.keys():
            _number(settings[key], f"{label}.{key}")


def _validate_run(run: Any) -> None:
    _validate_fields(run, "run", {"web", "auto"})
    web = run.get("web", {})
    auto = run.get("auto", {})
    _validate_switch(web, "run.web", WEB_OPTIONS)
    _validate_switch(auto, "run.auto", AUTO_OPTIONS)
    _validate_web_options(web)
    for key in AUTO_OPTIONS:
        if key in auto and not isinstance(auto[key], bool):
            raise ValueError(f"配置项 run.auto.{key} 必须是 true 或 false")


def _validate_web_options(settings: dict) -> None:
    if "host" in settings and (not isinstance(settings["host"], str) or not settings["host"].strip()):
        raise ValueError("配置项 run.web.host 必须是非空字符串")
    if "port" in settings and (type(settings["port"]) is not int or not 1 <= settings["port"] <= 65535):
        raise ValueError("配置项 run.web.port 必须是 1 到 65535 之间的整数")
    if "open_browser" in settings and not isinstance(settings["open_browser"], bool):
        raise ValueError("配置项 run.web.open_browser 必须是 true 或 false")
