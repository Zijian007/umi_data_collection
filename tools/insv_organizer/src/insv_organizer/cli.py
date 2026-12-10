"""Command-line entry point for the standalone organizer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from ruamel.yaml.error import YAMLError

from insv_organizer.configuration.app import OrganizerConfig, load_config
from insv_organizer.configuration.kit import load_kits
from insv_organizer.recordings.preview import prune_media
from insv_organizer.recordings.store import RecordingStore
from insv_organizer.workflow.auto import (
    capture_dates,
    describe_errors,
    describe_plan,
    group_recordings_by_kit,
    inbox_recordings,
    new_batch_id,
    stage_recordings,
)
from insv_organizer.workflow.commit import build_plan, commit
from insv_organizer.workflow.inbox import scan_inbox
from insv_organizer.workflow.pairing import batch_pairing, pairing_limits
from insv_organizer.workflow.timeline import organize

# 每次启动都从当前 inbox 重新建立索引，标注不跨重启保留。预览缓存按原片内容命名，
# 扫描后只保留当前 inbox 的部分（见 OrganizerApplication.refresh_media）；日志和提交记录保留备查。
SESSION_STATE = ("index.sqlite", "index.sqlite-journal")


def reset_session_state(workspace: Path) -> None:
    for name in SESSION_STATE:
        (workspace / name).unlink(missing_ok=True)
    prune_media(workspace, None)  # 上次中断留下的临时文件


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "app.yaml"


def build_parser() -> argparse.ArgumentParser:
    yes_help = "跳过本次人工确认，照常校验提交计划（仅 auto 生效）"
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--config", metavar="YAML",
                        help="基础配置 YAML 路径（默认 tools/insv_organizer/app.yaml，可用下方参数临时覆写）")
    common.add_argument("--inbox", metavar="目录",
                        help="覆写收件箱目录 paths.inbox（相对路径相对当前工作目录）")
    common.add_argument("--scene", metavar="场景名",
                        help="覆写场景名 scene.id")
    common.add_argument("--instruction", metavar="文本",
                        help="覆写任务指令 scene.instruction")
    common.add_argument("--kit", action="append", metavar="套件",
                        help="覆写候选套件 paths.kit，支持逗号分隔或多次传入（如 --kit single_right_844t,single_right_m6t5）")
    common.add_argument("--output-root", metavar="目录",
                        help="覆写输出根目录 paths.output_root（相对路径相对当前工作目录）")

    parser = argparse.ArgumentParser(
        prog="umi-organize.sh",
        parents=[common],
        description="整理 INSV 原片并按相机套件归档为采集批次（默认读 tools/insv_organizer/app.yaml，支持命令行直接覆写）",
        allow_abbrev=False,
    )
    parser.add_argument("--yes", "-y", dest="confirm", action="store_false", default=argparse.SUPPRESS, help=yes_help)
    commands = parser.add_subparsers(dest="command", metavar="命令",
                                     help="省略命令时直接按命令行 auto 运行；可选 auto / web / config check")
    commands.add_parser("web", parents=[common], allow_abbrev=False, help="打开网页交互整理")
    auto = commands.add_parser(
        "auto", parents=[common], argument_default=argparse.SUPPRESS, allow_abbrev=False,
        help="命令行自动整理：校验格式、内容去重、按套件分批并确认后归档",
        description="扫描收件箱并校验 X3 360 4K60 格式、按内容哈希跳过已归档和重复副本，"
                    "按候选套件自动分批编号 take；先展示归档计划，确认后才复制原片。")
    auto.add_argument("--yes", "-y", dest="confirm", action="store_false", help=yes_help)
    config = commands.add_parser("config", allow_abbrev=False, help="检查并打印生效配置")
    config.add_subparsers(dest="config_command", required=True).add_parser(
        "check", parents=[common], allow_abbrev=False, help="显示生效配置（含命令行覆写）"
    )
    return parser


def _resolve_cli_path(raw: str) -> str:
    if not raw.strip():
        return raw
    path = Path(raw).expanduser()
    return str(path if path.is_absolute() else (Path.cwd() / path).resolve())


def _parse_cli_kits(raw_kits: list[str]) -> list[str]:
    kits: list[str] = []
    for entry in raw_kits:
        for part in entry.split(","):
            name = part.strip()
            if not name:
                raise ValueError(f"--kit 参数包含空套件名：{entry!r}")
            kits.append(name)
    return kits


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    scene = {key: getattr(args, attr) for attr, key in (("scene", "id"), ("instruction", "instruction"))
             if hasattr(args, attr)}
    paths = {key: _resolve_cli_path(getattr(args, attr))
             for attr, key in (("inbox", "inbox"), ("output_root", "output_root"))
             if hasattr(args, attr)}
    if hasattr(args, "kit"):
        paths["kit"] = _parse_cli_kits(args.kit)
    return {section: values for section, values in (("scene", scene), ("paths", paths)) if values}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        overrides = _cli_overrides(args)
        loaded = load_config(getattr(args, "config", DEFAULT_CONFIG), overrides=overrides or None)
    except (OSError, ValueError, YAMLError) as error:
        print(f"配置错误：{error}", file=sys.stderr)
        return 2
    run = loaded.run
    enabled = [entry for entry in ("auto", "web") if run[entry]["enabled"]]
    if not enabled:
        print("配置错误：两个入口都已关闭，请将 run.web.enabled 或 run.auto.enabled 设为 true。", file=sys.stderr)
        return 2
    document = loaded.resolved_document()
    if args.command == "config":
        print(json.dumps(document, ensure_ascii=False, indent=2))
        return 0
    command = args.command or enabled[0]
    if command not in enabled:
        print(f"入口 {command} 已关闭。请将 run.{command}.enabled 设为 true。", file=sys.stderr)
        return 2
    try:
        store, scan_result = start_session(loaded)
        if command == "auto":
            assume_yes = not getattr(args, "confirm", run["auto"]["confirm"])
            return run_auto(loaded, store, assume_yes=assume_yes, scan_result=scan_result)
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    from insv_organizer.web.server import serve  # 自动模式不需要加载网页资源
    serve(document, loaded.workspace, store, scan_result=scan_result)
    return 0


def _red(text: str) -> str:
    if sys.stdout.isatty() and not os.environ.get("NO_COLOR"):
        return f"\033[31;1m{text}\033[0m"
    return text


def _print_invalid_format_warning(invalid_format: list[dict[str, Any]]) -> None:
    if not invalid_format:
        return
    print(_red(f"⚠ 警告：检测到 {len(invalid_format)} 个格式不符合 X3 360 4K60（3840×1920 @ 59.94 fps）的原片，已自动跳过（原文件未删除）："))
    for item in invalid_format:
        serial_part = f" [{item['camera_serial']}]" if item.get("camera_serial") else ""
        print(_red(f"  - {item['name']}{serial_part}：{item['reason']}"))


def start_session(loaded: OrganizerConfig) -> tuple[RecordingStore, dict]:
    document = loaded.resolved_document()
    kits = load_kits(loaded.kit_yamls)
    workspace = loaded.workspace
    loaded.output_root.mkdir(parents=True, exist_ok=True)
    reset_session_state(workspace)
    store = RecordingStore(workspace / "index.sqlite")
    print(f"配置有效：{loaded.source}")
    print(f"场景名称：{document['scene']['id']}（套件：{'、'.join(kits.names)}）")
    print(f"扫描目录：{loaded.inbox}")
    print(f"输出目录：{loaded.output_root}")
    print(f"工作目录：{workspace}")
    result = scan_inbox(store, document, kits,
                        progress=lambda done, total, message: print(f"[{done}/{total}] {message}"))
    notes: list[str] = []
    if result["archived"]:
        notes.append(f"跳过已归档原片 {result['archived']} 个")
    dup_count = len(result.get("duplicates") or ())
    if dup_count:
        notes.append(f"跳过同批重复副本 {dup_count} 个")
    other_kit = result.get("skipped_other_kit") or {}
    if other_kit:
        total_other = sum(other_kit.values())
        detail = "、".join(f"{serial}: {count}" for serial, count in other_kit.items())
        notes.append(f"跳过非当前 kit 原片 {total_other} 个（{detail}）")
    invalid_format = result.get("invalid_format") or []
    if invalid_format:
        notes.append(f"跳过格式不符原片 {len(invalid_format)} 个")
    suffix = f"，{'，'.join(notes)}" if notes else ""
    print(f"扫描完成：发现 {result['discovered']} 个，索引 {result['indexed']} 个{suffix}")
    _print_invalid_format_warning(invalid_format)
    if result["errors"]:
        print(f"扫描异常：{len(result['errors'])} 个")
    return store, result


def run_auto(loaded: OrganizerConfig, store: RecordingStore, *, assume_yes: bool,
             scan_result: dict | None = None) -> int:
    document = loaded.resolved_document()
    kits = load_kits(loaded.kit_yamls)
    invalid_format = (scan_result or {}).get("invalid_format") or []
    records = inbox_recordings(store)
    if not records:
        other_kit = (scan_result or {}).get("skipped_other_kit") or {}
        if other_kit:
            detail = "、".join(f"{serial}: {count}" for serial, count in other_kit.items())
            kit_names = "、".join(kits.names)
            print(f"收件箱没有属于当前 kit（{kit_names}）的待整理视频"
                  f"（已跳过其他相机：{detail}；如需整理请切换 paths.kit）")
        elif invalid_format:
            print("收件箱没有符合 X3 360 4K60 格式的待整理视频")
        else:
            print("收件箱没有待整理的视频")
        return 0
    scene = document["scene"]
    scene_id = scene["id"]
    groups = group_recordings_by_kit(records, kits)
    staged_groups: list[tuple[Any, tuple[str, str], list[dict[str, Any]]]] = []
    allocated: set[str] = set()
    for group_kit, group_records in groups:
        batch_id = new_batch_id(document, store, group_records, extra_reserved=allocated)
        allocated.add(batch_id)
        key = (scene_id, batch_id)
        stage_recordings(store, group_records, scene_id, batch_id)
        staged_groups.append((group_kit, key, group_records))
    organize(store, document)
    planned_batches = [
        (group_kit, key, group_records, build_plan(store, document, scope=key, kit_override=group_kit))
        for group_kit, key, group_records in staged_groups
    ]

    print()
    total_errors = sum(len(plan["errors"]) for _, _, _, plan in planned_batches)
    if total_errors:
        web_hint = ("请改用网页处理" if document["run"]["web"]["enabled"] else
                    "可开启 run.web.enabled 后在网页处理")
        print(f"有 {total_errors} 段视频无法自动整理，未提交任何文件。{web_hint}。")
        for _, (batch_scene, batch_id), _, plan in planned_batches:
            if not plan["errors"]:
                continue
            pairing = batch_pairing(store, batch_scene, batch_id, **pairing_limits(document))
            if pairing.problem:
                print(f"左右手配对：{pairing.problem}")
                print("两台相机各自按时间排序的任务视频（时间为各自相机的时钟）：")
                print("\n".join(pairing.report()))
            print("\n".join(describe_errors(plan)))
        return 1

    total_entries = 0
    for group_kit, (_, batch_id), group_records, plan in planned_batches:
        dates = capture_dates(group_records)
        if len(dates) > 1:
            print(f"注意：批次 {batch_id} 的视频跨 {len(dates)} 天（{'、'.join(dates)}），将全部放进同一批次 {batch_id}")
        kit_arms = set(group_kit.serial_to_arm.values()) if group_kit is not None else set()
        print("\n".join(describe_plan(plan, loaded.output_root, kit_arms)))
        total_entries += len(plan["entries"])
    print(f"任务指令：{scene.get('instruction', '未配置任务指令')}")
    batch_note = f"（共 {len(planned_batches)} 个批次）" if len(planned_batches) > 1 else ""
    print(f"共 {total_entries} 段视频{batch_note}。核验 SHA-256 后发布新批次，SD 卡原片保留。")
    if invalid_format:
        print()
        _print_invalid_format_warning(invalid_format)
    if assume_yes:
        print("本次已设置跳过人工确认")
    elif not confirm("确认提交？[y/N] "):
        print("已取消，未提交任何文件")
        return 1

    committed_total = 0
    committed_batches: list[dict[str, Any]] = []
    journals: list[str] = []
    for group_kit, key, _, _ in planned_batches:
        result = commit(store, document, progress=lambda done, total, message: print(f"[{done}/{total}] {message}"),
                        scope=key, kit_override=group_kit)
        committed_total += result["committed"]
        journals.append(result["journal"])
        committed_batches.extend(result["batches"])
    print(f"提交完成：{committed_total} 段，提交记录 {'，'.join(journals)}")
    for batch in committed_batches:
        print(f"批次目录 {batch['path']}\n在 {batch['working_directory']} 运行\n  {batch['command']}")
    return 0


def confirm(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in {"y", "yes"}
    except EOFError:  # 非交互环境且没有 --yes：视为取消
        print()
        return False


if __name__ == "__main__":
    raise SystemExit(main())
