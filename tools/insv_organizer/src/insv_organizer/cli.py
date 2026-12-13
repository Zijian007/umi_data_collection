"""Command-line entry point for the standalone organizer."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ruamel.yaml.error import YAMLError

from insv_organizer.configuration.app import DEFAULT_CONFIG, REPO_ROOT, OrganizerConfig, default_data_root, load_config
from insv_organizer.configuration.kit import (
    ARM_MODES,
    KitCatalog,
    arm_label_zh,
    discover_kits_for_serials,
    load_kits,
)
from insv_organizer.recordings.preview import prune_media
from insv_organizer.recordings.scanner import inbox_snapshot
from insv_organizer.recordings.store import RecordingStore
from insv_organizer.workflow.auto import (
    capture_dates,
    describe_errors,
    describe_plan,
)
from insv_organizer.workflow.commit import commit
from insv_organizer.workflow.inbox import scan_inbox
from insv_organizer.workflow.pairing import batch_pairing, pairing_limits
from insv_organizer.workflow.planning import PlannedTask, plan_entry_signatures, prepare_task_plan

# 每次启动都从当前 inbox 重新建立索引，标注不跨重启保留。预览缓存按原片内容命名，
# 扫描后只保留当前 inbox 的部分（见 OrganizerApplication.refresh_media）；日志和提交记录保留备查。
SESSION_STATE = ("index.sqlite", "index.sqlite-journal")
SOLVE_SCRIPT = REPO_ROOT / "umi-solve.sh"
PLAIN_PROGRESS_ENV = "UMI_PLAIN_PROGRESS"
PLAIN_PROGRESS_INTERVAL_S = 1.0


def reset_session_state(workspace: Path) -> None:
    for name in SESSION_STATE:
        (workspace / name).unlink(missing_ok=True)
    prune_media(workspace, None)  # 上次中断留下的临时文件


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="umi-organize.sh",
        description="整理 INSV 原片并按相机套件与日期归档为任务采集批次（默认读根目录 organize.yaml；已有任务补采支持一次传多个任务名并自动继承历史手别与指令）",
        allow_abbrev=False,
    )
    parser.add_argument("targets", nargs="*", metavar="任务名或目录",
                        help="可选一个或多个任务名或原片目录路径（省略时按根目录 organize.yaml 扫描 raw/<task.id>）")
    parser.add_argument("--config", metavar="YAML", default=argparse.SUPPRESS,
                        help="配置文件路径（默认根目录 organize.yaml）")
    parser.add_argument("--arm", choices=tuple(ARM_MODES), default=argparse.SUPPRESS,
                        help="单次覆写手别 task.arm（left / right / dual，自动匹配 hardware/kits/ 下对应套件）")
    parser.add_argument("--instruction", metavar="文本", default=argparse.SUPPRESS,
                        help="单次覆写任务指令 task.instruction（切到新任务时须同步提供）")
    parser.add_argument("--kit", action="append", metavar="套件", default=argparse.SUPPRESS,
                        help="覆写候选套件 paths.kit，支持逗号分隔或多次传入（套件名或 .yaml 路径）")
    parser.add_argument("--output-root", metavar="目录", default=argparse.SUPPRESS,
                        help="覆写数据根目录 paths.output_root（省略时继承 config/operations/storage.yaml 的 data_root）")
    parser.add_argument("--yes", "-y", dest="confirm", action="store_false", default=argparse.SUPPRESS,
                        help="跳过本次人工确认，照常校验提交计划")
    parser.add_argument("--solve", action="store_true", default=argparse.SUPPRESS,
                        help="归档完成后立即调用 umi-solve.sh 对任务全批次增量求解轨迹")
    parser.add_argument("--export", action="store_true", default=argparse.SUPPRESS,
                        help="归档并求解轨迹后，自动将该任务全部有效批次增量导出为 LeRobot 数据集（隐含 --solve）")
    parser.add_argument("--show-config", action="store_true", default=False,
                        help="只输出生效配置 JSON，不扫描原片也不写入文件")
    parser.add_argument("--expected-plan", metavar="JSON", default=argparse.SUPPRESS,
                        help=argparse.SUPPRESS)
    return parser


def _resolve_cli_path(raw: str) -> str:
    if not raw.strip():
        return raw
    path = Path(raw).expanduser()
    return str(path if path.is_absolute() else (Path.cwd() / path).resolve())


def _is_path_target(raw: str) -> bool:
    candidate = Path(raw).expanduser()
    return (
        candidate.is_absolute()
        or "/" in raw
        or raw in (".", "..")
        or raw.startswith("~")
        or candidate.exists()
    )


def _parse_cli_kits(raw_kits: list[str]) -> list[str]:
    kits: list[str] = []
    for entry in raw_kits:
        for part in entry.split(","):
            name = part.strip()
            if not name:
                raise ValueError(f"--kit 参数包含空套件名：{entry!r}")
            kits.append(name)
    return kits


def _cli_overrides(args: argparse.Namespace, target: str | None = None) -> dict[str, Any]:
    task: dict[str, Any] = {}
    paths: dict[str, Any] = {}
    if hasattr(args, "arm"):
        task["arm"] = args.arm
    if hasattr(args, "instruction"):
        task["instruction"] = args.instruction
    if hasattr(args, "output_root"):
        paths["output_root"] = _resolve_cli_path(args.output_root)
    if hasattr(args, "kit"):
        paths["kit"] = _parse_cli_kits(args.kit)
    if target is not None:
        raw_target = target.strip()
        if not raw_target:
            raise ValueError("目标任务名或原片目录不能为空")
        if _is_path_target(raw_target):
            resolved = Path(_resolve_cli_path(raw_target))
            paths["inbox"] = str(resolved)
            task["id"] = resolved.name
        else:
            task["id"] = raw_target
    return {section: values for section, values in (("task", task), ("paths", paths)) if values}


def _load_target_configs(args: argparse.Namespace) -> list[OrganizerConfig]:
    config_path = getattr(args, "config", DEFAULT_CONFIG)
    targets = list(args.targets or ())
    if not targets:
        overrides = _cli_overrides(args, None)
        return [load_config(config_path, overrides=overrides or None)]
    loaded: list[OrganizerConfig] = []
    seen_task_ids: set[str] = set()
    for target in targets:
        overrides = _cli_overrides(args, target)
        cfg = load_config(config_path, overrides=overrides or None)
        if cfg.task_id in seen_task_ids:
            raise ValueError(f"命令行重复指定了同一任务：{cfg.task_id}")
        seen_task_ids.add(cfg.task_id)
        loaded.append(cfg)
    return loaded


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        configs = _load_target_configs(args)
    except (OSError, ValueError, YAMLError) as error:
        print(f"配置错误：{error}", file=sys.stderr)
        return 2
    mode = configs[0].run["mode"]
    if args.show_config:
        if len(configs) == 1:
            print(json.dumps(configs[0].resolved_document(), ensure_ascii=False, indent=2))
        else:
            print(json.dumps({"tasks": [cfg.resolved_document() for cfg in configs]}, ensure_ascii=False, indent=2))
        return 0
    if mode == "web":
        if len(configs) > 1:
            print("配置错误：网页模式仅支持单个任务，批量补采多个任务请将 run.mode 设为 auto。", file=sys.stderr)
            return 2
        if getattr(args, "solve", False) or getattr(args, "export", False):
            print("配置错误：网页模式下不支持 --solve / --export。", file=sys.stderr)
            return 2
        try:
            loaded = configs[0]
            store, scan_result = start_session(loaded, show_format_details=True)
            from insv_organizer.web.server import serve  # 自动模式不需要加载网页资源
            serve(loaded.resolved_document(), loaded.workspace, store, scan_result=scan_result)
            return 0
        except KeyboardInterrupt:
            print("\n已中断，未提交任何文件", file=sys.stderr)
            return 130
        except (ValueError, OSError) as error:
            print(str(error), file=sys.stderr)
            return 1

    assume_yes = not getattr(args, "confirm", configs[0].run["confirm"])
    run_export = bool(getattr(args, "export", False))
    run_solve = bool(getattr(args, "solve", False)) or run_export
    expected_plan: dict[str, Any] | None = None
    if hasattr(args, "expected_plan"):
        if len(configs) != 1:
            print("参数错误：--expected-plan 仅支持单个任务", file=sys.stderr)
            return 2
        try:
            loaded_plan = json.loads(Path(args.expected_plan).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(f"无法读取预期提交计划：{error}", file=sys.stderr)
            return 2
        if not isinstance(loaded_plan, dict):
            print("预期提交计划格式无效", file=sys.stderr)
            return 2
        expected_plan = loaded_plan
    try:
        if len(configs) == 1:
            loaded = configs[0]
            store, scan_result = start_session(loaded, show_format_details=False)
            return run_auto(
                loaded, store, assume_yes=assume_yes, scan_result=scan_result,
                run_solve=run_solve, run_export=run_export,
                expected_plan=expected_plan,
            )
        return run_auto_multi(
            configs, assume_yes=assume_yes, run_solve=run_solve, run_export=run_export,
        )
    except KeyboardInterrupt:
        print("\n已中断，未提交任何文件", file=sys.stderr)
        return 130
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1


def _color_text(text: str, code: str) -> str:
    if sys.stdout.isatty() and not os.environ.get("NO_COLOR"):
        return f"\033[{code}m{text}\033[0m"
    return text


def _red(text: str) -> str:
    return _color_text(text, "31;1")


def _yellow(text: str) -> str:
    return _color_text(text, "33;1")


def _print_invalid_format_warning(invalid_format: list[dict[str, Any]], *, prefix: str = "") -> None:
    if not invalid_format:
        return
    tag = f"[{prefix}] " if prefix else ""
    print(_red(f"⚠ 警告：{tag}检测到 {len(invalid_format)} 个格式不符合 X3 360 4K60（3840×1920 @ 59.94 fps）的原片，已自动跳过（原文件未删除）："))
    for item in invalid_format:
        serial_part = f" [{item['camera_serial']}]" if item.get("camera_serial") else ""
        print(_red(f"  - {item['name']}{serial_part}：{item['reason']}"))


def _print_skipped_other_kit_warning(
    other_kit: dict[str, int],
    kits_root: Path,
    *,
    prefix: str = "",
) -> None:
    if not other_kit:
        return
    tag = f"[{prefix}] " if prefix else ""
    total = sum(other_kit.values())
    suggestions = discover_kits_for_serials(kits_root, other_kit.keys())
    print(_yellow(f"⚠ 警告：{tag}检测到 {total} 个非当前套件相机原片，本次将跳过（原文件未删除）："))
    for serial, count in sorted(other_kit.items()):
        matched = suggestions.get(serial) or []
        hint = f" → 可用套件：{'、'.join(matched)}" if matched else " → hardware/kits/ 中尚未登记该相机套件"
        print(_yellow(f"  - {serial}（{count} 段）{hint}"))
    print(_yellow("  如需一并归档，请核对 task.arm / paths.kit（或命令行加 --kit）后重跑。"))


class _InlineProgress:
    """交互终端下用单行原地刷新显示进度，完成后自动清行，避免上百行刷屏。

    非终端且设置 UMI_PLAIN_PROGRESS=1（如工作台作业日志）时，改为每秒至多一行的普通进度行。
    """

    def __init__(self, *, inflight: bool = False) -> None:
        self._isatty = sys.stdout.isatty()
        self._plain = not self._isatty and os.environ.get(PLAIN_PROGRESS_ENV) == "1"
        self._last_plain = 0.0
        self._inflight = inflight
        self._active = False

    def update(self, done: int, total: int, message: str) -> None:
        if total <= 0 or not (self._isatty or self._plain):
            return
        step = min(done + 1, total) if self._inflight and done < total else done
        if self._plain:
            now = time.monotonic()
            if done >= total or now - self._last_plain >= PLAIN_PROGRESS_INTERVAL_S:
                print(f"[{step}/{total}] {message}", flush=True)
                self._last_plain = now
            return
        sys.stdout.write(f"\r\033[K[{step}/{total}] {message}")
        sys.stdout.flush()
        self._active = True

    def clear(self) -> None:
        if self._active:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            self._active = False


def _format_task_header(loaded: OrganizerConfig, kits: KitCatalog) -> str:
    arms = next(iter({kit.arms for kit in kits.kits}))
    arm_text = arm_label_zh(arms)
    inherit_note = ""
    if loaded.inherited_from_batch and loaded.inherited_fields:
        inherit_note = f"（继承自历史批次 {loaded.inherited_from_batch}）"
    return f"任务名称：{loaded.task_id} · 手别：{arm_text}{inherit_note}（套件：{'、'.join(kits.names)}）"


def start_session(
    loaded: OrganizerConfig,
    *,
    show_format_details: bool = True,
    db_path: Path | None = None,
    banner: str | None = None,
) -> tuple[RecordingStore, dict]:
    document = loaded.resolved_document()
    kits = load_kits(loaded.kit_yamls)
    workspace = loaded.workspace
    loaded.output_root.mkdir(parents=True, exist_ok=True)
    if db_path is None:
        reset_session_state(workspace)
        store = RecordingStore(workspace / "index.sqlite")
    else:
        store = RecordingStore(db_path)
    if banner:
        print(banner)
    else:
        print(f"配置有效：{loaded.source}")
    print(_format_task_header(loaded, kits))
    print(f"扫描目录：{loaded.inbox}")
    print(f"归档根目录：{loaded.output_root / 'tasks'}")
    bar = _InlineProgress()
    try:
        result = scan_inbox(store, document, kits, progress=bar.update)
    finally:
        bar.clear()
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
    print(f"扫描完成：发现 {result['discovered']} 个，待归档 {result['indexed']} 个{suffix}")
    if show_format_details:
        _print_invalid_format_warning(invalid_format)
        _print_skipped_other_kit_warning(other_kit, loaded.kits_root)
    if result["errors"]:
        print(f"扫描异常：{len(result['errors'])} 个")
    return store, result


def _run_chained_solve(targets: list[str], *, run_export: bool, output_root: Path) -> int:
    if not SOLVE_SCRIPT.is_file():
        raise ValueError(f"找不到定位入口脚本：{SOLVE_SCRIPT}")
    cmd = [str(SOLVE_SCRIPT), *targets, *(["--export"] if run_export else [])]
    print(f"\n开始联动执行：{shlex.join(['./umi-solve.sh', *targets, *(['--export'] if run_export else [])])}")
    env = {**os.environ, "UMI_DATA_ROOT": str(output_root.resolve())}
    completed = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
    return completed.returncode


def _format_next_solve_command(configs: list[OrganizerConfig], committed_batches: list[dict[str, Any]]) -> tuple[str, str]:
    working_dir = committed_batches[0]["working_directory"]
    umi_root = Path(working_dir)
    configured_data_root = default_data_root()
    args: list[str] = []
    for loaded in configs:
        if configured_data_root is not None and loaded.output_root.resolve() == configured_data_root:
            args.append(loaded.task_id)
        else:
            task_dir = loaded.output_root / "tasks" / loaded.task_id
            rel = task_dir.relative_to(umi_root) if task_dir.is_relative_to(umi_root) else task_dir
            args.append(str(rel))
    return working_dir, shlex.join(["./umi-solve.sh", *args])


def _print_empty_task_summary(item: PlannedTask, *, prefix: str = "") -> None:
    invalid_format = item.scan_result.get("invalid_format") or []
    other_kit = item.scan_result.get("skipped_other_kit") or {}
    tag = f"[{prefix}] " if prefix else ""
    if invalid_format:
        _print_invalid_format_warning(invalid_format, prefix=prefix)
    if other_kit:
        _print_skipped_other_kit_warning(other_kit, item.loaded.kits_root, prefix=prefix)
    if other_kit:
        kit_names = "、".join(item.kits.names)
        print(f"{tag}收件箱没有属于当前套件（{kit_names}）的待整理视频")
    elif invalid_format:
        print(f"{tag}收件箱没有符合 X3 360 4K60 格式的待整理视频")
    else:
        print(f"{tag}收件箱没有待整理的视频")


def _print_plan_errors(items: list[PlannedTask]) -> int:
    total_errors = sum(
        len(plan["errors"])
        for item in items
        for _, _, _, plan in item.planned_batches
    )
    if not total_errors:
        return 0
    print()
    multi = len(items) > 1
    for item in items:
        prefix = item.loaded.task_id if multi else ""
        invalid_format = item.scan_result.get("invalid_format") or []
        other_kit = item.scan_result.get("skipped_other_kit") or {}
        if invalid_format:
            _print_invalid_format_warning(invalid_format, prefix=prefix)
        if other_kit:
            _print_skipped_other_kit_warning(other_kit, item.loaded.kits_root, prefix=prefix)
    print(f"有 {total_errors} 段视频无法自动整理，未提交任何文件。可将 organize.yaml 的 run.mode 改为 web 在网页处理。")
    for item in items:
        for _, (batch_task, batch_id), _, plan in item.planned_batches:
            if not plan["errors"]:
                continue
            pairing = batch_pairing(item.store, batch_task, batch_id, **pairing_limits(item.document))
            if pairing.problem:
                print(f"左右手配对（{batch_task}/{batch_id}）：{pairing.problem}")
                print("两台相机各自按时间排序的任务视频（时间为各自相机的时钟）：")
                print("\n".join(pairing.report()))
            print("\n".join(describe_errors(plan)))
    return total_errors


def _verify_expected_plan(items: list[PlannedTask], expected_plan: dict[str, Any]) -> None:
    if len(items) != 1:
        raise ValueError("预期提交计划仅支持单任务核验")
    item = items[0]
    current_snapshot = inbox_snapshot(item.loaded.inbox)
    if expected_plan.get("raw_snapshot") != current_snapshot:
        raise ValueError("收件箱原片在预览后发生变化（新增、替换或仍在写入），请重新扫描预览后再提交")
    if plan_entry_signatures(item) != expected_plan.get("entries"):
        raise ValueError("归档配对计划与预览时不一致，请重新扫描预览后再提交")


def _execute_planned_tasks(
    items: list[PlannedTask],
    *,
    assume_yes: bool,
    run_solve: bool,
    run_export: bool,
    expected_plan: dict[str, Any] | None = None,
) -> int:
    multi = len(items) > 1
    if _print_plan_errors(items):
        return 1
    if expected_plan is not None:
        _verify_expected_plan(items, expected_plan)

    active_items = [item for item in items if item.planned_batches]
    empty_items = [item for item in items if not item.planned_batches]
    for item in empty_items:
        _print_empty_task_summary(item, prefix=item.loaded.task_id if multi else "")

    if not active_items:
        if run_solve:
            existing_dirs = [
                str(item.loaded.output_root / "tasks" / item.loaded.task_id)
                for item in items
                if (item.loaded.output_root / "tasks" / item.loaded.task_id).is_dir()
            ]
            if existing_dirs:
                return _run_chained_solve(existing_dirs, run_export=run_export, output_root=items[0].loaded.output_root)
        return 0

    print()
    total_entries = 0
    total_batches = 0
    for item in active_items:
        task = item.document["task"]
        if multi:
            print(f"=== 任务 {item.loaded.task_id} ===")
        for group_kit, (_, batch_id), group_records, plan in item.planned_batches:
            dates = capture_dates(group_records)
            if len(dates) > 1:
                print(f"注意：批次 {batch_id} 跨午夜连续录制（{'、'.join(dates)}），将保留在同一批次 {batch_id}")
            kit_arms = set(group_kit.serial_to_arm.values()) if group_kit is not None else set()
            print("\n".join(describe_plan(plan, item.loaded.output_root, kit_arms)))
            total_entries += len(plan["entries"])
            total_batches += 1
        inherit_tag = (
            f"（继承自历史批次 {item.loaded.inherited_from_batch}）"
            if item.loaded.inherited_from_batch and "instruction" in item.loaded.inherited_fields
            else ""
        )
        print(f"任务指令{inherit_tag}：{task.get('instruction', '未配置任务指令')}")
        if multi:
            print()

    task_note = f"（{len(active_items)} 个任务，共 {total_batches} 个批次）" if multi else (
        f"（共 {total_batches} 个批次）" if total_batches > 1 else ""
    )
    print(f"共 {total_entries} 段视频{task_note}。核验 SHA-256 后归档至新批次，源文件保留不修改。")

    has_warning = False
    for item in active_items:
        prefix = item.loaded.task_id if multi else ""
        invalid_format = item.scan_result.get("invalid_format") or []
        other_kit = item.scan_result.get("skipped_other_kit") or {}
        if invalid_format or other_kit:
            if not has_warning:
                print()
                has_warning = True
            _print_invalid_format_warning(invalid_format, prefix=prefix)
            _print_skipped_other_kit_warning(other_kit, item.loaded.kits_root, prefix=prefix)

    if assume_yes:
        print("本次已设置跳过人工确认")
    elif not confirm("确认提交？[y/N] "):
        print("已取消，未提交任何文件")
        return 1

    for item in active_items:
        scan_snap = item.scan_result.get("inbox_snapshot")
        if scan_snap is not None and inbox_snapshot(item.loaded.inbox) != scan_snap:
            print(
                f"收件箱原片在扫描后发生变化（{item.loaded.inbox}），已取消提交；请重新运行 umi-organize.sh 扫描确认",
                file=sys.stderr,
            )
            return 1

    committed_total = 0
    committed_batches: list[dict[str, Any]] = []
    journals: list[str] = []
    copy_bar = _InlineProgress(inflight=True)
    try:
        for item in active_items:
            for group_kit, key, _, _ in item.planned_batches:
                result = commit(item.store, item.document, progress=copy_bar.update, scope=key, kit_override=group_kit)
                committed_total += result["committed"]
                journals.append(result["journal"])
                committed_batches.extend(result["batches"])
    finally:
        copy_bar.clear()
    print(f"提交完成：{committed_total} 段，提交记录 {'，'.join(journals)}")
    for batch in committed_batches:
        print(f"批次目录 {batch['path']}")

    if run_solve:
        solve_dirs = [
            str(item.loaded.output_root / "tasks" / item.loaded.task_id)
            for item in items
            if (item.loaded.output_root / "tasks" / item.loaded.task_id).is_dir()
        ]
        return _run_chained_solve(solve_dirs, run_export=run_export, output_root=items[0].loaded.output_root)

    committed_configs = [item.loaded for item in active_items]
    working_dir, next_cmd = _format_next_solve_command(committed_configs, committed_batches)
    print(f"下一步在 {working_dir} 运行\n  {next_cmd}")
    return 0


def run_auto(
    loaded: OrganizerConfig,
    store: RecordingStore,
    *,
    assume_yes: bool,
    scan_result: dict | None = None,
    run_solve: bool = False,
    run_export: bool = False,
    expected_plan: dict[str, Any] | None = None,
) -> int:
    planned = prepare_task_plan(loaded, store, scan_result)
    return _execute_planned_tasks(
        [planned],
        assume_yes=assume_yes,
        run_solve=run_solve,
        run_export=run_export,
        expected_plan=expected_plan,
    )


def run_auto_multi(
    configs: list[OrganizerConfig],
    *,
    assume_yes: bool,
    run_solve: bool = False,
    run_export: bool = False,
) -> int:
    workspace = configs[0].workspace
    workspace.mkdir(parents=True, exist_ok=True)
    print(f"配置有效：{configs[0].source}（批量处理 {len(configs)} 个任务）")
    with tempfile.TemporaryDirectory(prefix="multi-session-", dir=workspace) as temp_dir:
        planned_items: list[PlannedTask] = []
        for idx, loaded in enumerate(configs, start=1):
            db_path = Path(temp_dir) / f"index_{idx}.sqlite"
            prefix_nl = "\n" if idx > 1 else ""
            store, scan_result = start_session(
                loaded,
                show_format_details=False,
                db_path=db_path,
                banner=f"{prefix_nl}[{idx}/{len(configs)}] 扫描任务 {loaded.task_id}",
            )
            planned_items.append(prepare_task_plan(loaded, store, scan_result))
        return _execute_planned_tasks(
            planned_items,
            assume_yes=assume_yes,
            run_solve=run_solve,
            run_export=run_export,
        )


def confirm(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in {"y", "yes"}
    except EOFError:  # 非交互环境且没有 --yes：视为取消
        print()
        return False


if __name__ == "__main__":
    raise SystemExit(main())
