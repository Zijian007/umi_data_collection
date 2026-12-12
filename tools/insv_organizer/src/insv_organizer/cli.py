"""Command-line entry point for the standalone organizer."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from ruamel.yaml.error import YAMLError

from insv_organizer.configuration.app import DEFAULT_CONFIG, REPO_ROOT, OrganizerConfig, default_data_root, load_config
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
SOLVE_SCRIPT = REPO_ROOT / "umi-solve.sh"


def reset_session_state(workspace: Path) -> None:
    for name in SESSION_STATE:
        (workspace / name).unlink(missing_ok=True)
    prune_media(workspace, None)  # 上次中断留下的临时文件


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="umi-organize.sh",
        description="整理 INSV 原片并按相机套件归档为任务采集批次（默认读根目录 organize.yaml；网页模式由 YAML 中 run.web.enabled 开启）",
        allow_abbrev=False,
    )
    parser.add_argument("target", nargs="?", default=None, metavar="任务名或目录",
                        help="可选任务名或原片目录路径（省略时按根目录 organize.yaml 扫描 raw/<task.id>）")
    parser.add_argument("--config", metavar="YAML", default=argparse.SUPPRESS,
                        help="配置文件路径（默认根目录 organize.yaml）")
    parser.add_argument("--instruction", metavar="文本", default=argparse.SUPPRESS,
                        help="单次覆写任务指令 task.instruction（切到新任务时须同步提供）")
    parser.add_argument("--kit", action="append", metavar="套件", default=argparse.SUPPRESS,
                        help="覆写候选套件 paths.kit，支持逗号分隔或多次传入（如 --kit single_right_844t,single_right_m6t5）")
    parser.add_argument("--output-root", metavar="目录", default=argparse.SUPPRESS,
                        help="覆写数据根目录 paths.output_root（省略时继承 config/operations/storage.yaml 的 data_root）")
    parser.add_argument("--yes", "-y", dest="confirm", action="store_false", default=argparse.SUPPRESS,
                        help="跳过本次人工确认，照常校验提交计划")
    parser.add_argument("--solve", action="store_true", default=argparse.SUPPRESS,
                        help="归档完成后立即调用 umi-solve.sh 解算轨迹")
    parser.add_argument("--export", action="store_true", default=argparse.SUPPRESS,
                        help="归档并解算轨迹后，自动将该任务全部有效批次增量导出为 LeRobot 数据集（隐含 --solve）")
    parser.add_argument("--show-config", action="store_true", default=False,
                        help="只输出生效配置 JSON，不扫描原片也不写入文件")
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


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    task: dict[str, Any] = {}
    paths: dict[str, Any] = {}
    if hasattr(args, "instruction"):
        task["instruction"] = args.instruction
    if hasattr(args, "output_root"):
        paths["output_root"] = _resolve_cli_path(args.output_root)
    if hasattr(args, "kit"):
        paths["kit"] = _parse_cli_kits(args.kit)
    if args.target is not None:
        raw_target = args.target.strip()
        if not raw_target:
            raise ValueError("目标任务名或原片目录不能为空")
        if _is_path_target(raw_target):
            resolved = Path(_resolve_cli_path(raw_target))
            paths["inbox"] = str(resolved)
            if "instruction" in task:
                task["id"] = resolved.name
        else:
            task["id"] = raw_target
    return {section: values for section, values in (("task", task), ("paths", paths)) if values}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        overrides = _cli_overrides(args)
        loaded = load_config(getattr(args, "config", DEFAULT_CONFIG), overrides=overrides or None)
    except (OSError, ValueError, YAMLError) as error:
        print(f"配置错误：{error}", file=sys.stderr)
        return 2
    run = loaded.run
    enabled = [entry for entry in ("web", "auto") if run[entry]["enabled"]]
    if not enabled:
        print("配置错误：两个入口都已关闭，请将 run.web.enabled 或 run.auto.enabled 设为 true。", file=sys.stderr)
        return 2
    document = loaded.resolved_document()
    if args.show_config:
        print(json.dumps(document, ensure_ascii=False, indent=2))
        return 0
    mode = enabled[0]
    if mode == "web" and (getattr(args, "solve", False) or getattr(args, "export", False)):
        print("配置错误：网页模式下不支持 --solve / --export。", file=sys.stderr)
        return 2
    try:
        store, scan_result = start_session(loaded, show_format_details=mode != "auto")
        if mode == "auto":
            assume_yes = not getattr(args, "confirm", run["auto"]["confirm"])
            run_export = bool(getattr(args, "export", False))
            run_solve = bool(getattr(args, "solve", False)) or run_export
            return run_auto(
                loaded, store, assume_yes=assume_yes, scan_result=scan_result,
                run_solve=run_solve, run_export=run_export,
            )
        from insv_organizer.web.server import serve  # 自动模式不需要加载网页资源
        serve(document, loaded.workspace, store, scan_result=scan_result)
        return 0
    except KeyboardInterrupt:
        print("\n已中断，未提交任何文件", file=sys.stderr)
        return 130
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1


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


class _InlineProgress:
    """交互终端下用单行原地刷新显示进度，完成后自动清行，避免上百行刷屏。"""

    def __init__(self, *, inflight: bool = False) -> None:
        self._isatty = sys.stdout.isatty()
        self._inflight = inflight
        self._active = False

    def update(self, done: int, total: int, message: str) -> None:
        if not self._isatty or total <= 0:
            return
        step = min(done + 1, total) if self._inflight and done < total else done
        sys.stdout.write(f"\r\033[K[{step}/{total}] {message}")
        sys.stdout.flush()
        self._active = True

    def clear(self) -> None:
        if self._active:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            self._active = False


def start_session(loaded: OrganizerConfig, *, show_format_details: bool = True) -> tuple[RecordingStore, dict]:
    document = loaded.resolved_document()
    kits = load_kits(loaded.kit_yamls)
    workspace = loaded.workspace
    loaded.output_root.mkdir(parents=True, exist_ok=True)
    reset_session_state(workspace)
    store = RecordingStore(workspace / "index.sqlite")
    print(f"配置有效：{loaded.source}")
    print(f"任务名称：{document['task']['id']}（套件：{'、'.join(kits.names)}）")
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


def _format_next_solve_command(loaded: OrganizerConfig, committed_batches: list[dict[str, Any]]) -> tuple[str, str]:
    working_dir = committed_batches[0]["working_directory"]
    umi_root = Path(working_dir)
    task_id = loaded.task_id
    configured_data_root = default_data_root()
    if len(committed_batches) == 1:
        return working_dir, committed_batches[0]["command"]
    if configured_data_root is not None and loaded.output_root.resolve() == configured_data_root:
        return working_dir, shlex.join(["./umi-solve.sh", task_id])
    task_dir = loaded.output_root / "tasks" / task_id
    arg = task_dir.relative_to(umi_root) if task_dir.is_relative_to(umi_root) else task_dir
    return working_dir, shlex.join(["./umi-solve.sh", str(arg)])


def run_auto(
    loaded: OrganizerConfig,
    store: RecordingStore,
    *,
    assume_yes: bool,
    scan_result: dict | None = None,
    run_solve: bool = False,
    run_export: bool = False,
) -> int:
    document = loaded.resolved_document()
    kits = load_kits(loaded.kit_yamls)
    invalid_format = (scan_result or {}).get("invalid_format") or []
    records = inbox_recordings(store)
    if not records:
        if invalid_format:
            _print_invalid_format_warning(invalid_format)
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
        task_dir = loaded.output_root / "tasks" / loaded.task_id
        if run_solve and task_dir.is_dir():
            return _run_chained_solve([str(task_dir)], run_export=run_export, output_root=loaded.output_root)
        return 0
    task = document["task"]
    task_id = task["id"]
    groups = group_recordings_by_kit(records, kits)
    staged_groups: list[tuple[Any, tuple[str, str], list[dict[str, Any]]]] = []
    allocated: set[str] = set()
    for group_kit, group_records in groups:
        batch_id = new_batch_id(document, store, group_records, extra_reserved=allocated)
        allocated.add(batch_id)
        key = (task_id, batch_id)
        stage_recordings(store, group_records, task_id, batch_id)
        staged_groups.append((group_kit, key, group_records))
    organize(store, document)
    planned_batches = [
        (group_kit, key, group_records, build_plan(store, document, scope=key, kit_override=group_kit))
        for group_kit, key, group_records in staged_groups
    ]

    print()
    total_errors = sum(len(plan["errors"]) for _, _, _, plan in planned_batches)
    if total_errors:
        if invalid_format:
            _print_invalid_format_warning(invalid_format)
            print()
        web_hint = ("请改用网页处理" if document["run"]["web"]["enabled"] else
                    "可开启 run.web.enabled 后在网页处理")
        print(f"有 {total_errors} 段视频无法自动整理，未提交任何文件。{web_hint}。")
        for _, (batch_task, batch_id), _, plan in planned_batches:
            if not plan["errors"]:
                continue
            pairing = batch_pairing(store, batch_task, batch_id, **pairing_limits(document))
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
    print(f"任务指令：{task.get('instruction', '未配置任务指令')}")
    batch_note = f"（共 {len(planned_batches)} 个批次）" if len(planned_batches) > 1 else ""
    print(f"共 {total_entries} 段视频{batch_note}。核验 SHA-256 后归档至新批次，源文件保留不修改。")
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
    copy_bar = _InlineProgress(inflight=True)
    try:
        for group_kit, key, _, _ in planned_batches:
            result = commit(store, document, progress=copy_bar.update, scope=key, kit_override=group_kit)
            committed_total += result["committed"]
            journals.append(result["journal"])
            committed_batches.extend(result["batches"])
    finally:
        copy_bar.clear()
    print(f"提交完成：{committed_total} 段，提交记录 {'，'.join(journals)}")
    for batch in committed_batches:
        print(f"批次目录 {batch['path']}")
    if run_solve:
        return _run_chained_solve(
            [batch["path"] for batch in committed_batches],
            run_export=run_export,
            output_root=loaded.output_root,
        )
    working_dir, next_cmd = _format_next_solve_command(loaded, committed_batches)
    print(f"下一步在 {working_dir} 运行\n  {next_cmd}")
    return 0


def confirm(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in {"y", "yes"}
    except EOFError:  # 非交互环境且没有 --yes：视为取消
        print()
        return False


if __name__ == "__main__":
    raise SystemExit(main())
