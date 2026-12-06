"""umi-scene：读取批次配置和原片，自动同步、按需建图、生成轨迹结果。"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from umi.config import collection_schema
from umi.config import operational_settings as settings
from umi.config.collection_schema import MODES
from umi.export import GRIPPER_MODES, LEROBOT_VERSIONS, POSE_TARGETS, default_export_output, default_repo_id
from umi.infra.terminal import display_path, use_color
from umi.scene import schedule as scene_run
from umi.scene import status as scene_status
from umi.scene.collection.resolve import SceneOverrides
from umi.scene.errors import ITEM_FAILURES
from umi.scene.models import SceneExecutionOptions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPORT_SCRIPT = PROJECT_ROOT / 'umi-export.sh'

_RETIRED_SCENE_COMMANDS = frozenset({
    'build', 'status', 'review', 'export', 'clean', 'check', 'detect-tags', 'evaluate-relative',
    'init', 'session', 'kit', 'kits', 'batch', 'episode', 'ingest', 'task',
})
_VALUE_OPTIONS = frozenset({
    '--jobs', '--cores', '--backend', '--expert-config',
    '--export-output', '--export-repo-id', '--export-fps',
    '--export-lerobot-version', '--export-pose-target', '--export-gripper-mode',
})


class SceneArgumentParser(argparse.ArgumentParser):
    """直接接收 <路径...>，同时兼容 `umi-scene.sh run <路径...>` 并拦截已移除的旧子命令。"""

    def parse_args(self, args=None, namespace=None):
        argv = list(sys.argv[1:] if args is None else args)
        if argv and argv[0] == 'run':
            argv = argv[1:]
        index = 0
        while index < len(argv):
            token = argv[index]
            if token == '--':
                if index + 1 < len(argv):
                    candidate = argv[index + 1]
                    if candidate in _RETIRED_SCENE_COMMANDS and not Path(candidate).exists():
                        self.error(f'子命令 {candidate!r} 已移除；请直接传路径，例如：./umi-scene.sh <路径> [--status|--show-config|--dry-run]')
                break
            if token.startswith('-'):
                if token in _VALUE_OPTIONS:
                    index += 2
                    continue
                index += 1
                continue
            if token in _RETIRED_SCENE_COMMANDS and not Path(token).exists():
                self.error(f'子命令 {token!r} 已移除；请直接传路径，例如：./umi-scene.sh <路径> [--status|--show-config|--dry-run]')
            break
        return super().parse_args(argv, namespace)


def build_parser() -> argparse.ArgumentParser:
    parser = SceneArgumentParser(
        prog='umi-scene.sh',
        allow_abbrev=False,
        description=__doc__,
        epilog='向下兼容 `./umi-scene.sh run <路径...>`；`--status`、`--show-config`、`--dry-run` 互斥。',
    )
    parser.add_argument('paths', nargs='+', type=Path, metavar='路径', help='一个或多个场景、批次或任务路径')
    parser.add_argument('--force', action='store_true', help='沿实际执行路径重新计算同步、地图和轨迹')
    parser.add_argument('--jobs', type=int, default=1, help='同时处理的任务数，默认 %(default)s')
    parser.add_argument('--cores', default='', help='限制算法子进程可用 CPU，例如 0-3,8')
    parser.add_argument('--backend', choices=MODES, help='单次覆盖批次与任务后端（auto / scene_map / poster_vio / poster_independent）')
    parser.add_argument('--expert-config', type=Path, help='本次专家算法配置覆盖')
    parser.add_argument('--json', action='store_true', help='输出结构化 JSON')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='展开终端任务阶段日志和全部总结明细。批量运行默认显示进度与异常，完整日志保存在各任务 run.log')
    parser.add_argument('--export', action='store_true',
                        help='运行完成后按 config/operations/export.yaml 自动导出（默认导到 exports/<场景>_<批次>）')
    parser.add_argument('--export-output', type=Path, default=None, metavar='目录',
                        help='指定自动导出的 LeRobot 数据集新目录（指定后自动开启导出，默认按 exports/<场景>_<批次> 推导）')
    parser.add_argument('--export-repo-id', default=None, metavar='命名空间/名称',
                        help='自动导出的数据集标识，默认 <repo_id_namespace>/<目录名>（需配合 --export 或 --export-output）')
    parser.add_argument('--export-fps', type=int, default=None, metavar='整数',
                        help='自动导出帧率，正整数（默认读 config/operations/export.yaml；需配合 --export 或 --export-output）')
    parser.add_argument('--export-lerobot-version', choices=LEROBOT_VERSIONS, default=None,
                        help='自动导出的 LeRobot 格式版本（默认读 config/operations/export.yaml；需配合 --export 或 --export-output）')
    parser.add_argument('--export-pose-target', choices=POSE_TARGETS, default=None,
                        help='自动导出的位姿参考系：g2_flange（对齐 G2 左右法兰）或 tcp（默认读 config/operations/export.yaml）')
    parser.add_argument('--export-gripper-mode', choices=GRIPPER_MODES, default=None,
                        help='自动导出的夹爪模式：continuous（连续 [0, 1]）或 binary（默认读 config/operations/export.yaml）')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--status', action='store_true', help='查看已记录的地图和任务状态')
    mode.add_argument('--show-config', action='store_true', help='查看生效配置及其来源')
    mode.add_argument('--dry-run', action='store_true', help='检查输入并列出运行计划，不写入产物')
    return parser


@dataclass(frozen=True)
class _AutoExportConfig:
    output: Path
    repo_id: str
    fps: int
    lerobot_version: str
    pose_target: str
    gripper_mode: str
    python_bin: str


def _default_export_python() -> str:
    configured = settings.load('export').values['python']
    return settings.resolve_export_python(configured, fallback_python=os.environ.get('_UMI_CALLER_PYTHON3'))


def _preflight_export_environment(lerobot_version: str, *, python_bin: str | None = None) -> None:
    """Verify before running SLAM that the configured export Python can load the target LeRobot version."""
    resolved_python = _default_export_python() if python_bin is None else python_bin
    if lerobot_version == 'v2.1':
        imports = (
            'from av.error import FFmpegError; '
            'from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset'
        )
    else:
        imports = (
            'from av.error import FFmpegError; '
            'from lerobot.datasets.dataset_metadata import CODEBASE_VERSION; '
            'from lerobot.datasets.lerobot_dataset import LeRobotDataset'
        )
    probe = f"{imports}; assert CODEBASE_VERSION == {lerobot_version!r}, f'需要 LeRobot {lerobot_version}，当前环境是 {{CODEBASE_VERSION}}'"
    try:
        completed = subprocess.run([resolved_python, '-c', probe], capture_output=True, text=True, check=False)
    except OSError as error:
        raise ValueError(
            f'自动导出预检失败：找不到解释器 {resolved_python}（{error}）；'
            '请检查 config/operations/export.yaml 的 python 或设置环境变量 UMI_EXPORT_PYTHON'
        ) from error
    if completed.returncode != 0:
        detail_lines = (completed.stderr or completed.stdout or '').strip().splitlines()
        detail = detail_lines[-1] if detail_lines else f'exit {completed.returncode}'
        raise ValueError(
            f'自动导出预检失败：解释器 {resolved_python} 无法导入 LeRobot {lerobot_version}（{detail}）；'
            '请检查 config/operations/export.yaml 的 python 或设置环境变量 UMI_EXPORT_PYTHON'
        )


def _resolve_export_request(args) -> _AutoExportConfig | None:
    secondary = (
        args.export_repo_id,
        args.export_fps,
        args.export_lerobot_version,
        args.export_pose_target,
        args.export_gripper_mode,
    )
    triggered = args.export or args.export_output is not None
    if not triggered:
        if any(value is not None for value in secondary):
            raise ValueError('使用 --export-repo-id / --export-fps / --export-lerobot-version / --export-pose-target / --export-gripper-mode 时必须同时指定 --export 或 --export-output')
        return None
    if args.status or args.show_config:
        raise ValueError('--export / --export-output 不能与 --status 或 --show-config 同时使用')
    if args.export_fps is not None and args.export_fps <= 0:
        raise ValueError('--export-fps 必须是正整数')

    explicit = {}
    if args.export_fps is not None:
        explicit['fps'] = args.export_fps
    if args.export_lerobot_version is not None:
        explicit['lerobot_version'] = args.export_lerobot_version
    if args.export_pose_target is not None:
        explicit['pose_target'] = args.export_pose_target
    if args.export_gripper_mode is not None:
        explicit['gripper_mode'] = args.export_gripper_mode
    export_settings = settings.load('export', overrides=explicit)

    if args.export_output is not None:
        raw_output = args.export_output.expanduser().absolute()
        output = raw_output.parent.resolve() / raw_output.name
    else:
        output_root = settings.resolve_export_output_root(export_settings.values['output_root'])
        output = default_export_output(args.paths, output_root)
    if output.exists() or output.is_symlink():
        raise ValueError(f'导出目标目录已存在：{output}')

    if args.export_repo_id is not None:
        repo_id = args.export_repo_id.strip()
        if not repo_id:
            raise ValueError('--export-repo-id 不能为空')
    else:
        repo_id = default_repo_id(output, export_settings.values['repo_id_namespace'])

    fps = export_settings.values['fps']
    lerobot_version = export_settings.values['lerobot_version']
    pose_target = export_settings.values['pose_target']
    gripper_mode = export_settings.values['gripper_mode']
    python_bin = settings.resolve_export_python(
        export_settings.values['python'],
        fallback_python=os.environ.get('_UMI_CALLER_PYTHON3'),
    )
    if not args.dry_run:
        if not EXPORT_SCRIPT.is_file():
            raise ValueError(f'未找到导出脚本：{EXPORT_SCRIPT}')
        _preflight_export_environment(lerobot_version, python_bin=python_bin)
    return _AutoExportConfig(
        output=output,
        repo_id=repo_id,
        fps=fps,
        lerobot_version=lerobot_version,
        pose_target=pose_target,
        gripper_mode=gripper_mode,
        python_bin=python_bin,
    )


def _is_exportable_result(item: dict, output_path: Path) -> bool:
    arms = (item.get('quality') or {}).get('arms')
    if isinstance(arms, dict) and arms:
        return bool(set(arms) & {'left', 'right'})
    manifest_path = output_path / 'episode.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest_arms = manifest.get('arms') or {}
        scope = (manifest.get('coordinates') or {}).get('scope')
        return scope != 'local' and bool(set(manifest_arms) & {'left', 'right'})
    return True


def _collect_exportable_results(result: list[dict]) -> tuple[list[Path], int, int]:
    selected: dict[str, Path] = {}
    failed_count = 0
    skipped_local = 0
    for item in result:
        status = item.get('status')
        if status in ('local_ok', 'local_skipped'):
            skipped_local += 1
            continue
        if status not in ('ok', 'skipped'):
            if status != 'planned':
                failed_count += 1
            continue
        raw_output = item.get('output')
        if not raw_output:
            continue
        output_path = Path(raw_output)
        if not _is_exportable_result(item, output_path):
            skipped_local += 1
            continue
        selected.setdefault(str(output_path), output_path)
    return list(selected.values()), failed_count, skipped_local


def _run_auto_export(export_config: _AutoExportConfig, result: list[dict], *, dry_run: bool, json_mode: bool) -> int:
    if dry_run:
        scene_run.console.write(
            f'预览：运行完成后将导出 LeRobot {export_config.lerobot_version}'
            f'（{export_config.pose_target}，{export_config.fps} fps，repo_id={export_config.repo_id}）'
            f' → {display_path(export_config.output)}',
            state='导出',
        )
        return 0
    export_inputs, failed_count, skipped_local = _collect_exportable_results(result)
    if not export_inputs:
        scene_run.console.write('没有可导出的已发布非局部轨迹，已跳过自动导出。', state='失败')
        return 1
    if failed_count:
        scene_run.console.write(
            f'本批有 {failed_count} 个任务失败，按策略 B 仅导出成功的 {len(export_inputs)} 个已发布任务。',
            state='提醒',
        )
    if skipped_local:
        scene_run.console.write(
            f'已跳过 {skipped_local} 个局部回退任务，仅导出 {len(export_inputs)} 个非局部任务。',
            state='提醒',
        )
    cmd = [
        str(EXPORT_SCRIPT),
        *(str(path) for path in export_inputs),
        '--output', str(export_config.output),
        '--repo-id', export_config.repo_id,
        '--fps', str(export_config.fps),
        '--lerobot-version', export_config.lerobot_version,
        '--pose-target', export_config.pose_target,
        '--gripper-mode', export_config.gripper_mode,
    ]
    scene_run.console.write(
        f'开始自动导出 {len(export_inputs)} 个已发布任务 → {display_path(export_config.output)}',
        state='导出',
    )
    env = dict(os.environ, UMI_EXPORT_PYTHON=export_config.python_bin)
    completed = subprocess.run(cmd, env=env, stdout=sys.stderr if json_mode else None, check=False)
    if completed.returncode != 0:
        scene_run.console.write(
            f'自动导出失败（退出码 {completed.returncode}）；已发布的任务结果均已保留，可稍后单独运行 ./umi-export.sh 重试。',
            state='失败',
        )
        return completed.returncode
    return 0


_LAYOUTS = {'auto': 'auto', 'shared_front': 'shared', 'dual': 'per_arm'}
_MAPLESS_BACKENDS = ('poster_vio', 'poster_independent')
_SYNCHRONIZATION = {'audio_auto': '音频自动估计', 'assumed_simultaneous': '按同时开始',
                    'manual': '手动偏移', 'single_camera': '单手，无需同步'}


def _switch(value: bool) -> str:
    return '开启' if value else '关闭'


def _flatten(values: dict, prefix: str = '') -> list[tuple[str, object]]:
    rows = []
    for name, value in values.items():
        key = f'{prefix}.{name}' if prefix else name
        rows.extend(_flatten(value, key) if isinstance(value, dict) else [(key, value)])
    return rows


def _target_lines(target: dict) -> list[str]:
    effective, selection = target['effective'], target.get('selection') or {}
    defaults = set(effective.get('project_defaults_used', ()))

    def mark(field: str) -> str:
        return '（项目默认）' if field in defaults else ''

    mode = effective['reconstruction_mode']
    lines = [f"{'任务' if target['scope'] == 'task' else '批次'} {display_path(target['target'])}"]
    if selection:
        kit = selection['kit']
        source = selection.get('intrinsics_source') or '按 kit'
        lines.append(f"  套件      {kit.get('id', '?')} · 使用手 {'、'.join(selection['arms'])} · 内参来源 {source}")
    lines.append(f'  后端      {mode}{mark("backend.mode")}')
    if mode == 'auto':
        lines.append('  尝试顺序  ' + ' → '.join(effective['backend']['auto_order']) + mark('backend.auto_order'))
    overridden = {name: task_mode for name, task_mode in effective.get('task_reconstruction_modes', {}).items()
                  if task_mode != mode}
    if overridden and target['scope'] == 'batch':
        lines.append('  任务覆盖  ' + ' · '.join(f'{name} → {task_mode}' for name, task_mode in overridden.items()))
    layout = _LAYOUTS.get(effective['mode'], effective['mode'])
    declared = effective.get('map_layout', layout)
    if declared != layout:
        layout = f'{declared} → {layout}'
    map_line = (f'布局 {layout}{mark("map.layout")} · 参考手 {effective["reference_arm"]}{mark("map.reference_arm")}'
                f' · 版本 {selection.get("map_version") or "未绑定"}')
    if mode in _MAPLESS_BACKENDS:
        map_line += '（本后端不使用地图）'
    lines.append(f'  地图      {map_line}')
    synchronization = effective.get('synchronization')
    if synchronization is not None:
        method = synchronization['method']
        audio = f"{_SYNCHRONIZATION.get(method, method)}{mark('sync.mode')}"
        if synchronization.get('algorithm'):
            audio += f" · {synchronization['algorithm']}{mark('sync.algorithm')}"
    else:
        audio = (f"{_switch(effective['batch_audio_sync_enabled'])}{mark('sync.mode')}"
                 f" · {effective['batch_audio_sync_algorithm']}{mark('sync.algorithm')}")
    lines.append(f'  音频同步  {audio}')
    lines.append(f"  基座标签  {_switch(effective['poster_vio_base_tag_enabled'])}"
                 f"{mark('backend.poster_vio.base_tag')}")
    edge_trim = effective['edge_trim']
    trim_line = f"  首尾裁剪  {_switch(edge_trim['enabled'])}{mark('edge_trim.enabled')}"
    if edge_trim['enabled']:
        trim_line += (f" · 阈值 {edge_trim['minimum_missing_duration_s']}s"
                      f"{mark('edge_trim.minimum_missing_duration_s')}")
    lines.append(trim_line)
    if effective.get('tag_layout'):
        lines.append(f"  海报布局  {display_path(effective['tag_layout'])}")
    map_selection = effective.get('map_selection')
    if isinstance(map_selection, dict) and map_selection.get('status'):
        lines.append(f"  选图      {map_selection['status']}"
                     + (f" · {map_selection['version']}" if map_selection.get('version') else ''))
    override = target['sources'].get('override')
    if override:
        source_label = '命令行' if override['path'] == '<cli>' else display_path(override['path'])
        if override.get('backend'):
            source_label = f"{source_label} · --backend {override['backend']}"
        lines.append(f"  单次覆盖  {source_label}")
    changed = _flatten(effective.get('changed_from_defaults', {}))
    if changed:
        lines.append('  与项目默认不同的算法参数')
        lines.extend(f'    {key} = {json.dumps(value, ensure_ascii=False)}' for key, value in changed)
    return lines


def _format_scene_summary(report: dict) -> str:
    lines = ['配置摘要：只读取声明，不检查原片和缓存；要检查能否运行，用 --dry-run',
             '生效顺序：config/collection_defaults.yaml → 批次 collection.yaml → 任务 tasks.<take> → --expert-config / --backend',
             '']
    for target in report['configuration']:
        lines.extend(_target_lines(target))
        lines.append('')
    resources = report['operational']['resources']
    execution = report['execution']
    cores = execution.get('cores') or '全部可用'
    lines.append(f"执行      任务并发 {resources['jobs']} · CPU {resources['cpu_count']}（--cores {cores}）"
                 f" · 解码 {resources['decode_threads']} 线程 · OpenCV {resources['opencv_threads']} 线程")
    lines.append('加 --json 输出完整配置和每项来源')
    return '\n'.join(lines)


def _show_config(args, overrides):
    from umi.scene.collection.config_report import effective_report

    report = dict(program='umi-scene', operation='run', scope='configuration_only',
        precedence=['project_defaults', 'config/collection_defaults.yaml', 'collection.yaml', '--expert-config'],
        execution={key: getattr(args, key) for key in ('cores', 'jobs', 'force')},
        configuration=effective_report(args.paths, overrides=overrides),
        collection_defaults=collection_schema.current_defaults().report(),
        operational=settings.execution_report(cores=args.cores, jobs=args.jobs))
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else _format_scene_summary(report))
    return 0


def _run(args):
    if args.jobs < 1:
        raise ValueError('--jobs 必须至少为 1')
    export_config = _resolve_export_request(args)
    if args.status:
        return _status(args)
    overrides = SceneOverrides.compose(args.expert_config, backend=args.backend)
    if args.show_config:
        return _show_config(args, overrides)
    if not args.dry_run:
        import cv2

        resources = settings.execution_report(cores=args.cores, jobs=args.jobs)['resources']
        cv2.setNumThreads(resources['opencv_threads'])
        scene_run.console.write(
            f'CPU {resources["cpu_count"]} · 任务并发 {resources["jobs"]} · '
            f'解码 {resources["decode_threads"]} 线程 · OpenCV {resources["opencv_threads"]} 线程 · '
            f'{settings.dual_arm_mode_label(resources)}',
            state='资源',
        )
    started = time.monotonic()
    options = SceneExecutionOptions(
        jobs=args.jobs, force=args.force, cores=args.cores, dry_run=args.dry_run, overrides=overrides, verbose=args.verbose,
    )
    result = scene_run.run(args.paths, options=options)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        summary_paths = () if args.dry_run else scene_run.discover_batch_summary_paths(result)
        print(scene_run.format_batch_summary(result, elapsed_s=time.monotonic() - started,
                                            color=use_color(sys.stdout), verbose=args.verbose or args.dry_run,
                                            summary_paths=summary_paths))
    run_code = int(any(item['status'] not in ('ok', 'skipped', 'local_ok', 'local_skipped', 'planned') for item in result))
    if export_config is None:
        return run_code
    export_code = _run_auto_export(export_config, result, dry_run=args.dry_run, json_mode=args.json)
    if export_code != 0:
        return export_code
    return run_code


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    interrupts = {'count': 0}

    def handle_interrupt(signum, frame):
        interrupts['count'] += 1
        if interrupts['count'] == 1:
            scene_run.console.write('收到中断请求；正在停止当前阶段，再按一次 Ctrl-C 立即退出。', state='中断')
            raise KeyboardInterrupt
        os._exit(130)

    signal.signal(signal.SIGINT, handle_interrupt)
    try:
        return _run(args)
    except ITEM_FAILURES as error:
        scene_run.console.write(str(error), state='失败')
        return 2
    except KeyboardInterrupt:
        # A poster-VIO worker may still be inside native GTSAM code after the
        # workflow has recorded the interrupted run.  Returning normally would
        # enter interpreter teardown while that daemon thread still owns a
        # Python callback and can abort with ``thread state must be current``.
        os._exit(130)


def _status(args):
    report = scene_status.inspect(args.paths)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    for item in report['batches']:
        print(f'{item["batch"]}: {_format_batch_maps(item)}')
    for item in report['tasks']:
        attempt = item.get('attempt', {})
        run = Path(attempt['run']).name if attempt.get('run') else '—'
        print(f'{item["path"]}  任务 {item["status"]}  最近尝试 {run} {attempt.get("status", "")} {item.get("reason", "")}')
        if published := item.get('published'):
            label = '当前结果' if item['current'] else '上次发布'
            print(f'  {label} {published["path"]}  运行 {Path(published["run"]).name}')
    return 0


def _format_batch_maps(item: dict) -> str:
    if item.get('reason'):
        return f'地图 {item["map_status"]}（{item["reason"]}）'
    epochs = item.get('map_epochs')
    if epochs:
        states = [f'{entry["epoch"]} {"已构建" if entry["available"] else entry.get("error", "不可用")}'
                  for entry in epochs['map_status']]
        return '地图 epoch：' + '，'.join(states)
    return f'地图 {item.get("version") or item.get("map_status", "未绑定")}'


if __name__ == '__main__':
    raise SystemExit(main())
