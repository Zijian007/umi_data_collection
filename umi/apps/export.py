"""将已发布的轨迹和视频增量导出到本地 LeRobot 数据集。"""

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from umi.config import operational_settings as settings
from umi.export import (
    LEROBOT_VERSIONS,
    resolve_default_export_targets,
    validate_export_target,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='umi-export.sh',
        description=__doc__,
        epilog='默认值来自 config/operations/export.yaml 与 storage.yaml；省略 --output 时默认按任务分别增量导出到 datasets/<任务名>（支持一次传多个任务）。',
    )
    parser.add_argument('inputs', nargs='*', type=Path, metavar='任务名或路径', help='一个或多个任务名、采集批次、take 或 results 目录')
    parser.add_argument('--output', type=Path, default=None, metavar='目录',
                        help='指定合并输出数据集目录（省略时默认按任务分别聚合全部有效批次并增量导出至 <data_root>/datasets/<任务名>）')
    parser.add_argument('--fps', default=None, type=int, metavar='整数',
                        help='导出帧率，正整数（默认读 config/operations/export.yaml）')
    parser.add_argument(
        '--lerobot-version',
        choices=LEROBOT_VERSIONS,
        default=None,
        help='LeRobot 数据集版本（默认读 config/operations/export.yaml）',
    )
    parser.add_argument(
        '--gripper-action-close-threshold',
        default=None,
        type=float,
        metavar='小数',
        help='导出 action 夹爪二值化阈值（0 < 阈值 < 1；闭合度 >= 阈值记 1.0 闭；默认读 config/operations/export.yaml）',
    )
    parser.add_argument(
        '--action-shift-frames',
        default=None,
        type=int,
        metavar='整数',
        help='导出 action 相对 state 前移帧数（非负整数；0 不错帧，1 表示 action[t]=state[t+1]，默认读 config/operations/export.yaml）',
    )
    parser.add_argument(
        '--image-size',
        default=None,
        type=int,
        metavar='整数',
        help='可选导出视频正方形边长，大于 0 的偶数（默认读 config/operations/export.yaml）',
    )
    parser.add_argument(
        '--max-linear-speed',
        default=None,
        type=float,
        metavar='小数',
        help='导出自适应限速线速度上限，单位 m/s（> 0 仅拉慢超速段，0 关闭；默认读 config/operations/export.yaml）',
    )
    parser.add_argument(
        '--max-angular-speed',
        default=None,
        type=float,
        metavar='小数',
        help='导出自适应限速角速度上限，单位 deg/s（> 0 仅拉慢超速段，0 关闭；默认读 config/operations/export.yaml）',
    )
    parser.add_argument(
        '--max-gripper-crossing-gap-frames',
        default=None,
        type=int,
        metavar='整数',
        help='可选阻止导出跨越夹爪开闭阈值的连续缺失帧数上限（如 10 表示缺口超过 10 帧则报错跳过/阻断）',
    )
    parser.add_argument(
        '--full',
        action='store_true',
        help='跳过历史 MP4 增量复用，强制全量重新编码所有视频',
    )
    parser.add_argument('--show-config', action='store_true',
                        help='只输出生效导出配置 JSON，不读取轨迹或启动 LeRobot')
    return parser


def _normalize_output(path: Path) -> Path:
    absolute = path.expanduser().absolute()
    return absolute.parent.resolve() / absolute.name


def _resolve_export_targets(
    args: argparse.Namespace, datasets_root: Path
) -> tuple[list[tuple[Path, list[Path]]], list[Path]]:
    resolved_inputs = [settings.resolve_task_input(path) for path in args.inputs]
    if args.output is not None:
        return [(_normalize_output(args.output), resolved_inputs)], resolved_inputs
    return [
        (_normalize_output(output), task_inputs)
        for output, task_inputs in resolve_default_export_targets(resolved_inputs, datasets_root)
    ], resolved_inputs


def _print_task_aggregation_notices(
    resolved_inputs: list[Path],
    targets: list[tuple[Path, list[Path]]],
) -> None:
    resolved_raws = [path.expanduser().resolve() for path in resolved_inputs]
    for normalized_output, task_inputs in targets:
        task_dir = task_inputs[0].resolve()
        expanded_subpaths = [
            raw for raw in resolved_raws if raw != task_dir and raw.is_relative_to(task_dir)
        ]
        if expanded_subpaths:
            print(
                f'提示：未指定 --output，已自动聚合任务全部批次：{task_dir} → {normalized_output}'
                '（仅导出单批/单条请显式传 --output）',
                flush=True,
            )


def _arms_group_label(arms: tuple[str, ...]) -> str:
    if arms == ('left', 'right'):
        return '双手'
    if arms == ('left',):
        return '左手'
    if arms == ('right',):
        return '右手'
    return '/'.join(arms)


def _build_show_config_report(
    args: argparse.Namespace,
    defaults,
    configured,
    *,
    resolved_python: str,
    datasets_root: Path,
) -> dict:
    effective = dict(
        configured.values,
        resolved_python=resolved_python,
        resolved_datasets_root=str(datasets_root),
    )
    if args.inputs:
        targets, _ = _resolve_export_targets(args, datasets_root)
        if len(targets) == 1:
            effective['output'] = str(targets[0][0])
        else:
            effective['outputs'] = [str(output) for output, _ in targets]
    return dict(
        program='umi-export',
        operation='export',
        scope='configuration_only',
        precedence=['project_defaults', 'environment', 'command_line'],
        defaults=dict(defaults.values),
        effective=effective,
        configuration=configured.report(),
    )


def _run_export_with_cache(
    inputs: list[Path],
    output: Path,
    *,
    fps: int,
    lerobot_version: str,
    gripper_action_close_threshold: float,
    action_shift_frames: int,
    image_size: int | None,
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
    full: bool = False,
):
    with TemporaryDirectory(prefix='umi-export-cache.') as cache:
        # LeRobot 读回本地 Parquet 时会构建 Arrow 缓存。
        previous_cache = os.environ.get('HF_DATASETS_CACHE')
        os.environ['HF_DATASETS_CACHE'] = cache
        try:
            from umi.export.dataset import export_dataset

            return export_dataset(
                inputs,
                output,
                fps=fps,
                lerobot_version=lerobot_version,
                gripper_action_close_threshold=gripper_action_close_threshold,
                action_shift_frames=action_shift_frames,
                image_size=image_size,
                max_linear_speed_m_s=max_linear_speed_m_s,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
                full=full,
            )
        finally:
            if previous_cache is None:
                os.environ.pop('HF_DATASETS_CACHE', None)
            else:
                os.environ['HF_DATASETS_CACHE'] = previous_cache


def _print_export_result(
    result,
    *,
    lerobot_version: str,
    close_threshold: float,
    include_training_snippet: bool = True,
) -> None:
    for path in result.skipped:
        print(f'跳过未发布的 take · {path}')
    for path in result.excluded:
        print(f'跳过已排除的 take · {path}')
    reuse_part = (
        f'（复用视频 {result.reused_episodes} 个，新编码 {result.episodes - result.reused_episodes} 个）'
        if result.reused_episodes > 0
        else ''
    )
    excluded_part = f' · 跳过已排除 {len(result.excluded)} 个' if result.excluded else ''
    print(
        f'已导出 LeRobot {lerobot_version}（flange）· {result.episodes} 个 episode{reuse_part} · {result.frames} 帧{excluded_part} · {result.output}'
    )
    if result.instructions:
        rendered = ' | '.join(repr(text) if text else '（空）' for text in result.instructions)
        print(f'任务指令（{len(result.instructions)} 种）：{rendered}')
    arm_labels = {'left': '左手', 'right': '右手'}
    for arm, stats in result.gripper_summary.items():
        mm_part = (
            f' · 实测 P05–P95 {stats["distance_mm_p05"]:.1f}–{stats["distance_mm_p95"]:.1f} mm'
            if 'distance_mm_p05' in stats and 'distance_mm_p95' in stats
            else ''
        )
        print(
            f'夹爪 state（{arm_labels.get(arm, arm)}）：'
            f'0 占 {stats["clipped_low_fraction"]:.1%} · '
            f'连续 (0,1) 占 {stats["continuous_fraction"]:.1%} · '
            f'1 占 {stats["clipped_high_fraction"]:.1%} · '
            f'action 闭合阈值 {close_threshold:g}{mm_part}'
        )
    if include_training_snippet and result.arms:
        cameras_yaml = ', '.join(f'hand_{arm}_color' for arm in result.arms)
        print(f'下游训练配置：\n  data:\n    path: {result.output}\n    cameras: [{cameras_yaml}]')


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.fps is not None and args.fps <= 0:
        parser.error('--fps 必须是正整数')
    if args.image_size is not None and (args.image_size <= 0 or args.image_size % 2 != 0):
        parser.error('--image-size 必须是大于 0 的偶数')
    if args.gripper_action_close_threshold is not None and not (0.0 < args.gripper_action_close_threshold < 1.0):
        parser.error('--gripper-action-close-threshold 必须在 (0, 1) 内')
    if args.action_shift_frames is not None and args.action_shift_frames < 0:
        parser.error('--action-shift-frames 必须是非负整数')
    if args.max_linear_speed is not None and args.max_linear_speed < 0.0:
        parser.error('--max-linear-speed 必须大于等于 0（0 表示关闭限速）')
    if args.max_angular_speed is not None and args.max_angular_speed < 0.0:
        parser.error('--max-angular-speed 必须大于等于 0（0 表示关闭限速）')
    if args.max_gripper_crossing_gap_frames is not None and args.max_gripper_crossing_gap_frames < 0:
        parser.error('--max-gripper-crossing-gap-frames 必须是非负整数')

    lerobot_version = args.lerobot_version or ''
    try:
        defaults = settings.load('export')
        explicit = {
            ('image_size_px' if key == 'image_size' else key): getattr(args, key)
            for key in ('fps', 'lerobot_version', 'gripper_action_close_threshold', 'action_shift_frames', 'image_size')
            if getattr(args, key) is not None
        }
        if args.max_linear_speed is not None:
            explicit['max_linear_speed_m_s'] = None if args.max_linear_speed == 0.0 else args.max_linear_speed
        if args.max_angular_speed is not None:
            explicit['max_angular_speed_deg_s'] = None if args.max_angular_speed == 0.0 else args.max_angular_speed
        configured = settings.load(
            'export',
            environment={settings.SNAPSHOT_ENV: json.dumps({'export': defaults.report()})},
            overrides=explicit,
            origins={
                'image_size_px': 'command_line:--image-size',
                'max_linear_speed_m_s': 'command_line:--max-linear-speed',
                'max_angular_speed_deg_s': 'command_line:--max-angular-speed',
            },
        )
        lerobot_version = configured.values['lerobot_version']
        datasets_root = settings.resolve_datasets_root()
        resolved_python = settings.resolve_export_python(
            configured.values['python'],
            fallback_python=os.environ.get('_UMI_CALLER_PYTHON3'),
        )

        if args.show_config:
            report = _build_show_config_report(
                args, defaults, configured, resolved_python=resolved_python, datasets_root=datasets_root
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        if not args.inputs:
            parser.error('需要至少一个任务名或输入路径（查看生效配置请使用 --show-config）')

        targets, resolved_inputs = _resolve_export_targets(args, datasets_root)
        for normalized_output, _ in targets:
            validate_export_target(normalized_output)
        if args.output is None:
            _print_task_aggregation_notices(resolved_inputs, targets)

        close_threshold = configured.values['gripper_action_close_threshold']
        export_kwargs = dict(
            fps=configured.values['fps'],
            lerobot_version=lerobot_version,
            gripper_action_close_threshold=close_threshold,
            action_shift_frames=configured.values['action_shift_frames'],
            image_size=configured.values['image_size_px'],
            max_linear_speed_m_s=configured.values['max_linear_speed_m_s'],
            max_angular_speed_deg_s=configured.values['max_angular_speed_deg_s'],
            max_gripper_crossing_gap_frames=args.max_gripper_crossing_gap_frames,
            full=bool(args.full),
        )

        if len(targets) == 1:
            normalized_output, export_inputs = targets[0]
            result = _run_export_with_cache(export_inputs, normalized_output, **export_kwargs)
            _print_export_result(
                result,
                lerobot_version=lerobot_version,
                close_threshold=close_threshold,
                include_training_snippet=True,
            )
            return 0

        succeeded = []
        failed: list[tuple[str, str]] = []
        for index, (normalized_output, export_inputs) in enumerate(targets, start=1):
            prefix = '\n' if index > 1 else ''
            print(f'{prefix}[{index}/{len(targets)}] 导出任务 {normalized_output.name} → {normalized_output}', flush=True)
            try:
                result = _run_export_with_cache(export_inputs, normalized_output, **export_kwargs)
            except (OSError, ValueError, RuntimeError) as error:
                print(f'umi-export：[{normalized_output.name}] {error}', file=sys.stderr, flush=True)
                failed.append((normalized_output.name, str(error)))
                continue
            succeeded.append(result)
            _print_export_result(
                result,
                lerobot_version=lerobot_version,
                close_threshold=close_threshold,
                include_training_snippet=False,
            )

        total_episodes = sum(item.episodes for item in succeeded)
        total_reused = sum(item.reused_episodes for item in succeeded)
        total_frames = sum(item.frames for item in succeeded)
        reuse_part = (
            f'（复用视频 {total_reused} 个，新编码 {total_episodes - total_reused} 个）'
            if total_reused > 0
            else ''
        )
        failed_part = f' · 失败 {len(failed)} 个' if failed else ''
        print(
            f'\n批量导出完成：成功 {len(succeeded)}/{len(targets)} 个任务{failed_part}'
            f' · 共 {total_episodes} 个 episode{reuse_part} · {total_frames} 帧'
        )
        if succeeded:
            by_arms: dict[tuple[str, ...], list] = {}
            for item in succeeded:
                if item.arms:
                    by_arms.setdefault(item.arms, []).append(item)
            if len(by_arms) == 1:
                arms, group = next(iter(by_arms.items()))
                cameras_yaml = ', '.join(f'hand_{arm}_color' for arm in arms)
                sources_yaml = '\n'.join(f'      - {item.output}' for item in group)
                print(f'下游训练配置：\n  data:\n    sources:\n{sources_yaml}\n    cameras: [{cameras_yaml}]')
            elif len(by_arms) > 1:
                print('注意：本次导出的任务包含不同手别，训练不可跨手别混用；已按手别分组列出配置：')
                for arms, group in by_arms.items():
                    cameras_yaml = ', '.join(f'hand_{arm}_color' for arm in arms)
                    sources_yaml = '\n'.join(f'      - {item.output}' for item in group)
                    print(f'[{_arms_group_label(arms)}]\n  data:\n    sources:\n{sources_yaml}\n    cameras: [{cameras_yaml}]')
        return 1 if failed else 0
    except KeyboardInterrupt:
        print('umi-export：导出中断', file=sys.stderr)
        return 130
    except ImportError as error:
        print(
            f'umi-export：当前解释器（{sys.executable}）无法导入 LeRobot {lerobot_version}：{error}；'
            '请检查 config/operations/export.yaml 的 python 或环境变量 UMI_EXPORT_PYTHON',
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, RuntimeError) as error:
        print(f'umi-export：{error}', file=sys.stderr)
        return 1


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, _interrupt)
    raise SystemExit(main())
