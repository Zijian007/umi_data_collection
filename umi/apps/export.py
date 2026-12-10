"""将已发布的双手轨迹和视频导出到本地 LeRobot 数据集。"""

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
    default_export_output,
    default_repo_id,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='umi-export.sh',
        description=__doc__,
        epilog='默认值来自 config/operations/export.yaml；省略 --output 时默认导出到 exports/<场景>_<批次>。',
    )
    parser.add_argument('inputs', nargs='*', type=Path, metavar='路径', help='场景、采集批次、take 或 results 目录')
    parser.add_argument('--output', type=Path, default=None, metavar='目录',
                        help='新的本地数据集目录（默认按 config/operations/export.yaml 的 output_root/<场景>_<批次> 推导）')
    parser.add_argument('--repo-id', default=None, metavar='命名空间/名称',
                        help='本地 LeRobot 数据集标识（默认 <repo_id_namespace>/<目录名>）')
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
        '--force',
        action='store_true',
        help='目标导出目录已存在时，导出并校验通过后安全覆盖旧数据集（拒绝非空无关目录）',
    )
    parser.add_argument('--show-config', action='store_true',
                        help='只输出生效导出配置 JSON，不读取轨迹或启动 LeRobot')
    return parser


def _normalize_output(path: Path) -> Path:
    absolute = path.expanduser().absolute()
    return absolute.parent.resolve() / absolute.name


def _resolve_target(args: argparse.Namespace, output_root: Path, namespace: str) -> tuple[Path, str]:
    chosen_output = args.output if args.output is not None else default_export_output(args.inputs, output_root)
    normalized_output = _normalize_output(chosen_output)
    if args.repo_id is not None:
        repo_id = args.repo_id.strip()
        if not repo_id:
            raise ValueError('--repo-id 不能为空')
    else:
        repo_id = default_repo_id(normalized_output, namespace)
    return normalized_output, repo_id


def _build_show_config_report(
    args: argparse.Namespace,
    defaults,
    configured,
    *,
    resolved_python: str,
    output_root: Path,
) -> dict:
    effective = dict(
        configured.values,
        resolved_python=resolved_python,
        resolved_output_root=str(output_root),
    )
    if args.inputs:
        normalized_output, repo_id = _resolve_target(args, output_root, configured.values['repo_id_namespace'])
        effective['output'] = str(normalized_output)
        effective['repo_id'] = repo_id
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
    repo_id: str,
    fps: int,
    lerobot_version: str,
    gripper_action_close_threshold: float,
    action_shift_frames: int,
    image_size: int | None,
    max_linear_speed_m_s: float | None = None,
    max_angular_speed_deg_s: float | None = None,
    force: bool = False,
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
                repo_id=repo_id,
                fps=fps,
                lerobot_version=lerobot_version,
                gripper_action_close_threshold=gripper_action_close_threshold,
                action_shift_frames=action_shift_frames,
                image_size=image_size,
                max_linear_speed_m_s=max_linear_speed_m_s,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
                force=force,
            )
        finally:
            if previous_cache is None:
                os.environ.pop('HF_DATASETS_CACHE', None)
            else:
                os.environ['HF_DATASETS_CACHE'] = previous_cache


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
        output_root = settings.resolve_export_output_root(configured.values['output_root'])
        resolved_python = settings.resolve_export_python(
            configured.values['python'],
            fallback_python=os.environ.get('_UMI_CALLER_PYTHON3'),
        )

        if args.show_config:
            report = _build_show_config_report(
                args, defaults, configured, resolved_python=resolved_python, output_root=output_root
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        if not args.inputs:
            parser.error('需要至少一个输入路径（查看生效配置请使用 --show-config）')

        normalized_output, repo_id = _resolve_target(args, output_root, configured.values['repo_id_namespace'])
        result = _run_export_with_cache(
            args.inputs,
            normalized_output,
            repo_id=repo_id,
            fps=configured.values['fps'],
            lerobot_version=lerobot_version,
            gripper_action_close_threshold=configured.values['gripper_action_close_threshold'],
            action_shift_frames=configured.values['action_shift_frames'],
            image_size=configured.values['image_size_px'],
            max_linear_speed_m_s=configured.values['max_linear_speed_m_s'],
            max_angular_speed_deg_s=configured.values['max_angular_speed_deg_s'],
            force=bool(args.force),
        )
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

    for path in result.skipped:
        print(f'跳过未发布的 take · {path}')
    for path in result.excluded:
        print(f'跳过已排除的 take · {path}')
    excluded_part = f' · 跳过已排除 {len(result.excluded)} 个' if result.excluded else ''
    print(
        f'已导出 LeRobot {lerobot_version}（flange）· {result.episodes} 个 episode · {result.frames} 帧{excluded_part} · {result.output}'
    )
    if result.instructions:
        rendered = ' | '.join(repr(text) if text else '（空）' for text in result.instructions)
        print(f'任务指令（{len(result.instructions)} 种）：{rendered}')
    arm_labels = {'left': '左手', 'right': '右手'}
    close_threshold = configured.values['gripper_action_close_threshold']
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
    return 0


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, _interrupt)
    raise SystemExit(main())
