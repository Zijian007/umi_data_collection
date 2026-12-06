"""将已发布的双手轨迹和视频导出到本地 LeRobot 数据集。"""

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from umi.config import operational_settings as settings
from umi.devices.gripper_assets import validate_gripper_range_mm
from umi.export import (
    DEFAULT_LEROBOT_VERSION,
    GRIPPER_MODES,
    LEROBOT_VERSIONS,
    POSE_TARGETS,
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
        '--pose-target',
        choices=POSE_TARGETS,
        default=None,
        help='导出位姿参考系：g2_flange（对齐 G2 左右法兰）或 tcp（原始夹爪 TCP）；默认读 config/operations/export.yaml',
    )
    parser.add_argument(
        '--gripper-mode',
        choices=GRIPPER_MODES,
        default=None,
        help='导出夹爪模式：continuous（连续 [0, 1]，0=全开/1=全闭）或 binary（按 close_threshold_mm 二值化）；默认读 config/operations/export.yaml',
    )
    parser.add_argument(
        '--gripper-closed-mm',
        default=None,
        type=float,
        metavar='毫米',
        help='可选临时覆盖 continuous 模式全闭标签中心距（mm，须与 --gripper-open-mm 同时提供）',
    )
    parser.add_argument(
        '--gripper-open-mm',
        default=None,
        type=float,
        metavar='毫米',
        help='可选临时覆盖 continuous 模式全开标签中心距（mm，须与 --gripper-closed-mm 同时提供）',
    )
    parser.add_argument(
        '--image-size',
        default=None,
        type=int,
        metavar='整数',
        help='可选导出视频正方形边长，大于 0 的偶数（默认读 config/operations/export.yaml）',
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
    if args.gripper_closed_mm is not None and args.gripper_open_mm is not None:
        effective['gripper_closed_mm'] = args.gripper_closed_mm
        effective['gripper_open_mm'] = args.gripper_open_mm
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
    pose_target: str,
    gripper_mode: str,
    gripper_closed_mm: float | None,
    gripper_open_mm: float | None,
    gripper_action_close_threshold: float,
    gripper_action_open_threshold: float,
    gripper_action_lead_s: float,
    image_size: int | None,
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
                pose_target=pose_target,
                gripper_mode=gripper_mode,
                gripper_closed_mm=gripper_closed_mm,
                gripper_open_mm=gripper_open_mm,
                gripper_action_close_threshold=gripper_action_close_threshold,
                gripper_action_open_threshold=gripper_action_open_threshold,
                gripper_action_lead_s=gripper_action_lead_s,
                image_size=image_size,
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
    if (args.gripper_closed_mm is None) != (args.gripper_open_mm is None):
        parser.error('--gripper-closed-mm 与 --gripper-open-mm 必须同时指定')
    if args.gripper_closed_mm is not None:
        try:
            validate_gripper_range_mm(args.gripper_closed_mm, args.gripper_open_mm)
        except ValueError as error:
            parser.error(str(error))

    lerobot_version = DEFAULT_LEROBOT_VERSION
    try:
        defaults = settings.load('export')
        explicit = {
            ('image_size_px' if key == 'image_size' else key): getattr(args, key)
            for key in ('fps', 'lerobot_version', 'pose_target', 'gripper_mode', 'image_size')
            if getattr(args, key) is not None
        }
        configured = settings.load(
            'export',
            environment={settings.SNAPSHOT_ENV: json.dumps({'export': defaults.report()})},
            overrides=explicit,
            origins={'image_size_px': 'command_line:--image-size'},
        )
        lerobot_version = configured.values['lerobot_version']
        gripper_mode = configured.values['gripper_mode']
        if gripper_mode == 'binary' and args.gripper_closed_mm is not None:
            raise ValueError('binary 模式不支持 --gripper-closed-mm / --gripper-open-mm')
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
        pose_target = configured.values['pose_target']
        result = _run_export_with_cache(
            args.inputs,
            normalized_output,
            repo_id=repo_id,
            fps=configured.values['fps'],
            lerobot_version=lerobot_version,
            pose_target=pose_target,
            gripper_mode=gripper_mode,
            gripper_closed_mm=args.gripper_closed_mm,
            gripper_open_mm=args.gripper_open_mm,
            gripper_action_close_threshold=configured.values['gripper_action_close_threshold'],
            gripper_action_open_threshold=configured.values['gripper_action_open_threshold'],
            gripper_action_lead_s=configured.values['gripper_action_lead_s'],
            image_size=configured.values['image_size_px'],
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
    print(
        f'已导出 LeRobot {lerobot_version}（{pose_target} · {gripper_mode}）· {result.episodes} 个 episode · {result.frames} 帧 · {result.output}'
    )
    return 0


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, _interrupt)
    raise SystemExit(main())
