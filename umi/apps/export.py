"""将已发布的双手轨迹和视频导出到本地 LeRobot 数据集。"""

import argparse
import os
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from umi.export import DEFAULT_LEROBOT_VERSION, LEROBOT_VERSIONS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='umi-export.sh', description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path, metavar='路径', help='采集批次、take 或 results 目录')
    parser.add_argument('--output', required=True, type=Path, metavar='目录', help='新的本地数据集目录')
    parser.add_argument('--repo-id', required=True, metavar='命名空间/名称', help='本地 LeRobot 数据集标识')
    parser.add_argument('--fps', default=30, type=int, metavar='整数', help='导出帧率（默认 30）')
    parser.add_argument(
        '--lerobot-version',
        choices=LEROBOT_VERSIONS,
        default=DEFAULT_LEROBOT_VERSION,
        help=f'LeRobot 数据集版本（默认 {DEFAULT_LEROBOT_VERSION}）',
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error('--fps 必须是正整数')

    try:
        with TemporaryDirectory(prefix='umi-export-cache.') as cache:
            # LeRobot 读回本地 Parquet 时会构建 Arrow 缓存。
            previous_cache = os.environ.get('HF_DATASETS_CACHE')
            os.environ['HF_DATASETS_CACHE'] = cache
            try:
                from umi.export.dataset import export_dataset

                result = export_dataset(
                    args.inputs,
                    args.output,
                    repo_id=args.repo_id,
                    fps=args.fps,
                    lerobot_version=args.lerobot_version,
                )
            finally:
                if previous_cache is None:
                    os.environ.pop('HF_DATASETS_CACHE', None)
                else:
                    os.environ['HF_DATASETS_CACHE'] = previous_cache
    except KeyboardInterrupt:
        print('umi-export：导出中断', file=sys.stderr)
        return 130
    except ImportError as error:
        print(
            f'umi-export：请用 UMI_EXPORT_PYTHON 指定支持 LeRobot {args.lerobot_version} 的 Python：{error}',
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, RuntimeError) as error:
        print(f'umi-export：{error}', file=sys.stderr)
        return 1

    for path in result.skipped:
        print(f'跳过未发布的 take · {path}')
    print(
        f'已导出 LeRobot {args.lerobot_version} · {result.episodes} 个 episode · {result.frames} 帧 · {result.output}'
    )
    return 0


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, _interrupt)
    raise SystemExit(main())
