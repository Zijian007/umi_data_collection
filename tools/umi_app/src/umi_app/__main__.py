"""./umi-app.sh 入口：解析参数、恢复作业队列并启动单端口工作台服务。"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path

from insv_organizer.configuration.app import REPO_ROOT
from umi.config import operational_settings as settings
from umi.viewer import video as media
from umi_app.jobs import JobManager
from umi_app.scanner import DataRoots
from umi_app.server import WorkbenchApplication, WorkbenchServer


def default_cache_dir() -> Path:
    configured = os.environ.get('UMI_APP_CACHE', '').strip()
    if configured:
        return Path(configured).expanduser().resolve()
    base = os.environ.get('XDG_CACHE_HOME', '').strip() or '~/.cache'
    return (Path(base).expanduser() / 'umi-app').resolve()


def parse_port(value: str) -> int:
    port = int(value)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError('端口必须在 0–65535 之间；0 表示自动选择空闲端口')
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='umi-app.sh',
        description='本地 UMI 数据流水线工作台：任务总览、归档预览、求解/导出作业队列与内嵌 3D 抽检',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='示例：\n  ./umi-app.sh\n  ./umi-app.sh --host 0.0.0.0 --port 9090\n'
               '远程访问推荐 SSH 端口转发：ssh -L 9090:127.0.0.1:9090 <服务器>\n'
               '网页中的每个操作都会显示等价命令，与 umi-organize/solve/export.sh 完全互通。',
    )
    parser.add_argument('--host', default=None, help='监听地址，默认 config/operations/app.yaml 的 host（127.0.0.1）')
    parser.add_argument('--port', type=parse_port, default=None,
                        help='监听端口，默认 app.yaml 的 port（9090）；0 自动选择空闲端口')
    parser.add_argument('--cache-dir', type=Path, default=None,
                        help='作业数据库与日志目录，默认 $UMI_APP_CACHE 或 ~/.cache/umi-app')
    parser.add_argument('--show-config', action='store_true', help='只输出生效配置 JSON，不启动服务')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        explicit = {key: getattr(args, key) for key in ('host', 'port') if getattr(args, key) is not None}
        configured = settings.load('app', overrides=explicit)
        roots = DataRoots.from_data_root(settings.resolve_data_root())
        cache_dir = (args.cache_dir.expanduser().resolve() if args.cache_dir else default_cache_dir())
        if args.show_config:
            print(json.dumps(dict(program='umi-app', configuration=configured.report(),
                                  effective=dict(configured.values, cache_dir=str(cache_dir)),
                                  roots={key: str(getattr(roots, key)) for key in ('data', 'raw', 'tasks', 'datasets')},
                                  repo_root=str(REPO_ROOT)), ensure_ascii=False, indent=2))
            return 0
        cache_dir.mkdir(parents=True, exist_ok=True)
        jobs = JobManager(cache_dir, cwd=REPO_ROOT)
        try:
            recovered = jobs.recover()
            application = WorkbenchApplication(roots, jobs, cache_dir=cache_dir)
            server = WorkbenchServer((configured.values['host'], configured.values['port']), application)
        except Exception:
            jobs.shutdown()
            raise
    except (OSError, ValueError) as error:
        parser.exit(2, f'无法启动 UMI 工作台：{error}\n')

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    jobs.start()
    application.warm_up()
    host = configured.values['host']
    print(f'UMI 工作台 · http://{"127.0.0.1" if host == "0.0.0.0" else host}:{server.server_port}', flush=True)
    print(f'数据目录：{roots.data}\n作业与日志：{cache_dir}' + (f'\n已将 {recovered} 个上次中断的作业标记为失败' if recovered else '')
          + '\n按 Ctrl+C 停止（运行中的作业会被安全中断）。', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n正在停止…', file=sys.stderr, flush=True)
    finally:
        server.server_close()
        jobs.shutdown()
        media.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
