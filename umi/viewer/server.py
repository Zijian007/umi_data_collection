"""Dependency-free local HTTP server for the UMI trajectory viewer."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from umi.viewer import ViewerDataError
from umi.viewer import video as media
from umi.viewer.cache import root as cache_root
from umi.viewer.recordings import RecordingCatalog
from umi.viewer.video import decode_frame
from umi.viewer.video import preview_file
from umi.viewer.video import preview_status
from umi.viewer.video import video_version
from umi.config import operational_settings as settings
from umi.infra.paths import SCENES_ROOT

STATIC = Path(__file__).resolve().parent / 'static'
DEFAULT_ROOT = SCENES_ROOT


def byte_range(header: str, size: int) -> tuple[int, int]:
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
    if not match or size <= 0 or not any(match.groups()):
        raise ValueError('无效的视频字节区间')
    first, last = match.groups()
    if not first:
        count = int(last)
        if count == 0:
            raise ValueError('无效的视频字节区间')
        return max(0, size - count), size - 1
    start, end = int(first), min(int(last), size - 1) if last else size - 1
    if start >= size or start > end:
        raise ValueError('视频字节区间越界')
    return start, end


class ViewerHTTPServer(ThreadingHTTPServer):
    """HTTP server binding one RecordingCatalog for ViewerRequestHandler instances."""

    def __init__(self, server_address: tuple[str, int], catalog: RecordingCatalog) -> None:
        self.catalog = catalog
        super().__init__(server_address, ViewerRequestHandler)


class ViewerRequestHandler(BaseHTTPRequestHandler):
    """Serve static assets and read-only trajectory/media endpoints from ``self.server.catalog``."""

    disable_nagle_algorithm = True

    def log_message(self, message, *args):
        if args and str(args[1] if len(args) > 1 else '').startswith(('4', '5')):
            super().log_message(message, *args)

    def send_content_headers(self, status, content_type, length, extra=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        if status != 304:
            self.send_header('Content-Length', str(length))
        self.send_header('X-Content-Type-Options', 'nosniff')
        if 'Cache-Control' not in (extra or {}):
            self.send_header('Cache-Control', 'no-cache')
        for key, value in (extra or {}).items():
            self.send_header(key, str(value))
        self.end_headers()

    def json(self, value, status=200):
        content = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.send_content_headers(status, 'application/json; charset=utf-8', len(content))
        if self.command != 'HEAD':
            self.wfile.write(content)

    def file(self, path, video=False, immutable=False):
        with path.open('rb') as source:
            stat = os.fstat(source.fileno())
            size, start, end, status = stat.st_size, 0, stat.st_size - 1, 200
            extra = {}
            content_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            if video:
                etag = f'"{stat.st_mtime_ns:x}-{size:x}"'
                extra.update({'Accept-Ranges': 'bytes', 'ETag': etag})
                if immutable:
                    extra['Cache-Control'] = 'private, max-age=86400, immutable'
                requested = self.headers.get('Range')
                if not requested and self.headers.get('If-None-Match') == etag:
                    self.send_content_headers(304, content_type, 0, extra)
                    return
                if requested and self.headers.get('If-Range', etag) == etag:
                    try:
                        start, end = byte_range(requested, size)
                    except ValueError:
                        self.send_content_headers(416, content_type, 0, {'Content-Range': f'bytes */{size}'})
                        return
                    status = 206
                    extra['Content-Range'] = f'bytes {start}-{end}/{size}'
            if path.suffix == '.mjs':
                content_type = 'text/javascript'
            self.send_content_headers(status, content_type, max(0, end - start + 1), extra)
            if self.command == 'HEAD':
                return
            source.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                block = source.read(min(256 * 1024, remaining))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def do_HEAD(self):
        self.do_GET()

    def serve_recording(self, key, media_path):
        catalog = self.server.catalog
        if media_path == '/map':
            self.json(catalog.load_map_points(key))
            return
        if media_path == '/poster_vio':
            self.json(catalog.load_poster_vio_viz(key))
            return
        rear = media_path.startswith('/rear/')
        if rear:
            source = catalog.rear_source(key)
            if source is None:
                self.json({'error': '没有可用的环境镜头原片或成片'}, 404)
                return
            path, clip = source
            media_path = media_path.removeprefix('/rear')
        else:
            path, clip = catalog.video_path(key), None
            if path is None:
                self.json({'error': '未找到工作镜头视频'}, 404)
                return

        clip_args = (clip,) if rear else ()
        prefix = f'/api/recordings/{key}' + ('/rear' if rear else '')
        if media_path == '/preview':
            status = preview_status(path, *clip_args)
            if status['status'] == 'ready':
                status['url'] = f'{prefix}/preview/video?v={status["version"]}'
            self.json(status)
            return
        query = parse_qs(urlsplit(self.path).query)
        if media_path == '/preview/video':
            self.file(preview_file(path, query.get('v', [''])[0], *clip_args), video=True, immutable=True)
        elif media_path == '/frame':
            # A crop of an INSV is addressable as soon as the aligned preview exists.
            if clip is not None:
                path = preview_file(path, None, clip)
            seconds = float(query.get('t', ['0'])[0])
            version = query.get('v', [None])[0]
            if version is not None and version != video_version(path):
                raise ViewerDataError('原视频已更新，请重新选择录像。')
            image = decode_frame(path, seconds)
            headers = {'Cache-Control': 'private, max-age=86400, immutable'} if version else None
            self.send_content_headers(200, 'image/jpeg', len(image), headers)
            if self.command != 'HEAD':
                self.wfile.write(image)
        elif clip is None:
            self.file(path, video=True)
        else:
            self.json({'error': '环境镜头请通过预览播放'}, 404)

    def serve_static(self, route):
        relative = 'index.html' if route == '/' else route.lstrip('/')
        path = (STATIC / relative).resolve()
        if not path.is_relative_to(STATIC) or not path.is_file():
            self.json({'error': '页面不存在'}, 404)
        else:
            self.file(path)

    def do_GET(self):
        try:
            catalog = self.server.catalog
            route = unquote(urlsplit(self.path).path)
            if route == '/api/recordings':
                self.json(catalog.scan())
            elif match := re.fullmatch(r'/api/recordings/([0-9a-f]{20})(/playback|/details|/video|/frame|/map|/poster_vio|/preview|/preview/video|/rear/(?:video|frame|preview|preview/video))?', route):
                key, media_path = match.groups()
                if media_path == '/playback':
                    self.json(catalog.playback(key))
                elif media_path == '/details':
                    self.json(catalog.details(key))
                elif media_path is None:
                    self.json(catalog.load(key))
                else:
                    self.serve_recording(key, media_path)
            else:
                self.serve_static(route)
        except (ViewerDataError, ValueError) as error:
            self.json({'error': str(error)}, 400)
        except OSError as error:
            if not isinstance(error, (BrokenPipeError, ConnectionResetError)):
                self.json({'error': f'无法读取文件：{error}'}, 404)

    def _same_origin_ok(self) -> bool:
        origin = self.headers.get('Origin')
        if not origin:
            return True
        origin_host = urlsplit(origin).netloc.strip().lower()
        request_host = (self.headers.get('Host') or '').strip().lower()
        return bool(origin_host and request_host and origin_host == request_host)

    def do_POST(self):
        try:
            route = unquote(urlsplit(self.path).path)
            match = re.fullmatch(r'/api/recordings/([0-9a-f]{20})/exclusion', route)
            if not match:
                self.json({'error': '接口不存在'}, 404)
                return
            if not self._same_origin_ok():
                self.json({'error': '拒绝跨源写请求'}, 403)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                self.json({'error': '无效的请求体长度'}, 400)
                return
            if length <= 0 or length > 4096:
                self.json({'error': '请求体为空或超过 4 KB 上限'}, 400)
                return
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.json({'error': '请求体必须是有效 JSON'}, 400)
                return
            if not isinstance(body, dict) or not isinstance(body.get('excluded'), bool):
                self.json({'error': '字段 excluded 必须是布尔值'}, 400)
                return
            reason = body.get('reason', '')
            if not isinstance(reason, str) or len(reason) > 500:
                self.json({'error': '字段 reason 必须是长度不超过 500 的字符串'}, 400)
                return
            result = self.server.catalog.set_exclusion(
                match.group(1),
                excluded=body['excluded'],
                reason=reason,
            )
            self.json(result, 200)
        except KeyError:
            self.json({'error': '录像不存在，请刷新列表。'}, 404)
        except (ViewerDataError, ValueError) as error:
            self.json({'error': str(error)}, 400)
        except OSError as error:
            if not isinstance(error, (BrokenPipeError, ConnectionResetError)):
                self.json({'error': f'无法写入排除清单：{error}'}, 500)


def parse_port(value: str) -> int:
    port = int(value)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError('端口必须在 0–65535 之间；0 表示自动选择空闲端口')
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='umi-view.sh', description='本地 UMI 三维轨迹、姿态和视频同步查看器',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='示例：\n  ./umi-view.sh\n  ./umi-view.sh scenes/test_shelf --port 9092\n'
               '  ./umi-view.sh /path/to/take_001/results\n启动后按终端地址访问网页，Ctrl+C 停止。\n'
               '完整参数参考：docs/命令行参数.md。')
    parser.add_argument('root', nargs='?', type=Path, default=None, metavar='数据目录',
                        help='场景/批次/任务目录或单个结果目录；默认读 config/operations/viewer.yaml 的 scenes_root')
    parser.add_argument('--host', default=None, help='监听地址，默认 viewer.yaml 的 host（127.0.0.1）；远程访问可指定 0.0.0.0')
    parser.add_argument('--port', type=parse_port, default=None,
                        help='监听端口，默认 viewer.yaml 的 port（9092）；范围 0–65535，0 自动选择空闲端口')
    parser.add_argument('--show-config', action='store_true', help='只输出生效启动配置 JSON，不扫描结果、不监听端口；查看器不读取算法 YAML')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        defaults = settings.current('viewer')
        export_budget = settings.current('runtime')
        explicit = {key: getattr(args, key) for key in ('host', 'port') if getattr(args, key) is not None}
        configured = settings.load('viewer', environment={settings.SNAPSHOT_ENV: json.dumps({'viewer': defaults.report()})},
                                   overrides=explicit)
        args.host, args.port = configured.values['host'], configured.values['port']
        default_root = settings.resolve_viewer_scenes_root(defaults.values['scenes_root'])
        effective_root = (
            args.root.expanduser().resolve()
            if args.root is not None
            else settings.resolve_viewer_scenes_root(configured.values['scenes_root'])
        )
        if args.show_config:
            configuration = configured.report()
            print(json.dumps(dict(program='umi-view', operation='serve', scope='configuration_only',
                precedence=configuration['precedence'], defaults=dict(root=str(default_root), **defaults.values),
                effective=dict(root=str(effective_root), **configured.values),
                configuration=configuration,
                map_export=dict(timeout_s=export_budget.values['map_export_timeout_s'],
                                origin=export_budget.origins['map_export_timeout_s']),
                cache=dict(path=str(cache_root()), origin='environment:UMI_VIEW_CACHE' if os.environ.get('UMI_VIEW_CACHE')
                           else 'XDG_CACHE_HOME/umi-view or ~/.cache/umi-view')),
                ensure_ascii=False, indent=2))
            return 0
        catalog = RecordingCatalog(effective_root)
        catalog.scan()
        server = ViewerHTTPServer((args.host, args.port), catalog)
    except (OSError, ValueError) as error:
        parser.exit(2, f'无法启动 UMI Trace：{error}\n')
    print(f'UMI Trace · http://{args.host if args.host != "0.0.0.0" else "127.0.0.1"}:{server.server_port}', flush=True)
    print(f'数据目录：{catalog.root}\n配置：{", ".join(configured.sources)}；'
          f'解码并发 {configured.values["decode_concurrency"]}，预览并发 {configured.values["preview_workers"]}，'
          f'每图最多 {configured.values["map_max_points"]} 点；缓存：{cache_root()}\n按 Ctrl+C 停止。', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        media.shutdown()
    return 0
