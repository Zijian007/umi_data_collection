"""单端口 HTTP 服务：工作台 API + SSE 作业日志 + 静态前端，并原样挂载 UMI Trace 3D 查看器。"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import sqlite3
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from insv_organizer.configuration.app import DEFAULT_CONFIG, REPO_ROOT
from insv_organizer.configuration.kit import ARM_MODES
from insv_organizer.recordings.scanner import inbox_snapshot
from umi.config import operational_settings as settings
from umi.infra.files import write_json
from umi.store.exclusions import set_take_excluded
from umi.viewer import ViewerDataError
from umi.viewer.recordings import RecordingCatalog
from umi.viewer.server import STATIC as VIEWER_STATIC
from umi.viewer.server import ViewerRequestHandler
from umi_app.jobs import FINAL_STATUSES, JobManager
from umi_app.organizer_bridge import PreviewManager, arm_options, organize_command, organize_defaults, yaml_defaults
from umi_app.scanner import DataRoots, WorkspaceScanner, validate_name

STATIC = Path(__file__).resolve().parent / 'static'
SOLVE_SCRIPT = REPO_ROOT / 'umi-solve.sh'
EXPORT_SCRIPT = REPO_ROOT / 'umi-export.sh'
MAX_BODY_BYTES = 64 * 1024
SSE_POLL_S = 0.5
SSE_HEARTBEAT_S = 15.0
SSE_REPLAY_BYTES = 1024 * 1024  # 打开日志时最多回放最后 1 MB
MAX_INSTRUCTION_CHARS = 500
TAKE_ROUTE = re.compile(r'/api/workbench/tasks/([^/]+)/batches/([^/]+)/takes/([^/]+)/(log|exclusion)')


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f'{label} 必须是字符串列表')
    return list(dict.fromkeys(value))  # 去重且保持顺序


def _optional_text(value: Any, label: str, *, limit: int) -> str | None:
    if value in (None, ''):
        return None
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f'{label} 必须是长度不超过 {limit} 的字符串')
    return value.strip() or None


class WorkbenchApplication:
    """与 HTTP 无关的业务编排：扫描、预览、命令构造与作业入队。"""

    def __init__(self, roots: DataRoots, jobs: JobManager, *, cache_dir: Path,
                 config_path: Path = DEFAULT_CONFIG) -> None:
        self.roots = roots
        self.jobs = jobs
        self.cache_dir = cache_dir
        self.config_path = config_path
        self.scanner = WorkspaceScanner(roots)
        self.previews = PreviewManager(roots, is_organize_running=lambda: jobs.has_active('organize'),
                                       config_path=config_path)
        self._catalog: RecordingCatalog | None = None
        self._catalog_lock = threading.Lock()
        jobs.add_listener(lambda job: self.scanner.invalidate())

    @property
    def catalog(self) -> RecordingCatalog | None:
        """3D 查看器录像库；启动时 tasks/ 尚不存在也能在第一次归档后自动启用。"""
        with self._catalog_lock:
            if self._catalog is None and self.roots.tasks.is_dir():
                self._catalog = RecordingCatalog(self.roots.tasks)
            return self._catalog

    def warm_up(self) -> None:
        threading.Thread(target=self.scanner.overview, name='scanner-warmup', daemon=True).start()

    # ------------------------------------------------------------------ 命令构造
    def _solve_target(self, raw: str, *, must_exist: bool) -> tuple[str, str]:
        parts = [validate_name(part, '路径') for part in str(raw).split('/')]
        if not 1 <= len(parts) <= 3:
            raise ValueError(f'求解目标须为 任务 / 任务/批次 / 任务/批次/take：{raw!r}')
        path = self.roots.tasks.joinpath(*parts)
        if must_exist and not path.is_dir():
            raise ValueError(f'求解目标不存在：{path}')
        return parts[0], parts[0] if len(parts) == 1 else str(path)

    def solve_step(self, targets: list[str], *, jobs: int | None, force: bool,
                   must_exist: bool = True) -> dict[str, Any]:
        if not targets:
            raise ValueError('请至少选择一个求解目标')
        targets = list(dict.fromkeys(targets))
        resolved = [self._solve_target(target, must_exist=must_exist) for target in targets]
        command = [str(SOLVE_SCRIPT), *(arg for _, arg in resolved)]
        if jobs is not None:
            if type(jobs) is not int or not 1 <= jobs <= 256:
                raise ValueError('并行 take 数须为 1–256 的整数')
            command += ['--jobs', str(jobs)]
        if force:
            command.append('--force')
        tasks = sorted({task for task, _ in resolved})
        scope = '、'.join(targets) if len(targets) <= 3 else f'{len(targets)} 个目标'
        return {'kind': 'solve', 'title': f'求解 {scope}', 'tasks': tasks,
                'params': {'targets': targets, 'jobs': jobs, 'force': force}, 'command': command}

    def export_step(self, tasks: list[str], *, full: bool, must_exist: bool = True) -> dict[str, Any]:
        if not tasks:
            raise ValueError('请至少选择一个导出任务')
        for task in tasks:
            validate_name(task, '任务')
            if must_exist and not (self.roots.tasks / task).is_dir():
                raise ValueError(f'任务尚无归档批次，无法导出：{task}')
        command = [str(EXPORT_SCRIPT), *tasks, *(['--full'] if full else [])]
        scope = '、'.join(tasks) if len(tasks) <= 3 else f'{len(tasks)} 个任务'
        return {'kind': 'export', 'title': f'导出 {scope}{"（全量重编码）" if full else ""}', 'tasks': tasks,
                'params': {'full': full}, 'command': command}

    def organize_step(
        self,
        task: str,
        *,
        arm: str | None,
        instruction: str | None,
        preview_id: str,
    ) -> dict[str, Any]:
        validate_name(task, '任务')
        if arm is not None and arm not in ARM_MODES:
            raise ValueError(f'手别无效：{arm!r}，可选 left / right / dual')
        if not (self.roots.raw / task).is_dir():
            raise ValueError(f'原片目录不存在：{self.roots.raw / task}')
        mode = yaml_defaults(self.config_path).get('mode', 'auto')
        if mode != 'auto':
            raise ValueError(f'{self.config_path} 的 run.mode 为 {mode}；工作台归档需要 auto 模式')
        if not isinstance(preview_id, str) or not preview_id.strip():
            raise ValueError('归档提交需要先完成扫描预览（缺少 preview_id）')
        binding = self.previews.get_binding(preview_id.strip())
        if binding['task'] != task or binding['arm'] != arm or binding['instruction'] != instruction:
            raise ValueError('归档参数与扫描预览不一致，请重新扫描预览')
        if not binding['entries']:
            raise ValueError('本次扫描预览没有可提交的归档条目，请重新扫描预览')
        if inbox_snapshot(Path(binding['inbox'])) != binding['raw_snapshot']:
            raise ValueError('原片目录在扫描预览后发生变化，请重新扫描预览后再提交')
        plan_path = self.cache_dir / 'plans' / f'{preview_id.strip()}.json'
        write_json(plan_path, {'raw_snapshot': binding['raw_snapshot'], 'entries': binding['entries']})
        return {'kind': 'organize', 'title': f'归档 {task}', 'tasks': [task],
                'params': {'arm': arm, 'instruction': instruction, 'preview_id': preview_id.strip()},
                'command': organize_command(task, arm=arm, instruction=instruction, expected_plan=plan_path)}

    def enqueue(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        action = body.get('action')
        then = _string_list(body.get('then') or [], 'then')
        if any(item not in ('solve', 'export') for item in then):
            raise ValueError(f'串联步骤只支持 solve / export：{then}')
        jobs_value = body.get('jobs')
        if jobs_value in (None, ''):
            jobs = None
        elif type(jobs_value) is int or (isinstance(jobs_value, str) and jobs_value.isdigit()):
            jobs = int(jobs_value)
        else:
            raise ValueError('并行 take 数须为整数')
        force, full = body.get('force') is True, body.get('full') is True
        if action == 'organize':
            task = body.get('task')
            if not isinstance(task, str):
                raise ValueError('字段 task 必须是任务名')
            preview_id = body.get('preview_id') or ''
            steps = [self.organize_step(task, arm=_optional_text(body.get('arm'), 'arm', limit=8),
                                        instruction=_optional_text(body.get('instruction'), 'instruction',
                                                                   limit=MAX_INSTRUCTION_CHARS),
                                        preview_id=preview_id if isinstance(preview_id, str) else '')]
            tasks = [task]
        elif action == 'solve':
            steps = [self.solve_step(_string_list(body.get('targets'), 'targets'), jobs=jobs, force=force)]
            tasks = steps[0]['tasks']
        elif action == 'export':
            if then:
                raise ValueError('导出之后没有可串联的步骤')
            steps = [self.export_step(_string_list(body.get('tasks'), 'tasks'), full=full)]
            tasks = steps[0]['tasks']
        else:
            raise ValueError(f'未知操作：{action!r}')
        if 'solve' in then:
            if action != 'organize':
                raise ValueError('只有归档之后可以串联求解')
            steps.append(self.solve_step(tasks, jobs=jobs, force=force, must_exist=False))
        if 'export' in then:
            if action == 'organize' and 'solve' not in then:
                raise ValueError('归档后直接导出前须先求解，请同时勾选求解')
            steps.append(self.export_step(tasks, full=full, must_exist=False))
        return self.jobs.enqueue(steps)

    # ------------------------------------------------------------------ 其他
    def set_exclusion(self, task: str, batch: str, take: str, body: dict[str, Any]) -> dict[str, Any]:
        excluded = body.get('excluded')
        reason = body.get('reason', '')
        if not isinstance(excluded, bool):
            raise ValueError('字段 excluded 必须是布尔值')
        if not isinstance(reason, str) or len(reason) > 500:
            raise ValueError('字段 reason 必须是长度不超过 500 的字符串')
        batch_dir = self.scanner.batch_dir(task, batch)
        validate_name(take, 'take')
        if not (batch_dir / take).is_dir() and not (batch_dir / '.pipeline' / 'tasks' / take).is_dir():
            raise FileNotFoundError(f'take 不存在：{batch_dir / take}')
        updated = set_take_excluded(batch_dir, take, excluded=excluded, reason=reason)
        info = updated.get(take)
        self.scanner.invalidate()
        return {'task': task, 'batch': batch, 'take': take, 'excluded': info is not None,
                'excluded_reason': (info or {}).get('reason', '')}

    def set_exclusions_batch(self, task: str, body: dict[str, Any]) -> dict[str, Any]:
        validate_name(task, '任务')
        items = body.get('items')
        excluded = body.get('excluded')
        reason = body.get('reason', '')
        if not isinstance(items, list) or not items:
            raise ValueError('请至少选择一个 take')
        if len(items) > 500:
            raise ValueError('单次批量操作最多支持 500 条 take')
        if not isinstance(excluded, bool):
            raise ValueError('字段 excluded 必须是布尔值')
        if not isinstance(reason, str) or len(reason) > 500:
            raise ValueError('字段 reason 必须是长度不超过 500 的字符串')
        resolved: list[tuple[str, Path, str]] = []
        seen: set[tuple[str, str]] = set()
        for entry in items:
            if not isinstance(entry, dict):
                raise ValueError('items 的每项必须是包含 batch 和 take 的对象')
            batch = validate_name(entry.get('batch', ''), '批次')
            take = validate_name(entry.get('take', ''), 'take')
            if (batch, take) in seen:
                continue
            seen.add((batch, take))
            batch_dir = self.scanner.batch_dir(task, batch)
            if not (batch_dir / take).is_dir() and not (batch_dir / '.pipeline' / 'tasks' / take).is_dir():
                raise FileNotFoundError(f'take 不存在：{batch_dir / take}')
            resolved.append((batch, batch_dir, take))
        results = []
        for batch, batch_dir, take in resolved:
            updated = set_take_excluded(batch_dir, take, excluded=excluded, reason=reason)
            info = updated.get(take)
            results.append({'batch': batch, 'take': take, 'excluded': info is not None,
                            'excluded_reason': (info or {}).get('reason', '')})
        self.scanner.invalidate()
        return {'task': task, 'excluded': excluded, 'count': len(results), 'results': results}

    def settings_report(self) -> dict[str, Any]:
        report = {kind: settings.current(kind).report() for kind in ('storage', 'runtime', 'export', 'viewer', 'app')}
        return {
            'roots': {key: str(getattr(self.roots, key)) for key in ('data', 'raw', 'tasks', 'datasets')},
            'cache_dir': str(self.cache_dir),
            'repo_root': str(REPO_ROOT),
            'organize': {'config_path': str(self.config_path), **yaml_defaults(self.config_path)},
            'arm_options': arm_options(),
            'operations': report,
        }


class WorkbenchServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], application: WorkbenchApplication) -> None:
        self.application = application
        # 只接受 IP 字面量或本机主机名的 Host：防止恶意网页通过 DNS 重绑定以“同源”身份调用本地接口。
        self.allowed_hostnames = {'localhost', socket.gethostname().lower(), socket.getfqdn().lower()}
        super().__init__(address, WorkbenchHandler)

    @property
    def catalog(self) -> RecordingCatalog | None:
        return self.application.catalog


class WorkbenchHandler(ViewerRequestHandler):
    """继承查看器处理器以复用视频 Range/帧解码/排除接口；其余路由由工作台接管。"""

    @property
    def app(self) -> WorkbenchApplication:
        return self.server.application

    def _route(self) -> tuple[str, dict[str, list[str]]]:
        parts = urlsplit(self.path)
        return unquote(parts.path), parse_qs(parts.query)

    def _body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError as error:
            raise ValueError('无效的请求体长度') from error
        if length > MAX_BODY_BYTES:
            raise ValueError('请求体超过 64 KB 上限')
        if length <= 0:
            return {}
        try:
            body = json.loads(self.rfile.read(length).decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError('请求体必须是有效 JSON') from error
        if not isinstance(body, dict):
            raise ValueError('请求体必须是 JSON 对象')
        return body

    def _static(self, root: Path, relative: str) -> None:
        path = (root / (relative or 'index.html')).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            self.json({'error': '页面不存在'}, 404)
        else:
            self.file(path)

    def _viewer_index(self) -> None:
        html = (VIEWER_STATIC / 'index.html').read_text(encoding='utf-8')
        html = html.replace('href="/app.css"', 'href="/viewer/app.css"').replace('src="/app.mjs"', 'src="/viewer/app.mjs"')
        content = html.encode('utf-8')
        self.send_content_headers(200, 'text/html; charset=utf-8', len(content))
        if self.command != 'HEAD':
            self.wfile.write(content)

    def _host_allowed(self) -> bool:
        hostname = urlsplit(f'//{(self.headers.get("Host") or "").strip()}').hostname or ''
        try:
            ipaddress.ip_address(hostname)
            return True
        except ValueError:
            return hostname in self.server.allowed_hostnames

    def _reject_host(self) -> bool:
        if self._host_allowed():
            return False
        self.json({'error': '拒绝非本机主机名的访问（请用 IP、localhost 或本机主机名打开）'}, 403)
        return True

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        if self._reject_host():
            return
        route, query = self._route()
        try:
            if route.startswith('/api/recordings'):
                if self.app.catalog is None:
                    self.json({'error': f'数据目录不存在：{self.app.roots.tasks}'}, 404)
                else:
                    super().do_GET()
            elif route == '/viewer':
                self.send_response(302)
                self.send_header('Location', '/viewer/' + (f'?{urlsplit(self.path).query}' if '?' in self.path else ''))
                self.send_header('Content-Length', '0')
                self.end_headers()
            elif route in ('/viewer/', '/viewer/index.html'):
                self._viewer_index()
            elif route.startswith('/viewer/'):
                self._static(VIEWER_STATIC, route.removeprefix('/viewer/'))
            elif route.startswith('/api/workbench/'):
                self._api_get(route, query)
            elif route == '/' or route.startswith('/static/'):
                self._static(STATIC, route.removeprefix('/static/').lstrip('/'))
            else:
                self.json({'error': '页面不存在'}, 404)
        except (KeyError, FileNotFoundError) as error:
            self.json({'error': f'资源不存在：{error}'}, 404)
        except (ValueError, ViewerDataError) as error:
            self.json({'error': str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _api_get(self, route: str, query: dict[str, list[str]]) -> None:
        app = self.app
        refresh = (query.get('refresh') or ['0'])[0].lower() in ('1', 'true')
        if route == '/api/workbench/overview':
            self.json({**app.scanner.overview(refresh=refresh), 'jobs': app.jobs.list(limit=20)})
        elif match := re.fullmatch(r'/api/workbench/tasks/([^/]+)', route):
            task = app.scanner.task(match.group(1), include_takes=True, refresh=refresh)
            self.json({**task, 'jobs': [job for job in app.jobs.list(limit=200) if match.group(1) in job['tasks']][:20]})
        elif (match := TAKE_ROUTE.fullmatch(route)) and match.group(4) == 'log':
            self.json(app.scanner.take_log(*match.groups()[:3]))
        elif route == '/api/workbench/organize/defaults':
            self.json(organize_defaults(app.roots, (query.get('task') or [''])[0], config_path=app.config_path))
        elif match := re.fullmatch(r'/api/workbench/organize/preview/([0-9a-f]+)', route):
            self.json(app.previews.get(match.group(1)))
        elif route == '/api/workbench/jobs':
            limit = int((query.get('limit') or ['100'])[0])
            self.json({'jobs': app.jobs.list(limit=max(1, min(limit, 500)))})
        elif match := re.fullmatch(r'/api/workbench/jobs/(\d+)', route):
            job = app.jobs.get(int(match.group(1)))
            self.json({'job': job, 'pipeline': app.jobs.pipeline(job['pipeline_id'])})
        elif match := re.fullmatch(r'/api/workbench/jobs/(\d+)/stream', route):
            offset = int((query.get('offset') or ['0'])[0])
            if offset < 0:
                raise ValueError('offset 不能为负数')
            self._stream(int(match.group(1)), offset)
        elif route == '/api/workbench/settings':
            self.json(app.settings_report())
        else:
            self.json({'error': '接口不存在'}, 404)

    def _sse(self, event: str, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False)
        self.wfile.write(f'event: {event}\ndata: {data}\n\n'.encode())
        self.wfile.flush()

    def _stream(self, job_id: int, offset: int) -> None:
        jobs = self.app.jobs
        job = jobs.get(job_id)
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('X-Accel-Buffering', 'no')
        self.end_headers()
        if offset == 0 and (start := jobs.tail_offset(job_id, SSE_REPLAY_BYTES)):
            self._sse('log', {'text': f'……（日志较长，省略前 {start // 1024} KB，完整日志见 {job["log_path"]}）\n',
                              'offset': start})
            offset = start
        last_state = None
        last_beat = time.monotonic()
        while not jobs.is_stopping:
            try:
                text, offset = jobs.read_log(job_id, offset)
            except sqlite3.ProgrammingError:
                return
            if text:
                self._sse('log', {'text': text, 'offset': offset})
            job = jobs.get(job_id)
            pipeline = jobs.pipeline(job['pipeline_id'])
            state = (
                job['status'],
                job['progress_text'],
                job['progress_done'],
                job['progress_total'],
                job['cancel_requested'],
                tuple((step['id'], step['status'], step['cancel_requested']) for step in pipeline),
            )
            if state != last_state:
                self._sse('status', {'job': job, 'pipeline': pipeline})
                last_state = state
            if job['status'] in FINAL_STATUSES and not text:
                self._sse('done', {'job': job, 'pipeline': pipeline})
                return
            if time.monotonic() - last_beat > SSE_HEARTBEAT_S:
                self.wfile.write(b': keep-alive\n\n')
                self.wfile.flush()
                last_beat = time.monotonic()
            if not text:
                time.sleep(SSE_POLL_S)

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        if self._reject_host():
            return
        route, _ = self._route()
        if not self._same_origin_ok():
            self.json({'error': '拒绝跨源写请求'}, 403)
            return
        try:
            if route.startswith('/api/recordings/'):
                if self.app.catalog is None:
                    self.json({'error': f'数据目录不存在：{self.app.roots.tasks}'}, 404)
                else:
                    super().do_POST()
                    self.app.scanner.invalidate()
            elif route.startswith('/api/workbench/'):
                self._api_post(route)
            else:
                self.json({'error': '接口不存在'}, 404)
        except (KeyError, FileNotFoundError) as error:
            self.json({'error': f'资源不存在：{error}'}, 404)
        except (ValueError, ViewerDataError) as error:
            self.json({'error': str(error)}, 400)
        except OSError as error:
            if not isinstance(error, (BrokenPipeError, ConnectionResetError)):
                self.json({'error': f'写入失败：{error}'}, 500)

    def _api_post(self, route: str) -> None:
        app = self.app
        body = self._body()
        if route == '/api/workbench/organize/preview':
            task = body.get('task')
            if not isinstance(task, str):
                raise ValueError('字段 task 必须是任务名')
            self.json(app.previews.start(
                task, arm=_optional_text(body.get('arm'), 'arm', limit=8),
                instruction=_optional_text(body.get('instruction'), 'instruction', limit=MAX_INSTRUCTION_CHARS)), 202)
        elif (match := TAKE_ROUTE.fullmatch(route)) and match.group(4) == 'exclusion':
            self.json(app.set_exclusion(*match.groups()[:3], body))
        elif match := re.fullmatch(r'/api/workbench/tasks/([^/]+)/exclusions', route):
            self.json(app.set_exclusions_batch(match.group(1), body))
        elif route == '/api/workbench/jobs':
            self.json({'jobs': app.enqueue(body)}, 201)
        elif match := re.fullmatch(r'/api/workbench/jobs/(\d+)/cancel', route):
            self.json({'job': app.jobs.cancel(int(match.group(1)))})
        elif match := re.fullmatch(r'/api/workbench/jobs/(\d+)/retry', route):
            self.json({'jobs': app.jobs.retry(int(match.group(1)))}, 201)
        else:
            self.json({'error': '接口不存在'}, 404)
