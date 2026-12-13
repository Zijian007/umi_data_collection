"""Small local HTTP application for review and commit."""

from __future__ import annotations

import json
import threading
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from insv_organizer.configuration.kit import (
    KitCatalog,
    KitDefinition,
    as_kit_catalog,
    load_kits,
)
from insv_organizer.configuration.names import validate_batch_id
from insv_organizer.recordings.preview import (
    Prewarmer,
    ensure_preview,
    ensure_quick_preview,
    ensure_thumbnail,
    prune_media,
)
from insv_organizer.recordings.store import RecordingStore
from insv_organizer.workflow.auto import (
    group_recordings_by_kit,
    inbox_recordings,
    new_batch_id,
    stage_recordings,
)
from insv_organizer.workflow.commit import build_plan, commit
from insv_organizer.workflow.inbox import scan_inbox
from insv_organizer.workflow.timeline import build_timeline, organize

STATIC_DIR = Path(__file__).with_name("static")
INDEX_HTML = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
FIELD_LABELS = {"role": "用途", "mapping_epoch": "建图轮次", "take_id": "任务编号",
                "arm": "侧别", "review_note": "备注"}
UNDO_DEPTH = 50
THUMBNAIL_SLOTS = 8  # 缩略图只解一帧，可以多路并发
VIDEO_SLOTS = 2  # 视频转码自身是多线程的，少量并发即可占满 CPU
PREWARM_WORKERS = 4


class OrganizerHandler(BaseHTTPRequestHandler):
    server_version = "INSVOrganizer/0.1"

    @property
    def application(self) -> OrganizerApplication:
        return self.server.application  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        self.application.log(format % args)

    def send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        application = self.application
        try:
            if path == "/":
                self.send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/static/index.css":
                self.send_file(STATIC_DIR / "index.css", "text/css; charset=utf-8", cache_control="no-cache")
            elif path == "/static/index.js":
                self.send_file(STATIC_DIR / "index.js", "application/javascript; charset=utf-8", cache_control="no-cache")
            elif path == "/api/config":
                self.send_json(application.public_config())
            elif path == "/api/timeline":
                self.send_json(application.timeline())
            elif path == "/api/plan":
                self.send_json(application.timeline()["plan"])
            elif path == "/api/job":
                self.send_json({"job": application.jobs.snapshot()})
            elif path.startswith("/media/thumbnail/"):
                self.send_asset(path.rsplit("/", 1)[-1], "thumbnail")
            elif path.startswith("/media/quick/"):
                self.send_asset(path.rsplit("/", 1)[-1], "quick")
            elif path.startswith("/media/preview/"):
                self.send_asset(path.rsplit("/", 1)[-1], "preview")
            else:
                self.send_json({"error": "资源不存在"}, HTTPStatus.NOT_FOUND)
        except Exception as error:
            self.send_json({"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        application = self.application
        try:
            if path == "/api/scan":
                self.send_json({"job": application.start_scan()}, HTTPStatus.ACCEPTED)
            elif path == "/api/commit":
                scope = application.batch_key(self.read_json())
                self.send_json({"job": application.start_commit(scope)}, HTTPStatus.ACCEPTED)
            elif path == "/api/stage":
                self.send_json(application.stage(self.read_json()))
            elif path == "/api/undo":
                self.send_json({"undone": application.undo()})
            elif path == "/api/batches/reorganize":
                batch = application.batch_key(self.read_json())
                application.mutate(f"重新编排 {batch[0]} / {batch[1]}",
                                   lambda: organize(application.store, application.config, reset_batch=batch))
                self.send_json({"ok": True})
            elif path == "/api/batches/renumber":
                self.send_json(application.renumber(application.batch_key(self.read_json())))
            else:
                self.send_json({"error": "资源不存在"}, HTTPStatus.NOT_FOUND)
        except Exception as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def do_PATCH(self) -> None:
        path = urlparse(self.path).path
        application = self.application
        try:
            payload = self.read_json()
            if path == "/api/recordings/bulk":
                # items 允许每段视频带各自的改动，整体仍是一次可撤销操作。
                items = [(int(item["id"]), item["updates"]) for item in payload.get("items", [])] or [
                    (int(value), payload.get("updates", {})) for value in payload.get("ids", [])]
                label = str(payload.get("label") or f"批量修改 {len(items)} 段视频")
            elif path.startswith("/api/recordings/"):
                items = [(int(path.rsplit("/", 1)[-1]), payload)]
                label = "修改 " + "、".join(FIELD_LABELS.get(key, key) for key in payload)
            else:
                self.send_json({"error": "资源不存在"}, HTTPStatus.NOT_FOUND)
                return
            if not items:
                raise ValueError("没有选择视频")
            for _, updates in items:
                application.validate_update(updates)
            application.mutate(label, lambda: application.edit_recordings(items))
            self.send_json({"ok": True})
        except (TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return payload

    def send_bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_asset(self, raw_id: str, kind: str) -> None:
        application = self.application
        if not application.preview_enabled:
            self.send_json({"error": "网页预览已关闭"}, HTTPStatus.NOT_FOUND)
            return
        recording = application.store.get_recording(int(raw_id))
        if not recording:
            self.send_json({"error": "视频不存在"}, HTTPStatus.NOT_FOUND)
            return
        if kind == "thumbnail":
            with application.thumbnail_slots:
                path = ensure_thumbnail(recording, application.workspace)
        else:
            with application.video_slots:
                path = (ensure_quick_preview(recording, application.workspace, application.config["web"]["preview"])
                        if kind == "quick" else ensure_preview(recording, application.workspace))
        # 页面地址带 ?v=<media_key>：同一地址内容永不改变，浏览器可以长期缓存。
        self.send_file(path, "image/jpeg" if kind == "thumbnail" else "video/mp4",
                       cache_control="private, max-age=604800, immutable")

    def send_file(self, path: Path, content_type: str, *, cache_control: str = "public, max-age=3600") -> None:
        file_size = path.stat().st_size
        range_header = self.headers.get("Range")
        start, end = 0, file_size - 1
        status = HTTPStatus.OK
        if range_header and range_header.startswith("bytes="):
            requested = range_header.removeprefix("bytes=").split(",", 1)[0]
            begin, _, finish = requested.partition("-")
            if begin.isdigit():
                start = int(begin)
                end = int(finish) if finish.isdigit() else end
            elif finish.isdigit():
                length = int(finish)
                start = max(0, file_size - length)
            if start >= file_size or start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.end_headers()
                return
            end = min(end, file_size - 1)
            status = HTTPStatus.PARTIAL_CONTENT
        content_length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(content_length))
        self.send_header("Accept-Ranges", "bytes")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = content_length
            while remaining > 0 and (chunk := stream.read(min(1024 * 1024, remaining))):
                self.wfile.write(chunk)
                remaining -= len(chunk)


class JobRunner:
    """扫描、提交这类长操作在后台线程运行；同一时间只允许一个，前端轮询进度。"""

    def __init__(self, log) -> None:
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = None
        self._log = log

    def start(self, kind: str, work) -> dict[str, Any]:
        with self._lock:
            if self._job is not None and self._job["state"] == "running":
                raise ValueError(f"已有{self._job['label']}正在运行，请等待完成")
            self._job = {"id": uuid.uuid4().hex, "kind": kind, "label": {"scan": "扫描", "commit": "提交"}[kind],
                         "state": "running", "done": 0, "total": 0, "message": "准备中", "result": None, "error": None}
            job_id = self._job["id"]
        threading.Thread(target=self._run, args=(job_id, work), daemon=True).start()
        return self.snapshot()

    def _update(self, job_id: str, **values: Any) -> None:
        with self._lock:
            if self._job is not None and self._job["id"] == job_id:
                self._job.update(values)

    def _run(self, job_id: str, work) -> None:
        def progress(done: int, total: int, message: str) -> None:
            self._update(job_id, done=done, total=total, message=message)
            self._log(f"[{done}/{total}] {message}")
        try:
            self._update(job_id, state="done", result=work(progress))
        except Exception as error:  # 后台线程的任何失败都要回报给页面
            self._log(f"任务失败：{error}")
            self._update(job_id, state="failed", error=str(error))

    def snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._job) if self._job is not None else None

    def running(self, kind: str | None = None) -> bool:
        with self._lock:
            return self._job is not None and self._job["state"] == "running" and (kind is None or self._job["kind"] == kind)


class OrganizerApplication:
    def __init__(self, config: dict[str, Any], workspace: Path, store: RecordingStore,
                 kit: KitDefinition | KitCatalog | None,
                 *, archived_count: int = 0, duplicate_count: int = 0,
                 skipped_other_kit: dict[str, int] | None = None,
                 invalid_format: list[dict[str, Any]] | None = None) -> None:
        self.config = config
        self.workspace = workspace
        self.store = store
        self.kit = as_kit_catalog(kit)
        self.archived_count = archived_count
        self.duplicate_count = duplicate_count
        self.skipped_other_kit = dict(skipped_other_kit or {})
        self.invalid_format = list(invalid_format or ())
        self.jobs = JobRunner(self.log)
        self._undo: list[tuple[str, dict[int, dict[str, Any]]]] = []
        self._mutation_lock = threading.Lock()
        self.thumbnail_slots = threading.Semaphore(THUMBNAIL_SLOTS)
        self.video_slots = threading.Semaphore(VIDEO_SLOTS)
        preview = config["web"]["preview"]
        self.preview_enabled = preview["enabled"]
        self.prewarmer = (Prewarmer(workspace, preview, workers=PREWARM_WORKERS,
                                   paused=lambda: self.jobs.running("commit"), log=self.log)
                          if self.preview_enabled else None)

    def public_config(self) -> dict[str, Any]:
        return {
            "preview": self.config["web"]["preview"],
            "task": self.config["task"],
            "kit": {
                "enabled": self.kit is not None,
                "path": str(self.kit.source) if self.kit else None,
                "paths": [str(item.source) for item in self.kit.kits] if self.kit else [],
                "serial_to_arm": self.kit.serial_to_arm if self.kit else {},
            },
        }

    def batch_key(self, payload: dict[str, Any]) -> tuple[str, str]:
        task_id = self.config["task"]["id"]
        batch = payload.get("batch_id")
        if not isinstance(batch, str):
            raise ValueError("请选择待提交批次")
        validate_batch_id(batch)
        if not any(row["task_id"] == task_id and row["batch_id"] == batch and row["status"] in {"reviewed", "missing"}
                   for row in self.store.list_recordings("all")):
            raise ValueError("该批次没有待提交的录像")
        return task_id, batch

    def timeline(self) -> dict[str, Any]:
        with self._mutation_lock:
            plan = build_plan(self.store, self.config)
            return {
                **build_timeline(self.store, plan),
                "plan": plan,
                "archived_count": self.archived_count,
                "duplicate_count": self.duplicate_count,
                "skipped_other_kit": dict(self.skipped_other_kit),
                "invalid_format": list(self.invalid_format),
                "undo": self.undo_label(),
                "job": self.jobs.snapshot(),
            }

    def start_commit(self, scope: tuple[str, str]) -> dict[str, Any]:
        with self._mutation_lock:
            plan = build_plan(self.store, self.config, scope=scope)
            if not plan["ready"]:
                raise ValueError(plan["errors"][0]["errors"][0] if plan["errors"] else "没有可提交的录像")
            return self.jobs.start("commit", lambda progress: commit(self.store, self.config, progress=progress, scope=scope))

    def start_scan(self) -> dict[str, Any]:
        with self._mutation_lock:
            return self.jobs.start("scan", lambda progress: self.after_scan(scan_inbox(
                self.store, self.config, self.kit, progress=progress)))

    def _draft_key(self, records: list[dict[str, Any]]) -> tuple[str, str]:
        task_id = self.config["task"]["id"]
        for row in self.store.list_recordings("all"):
            if row["task_id"] == task_id and row["batch_id"] and row["status"] in {"reviewed", "missing"}:
                return task_id, row["batch_id"]
        return task_id, new_batch_id(self.config, self.store, records)

    def stage(self, payload: dict[str, Any]) -> dict[str, Any]:
        if payload:
            raise ValueError("请直接编排收件箱，任务和批次由配置及录像日期确定")
        first_key: tuple[str, str] | None = None

        def change() -> None:
            nonlocal first_key
            records = inbox_recordings(self.store)
            if not records:
                raise ValueError("没有待编排的视频")
            groups = group_recordings_by_kit(records, self.kit) if self.kit is not None else [(None, records)]
            if len(groups) == 1:
                first_key = self._draft_key(records)
                stage_recordings(self.store, records, *first_key)
                return
            task_id = self.config["task"]["id"]
            allocated: set[str] = set()
            for _, group_records in groups:
                batch_id = new_batch_id(self.config, self.store, group_records, extra_reserved=allocated)
                allocated.add(batch_id)
                key = (task_id, batch_id)
                if first_key is None:
                    first_key = key
                stage_recordings(self.store, group_records, *key)

        self.mutate("编排收件箱", change)
        assert first_key is not None
        return {"task_id": first_key[0], "batch_id": first_key[1]}

    def renumber(self, scope: tuple[str, str]) -> dict[str, str]:
        batch = ""

        def change() -> None:
            nonlocal batch
            records = [row for row in self.store.list_recordings("all")
                       if (row["task_id"], row["batch_id"]) == scope and row["status"] in {"reviewed", "missing"}]
            batch = new_batch_id(self.config, self.store, records)
            self.store.update_recordings([row["id"] for row in records], {"batch_id": batch})

        self.mutate("重新生成批次编号", change)
        return {"task_id": scope[0], "batch_id": batch}

    def edit_recordings(self, items) -> None:
        rows = []
        for recording_id, updates in items:
            self.validate_update(updates)
            row = self.store.get_recording(recording_id)
            if row is None or row["status"] == "committed":
                raise ValueError("只能修改待提交的视频")
            if "arm" in updates and self.kit is not None and row.get("camera_serial"):
                serial = row["camera_serial"]
                resolved = self.kit.resolve_serial(serial)
                if resolved is None:
                    kit_label = (f"{self.kit.kits[0].name}/kit.yaml" if len(self.kit.kits) == 1
                                 else f"候选 kit（{'、'.join(self.kit.names)}）")
                    raise ValueError(
                        f"相机序列号 {serial} 未在当前 {kit_label} 中配置，不能手动指定侧别"
                    )
                matched_kit, expected_arm = resolved
                if updates["arm"] != expected_arm:
                    raise ValueError(
                        f"相机序列号 {serial} 在当前 {matched_kit.name}/kit.yaml 中绑定为 {expected_arm}，"
                        f"不能改为 {updates['arm'] or '未选择'}"
                    )
            rows.append((row, updates))
        joining = [row for row, updates in rows if updates.get("role") in {"work", "mapping"} and not row["batch_id"]]
        key = self._draft_key(joining) if joining else None
        for row, updates in rows:
            updates = dict(updates)
            if updates.get("role") in {"", "ignore"}:
                updates.update(task_id=None, batch_id=None, mapping_epoch=None, take_id=None)
            elif key and not row["batch_id"] and updates.get("role") in {"work", "mapping"}:
                updates.update(task_id=key[0], batch_id=key[1])
            self.store.update_recording(row["id"], updates)

    def validate_update(self, updates: dict[str, Any]) -> None:
        if not isinstance(updates, dict) or not updates:
            raise ValueError("没有要修改的字段")
        unknown = set(updates) - set(FIELD_LABELS)
        if unknown:
            raise ValueError(f"不能修改这些字段：{sorted(unknown)}")

    def mutate(self, label: str, change) -> None:
        """一次可撤销的标注改动：先快照，再改动，最后自动补齐批次结构。"""
        with self._mutation_lock:
            if self.jobs.running():
                raise ValueError("后台任务进行中，暂不能修改标注")
            snapshot = self.store.label_snapshot()
            try:
                change()
                organize(self.store, self.config)
            except Exception:
                self.store.restore_labels(snapshot)
                raise
            self._undo = [*self._undo[-(UNDO_DEPTH - 1):], (label, snapshot)]

    def undo(self) -> str:
        with self._mutation_lock:
            if self.jobs.running():
                raise ValueError("后台任务进行中，暂不能撤销")
            if not self._undo:
                raise ValueError("没有可撤销的操作")
            label, snapshot = self._undo.pop()
            self.store.restore_labels(snapshot)
            return label

    def undo_label(self) -> str | None:
        return self._undo[-1][0] if self._undo else None

    def after_scan(self, result: dict[str, Any]) -> dict[str, Any]:
        """扫描会改写侧别和缺失状态；重新补齐结构。之前的撤销记录基于旧索引，一并清空。"""
        with self._mutation_lock:
            organize(self.store, self.config)
            self.archived_count = result["archived"]
            self.duplicate_count = len(result.get("duplicates") or ())
            self.skipped_other_kit = dict(result.get("skipped_other_kit") or {})
            self.invalid_format = list(result.get("invalid_format") or ())
            self._undo.clear()
        self.refresh_media()
        return result

    def refresh_media(self) -> None:
        """只保留当前 inbox 中原片的预览缓存，并在后台按页面顺序预生成。"""
        present = [record for record in self.store.list_recordings("all") if record.get("status") != "missing"]
        prune_media(self.workspace, present)
        if self.prewarmer is None:
            return
        present.sort(key=lambda record: (record.get("captured_at") is None, record.get("captured_at") or "",
                                         record["source_name"]))
        self.prewarmer.restart(present)

    def log(self, message: str) -> None:
        print(message, flush=True)
        logging = self.config["web"]["logging"]
        if logging["enabled"]:
            path = Path(logging["file_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(message + "\n")


def serve(config: dict[str, Any], workspace: Path, store: RecordingStore, *, scan_result: dict[str, Any]) -> None:
    paths = config.get("paths", {})
    raw_kits = paths.get("kit_yamls") or ([paths["kit_yaml"]] if paths.get("kit_yaml") else [])
    kits = load_kits(raw_kits) if raw_kits else None
    application = OrganizerApplication(
        config, workspace, store, kits,
        archived_count=scan_result["archived"],
        duplicate_count=len(scan_result.get("duplicates") or ()),
        skipped_other_kit=scan_result.get("skipped_other_kit") or {},
        invalid_format=scan_result.get("invalid_format") or [],
    )
    organize(store, config)  # 启动时补齐已有标注的批次结构
    application.refresh_media()
    web = config["web"]
    host = web["host"]
    port = web["port"]
    server = ThreadingHTTPServer((host, port), OrganizerHandler)
    server.application = application  # type: ignore[attr-defined]
    url = f"http://{host}:{port}"
    print(f"INSV Organizer 已启动：{url}", flush=True)
    if web["open_browser"]:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nINSV Organizer 已停止", flush=True)
    finally:
        server.server_close()
