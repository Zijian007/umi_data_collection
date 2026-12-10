"""Generate browser preview assets with ffmpeg, cached by source content across restarts.

缓存文件名取自原片的路径、大小和修改时间（media_key），与每次启动都会重建的数据库 id 无关：
同一原片重启后直接复用，原片变化则自然换一个文件名。扫描后用 prune_media 删除不属于
当前 inbox 的缓存，换卡后不会留下上一张卡的预览。
"""

from __future__ import annotations

import hashlib
import queue
import subprocess
import threading
from collections.abc import Callable, Iterable
from pathlib import Path


THUMBNAIL_WIDTH = 640
QUICK_PREVIEW = ("fps=8,scale=480:-2", "36")  # 滤镜, CRF：只用于人工判断内容
FALLBACK_PREVIEW = ("fps=8,scale=640:-2", "35")  # 原片无法直接封装为 MP4 时的低清代理

_locks: dict[Path, threading.Lock] = {}
_locks_guard = threading.Lock()


class PreviewError(RuntimeError):
    pass


def media_key(recording: dict) -> str:
    identity = f"{recording['source_path']}|{recording['size_bytes']}|{recording['modified_at']!r}"
    return hashlib.sha1(identity.encode("utf-8")).hexdigest()[:20]


def _lock(target: Path) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(target, threading.Lock())


def _run(command: list[str], *, low_priority: bool = False) -> None:
    if low_priority:
        command = ["nice", "-n", "10", *command]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
    except FileNotFoundError as error:
        raise PreviewError("未找到 ffmpeg；请安装 ffmpeg 后重试") from error
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or "ffmpeg 处理失败").strip().splitlines()[-1]
        raise PreviewError(detail) from error


def _build(target: Path, recording: dict, make, *, low_priority: bool) -> Path:
    """同一目标只生成一次：并发请求（例如后台预生成与用户点击）等待同一份结果。"""
    source = Path(recording["source_path"])
    if not source.is_file():
        raise PreviewError(f"原片不存在：{source}")
    with _lock(target):
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.partial{target.suffix}")
            try:
                make(source, temporary, low_priority)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    return target


def ensure_thumbnail(recording: dict, workspace: Path, *, low_priority: bool = False) -> Path:
    def make(source: Path, output: Path, low: bool) -> None:
        _run(["ffmpeg", "-y", "-i", str(source), "-frames:v", "1", "-vf", f"scale={THUMBNAIL_WIDTH}:-2",
              "-q:v", "4", str(output)], low_priority=low)
    return _build(workspace / "thumbnails" / f"{media_key(recording)}.jpg", recording, make, low_priority=low_priority)


def ensure_quick_preview(recording: dict, workspace: Path, settings: dict | None = None, *,
                         low_priority: bool = False) -> Path:
    """只转码开头一段的低清短片，供点开视频时立即播放。"""
    duration = float((settings or {}).get("quick_duration_seconds", 12))
    video_filter, crf = QUICK_PREVIEW

    def make(source: Path, output: Path, low: bool) -> None:
        _run(["ffmpeg", "-y", "-i", str(source), "-t", f"{duration:g}", "-map", "0:v:0", "-an",
              "-vf", video_filter, "-c:v", "libx264", "-crf", crf, "-preset", "ultrafast",
              "-pix_fmt", "yuv420p", "-threads", "0", "-movflags", "+faststart", str(output)], low_priority=low)
    target = workspace / "previews" / f"{media_key(recording)}.quick-{duration:g}.mp4"
    return _build(target, recording, make, low_priority=low_priority)


def ensure_preview(recording: dict, workspace: Path) -> Path:
    """完整视频：优先不解码直接封装为 MP4，失败时再转低清代理。"""
    def make(source: Path, output: Path, low: bool) -> None:
        try:
            _run(["ffmpeg", "-y", "-i", str(source), "-map", "0:v:0", "-an", "-c:v", "copy",
                  "-movflags", "+faststart", str(output)], low_priority=low)
        except PreviewError:
            video_filter, crf = FALLBACK_PREVIEW
            _run(["ffmpeg", "-y", "-i", str(source), "-map", "0:v:0", "-an", "-vf", video_filter,
                  "-c:v", "libx264", "-crf", crf, "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                  "-threads", "0", "-movflags", "+faststart", str(output)], low_priority=low)
    return _build(workspace / "previews" / f"{media_key(recording)}.mp4", recording, make, low_priority=False)


def prune_media(workspace: Path, recordings: Iterable[dict] | None) -> int:
    """删除不属于给定原片的缓存文件，返回删除数量。

    recordings 为 None 时只清理上次中断留下的临时文件（启动时调用，此时还没有生成任务）。
    运行中只按原片判断，不碰仍属于当前 inbox 的临时文件，避免打断正在生成的预览。
    """
    keep = None if recordings is None else {media_key(recording) for recording in recordings}
    removed = 0
    for folder in (workspace / "thumbnails", workspace / "previews"):
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            partial = path.name.startswith(".")
            stale = partial if keep is None else path.name.lstrip(".").split(".", 1)[0] not in keep
            if path.is_file() and stale:
                path.unlink(missing_ok=True)
                removed += 1
    return removed


class Prewarmer:
    """扫描后在后台按顺序生成缩略图、再生成快速预览，让点开视频时无需等待。

    以较低优先级运行，与用户点击共用同一把文件锁：点到正在生成的视频时等待同一份结果。
    每次 restart 都会作废尚未开始的旧任务；paused() 为真时（例如正在提交、需要独占读卡）跳过。
    """

    def __init__(self, workspace: Path, settings: dict, *, workers: int = 4,
                 paused: Callable[[], bool] = lambda: False, log: Callable[[str], None] = print) -> None:
        self.workspace = workspace
        self.settings = settings
        self.paused = paused
        self.log = log
        self._queue: queue.Queue[tuple[int, str, dict]] = queue.Queue()
        self._generation = 0
        for index in range(workers):
            threading.Thread(target=self._work, name=f"prewarm-{index}", daemon=True).start()

    def restart(self, recordings: list[dict]) -> None:
        self._generation += 1
        generation = self._generation
        for kind in ("thumbnail", "quick"):
            for recording in recordings:
                self._queue.put((generation, kind, recording))

    def wait(self) -> None:
        """阻塞到已排队的任务全部处理完。"""
        self._queue.join()

    def _work(self) -> None:
        while True:
            generation, kind, recording = self._queue.get()
            try:
                if generation != self._generation or self.paused():
                    continue
                if kind == "thumbnail":
                    ensure_thumbnail(recording, self.workspace, low_priority=True)
                else:
                    ensure_quick_preview(recording, self.workspace, self.settings, low_priority=True)
            except Exception as error:  # noqa: BLE001 - 预生成失败不影响页面，点开时会再次生成并显示错误
                self.log(f"预生成{'缩略图' if kind == 'thumbnail' else '快速预览'}失败：{recording['source_name']}：{error}")
            finally:
                self._queue.task_done()
