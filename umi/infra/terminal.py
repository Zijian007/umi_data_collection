"""标定和轨迹工具共用的终端格式；业务文案由各阶段和报告模块负责。"""

from __future__ import annotations

import os
import sys
import threading
import time
from argparse import ArgumentParser
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from umi.infra.paths import PROJECT_ROOT

_print_lock = threading.Lock()
_STATE_COLORS = {
    '完成': '32', '预检': '32', '成功': '32', '总结': '32',
    '开始': '36', '复用': '36', '计划': '36', '总进度': '36',
    '资源': '36', '登记': '36', '预览': '36', '同步': '36',
    '同步中': '36', '输入就绪': '36', '进行中': '36',
    '提醒': '33', '回退': '33', '中断': '33', '日志': '33', '诊断': '33',
    '失败': '31;1', '错误': '31;1',
}
_QUIET_PASSTHROUGH_STATES = frozenset({'回退', '失败', '中断', '错误', '诊断'})


def use_color(stream=None) -> bool:
    """Return whether ANSI styling should be emitted to ``stream``."""
    target = sys.stderr if stream is None else stream
    if not bool(getattr(target, 'isatty', lambda: False)()):
        return False
    if os.environ.get('NO_COLOR') not in (None, ''):
        return False
    return os.environ.get('TERM') != 'dumb'


def style(text: str, code: str, *, enabled: bool) -> str:
    """Wrap ``text`` in an ANSI SGR sequence only when styling is enabled."""
    return f'\033[{code}m{text}\033[0m' if enabled else text


_BADGE_COLORS = {
    'OK': '32',
    'PASS': '32',
    'WARN': '33',
    'FAIL': '31;1',
    'UNAVAILABLE': '31;1',
}


def badge(status: str, *, width: int = 4, color: bool | None = None) -> str:
    """Format a status badge like ``[PASS]`` or ``[WARN]`` with optional TTY color."""
    enabled = use_color(sys.stderr) if color is None else color
    label = f'[{status:<{width}}]'
    code = _BADGE_COLORS.get(status)
    return style(label, code, enabled=enabled) if code else label


def display_path(path: Path | str, *, follow_symlinks: bool = True) -> str:
    """Shorten paths under the repository root while preserving external paths."""
    raw = str(path)
    try:
        resolved = Path(raw).resolve() if follow_symlinks else Path(os.path.abspath(raw))
        if resolved.is_relative_to(PROJECT_ROOT):
            return str(resolved.relative_to(PROJECT_ROOT))
    except OSError:
        pass
    return raw


def format_duration(seconds: float) -> str:
    """Format elapsed seconds compactly as ``Xs`` or ``Xm YYs``."""
    if seconds < 60.0:
        return f'{seconds:.1f}s'
    total = int(round(seconds))
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f'{minutes}m {secs:02d}s'
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h {minutes}m {secs:02d}s'


class Console:
    def __init__(self, tool: str, *, line_sink: Callable[[str], None] | None = None,
                 event_sink: Callable[[dict], None] | None = None, recording: str | None = None,
                 quiet: bool = False, passthrough_states: frozenset[str] = _QUIET_PASSTHROUGH_STATES):
        self.tool = tool
        self._line_sink = line_sink
        self._event_sink = event_sink
        self._recording = recording
        self._quiet = quiet
        self._passthrough_states = passthrough_states
        self._last_visible = time.monotonic()

    def child(self, *, line_sink: Callable[[str], None] | None = None,
              event_sink: Callable[[dict], None] | None = None, recording: str | None = None,
              quiet: bool | None = None) -> 'Console':
        """Create a console with additional per-run sinks.

        Terminal output remains owned by the parent console.  Sinks are best-effort
        and are used for durable run diagnostics; a broken diagnostic sink must not
        change the numerical pipeline result.
        """
        parent_line = self._line_sink
        parent_event = self._event_sink

        def write_line(line: str) -> None:
            if parent_line:
                parent_line(line)
            if line_sink:
                line_sink(line)

        def write_event(event: dict) -> None:
            if parent_event:
                parent_event(event)
            if event_sink:
                event_sink(event)

        return Console(self.tool, line_sink=write_line if (parent_line or line_sink) else None,
                       event_sink=write_event if (parent_event or event_sink) else None,
                       recording=recording or self._recording, quiet=self._quiet if quiet is None else quiet,
                       passthrough_states=self._passthrough_states)

    def write(self, message: str, *, recording: str | None = None,
              step: tuple[int, int] | None = None, attempt: int | None = None,
              state: str | None = None, visible: bool = True, force_visible: bool = False) -> None:
        labels = [self.tool]
        recording = self._recording or recording
        if recording:
            labels.append(recording)
        if step is not None:
            labels.append(f"{step[0]}/{step[1]}")
        if attempt is not None:
            labels.append(f"第 {attempt} 次")
        if state:
            labels.append(state)
        timestamp = time.strftime("%H:%M:%S ")
        line = timestamp + "".join(f"[{label}]" for label in labels) + " " + message
        emit_terminal = force_visible or (visible and (not self._quiet or state in self._passthrough_states))
        if emit_terminal:
            rendered = line
            if use_color(sys.stderr):
                parts = [style(timestamp.rstrip(), '2', enabled=True) + ' ', style(f'[{self.tool}]', '2', enabled=True)]
                if recording:
                    parts.append(style(f'[{recording}]', '36', enabled=True))
                if step is not None:
                    parts.append(style(f'[{step[0]}/{step[1]}]', '2', enabled=True))
                if attempt is not None:
                    parts.append(style(f'[第 {attempt} 次]', '2', enabled=True))
                if state:
                    parts.append(style(f'[{state}]', _STATE_COLORS.get(state, '36'), enabled=True))
                rendered = ''.join(parts) + ' ' + message
            with _print_lock:
                print(rendered, file=sys.stderr, flush=True)
                self._last_visible = time.monotonic()
        if self._line_sink:
            try:
                self._line_sink(line)
            except Exception:
                pass
        if self._event_sink:
            try:
                self._event_sink(dict(kind='console', message=message, labels=labels,
                                      terminal=line))
            except Exception:
                pass

    def section(self, title: str) -> None:
        """Print a visual section header to stderr without altering log sinks."""
        header = style(f'── {title} ──', '1;36', enabled=use_color(sys.stderr))
        with _print_lock:
            print(f'\n{header}', file=sys.stderr, flush=True)
            self._last_visible = time.monotonic()

    def block(self, lines: list[str]) -> None:
        """Print clean indented card lines to stderr without repetitive timestamp prefixes."""
        if not lines:
            return
        if not self._quiet:
            with _print_lock:
                for line in lines:
                    print(line, file=sys.stderr, flush=True)
                self._last_visible = time.monotonic()
        if self._line_sink:
            for line in lines:
                try:
                    self._line_sink(line)
                except Exception:
                    pass

    @contextmanager
    def heartbeat(self, message: str, *, step: tuple[int, int] | None = None, interval_s: float = 15):
        """Periodically report elapsed time for an opaque stage."""
        done = threading.Event()
        started = time.monotonic()
        effective_interval = max(interval_s, 30.0) if self._quiet else interval_s

        def monitor() -> None:
            while not done.wait(effective_interval):
                now = time.monotonic()
                if now - self._last_visible >= effective_interval:
                    self.write(f'{message} · 已用 {now - started:.0f}s', step=step, state='进行中',
                               force_visible=self._quiet)

        worker = threading.Thread(target=monitor, daemon=True)
        worker.start()
        try:
            yield
        finally:
            done.set()
            worker.join()


def grouped_help(commands: dict[str, ArgumentParser], daily: tuple[str, ...]) -> str:
    width = max(map(len, commands))
    maintenance = [name for name in commands if name not in daily]
    groups = []
    for title, names in (('日常操作', daily), ('维护与诊断', maintenance)):
        lines = [title]
        for name in names:
            summary = commands[name].description.splitlines()[0]
            lines.append(f'  {name:<{width}}  {summary}')
        groups.append('\n'.join(lines))
    return '\n\n'.join(groups)
