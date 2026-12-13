"""Task state, run audit and the public log link."""

from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from umi.infra import provenance as artifact_identity
from umi.infra.files import publish_link, read_yaml, write_json
from umi.store import layout
from umi.store.task_results import TAKE_RESULT_VERSION
from umi.store.task_results import read_result
from umi.store.task_results import result_paths

if TYPE_CHECKING:
    from umi.solve.models import Take


def invalidate_task_state(root: Path, *, reason: str = '原片清单已变更，需重新求解') -> None:
    """原片清单变化后，显式记录失效状态并保留此前发布的运行引用。"""
    state_path = layout.metadata(root, 'state.json')
    state = layout.read_state(root)
    has_published_link = any(
        (root / link_name).exists() or (root / link_name).is_symlink()
        for link_name in ('results', 'local_results')
    )
    if not state and not has_published_link:
        return
    state['attempt'] = {'status': 'invalidated', 'reason': reason}
    write_json(state_path, state)


def record_attempt(episode: Take, status: str, target: Path | None, *, reason='') -> None:
    state_path = layout.metadata(episode.root, 'state.json')
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    manifest_sha256 = artifact_identity.file_hash(episode.path)
    batch_sha256 = artifact_identity.file_hash(episode.session.path)
    state['attempt'] = dict(status=status, run=layout.run_reference(episode.root, target) if target else None,
        manifest_sha256=manifest_sha256, batch_sha256=batch_sha256,
        take_configuration_sha256=layout.task_configuration_hash(episode.root))
    if reason and target is None:
        state['attempt']['reason'] = reason
    if status in ('ok', 'skipped', 'local_ok', 'local_skipped'):
        state['published_run'] = state['attempt']['run']
    write_json(state_path, state)


def record_unstarted_failure(episode: Take, reason: str) -> None:
    """Leave the details of an already recorded attempt intact."""
    with layout.locked(episode.root):
        status = layout.read_state(episode.root).get('attempt', {}).get('status')
        if status not in ('rejected_preflight', 'failed'):
            record_attempt(episode, 'failed', None, reason=reason)


def new_directory(task: Path) -> Path:
    directory = layout.metadata(task, 'runs') / uuid.uuid4().hex
    directory.mkdir(parents=True)
    return directory


def stage_result(directory: Path, arms: tuple[str, ...], report: str) -> Path:
    published = directory / 'published'
    data = published
    for arm in arms:
        destination = data / arm
        destination.mkdir(parents=True)
        for name in ('trajectory.csv', 'front.mp4'):
            (directory / arm / name).rename(destination / name)
        rear = directory / arm / 'rear.mp4'
        if rear.is_file():
            rear.rename(destination / rear.name)
    if len(arms) == 2:
        (directory / 'bimanual.csv').rename(data / 'bimanual.csv')
    (published / 'report.txt').write_text(report, encoding='utf-8')
    stage_evidence(directory, keep_preflight=True)
    return published


def stage_evidence(run: Path, *, keep_preflight: bool = False) -> Path:
    """Put run diagnostics beside the published data and audit."""
    evidence = run / 'evidence'
    evidence.mkdir(exist_ok=True)
    reserved = {'audit', 'evidence', 'published', 'work'}
    if keep_preflight:
        reserved.add('preflight_report.json')
    for entry in run.iterdir():
        if entry.name not in reserved:
            entry.rename(evidence / entry.name)
    return evidence


def commit_result(episode: Take, run: Path, *, local: bool) -> Path:
    output = episode.root / 'local_results' if local else episode.output
    publish_link(result_paths(run).published, output)
    record_attempt(episode, 'local_ok' if local else 'ok', run)
    return output


def record_reuse(episode: Take, status: str, run: Path) -> None:
    """Restore state from the already validated result pointer, including after an interrupted commit."""
    record_attempt(episode, status, run)
    restore_task_log_link(episode.root)


def read_task_state(root: Path, episode_path: Path, session_path: Path, expected_arms, recordings):
    state = layout.read_state(root)
    attempt = state.get('attempt', {})
    status = 'pending'
    if set(expected_arms) - set(recordings):
        status = 'incomplete'
    elif (attempt.get('manifest_sha256') == artifact_identity.file_hash(episode_path)
          and attempt.get('batch_sha256') == artifact_identity.file_hash(session_path)
          and attempt.get('take_configuration_sha256', artifact_identity.canonical_hash({})) == layout.task_configuration_hash(root)):
        status = attempt['status']

    publications = []
    for link in (root / 'results', root / 'local_results'):
        if not link.exists():
            continue
        paths = result_paths(link)
        if not paths.manifest.resolve().is_relative_to(layout.metadata(root, 'runs').resolve()) or not paths.manifest.is_file():
            continue
        try:
            if read_result(paths).get('schema_version') != TAKE_RESULT_VERSION:
                continue
        except (OSError, ValueError):
            continue
        publications.append(dict(path=str(link), run=layout.run_reference(root, paths.run)))
    # Reuse can select an older publication without updating the link timestamp.
    preferred = state.get('published_run', attempt.get('run'))
    published = next((p for p in publications if p['run'] == preferred), None)
    if published is None and publications:
        published = max(publications, key=lambda p: Path(p['path']).lstat().st_mtime_ns)
    successful = status in ('ok', 'skipped', 'local_ok', 'local_skipped')
    current = bool(successful and published and published['run'] == attempt.get('run'))
    if successful and not current:
        status = 'pending'
    return dict(status=status, attempt=attempt, published=published, current=current)


def task_status(episode: Take) -> dict:
    view = read_task_state(episode.root, episode.path, episode.session.path, episode.expected_arms, episode.recordings)
    return dict(scene=episode.scene.name, session=episode.session.name, name=episode.root.name,
                path=str(episode.path), kit=episode.session.kit['id'], arms=list(episode.expected_arms),
                **view, reason=view['attempt'].get('reason', ''),
                output=view['published']['path'] if view['current'] else None)


def _publish_task_log(task: Path, source: Path) -> Path:
    link = task / 'run.log'
    try:
        publish_link(source, link, target_is_directory=False)
    except (OSError, ValueError):
        return source
    return link


def restore_task_log_link(task: Path) -> None:
    """Expose an existing audit log when reusing results from an earlier version."""
    with suppress(OSError):
        if (task / 'run.log').exists():
            return
        latest = layout.last_run_log(task)
        if latest is not None:
            _publish_task_log(task, latest)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return str(value)
    return value


class RunAudit:
    """Append-only event log plus a final, human-readable run manifest."""

    schema_version = 1

    def __init__(self, task: Path, *, session: str, run_directory: Path,
                 input_identity: dict | None = None, command: str = 'umi-solve'):
        self.directory = layout.run_audit(run_directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._started_clock = time.monotonic()
        self._started_at = _now()
        self._command = command
        self._task = task.name
        self._session = session
        self._run_directory = run_directory
        self._input_hash = (artifact_identity.canonical_hash(input_identity)
                            if input_identity is not None else None)
        self._manifest_path = self.directory / 'run_manifest.json'
        self._events_path = self.directory / 'events.jsonl'
        self._log_path = self.directory / 'run.log'
        self.log_path = self._log_path
        self._write_manifest(dict(
            schema_version=self.schema_version,
            status='running',
            command=command,
            task=self._task,
            session=session,
            input_hash=self._input_hash,
            started_at=self._started_at,
        ))
        self.event('run_started')
        with suppress(OSError):
            self._log_path.touch()
            self.log_path = _publish_task_log(task, self._log_path)

    def write_line(self, line: str) -> None:
        try:
            with self._lock, self._log_path.open('a', encoding='utf-8') as stream:
                stream.write(line.rstrip('\n') + '\n')
        except OSError:
            pass

    def event(self, kind: str | dict, **fields: Any) -> None:
        event = dict(kind=kind if isinstance(kind, str) else 'event',
                     timestamp=_now(), elapsed_s=round(time.monotonic() - self._started_clock, 3))
        if isinstance(kind, dict):
            event.update(kind)
        event.update(_json_safe(fields))
        try:
            with self._lock, self._events_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        except (OSError, TypeError, ValueError):
            pass

    def update_input_identity(self, input_identity: dict) -> str:
        self._input_hash = artifact_identity.canonical_hash(input_identity)
        return self._input_hash

    def finish(self, status: str, *, output: Path | str | None = None,
               error: Exception | None = None) -> Path:
        """Finish the audit in the run directory created at startup."""
        self.event('run_finished', status=status)
        artifacts = []
        if self.directory.is_dir():
            for path in sorted(self.directory.rglob('*')):
                if not path.is_file() or path.name == 'run_manifest.json':
                    continue
                try:
                    artifacts.append(dict(path=str(path.relative_to(self.directory)),
                                         bytes=path.stat().st_size))
                except OSError:
                    continue
        document = dict(
            schema_version=self.schema_version,
            status=status,
            command=self._command,
            task=self._task,
            session=self._session,
            started_at=self._started_at,
            finished_at=_now(),
            duration_s=round(time.monotonic() - self._started_clock, 3),
            input_hash=self._input_hash,
            artifacts=artifacts,
        )
        if self._run_directory is not None:
            document['run_directory'] = str(self._run_directory)
        if output is not None:
            document['output'] = str(output)
        if error is not None:
            document['error'] = dict(type=type(error).__name__, message=str(error))
        self._write_manifest(document)
        return self.directory

    def _write_manifest(self, document: dict) -> None:
        try:
            write_json(self._manifest_path, _json_safe(document))
        except (OSError, TypeError, ValueError):
            pass


def record_failure(episode: Take, directory: Path, reason: str, *, identity: dict,
                   status='failed', error: BaseException | None = None) -> Path:
    """写入失败记录并保留该次运行的诊断。"""
    # Publication is committed by replacing the result link. An audit or state
    # write can still fail afterward, so keep any directory the link points to.
    if any(output.is_symlink() and result_paths(output).run == directory.resolve()
           for output in (episode.output, episode.root / 'local_results')):
        return directory
    write_json(directory / 'error.json', dict(status=status, reason=reason,
        traceback=''.join(traceback.format_exception(error)) if error else '', input_hash=artifact_identity.canonical_hash(identity),
        inputs=identity, batch=read_yaml(episode.session.path)))
    stage_evidence(directory)
    record_attempt(episode, status, directory)
    return directory

