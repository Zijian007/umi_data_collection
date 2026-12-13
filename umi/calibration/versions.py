"""Manage a single calibration_result directory with safe locking and checkpoint reuse."""

from contextlib import contextmanager
from collections.abc import Iterable
from pathlib import Path
import shutil
import tempfile

from umi.calibration import result_io
from umi.calibration.models import Decision, RunPaths, Step
from umi.calibration.pipeline import runtime
from umi.infra import provenance
from umi.infra.files import locked

LOCK_FILENAME = '.lock'
CALIB_OUTPUT_TOP_LEVEL = frozenset({
    'run',
    'calibration.json',
    'rear_calibration.json',
    'manifest.json',
    'report.txt',
    'verification_report.json',
    'verification.json',
    'base_tag_extrinsic.json',
    'base_tag_report.json',
    'factory',
    'factory_comparison.json',
})
CALIB_OUTPUT_MARKERS = ('run', 'manifest.json', 'calibration.json', 'verification_report.json')
_PROTECTED_MEDIA_SUFFIXES = frozenset({'.insv', '.bag', '.lrv'})


def validate_output_target(
    base: Path,
    *,
    raw_path: Path | None = None,
    protected_paths: Iterable[Path] = (),
    allowed_names: frozenset[str] = CALIB_OUTPUT_TOP_LEVEL,
    marker_paths: tuple[str, ...] = CALIB_OUTPUT_MARKERS,
    label: str = '标定结果目录',
) -> Path:
    """在加锁或清理前校验输出目录所有权，拒绝覆盖原片、输入父目录、软链接或未识别目录。"""
    unresolved = Path(raw_path if raw_path is not None else base).expanduser()
    if unresolved.is_symlink() or (unresolved.exists() and not unresolved.is_dir()):
        raise ValueError(f'{label}无效（不能为软链接或非目录文件）：{unresolved}')
    resolved = unresolved.resolve()
    for item in protected_paths:
        if item is None:
            continue
        protected = Path(item).expanduser().resolve()
        if resolved == protected or protected.is_relative_to(resolved):
            raise ValueError(f'{label} {resolved} 与输入原片或输入目录重合/包含关系（{protected}），拒绝清理或写入')
    if resolved.exists():
        entries = list(resolved.iterdir())
        if entries:
            names = {entry.name for entry in entries}
            has_marker = any((resolved / marker).exists() for marker in marker_paths)
            unknown = names - allowed_names
            if not has_marker or unknown:
                detail = '、'.join(sorted(unknown)) if unknown else '缺少本工具输出标记'
                raise ValueError(f'{label} {resolved} 包含未识别内容或非本工具产物（{detail}），拒绝清理覆盖；请指定专用输出目录')
            for candidate in resolved.rglob('*'):
                if candidate.is_file() and candidate.suffix.lower() in _PROTECTED_MEDIA_SUFFIXES:
                    raise ValueError(f'{label} {resolved} 内包含原始录像文件 {candidate.name}，拒绝清理覆盖')
    return resolved


def _matching_record(directory: Path, identity: dict) -> dict:
    if directory.is_symlink() or not directory.is_dir():
        return {}
    try:
        doc = result_io.read(directory)
        if not doc:
            return {}
        subject = doc['subject']
        computation = doc['computation']
        saved = dict(operation=doc['operation'], inputs=doc['inputs'], computation=computation,
                     subject={key: subject.get(key) for key in identity['subject']})
        if provenance.canonical_hash(saved) != provenance.canonical_hash(identity):
            return {}
        if doc['execution']['status'] == 'complete':
            Decision(doc['evaluation']['decision'])
        if is_finished(doc):
            result_io.validate_evidence(directory, doc, complete=True)
            if provenance.canonical_hash(doc['evaluation']['configuration']) != provenance.canonical_hash(
                    identity['computation']['configuration']):
                return {}
            decision = Decision(doc['evaluation']['decision'])
            if not (directory / 'report.txt').is_file():
                return {}
            if subject['lens'] == 'rear' and decision.installable and not (directory / 'rear_calibration.json').is_file():
                return {}
            artifact_sets = [step['artifacts'] for step in doc['execution']['steps'].values()]
            if Step.FACTORY in doc['measurements']:
                artifact_sets.append(result_io.measurement(doc, Step.FACTORY).get('artifacts', {}))
            for artifacts in artifact_sets:
                for relative, digest in artifacts.items():
                    if provenance.file_hash(result_io.local_path(directory, relative)) != digest:
                        return {}
        return doc
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _clear_directory(directory: Path) -> None:
    run_dir = directory / 'run'
    for child in list(directory.iterdir()):
        if child == run_dir and child.is_dir() and not child.is_symlink():
            for run_child in list(run_dir.iterdir()):
                if run_child.name == LOCK_FILENAME:
                    continue
                if run_child.is_dir() and not run_child.is_symlink():
                    shutil.rmtree(run_child)
                else:
                    run_child.unlink()
        elif child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


@contextmanager
def lock_output(output: Path):
    """Acquire the per-result lock inside ``output/run/.lock`` without littering parent or top-level result dirs."""
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f'找不到标定结果目录：{output}')
    with locked(output / 'run', name=LOCK_FILENAME):
        yield


def output_plan(base: Path, identity: dict, *, recompute: bool) -> dict:
    if base.is_dir() and not base.is_symlink() and not recompute:
        previous = _matching_record(base, identity)
        if previous:
            return dict(output=str(base), action=_action(previous))
    return dict(output=str(base), action='new')


def _action(previous: dict) -> str:
    return 'reuse' if is_finished(previous) else 'resume'


def is_finished(doc: dict) -> bool:
    evaluation = doc.get('evaluation')
    return (doc.get('execution', {}).get('status') == 'complete' and isinstance(evaluation, dict)
            and evaluation.get('decision') in (Decision.ACCEPTED, Decision.WARNINGS, Decision.REJECTED))


def _move_dir_entries(src: Path, dst: Path, *, skip_lock: bool) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for child in list(src.iterdir()):
        if skip_lock and child.name == 'run' and child.is_dir() and not child.is_symlink():
            dst_run = dst / 'run'
            dst_run.mkdir(parents=True, exist_ok=True)
            for run_child in list(child.iterdir()):
                if run_child.name == LOCK_FILENAME:
                    continue
                shutil.move(str(run_child), str(dst_run / run_child.name))
            continue
        shutil.move(str(child), str(dst / child.name))


@contextmanager
def open_run(
    base: Path,
    identity: dict,
    *,
    recompute: bool,
    raw_path: Path | None = None,
    protected_paths: Iterable[Path] = (),
):
    """Open the single output directory under ``base/run/.lock``; reuse/resume on match, else reset safely."""
    resolved = validate_output_target(
        base,
        raw_path=raw_path,
        protected_paths=protected_paths,
        label='标定结果目录',
    )
    with locked(resolved / 'run', name=LOCK_FILENAME):
        if not recompute:
            previous = _matching_record(resolved, identity)
            if previous:
                runtime.console.write(f'结果目录：{resolved}', state='复用' if _action(previous) == 'reuse' else '继续')
                paths = RunPaths(resolved)
                if not is_finished(previous):
                    paths.logs.mkdir(parents=True, exist_ok=True)
                yield paths, previous
                return
        # 若已有非空旧目录且本轮重算，先移动备份再清理；若启动阶段未写入新记录即失败，自动恢复旧结果。
        existing_entries = [child for child in resolved.iterdir() if child.name != 'run'] if resolved.exists() else []
        run_entries = (
            [c for c in (resolved / 'run').iterdir() if c.name != LOCK_FILENAME]
            if (resolved / 'run').is_dir() else []
        )
        tmp_backup: Path | None = None
        if existing_entries or run_entries:
            tmp_backup = Path(tempfile.mkdtemp(prefix=f'.{resolved.name}.backup.', dir=resolved.parent))
            _move_dir_entries(resolved, tmp_backup, skip_lock=True)
        else:
            _clear_directory(resolved)
        paths = RunPaths(resolved)
        paths.logs.mkdir(parents=True, exist_ok=True)
        runtime.console.write(f'结果目录：{resolved}', state='新运行')
        try:
            yield paths, {}
        except BaseException:
            if tmp_backup is not None and not paths.record.exists():
                _clear_directory(resolved)
                _move_dir_entries(tmp_backup, resolved, skip_lock=False)
            raise
        finally:
            if tmp_backup is not None:
                shutil.rmtree(tmp_backup, ignore_errors=True)
