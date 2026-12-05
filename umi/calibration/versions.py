"""Manage a single calibration_result directory with safe locking and checkpoint reuse."""

from contextlib import contextmanager
from pathlib import Path
import shutil

from umi.calibration import result_io
from umi.calibration.models import Decision, RunPaths, Step
from umi.calibration.pipeline import runtime
from umi.infra import provenance
from umi.infra.files import locked

LOCK_FILENAME = '.lock'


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


@contextmanager
def open_run(base: Path, identity: dict, *, recompute: bool):
    """Open the single output directory under ``base/run/.lock``; reuse/resume on match, else reset in place."""
    if base.is_symlink() or (base.exists() and not base.is_dir()):
        raise ValueError(f'标定结果路径不是有效目录：{base}')
    with locked(base / 'run', name=LOCK_FILENAME):
        if not recompute:
            previous = _matching_record(base, identity)
            if previous:
                runtime.console.write(f'结果目录：{base}', state='复用' if _action(previous) == 'reuse' else '继续')
                paths = RunPaths(base)
                if not is_finished(previous):
                    paths.logs.mkdir(parents=True, exist_ok=True)
                yield paths, previous
                return
        _clear_directory(base)
        paths = RunPaths(base)
        paths.logs.mkdir(parents=True, exist_ok=True)
        runtime.console.write(f'结果目录：{base}', state='新运行')
        yield paths, {}
