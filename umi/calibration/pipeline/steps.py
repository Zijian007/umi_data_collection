"""Explicit checkpoint steps. Only JSON measurements are persisted; no runtime class decoding."""

from __future__ import annotations

import threading
import time

from umi.calibration import result_io
from umi.calibration.models import Step
from umi.calibration.pipeline import runtime
from umi.infra import provenance as artifact_identity

DEPENDENTS = {
    Step.PREPARE_INTRINSICS: (Step.INTRINSICS,), Step.PREPARE_CAMERA_IMU: (Step.CAMERA_IMU,),
    Step.PREPARE_VALIDATION: (Step.TRAJECTORY, Step.FACTORY), Step.PREPARE_GRAVITY: (Step.GRAVITY,),
    Step.INTRINSICS: (Step.CAMERA_IMU,),
    Step.CAMERA_IMU: (Step.GRAVITY, Step.TRAJECTORY, Step.FACTORY, Step.BASE_TAG),
}


class StageRunner:
    def __init__(self, output, document, *, plan: tuple[Step, ...] = ()):
        self.root = output.resolve()
        self.document = document
        self.timings = {}
        self.document['execution']['timings'] = self.timings
        self._step_index = {step: index for index, step in enumerate(plan, start=1)}
        self._step_total = len(plan)
        self._lock = threading.Lock()

    def _display_label(self, step: Step) -> str:
        index = self._step_index.get(step)
        if index is None or not self._step_total:
            return step.label
        return f'[{index}/{self._step_total}] {step.label}'

    def _invalidate_locked(self, step):
        self.document['measurements'].pop(str(step), None)
        self.document['execution']['steps'].pop(str(step), None)
        for child in DEPENDENTS.get(step, ()):
            self._invalidate_locked(child)

    def invalidate(self, step):
        with self._lock:
            self._invalidate_locked(step)

    def run(self, step: Step, identity: dict, operation, *, artifacts=(), reusable=lambda value: True):
        key = artifact_identity.canonical_hash(identity)
        doc = self.document
        label = self._display_label(step)
        start = time.monotonic()
        with self._lock:
            entry = doc['execution']['steps'].get(str(step))
            if entry and entry['input_hash'] == key and str(step) in doc['measurements']:
                try:
                    for relative, digest in entry['artifacts'].items():
                        if artifact_identity.file_hash(result_io.local_path(self.root, relative)) != digest:
                            raise ValueError('步骤产物已变化')
                    value = result_io.measurement(doc, step)
                    if reusable(value):
                        self.timings[str(step)] = dict(status='reused', elapsed_s=round(time.monotonic()-start, 3),
                                                      original_elapsed_s=entry['elapsed_s'])
                        runtime.console.write(f'{label}；使用已有结果', state='复用')
                        return value
                except (OSError, ValueError):
                    pass
            self._invalidate_locked(step)
            result_io.archive_evaluation(doc)
            doc['execution']['status'] = 'running'
            result_io.write(self.root, doc)
        runtime.console.write(label, state='开始')
        try:
            value = operation()
            elapsed = round(time.monotonic()-start, 3)
            # Validate serializability before committing a successful step.
            digest = artifact_identity.canonical_hash(value)
            artifact_hashes = (
                {str(path.resolve().relative_to(self.root)): artifact_identity.file_hash(path) for path in artifacts}
                if reusable(value)
                else None
            )
            with self._lock:
                doc['measurements'][str(step)] = dict(data=value, sha256=digest, input_hash=key)
                if artifact_hashes is not None:
                    doc['execution']['steps'][str(step)] = dict(
                        input_hash=key, elapsed_s=elapsed, artifacts=artifact_hashes
                    )
                self.timings[str(step)] = dict(status='computed', elapsed_s=elapsed)
                doc['execution']['timings'] = self.timings
                result_io.write(self.root, doc)
        except BaseException as error:
            elapsed = round(time.monotonic()-start, 3)
            with self._lock:
                doc['execution'].update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                                        error=dict(step=str(step), reason=str(error) or type(error).__name__))
                self.timings[str(step)] = dict(status='failed', elapsed_s=elapsed)
                doc['execution']['timings'] = self.timings
                result_io.write(self.root, doc)
            runtime.console.write(f"{label}；耗时 {elapsed:.1f} 秒；"
                f"{str(error) or type(error).__name__}", state='中断' if isinstance(error, KeyboardInterrupt) else '失败')
            raise
        runtime.console.write(f'{label}；耗时 {elapsed:.1f} 秒', state='结束')
        return value
