"""分派固定后端与自动回退。"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from av.error import InvalidDataError

from umi.config.collection_schema import apply_scene_map_poster_policy
from umi.config.collection_schema import uses_edge_trim
from umi.infra.files import write_json
from umi.perception.orb.install import require_forward_kb4
from umi.perception.orb.slam import validate_engines
from umi.reconstruction.backends import PosterIndependentQualityError, PosterVioQualityError
from umi.reconstruction.estimation.fixed_map.fusion import SceneFusionQualityError
from umi.reconstruction.backend_result import BackendResult
from umi.scene.errors import MapUnavailableError, fallback_record
from umi.scene.task import backend_inputs
from umi.scene.task.inputs import detections
from umi.devices import camera_selection
from umi.scene.task.inputs import prepare as recordings
from umi.scene.task.inputs import trim as tag_trimming
from umi.scene.task.inputs.prepare import ResolvedInputs
from umi.scene.task.reuse import map_input_fields
from umi.scene.task.inputs.prepare import TaskInputs
from umi.scene.maps import binding
from umi.scene.maps.binding import MapSelection
from umi.scene.models import Episode
from umi.store.runs import RunAudit


@dataclass(frozen=True)
class MapAttempt:
    episode: Episode
    identity: dict


@dataclass(frozen=True)
class CandidateInputs:
    task: TaskInputs
    selection: MapSelection
    map_attempt: MapAttempt | None = None


@dataclass(frozen=True)
class SelectedCandidate:
    backend: str
    inputs: CandidateInputs
    result: BackendResult
    trim: dict | None
    attempts: tuple[dict, ...] = ()
    fallback: dict | None = None


@dataclass(frozen=True)
class PartialCandidate:
    task: TaskInputs
    result: BackendResult
    error: Exception


CandidatePreparation = Callable[[str, TaskInputs, MapSelection], CandidateInputs]


def choose(inputs: TaskInputs, resolved: ResolvedInputs, *, audit: RunAudit, cores: str,
           partials: list[PartialCandidate]) -> SelectedCandidate:
    """Run the configured candidates and return the accepted estimate."""
    def prepare(backend, task, selection):
        return _prepare_candidate(backend, task, selection, resolved=resolved, audit=audit, cores=cores)

    return execute(inputs, resolved.map_selection, prepare=prepare, partials=partials)


def _run_scene_map(inputs: TaskInputs, selection: MapSelection) -> BackendResult:
    from umi.reconstruction.backends.scene_map import task as scene_map

    manifest = selection.manifest
    if manifest is None:
        raise ValueError('scene_map 估计器需要已验证的场景地图')
    episode = inputs.episode
    # Explicit scene_map keeps the legacy single-arm local fallback.  Auto
    # mode disables it so a weak map retries the complete task coherently.
    allow_local_fallback = episode.scene.reconstruction_mode == 'scene_map'
    scene = apply_scene_map_poster_policy(episode.scene)
    if scene is not episode.scene:
        inputs = replace(inputs, episode=replace(episode, session=replace(episode.session, scene=scene)))
    request = backend_inputs.scene_map_input(inputs)

    def attach_partial(partial: BackendResult, error: Exception) -> None:
        error.partial_reconstruction = PartialCandidate(inputs, partial, error)

    return scene_map.execute_task(
        request,
        map_dir=selection.directory,
        map_manifest=manifest,
        allow_local_fallback=allow_local_fallback,
        prepare_detection=lambda arm: detections.prepare_task_detections(inputs, arm),
        parallel=bool(inputs.arm_cpu_sets),
        on_partial=attach_partial,
    )


def _run_poster_independent(inputs: TaskInputs, selection: MapSelection) -> BackendResult:
    from umi.reconstruction.backends.poster_independent import task as poster_independent

    request = backend_inputs.independent_input(inputs)
    inputs.console.write('本录像独立重建 + 持续海报约束 → 任务海报坐标',
                         recording=inputs.episode.root.name, step=(2, 3))
    arms = tuple(inputs.recordings)
    snapshots = detections.prepare_detection_group(inputs, arms, parallel=request.parallel)
    return poster_independent.execute_task(replace(request, detections=dict(zip(arms, snapshots))),
                                           fallback=selection.failure)


def _run_poster_vio(inputs: TaskInputs, selection: MapSelection) -> BackendResult:
    if selection.manifest is not None:
        raise ValueError('poster_vio 不接受场景地图输入')
    from umi.reconstruction.backends.poster_vio import task as poster_vio
    from umi.reconstruction.backends.poster_vio.inputs.prepare import preparation_jobs

    request = backend_inputs.vio_input(inputs)
    with preparation_jobs(request) as jobs:
        snapshots = detections.prepare_detection_group(inputs, request.arms, parallel=True)
        return poster_vio.execute_task(replace(request, detections=dict(zip(request.arms, snapshots))),
                                       fallback=selection.failure, jobs=jobs)


# These adapters return complete task tracks, unlike poster.FUSION_METHODS,
# whose callbacks only produce initialization poses within scene_map.
ESTIMATORS = {'scene_map': _run_scene_map, 'poster_independent': _run_poster_independent,
              'poster_vio': _run_poster_vio}


def execute(inputs: TaskInputs, selection: MapSelection, *, prepare: CandidatePreparation | None = None,
            partials: list[PartialCandidate] | None = None) -> SelectedCandidate:
    """Select a validated reconstruction. Publication is handled by the caller."""
    partials = partials if partials is not None else []
    mode = inputs.episode.scene.reconstruction_mode
    if mode == 'auto':
        return _AutoRoute(inputs, selection, prepare=prepare, partials=partials).run()
    try:
        return _estimate(mode, CandidateInputs(inputs, selection))
    except Exception as error:
        _collect_partial(error, partials)
        raise


def _collect_partial(error: Exception, partials: list[PartialCandidate]) -> None:
    partial = getattr(error, 'partial_reconstruction', None)
    if partial is not None:
        partials.append(partial)
        del error.partial_reconstruction


def _estimate(backend: str, candidate: CandidateInputs) -> SelectedCandidate:
    task = candidate.task
    task, trim = tag_trimming.prepare(task) if uses_edge_trim(task.episode.scene, backend) else (task, None)
    return SelectedCandidate(backend, replace(candidate, task=task), ESTIMATORS[backend](task, candidate.selection), trim)


# 允许 auto 换下一个后端的失败类型：(异常类型, 记录类别, 只对哪个后端生效)。
# 输入、标定、引擎和程序错误不在此列，不能作为改用下一种重建策略的依据。
_CANDIDATE_FAILURES = (
    # The map was present, but its usable visual support was too weak.
    (SceneFusionQualityError, 'scene_quality', None),
    (PosterVioQualityError, 'poster_vio_quality', None),
    (PosterIndependentQualityError, 'poster_independent_quality', 'poster_independent'),
    # A candidate can be unavailable because the prepared recording cannot be
    # decoded by its feature frontend; the independent poster backend may
    # still have a valid engine path.
    (InvalidDataError, 'poster_vio_unavailable', 'poster_vio'),
)


class _AutoRoute:
    """auto：按顺序尝试候选后端，每个候选在独立目录运行，成功者的产物移入任务目录。"""

    def __init__(self, inputs: TaskInputs, selection: MapSelection, *, prepare, partials):
        self.inputs, self.selection = inputs, selection
        self.prepare, self.partials = prepare, partials
        self.candidates = tuple(backend for backend in inputs.episode.scene.auto_order
                                if backend != 'scene_map' or prepare is not None or selection.manifest is not None)
        self.attempts_root = inputs.directory / 'reconstruction_attempts'
        self.attempts: list[dict] = []
        self.failure = dict(selection.failure) if selection.failure else None
        self.map_attempt: MapAttempt | None = None

    def message(self, text: str, *, state: str | None = None) -> None:
        console = getattr(self.inputs, 'console', None)
        if console is not None:
            recording = getattr(getattr(self.inputs, 'episode', None), 'root', None)
            console.write(text, recording=getattr(recording, 'name', None), step=(2, 3), state=state)

    def run(self) -> SelectedCandidate:
        self.message('自动后端路由：' + ' → '.join(self.candidates))
        self.attempts_root.mkdir(exist_ok=True)
        for index, backend in enumerate(self.candidates):
            self.message(f'后端尝试 {index + 1}/{len(self.candidates)}：{backend}')
            attempt_dir = self.attempts_root / f'{index:02d}_{backend}'
            attempt_dir.mkdir()
            next_backend = self.candidates[index + 1] if index + 1 < len(self.candidates) else None
            try:
                candidate = self._run_candidate(backend, attempt_dir)
            except Exception as error:
                _collect_partial(error, self.partials)
                category = (error.category if backend == 'scene_map' and isinstance(error, MapUnavailableError)
                            else next((category for kind, category, only in _CANDIDATE_FAILURES
                                       if isinstance(error, kind) and only in (None, backend)), None))
                if category is None:
                    self._record_fatal(backend, error)
                    raise
                self._record_failure(backend, error, category=category, next_backend=next_backend)
                if next_backend is None:
                    raise
                continue
            if candidate is None:
                if (not self.attempts or self.attempts[-1]['backend'] != backend
                        or self.attempts[-1]['status'] != 'skipped'):
                    raise RuntimeError(f'{backend} 未返回重建结果')
                details = self.attempts[-1]
                self.message(f'跳过 {backend}，{details["reason"]}')
                if next_backend is None:
                    raise MapUnavailableError(details['reason'])
                continue
            return replace(candidate, attempts=tuple(self.attempts), fallback=self.failure)
        raise MapUnavailableError('自动重建没有可尝试的后端')

    def _run_candidate(self, backend: str, attempt_dir: Path) -> SelectedCandidate | None:
        work = self.inputs.work_directory
        inputs = replace(self.inputs, directory=attempt_dir,
                         work_directory=work / attempt_dir.name if work else None,
                         detections=dict(self.inputs.detections),
                         poster_pnp_candidates=dict(self.inputs.poster_pnp_candidates))
        selection = self.selection if backend == 'scene_map' else MapSelection.without_map(self.failure)
        candidate = (self.prepare(backend, inputs, selection) if self.prepare is not None
                     else CandidateInputs(inputs, selection))
        if candidate.map_attempt is not None:
            self.map_attempt = candidate.map_attempt
        if backend == 'scene_map' and candidate.selection.manifest is None:
            self._record_details(backend, candidate.selection.failure, status='skipped')
            return None
        return _estimate(backend, replace(candidate, map_attempt=self.map_attempt))

    def _record_failure(self, backend, error, *, category, next_backend=None) -> None:
        details = fallback_record(error, category=category)
        if isinstance(error, PosterVioQualityError) and error.retry_preparation:
            details['retry_preparation'] = True
        self._record_details(backend, details, status='failed')
        if next_backend is None:
            self.message(f'后端失败：{backend} · {category} · {details["reason"]}', state='失败')
        else:
            self.message(f'后端切换：{backend} → {next_backend} · {category} · {details["reason"]}', state='回退')

    def _record_details(self, backend, details, *, status):
        self.attempts.append(dict(backend=backend, status=status, **details))
        self.failure = dict(self.failure or details, attempts=list(self.attempts))
        _write_attempts(self.attempts_root, self.attempts)

    def _record_fatal(self, backend, error) -> None:
        # Still record the terminal candidate for failed-run diagnostics.
        self.attempts.append(_fatal_attempt(backend, error))
        _write_attempts(self.attempts_root, self.attempts)
        self.message(f'后端终止：{backend} · fatal · {error}', state='失败')


def _write_attempts(directory: Path, attempts, *, selected_backend: str | None = None) -> None:
    write_json(directory / 'attempts.json', dict(
        requested_mode='auto', selected_backend=selected_backend, attempts=attempts))


def _fatal_attempt(backend: str, error: Exception) -> dict:
    return dict(backend=backend, status='failed', category='fatal',
                reason=str(error), error_type=type(error).__name__)


def record_materialization(selected: SelectedCandidate, *, error: Exception | None = None) -> list[dict]:
    """Record the selected candidate's final attempt after writing its outputs."""
    task, backend = selected.inputs.task, selected.backend
    if task.episode.scene.reconstruction_mode != 'auto':
        return []
    attempts = list(selected.attempts)
    if error is None:
        attempts.append(dict(backend=backend, status='succeeded'))
        message = f'后端选定：{backend} · 尝试 {len(attempts)} 次'
    else:
        attempts.append(_fatal_attempt(backend, error))
        message = f'后端终止：{backend} · fatal · {error}'
    _write_attempts(task.directory.parent, attempts, selected_backend=backend if error is None else None)
    if task.console is not None:
        task.console.write(message, recording=getattr(getattr(task.episode, 'root', None), 'name', None),
                           step=(2, 3), state=None if error is None else '失败')
    return attempts


def _prepare_candidate(backend: str, task: TaskInputs, selection: binding.MapSelection, *,
                       resolved: ResolvedInputs, audit: RunAudit, cores: str) -> CandidateInputs:
    """Bind and freeze the actual recordings used by an automatic candidate."""
    if backend != 'scene_map':
        frozen = _snapshot_recordings(task)
        if backend == 'poster_independent':
            validate_engines(dict(os.environ))
        return CandidateInputs(frozen, selection)

    bound, selection, cameras = binding.resolve_auto_map(
        resolved.episode, resolved.requested_map, resolved.cameras,
        batch_map=resolved.batch_map, allow_build=True, cores=cores, force=resolved.force)
    episode = task.episode
    scene = replace(episode.scene, mode=bound.scene.mode)
    episode = replace(episode, session=replace(bound.session, scene=scene),
                      map_version=bound.map_version, map_selection=bound.map_selection)
    map_inputs = map_input_fields(
        episode, selection.manifest, auto_map_attempted=True,
        requested_map_version=None if resolved.force and selection.manifest else resolved.requested_map)
    map_inputs['auto_map_cameras'] = {arm: camera.trajectory_identity() for arm, camera in cameras.items()}
    audit.event('map_resolved', map_directory=selection.directory,
                map_version=(selection.manifest or {}).get('version'),
                input_hash=audit.update_input_identity({**resolved.identity, **map_inputs}), failure=selection.failure)
    if selection.manifest is not None:
        validate_engines(dict(os.environ))
        if scene.mode == 'dual' and any(camera.measurements.get('rear', {}).get('intrinsics_source') == 'factory'
                                        for camera in cameras.values()):
            require_forward_kb4()
    task = replace(task, episode=episode)
    if cameras is not resolved.cameras:
        frozen = camera_selection.snapshot_cameras(cameras, task.directory, share_identical=True)
        prepared = recordings.prepare_episode_recordings(
            episode, frozen, task.offsets_s, work_dir=task.work_directory / 'prepare',
            cores=cores, arm_cores=task.arm_cpu_sets, cache_audit=task.cache_audit, console=task.console)
        task = replace(task, recordings=prepared)
    elif selection.manifest is not None:
        task = _snapshot_recordings(task)
    return CandidateInputs(task, selection, MapAttempt(episode, map_inputs))



def _snapshot_recordings(task: TaskInputs) -> TaskInputs:
    cameras = {arm: recording.camera for arm, recording in task.recordings.items()}
    frozen = camera_selection.snapshot_cameras(cameras, task.directory, share_identical=True)
    return replace(task, recordings={arm: replace(recording, camera=frozen[arm])
                                     for arm, recording in task.recordings.items()})




