"""计算运行输入和发布结果的身份。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from umi.config.collection_schema import apply_scene_map_poster_policy
from umi.config.collection_schema import normalize_collection
from umi.config.collection_schema import uses_edge_trim
from umi.infra import provenance as artifact_identity
from umi.infra.files import read_yaml
from umi.scene.collection.resolve import SceneOverrides, configuration_identity, scene_definition
from umi.scene.maps.epochs import map_epoch_identity
from umi.scene.episode.publish import PublicationInputs
from umi.store import layout, retention, runs
from umi.store.task_results import (
    SCENE_RESULT_VERSION,
    quality_summary,
    read_result,
    result_paths,
    result_routing,
    validate_result,
)
from umi.store.task_results import recording_identity
from umi.store.task_results import scene_map_identity

if TYPE_CHECKING:
    from umi.scene.models import Episode, EpisodeRunResult
    from umi.scene.episode.inputs.prepare import ResolvedInputs
    from umi.scene.episode.routing import SelectedCandidate

RESULT_IDENTITY_VERSION = 11

# Shared fusion inputs used by VIO's metric seed, inertial graph and full-frame recovery.
_VIO_FUSION_FIELDS = frozenset({
    'gravity_m_s2', 'gravity_tolerance_m_s2', 'maximum_acc_bias_m_s2',
    'acc_noise', 'gyro_noise', 'acc_bias_rw', 'gyro_bias_rw', 'integration_covariance',
    'velocity_prior_sigma_m_s', 'acc_bias_prior_sigma', 'gyro_bias_prior_sigma',
    'initial_static_gyro_rad_s', 'initial_bias_min_samples', 'initial_bias_max_samples',
    'split_rotation_deg', 'minimum_alignment_pairs', 'position_sigma_m', 'visual_rotation_sigma_deg',
    'lm_iterations',
})


def map_input_fields(episode, map_manifest, *, auto_map_attempted=False, requested_map_version=None) -> dict:
    mode = episode.scene.reconstruction_mode
    auto = mode == 'auto'
    selected_epoch = bool((episode.map_selection or {}).get('epoch'))
    result = dict(
        map_mode=map_manifest['mode'] if map_manifest else 'shared_front',
        scene_map_sha256=scene_map_identity(map_manifest) if map_manifest else None,
        scene_assets=map_manifest['assets'] if map_manifest else {},
        scene_map_reference=({key: map_manifest[key] for key in ('version', 'frame_id')} if map_manifest else None),
        session_manifest_sha256=(artifact_identity.canonical_hash(dict(kit=episode.session.kit,
            arms=episode.session.expected_arms)) if auto else artifact_identity.file_hash(episode.session.path)),
        map_epoch_plan_sha256=(map_epoch_identity(episode, selected_only=selected_epoch)
                               if mode == 'scene_map' or auto_map_attempted else None),
    )
    if selected_epoch and mode == 'scene_map':
        result['selected_epoch_identity'] = True
    if auto:
        result['auto_order'] = list(episode.scene.auto_order)
        if auto_map_attempted:
            result['auto_map_attempted'] = True
            if requested_map_version not in (None, episode.map_version, episode.session.map_version):
                result['auto_map_version_override'] = requested_map_version
            decision = episode.map_selection or {}
            result['auto_map_request'] = {
                'epoch': decision.get('epoch'),
                'version': requested_map_version or episode.map_version or episode.session.map_version,
                'mapping': episode.session.mapping,
            }
    return result


def episode_inputs(episode, cameras, map_manifest) -> dict:
    from umi.perception.poster.layout import load as load_poster_layout

    tag_distance_assets = {arm: dict(sha256=camera.asset_hashes['tag_distance'])
                 for arm, camera in cameras.items() if camera.tag_distance_measurement is not None}
    document = read_yaml(episode.scene.path)
    collection = normalize_collection(document)
    current_configuration = configuration_identity(episode.session.root, collection=collection)
    parameters = episode.scene.parameters.public_dict()
    uses_independent = (episode.scene.reconstruction_mode == 'poster_independent' or
                        episode.scene.reconstruction_mode == 'auto' and 'poster_independent' in episode.scene.auto_order)
    policies: dict[str, str] = {}
    if uses_independent:
        policies['poster_independent_clock_policy'] = 'cross_checked_frame_shift_v1'
        if episode.scene.parameters.zupt.enabled:
            policies['poster_independent_zupt_policy'] = 'front_orb_confirmation_v1'
    task_policy = collection.tasks.get(episode.root.name)
    if task_policy is not None:
        task_fingerprint = task_policy.to_fingerprint_dict()
    else:
        task_fingerprint = {'instruction': collection.instruction} if collection.instruction else {}
    return dict(configuration=current_configuration,
        **map_input_fields(episode, map_manifest),
        reconstruction_mode=episode.scene.reconstruction_mode,
        poster_vio_base_tag_enabled=episode.scene.poster_vio_base_tag_enabled,
        episode_manifest_sha256=artifact_identity.file_hash(episode.path),
        task_configuration_sha256=artifact_identity.canonical_hash(task_fingerprint),
        # Scene.path 总是 collection.yaml（read_scene 已强制）。
        scene_manifest_sha256=artifact_identity.canonical_hash(scene_definition(
            {'description': collection.description}, episode.scene.name)),
        recordings={
            arm: recording_identity(video, relative_to=episode.session.root)
            for arm, video in episode.recordings.items()
        },
        cameras={arm: camera.trajectory_identity() for arm, camera in cameras.items()},
        synchronization_sha256=artifact_identity.canonical_hash(episode.synchronization),
        tag_distance=tag_distance_assets,
        environment_tags=load_poster_layout(episode.scene.tag_layout).record() if episode.scene.tag_layout else None,
        reconstruction_parameters=parameters,
        **policies)


def stored_reuse_identity(inputs: dict) -> dict | None:
    stored = inputs.get('reuse_identity')
    return stored if isinstance(stored, dict) and stored.get('version') == RESULT_IDENTITY_VERSION else None


def _backend_inputs(backend, scene, identity):
    options = scene.parameters
    video_dict = asdict(options.video)
    fusion_dict = asdict(options.fusion)
    if backend == 'poster_vio':
        from umi.perception.video.hwaccel import flow_backend_identity

        vio_options = options.poster_vio
        vio_dict = asdict(vio_options)
        effective_flow = flow_backend_identity(vio_options.frontend.flow_backend)
        vio_dict['frontend']['flow_backend'] = effective_flow
        if effective_flow == 'lk_cpu':
            vio_dict['frontend'].pop('cuda_maximum_features', None)
        poster_dict = asdict(options.poster)
        poster_dict.pop('rear_rotation_refinement', None)
        parameters = dict(
            vio=vio_dict,
            base_tag=asdict(options.base_tag),
            poster=poster_dict,
            map_pose=asdict(options.visual.map_pose),
        )
        if vio_options.culling.maximum_rounds > 0:
            parameters['poster_vio_culling_policy'] = 'single_natural_track_extension_v1'
        scoped = dict(video=video_dict, fusion={name: value for name, value in fusion_dict.items()
                                              if name in _VIO_FUSION_FIELDS})
        return dict(parameters=parameters, trajectory=scoped, base_tag=scene.poster_vio_base_tag_enabled)

    scoped = dict(
        video=video_dict, orb=asdict(options.orb), fusion=fusion_dict,
        zupt=asdict(options.zupt), retry=asdict(options.segment_engine.retry),
    )
    if backend == 'poster_independent':
        parameters = dict(**asdict(options.poster_independent), poster=asdict(options.poster),
                          tag_fusion_enabled=options.scene_map.poster.tag_fusion_enabled,
                          poster_independent_clock_policy=identity['poster_independent_clock_policy'])
        if options.zupt.enabled:
            parameters['poster_independent_zupt_policy'] = identity['poster_independent_zupt_policy']
        return dict(parameters=parameters, trajectory=scoped)

    effective = apply_scene_map_poster_policy(scene)
    scene_map = options.scene_map
    parameters = dict(
        mapping_alignment=asdict(scene_map.mapping_alignment),
        mapping_placement=asdict(scene_map.mapping_placement),
        mapping_poster_scale=asdict(scene_map.mapping_poster_scale),
        localization=asdict(scene_map.localization),
        reverse_fill=asdict(scene_map.reverse_fill),
        fusion=asdict(scene_map.fusion),
        map_pose=asdict(options.visual.map_pose),
    )
    if effective.environment_tag_detection:
        eff = effective.parameters
        parameters['poster'] = dict(
            policy=asdict(eff.scene_map.poster),
            shared=asdict(eff.poster),
        )
    scene_base_tag = bool(scene.poster_vio_base_tag_enabled and scene_map.fusion.base_tag_enabled)
    if scene_base_tag:
        poster_shared = asdict(options.poster)
        poster_shared.pop('rear_rotation_refinement', None)
        parameters['base_tag'] = dict(
            vio_base_tag=asdict(options.base_tag),
            poster=poster_shared,
        )
    return dict(parameters=parameters, trajectory=scoped, poster_constraint=scene.scene_map_poster_constraint_enabled,
                tag_detection=scene.scene_map_tag_detection_enabled, edge_trim=uses_edge_trim(scene, 'scene_map'),
                base_tag=scene_base_tag)


def result_reuse_identity(episode, identity, backends) -> dict:
    scene = episode.scene
    common = {name: identity[name] for name in (
        'recordings', 'synchronization_sha256', 'tag_distance', 'environment_tags',
        'scene_manifest_sha256', 'episode_manifest_sha256')}
    common.update(cameras=identity.get('base_cameras', identity['cameras']), instruction=episode.instruction,
                  kit=dict(id=episode.session.kit['id'], arms={arm: episode.session.kit['arms'][arm]
                                                               for arm in episode.expected_arms}),
                  trim=scene.edge_trim.to_reuse_dict(),
                  gripper_tags=asdict(scene.parameters.gripper_tags))
    if identity['tag_distance']:
        from umi.perception.gripper.distance import RECOVERY_RECIPE

        common['tag_distance_policy'] = dict(coverage='report_separately_v1', recovery=RECOVERY_RECIPE)
    backends = tuple(backends)
    maps = {key: identity.get(key) for key in (
        'map_mode', 'scene_map_sha256', 'scene_assets', 'map_epoch_plan_sha256', 'auto_map_request',
        'auto_map_cameras', 'auto_map_version_override')} if 'scene_map' in backends else {}
    return dict(version=RESULT_IDENTITY_VERSION, mode=scene.reconstruction_mode,
                common=common, backends=list(backends),
                parameters={name: _backend_inputs(name, scene, identity) for name in backends},
                maps=maps)


def publication_inputs(resolved: ResolvedInputs, candidate: SelectedCandidate) -> PublicationInputs:
    """Use the inputs of the accepted candidate when binding a published result."""
    selected = candidate.inputs
    attempt = selected.map_attempt
    identity = resolved.identity if attempt is None else {**resolved.identity, **attempt.identity}
    if attempt is not None and selected.selection.manifest is not None:
        identity = dict(identity, base_cameras=identity['cameras'], cameras=identity['auto_map_cameras'])
    backends = [item['backend'] for item in candidate.attempts] + [candidate.backend]
    identity = dict(identity, reuse_identity=result_reuse_identity(resolved.episode, identity, backends))
    is_auto = resolved.episode.scene.reconstruction_mode == 'auto'
    return PublicationInputs(
        selected.task.episode, identity, selected.task.offsets_s, selected.selection,
        resolved.batch_map if attempt is not None or not is_auto else None,
        attempt.episode if attempt is not None else None,
    )


def current_auto_identity(resolved: ResolvedInputs, previous: dict) -> dict | None:
    from umi.scene.maps import binding

    stored = stored_reuse_identity(previous.get('inputs') or {})
    if stored is None:
        return None
    order = list(resolved.episode.scene.auto_order)
    backends = stored.get('backends')
    if not isinstance(backends, list) or not backends or order[:len(backends)] != backends:
        return None
    identity = resolved.identity
    if 'scene_map' in backends:
        episode, selection, cameras = binding.resolve_auto_map(
            resolved.episode, resolved.requested_map, resolved.cameras, batch_map=resolved.batch_map, allow_build=False)
        identity = {**identity, **map_input_fields(episode, selection.manifest, auto_map_attempted=True,
                                                   requested_map_version=resolved.requested_map),
                    'auto_map_cameras': {arm: camera.trajectory_identity() for arm, camera in cameras.items()}}
    return result_reuse_identity(resolved.episode, identity, backends)


def _normalize_stored_reuse_identity(stored: dict, episode: Episode) -> dict:
    """Normalize legacy absolute recording paths inside stored reuse_identity for comparison."""
    common = stored.get('common')
    recordings = common.get('recordings') if isinstance(common, dict) else None
    if not isinstance(recordings, dict):
        return stored
    batch_root = episode.session.root.resolve()
    updated = None
    for arm, entry in recordings.items():
        if not isinstance(entry, dict) or arm not in episode.recordings:
            continue
        raw_str = entry.get('path')
        if not isinstance(raw_str, str) or not raw_str:
            continue
        raw_path = Path(raw_str)
        if not raw_path.is_absolute():
            continue
        try:
            rel = episode.recordings[arm].resolve().relative_to(batch_root)
        except ValueError:
            continue
        if len(raw_path.parts) >= len(rel.parts) and raw_path.parts[-len(rel.parts):] == rel.parts:
            if updated is None:
                updated = dict(recordings)
            updated[arm] = {**entry, 'path': rel.as_posix()}
    if updated is None:
        return stored
    return {**stored, 'common': {**common, 'recordings': updated}}


def reuse_episode(episode: Episode, input_identity: dict, *, force: bool, identify_previous=None) -> EpisodeRunResult | None:
    """Return a valid published result with the same input identity, if one exists."""
    if force:
        return None
    local_output = episode.root / 'local_results'
    candidates = [(episode.output, 'ok', 'skipped')]
    if len(episode.expected_arms) == 1:
        candidates.append((local_output, 'local_ok', 'local_skipped'))
        if layout.read_state(episode.root).get('attempt', {}).get('status') in ('local_ok', 'local_skipped'):
            candidates.reverse()
    for output, result_status, status in candidates:
        paths = result_paths(output)
        if not paths.manifest.is_file():
            continue
        old = read_result(paths)
        if (old.get('schema_version') != SCENE_RESULT_VERSION or old.get('kind') != 'umi_scene_episode'
                or old.get('status') != result_status):
            continue
        stored = stored_reuse_identity(old.get('inputs') or {})
        current = identify_previous(old) if identify_previous is not None else input_identity.get('reuse_identity')
        if not stored or _normalize_stored_reuse_identity(stored, episode) != current:
            continue
        if 'runtime_overrides' in old:
            try:
                SceneOverrides.from_snapshot(old['runtime_overrides'])
            except ValueError:
                continue
        coordinates = validate_result(paths, old)
        runs.record_reuse(episode, status, paths.run)
        retention.after_task(episode.root)
        quality = quality_summary(old['arm_results'], coordinates, old['common_interval_s'])
        return dict(status=status, output=str(output), frame_id=coordinates.frame_id,
                    synchronization=old.get('synchronization'), quality=quality,
                    backend=coordinates.backend, fallback=bool(result_routing(old).get('fallback')))
    return None
