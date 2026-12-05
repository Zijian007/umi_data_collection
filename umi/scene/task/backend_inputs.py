"""Assemble the explicit request for each trajectory backend."""

from __future__ import annotations

from umi.config.collection_schema import require_poster
from umi.scene.models import Episode
from umi.scene.task.inputs.prepare import TaskInputs
from umi.store import layout


def scene_map_input(inputs: TaskInputs):
    from umi.reconstruction.backends.scene_map.task import SceneMapInput

    episode = inputs.episode
    scene = episode.scene
    return SceneMapInput(
        name=episode.root.name, scene_name=scene.name, session_name=episode.session.name,
        arms=tuple(episode.expected_arms), recordings=inputs.recordings, videos=episode.recordings,
        recording_hashes=_recording_hashes(episode),
        roles={arm: {lens: scene.role(arm, lens) for lens in scene.localization_lenses(arm)}
               for arm in inputs.recordings},
        tag_layout=scene.tag_layout if scene.environment_tag_detection else None,
        options=scene.parameters.backends.scene_map,
        parameters=scene.parameters,
        directory=inputs.directory, localization_cache=layout.metadata(episode.root, 'cache/localization'),
        console=inputs.console, cache_audit=inputs.cache_audit,
        offsets_s=dict(getattr(inputs, 'offsets_s', None) or {}),
        base_tag_enabled=bool(
            getattr(scene, 'poster_vio_base_tag_enabled', False)
            and scene.parameters.backends.scene_map.fusion.base_tag_enabled
        ),
        frame_step=scene.parameters.recording.video.frame_step,
        base_tag_cache=layout.metadata(episode.root, 'cache/base_tags'),
    )


def independent_input(inputs: TaskInputs):
    from umi.reconstruction.backends.poster_independent.task import IndependentTaskInput

    episode = inputs.episode
    scene = episode.scene
    require_poster(scene)
    return IndependentTaskInput(
        scene_name=scene.name, session_name=episode.session.name, requested_mode=scene.reconstruction_mode,
        arms=tuple(episode.expected_arms), recordings=inputs.recordings, videos=episode.recordings,
        recording_hashes=_recording_hashes(episode), tag_layout=scene.tag_layout,
        parameters=scene.parameters,
        options=scene.parameters.backends.poster_independent, directory=inputs.directory,
        detection_cache=layout.metadata(episode.root, 'cache/environment_tags'),
        detections=inputs.detections, parallel=bool(inputs.arm_cpu_sets), console=inputs.console,
    )


def vio_input(inputs: TaskInputs):
    from umi.reconstruction.backends.poster_vio.prepare import VioTaskInput

    episode = inputs.episode
    scene = episode.scene
    require_poster(scene)
    if set(inputs.recordings) != set(episode.expected_arms):
        raise ValueError('poster_vio 需要所有预期使用手的录像')
    return VioTaskInput(
        name=episode.root.name, scene_name=scene.name, session_name=episode.session.name,
        requested_mode=scene.reconstruction_mode, arms=tuple(episode.expected_arms),
        recordings=inputs.recordings, videos=episode.recordings,
        recording_hashes=_recording_hashes(episode),
        offsets_s=inputs.offsets_s, tag_layout=scene.tag_layout, base_tag_enabled=scene.poster_vio_base_tag_enabled,
        parameters=scene.parameters,
        fusion=scene.parameters.fusion, frame_step=scene.parameters.recording.video.frame_step,
        directory=inputs.directory, base_tag_cache=layout.metadata(episode.root, 'cache/base_tags'),
        gripper_tag_cache=layout.metadata(episode.root, 'cache'),
        console=inputs.console, parallel_arms=bool(inputs.arm_cpu_sets), cache_audit=inputs.cache_audit,
        poster_pnp_candidates=inputs.poster_pnp_candidates, detections=inputs.detections,
    )


def _recording_hashes(episode: Episode) -> dict[str, str]:
    return {arm: ref['sha256'] for arm, ref in episode.recording_refs.items()}
