"""固定场景地图的重定位缓存读写与双向视觉补缺调度。"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path

from umi.infra import provenance as artifact_identity
from umi.infra.cache import mark_used
from umi.infra.files import write_json
from umi.reconstruction import orb_mapping as slam
from umi.reconstruction.estimation.fixed_map import geometry as relocalization
from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations
from umi.store.cache import publish_ready, ready_assets


def _restore_localization(cache_dir: Path, key: str, cache_audit) -> VisualObservations | None:
    try:
        if ready_assets(cache_dir) is None:
            return None
        mark_used(cache_dir)
        with np.load(cache_dir / 'observations.npz') as cached_observations:
            observations = VisualObservations(cached_observations['times'], cached_observations['poses'],
                                              cached_observations['indices'], 'visual_map')
        if cache_audit is not None:
            cache_audit.record(stage='localize', key=key, path=str(cache_dir), status='reused',
                               reason='ready.json 资产哈希校验通过')
        return observations
    except (OSError, ValueError, KeyError, TypeError) as error:
        if cache_audit is not None:
            cache_audit.record(stage='localize', key=key, path=str(cache_dir), status='invalidated',
                               reason=f'缓存校验失败：{error}')
        return None


def _compute_localization(recording, lens, map_archive, map_index, *, cache_dir: Path,
                          key: str, metric_scale: float, parameters, cache_audit,
                          localize_fn=None) -> VisualObservations:
    # 引擎工作目录独立于缓存条目；失败时保留日志，下次成功处理后再清理。
    attempt_dir = cache_dir.with_name(f'.{key}-{uuid.uuid4().hex}')
    run_localize = slam.localize_with_recovery if localize_fn is None else localize_fn
    observations = run_localize(recording, lens, map_archive, map_index, attempt_dir,
                                metric_scale, parameters)
    staging = cache_dir.with_name(f'.{key}-stage-{uuid.uuid4().hex}')
    staging.mkdir(parents=True)
    try:
        np.savez_compressed(staging / 'observations.npz', times=observations.imu_times_s,
                            poses=observations.T_reference_camera, indices=observations.indices)
        shutil.copyfile(attempt_dir / 'recovery.json', staging / 'recovery.json')
        assets = artifact_identity.artifact_hashes(staging, ('observations.npz', 'recovery.json'))
        publish_ready(staging, cache_dir, assets)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    shutil.rmtree(attempt_dir)
    if cache_audit is not None:
        cache_audit.record(stage='localize', key=key, path=str(cache_dir), status='computed',
                           reason='未命中定位缓存，完成定位并发布缓存')
    return observations


def _localization_camera_identity(camera, lens: str) -> dict:
    """Restrict ORB localization cache identity to optical assets that actually affect visual SLAM,
    so installing or updating base_tag / TCP extrinsics never invalidates cached ORB localizations."""
    full = camera.trajectory_identity()
    if not isinstance(full, dict) or not isinstance(full.get('assets'), dict):
        return full
    irrelevant = {'base_tag', 'base_tag_extrinsic', 'tcp'}
    if lens == 'front':
        irrelevant.add('rear')
    filtered_assets = {k: v for k, v in full['assets'].items() if k not in irrelevant}
    return dict(full, assets=filtered_assets)


def localize_with_cache(inputs, arm, recording, lens, map_archive, map_index, map_manifest,
                        *, diagnostic_path=None, localize_fn=None):
    """按输入与策略哈希复用或重算单镜头在固定地图上的定位结果。"""
    localization_parameters = inputs.options.localization.reverse_fill
    metric_scale = map_manifest['maps'][inputs.roles[arm][lens]]['placement']['scale']
    scoped_cam = _localization_camera_identity(recording.camera, lens)
    identity = dict(recording=inputs.recording_hashes[arm], lens=lens,
        camera=scoped_cam, map_version=map_manifest['version'], index=map_index,
        video=asdict(inputs.parameters.recording.video), orb=asdict(inputs.parameters.shared.orb),
        policy=relocalization.policy(localization_parameters), metric_scale=metric_scale)
    if localization_parameters.enabled:
        identity['prefix_recovery'] = 'forward_warmup'
    if recording.full_video_times_s is not None:
        identity['frame_window'] = [recording.source_frame_start, len(recording.video_times_s)]
    key = artifact_identity.canonical_hash(identity)[:20]
    cache_dir = inputs.localization_cache / key
    cache_audit = inputs.cache_audit
    observations = _restore_localization(cache_dir, key, cache_audit)
    if observations is None:
        legacy_cam = recording.camera.trajectory_identity()
        if legacy_cam != scoped_cam:
            legacy_identity = dict(identity, camera=legacy_cam)
            legacy_key = artifact_identity.canonical_hash(legacy_identity)[:20]
            legacy_dir = inputs.localization_cache / legacy_key
            if ready_assets(legacy_dir) is not None:
                observations = _restore_localization(legacy_dir, legacy_key, cache_audit)
                if observations is not None:
                    cache_dir = legacy_dir
    if observations is None:
        observations = _compute_localization(recording, lens, map_archive, map_index,
            cache_dir=cache_dir, key=key, metric_scale=metric_scale,
            parameters=localization_parameters, cache_audit=cache_audit, localize_fn=localize_fn)
    if diagnostic_path is not None:
        write_json(diagnostic_path, json.loads((cache_dir / 'recovery.json').read_text()))
    return observations


import numpy as np  # noqa: E402
