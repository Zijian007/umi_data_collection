"""Reserve, select and cull the pixel observations used by the joint graph."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from umi.core.geometry import select_pose_keyframes
from umi.perception.poster.quality import cull_decision, cull_threshold
from umi.reconstruction.backends.poster_vio.models import natural_training
from umi.reconstruction.backends.poster_vio.models import track_key
from umi.reconstruction.backends.poster_vio.models import training_tags
from umi.reconstruction.backends.poster_vio.observations.triangulation import triangulate_track

from umi.reconstruction.estimation.metric_initialization import PosterInitializationQualityError


def sample_tag_frames(times, maximum_dt_s):
    """Select complete tag frames for the joint graph without changing seeds."""
    times = np.asarray(times, dtype=float)
    if not len(times) or not maximum_dt_s:
        return np.ones(len(times), dtype=bool)
    unique = np.unique(times)
    selected_times = [unique[0]]
    for time_s in unique[1:]:
        if time_s - selected_times[-1] >= maximum_dt_s - 1e-9:
            selected_times.append(time_s)
    if selected_times[-1] != unique[-1]:
        selected_times.append(unique[-1])
    return np.isin(times, selected_times)


def forward_fov_mask(pixels, model, *, max_angle_deg: float = 85.0) -> np.ndarray:
    """Keep tag observations whose four corners unproject inside the calibrated forward cone."""
    pixels = np.asarray(pixels, dtype=float)
    if not len(pixels):
        return np.zeros(0, dtype=bool)
    cos_fov_limit = float(np.cos(np.deg2rad(max_angle_deg)))
    rays = model.unproject(pixels.reshape(-1, 2)).reshape(len(pixels), 4, 3)
    return np.isfinite(rays).all(axis=(1, 2)) & (rays[:, :, 2] > cos_fov_limit).all(axis=1)


def select_tag_observations(detections, board, offset_ns, parameters, *, start_s=None, end_s=None, model=None):
    """Return aligned tag observations that are safe to pass to the graph."""
    detections.validate()
    det_cfg = parameters.shared.poster.detection
    if model is not None and hasattr(model, 'cx') and hasattr(model, 'cy') and hasattr(detections, 'with_principal_disc'):
        detections = detections.with_principal_disc(
            model.cx, model.cy, max_radius_px=det_cfg.max_radius_half_px, minimum_side_px=det_cfg.minimum_side_px
        )
    times = detections.imu_times_s(offset_ns)
    valid = (detections.usable & (detections.side_px >= det_cfg.minimum_side_px)
             & np.isin(detections.tag_ids, board.ids))
    if start_s is not None:
        valid &= times >= float(start_s)
    if end_s is not None:
        valid &= times <= float(end_s)
    selected = np.flatnonzero(valid)
    if len(selected) == 0:
        raise PosterInitializationQualityError('poster_vio 没有可用的海报角点观测')
    pixels = np.asarray(detections.corners_px[selected], dtype=float)
    if model is not None:
        in_fov = forward_fov_mask(pixels, model)
        if not np.any(in_fov):
            raise PosterInitializationQualityError('poster_vio 没有在相机前向有效视野内的海报角点观测')
        selected = selected[in_fov]
        pixels = pixels[in_fov]
    ids = detections.tag_ids[selected].astype(int, copy=False)
    points = np.asarray([board.corners_m[int(tag_id)] for tag_id in ids], dtype=float)
    return ids, points, pixels, times[selected]


def select_keyframes(times, poses, parameters):
    keyframes = parameters.backends.poster_vio.keyframes
    return select_pose_keyframes(times, poses, maximum_dt_s=keyframes.maximum_dt_s,
                                 minimum_translation_m=keyframes.minimum_translation_m,
                                 minimum_rotation_deg=keyframes.minimum_rotation_deg)


def select_holdout_frames(times, parameters):
    """Reserve whole interior multi-tag frames before any pose/inertial initialization."""
    times = np.asarray(times)
    unique, inverse, counts = np.unique(times, return_inverse=True, return_counts=True)
    held = np.zeros(len(unique), dtype=bool)
    vio = parameters.backends.poster_vio
    stride = vio.holdout.stride
    # Single-tag frames cannot be validated by board consensus and must stay in
    # training so geometric single-tag filtering can vet them safely.
    multi = np.flatnonzero(counts >= 2)
    multi_times = unique[multi]
    capacity = len(multi) - vio.minimum_training_observation_times
    if (not stride or capacity <= 0 or len(multi_times) < 2 or np.ptp(multi_times) < vio.minimum_time_span_s
            or np.max(np.diff(multi_times)) > vio.maximum_observation_gap_s):
        return held[inverse]
    # Candidates are never adjacent (stride >= 2); their neighbours remain in
    # training. Endpoints stay fixed, so span and local gap tests are independent.
    candidates = np.arange(stride - 1, len(multi) - 1, stride)
    safe = multi_times[candidates + 1] - multi_times[candidates - 1] <= vio.maximum_observation_gap_s
    held[multi[candidates[safe][:capacity]]] = True
    return held[inverse]


def initial_selection(item):
    """Start with training pixels and all candidate base-tag observations."""
    tags = training_tags(item)
    if item.tag_initialization_mask is not None:
        eligible = np.asarray(item.tag_initialization_mask)
        if item.single_tag_factor_mask is not None:
            eligible = eligible | item.single_tag_factor_mask
        tags = tags & eligible
    return dict(tags=tags,
                tracks={track_key(track): natural_training(track) for track in item.natural_tracks},
                base_tags=np.ones(len(item.observation.base_tag_times_s), dtype=bool))


def _has_natural_holdout(tracks, selection):
    held_nodes = [np.asarray(track['node_indices'])[~natural_training(track)] for track in tracks
                  if np.count_nonzero(selection[track_key(track)]) >= 2]
    return (sum(map(len, held_nodes)) >= 3
            and len(np.unique(np.concatenate(held_nodes))) >= 2)


def training_subset(item, selection):
    """Prepare one round of pixel factors and the existing geometric holdout priors."""
    observation = item.observation
    tags = selection['tags']
    base_selected = selection['base_tags']
    held = (np.zeros(len(item.pixels), dtype=bool) if item.tag_holdout_mask is None
            else np.asarray(item.tag_holdout_mask, dtype=bool))
    holdout_nodes = np.unique(item.tag_indices[held]) if np.any(held) else None
    holdout_poses = item.seed_poses[holdout_nodes].copy() if holdout_nodes is not None else None
    barrier_points = item.board_points_m[tags]
    barrier_indices = item.tag_indices[tags]
    tracks = []
    for track in item.natural_tracks:
        keep = selection['tracks'][track_key(track)]
        if np.count_nonzero(keep) >= 2:
            tracks.append(dict(track, node_indices=np.asarray(track['node_indices'])[keep],
                               pixels=np.asarray(track['pixels'])[keep],
                               holdout_mask=np.zeros(int(np.count_nonzero(keep)), dtype=bool)))
    retained = replace(observation, times_s=observation.times_s[tags], tag_ids=observation.tag_ids[tags],
        tag_corners_px=observation.tag_corners_px[tags], natural_tracks=tuple(tracks),
        base_tag_target_arms=tuple(target for target, keep in zip(
            observation.base_tag_target_arms, base_selected) if keep),
        base_tag_times_s=observation.base_tag_times_s[base_selected],
        base_tag_ids=observation.base_tag_ids[base_selected],
        base_tag_corners_px=observation.base_tag_corners_px[base_selected])
    return replace(item, observation=retained, board_points_m=item.board_points_m[tags],
        tag_indices=item.tag_indices[tags], tag_holdout_mask=None, tag_initialization_mask=None,
        single_tag_factor_mask=None, holdout_prior_nodes=holdout_nodes, holdout_prior_poses=holdout_poses,
        depth_barrier_points_m=barrier_points, depth_barrier_indices=barrier_indices)


def _cull_natural_tracks(item, selection, evidence, triangulation_poses):
    threshold_px = item.parameters.backends.poster_vio.culling.natural_threshold_px
    tracks = {key: keep.copy() for key, keep in selection['tracks'].items()}
    invalid_projections = {key: mask.copy() for key, mask in selection.get('invalid_projections', {}).items()}
    natural = {tuple(record['key']): record for record in evidence['natural_residuals']}
    removed = []
    for track in item.natural_tracks:
        key = track_key(track)
        indices = np.flatnonzero(tracks[key])
        if len(indices) < 2:
            continue
        record = natural[key]
        errors = np.asarray(record['errors_px'])
        invalid = np.asarray(record.get('invalid_projections', np.zeros(len(indices), dtype=bool)), dtype=bool)
        bad = invalid | (errors > threshold_px)
        keep = tracks[key]
        if np.any(invalid):
            invalid_projections.setdefault(key, np.zeros_like(keep))[indices[invalid]] = True
        keep[indices[bad]] = False
        # A one-view remainder cannot define a landmark; count its removal too.
        if np.count_nonzero(keep) < 2:
            keep[:] = False
        elif np.any(bad):
            camera = item.natural_cameras.get(key[0])
            ext = item.T_cam_imu if camera is None else camera.T_cam_imu
            model = item.camera_model if camera is None else camera.model
            frontend_cfg = item.parameters.backends.poster_vio.frontend
            min_parallax = float(getattr(frontend_cfg, 'minimum_parallax_deg', 0.5))
            min_depth = float(getattr(frontend_cfg, 'minimum_landmark_depth_m', 0.15))
            max_depth = float(getattr(frontend_cfg, 'maximum_landmark_depth_m', 6.0))
            if triangulate_track(np.asarray(track['node_indices'])[keep], np.asarray(track['pixels'])[keep],
                    triangulation_poses, ext, model,
                    maximum_rms_px=threshold_px, minimum_parallax_deg=min_parallax,
                    minimum_depth_m=min_depth, maximum_depth_m=max_depth) is None:
                keep[:] = False
        for index, error, invalid_projection, is_bad in zip(indices, errors, invalid, bad):
            if not keep[index]:
                removed.append(dict(kind='natural', camera=key[0], track_id=key[1],
                    observation=int(index), node=int(track['node_indices'][index]), error_px=float(error),
                    reason=('invalid_projection' if invalid_projection else
                            'residual' if is_bad else 'insufficient_geometry')))
    return tracks, invalid_projections, removed


def _cull_base_tags(item, selection, evidence):
    observation = item.observation
    limit = cull_threshold(item.parameters.shared.poster)
    base_keep = selection['base_tags'].copy()
    active_base = np.flatnonzero(base_keep)
    base_eligible = (selection['base_tag_eligible'].copy() if 'base_tag_eligible' in selection
                     else np.ones(len(observation.base_tag_times_s), dtype=bool))
    removed = []
    for record in evidence.get('base_tag', {}).get('observations', []):
        original = int(active_base[record['observation']])
        if record['status'] == 'skipped':
            if 'base_tag_eligible' not in selection:
                base_eligible[original] = False
            continue
        error = record.get('whitened_rms_px', record.get('rms_px'))
        if record['status'] != 'used' or error is None:
            continue
        if error > limit:
            base_keep[original] = False
            removed.append(dict(kind='base_tag', observation=original,
                target=observation.base_tag_target_arms[original],
                time_s=float(observation.base_tag_times_s[original]), error_px=error))
    return base_keep, base_eligible, removed


def _evaluate_cull_budgets(item, tags, tracks, base_keep, base_eligible, invalid_projections):
    observation = item.observation
    poster_tags = item.parameters.shared.poster
    vio = item.parameters.backends.poster_vio
    training = training_tags(item)
    # The shared tag rule is applied against the ORIGINAL training set on every
    # round, so its cumulative budget and time coverage cannot reset.
    tag_decision = cull_decision(~tags[training], item.tag_indices[training],
        observation.times_s[training], poster_tags, vio.minimum_training_observation_times)
    reasons = []
    if np.any(training & ~tags) and not tag_decision['allowed']:
        reasons.append('tag_' + tag_decision['reason'])
    times = np.unique(observation.times_s[tags])
    if (len(times) < vio.minimum_training_observation_times
            or np.ptp(times) < vio.minimum_time_span_s
            or np.max(np.diff(times)) > vio.maximum_observation_gap_s):
        reasons.append('tag_time_coverage')
    base_budgets = {}
    for target in set(observation.base_tag_target_arms):
        original = np.array([owner == target for owner in observation.base_tag_target_arms])
        eligible = original & base_eligible
        total = int(np.count_nonzero(eligible))
        count = int(np.count_nonzero(eligible & ~base_keep))
        skipped_count = int(np.count_nonzero(original & ~base_eligible))
        maximum = int(np.floor(total * poster_tags.culling.maximum_fraction + 1e-12))
        base_budgets[target] = dict(original_observations=total, skipped_observations=skipped_count,
                                    cumulative_removed=count, maximum_removed=maximum)
        if count > maximum:
            reasons.append(target + '_base_tag_count_budget')
    budgets, recovered_cameras = {}, []
    for camera in ('front', 'rear'):
        original = [track for track in item.natural_tracks if track_key(track)[0] == camera]
        total = sum(int(np.count_nonzero(natural_training(track))) for track in original)
        count = sum(int(np.count_nonzero(natural_training(track) & ~tracks[track_key(track)])) for track in original)
        maximum = int(np.floor(total * vio.culling.maximum_natural_fraction + 1e-12))
        invalid_count = sum(int(np.count_nonzero(mask)) for key, mask in invalid_projections.items() if key[0] == camera)
        budgets[camera] = dict(original_observations=total, cumulative_removed=count,
                                maximum_removed=maximum, invalid_projections_removed=invalid_count)
        if count > maximum:
            # Re-solve after removing impossible training projections when ordinary
            # outliers fit the budget and surviving tracks still have a held-out check.
            if (vio.culling.maximum_natural_fraction > 0
                    and vio.holdout.natural_stride
                    and count - invalid_count <= maximum and _has_natural_holdout(original, tracks)):
                recovered_cameras.append(camera)
            else:
                reasons.append(camera + '_natural_count_budget')
    return reasons, tag_decision, base_budgets, budgets, recovered_cameras


def propose_cull(item, selection, evidence, *, poses=None):
    """Propose all outliers together; never trim a bad set to fit the budget."""
    observation = item.observation
    triangulation_poses = item.seed_poses if poses is None else poses
    tags = selection['tags'].copy()
    tag_indices = np.flatnonzero(tags)
    tag_errors = np.asarray(evidence.get('tag_observation_whitened_rms_px', evidence.get('tag_observation_rms_px')))
    tags[tag_indices[tag_errors > cull_threshold(item.parameters.shared.poster)]] = False
    removed = [dict(kind='tag', observation=int(index), tag_id=int(observation.tag_ids[index]),
                    time_s=float(observation.times_s[index]), error_px=float(error))
               for index, error in zip(tag_indices, tag_errors) if not tags[index]]
    tracks, invalid_projections, natural_removed = _cull_natural_tracks(
        item, selection, evidence, triangulation_poses)
    base_keep, base_eligible, base_removed = _cull_base_tags(item, selection, evidence)
    removed.extend(natural_removed)
    removed.extend(base_removed)
    if not removed:
        return selection, dict(status='clean', removed=[])

    reasons, tag_decision, base_budgets, budgets, recovered_cameras = _evaluate_cull_budgets(
        item, tags, tracks, base_keep, base_eligible, invalid_projections)
    return dict(tags=tags, tracks=tracks, base_tags=base_keep, base_tag_eligible=base_eligible,
                invalid_projections=invalid_projections), dict(
        status='refine' if not reasons else 'rejected', reasons=reasons, tag_budget=tag_decision,
        natural_budgets=budgets, natural_recovery_cameras=recovered_cameras, base_tag_budgets=base_budgets, removed=removed)
