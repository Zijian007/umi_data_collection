"""Paired C replay using identical visual observations and a fresh metric scale per rig."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import shutil

import numpy as np

from umi.calibration.pipeline import runtime
from umi.calibration.pipeline.inputs import c_validation_parameters
from umi.calibration.validation.visual_scale import estimate_scale
from umi.core.geometry import imu_from_camera
from umi.core.timing import video_to_imu_seconds
from umi.devices import camera_selection as selection
from umi.devices.calibration_assets import optical_hash, read_basalt
from umi.infra.cache import read_npz_cache, write_npz_cache
from umi.infra.provenance import canonical_hash, file_hash
from umi.perception.video.lens import write_bare_ring_mask
from umi.reconstruction import orb_mapping as mapping
from umi.calibration.validation import trajectory_metrics
from umi.reconstruction.estimation.fixed_map import fusion
from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations
from umi.reconstruction.prepare_recording import prepare_recording
from umi.devices.camera_selection import CalibratedCamera


def visual_cache_identity(
    video_sha256: str,
    lens: str,
    measured_lens: dict,
    trajectory_values,
    options,
    *,
    mask_sha256: str | None,
) -> dict:
    """Content identity for pure-visual C map observations (independent of T_imu_cam)."""
    return dict(
        version=1,
        video_sha256=str(video_sha256),
        lens=str(lens),
        optical_hash=optical_hash(measured_lens),
        time_offset_ns=int(measured_lens['cam_time_offset_ns']),
        mask_sha256=mask_sha256,
        orb=asdict(trajectory_values.shared.orb),
        scene_map=options.record(),
    )


def save_visual_observations(
    cache_dir: Path,
    identity: dict,
    *,
    video_times_s: np.ndarray,
    imu: np.ndarray,
    raw: VisualObservations,
) -> Path:
    """Persist lightweight visual map observations for instant C replay across joint runs."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f'c_visual_{canonical_hash(identity)}.npz'
    marker = path.with_suffix('.json')
    write_npz_cache(
        path,
        marker,
        identity,
        video_times_s=np.asarray(video_times_s, dtype=np.float64),
        imu=np.asarray(imu, dtype=np.float64),
        imu_times_s=np.asarray(raw.imu_times_s, dtype=np.float64),
        T_reference_camera=np.asarray(raw.T_reference_camera, dtype=np.float64),
        indices=np.asarray(raw.indices, dtype=np.int64),
        reference_frame=np.asarray(str(raw.reference_frame), dtype='U64'),
    )
    return path


def load_visual_observations(
    cache_dirs: list[Path] | tuple[Path, ...],
    identity: dict,
) -> tuple[np.ndarray, np.ndarray, VisualObservations] | None:
    """Load matching pure-visual C observations from the first valid cache directory."""
    filename = f'c_visual_{canonical_hash(identity)}.npz'
    for directory in cache_dirs:
        if directory is None:
            continue
        path = Path(directory) / filename
        cached = read_npz_cache(path, path.with_suffix('.json'), identity)
        if cached is None:
            continue
        arrays = cached[0]
        raw = VisualObservations(
            arrays['imu_times_s'],
            arrays['T_reference_camera'],
            arrays['indices'],
            str(arrays['reference_frame'].item()),
        )
        return arrays['video_times_s'], arrays['imu'], raw
    return None


def compare_map_and_fusion(ref, times, indices, mapped, fused):
    """Compare optical centers on identical board/map/fusion timestamps, in metres."""
    map_times = times[indices]
    ia, ib = trajectory_metrics.match_times(ref['video_time_s'], map_times)
    points = mapped[ib]
    after = fused[indices[ib]]
    board = ref['p'][ia]
    valid = np.isfinite(np.column_stack((board, points, after))).all(axis=1)
    if not np.any(valid):
        return dict(common_frames=0)
    reference = dict(video_time_s=ref['video_time_s'][ia[valid]], p=board[valid])
    query = map_times[ib[valid]]
    pull_mm = 1000 * np.linalg.norm(after[valid] - points[valid], axis=1)
    return dict(
        common_frames=len(query),
        placed_map=trajectory_metrics.compare(reference, query, points[valid]),
        fused=trajectory_metrics.compare(reference, query, after[valid]),
        map_to_fused_center_rms_mm=float(np.sqrt(np.mean(pull_mm**2))),
        map_to_fused_center_p95_mm=float(np.percentile(pull_mm, 95)),
    )


def compare_c(
    lens,
    video,
    paths,
    serial,
    trajectory,
    reference,
    candidate,
    work,
    *,
    motion_noise=None,
    cache_dirs=None,
    save_cache_dir=None,
    video_sha256: str | None = None,
):
    lens_path = paths[lens]
    measured_lens = read_basalt(lens_path)
    mask_path = write_bare_ring_mask(measured_lens, Path(work) / f'{lens}_ring_mask.png')
    options = c_validation_parameters()
    v_identity = visual_cache_identity(
        video_sha256 or file_hash(video),
        lens,
        measured_lens,
        trajectory.values,
        options,
        mask_sha256=file_hash(mask_path),
    )
    cached_visual = load_visual_observations(cache_dirs or (), v_identity)
    if cached_visual is not None:
        runtime.console.write(f'双板精修 C 验证：{lens} 复用纯视觉地图缓存', state='复用')
        times, imu, raw = cached_visual
        if save_cache_dir is not None:
            target_file = Path(save_cache_dir) / f'c_visual_{canonical_hash(v_identity)}.npz'
            if not target_file.is_file():
                save_visual_observations(save_cache_dir, v_identity, video_times_s=times, imu=imu, raw=raw)
    else:
        assets = selection.CalibrationAssets(lens_path, None, mask_path if lens == 'front' else None)
        chosen = selection.SelectedCalibration(
            assets,
            lens_path.parent,
            file_hash(lens_path)[:12],
            serial,
            'user',
            'joint_calibration',
            'offline',
            measured_lens['cam_time_offset_ns'],
        )
        camera_files = (
            {'front': lens_path, 'mask': mask_path}
            if lens == 'front'
            else {'rear': lens_path, 'rear_mask': mask_path}
        )
        camera = CalibratedCamera(
            serial=serial, selected=chosen, measurements={lens: measured_lens}, files=camera_files
        )
        for stale in ('recording', 'map', 'localize'):
            shutil.rmtree(Path(work) / stale, ignore_errors=True)
        rec = prepare_recording(video, camera, trajectory.values, Path(work) / 'recording', defer_lens_videos=True)
        atlas = mapping.build(rec, lens, Path(work) / 'map')
        _, raw = mapping.choose_map(rec, lens, atlas.archive, Path(work) / 'localize', options)
        times, imu = rec.video_times_s, rec.imu
        if save_cache_dir is not None:
            save_visual_observations(save_cache_dir, v_identity, video_times_s=times, imu=imu, raw=raw)
    fp = trajectory.values.fusion
    imu_t = video_to_imu_seconds(times, measured_lens['cam_time_offset_ns'])
    ref = dict(video_time_s=reference['t'], p=reference['poses'][:, :3, 3])
    ia, ib = trajectory_metrics.match_times(ref['video_time_s'], times)
    t = ref['video_time_s'][ia]
    right = np.searchsorted(t, t + 1.0 - 0.01)
    a = np.flatnonzero((right < len(t)) & (np.abs(t[np.minimum(right, len(t) - 1)] - t - 1.0) < 0.01))
    if not len(a):
        raise ValueError(f'{lens} C 无法比较一秒相对位移')
    b = right[a]
    chord = np.linalg.norm(ref['p'][ia[b]] - ref['p'][ia[a]], axis=1)
    bias = mapping.estimate_gyro_bias(imu[:, 1:4], fp)
    map_parameters = options

    def replay(ext, placement, graph_parameters):
        placed = raw.placed(placement, reference_frame='scene')
        solution = fusion.fuse(
            imu_t,
            imu,
            {lens: placed},
            {lens: ext},
            graph_parameters,
            trajectory.values.shared.zupt,
            options,
        )
        pos = (solution.T_reference_imu @ np.linalg.inv(ext))[:, :3, 3]
        metrics = trajectory_metrics.compare(ref, times, pos)
        if metrics['status'] != 'ok':
            raise ValueError(f'{lens} C 轨迹无法验收：{metrics}')
        error = np.linalg.norm(pos[ib[b]] - pos[ib[a]], axis=1) - chord
        if not np.isfinite(error).all():
            raise ValueError(f'{lens} C 的一秒位移含非有限值')
        return dict(
            metrics,
            frames=int(len(times)),
            map_position_fraction=solution.evidence.get('localization_fraction'),
            map_scale=placement['scale'],
            chord_1s_rmse_mm=1000 * float(np.sqrt(np.mean(error**2))),
            chords=len(a),
            map_fusion=compare_map_and_fusion(ref, times, raw.indices, placed.T_reference_camera[:, :3, 3], pos),
        )

    scores = {}
    for name, ext in [('measured', np.linalg.inv(imu_from_camera(measured_lens))), ('candidate', candidate)]:
        placement = mapping.metric_alignment(
            raw, ext, imu, bias, fp.gravity_m_s2, map_parameters, fusion_parameters=fp
        )
        scores[name] = replay(ext, placement, fp)
        if name == 'measured' and motion_noise is not None:
            trials = {}
            scores['map_fusion_trials'] = trials
            weighted = replace(fp, **motion_noise)
            try:
                scale = estimate_scale(raw, imu_t, imu, ext, bias, fp, map_parameters, placement)
                visual_placement = dict(placement, scale=scale)
            except (ValueError, RuntimeError) as error:
                visual_placement = None
                trials.update(visual_scale=dict(error=str(error)), combined=dict(error=str(error)))
            for case, used, graph in [
                ('B_noise', placement, weighted),
                ('visual_scale', visual_placement, fp),
                ('combined', visual_placement, weighted),
            ]:
                if used is None:
                    continue
                try:
                    trials[case] = replay(ext, used, graph)
                except (ValueError, RuntimeError) as error:
                    trials[case] = dict(error=str(error))
    return scores
