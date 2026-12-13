"""Pure workspace and synthetic-fixture helpers for calibration tests."""

from __future__ import annotations

import json
import tempfile
from argparse import Namespace
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from tests.fakes.registry import SAMPLE_CAMERA_JSON
from umi.calibration.pipeline import board_detection, recordings as calibration_recordings, runtime as calibration_runtime
from umi.calibration.solve import basalt, board_pnp
from umi.calibration.validation import trajectory as trajectory_validation
from umi.devices import calibration_assets, registry
from umi.devices.x3 import factory_geometry as optical
from umi.infra import provenance as artifact_identity
from umi.infra.files import write_json


def sample_trajectory(ate: float = 5.0, scale: float = 1.0) -> dict:
    return dict(status='ok', ate_se3_rmse_mm=ate, scale_board_over_trajectory=scale,
                board_frames=150, board_extent_m=0.2)


def sample_mei_offset() -> str:
    first = [1.94817, 4625., 4624., 2970., 2990., 1., 2., 90., 0., 0., 0.,
             .39, 1.24, -3.86, -.0001, -.002, 11904., 5952., 71.]
    second = first.copy()
    second[3] += 5952
    second[8:11] = [.001, -.0001, -.026]
    return '_'.join(map(str, [2., *first, *second, 199424.]))


def native_mei() -> dict:
    data = optical.parse_offset(sample_mei_offset())
    data.update(serial='camera', firmware='test', camera_model='Insta360 X3')
    return data


def factory_bundle(root: Path, *, source: str = 'factory', lens: str = 'front') -> Path:
    raw = json.loads(SAMPLE_CAMERA_JSON.read_text())
    path = root / 'input.json'
    write_json(path, raw)
    camera = calibration_assets.read_basalt(path)
    digest = calibration_assets.optical_hash(camera)
    details = dict(
        camera_serial='camera', lens=lens, lens_index=1 if lens == 'front' else 0,
        b_intrinsics_sha256=digest, geometry=dict(kind='kb4_forward', maximum_ray_angle_degrees=85.),
        native=dict(recordings=dict(B=native_mei())), limits=dict(maximum_recording_ray_difference_deg=.1),
    )
    proof = dict(
        camera_serial='camera', lens=lens, intrinsics_source=source,
        b_intrinsics_sha256=digest, extrinsics_source='measured_with_selected_intrinsics',
        factory_intrinsics=details,
    )
    bundle = root / 'bundle'
    calibration_assets.make_result(path, bundle, provenance=proof)
    return bundle


@contextmanager
def calibration_simulation(root: Path | None = None, *, fail_command=None, fail_recording=None,
                           trajectory=None, mock_install: bool = True):
    """Keep real calibration orchestration, gates and bundle creation; fake slow external solvers/decode."""
    with ExitStack() as stack:
        if root is None:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        folder = root / 'front'
        folder.mkdir(exist_ok=True)
        args = Namespace(
            config=None, dry_run=False, folder=folder,
            a=folder / 'A.insv', b=folder / 'B.insv', c=folder / 'C.insv', d=folder / 'D.insv',
            out=str(root / 'out'), force=False, cores=None, tag_size_mm=24.0, install=False, workers=1,
        )
        for stage in 'ABCD':
            (folder / f'{stage}.insv').write_bytes(f'recording-{stage}'.encode())
        commands = []

        def build(video, destination, **kwargs):
            destination.mkdir(parents=True, exist_ok=True)
            (destination / 'mav0/imu0').mkdir(parents=True, exist_ok=True)
            (destination / 'mav0/imu0/data.csv').write_text('0,0,0,0,0,0,9.81')
            if video.stem == fail_recording:
                raise RuntimeError('unreadable recording')

        def run_calibration_command(command, log, **kwargs):
            command = list(map(str, command))
            commands.append(command)
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a' if kwargs.get('append') else 'w') as stream:
                stream.write('$ ' + ' '.join(command) + '\n')
            if (log.name, kwargs.get('append', False)) == fail_command:
                return 1
            if '--result-path' in command:
                destination = Path(command[command.index('--result-path') + 1])
                (destination / 'calibration.json').write_bytes(SAMPLE_CAMERA_JSON.read_bytes())
                (destination / 'corners.cereal').touch()
            if any('umi.calibration.imu_physical_check' in part for part in command):
                destination = Path(command[command.index('--out') + 1])
                destination.mkdir(exist_ok=True)
                (destination / 'imu_calib_physical_check.json').write_text(json.dumps({
                    'status': 'REPORT_ONLY',
                    'provenance': {
                        'calibration_sha256': artifact_identity.file_hash(Path(command[command.index('--calib') + 1])),
                        'euroc_roots': [command[command.index('--euroc') + 1]],
                        'params': {
                            key: (None if flag is None else cast(command[command.index(flag) + 1]))
                            for key, flag, cast in (
                                ('window_s', '--window-s', float), ('gyro_max_dps', '--gyro-max-dps', float),
                                ('acc_std_max', '--acc-std-max', float), ('min_window_samples', '--min-window-samples', int),
                                ('gravity', '--gravity', float), ('max_gravity_residual', None, float),
                                ('distinct_dir_cos', '--distinct-dir-cos', float),
                                ('minimum_span_fraction', '--min-window-span-fraction', float),
                            )
                        },
                    },
                    'pooled': {
                        'n_windows_qualifying_total': 100,
                        'direction_coverage': {'n_distinct_gravity_directions': 6},
                        'residual_cal_abs_max': 0.1,
                    },
                }))
            return 0

        board = dict(reach_radius_percentile=0.8, coverage_percentile=99.0, coverage_reach_threshold=0.75,
                     board_pose_fraction=1, board_distance_m=[0.3, 0.5],
                     frames_reaching_by_direction=dict(right=10, left=10, down=10, up=10))
        for module, name, value in [
            (calibration_runtime, 'check_environment', True),
            (registry, 'read_insv_serial', 'camera'),
            (calibration_recordings, 'imu_stats', {'gyro_norm_p95_rad_s': 1.0}),
            (basalt, 'last_reprojection', {'corners_per_frame': 50, 'mean_reprojection_px': 0.5, 'rms_reprojection_px': 0.6}),
            (board_pnp, 'measure_board_coverage', board),
            (trajectory_validation, 'trajectory_check', trajectory or sample_trajectory()),
            (board_detection, 'detect_all', dict(n_frames=0, shape=None, dets={}, video_time_s=[])),
        ]:
            stack.enter_context(patch.object(module, name, return_value=value))
        stack.enter_context(patch.object(calibration_runtime, 'run_calibration_command', side_effect=run_calibration_command))
        stack.enter_context(patch.object(calibration_recordings, 'build', side_effect=build))
        install = stack.enter_context(patch('umi.calibration.devices.install', return_value=0)) if mock_install else None
        yield args, commands, install
