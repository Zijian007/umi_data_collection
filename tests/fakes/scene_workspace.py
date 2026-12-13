"""Pure context-manager workspaces and synthetic fixtures for scene, perception and reconstruction tests."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tests.fakes.collection_defaults import defaults_document, patched_defaults
from tests.fakes.registry import SAMPLE_CAMERA_JSON, v2_calibration_bundle, write_kit as write_kit_fixture
from tests.fakes.trajectory import FakeEngines
from umi.config.reconstruction import load_reconstruction
from umi.core.arms import ARMS
from umi.core.geometry import imu_from_camera, resample_pose_series
from umi.devices import calibration_assets, camera_selection as selection, registry
from umi.devices.camera_selection import CalibratedCamera
from umi.infra import provenance as artifact_identity
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.perception.orb.slam import MapAtlas, OrbEngine
from umi.perception.poster import detection as poster_detection, geometry as poster_geometry, layout as poster_layout
from umi.perception.video.lens import LensSettings, LensVideo
from umi.perception.video.recording import RecordingData, RecordingPaths
from umi.reconstruction.backend_result import FusedTrajectory
from umi.reconstruction.backends import PosterVioQualityError
from umi.reconstruction.backends import poster_independent as independent_reconstruction
from umi.reconstruction.backends import poster_vio
from umi.reconstruction.backends.poster_vio import assets as vio_assets
from umi.reconstruction.estimation.fixed_map import fusion, geometry, poster as fusion_poster
from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations
from umi.reconstruction.local_orb import attempts as local_runtime
from umi.reconstruction.prepare_recording import PreparedRecording
from umi.solve import schedule as workflow
from umi.solve.collection import batch as batch_inputs, ingest, kit as kit_inputs, resolve as scene_inputs
from umi.solve.take import backend_inputs
from umi.solve.take.inputs import detections as measurements, preflight as recording_checks
from umi.solve.take.inputs.prepare import EpisodeInputs
from umi.solve.maps import build as map_build
from umi.store import layout


def scene_motion(phase: float = 0., baseline: float = 0.):
    t = np.arange(0, 8.001, .002)
    absolute = t + phase
    rotation = Rotation.from_euler('xyz', np.column_stack([
        .45 * np.sin(1.1 * absolute), .35 * np.cos(1.3 * absolute), .4 * np.sin(.8 * absolute)]))
    gyro = np.vstack([(rotation[:-1].inv() * rotation[1:]).as_rotvec() / .002, [0, 0, 0]])
    position = np.column_stack([3 + baseline + .4 * np.sin(1.2 * absolute),
                                -2 + .3 * np.sin(1.7 * absolute + .3),
                                1 + .2 * np.cos(.9 * absolute)])
    acceleration = np.column_stack([-.4 * 1.2**2 * np.sin(1.2 * absolute),
                                    -.3 * 1.7**2 * np.sin(1.7 * absolute + .3),
                                    -.2 * .9**2 * np.cos(.9 * absolute)])
    acc = rotation.inv().apply(acceleration - np.array([0, 0, -9.81]))
    imu = np.column_stack([t, gyro, acc])
    selected = np.arange(50, len(t) - 50, 25)
    poses = np.tile(np.eye(4), (len(selected), 1, 1))
    poses[:, :3, :3], poses[:, :3, 3] = rotation[selected].as_matrix(), position[selected]
    return t[selected], poses, imu


class SceneWorkflowWorkspace:
    """Isolated temp workspace with fake ORB/engines and valid synthetic camera/batch assets."""

    def __init__(self) -> None:
        self._stack = ExitStack()
        self.root = Path(self._stack.enter_context(tempfile.TemporaryDirectory()))
        preferences = defaults_document()
        preferences['sync']['mode'] = 'assumed_simultaneous'
        self._stack.enter_context(patched_defaults(self.root, preferences))
        self._stack.enter_context(patch.object(kit_inputs, 'KITS', self.root / 'kits'))
        self.source = self.root / 'source'
        self.source.mkdir()
        self.scene_path = self.root / 'lab/seed/collection.yaml'
        self.recording_paths = {arm: self.source / (arm + '.insv') for arm in ARMS}
        for arm, video in self.recording_paths.items():
            video.write_bytes(arm.encode())
        self.device_pins = {
            f'SERIAL_{arm}': dict(calibration='test', gripper=dict(flange_camera=str(self.source / arm / 'flange_camera.json')))
            for arm in ARMS
        }
        self._stack.enter_context(patch.object(registry, 'current_camera', side_effect=lambda serial, **kwargs: dict(
            serial=serial, **{k: v for k, v in self.device_pins.get(serial, {'calibration': 'test'}).items() if k != 'gripper'}
        )))
        write_yaml(self.scene_path, dict(
            schema_version=3,
            processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(kit='test_kit', arms=['left', 'right'], description='test'),
        ))
        self.scene = scene_inputs.read_scene(self.scene_path)
        kit = self.write_kit('test_kit', {arm: dict(serial='SERIAL_' + arm, **self.device_pins['SERIAL_' + arm]) for arm in ARMS})
        self.batch_root = self.scene.root / '20261025_001'
        write_yaml(self.batch_root / 'collection.yaml', dict(
            schema_version=3,
            processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(description='test', kit='test_kit', arms=['left', 'right']),
        ))
        self.session_path = self.batch_root / '.pipeline/manifest.yaml'
        mapping_reference = dict(self.ref('left'), **{k: v for k, v in kit['arms']['left'].items() if k != 'serial'})
        write_yaml(self.session_path, dict(
            schema_version=6, collection='collection.yaml',
            mapping=dict(left=mapping_reference),
            map=dict(version='pending', manifest_sha256='0' * 64), kit=kit,
        ))
        self.scene = batch_inputs.read_batch(self.session_path).scene
        self.task_root = self.batch_root / 'take_001'
        self.task_root.mkdir()
        self.episode_path = self.batch_root / '.pipeline/takes/take_001/take.yaml'
        write_yaml(self.episode_path, dict(schema_version=5, recordings={arm: self.ref(arm) for arm in self.recording_paths}))
        self.rear_files: dict = {}
        self.cameras: dict = {}
        self.prepared_recordings: dict = {}
        self.raw: dict = {}
        self.scene_overrides = None
        for arm in ARMS:
            asset_dir = self.source / arm
            asset_dir.mkdir()
            front = json.loads(SAMPLE_CAMERA_JSON.read_text())
            data = front.get('value0') or front
            data['T_imu_cam'] = [dict(px=0., py=0., pz=0., qx=0., qy=0., qz=0., qw=1.)]
            data['cam_time_offset_ns'] = 0
            write_json(asset_dir / 'front.json', front)
            write_json(asset_dir / 'flange_camera.json', dict(
                units='metres',
                camera_serial='SERIAL_' + arm,
                camera_lens='front',
                T_camera_flange=dict(R_rows=np.eye(3).tolist(), t_m=[0., 0., 0.]),
                T_flange_camera=dict(R_rows=np.eye(3).tolist(), t_m=[0., 0., 0.]),
                status='test',
            ))
            (asset_dir / 'mask.png').write_bytes(b'mask')
            assets = selection.CalibrationAssets(asset_dir / 'front.json', asset_dir / 'flange_camera.json', asset_dir / 'mask.png')
            selected = selection.SelectedCalibration(
                assets, asset_dir, 'calib-' + arm, 'SERIAL_' + arm,
                'registry', 'scene_registry', 'active', 0,
                geometry=json.loads(assets.flange_camera.read_text()),
            )
            camera = CalibratedCamera(
                'SERIAL_' + arm, selected,
                dict(front=calibration_assets.read_basalt(assets.camera_json)),
                dict(front=assets.camera_json, flange_camera=assets.flange_camera, mask=assets.front_mask),
            )
            self.cameras[self.recording_paths[arm]] = camera
            times, poses, imu = scene_motion(baseline=.6 if arm == 'right' else 0.)
            raw = poses.copy()
            raw[:, :3, 3] /= 2.3
            self.raw[arm] = geometry.VisualObservations(times, raw, np.arange(len(times)), 'visual_map')
            encoded = asset_dir / 'front.mp4'
            encoded.write_bytes(b'video-' + arm.encode())
            self.prepared_recordings[self.recording_paths[arm]] = PreparedRecording(
                camera, RecordingPaths(asset_dir),
                LensSettings({}, asset_dir / 'settings.yaml', assets.front_mask, asset_dir / 'settings.yaml'),
                self.scene.parameters, len(times),
                (LensVideo('front', encoded, asset_dir / 'settings.yaml', None),), times, imu,
                RecordingData({}, asset_dir / 'imu.csv'),
            )
        for p in (
            patch('umi.devices.registry.rear_path', side_effect=lambda serial, version: self.rear_files[serial]),
            patch('umi.devices.registry.pin', side_effect=lambda serial: dict(calibration='test')),
            patch('umi.solve.take.inputs.preflight.check_episode', return_value=recording_checks.EpisodeCheckReport(passed=True)),
            patch('umi.solve.take.inputs.prepare.select_camera', side_effect=self.select_camera),
            patch('umi.solve.take.run.validate_engines', return_value=OrbEngine(self.root, self.root)),
            patch('umi.solve.take.routing.validate_engines', return_value=OrbEngine(self.root, self.root)),
            patch('umi.solve.maps.build.validate_engines', return_value=OrbEngine(self.root, self.root)),
            patch('umi.solve.take.inputs.prepare.prepare_recording', side_effect=lambda video, camera, *args, **kwargs: replace(self.prepared_recordings[video], camera=camera)),
            patch('umi.reconstruction.orb_mapping.build', side_effect=self.build),
            patch('umi.reconstruction.orb_mapping.atlas_candidates', side_effect=lambda rec, lens, *args, **kwargs: iter([(0, self.observations(rec, lens))])),
            patch('umi.reconstruction.orb_mapping.localize', side_effect=lambda rec, lens, *args, **kwargs: self.observations(rec, lens)),
            patch('umi.reconstruction.orb_mapping.export_map', return_value=dict(
                index=0, id=0, points=[[0., 0., 0.]], point_count=1,
                keyframes=[], bounds=None, coordinates='trajectory',
                alignment=dict(status='aligned', scale=2.3, rotation=np.eye(3).tolist(), translation=[0., 0., 0.], rmse_m=0., source='fixed_scene'),
            )),
        ):
            self._stack.enter_context(p)

    def __enter__(self) -> SceneWorkflowWorkspace:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()

    def select_camera(self, video, scene):
        from umi.devices.gripper_assets import read_flange_camera_geometry
        camera = self.cameras[video]
        return replace(camera, selected=replace(camera.selected, geometry=read_flange_camera_geometry(camera.files['flange_camera'])))

    def ref(self, arm: str) -> dict:
        video = self.recording_paths[arm]
        return dict(path=str(video), serial='SERIAL_' + arm, sha256=artifact_identity.file_hash(video))

    def write_kit(self, name: str, arms: dict) -> dict:
        canonical = {
            arm: dict(
                serial=binding['serial'],
                intrinsics=dict(binding.get('intrinsics') or dict(front='measured', rear='factory')),
                gripper=dict(binding['gripper']),
            )
            for arm, binding in arms.items()
            if arm in ARMS
        }
        return write_kit_fixture(name, canonical)

    def build_scene(self, *, bind: bool = False, **kwargs) -> dict:
        self.scene = batch_inputs.read_batch(self.session_path, overrides=self.scene_overrides).scene
        built = map_build.build_version(self.scene, **kwargs)
        if built['status'] != 'planned':
            data = read_yaml(layout.manifest(self.session_path, 'manifest.yaml'))
            if bind or data['map']['version'] == 'pending':
                directory = self.scene.map_root / 'versions' / built['version']
                data['map'] = dict(version=built['version'], manifest_sha256=artifact_identity.file_hash(directory / 'manifest.json'))
                write_yaml(layout.manifest(self.session_path, 'manifest.yaml'), data)
        return built

    def bound_map_version(self) -> str | None:
        version = read_yaml(self.session_path)['map']['version']
        return version if (self.scene.map_root / 'versions' / version).is_dir() else None

    def build(self, recording, lens, directory, **kwargs):
        directory.mkdir(parents=True)
        archive = directory / 'map.osa'
        archive.write_bytes(b'ORB atlas')
        return MapAtlas(recording.lens_video(lens), archive)

    def observations(self, recording, lens):
        arm = 'left' if recording.camera.serial.endswith('left') else 'right'
        obs = self.raw[arm]
        if lens == 'front':
            return obs
        metric = obs.T_reference_camera.copy()
        metric[:, :3, 3] *= 2.3
        rear = metric @ imu_from_camera(recording.camera.measurements['rear'])
        rear[:, :3, 3] /= 2.3
        return geometry.VisualObservations(obs.imu_times_s, rear, obs.indices, 'visual_map')

    def single_arm_episode(self) -> None:
        document = read_yaml(self.episode_path)
        document['recordings'] = {'right': self.ref('right')}
        collection = read_yaml(self.batch_root / 'collection.yaml')
        collection.setdefault('processing', {}).setdefault('takes', {})['take_001'] = dict(arms=['right'])
        write_yaml(self.batch_root / 'collection.yaml', collection)
        write_yaml(self.episode_path, document)

    def local_fusion_result(self) -> FusedTrajectory:
        times, poses, _ = scene_motion(baseline=.6)
        tracked = np.ones(len(times), dtype=bool)
        return FusedTrajectory(poses, tracked, tracked.copy(), dict(
            mode='independent', localization_fraction=1., maximum_visual_gap_s=0., actual_error='not_measured',
        ))


class ProcessingWorkspace:
    """Isolated workspace with a staged ``prepared/`` batch and fake INSV scanner."""

    def __init__(self) -> None:
        self._stack = ExitStack()
        self.f = self._stack.enter_context(SceneWorkflowWorkspace())
        for override in (
            patch.object(registry, 'get', return_value={}),
            patch.object(registry, 'read_insv_serial', side_effect=lambda path: 'SERIAL_' + Path(path).read_text().split('_')[0]),
        ):
            self._stack.enter_context(override)
        write_kit_fixture('rig', {
            arm: dict(serial=serial, intrinsics=dict(front='measured', rear='factory'), gripper=dict(flange_camera='flange_camera.json'))
            for arm, serial in dict(left='SERIAL_left', right='SERIAL_right').items()
        })
        self.batch = self.f.scene.root / 'prepared'
        write_yaml(self.batch / 'collection.yaml', dict(
            schema_version=3,
            processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(description='test', kit='rig', arms=['left', 'right']),
        ))
        mapping = self.batch / 'mapping/map.INSV'
        mapping.parent.mkdir()
        mapping.write_text('left_mapping')
        self.bind_fake_video(mapping, 'left')
        self.infos = []
        for arm in ('left', 'right'):
            path = self.batch / 'take_001' / arm / 'VID.insv'
            path.parent.mkdir(parents=True)
            path.write_text(arm)
            self.bind_fake_video(path, arm)
            self.infos.append(ingest.RecordingMetadata(path, 'SERIAL_' + arm, artifact_identity.file_hash(path), None, 8.))
        self._stack.enter_context(patch.object(
            ingest, 'scan_raw_videos',
            side_effect=lambda sources: ([item for item in self.infos if item.path.exists()], []),
        ))

    def __enter__(self) -> ProcessingWorkspace:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()

    def bind_fake_video(self, path: Path, arm: str) -> None:
        original = self.f.recording_paths[arm]
        self.f.cameras[path] = self.f.cameras[original]
        self.f.prepared_recordings[path] = self.f.prepared_recordings[original]


class RegistryVersionWorkspace:
    """Isolated device registry + kits workspace seeded with CAMERA_A."""

    def __init__(self) -> None:
        self._stack = ExitStack()
        self.root = Path(self._stack.enter_context(tempfile.TemporaryDirectory()))
        self._stack.enter_context(patch.object(kit_inputs, 'KITS', self.root / 'kits'))
        target = self.root / 'registry'
        write_json(target / 'index.json', dict(kind='umi_device_registry', version=3, devices={}))
        self._stack.enter_context(patch.multiple(
            registry, ROOT=target, INDEX=target / 'index.json', CAMERAS=target / 'cameras',
        ))
        self.bundle = v2_calibration_bundle(self.root / 'first')
        registry.register('CAMERA_A', self.bundle)

    def __enter__(self) -> RegistryVersionWorkspace:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()


class SceneFallbackWorkspace:
    """Isolated local-fallback adapter workspace with FakeEngines."""

    def __init__(self) -> None:
        from umi.reconstruction.backends.scene_map import task as scene_reconstruction
        self._scene_reconstruction = scene_reconstruction
        self._stack = ExitStack()
        self.root = Path(self._stack.enter_context(tempfile.TemporaryDirectory()))
        self.engines = FakeEngines(self.root)
        self.paths = RecordingPaths(self.root / 'prepared')
        self.engines.write_dataset(self.paths.dataset)
        (self.paths.dataset / 'extract_manifest.json').write_text(json.dumps(dict(source=dict(name='right.insv'))))
        self.video = self.root / 'prepared-front.mp4'
        self.video.write_bytes(b'prepared video')
        self.camera = self.root / 'frozen-front.json'
        self.camera.write_bytes(SAMPLE_CAMERA_JSON.read_bytes())
        configuration = load_reconstruction()
        self.episode = SimpleNamespace(
            expected_arms=('right',), recordings={'right': self.root / 'right.insv'},
            scene=SimpleNamespace(parameters=configuration, tag_layout=None, environment_tag_detection=False),
        )
        times = np.loadtxt(self.paths.dataset / 'mav0/cam0/data.csv', delimiter=',', usecols=0) / 1e9 - 1
        self.recording = PreparedRecording(
            SimpleNamespace(files={'front': self.camera, 'mask': selection.DEFAULT_FRONT_MASK},
                            measurements={'rear': {'intrinsics_source': 'measured'}}, factory_rear=None),
            self.paths, LensSettings(self.engines.environment, self.root / 'scene-settings.yaml',
                                     selection.DEFAULT_FRONT_MASK, self.root / 'scene-settings.yaml'),
            configuration, len(times),
            (LensVideo('front', self.video, self.root / 'scene-settings.yaml', None),),
            times, np.empty((0, 7)),
            RecordingData(dict(source=dict(name='right.insv')), self.paths.dataset / 'mav0/imu0/data.csv'),
        )
        for mocked in (
            patch.dict(os.environ, self.engines.environment),
            *self.engines.patches(),
            patch.object(local_runtime.console, 'write'),
        ):
            self._stack.enter_context(mocked)

    def __enter__(self) -> SceneFallbackWorkspace:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()

    def run_fallback(self):
        scene = self.episode.scene
        options = scene.parameters
        request = self._scene_reconstruction.SceneMapInput(
            'take', 'scene', 'batch', self.episode.expected_arms, {'right': self.recording},
            self.episode.recordings, {}, {}, scene.tag_layout if scene.environment_tag_detection else None,
            options.scene_map, options, self.root, self.root / 'cache', local_runtime.console,
        )
        return self._scene_reconstruction.reconstruct_local_fallback(
            request, 'right', self.recording, self.root / 'independent',
        )


def poster_layout_fixture(markers) -> np.ndarray:
    image = np.full((1920, 1920), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    for tag_id, x, y in markers:
        image[y:y + 120, x:x + 120] = cv2.aruco.generateImageMarker(dictionary, tag_id, 120)
    return image


def poster_recording(path: Path, rear: np.ndarray, *, front: np.ndarray | None = None, count: int = 4) -> None:
    frame_image = np.concatenate([rear, front if front is not None else np.full_like(rear, 255)], axis=1)
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('ffv1', rate=Fraction(60000, 1001))
        stream.width, stream.height, stream.pix_fmt = 3840, 1920, 'gray'
        for i in range(count):
            frame = av.VideoFrame.from_ndarray(frame_image, format='gray')
            frame.pts, frame.time_base = i + 60, Fraction(1001, 60000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def poster_pose(rotation=(0., 0., 0.), translation=(0., 0., 0.)) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
    result[:3, 3] = translation
    return result


def make_poster_inputs(arm, baseline, times, imu, observations, T_cam_imu,
                       trajectory_parameters, parameters, detections, board, measured, front_time_offset_ns=0):
    return fusion_poster.FixedMapPosterInputs(
        arm, baseline, times, imu, observations, T_cam_imu,
        trajectory_parameters.fusion, trajectory_parameters.zupt,
        parameters, detections, board, measured, front_time_offset_ns,
    )


def poster_fusion_fixture():
    times = np.linspace(.1, 1.9, 31)
    truth = np.tile(np.eye(4), (len(times), 1, 1))
    truth[:, 0, 3] = .12 * times
    imu_t = np.linspace(0., 2., 1001)
    imu = np.column_stack((imu_t, np.zeros((len(imu_t), 5)), np.full(len(imu_t), 9.81)))
    visual = truth.copy()
    visual[:, 1, 3] += .018 * np.sin(times * 4)
    obs = {'front': VisualObservations(times, visual, np.arange(len(times)), 'scene')}
    extrinsics = {'front': np.eye(4), 'rear': poster_pose((.12, -.08, .05), (.04, -.03, .02))}
    measured = dict(camera_type='kb4', resolution=[1920, 1920], fx=520., fy=525., cx=960., cy=960.,
                    k=[.01, -.001, .0001, -.00001], cam_time_offset_ns=13000000)
    model = poster_pose_camera_model(measured)
    board = poster_layout.load()
    board_pose = poster_pose((.12, .07, -.04), (-.5, -.65, 2.1))
    rear_times = times[1:-1:2] + .013
    ids = np.array([i for j in range(len(rear_times)) for i in ((12, 48, 88) if j % 2 else (18, 42, 82))])
    samples = np.repeat(np.arange(len(rear_times)), 3)
    points = np.array([board.corners_m[i] for i in ids])
    cameras = resample_pose_series(times, truth, rear_times[samples]) @ np.linalg.inv(extrinsics['rear'])
    pixels, _ = poster_pose_project(board_pose, cameras, points, model)
    sides = np.linalg.norm(pixels - np.roll(pixels, -1, axis=1), axis=2).min(axis=1)
    detections = poster_detection.TagObservations(
        np.arange(len(rear_times)) * 2, rear_times - .013, samples, ids, pixels,
        sides, np.ones(len(ids), bool), np.ones(len(ids), bool),
        np.zeros(len(rear_times), int), np.zeros(len(rear_times), int),
    )
    parameters = load_reconstruction(None).with_overrides({'scene_map.poster.tag_fusion_enabled': True})
    trajectory = load_reconstruction(None).with_overrides({'zupt.enabled': False})
    baseline = fusion.fuse(times, imu, obs, extrinsics, trajectory.fusion, trajectory.zupt, parameters)
    return baseline, times, imu, obs, extrinsics, trajectory, parameters, detections, board, measured, truth, board_pose


def poster_pose_camera_model(measured):
    return poster_geometry.camera_model(measured)


def poster_pose_project(board_pose, cameras, points, model):
    return poster_geometry.project_observations(board_pose, cameras, points, model)


def independent_poster_fixture(tag_ids=(12, 48, 88)):
    from umi.reconstruction.estimation.fusion import poster as fusion_poster_models
    from umi.reconstruction.estimation.fusion.models import FusionInputs

    times, truth, imu = scene_motion()
    parameters = load_reconstruction(None).with_overrides({'solver.node_stride': 3})
    camera = dict(camera_type='kb4', resolution=[1920, 1920], fx=520., fy=525., cx=960., cy=960.,
                  k=[.01, -.001, .0001, -.00001], q_xyzw=[0., 0., 0., 1.], p=[0., 0., 0.], cam_time_offset_ns=17000000)
    T_imu_rear = poster_pose((.12, -.08, .05), (.04, -.03, .02))
    rear = dict(camera, q_xyzw=Rotation.from_matrix(T_imu_rear[:3, :3]).as_quat().tolist(),
                p=T_imu_rear[:3, 3].tolist(), cam_time_offset_ns=30000000)
    noisy = truth.copy()
    noisy[:, 1, 3] += .008 * np.sin(times * 3)
    observations = {k: (p[:3, 3] / 2.3, p[:3, :3]) for k, p in enumerate(noisy)}
    board = poster_layout.load()
    board_pose = poster_pose((.1, .08, 0.), (2.5, -2.7, 3.5))
    rear_times = times[1:-1:3] + .013
    sample = np.repeat(np.arange(len(rear_times)), len(tag_ids))
    ids = np.tile(tag_ids, len(rear_times))
    points = np.array([board.corners_m[i] for i in ids])
    cameras = resample_pose_series(times, truth, rear_times[sample]) @ T_imu_rear
    pixels, _ = poster_geometry.project_observations(board_pose, cameras, points, poster_geometry.camera_model(rear))
    side = np.linalg.norm(pixels - np.roll(pixels, -1, axis=1), axis=2).min(axis=1)
    detection = poster_detection.TagObservations(
        np.arange(len(rear_times)) * 6, rear_times - .013, sample, ids, pixels, side,
        np.ones(len(ids), bool), np.ones(len(ids), bool),
        np.zeros(len(rear_times), int), np.zeros(len(rear_times), int),
    )
    inputs = FusionInputs(
        dict(front=observations, rear={}), dict(front={}, rear={}), imu, times, camera,
        T_imu_rear[:3, :3], np.linalg.inv(T_imu_rear)[:3, 3],
        fusion_poster_models.FusionPosterInputs(board, detection, rear),
    )
    return inputs, parameters


class PosterIndependentWorkspace:
    """Isolated workspace for poster_independent episode routing/workflow checks."""

    def __init__(self) -> None:
        self._stack = ExitStack()
        self.helper = self._stack.enter_context(SceneWorkflowWorkspace())
        self._stack.enter_context(patch.object(measurements, 'prepare_detections', return_value=None))

    def __enter__(self) -> PosterIndependentWorkspace:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()

    def configure(self, mode: str = 'poster_independent', *, confirmed: bool = False) -> None:
        h = self.helper
        collection = h.batch_root / 'collection.yaml'
        doc = read_yaml(collection)
        processing = doc.setdefault('processing', {})
        processing['backend'] = dict(mode=mode, scene_map=dict(poster_constraint='joint'))
        if mode == 'auto':
            processing['backend']['auto_order'] = ['scene_map', 'poster_vio', 'poster_independent']
        processing['poster'] = dict(layout=str(poster_layout.DEFAULT_LAYOUT), detection=True)
        processing['takes'] = dict(take_001=dict(instruction='move both grippers', arms=['left', 'right'], sync=dict(
            mode='manual', offsets_s=dict(left=0., right=0.), confirmed=confirmed,
            note='fixture common clock' if confirmed else '')))
        write_yaml(collection, doc)
        for video, camera in list(h.cameras.items()):
            h.cameras[video] = replace(
                camera,
                files=dict(camera.files, rear=camera.files['front']),
                measurements=dict(camera.measurements, rear=camera.measurements['front']),
            )

    def solved(self, inputs, arm, directory, *, poster_detection=None):
        recording = inputs.recordings[arm]
        raw = self.helper.raw[arm].T_reference_camera.copy()
        raw[:, :3, 3] *= 2.3
        return FusedTrajectory(raw, np.ones(len(raw), bool), np.ones(len(raw), bool), dict(
            mode='poster_independent', scene_map_priors_used=False,
            localization_fraction=1., maximum_visual_gap_s=0.,
            independent=dict(gravity_output_m_s2=[0., 0., -9.81]),
            environment_poster=dict(
                status='fused', layout=poster_layout.load().record(),
                observation_video_times_s=recording.video_times_s.tolist(),
                position_support_video_times_s=recording.video_times_s.tolist(),
            ),
        ))

    def run_poster(self):
        with patch.object(independent_reconstruction, 'reconstruct_with_poster', side_effect=self.solved), \
                patch.object(poster_vio, 'execute_task', side_effect=PosterVioQualityError('too few tags')):
            return workflow.run_episode(self.helper.episode_path)


def vio_input(task, *, prepare_detections: bool = True):
    inputs = backend_inputs.vio_input(task)
    if not prepare_detections:
        return inputs
    snapshots = measurements.prepare_detection_group(task, inputs.arms, parallel=True)
    return replace(inputs, detections=dict(zip(inputs.arms, snapshots)))


class PosterVioWorkspace:
    """Isolated bimanual poster_vio workflow workspace with synthetic observations."""

    def __init__(self) -> None:
        self._stack = ExitStack()
        self.data = poster_fusion_fixture()
        self.root = Path(self._stack.enter_context(tempfile.TemporaryDirectory()))
        _, times, imu, _, extrinsics, trajectory, parameters, detections, board, measured, truth, board_pose = self.data
        board_pose = board_pose.copy()
        board_pose[2, 3] = 1.0
        self.truth, self.board_pose = truth, board_pose
        self.trajectory = trajectory
        self.detections: dict = {}
        recordings, paths = {}, {}
        for arm in ('left', 'right'):
            ext = extrinsics['rear'].copy()
            if arm == 'right':
                ext[:3, :3] = Rotation.from_euler('xyz', [.05, .03, -.02]).as_matrix() @ ext[:3, :3]
                ext[:3, 3] += [.02, -.01, .01]
            imu_camera = np.linalg.inv(ext)
            rear = dict(measured, q_xyzw=Rotation.from_matrix(imu_camera[:3, :3]).as_quat().tolist(),
                        p=imu_camera[:3, 3].tolist())
            front_pose = imu_camera.copy()
            front_pose[:3, :3] = front_pose[:3, :3] @ Rotation.from_rotvec([0., np.pi, 0.]).as_matrix()
            front_pose[:3, 3] += [.06, .01, -.02]
            front = dict(rear, cam_time_offset_ns=23000000, fx=480., fy=490.,
                         q_xyzw=Rotation.from_matrix(front_pose[:3, :3]).as_quat().tolist(),
                         p=front_pose[:3, 3].tolist())
            mask = self.root / f'{arm}_mask.png'
            cv2.imwrite(str(mask), np.zeros((1920, 1920), dtype=np.uint8))
            camera = SimpleNamespace(
                measurements=dict(front=front, rear=rear),
                asset_hashes={'rear': arm + '-sha'}, files={'mask': mask}, base_tag=None,
            )
            recordings[arm] = SimpleNamespace(
                camera=camera, video_times_s=times, full_video_times_s=None,
                source_frame_start=0, imu=imu.copy(),
            )
            body = self.poses(arm, detections.imu_times_s(rear['cam_time_offset_ns']))
            points = np.array([board.corners_m[int(tag)] for tag in detections.tag_ids])
            pixels, _ = poster_geometry.project_observations(
                board_pose, body @ np.linalg.inv(ext), points, poster_geometry.camera_model(rear),
            )
            self.detections[arm] = replace(detections, corners_half_px=pixels)
            paths[arm] = self.root / f'{arm}.insv'
            paths[arm].write_bytes(arm.encode())
        parameters = parameters.with_overrides({'poster_vio.frontend.use_front_natural': True})
        scene = SimpleNamespace(
            parameters=parameters, trajectory=SimpleNamespace(values=trajectory),
            environment_tag_detection=True, tag_layout=poster_layout.DEFAULT_LAYOUT,
            name='fixture', reconstruction_mode='poster_vio', poster_vio_base_tag_enabled=True,
        )
        episode = SimpleNamespace(
            root=self.root / 'take_001', scene=scene, expected_arms=('left', 'right'),
            recordings=paths, recording_refs={arm: dict(sha256=arm) for arm in paths},
            session=SimpleNamespace(name='batch'),
        )
        self.inputs = EpisodeInputs(
            episode, recordings, dict(left=0., right=.12), self.root / 'run',
            None, None, SimpleNamespace(write=lambda *a, **k: None),
        )
        self.inputs.directory.mkdir()
        self.patch_prepare = patch.object(measurements, 'prepare_detections', side_effect=self.prepare_detections)
        self.patch_detection = patch.object(poster_detection, 'cached', side_effect=self.detect)
        self.patch_frontend = patch.object(vio_assets, 'track_cameras', return_value={'front': (), 'rear': ()})
        for patched in (self.patch_prepare, self.patch_detection, self.patch_frontend):
            self._stack.enter_context(patched)

    def __enter__(self) -> PosterVioWorkspace:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()

    def poses(self, arm: str, times: np.ndarray) -> np.ndarray:
        poses = np.tile(np.eye(4), (len(times), 1, 1))
        poses[:, 0, 3] = .12 * times if arm == 'left' else .3 - .08 * times
        return poses

    def prepare_detections(self, episode, arm, recording, **kwargs):
        cache = layout.metadata(episode.root, 'cache/environment_tags') / arm
        report = self.detect(episode.recordings[arm], cache)
        board = poster_layout.load(episode.scene.tag_layout)
        return poster_detection.DetectionSnapshot(cache, board, self.detections[arm], report)

    def detect(self, video, cache, *args, **kwargs):
        observations = self.detections[video.stem]
        cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache / 'observations.npz', **observations.__dict__)
        return {}

    def feature_tracks(self, video, streams, **kwargs):
        result = {}
        for stream in streams:
            nodes = stream.node_indices[::3]
            offset = self.inputs.recordings[video.stem].camera.measurements[stream.camera]['cam_time_offset_ns'] / 1e9
            true_poses = np.linalg.inv(self.board_pose) @ self.poses(video.stem, stream.video_times_s[::3] + offset)
            cameras = true_poses @ np.linalg.inv(stream.camera_from_imu)
            tracks = []
            for track_id in range(3):
                point = cameras[0, :3, :3] @ [.1 * track_id, .1, 1.3] + cameras[0, :3, 3]
                in_camera = np.einsum('nji,nj->ni', cameras[:, :3, :3], point - cameras[:, :3, 3])
                tracks.append(dict(track_id=track_id, node_indices=nodes,
                                   pixels=stream.model.project(in_camera), initial_point_m=point, camera=stream.camera))
            result[stream.camera] = tuple(tracks)
        return result


def dark_markers(tags: tuple[int, ...], *, size=(24, 14), sigma: float = .4, positions=(20, 120, 220)) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    gray = np.full((240, 320), 8, np.uint8)
    width, height = size
    for tag, left in zip(tags, positions):
        marker = cv2.aruco.generateImageMarker(dictionary, tag, 96)
        patch_img = np.pad(marker, 16, constant_values=255)
        patch_img = np.rint(patch_img.astype(float) * 17 / 255 + 8).astype(np.uint8)
        patch_img = cv2.resize(patch_img, size, interpolation=cv2.INTER_AREA)
        patch_img = cv2.GaussianBlur(patch_img, (0, 0), sigma)
        gray[100:100 + height, left:left + width] = patch_img
    return gray


def bright_markers(positions: tuple[tuple[int, int, int], ...], *, shape=(1200, 1600)) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    gray = np.full(shape, 255, np.uint8)
    for tag, left, top in positions:
        gray[top:top + 40, left:left + 40] = cv2.aruco.generateImageMarker(dictionary, tag, 40)
    return gray
