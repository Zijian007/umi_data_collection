"""Pure canonical fixture builders for cameras, kits, batches and episodes."""

from copy import deepcopy
import json
import os
import shutil
from pathlib import Path

from umi.devices import calibration_assets
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.infra.provenance import file_hash
from umi.solve.collection import kit as kit_inputs

FIXTURES_DIR = Path(__file__).resolve().parents[1] / 'fixtures'
SAMPLE_CAMERA_JSON = FIXTURES_DIR / 'sample_camera.json'


def v2_calibration_bundle(path: Path) -> Path:
    """Create a schema-v2 bundle fixture for bundle upgrade and tampering checks."""
    path.mkdir(parents=True, exist_ok=True)
    target = path / 'calibration_r1440.json'
    shutil.copyfile(SAMPLE_CAMERA_JSON, target)
    measured = calibration_assets.read_basalt(target)
    write_json(path / 'bundle.json', dict(
        kind='umi_traj_calibration_bundle',
        schema_version=2,
        calibration_sha256=file_hash(target),
        T_imu_cam={'p': measured['p'], 'q_xyzw': measured['q_xyzw']},
        cam_time_offset_ns=measured['cam_time_offset_ns'],
    ))
    return path


def device_record() -> dict:
    measured = calibration_assets.read_basalt(SAMPLE_CAMERA_JSON)
    return dict(
        serial='TEST_CAMERA', status='active', source='user', intrinsics_source='measured',
        dir=str(SAMPLE_CAMERA_JSON.parent), json=str(SAMPLE_CAMERA_JSON),
        id=file_hash(SAMPLE_CAMERA_JSON)[:12],
        measurement=measured, cam_time_offset_ns=measured['cam_time_offset_ns'],
        T_imu_cam={'p': measured['p'], 'q_xyzw': measured['q_xyzw']},
    )


def write_kit(name: str, arms: dict, *, description: str = '') -> dict:
    """Write a canonical kit.yaml fixture without translating legacy fields."""
    arms = deepcopy(arms)
    directory = kit_inputs.KITS / name
    directory.mkdir(parents=True, exist_ok=True)
    raw_flange_names = [
        Path(binding['gripper']['flange_camera']).name
        for binding in arms.values()
        if isinstance(binding.get('gripper'), dict) and binding['gripper'].get('flange_camera')
    ]
    duplicate_rel_targets = len(set(raw_flange_names)) < len(raw_flange_names)
    for arm_name, binding in arms.items():
        orig_flange = (binding.get('gripper') or {}).get('flange_camera')
        for asset, filename in binding['gripper'].items():
            if asset == 'base_tag':
                if isinstance(filename, dict) and filename.get('extrinsic'):
                    ext_source = Path(filename['extrinsic'])
                    if ext_source.is_absolute():
                        filename['extrinsic'] = ext_source.name
                        if ext_source.exists() and ext_source.resolve() != (directory / ext_source.name).resolve():
                            shutil.copyfile(ext_source, directory / ext_source.name)
                continue
            source = Path(filename)
            if asset == 'flange_camera' and duplicate_rel_targets:
                dst_name = f'{arm_name}_{source.name}'
                binding['gripper'][asset] = dst_name
                if source.is_absolute():
                    if source.exists() and source.resolve() != (directory / dst_name).resolve():
                        shutil.copyfile(source, directory / dst_name)
                continue
            if source.is_absolute():
                binding['gripper'][asset] = source.name
                if source.exists() and source.resolve() != (directory / source.name).resolve():
                    shutil.copyfile(source, directory / source.name)
        flange = directory / binding['gripper']['flange_camera']
        source_fc = Path(orig_flange) if orig_flange else None
        if not flange.exists() or (source_fc is not None and not source_fc.is_absolute() and flange.name.endswith('flange_camera.json')):
            flange.parent.mkdir(parents=True, exist_ok=True)
            doc = json.loads((FIXTURES_DIR / 'flange_camera.json').read_text(encoding='utf-8'))
            doc['camera_serial'] = binding['serial']
            doc['arm'] = arm_name
            doc['camera_lens'] = 'front'
            flange.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
    data = dict(arms=arms)
    if description:
        data['description'] = description
    write_yaml(directory / 'kit.yaml', data)
    return kit_inputs.read_kit(name)


def write_batch(scene: Path, name: str, *, kit: str, arms=None, map_version=None) -> Path:
    """Write a canonical batch collection.yaml and persist its resolved snapshot."""
    from umi.solve.collection import batch as batches

    if scene.suffix in ('.yaml', '.yml'):
        root = scene.parent.parent if scene.name == 'collection.yaml' else scene.parent
        source = read_yaml(scene) if scene.name == 'collection.yaml' else {}
    elif (scene / 'collection.yaml').is_file():
        root = scene
        source = read_yaml(scene / 'collection.yaml')
    else:
        root = scene
        candidates = sorted(scene.glob('*/collection.yaml')) if scene.is_dir() else []
        seed = [path for path in candidates if path.parent.name == 'seed']
        source = read_yaml((seed or candidates)[0]) if (seed or candidates) else {}

    batch = root / name
    source_processing = dict(source.get('processing') or {})
    source_capture = dict(source.get('capture') or {})
    source_map = dict(source_processing.get('map') or {})
    layout = source_map.get('layout', 'shared')
    if layout == 'auto' and not (batch / 'mapping').exists():
        layout = 'shared'
    selected_arms = list(arms) if arms is not None else list(kit_inputs.read_kit(kit)['arms'])
    capture = dict(
        kit=kit,
        arms=selected_arms,
        description=source_capture.get('description', ''),
    )
    map_cfg = dict(layout=layout, reference_arm=source_map.get('reference_arm', 'left'))
    if 'poster_scale' in source_map:
        map_cfg['poster_scale'] = source_map['poster_scale']
    if map_version is not None:
        map_cfg['version'] = map_version
    processing = dict(
        map=map_cfg,
        backend=deepcopy(source_processing.get('backend') or dict(mode='scene_map')),
    )
    if 'poster' in source_processing:
        processing['poster'] = deepcopy(source_processing['poster'])
    data = dict(schema_version=3, processing=processing, capture=capture)
    write_yaml(batch / 'collection.yaml', data)
    return batches.save_record(batches.read_inputs(batch, require_mapping=False))


def write_task(session, name: str, recording_paths: dict, *, arms=None, instruction=None) -> Path:
    """Arrange an episode record for reader, map, and result tests."""
    from umi.devices.x3 import insv_reader as x3_metadata
    from umi.solve.collection import recordings as raw_recordings
    from umi.store import layout

    directory = session.root / name
    task_record = dict(schema_version=5, recordings={})
    for arm, video in recording_paths.items():
        metadata = x3_metadata.inspect(video)
        target = raw_recordings.import_video(video, directory / arm, metadata=metadata, owned_root=directory)
        task_record['recordings'][arm] = dict(metadata, path=os.path.relpath(target, directory))
    task_cfg = {}
    if arms is not None:
        task_cfg['arms'] = list(arms)
    if instruction is not None:
        task_cfg['instruction'] = instruction
    if task_cfg:
        collection_path = session.root / 'collection.yaml'
        collection = read_yaml(collection_path) if collection_path.is_file() else dict(
            schema_version=3,
            processing=dict(backend=dict(mode='scene_map')),
            capture=dict(kit=session.kit['id'], arms=list(session.expected_arms), description=''),
        )
        collection.setdefault('processing', {}).setdefault('takes', {})[name] = task_cfg
        write_yaml(collection_path, collection)
    path = layout.metadata(directory, 'take.yaml')
    write_yaml(path, task_record)
    return path


def _owner_batch(task: Path) -> tuple[Path, str]:
    task = Path(task)
    if task.name == 'take.yaml':
        task = task.parent
    if task.parent.name == 'takes' and task.parent.parent.name == '.pipeline':
        return task.parent.parent.parent, task.name
    if (task.parent / 'collection.yaml').is_file():
        return task.parent, task.name
    return task, task.name


def write_task_configuration(task: Path, data: dict) -> Path:
    """Update the canonical task entry inside the owning batch collection.yaml."""
    batch, task_name = _owner_batch(task)
    path = batch / 'collection.yaml'
    collection = read_yaml(path) if path.is_file() else dict(
        schema_version=3,
        processing=dict(backend=dict(mode='scene_map')),
        capture=dict(kit='rig', arms=['left', 'right'], description=''),
    )
    collection.setdefault('processing', {}).setdefault('takes', {})[task_name] = deepcopy(data)
    write_yaml(path, collection)
    return path


def read_task_configuration(task: Path) -> dict:
    batch, task_name = _owner_batch(task)
    tasks = (read_yaml(batch / 'collection.yaml').get('processing') or {}).get('takes') or {}
    return deepcopy(tasks.get(task_name, {}))
