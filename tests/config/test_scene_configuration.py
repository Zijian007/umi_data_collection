"""场景批次、设备套件和任务配置的合成与传递。"""

from __future__ import annotations

from umi.infra.paths import PROJECT_ROOT
from tests.fakes.registry import FIXTURES_DIR, v2_calibration_bundle
from tests.fakes.poster_vio import observation, selected_tag_frames, solve_joint_poster_imu
from tests.fakes.scene_workspace import (
    PosterIndependentWorkspace, PosterVioWorkspace, ProcessingWorkspace,
    RegistryVersionWorkspace, SceneFallbackWorkspace, SceneWorkflowWorkspace,
    bright_markers, independent_poster_fixture, make_poster_inputs,
    poster_fusion_fixture, poster_layout_fixture, poster_pose,
    poster_recording, scene_motion,
)
from tests.fakes.calibration_workspace import calibration_simulation, factory_bundle, native_mei, sample_trajectory
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from tests.fakes.collection_defaults import defaults_document, patched_defaults
from tests.fakes.registry import write_batch, write_kit
from umi.apps import calib as calibration_cli
from umi.apps import scene as scene_cli
from umi.viewer import server
from umi.config import reconstruction as reconstruction_config
from umi.devices import registry
from umi.infra import provenance as artifact_identity
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.reconstruction.backends.scene_map import task as scene_reconstruction
from umi.reconstruction import orb_mapping as mapping
from umi.reconstruction.estimation.fixed_map.fusion import SceneFusionQualityError
from umi.reconstruction.backend_result import BackendResult
from umi.scene.episode import routing as estimation
from umi.scene import schedule as processing
from umi.scene.collection import batch as batch_inputs
from umi.scene.collection import batch as batches
from umi.scene.collection import task as episode_inputs
from umi.scene.collection import batch as processing_batch
from umi.scene.collection import resolve as kit_inputs_configuration
from umi.scene.collection import resolve as scene_inputs
from umi.scene.collection import kit as kit_inputs
from umi.scene.collection import kit as scene_inputs_kit
from umi.scene.collection.task import read_episode
from umi.scene.collection.config_report import effective_report
from umi.scene.collection.resolve import SceneOverrides
from umi.scene.collection.resolve import apply_overrides
from umi.scene.collection.resolve import read_synchronization
from umi.scene.maps import binding as estimation_binding
from umi.scene.maps import binding as map_lifecycle_binding
from umi.scene.maps.binding import requested_map_version
from umi.scene.maps.epochs import MapEpochError
from umi.store.coordinates import OutputCoordinates
from umi.store import layout
from umi.scene.episode.inputs.prepare import EpisodeInputs
from umi.store.task_results import result_paths


class SceneConfigurationTests(unittest.TestCase):
    def test_old_shared_orb_switch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '未知字段'):
            reconstruction_config.validate_overlay(dict(poster={'front_map_pixel_fusion': True}), label='expert')

    def test_frozen_gripper_paths_follow_hardware_migration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kits = root / 'hardware/kits'
            grippers = root / 'hardware/grippers'
            frozen = dict(tcp=str(root / 'kits/tcp_camera.json'),
                          tag_distance=str(root / 'kits/kit_001/tag_distance.json'),
                          mask=str(root / 'kits/rig/hand.png'))
            with (
                patch.object(scene_inputs_kit, 'PROJECT_ROOT', root),
                patch.object(scene_inputs_kit, 'KITS', kits),
                patch.object(scene_inputs_kit, 'GRIPPERS', grippers),
            ):
                current = scene_inputs_kit.gripper_paths(frozen)
            self.assertEqual(current, dict(tcp=str(grippers / 'tcp_camera.json'),
                                           tag_distance=str(kits / 'shared/tag_distance.json'),
                                           mask=str(kits / 'rig/hand.png')))

    def test_kit_inherits_shared_gripper_profile_and_allows_arm_overrides(self):
        from umi.calibration.pipeline import inputs as calib_inputs
        from umi.devices import camera_selection

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            grippers = root / 'hardware/grippers'
            kits = root / 'hardware/kits'
            (grippers / 'masks').mkdir(parents=True)
            (kits / 'shared_rig').mkdir(parents=True)
            tcp_file = grippers / 'tcp_camera.json'
            tcp_file.write_text(json.dumps(dict(
                units='metres',
                T_camera_tcp=dict(R_rows=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], t_m=[0., 0., 0.16]),
            )), encoding='utf-8')
            mask_file = grippers / 'masks/front_hand_mask.png'
            mask_file.write_bytes(b'png')
            profile = grippers / 'gripper.yaml'
            write_yaml(profile, dict(
                tcp='tcp_camera.json',
                mask='masks/front_hand_mask.png',
                tag_distance=dict(
                    tag_sizes_mm={'0': 6.0, '1': 6.0},
                    close_threshold_mm=20.0,
                    closed_mm=20.0,
                    open_mm=43.0,
                ),
                base_tag=dict(size_mm=22.0, dictionary='DICT_4X4_100', ids=dict(right=2, left=3)),
            ))
            write_yaml(kits / 'shared_rig/kit.yaml', dict(
                arms=dict(
                    right=dict(serial='CAM_R', gripper=dict(
                        base_tag=dict(size_mm=21.5),
                        tag_distance=dict(open_mm=38.0),
                    )),
                    left=dict(serial='CAM_L', gripper=dict(tag_distance=None)),
                ),
            ))
            with (
                patch.object(scene_inputs_kit, 'GRIPPERS', grippers),
                patch.object(scene_inputs_kit, 'DEFAULT_GRIPPER', profile),
                patch.object(scene_inputs_kit, 'KITS', kits),
                patch.object(calib_inputs, 'DEFAULT_GRIPPER_CONFIG', profile),
            ):
                right_g = scene_inputs_kit.resolve_arm_gripper(
                    read_yaml(kits / 'shared_rig/kit.yaml'), 'right', kits / 'shared_rig'
                )
                left_g = scene_inputs_kit.resolve_arm_gripper(
                    read_yaml(kits / 'shared_rig/kit.yaml'), 'left', kits / 'shared_rig'
                )
                self.assertEqual(right_g['tcp'], str(tcp_file.resolve()))
                self.assertEqual(right_g['mask'], str(mask_file.resolve()))
                self.assertEqual(right_g['base_tag'], dict(id=2, size_mm=21.5, dictionary='DICT_4X4_100'))
                self.assertEqual(
                    right_g['tag_distance'],
                    dict(tag_sizes_mm={'0': 6.0, '1': 6.0}, close_threshold_mm=20.0, closed_mm=20.0, open_mm=38.0),
                )
                self.assertEqual(left_g['base_tag'], dict(id=3, size_mm=22.0, dictionary='DICT_4X4_100'))
                self.assertNotIn('tag_distance', left_g)
                self.assertEqual(calib_inputs.load_default_base_tag_config(), ((2, 3), 22.0))
                self.assertEqual(
                    scene_inputs_kit.kit_declaration_paths('shared_rig'),
                    [kits / 'shared_rig/kit.yaml', profile.resolve()],
                )
                # Materialize inline tag_distance to evidence/devices/<serial>/tag_distance.json during snapshot.
                front_json = root / 'front.json'
                front_json.write_text('{}', encoding='utf-8')
                selected = camera_selection.SelectedCalibration(
                    assets=camera_selection.CalibrationAssets(front_json, tcp_file, mask_file),
                    directory=root,
                    calibration_id='c1',
                    camera_serial='CAM_R',
                    source='measured',
                    selection='test',
                    status='active',
                    time_offset_ns=0,
                )
                cam = camera_selection.CalibratedCamera(
                    serial='CAM_R',
                    selected=selected,
                    measurements={},
                    files=dict(front=front_json, tcp=tcp_file, mask=mask_file),
                    tag_distance_measurement=right_g['tag_distance'],
                )
                snapped = camera_selection.snapshot_cameras({'right': cam}, root / 'evidence')
                frozen_td = snapped['right'].files['tag_distance']
                self.assertTrue(frozen_td.is_file())
                self.assertEqual(json.loads(frozen_td.read_text(encoding='utf-8'))['close_threshold_mm'], 20.0)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'shelf'
        self.path = self.root / 'seed/collection.yaml'
        self.path.parent.mkdir(parents=True)

    def write_collection(self, **fields):
        processing = {k: v for k, v in fields.items() if k not in ('kit', 'arms', 'description', 'instruction', 'mapping', 'tasks')}
        capture_extra = {k: v for k, v in fields.items() if k in ('kit', 'arms', 'description', 'instruction', 'mapping')}
        doc = dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared'), backend=dict(mode='scene_map'), **processing),
            capture=dict(kit='rig', arms=['left', 'right'], **capture_extra),
        )
        write_yaml(self.path, doc)

    def test_collection_rejects_inline_algorithm_settings_and_file_pointers(self):
        for fields, message in (
            (dict(trajectory=dict(video=dict(size_px=960))), '未知字段.*trajectory'),
            (dict(parameters=dict(minimum_localization_fraction=.7)), '未知字段.*parameters'),
            (dict(devices={}), '未知字段.*devices'),
            (dict(trajectory_config='other.yaml'), '未知字段.*trajectory_config'),
        ):
            with self.subTest(fields=fields):
                self.write_collection(**fields)
                with self.assertRaisesRegex(ValueError, message):
                    scene_inputs.read_scene(self.path)

    def test_collection_schema_version_is_rejected_without_rewriting(self):
        write_yaml(self.path, dict(schema_version=3, capture=dict(kit='rig', arms=['left', 'right'])))
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, '不支持 schema_version=3'):
            scene_inputs.read_scene(self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_build_requires_a_batch_instead_of_a_standalone_scene(self):
        self.write_collection()
        with self.assertRaisesRegex(ValueError, '建图需要采集批次'):
            map_lifecycle_binding.build_scene(self.path)

    def test_poster_position_support_thresholds_are_configurable_and_positive(self):
        from umi.config.reconstruction import load_reconstruction

        parameters = load_reconstruction(overrides=dict(poster=dict(acceptance=dict(
            maximum_position_std_m=.02, maximum_rotation_std_deg=2.))))
        self.assertEqual(parameters.poster.acceptance.maximum_position_std_m, .02)
        self.assertEqual(parameters.poster.acceptance.maximum_rotation_std_deg, 2.)
        for value in (0., -1., float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_reconstruction(overrides=dict(poster=dict(acceptance=dict(
                    maximum_position_std_m=value))))

    def test_poster_culling_and_rear_refinement_share_validated_configuration(self):
        from umi.config.reconstruction import load_reconstruction

        parameters = load_reconstruction(overrides=dict(poster=dict(
            culling=dict(maximum_fraction=.1, minimum_retained_time_fraction=.9),
            rear_rotation_refinement=dict(enabled=False, prior_sigma_rad=.05, maximum_correction_deg=2.))))
        self.assertEqual(parameters.poster.culling.maximum_fraction, .1)
        self.assertEqual(parameters.poster.culling.minimum_retained_time_fraction, .9)
        self.assertFalse(parameters.poster.rear_rotation_refinement.enabled)
        self.assertEqual(parameters.poster.rear_rotation_refinement.prior_sigma_rad, .05)
        self.assertEqual(parameters.poster.rear_rotation_refinement.maximum_correction_deg, 2.)
        self.assertEqual(load_reconstruction(
            overrides=dict(poster=dict(culling=dict(maximum_fraction=0.)))).poster.culling.maximum_fraction, 0.)
        invalid = [
            dict(culling=dict(maximum_fraction=1.)),
            dict(culling=dict(maximum_fraction=-.1)),
            dict(culling=dict(minimum_retained_time_fraction=1.1)),
            dict(culling=dict(minimum_retained_time_fraction=0.)),
            dict(rear_rotation_refinement=dict(enabled=1)),
            dict(rear_rotation_refinement=dict(prior_sigma_rad=0.)),
            dict(rear_rotation_refinement=dict(prior_sigma_rad=float('nan'))),
            dict(rear_rotation_refinement=dict(maximum_correction_deg=181.)),
        ]
        for public_values in invalid:
            with self.subTest(values=public_values), self.assertRaises(ValueError):
                load_reconstruction(overrides=dict(poster=public_values))

    def test_removed_gripper_width_policy_is_rejected(self):
        from umi.config.reconstruction import load_reconstruction

        with self.assertRaises(ValueError):
            load_reconstruction(overrides=dict(gripper_width=dict(maximum_interpolation_gap_s=.2)))

    def test_poster_backend_quality_parameters_are_independent_and_round_trip(self):
        from umi.config import reconstruction

        parameters = reconstruction.load_reconstruction(overrides=dict(scene_map=dict(
            mapping_placement=dict(maximum_rotation_deg=1.), localization=dict(maximum_visual_gap_s=.1))))
        self.assertEqual(parameters.poster_independent.maximum_gravity_difference_deg, 5.)
        self.assertEqual(parameters.poster_independent.maximum_position_support_gap_s, 2.)
        configured = reconstruction.load_reconstruction(overrides=dict(poster_independent=dict(
            maximum_gravity_difference_deg=2., maximum_position_support_gap_s=.5)))
        self.assertEqual(configured.poster_independent.maximum_gravity_difference_deg, 2.)
        self.assertEqual(configured.poster_vio.maximum_position_support_gap_s, 2.)
        self.assertEqual(configured.scene_map.localization.maximum_visual_gap_s, 2.)
        tree = configured.public_dict()
        self.assertEqual(tree['poster_independent'], dict(
            maximum_gravity_difference_deg=2., maximum_position_support_gap_s=.5))
        decoded = reconstruction.validate_overlay(tree, label='snapshot')['poster_independent']
        self.assertEqual(decoded['maximum_gravity_difference_deg'], 2.)
        self.assertEqual(decoded['maximum_position_support_gap_s'], .5)
        for value in (0., -1., float('nan'), True, 181.):
            with self.subTest(value=value), self.assertRaises(ValueError):
                reconstruction.load_reconstruction(overrides=dict(poster_independent=dict(
                    maximum_gravity_difference_deg=value)))

    def test_collection_yaml_is_single_user_scene_and_task_declaration(self):
        batch = self.root / '20261113'
        batch.mkdir()
        collection = batch / 'collection.yaml'
        write_yaml(collection, dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared'), backend=dict(mode='scene_map'),
                            tasks=dict(take_001=dict(instruction='pick', arms=['left']))),
            capture=dict(kit='rig', arms=['left'], description='demo'),
        ))
        scene = scene_inputs.read_scene(collection)
        self.assertEqual(scene.name, self.root.name)
        self.assertEqual(scene.mode, 'shared_front')
        self.assertEqual(layout.task_configuration(batch / '.pipeline/tasks/take_001'),
                         dict(instruction='pick', expected_arms=['left']))

    def test_collection_yaml_rejects_split_batch_and_task_overrides(self):
        batch = self.root / '20261113'
        batch.mkdir()
        write_yaml(batch / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(backend=dict(mode='scene_map')),
            capture=dict(kit='rig', arms=['left']),
        ))
        write_yaml(batch / 'batch.yaml', dict(kit='rig'))
        with self.assertRaisesRegex(ValueError, 'batch.yaml 已移除'):
            from umi.scene.collection import resolve as batches_configuration
            batches_configuration.read_collection(batch)
        (batch / 'batch.yaml').unlink()
        task = batch / 'take_001'
        task.mkdir()
        write_yaml(task / 'task.yaml', dict(instruction='old'))
        with self.assertRaisesRegex(ValueError, 'task.yaml 已移除'):
            layout.task_configuration(task)

    def test_synchronization_accepts_user_facing_shorthand(self):
        audio = read_synchronization('audio_auto', ('left', 'right'))
        self.assertEqual(audio['method'], 'audio_auto')
        self.assertEqual(audio['offsets_s'], {'left': 0., 'right': 0.})
        simultaneous = read_synchronization('assumed_simultaneous', ('left', 'right'))
        self.assertEqual(simultaneous['method'], 'assumed_simultaneous')

    def test_collection_inherits_map_defaults_and_resolves_explicit_layouts(self):
        defaults = defaults_document()
        defaults['map'] = dict(layout='shared', reference_arm='left')
        declaration = dict(
            schema_version=2,
            processing=dict(backend=dict(mode='scene_map')),
            capture=dict(kit='rig', arms=['left', 'right']),
        )
        with patched_defaults(self.root, defaults):
            write_yaml(self.path, declaration)
            inherited = scene_inputs.read_scene(self.path)
            self.assertEqual((inherited.name, inherited.mode, inherited.reference_arm), ('shelf', 'shared_front', 'left'))
            updated = dict(declaration, capture=dict(declaration['capture'], description=''),
                           processing=dict(declaration['processing'], map=defaults['map']))
            write_yaml(self.path, updated)
            self.assertEqual(scene_inputs.read_scene(self.path), inherited)
            for layout_name, mode in (('auto', 'auto'), ('per_arm', 'dual')):
                with self.subTest(layout=layout_name):
                    write_yaml(self.path, dict(declaration, processing=dict(
                        declaration['processing'], map=dict(layout=layout_name, reference_arm='right'))))
                    scene = scene_inputs.read_scene(self.path)
                    self.assertEqual((scene.mode, scene.reference_arm), (mode, 'right'))

    def test_auto_layout_handles_epoch_directory_shapes(self):
        from umi.scene.collection import batch as batches
        batch = self.root / '20261115'
        (batch / 'mapping/epoch_001').mkdir(parents=True)
        (batch / 'mapping/epoch_001/map.insv').write_bytes(b'')
        (batch / 'mapping/epoch_002').mkdir()
        (batch / 'mapping/epoch_002/map.insv').write_bytes(b'')
        self.assertEqual(batches._infer_mode(batch, {}), 'shared_front')
        dual_batch = self.root / '20261116'
        for epoch in ('epoch_001', 'epoch_002'):
            for arm in ('left', 'right'):
                path = dual_batch / 'mapping' / epoch / arm
                path.mkdir(parents=True, exist_ok=True)
                (path / 'map.insv').write_bytes(b'')
        self.assertEqual(batches._infer_mode(dual_batch, {}), 'dual')

    def test_environment_tag_policy_uses_canonical_enabled_fields(self):
        board = scene_inputs.ROOT / 'hardware/environment_poster/environment_poster.json'
        if not board.is_file():
            self.skipTest('environment poster fixture unavailable')
        collection = self.root / '20261118' / 'collection.yaml'
        collection.parent.mkdir()
        write_yaml(collection, dict(
            schema_version=2,
            processing=dict(
                map=dict(layout='shared', poster_scale='diagnose'),
                poster=dict(layout=str(board), detection=True),
                backend=dict(mode='scene_map', scene_map=dict(poster_constraint='joint')),
            ),
            capture=dict(kit='rig', arms=['left', 'right']),
        ))
        from umi.config.collection_schema import apply_task_backend
        scene = apply_task_backend(scene_inputs.read_scene(collection))
        self.assertTrue(scene.environment_tag_detection)
        self.assertEqual(scene.parameters.scene_map.poster.tag_fusion_method, 'joint')
        self.assertEqual(scene.environment_tag_policy,
                         dict(enabled=True,
                              mapping=dict(enabled=True, scale=dict(enabled=False)),
                              fusion=dict(enabled=True, method='joint')))

    def test_environment_tag_enabled_fields_reject_inconsistent_combinations(self):
        board = scene_inputs.ROOT / 'hardware/environment_poster/environment_poster.json'
        if not board.is_file():
            self.skipTest('environment poster fixture unavailable')
        from umi.config.collection_schema import apply_task_backend, normalize_collection

        document = dict(
            schema_version=2,
            processing=dict(
                poster=dict(layout=str(board), detection=False),
                backend=dict(mode='scene_map', scene_map=dict(poster_constraint='staged')),
            ),
            capture=dict(kit='rig', arms=['left', 'right']),
        )
        write_yaml(self.path, document)
        declaration = normalize_collection(document)
        scene = scene_inputs.read_scene(self.path, collection=declaration)
        with self.assertRaisesRegex(ValueError, '冲突'):
            apply_task_backend(scene, declaration.disabled_poster_switches)


class KitTests(unittest.TestCase):
    def setUp(self):
        self.fixture = self.enterContext(RegistryVersionWorkspace())
        self.root = self.fixture.root
        registry.register('CAMERA_B', self.fixture.bundle)
        self.scene_path = self.scene('lab')

    def scene(self, name):
        root = self.root / 'scenes' / name
        root.mkdir(parents=True, exist_ok=True)
        return root

    def test_left_right_and_bimanual_kits_use_one_current_config(self):
        left = write_kit('rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'left': 'CAMERA_A'}).items()})
        right = write_kit('right_rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'right': 'CAMERA_B'}).items()})
        both = write_kit('rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'left': 'CAMERA_A', 'right': 'CAMERA_B'}).items()})
        self.assertEqual(set(right['arms']), {'right'})
        self.assertNotEqual(left['arms'], both['arms'])
        self.assertEqual(kit_inputs.read_kit('rig'), both)
        self.assertFalse((kit_inputs.KITS / 'rig/versions').exists())
        self.assertFalse((kit_inputs.KITS / 'rig/current.json').exists())
        self.assertEqual(set(both), {'id', 'arms'})
        with self.assertRaisesRegex(ValueError, '不同相机'):
            write_kit('bad', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'left': 'CAMERA_A', 'right': 'CAMERA_A'}).items()})

    def test_kit_base_tag_extrinsic_validation_and_snapshot_identity(self):
        from umi.devices import camera_selection

        kit_dir = kit_inputs.KITS / 'ext_rig'
        kit_dir.mkdir(parents=True, exist_ok=True)
        ext_file = kit_dir / 'left_base_tag.json'
        write_json(ext_file, dict(
            kind='umi_base_tag_camera_extrinsic',
            schema_version=1,
            status='CALIBRATED',
            units='metres',
            camera_serial='CAMERA_A',
            tag_id=3,
            tag_size_mm=13.0,
            dictionary='DICT_4X4_100',
            T_camera_base_tag=dict(R_rows=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], t_m=[0.01, -0.02, 0.12]),
        ))
        kit = write_kit('ext_rig', {
            'left': dict(serial='CAMERA_A', gripper=dict(
                tcp='tcp_camera.json',
                base_tag=dict(id=3, size_mm=13.0, extrinsic='left_base_tag.json'),
            )),
        })
        self.assertEqual(kit['arms']['left']['gripper']['base_tag']['extrinsic'], str(ext_file.resolve()))

        video = self.root / 'left.insv'
        video.write_bytes(b'raw')
        devices = {kit['arms']['left']['serial']: kit['arms']['left']}
        with patch.object(registry, 'read_insv_serial', return_value='CAMERA_A'):
            selected = camera_selection.select_calibrated_camera(video, devices, check_forward_kb4=lambda: None)
        self.assertIn('base_tag_extrinsic', selected.files)
        self.assertIn('T_camera_base_tag_matrix', selected.base_tag)
        before_identity = selected.trajectory_identity()
        frozen = camera_selection.snapshot_cameras({'left': selected}, self.root / 'snap')['left']
        self.assertTrue((self.root / 'snap/devices/CAMERA_A/base_tag_extrinsic.json').is_file())
        self.assertEqual(frozen.trajectory_identity(), before_identity)

        # Mismatched tag_id is immediately rejected when loading kit.yaml.
        with self.assertRaisesRegex(ValueError, 'tag_id'):
            kit_inputs.gripper_paths(
                dict(tcp='tcp_camera.json', base_tag=dict(id=5, size_mm=13.0, extrinsic='left_base_tag.json')),
                kit_dir,
            )
        with patch.object(registry, 'current_base_tag_version', return_value='base_tag_id3'), \
                patch.object(registry, 'base_tag_path', return_value=ext_file), \
                self.assertRaisesRegex(ValueError, 'tag_id=3.*left.*id=5'):
            write_kit('mismatched_mount', {
                'left': dict(serial='CAMERA_A', gripper=dict(
                    tcp='tcp_camera.json', base_tag=dict(id=5, size_mm=13.0),
                )),
            })

    def test_global_kit_is_reusable_and_batches_keep_their_snapshots(self):
        shelf, counter = self.scene('shelf'), self.scene('counter')
        left = write_kit('rig', {'left': dict(serial='CAMERA_A', gripper=dict(tcp='tcp_camera.json'))},
                         description='设备备注')
        snapshot_kit = dict(id='rig', arms=left['arms'])
        first = write_batch(shelf, 'morning', kit='rig')
        second = write_batch(counter, 'morning', kit='rig')
        self.assertEqual(batch_inputs.read_batch(first).kit, snapshot_kit)
        self.assertEqual(batch_inputs.read_batch(second).kit, snapshot_kit)
        snapshot = read_yaml(first)
        self.assertEqual(set(snapshot), {'schema_version', 'scene', 'kit', 'map_policy', 'resolved_mode', 'expected_arms'})
        self.assertEqual(snapshot['kit'], snapshot_kit)
        stored = read_yaml(kit_inputs.KITS / 'rig/kit.yaml')
        self.assertEqual(stored['description'], '设备备注')
        self.assertNotIn('id', stored)
        right = write_kit('rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'right': 'CAMERA_B'}).items()})
        later = write_batch(counter, 'afternoon', kit='rig')
        self.assertEqual(batch_inputs.read_batch(later).kit, right)
        self.assertEqual(batch_inputs.read_batch(later).expected_arms, ('right',))
        for path in (first, second):
            frozen = batch_inputs.read_batch(path)
            self.assertEqual(frozen.kit, snapshot_kit)
            self.assertEqual(frozen.expected_arms, ('left',))
        self.assertIsNone(batch_inputs.read_batch(first).map_version)
        self.assertEqual(kit_inputs.read_kit('rig'), right)

    def test_batch_names_are_unique_within_scene_and_manifests_cannot_be_nested(self):
        write_kit('left_rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'left': 'CAMERA_A'}).items()})
        write_kit('right_rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'right': 'CAMERA_B'}).items()})
        left = write_batch(self.scene_path, 'morning', kit='left_rig')
        self.assertEqual(batch_inputs.read_batch(left).kit['id'], 'left_rig')
        right = write_batch(self.scene_path, 'afternoon', kit='right_rig')
        self.assertNotEqual(left, right)
        self.assertEqual(left, self.scene_path / 'morning/.pipeline/manifest.yaml')
        self.assertEqual(right, self.scene_path / 'afternoon/.pipeline/manifest.yaml')
        self.assertEqual(batch_inputs.read_batch(right).expected_arms, ('right',))
        data = read_yaml(right)
        data['scene'] = '../../afternoon/collection.yaml'
        misplaced = self.scene_path / 'nested/afternoon/.pipeline/manifest.yaml'
        write_yaml(misplaced, data)
        with self.assertRaisesRegex(ValueError, '采集批次必须位于'):
            batch_inputs.read_batch(misplaced)
        for name in sorted(layout.INTERNAL_DIRECTORIES | {'kits', 'sessions'}):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, '批次名'):
                kit_inputs_configuration.validate_batch_name(name)

    def test_manual_batch_can_select_one_hand_from_a_bimanual_kit(self):
        write_kit('rig', {
            'left': dict(serial='CAMERA_A', gripper=dict(tcp='tcp_camera.json')),
            'right': dict(serial='CAMERA_B', gripper=dict(tcp='tcp_camera.json')),
        })
        batch = self.scene_path / 'morning'
        declaration = batch / 'collection.yaml'
        write_yaml(declaration, dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared', reference_arm='right'), backend=dict(mode='scene_map')),
            capture=dict(kit='rig', arms=['right'], description=''),
        ))
        before = declaration.read_bytes()
        self.assertFalse((batch / '.pipeline').exists())
        resolved = batch_inputs.read_batch(batches.save_record(batches.read_inputs(batch, require_mapping=False)))
        self.assertEqual(declaration.read_bytes(), before)
        data = read_yaml(resolved.path)
        self.assertIn('scene', data)
        self.assertIn('resolved_mode', data)
        self.assertEqual(data['expected_arms'], ['right'])
        self.assertEqual(set(data['kit']), {'id', 'arms'})
        self.assertEqual(resolved.expected_arms, ('right',))
        self.assertTrue(declaration.is_file())

    def test_existing_session_does_not_read_current_kit(self):
        original = write_kit('rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'left': 'CAMERA_A'}).items()})
        session = write_batch(self.scene_path, 'morning', kit='rig')
        write_kit('rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'right': 'CAMERA_B'}).items()})
        kit_file = kit_inputs.KITS / 'rig/kit.yaml'
        kit_file.write_text('tampered')
        self.assertEqual(batch_inputs.read_batch(session).kit, original)
        with self.assertRaises(ValueError):
            write_batch(self.scene_path, 'broken', kit='rig')
        kit_file.unlink()
        self.assertEqual(batch_inputs.read_batch(session).kit, original)
        with self.assertRaises(OSError):
            write_batch(self.scene_path, 'missing', kit='rig')

    def test_session_requires_its_own_snapshot(self):
        write_kit('rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'left': 'CAMERA_A'}).items()})
        session = write_batch(self.scene_path, 'morning', kit='rig')
        data = read_yaml(session)
        data['kit'] = dict(id='rig')
        write_yaml(session, data)
        with self.assertRaisesRegex(ValueError, '套件'):
            batch_inputs.read_batch(session)

    def test_camera_selection_rejects_invalid_measurement_before_processing(self):
        write_kit('rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'left': 'CAMERA_A'}).items()})
        kit_file = kit_inputs.KITS / 'rig/kit.yaml'
        data = read_yaml(kit_file)
        data['arms']['left']['calibration'] = 'missing'
        write_yaml(kit_file, data)
        with self.assertRaisesRegex(ValueError, '当前 kit'):
            write_batch(self.scene_path, 'invalid', kit='rig')

    def test_current_kit_identity_matches_its_directory(self):
        write_kit('rig', {arm: dict(serial=serial, gripper=dict(tcp='tcp_camera.json')) for arm, serial in ({'left': 'CAMERA_A'}).items()})
        kit_file = kit_inputs.KITS / 'rig/kit.yaml'
        data = read_yaml(kit_file)
        data['id'] = 'other'
        write_yaml(kit_file, data)
        with self.assertRaisesRegex(ValueError, '未知项'):
            kit_inputs.read_kit('rig')


class TaskConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.helper = self.enterContext(SceneWorkflowWorkspace())
        self.collection = self.helper.batch_root / 'collection.yaml'
        self.plan = layout.metadata(self.helper.batch_root, 'map_epochs.yaml')
        record = read_yaml(self.helper.session_path)
        record['map']['version'] = 'map_default'
        write_yaml(self.helper.session_path, record)

    def configure(self, *, backend='scene_map', task=None, poster=False):
        document = read_yaml(self.collection)
        processing = document.setdefault('processing', {})
        processing['backend'] = dict(mode=backend)
        processing['tasks'] = dict(take_001=task or {})
        if poster:
            processing['poster'] = dict(layout=str(
                PROJECT_ROOT / 'hardware/environment_poster/environment_poster.json'))
        write_yaml(self.collection, document)
        return document

    def epoch_plan(self, *, pending=False):
        write_yaml(self.plan, dict(schema_version=1,
            maps=[dict(epoch='epoch_a', map_version='map_a', sequence=0),
                  dict(epoch='epoch_b', map_version=None if pending else 'map_b', sequence=3,
                       **(dict(recording='mapping/b/video.insv') if pending else {}))],
            tasks=[dict(task='take_001', sequence=4)]))

    def preview(self):
        with patch('umi.scene.collection.task.read_recordings',
                   side_effect=AssertionError('preview must not inspect recordings')):
            return effective_report([self.helper.task_root])[0]

    def test_epoch_default_and_explicit_choices_match_execution(self):
        self.epoch_plan()
        for task, version, reason in (({}, 'map_b', 'collection_sequence'),
                ({'map_epoch': 'epoch_a'}, 'map_a', 'task_map_epoch'),
                ({'map_version': 'map_a'}, 'map_a', 'task_map_version')):
            declared = {'map': {key.removeprefix('map_'): value for key, value in task.items()}}
            # Public map uses epoch/version, while the resolver carries normalized requests.
            self.configure(task=declared)
            episode = read_episode(self.helper.episode_path, verify=False)
            report = self.preview()
            self.assertEqual(report['selection']['map_version'], version)
            self.assertEqual(report['effective']['map_selection'], episode.map_selection)
            self.assertEqual(episode.map_selection['reason'], reason)
            self.assertEqual(requested_map_version(episode, None), version)

    def test_frozen_batch_default_matches_execution(self):
        self.configure(task={'instruction': 'pick'})
        episode = read_episode(self.helper.episode_path, verify=False)
        report = self.preview()
        self.assertEqual(report['selection']['map_version'], 'map_default')
        self.assertEqual(report['effective']['map_selection'], episode.map_selection)
        self.assertEqual(report['effective']['instruction'], episode.instruction)

    def test_auto_order_inherits_and_task_override_replaces_the_list(self):
        order = ['poster_vio', 'poster_independent', 'scene_map']
        document = self.configure(backend='auto', poster=True)
        document['processing']['backend']['auto_order'] = order
        write_yaml(self.collection, document)
        self.assertEqual(self.preview()['effective']['backend']['auto_order'], order)
        task = document['processing']['tasks']['take_001']
        task['backend'] = dict(auto_order=['poster_independent'])
        write_yaml(self.collection, document)
        self.assertEqual(read_episode(self.helper.episode_path).scene.auto_order, ('poster_independent',))
        self.assertEqual(self.preview()['effective']['backend']['auto_order'], ['poster_independent'])
        self.assertIsNone(self.preview()['effective']['map_selection'])
        for invalid in ([], 'poster_vio', ['auto'], ['poster_vio', 'poster_vio'], ['scene_map', {}]):
            with self.subTest(order=invalid), self.assertRaisesRegex(ValueError, r'tasks\.take_001\.backend\.auto_order'):
                task['backend']['auto_order'] = invalid
                write_yaml(self.collection, document)
                self.preview()

    def test_instruction_edit_preserves_explicit_single_hand_selection(self):
        document = self.configure(task=dict(arms=['right']))
        path = self.helper.episode_path
        before = path.read_bytes()
        document['processing']['tasks']['take_001']['instruction'] = '把盒子放入托盘'
        write_yaml(self.collection, document)

        episode = read_episode(path)
        self.assertEqual(episode.instruction, '把盒子放入托盘')
        self.assertEqual(episode.expected_arms, ('right',))
        self.assertEqual(set(episode.recordings), {'right'})
        self.assertTrue(episode.synchronization['confirmed'])
        self.assertEqual(path.read_bytes(), before)

    def test_instruction_edit_preserves_confirmed_manual_sync(self):
        sync = dict(mode='manual', offsets_s=dict(left=0., right=-.12), confirmed=True, note='首尾已核验')
        document = self.configure(task=dict(sync=sync))
        path = self.helper.episode_path
        document['processing']['tasks']['take_001']['instruction'] = '双手移动盒子'
        write_yaml(self.collection, document)
        episode = read_episode(path)
        self.assertEqual(episode.offsets(), sync['offsets_s'])
        self.assertEqual(episode.synchronization['note'], sync['note'])
        self.assertTrue(episode.synchronization['confirmed'])

        sync['note'] = ''
        write_yaml(self.collection, document)
        with self.assertRaisesRegex(ValueError, '核验依据'):
            read_episode(path)

    def test_audio_sync_uses_task_then_batch_then_global_settings(self):
        user_values = defaults_document()
        manual = dict(mode='manual', offsets_s=dict(left=0., right=.12), confirmed=False)
        for global_enabled, batch_enabled, task, expected in (
            (True, None, {}, 'audio_auto'),
            (False, None, {}, 'assumed_simultaneous'),
            (False, True, {}, 'audio_auto'),
            (True, False, {}, 'assumed_simultaneous'),
            (False, True, {'sync': manual}, 'manual'),
            (True, False, {'sync': 'audio_auto'}, 'audio_auto'),
            (False, True, {'arms': ['right']}, 'single_camera'),
        ):
            with self.subTest(global_enabled=global_enabled, batch_enabled=batch_enabled, task=task):
                user_values['sync']['mode'] = 'audio_auto' if global_enabled else 'assumed_simultaneous'
                with patched_defaults(self.helper.root, user_values):
                    document = self.configure(task=task)
                    if batch_enabled is None:
                        document['processing'].pop('sync', None)
                    else:
                        document['processing']['sync'] = dict(mode='audio_auto' if batch_enabled else 'assumed_simultaneous')
                    write_yaml(self.collection, document)
                    episode = read_episode(self.helper.episode_path, verify=False)
                    self.assertEqual(episode.synchronization['method'], expected)
                    report = self.preview()['effective']
                    self.assertIs(report['batch_audio_sync_enabled'],
                                  global_enabled if batch_enabled is None else batch_enabled)
                    self.assertEqual(report['synchronization'], episode.synchronization)

    def test_pending_epoch_is_visible_but_blocks_scene_map_execution(self):
        self.configure()
        self.epoch_plan(pending=True)
        report = self.preview()
        self.assertEqual(report['effective']['map_selection']['status'], 'pending')
        self.assertEqual(report['effective']['map_selection']['epoch'], 'epoch_b')
        self.assertIn('尚未构建', report['effective']['map_selection']['reason'])
        with self.assertRaisesRegex(MapEpochError, '尚未构建'):
            read_episode(self.helper.episode_path, verify=False)

    def test_auto_retains_pending_decision_for_fallback(self):
        document = self.configure(backend='auto', poster=True)
        document['processing']['backend']['auto_order'] = ['poster_vio', 'scene_map']
        write_yaml(self.collection, document)
        self.epoch_plan(pending=True)
        episode = read_episode(self.helper.episode_path, verify=False)
        self.assertEqual(episode.map_selection, self.preview()['effective']['map_selection'])
        self.assertEqual(episode.map_selection['status'], 'pending')
        self.assertTrue(episode.scene.parameters.scene_map.poster.tag_fusion_enabled)

    def test_poster_backends_derive_capabilities_and_ignore_map_plan(self):
        write_yaml(self.plan, dict(schema_version='invalid'))
        for backend in ('poster_vio', 'poster_independent'):
            with self.subTest(backend=backend):
                self.configure(backend=backend, poster=True)
                episode = read_episode(self.helper.episode_path, verify=False)
                report = self.preview()
                self.assertTrue(episode.scene.environment_tag_detection)
                self.assertTrue(episode.scene.parameters.scene_map.poster.tag_fusion_enabled)
                self.assertEqual(report['effective']['environment_tag_policy'], episode.scene.environment_tag_policy)
                self.assertIsNone(episode.map_selection)
                self.assertIsNone(report['selection']['map_version'])
                batch_report = effective_report([self.helper.batch_root])[0]
                self.assertEqual(batch_report['effective']['environment_tag_policy'],
                                 episode.scene.environment_tag_policy)
                self.assertIsNone(batch_report['selection']['map_version'])

    def test_explicit_disabled_capabilities_conflict_with_poster_backend(self):
        document = self.configure(backend='poster_vio', poster=True)
        document['processing']['poster']['detection'] = False
        write_yaml(self.collection, document)
        with self.assertRaisesRegex(ValueError, '冲突'):
            read_episode(self.helper.episode_path, verify=False)
        with self.assertRaisesRegex(ValueError, '冲突'):
            self.preview()

    def test_map_uses_declared_layout_by_default_and_respects_explicit_opt_out(self):
        self.configure(poster=True, task=dict(backend=dict(mode='poster_vio')))
        self.assertTrue(read_episode(self.helper.episode_path, verify=False).scene.parameters.scene_map.poster.tag_fusion_enabled)
        document = self.configure(poster=True)
        self.assertTrue(read_episode(self.helper.episode_path, verify=False).scene.parameters.scene_map.poster.tag_fusion_enabled)
        document['processing']['backend']['scene_map'] = dict(poster_constraint='off')
        write_yaml(self.collection, document)
        self.assertFalse(read_episode(self.helper.episode_path, verify=False).scene.parameters.scene_map.poster.tag_fusion_enabled)

    def test_audio_algorithm_and_base_tag_use_global_defaults_and_explicit_overrides(self):
        user_values = defaults_document()
        user_values['sync'].update(mode='audio_auto', algorithm='kiwi')
        user_values['backend']['poster_vio']['base_tag'] = False

        with patched_defaults(self.helper.root, user_values):
            document = self.configure(backend='auto', poster=True)
            document['processing'].pop('sync', None)
            document['processing']['backend']['poster_vio'] = {}
            write_yaml(self.collection, document)
            for scope, algorithm, base_tag in (('global', 'kiwi', False), ('batch', 'specialist', True),
                                               ('task', 'specialist', False)):
                with self.subTest(scope=scope):
                    if scope == 'batch':
                        document['processing']['sync'] = dict(algorithm='specialist')
                        document['processing']['backend']['poster_vio']['base_tag'] = True
                    if scope == 'task':
                        document['processing']['tasks']['take_001']['backend'] = dict(poster_vio=dict(base_tag=False))
                    write_yaml(self.collection, document)
                    episode = read_episode(self.helper.episode_path, verify=False)
                    report = self.preview()['effective']
                    self.assertEqual(episode.synchronization['algorithm'], algorithm)
                    self.assertIs(episode.scene.poster_vio_base_tag_enabled, base_tag)
                    self.assertEqual(report['batch_audio_sync_algorithm'], algorithm)
                    self.assertIs(report['poster_vio_base_tag_enabled'], base_tag)

    def test_single_arm_kit_and_task_default_base_tag_off_when_global_default_is_true(self):
        user_values = defaults_document()
        user_values['backend']['poster_vio']['base_tag'] = True
        with patched_defaults(self.helper.root, user_values):
            # Dual-arm kit & batch inherits global base_tag=True.
            document = self.configure(backend='auto', poster=True)
            document['processing']['backend'].pop('poster_vio', None)
            write_yaml(self.collection, document)
            self.assertTrue(read_episode(self.helper.episode_path, verify=False).scene.poster_vio_base_tag_enabled)
            self.assertTrue(self.preview()['effective']['poster_vio_base_tag_enabled'])

            # Single-arm task inside a dual-arm batch defaults base_tag=False unless explicitly set.
            document['processing']['tasks']['take_001']['arms'] = ['right']
            document['processing']['tasks']['take_001']['sync'] = 'assumed_simultaneous'
            write_yaml(self.collection, document)
            self.assertFalse(read_episode(self.helper.episode_path, verify=False).scene.poster_vio_base_tag_enabled)
            self.assertFalse(self.preview()['effective']['poster_vio_base_tag_enabled'])

            # Single-arm kit defaults base_tag=False at both batch and task levels.
            base_kit = read_yaml(kit_inputs.KITS / document['capture']['kit'] / 'kit.yaml')
            single_kit_dir = kit_inputs.KITS / 'kit_single'
            single_kit_dir.mkdir(parents=True, exist_ok=True)
            write_yaml(single_kit_dir / 'kit.yaml', dict(arms={'right': base_kit['arms']['right']}))
            document['capture']['kit'] = 'kit_single'
            document['capture']['arms'] = ['right']
            document['processing']['tasks']['take_001'].pop('arms', None)
            write_yaml(self.collection, document)
            batch_report = effective_report([self.helper.batch_root])[0]['effective']
            task_report = self.preview()['effective']
            self.assertFalse(batch_report['poster_vio_base_tag_enabled'])
            self.assertFalse(task_report['poster_vio_base_tag_enabled'])
            self.assertFalse(read_episode(self.helper.episode_path, verify=False).scene.poster_vio_base_tag_enabled)

    def test_invalid_epoch_selection_is_reported_and_execution_rejects_it(self):
        self.configure(task={'map': {'epoch': 'missing'}})
        self.epoch_plan()
        selection = self.preview()['effective']['map_selection']
        self.assertEqual(selection['status'], 'unavailable')
        with self.assertRaises(MapEpochError):
            read_episode(self.helper.episode_path, verify=False)

    def test_backend_options_apply_through_batch_task_and_expert_configuration(self):
        from umi.config.collection_schema import EdgeTrimPolicy, uses_edge_trim

        document = self.configure(poster=True)
        document['processing']['edge_trim'] = dict(enabled=True, minimum_missing_duration_s=1.4)
        document['processing']['backend'] = dict(
            mode='auto',
            scene_map=dict(poster_constraint='joint'),
            poster_vio=dict(base_tag=False),
        )
        document['processing']['tasks']['take_001']['edge_trim'] = dict(minimum_missing_duration_s=1.8)
        document['processing']['tasks']['take_001']['backend'] = dict(
            mode='poster_independent',
            scene_map=dict(poster_constraint='off'),
        )
        write_yaml(self.collection, document)

        batch_effective = effective_report([self.helper.batch_root])[0]['effective']
        self.assertEqual(batch_effective['backend']['mode'], 'auto')
        self.assertTrue(batch_effective['edge_trim']['scene_map_applies'])
        episode = read_episode(self.helper.episode_path, verify=False)
        task_effective = self.preview()['effective']
        self.assertEqual(task_effective['backend']['mode'], episode.scene.reconstruction_mode)
        self.assertEqual(task_effective['backend']['scene_map']['poster_constraint'], 'off')
        self.assertFalse(task_effective['edge_trim']['scene_map_applies'])
        self.assertTrue(task_effective['edge_trim']['enabled'])
        self.assertEqual(task_effective['edge_trim']['minimum_missing_duration_s'], 1.8)
        self.assertTrue(episode.scene.parameters.scene_map.poster.tag_fusion_enabled)
        self.assertFalse(episode.scene.poster_vio_base_tag_enabled)
        self.assertEqual(episode.scene.edge_trim, EdgeTrimPolicy(enabled=True, minimum_missing_duration_s=1.8))
        self.assertFalse(uses_edge_trim(episode.scene, 'scene_map'))

        expert_path = self.helper.batch_root / 'expert.yaml'
        write_yaml(expert_path, dict(
            poster_vio=dict(maximum_observation_gap_s=7.),
            poster_independent=dict(maximum_position_support_gap_s=2.5, maximum_gravity_difference_deg=4.),
        ))
        expert = SceneOverrides.load(expert_path)
        episode = read_episode(self.helper.episode_path, verify=False, overrides=expert)
        self.assertEqual(episode.scene.parameters.poster_vio.maximum_observation_gap_s, 7.)
        self.assertEqual(episode.scene.parameters.poster_independent.maximum_position_support_gap_s, 2.5)
        self.assertEqual(episode.scene.parameters.poster_independent.maximum_gravity_difference_deg, 4.)

    def test_show_config_reports_the_effective_retry_target_and_its_origin(self):
        document = self.configure(poster=True)
        document['processing']['backend'] = dict(mode='poster_independent')
        write_yaml(self.collection, document)
        shared_expert = self.helper.batch_root / 'shared_expert.yaml'
        write_yaml(shared_expert, dict(poster=dict(acceptance=dict(maximum_position_support_gap_s=5.))))
        backend_expert = self.helper.batch_root / 'backend_expert.yaml'
        write_yaml(backend_expert, dict(poster_independent=dict(maximum_position_support_gap_s=3.)))

        project_source = 'common.yaml:poster.acceptance.maximum_position_support_gap_s'
        for expert, expected, source in (
                (None, 2., project_source),
                (SceneOverrides.load(shared_expert), 5., 'shared_expert.yaml:poster.acceptance.maximum_position_support_gap_s'),
                (SceneOverrides.load(backend_expert), 3., 'backend_expert.yaml:poster_independent.maximum_position_support_gap_s')):
            with self.subTest(source=source):
                effective = effective_report([self.helper.task_root], overrides=expert)[0]['effective']
                support = effective['position_support']['backends']['poster_independent']
                self.assertEqual((support['retry_target_s'], support['acceptance_maximum_s']), (expected, expected))
                self.assertTrue(support['source'].endswith(source), support['source'])
                episode = read_episode(self.helper.episode_path, verify=False, overrides=expert)
                self.assertEqual(episode.scene.parameters.poster_independent.maximum_position_support_gap_s, expected)
                self.assertNotIn('standalone', effective['reconstruction'])

    def test_auto_map_constraint_is_independent_of_poster_fallback(self):
        document = self.configure(poster=True)
        document['processing']['backend'] = dict(mode='auto', scene_map=dict(poster_constraint='off'))
        write_yaml(self.collection, document)
        episode = read_episode(self.helper.episode_path, verify=False)
        inputs = EpisodeInputs(episode, {}, {}, self.helper.task_root, None, None, None)
        result = BackendResult({}, {}, OutputCoordinates.from_record({'scope': 'shared_scene'}))

        def run_map(current, solved, manifest):
            self.assertFalse(current.options.poster.tag_fusion_enabled)
            self.assertIsNone(current.tag_layout)
            raise SceneFusionQualityError('map coverage')

        def run_vio(current, selection):
            self.assertTrue(current.episode.scene.parameters.scene_map.poster.tag_fusion_enabled)
            self.assertTrue(current.episode.scene.environment_tag_detection)
            return result

        selection = estimation_binding.MapSelection.available(self.helper.batch_root, dict(version='v1', frame_id='map:v1'))
        with patch.object(scene_reconstruction, 'finish_task', side_effect=run_map), \
             patch.dict(estimation.ESTIMATORS, poster_vio=run_vio):
            self.assertIs(estimation.execute(inputs, selection).result, result)


class EffectiveConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = self.enterContext(RegistryVersionWorkspace())
        registry.register('CAMERA_B', self.fixture.bundle)
        write_kit(
            'kit_001',
            {
                'left': dict(
                    serial='CAMERA_A',
                    gripper=dict(tcp='tcp_camera.json', base_tag=dict(id=3, size_mm=13.0)),
                ),
                'right': dict(
                    serial='CAMERA_B',
                    gripper=dict(tcp='tcp_camera.json', base_tag=dict(id=2, size_mm=13.0)),
                ),
            },
        )
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_yaml_auto_order_inherits_and_each_declared_layer_replaces_it(self):
        from umi.scene.collection.config_report import effective_report
        collection = self.root / 'batch/collection.yaml'
        doc = dict(
            schema_version=2,
            processing=dict(tasks={'take_001': {'backend': {'auto_order': ['poster_vio']}}}),
            capture=dict(kit='kit_001', arms=['left']),
        )
        take = collection.parent / 'take_001'
        take.mkdir(parents=True)
        defaults = defaults_document()
        defaults['backend']['auto_order'] = ['poster_independent', 'scene_map']
        write_yaml(collection, doc)
        with patched_defaults(self.root, defaults):
            batch = effective_report([collection])[0]['effective']
            self.assertEqual(batch['backend']['auto_order'], ['poster_independent', 'scene_map'])
            self.assertIn('backend.auto_order', batch['project_defaults_used'])
            doc['processing']['backend'] = {'auto_order': ['scene_map', 'poster_vio']}
            write_yaml(collection, doc)
            batch = effective_report([collection])[0]['effective']
            task = effective_report([take])[0]['effective']
        self.assertEqual(batch['backend']['auto_order'], ['scene_map', 'poster_vio'])
        self.assertEqual(task['backend']['auto_order'], ['poster_vio'])
        self.assertNotIn('backend.auto_order', task['project_defaults_used'])

    def test_scene_expert_rejects_retired_standalone_fields(self):
        expert = self.root / 'expert.yaml'
        settings = {'standalone': {'input': {'mode': 'dual', 'allow_irregular_frames': True}}}
        write_yaml(expert, settings)
        with self.assertRaisesRegex(ValueError, '未知字段'):
            SceneOverrides.load(expert)
        with self.assertRaisesRegex(ValueError, '未知字段'):
            SceneOverrides.from_snapshot(dict(path=str(expert), sha256='previous', values=settings))

    def test_collection_rejects_removed_algorithm_switch_aliases_and_cli_compose_overrides_them(self):
        from umi.config.collection_schema import normalize_collection
        from umi.scene.collection.config_report import effective_report

        for bad_doc, pattern in (
            (dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']),
                  processing=dict(measurements=dict(gripper_tags=dict(verified_gap_recovery=False)))), '未知字段'),
            (dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']),
                  processing=dict(backend=dict(mode='poster_vio', poster_vio=dict(robust_inertial_seed=False)))), '未知字段'),
        ):
            with self.subTest(bad_doc=bad_doc), self.assertRaisesRegex(ValueError, pattern):
                normalize_collection(bad_doc)

        collection = self.root / 'batch/collection.yaml'
        write_yaml(
            collection,
            dict(
                schema_version=2,
                processing=dict(
                    backend=dict(mode='auto', auto_order=['scene_map']),
                    tasks=dict(take_001=dict(backend=dict(mode='scene_map'))),
                ),
                capture=dict(kit='kit_001', arms=['left']),
            ),
        )
        expert_path = self.root / 'expert.yaml'
        write_yaml(expert_path, dict(poster_vio=dict(
            culling=dict(maximum_rounds=5))))
        composed = SceneOverrides.compose(expert_path, backend='poster_vio')
        self.assertIsNotNone(composed)
        restored = SceneOverrides.from_snapshot(composed.snapshot())
        self.assertEqual(restored.backend, 'poster_vio')
        self.assertEqual(restored.values['poster_vio']['culling']['maximum_rounds'], 5)

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = scene_cli.main([
                'run',
                str(collection.parent),
                '--backend',
                'poster_vio',
                '--expert-config',
                str(expert_path),
                '--show-config',
                '--json',
            ])
        self.assertEqual(code, 0)
        report = json.loads(stdout.getvalue())['configuration'][0]
        self.assertEqual(report['effective']['reconstruction_mode'], 'poster_vio')
        self.assertEqual(report['effective']['task_reconstruction_modes']['take_001'], 'poster_vio')
        self.assertEqual(report['effective']['changed_from_defaults']['poster_vio']['culling']['maximum_rounds'], 5)
        self.assertTrue(effective_report([collection], overrides=composed)[0]['effective']['tag_layout'])

    def test_scene_precedence_and_immutable_loaded_overlay(self):
        scene_path = self.root/'batch/collection.yaml'
        write_yaml(scene_path, dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(description='test', kit='rig', arms=['left', 'right']),
        ))
        override_path = self.root/'override.yaml'
        write_yaml(override_path, dict(video=dict(frame_step=4, crf=15),
                                      gripper_tags=dict(maximum_missing_frames=20)))
        overrides = SceneOverrides.load(override_path)
        override_path.write_text('{}')
        scene = scene_inputs.read_scene(scene_path, overrides=overrides)
        self.assertEqual(scene.parameters.video.frame_step, 4)
        self.assertEqual(scene.parameters.video.crf, 15)
        self.assertEqual(scene.parameters.gripper_tags.maximum_missing_frames, 20)
        self.assertEqual(scene.parameter_sources[-1], str(override_path))
        self.assertNotEqual(scene_inputs.read_scene(scene_path).parameters.video.frame_step, 4)

    def test_expert_files_reject_scene_policy_and_unsupported_sections(self):
        path = self.root / 'override.yaml'
        for values, message in (
            (dict(standalone=dict(poster_fusion=True)), r'standalone 是未知字段'),
            (dict(parameters=dict(localization=dict(minimum_fraction=.7))), r'parameters 是未知字段'),
            (dict(trajectory=dict(fusion=dict(node_stride=3))), r'trajectory 是未知字段'),
        ):
            with self.subTest(values=values):
                write_yaml(path, values)
                with self.assertRaisesRegex(ValueError, message):
                    SceneOverrides.load(path)

    def test_frozen_expert_uses_recorded_values_without_reopening_the_file(self):
        path = self.root / 'missing.yaml'
        values = dict(solver=dict(node_stride=3),
                      poster_vio=dict(minimum_training_observation_times=9),
                      scene_map=dict(mapping_poster_scale=dict(minimum_observation_times=7),
                                     localization=dict(minimum_localized_fraction=.7)))
        from umi.config.reconstruction import load_reconstruction

        frozen = SceneOverrides.from_snapshot(dict(path=str(path), sha256='frozen', values=values))
        parameters = load_reconstruction().with_overrides({
            'scene_map.poster.tag_mapping_enabled': True,
            'scene_map.poster.tag_mapping_scale_enabled': True,
        })
        effective = apply_overrides(parameters, frozen)
        self.assertEqual(effective.fusion.node_stride, 3)
        self.assertTrue(effective.scene_map.poster.tag_mapping_scale_enabled)
        self.assertEqual(effective.scene_map.mapping_poster_scale.minimum_observation_times, 7)
        self.assertEqual(effective.poster_vio.minimum_training_observation_times, 9)
        self.assertEqual(effective.scene_map.localization.minimum_localized_fraction, .7)

    def test_scene_overlay_rejects_asset_fields_and_unknown_parameters(self):
        override_path = self.root/'override.yaml'
        for declaration in (dict(kit='kit_002'), dict(video=[]), dict(fusion=dict(unknown=1)), {'video': {}, 1: 2},
                            dict(video=dict(unknown=1))):
            with self.subTest(declaration=declaration):
                write_yaml(override_path, declaration)
                with self.assertRaises(ValueError):
                    SceneOverrides.load(override_path)

    def test_backend_gap_does_not_change_the_reported_shared_default(self):
        from umi.scene.collection.config_report import effective_report

        collection = self.root / 'batch/collection.yaml'
        write_yaml(collection, dict(schema_version=2, capture=dict(kit='kit_001', arms=['left'])))
        expert = self.root / 'expert.yaml'
        threshold = dict(maximum_position_support_gap_s=1.5)
        write_yaml(expert, dict(poster_independent=threshold))
        effective = effective_report([collection], overrides=SceneOverrides.load(expert))[0]['effective']
        self.assertEqual(effective['changed_from_defaults'], dict(poster_independent=threshold))
        self.assertEqual(effective['reconstruction']['poster']['acceptance']['maximum_position_support_gap_s'],
                         read_yaml(reconstruction_config.COMMON_PATH)['poster']['acceptance']['maximum_position_support_gap_s'])

    def test_scene_show_config_never_processes_inputs(self):
        collection = self.root/'batch/collection.yaml'
        write_yaml(collection, dict(
            schema_version=2,
            processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(description='test', kit='kit_001', arms=['left', 'right']),
        ))
        before = {path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        open_path = Path.open
        collection_reads = []

        def count_reads(path, *args, **kwargs):
            if path == collection:
                collection_reads.append(path)
            return open_path(path, *args, **kwargs)

        with patch.object(scene_cli.scene_run, 'run') as run, \
             patch.object(Path, 'open', count_reads), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(scene_cli.main(['run', str(collection.parent), '--show-config', '--json', '--force']), 0)
        run.assert_not_called()
        self.assertEqual(collection_reads, [collection])
        report = json.loads(output.getvalue())
        self.assertEqual(report['scope'], 'configuration_only')
        self.assertEqual(report['configuration'][0]['effective']['reconstruction'],
                         reconstruction_config.load_reconstruction().public_dict())
        self.assertEqual(report['configuration'][0]['effective']['changed_from_defaults'], {})
        self.assertEqual({path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}, before)

    def test_scene_show_config_prints_a_summary_and_full_json_on_request(self):
        defaults = defaults_document()
        defaults['backend']['poster_vio']['base_tag'] = True
        self.enterContext(patched_defaults(self.root, defaults))
        collection = self.root/'batch/collection.yaml'
        write_yaml(collection, dict(
            schema_version=2,
            processing=dict(
                sync=dict(algorithm='kiwi'),
                backend=dict(mode='scene_map'),
                tasks=dict(take_002=dict(backend=dict(mode='poster_vio'))),
                poster=dict(layout=str(PROJECT_ROOT / 'hardware/environment_poster/environment_poster.json')),
            ),
            capture=dict(kit='kit_001', arms=['left', 'right']),
        ))
        expert = self.root/'expert.yaml'
        write_yaml(expert, dict(solver=dict(node_stride=3),
                                scene_map=dict(localization=dict(minimum_localized_fraction=0.6))))
        arguments = ['run', str(collection.parent), '--show-config', '--expert-config', str(expert)]
        with patch.object(scene_cli.scene_run, 'run') as run, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(scene_cli.main(arguments), 0)
        run.assert_not_called()
        summary = output.getvalue()
        with self.assertRaises(json.JSONDecodeError):
            json.loads(summary)
        for expected in ('  后端      scene_map\n', '  任务覆盖  take_002 → poster_vio\n',
                         '布局 auto（项目默认）', '参考手 left（项目默认）',
                         '  音频同步  开启（项目默认） · kiwi\n', '  基座标签  开启（项目默认）\n',
                         '  首尾裁剪  关闭（项目默认）\n',
                         f'  单次覆盖  {expert}\n',
                         '    solver.node_stride = 3\n',
                         '    scene_map.localization.minimum_localized_fraction = 0.6\n', '加 --json'):
            self.assertIn(expected, summary)
        with patch.object(scene_cli.scene_run, 'run'), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(scene_cli.main([*arguments, '--json']), 0)
        effective = json.loads(output.getvalue())['configuration'][0]['effective']
        self.assertEqual(effective['changed_from_defaults'], dict(
            solver=dict(node_stride=3),
            scene_map=dict(localization=dict(minimum_localized_fraction=0.6))))
        self.assertEqual(set(effective['project_defaults_used']),
                         {'map.layout', 'map.reference_arm', 'sync.mode', 'backend.poster_vio.base_tag',
                          'edge_trim.enabled'})

    def test_task_show_config_preserves_overrides_and_never_reads_recordings(self):
        from umi.scene.collection import config_report as effective_config
        from umi.scene.collection import kit as effective_config_kit
        batch = self.root / 'batch'
        task = batch / 'take_001'
        task.mkdir(parents=True)
        write_yaml(batch / 'collection.yaml', dict(
            schema_version=2,
            processing=dict(
                map=dict(layout='per_arm'),
                backend=dict(mode='scene_map'),
                poster=dict(layout=str(PROJECT_ROOT / 'hardware/environment_poster/environment_poster.json')),
                tasks=dict(take_001=dict(arms=['right'], backend=dict(mode='poster_vio'))),
            ),
            capture=dict(kit='rig', arms=['left', 'right'], description=''),
        ))
        episode = batch / '.pipeline/tasks/take_001/episode.yaml'
        write_yaml(episode, dict(schema_version=5, recordings={}))
        before = {p: p.read_bytes() for p in batch.rglob('*') if p.is_file()}
        with patch.object(effective_config_kit, 'read_kit',
                          return_value=dict(id='rig', arms=dict(left={}, right={}))), \
                patch.object(episode_inputs, 'read_recordings', side_effect=AssertionError('recording IO')):
            for target in (task, episode, episode.parent):
                with self.subTest(target=target):
                    report = effective_config.effective_report([target])[0]
                    self.assertEqual(report['scope'], 'task')
                    self.assertEqual(report['target'], str(task))
                    self.assertEqual(report['selection']['arms'], ['right'])
                    self.assertEqual(report['effective']['reconstruction_mode'], 'poster_vio')
                    self.assertEqual(report['effective']['mode'], 'shared_front')
                    self.assertEqual(report['effective']['synchronization']['method'], 'single_camera')
            batch_report = effective_config.effective_report([batch])[0]
            self.assertEqual(batch_report['selection']['arms'], ['left', 'right'])
            self.assertEqual(batch_report['effective']['reconstruction_mode'], 'scene_map')
        self.assertEqual(before, {p: p.read_bytes() for p in batch.rglob('*') if p.is_file()})

    def test_calibration_trajectory_validation_overlay_without_recordings(self):
        from umi.config import loader as config_loader

        overlay = self.root/'calibration.yaml'
        write_yaml(overlay, dict(trajectory_validation=dict(config='trajectory.yaml')))
        write_yaml(self.root/'trajectory.yaml', dict(video=dict(frame_step=3)))
        loaded = config_loader.load('calibration', overlay)
        trajectory = loaded.load_trajectory_validation(tag_size_m=.036).snapshot()['values']
        self.assertEqual(trajectory['orb']['initial_tag']['size_m'], .036)
        self.assertEqual(trajectory['video']['frame_step'], 3)
        self.assertFalse(trajectory['scene_map']['poster']['tag_fusion_enabled'])
        self.assertFalse(
            calibration_cli.inputs.c_validation_parameters().scene_map.poster.tag_mapping_enabled
        )

    def test_viewer_show_config_does_not_scan_or_listen(self):
        with patch.object(server, 'RecordingCatalog') as catalog, \
             patch.object(server, 'ThreadingHTTPServer') as http_server, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(server.main([str(self.root/'missing'), '--port', '0', '--show-config']), 0)
        catalog.assert_not_called()
        http_server.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())['effective']['port'], 0)


"""当前配置是运行输入；内部记录不覆盖配置，历史成果保持原内容。"""


class CurrentConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.f = self.enterContext(ProcessingWorkspace())
        self.batch = self.f.batch
        self.kit = kit_inputs.KITS / 'rig/kit.yaml'

    def update_calibration(self, value='updated'):
        self.f.f.device_pins['SERIAL_left']['calibration'] = value

    def test_single_mapping_has_no_left_label_and_retired_schema_is_rejected(self):
        processing_batch.prepare_batch(self.batch)
        path = self.batch / '.pipeline/manifest.yaml'
        data = read_yaml(path)
        self.assertEqual(data['schema_version'], 5)
        self.assertEqual(set(data['mapping']), {'serial', 'path', 'sha256'})
        self.assertEqual(batch_inputs.read_batch(path).mapping, {'left': data['mapping']})
        write_yaml(path, dict(data, schema_version=4, mapping={'left': data['mapping']}))
        with self.assertRaisesRegex(ValueError, 'schema_version: 5'):
            batch_inputs.read_batch(path)

    def test_changed_calibration_rebuilds_map_and_keeps_historical_result(self):
        self.assertEqual(processing.run([self.batch])[0]['status'], 'ok')
        old_session = batch_inputs.read_batch(self.batch)
        output = (self.batch / 'take_001/results').resolve()
        self.update_calibration()
        self.assertEqual(processing.run([self.batch])[0]['status'], 'ok')
        current = batch_inputs.read_batch(self.batch)
        self.assertEqual(current.kit['arms']['left']['calibration'], 'updated')
        self.assertNotEqual(current.map_version, old_session.map_version)
        self.assertNotEqual((self.batch / 'take_001/results').resolve(), output)
        self.assertFalse(output.exists())  # 被取代的运行由自动清理删除
        self.assertEqual(processing.run([self.batch])[0]['status'], 'skipped')

    def test_mapping_replacement_is_discovered_without_new_batch(self):
        processing_batch.prepare_batch(self.batch)
        source = self.batch / 'mapping/map.INSV'
        before = batch_inputs.read_batch(self.batch).mapping['left']['sha256']
        source.write_text('left_new_mapping')
        processing_batch.prepare_batch(self.batch)
        latest = batch_inputs.read_batch(self.batch)
        self.assertNotEqual(latest.mapping['left']['sha256'], before)
        self.assertEqual(latest.mapping['left']['sha256'], artifact_identity.file_hash(source))

    def test_changed_config_preview_is_readonly_and_task_entry_refreshes_it(self):
        self.assertEqual(processing.run([self.batch])[0]['status'], 'ok')
        self.update_calibration()
        before = {p: p.read_bytes() for p in self.batch.rglob('*') if p.is_file()}
        self.assertEqual(processing.run([self.batch], dry_run=True)[0]['status'], 'planned')
        self.assertEqual({p: p.read_bytes() for p in self.batch.rglob('*') if p.is_file()}, before)
        self.assertEqual(processing.run([self.batch / 'take_001'])[0]['status'], 'ok')
        self.assertEqual(batch_inputs.read_batch(self.batch).kit['arms']['left']['calibration'], 'updated')

    def test_organizer_batch_with_optional_scene_and_instruction_can_run(self):
        path = self.batch / 'collection.yaml'
        document = read_yaml(path)
        document['capture'].pop('description', None)
        document['capture'].pop('instruction', None)
        write_yaml(path, document)
        self.assertEqual(processing.run([self.batch])[0]['status'], 'ok')
        document['capture']['instruction'] = 'Pick up the cup'
        write_yaml(path, document)
        self.assertEqual(processing.run([self.batch])[0]['status'], 'ok')

    def test_tag_distance_only_change_reuses_map(self):
        import numpy as np
        from umi.perception.gripper import distance as tag_distance

        self.assertEqual(processing.run([self.batch])[0]['status'], 'ok')
        version = batch_inputs.read_batch(self.batch).map_version
        data = read_yaml(self.kit)
        data['arms']['left']['gripper']['tag_distance'] = 'tag_distance.json'
        write_json(self.kit.parent / 'tag_distance.json', dict(tag_sizes_mm={'0': 6., '1': 6.}, close_threshold_mm=20.))
        write_yaml(self.kit, data)

        def measure(request, cache, **kwargs):
            times = request.video_times_s + request.episode_offset_s
            values = np.full(len(times), 50.)
            sources = np.full(len(times), 'two_tags', dtype='<U32')
            return tag_distance.TagDistanceResult(
                tag_distance.TagDistanceSeries(times, values, sources),
                dict(valid_fraction=1., tag_sizes_mm=request.measurement['tag_sizes_mm']),
            )

        with patch.object(mapping, 'build_maps',
                side_effect=AssertionError('tag_distance-only change must not rebuild map')), \
                patch.object(tag_distance, 'measure_tag_distances', side_effect=measure), \
                patch('umi.perception.video.decode.VideoDecode.run', return_value=[]):
            self.assertEqual(processing.run([self.batch])[0]['status'], 'ok')
        self.assertEqual(batch_inputs.read_batch(self.batch).map_version, version)

    def test_configuration_change_during_fusion_keeps_the_selected_snapshot(self):
        self.assertEqual(processing.run([self.batch])[0]['status'], 'ok')
        previous = (self.batch / 'take_001/results').resolve()
        source = self.f.f.source / 'left/tcp.json'
        original_geometry = source.read_bytes()
        original_trajectory = (previous / 'left/trajectory.csv').read_bytes()
        original = scene_reconstruction.reconstruct_arm_in_scene
        def solve(*args, **kwargs):
            self.update_calibration()
            changed = json.loads(original_geometry)
            changed['T_camera_tcp']['t_m'] = [10., 0., 0.]
            write_json(source, changed)
            return original(*args, **kwargs)
        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=solve):
            result = processing.run([self.batch], force=True)
        self.assertEqual(result[0]['status'], 'ok')
        current = (self.batch / 'take_001/results').resolve()
        self.assertNotEqual(current, previous)
        record = json.loads((current / 'episode.json').read_text())
        self.assertEqual(record['kit']['arms']['left']['calibration'], 'test')
        self.assertEqual((result_paths(current).evidence / 'devices/SERIAL_left/tcp.json').read_bytes(), original_geometry)
        self.assertNotEqual(source.read_bytes(), original_geometry)
        self.assertEqual((current / 'left/trajectory.csv').read_bytes(), original_trajectory)
        self.assertFalse(previous.exists())  # 被取代的运行由自动清理删除

    def test_measurement_policy_changes_do_not_rebuild_the_map(self):
        self.assertEqual(processing.run([self.batch])[0]['status'], 'ok')
        version = batch_inputs.read_batch(self.batch).map_version
        expert = self.f.f.root / 'measurement-expert.yaml'
        write_yaml(expert, dict(gripper_tags=dict(
            maximum_missing_frames=20, minimum_valid_fraction=.6)))
        with patch.object(mapping, 'build_maps', side_effect=AssertionError('measurement policy rebuilt map')):
            self.assertEqual(processing.run([self.batch], overrides=SceneOverrides.load(expert))[0]['status'], 'ok')
        self.assertEqual(batch_inputs.read_batch(self.batch).map_version, version)


