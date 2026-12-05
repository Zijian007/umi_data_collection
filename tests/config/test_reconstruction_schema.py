"""配置读取、结构校验和项目默认值。"""

from __future__ import annotations

from umi.infra.paths import PROJECT_ROOT
import copy
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from tests.fakes.collection_defaults import defaults_document, patched_defaults
from umi.config import collection_schema
from umi.config import loader as config
from umi.config import reconstruction as reconstruction_config
from umi.config.collection_schema import normalize_collection, validate_collection_defaults
from umi.infra.files import read_yaml, write_yaml
from umi.config.parameter_models import reconstruction_leaf_paths


class CollectionDefaultsTests(unittest.TestCase):
    def test_missing_file_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                collection_schema.load_defaults(Path(directory) / 'missing.yaml')

    def test_project_file_uses_the_collection_layout(self):
        config = collection_schema.load_defaults()
        self.assertEqual(config.path, collection_schema.DEFAULT_COLLECTION_PATH.resolve())
        self.assertEqual(set(config.values), {'audio_sync', 'map', 'backend'})
        self.assertEqual(config.report(), dict(path=str(config.path), values=dict(config.values)))

    def test_normalizes_declared_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'collection_defaults.yaml'
            write_yaml(path, dict(sync=dict(mode='assumed_simultaneous', algorithm='kiwi'),
                                  map=dict(layout='shared', reference_arm='right'),
                                  backend=dict(mode='poster_vio', auto_order=['poster_vio', 'scene_map'],
                                               poster_vio=dict(base_tag=False),
                                               edge_trim=dict(enabled=True, minimum_missing_duration_s=1.5))))
            config = collection_schema.load_defaults(path)
        self.assertEqual(config.values, dict(audio_sync=dict(enabled=False, algorithm='kiwi'),
                                             map=dict(layout='shared', reference_arm='right'),
                                             backend=dict(mode='poster_vio', auto_order=('poster_vio', 'scene_map'),
                                                          base_tag_enabled=False,
                                                          edge_trim=dict(enabled=True, minimum_missing_duration_s=1.5))))

    def test_invalid_missing_and_out_of_scope_fields_are_rejected(self):
        default = read_yaml(collection_schema.DEFAULT_COLLECTION_PATH)
        for path, value in (
                (('sync', 'mode'), 'manual'),
                (('sync', 'mode'), True),
                (('sync', 'algorithm'), 'bogus'),
                (('map', 'layout'), 'bogus'),
                (('map', 'reference_arm'), 'both'),
                (('map', 'version'), 'map-v1'),
                (('map', 'poster_scale'), 'correct'),
                (('backend', 'mode'), 'bogus'),
                (('backend', 'auto_order'), []),
                (('backend', 'auto_order'), ['poster_vio', 'poster_vio']),
                (('backend', 'auto_order'), ['auto']),
                (('backend', 'poster_vio', 'base_tag'), 1),
                (('backend', 'poster_vio', 'base_tag'), {'enabled': True}),
                (('backend', 'poster_vio', 'robust_inertial_seed'), True),
                (('backend', 'edge_trim', 'enabled'), 'yes'),
                (('backend', 'edge_trim', 'minimum_missing_duration_s'), 0),
                (('backend', 'scene_map'), {}),
                (('kit',), 'kit_001'),
                (('tasks',), {}),
                (('schema_version',), 2)):
            document = deepcopy(default)
            section = document
            for key in path[:-1]:
                section = section[key]
            section[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_collection_defaults(document)
        for path in (('sync',), ('sync', 'mode'), ('sync', 'algorithm'), ('map', 'layout'), ('backend', 'mode'),
                     ('backend', 'auto_order'), ('backend', 'poster_vio', 'base_tag'),
                     ('backend', 'edge_trim'), ('backend', 'edge_trim', 'enabled'),
                     ('backend', 'edge_trim', 'minimum_missing_duration_s')):
            document = deepcopy(default)
            section = document
            for key in path[:-1]:
                section = section[key]
            section.pop(path[-1])
            with self.subTest(missing=path), self.assertRaises(ValueError):
                validate_collection_defaults(document)


class CollectionSchemaTests(unittest.TestCase):
    def base(self):
        return dict(
            kit='kit_001',
            arms=['left', 'right'],
            description='shelf',
            poster=dict(layout='poster.json', detection=True),
            backend=dict(mode='auto', scene_map=dict(poster_constraint='staged')))

    def test_reads_project_defaults_and_honors_explicit_overrides(self):
        with TemporaryDirectory() as directory:
            options = defaults_document()
            options['backend']['mode'] = 'poster_vio'
            options['map'] = dict(layout='per_arm', reference_arm='right')
            with patched_defaults(directory, options):
                document = dict(kit='kit', arms=['left'], mapping={})
                inherited = normalize_collection(document)
                overridden = normalize_collection({**document, 'backend': {'mode': 'auto'},
                                                   'map': {'layout': 'shared'}})
        self.assertEqual(inherited['reconstruction']['backend'], 'poster_vio')
        self.assertEqual(inherited['scene']['layout'], 'per_arm')
        self.assertEqual(inherited['scene']['map_reference_arm'], 'right')
        self.assertEqual(overridden['reconstruction']['backend'], 'auto')
        self.assertEqual(overridden['scene']['layout'], 'shared')
        self.assertEqual(overridden['scene']['map_reference_arm'], 'right')

    def test_edge_trim_inherits_defaults_and_honors_batch_and_task_overrides(self):
        with TemporaryDirectory() as directory:
            options = defaults_document()
            options['backend']['edge_trim'] = dict(enabled=True, minimum_missing_duration_s=1.5)
            with patched_defaults(directory, options):
                document = dict(kit='kit', arms=['left'], mapping={})
                inherited = normalize_collection(document)
                disabled = normalize_collection({**document, 'backend': {'edge_trim': {'enabled': False}}})
                task_override = normalize_collection({
                    **document,
                    'tasks': {'take_001': {'backend': {'edge_trim': {'enabled': False}}}},
                })
                self.assertEqual(inherited['reconstruction']['poster_edge_trim'],
                                 dict(enabled=True, minimum_missing_duration_s=1.5))
                self.assertEqual(disabled['reconstruction']['poster_edge_trim'], dict(enabled=False))
                self.assertEqual(task_override['tasks']['take_001']['reconstruction']['poster_edge_trim'],
                                 dict(enabled=False))

                options['backend']['edge_trim'] = dict(enabled=False, minimum_missing_duration_s=2.2)
            with patched_defaults(directory, options):
                from umi.config.collection_schema import apply_backend_options
                from umi.scene.models import Scene
                from umi.config.reconstruction import load_reconstruction

                enabled_batch = normalize_collection({**document, 'backend': {'edge_trim': {'enabled': True}}})
                scene = Scene(Path(directory) / 'collection.yaml', 'batch', 'auto', 'left',
                              {}, {}, load_reconstruction())
                applied = apply_backend_options(scene, enabled_batch['reconstruction'])
                self.assertEqual(applied.recording_trim, dict(enabled=True, minimum_missing_duration_s=2.2))

    def test_normalizes_map_poster_reconstruction_and_task_override(self):
        document = self.base()
        document['backend']['poster_vio'] = dict(base_tag=False)
        document.update(map=dict(layout='per_arm', reference_arm='right', version='map-v1'),
                        tasks=dict(take_001=dict(
                            arms=['right'], sync='assumed_simultaneous',
                            map=dict(epoch='epoch_001'),
                            backend=dict(mode='poster_vio', poster_vio=dict(base_tag=True)))))
        normalized = normalize_collection(document)
        self.assertNotIn('schema_version', normalized)
        self.assertEqual(normalized['scene']['layout'], 'per_arm')
        self.assertEqual(normalized['scene']['map_reference_arm'], 'right')
        self.assertEqual(normalized['scene']['description'], 'shelf')
        self.assertEqual(normalized['map_version'], 'map-v1')
        self.assertEqual(normalized['tasks']['take_001']['expected_arms'], ['right'])
        self.assertEqual(normalized['tasks']['take_001']['map_epoch'], 'epoch_001')
        self.assertEqual(normalized['tasks']['take_001']['synchronization'], 'assumed_simultaneous')
        self.assertEqual(normalized['tasks']['take_001']['reconstruction']['backend'], 'poster_vio')
        self.assertFalse(normalized['reconstruction']['base_tag']['enabled'])
        self.assertTrue(normalized['tasks']['take_001']['reconstruction']['base_tag']['enabled'])

    def test_omitted_poster_depends_on_backends_instead_of_organizer_layout(self):
        document = dict(kit='kit_001', arms=['left'])
        inherited = normalize_collection(document)
        explicit = {**document, 'backend': {'mode': 'auto'}}
        self.assertEqual(normalize_collection(explicit), inherited)
        self.assertEqual(normalize_collection({**explicit, 'mapping': {}}), inherited)
        self.assertNotIn('tags', normalize_collection({**explicit, 'poster': None})['scene'])
        map_only = {**explicit, 'backend': {'mode': 'auto', 'auto_order': ['scene_map']}}
        self.assertNotIn('tags', normalize_collection(map_only)['scene'])
        map_only['tasks'] = {'take_001': {'backend': {'mode': 'poster_vio'}}}
        self.assertIn('tags', normalize_collection(map_only)['scene'])

    def test_task_keys_mirror_the_batch_keys(self):
        document = self.base()
        document.update(instruction='batch instruction', tasks=dict(
            take_001={}, take_002=dict(instruction='own instruction', sync=dict(
                mode='manual', offsets_s=dict(left=0., right=.1), confirmed=True, note='checked'))))
        tasks = normalize_collection(document)['tasks']
        self.assertEqual(tasks['take_001']['instruction'], 'batch instruction')
        self.assertEqual(tasks['take_002']['instruction'], 'own instruction')
        self.assertEqual(tasks['take_002']['synchronization']['offsets_s'], dict(left=0., right=.1))

    def test_task_base_tag_switch_can_inherit_batch_setting(self):
        document = self.base()
        document['backend']['poster_vio'] = dict(base_tag=False)
        document['tasks'] = dict(take_001=dict(backend=dict(mode='poster_vio')))
        normalized = normalize_collection(document)
        self.assertNotIn('base_tag', normalized['tasks']['take_001']['reconstruction'])

    def test_arms_are_required_and_tasks_cannot_expand_them(self):
        document = self.base()
        document.pop('arms')
        with self.assertRaisesRegex(ValueError, '需要 arms'):
            normalize_collection(document)
        document['arms'] = ['right']
        document['tasks'] = dict(take_001=dict(arms=['left']))
        with self.assertRaisesRegex(ValueError, 'tasks.take_001.arms'):
            normalize_collection(document)
        for value in (None, [], ['right', 'right'], [['right']]):
            document['tasks']['take_001']['arms'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_collection(document)

    def test_batch_sync_mode_selects_the_default_for_two_arm_tasks(self):
        document = self.base()
        self.assertNotIn('audio_sync_enabled', normalize_collection(document))
        for mode, enabled in (('audio_auto', True), ('assumed_simultaneous', False)):
            document['sync'] = dict(mode=mode)
            self.assertIs(normalize_collection(document)['audio_sync_enabled'], enabled)
        document['sync'] = dict(algorithm='kiwi')
        self.assertEqual(normalize_collection(document)['audio_sync_algorithm'], 'kiwi')
        for record in (dict(mode='manual'), dict(mode=True), dict(enabled=True), dict(algorithm='other')):
            document['sync'] = record
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, r'sync'):
                normalize_collection(document)

    def test_poster_scale_replaces_the_mapping_switches(self):
        document = self.base()
        expected = dict(off=(False, False), diagnose=(True, False), correct=(True, True))
        for scale, (mapping, correction) in expected.items():
            document['map'] = dict(poster_scale=scale)
            tags = normalize_collection(document)['scene']['tags']
            with self.subTest(scale=scale):
                self.assertEqual((tags['mapping']['enabled'], tags['mapping']['scale']['enabled']),
                                 (mapping, correction))
        document['map'] = dict(poster_scale='on')
        with self.assertRaisesRegex(ValueError, 'map.poster_scale'):
            normalize_collection(document)
        document['map'] = dict(poster_scale='diagnose')
        document['poster']['detection'] = False
        with self.assertRaisesRegex(ValueError, '冲突'):
            normalize_collection(document)
        document.pop('poster')
        document['backend'] = dict(mode='scene_map')
        with self.assertRaisesRegex(ValueError, 'poster.layout'):
            normalize_collection(document)

    def test_poster_constraint_is_one_choice(self):
        document = self.base()
        for value, policy in (('staged', dict(enabled=True, method='staged')),
                              ('joint', dict(enabled=True, method='joint')), ('off', dict(enabled=False))):
            document['backend']['scene_map'] = dict(poster_constraint=value)
            with self.subTest(value=value):
                self.assertEqual(normalize_collection(document)['reconstruction']['scene_map_poster_constraint'],
                                 policy)

    def test_rejects_schema_version_and_conflicting_task_map_selectors(self):
        with self.assertRaisesRegex(ValueError, '不支持 schema_version'):
            normalize_collection(dict(schema_version=1))
        document = self.base()
        document['tasks'] = dict(take_001=dict(map=dict(epoch='e', version='v')))
        with self.assertRaisesRegex(ValueError, '不能同时'):
            normalize_collection(document)

    def test_unsupported_collection_fields_use_the_same_validation(self):
        for document, field in (
                (dict(kit='kit_001', recording=dict(arms=['left'])), 'recording'),
                (dict(kit='kit_001', arms=['left'], scene=dict(description='x')), 'scene'),
                (dict(kit='kit_001', arms=['left'], environment_poster=dict(layout_path='p.json')),
                 'environment_poster'),
                (dict(kit='kit_001', arms=['left'], map=dict(selection=dict(version='v'))), 'map.selection'),
                (dict(kit='kit_001', arms=['left'], backend=dict(mode='auto', poster_edge_trim={})),
                 'backend.poster_edge_trim'),
                (dict(kit='kit_001', arms=['left'], backend=dict(
                    mode='auto', poster_vio=dict(initialization=dict(max_observation_gap_s=3.)))),
                 'backend.poster_vio.initialization'),
                (dict(kit='kit_001', arms=['left'], tasks=dict(take_001=dict(synchronization='audio_auto'))),
                 'tasks.take_001.synchronization')):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, rf'未知字段.*{field.rsplit(".", 1)[-1]}'):
                normalize_collection(document)

    def test_rejects_unknown_backend_poster_and_task_fields(self):
        document = self.base()
        document['reconstruction'] = dict(backend='auto')
        with self.assertRaisesRegex(ValueError, '未知字段.*reconstruction'):
            normalize_collection(document)
        document.pop('reconstruction')
        for field, value in (('task_constraint', True), ('layout_path', 'p.json')):
            document['poster'][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'poster 含未知字段'):
                normalize_collection(document)
            document['poster'].pop(field)
        document['tasks'] = dict(take_001=dict(reconstruction={}))
        with self.assertRaisesRegex(ValueError, r'tasks\.take_001 含未知字段'):
            normalize_collection(document)

    def test_backend_reports_invalid_options_at_the_public_paths(self):
        document = dict(kit='kit_001', arms=['right'])
        for section, options, field in (
            ('scene_map', dict(poster_constraint='other'), 'poster_constraint'),
            ('poster_vio', dict(base_tag=None), 'base_tag'),
            ('poster_vio', dict(maximum_observation_gap_s=float('inf')), 'maximum_observation_gap_s'),
            ('poster_independent', dict(maximum_position_support_gap_s=False), 'maximum_position_support_gap_s'),
            ('poster_independent', dict(maximum_gravity_difference_deg=181), 'maximum_gravity_difference_deg'),
            ('edge_trim', dict(minimum_missing_duration_s=0), 'minimum_missing_duration_s'),
        ):
            document['backend'] = {'mode': 'auto', section: options}
            with self.subTest(section=section, field=field), self.assertRaisesRegex(ValueError, field):
                normalize_collection(document)

    def test_rejects_invalid_backend_declarations(self):
        for record in (dict(mode=True), dict(mode='auto', extra=True), 'auto'):
            document = dict(kit='kit_001', arms=['right'], backend=record)
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, 'backend'):
                normalize_collection(document)
        with self.assertRaisesRegex(ValueError, 'reconstruction'):
            normalize_collection(dict(kit='kit_001', arms=['right'], reconstruction=dict(mode='auto')))


def _leaf_paths(values: dict, prefix=()):
    for name, value in values.items():
        if isinstance(value, dict):
            yield from _leaf_paths(value, (*prefix, name))
        else:
            yield (*prefix, name)


class ReconstructionSchemaTests(unittest.TestCase):
    def test_yaml_schema_matches_reconstruction_parameter_leaves_and_max_depth(self):
        paths = reconstruction_leaf_paths()
        expected = {
            path for path in paths.values()
            if path != ('schema_version',) and path[:2] != ('scene_map', 'poster')
        }
        self.assertEqual(reconstruction_config.YAML_LEAF_PATHS, expected)
        self.assertTrue(all(len(path) <= 3 for path in paths.values()))

        def max_depth(node, depth=0):
            if isinstance(node, dict) and node:
                return max(max_depth(value, depth + 1) for value in node.values())
            return depth

        for yaml_path in sorted((PROJECT_ROOT / 'config').rglob('*.yaml')):
            with self.subTest(yaml=yaml_path.name):
                self.assertLessEqual(max_depth(read_yaml(yaml_path)), 3)

    def test_project_defaults_are_complete_and_strict(self):
        document = read_yaml(reconstruction_config.COMMON_PATH)
        self.assertEqual(document['schema_version'], reconstruction_config.SCHEMA_VERSION)
        common_fields = {key for key in reconstruction_config.YAML_LEAF_PATHS
                         if key[0] not in reconstruction_config.BACKEND_PATHS}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'common.yaml'
            for mutate, message in (
                    (lambda d: d['solver'].pop('node_stride'), '缺少字段'),
                    (lambda d: d['solver'].update(stride=5), '未知字段'),
                    (lambda d: d.update(poster_vio=dict(holdout=dict(stride=5))), '不属于此文件'),
                    (lambda d: d.update(schema_version=2), 'schema_version'),
                    (lambda d: d.update(schema_version=4.0), 'schema_version'),
                    (lambda d: d.pop('schema_version'), 'schema_version'),
                    (lambda d: d.update(trajectory={}), 'trajectory 是未知字段')):
                broken = copy.deepcopy(document)
                mutate(broken)
                write_yaml(path, broken)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    reconstruction_config._read_default_fields(path, common_fields)

    def test_backend_default_file_checks_its_own_fields(self):
        prefix = ('poster_vio',)
        fields = {key for key in reconstruction_config.YAML_LEAF_PATHS if key[:1] == prefix}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'poster_vio.yaml'
            document = read_yaml(reconstruction_config.BACKEND_PATHS['poster_vio'])
            document['frontend'].pop('maximum_features')
            write_yaml(path, document)
            with self.assertRaisesRegex(ValueError, r'poster_vio\.yaml.*缺少字段.*maximum_features'):
                reconstruction_config._read_default_fields(path, fields, prefix=prefix)
            document['poster_guidance'] = True
            write_yaml(path, document)
            with self.assertRaisesRegex(ValueError, r'poster_vio\.yaml.*poster_guidance.*未知字段'):
                reconstruction_config._read_default_fields(path, fields, prefix=prefix)

    def test_public_tree_round_trips_the_resolved_values(self):
        tree = reconstruction_config.load_reconstruction().public_dict()
        self.assertNotIn('schema_version', tree)
        document = read_yaml(reconstruction_config.COMMON_PATH)
        document.pop('schema_version')
        for name, path in reconstruction_config.BACKEND_PATHS.items():
            section = read_yaml(path)
            section.pop('schema_version', None)
            document[name] = section
        for path in reconstruction_config.OPTIONAL:
            tree_section = tree
            for key in path[:-1]:
                tree_section = tree_section[key]
            tree_section.pop(path[-1])
        self.assertEqual(tree, document)

    def test_old_expert_paths_and_schema_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'schema_version: 5'):
            reconstruction_config.validate_overlay(dict(schema_version=4), label='expert')
        for path in ('shared', 'backends', 'recording', 'measurements', 'fusion'):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, f'{path} 是未知字段'):
                reconstruction_config.validate_overlay({path: {}}, label='expert')

    def test_shared_poster_fields_reach_both_engines(self):
        parameters = reconstruction_config.load_reconstruction(
            overrides=dict(poster=dict(acceptance=dict(maximum_position_std_m=.02))))
        self.assertEqual(parameters.poster.acceptance.maximum_position_std_m, .02)

    def test_backend_gap_overrides_the_shared_default_regardless_of_yaml_order(self):
        document = dict(poster_independent=dict(maximum_position_support_gap_s=4.),
                        poster=dict(acceptance=dict(maximum_position_support_gap_s=3.)))
        origins = {}
        values = reconstruction_config.validate_overlay(document, label='expert.yaml', gap_sources=origins)
        self.assertEqual(values['poster_independent']['maximum_position_support_gap_s'], 4.)
        self.assertEqual(values['poster_vio']['maximum_position_support_gap_s'], 3.)
        self.assertEqual(origins['poster_independent.maximum_position_support_gap_s'],
                         'expert.yaml:poster_independent.maximum_position_support_gap_s')
        self.assertEqual(origins['poster_vio.maximum_position_support_gap_s'],
                         'expert.yaml:poster.acceptance.maximum_position_support_gap_s')

    def test_segment_overlays_reject_scene_only_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'segment.yaml'
            write_yaml(path, dict(scene_map=dict(localization=dict(minimum_localized_fraction=.4))))
            with self.assertRaisesRegex(ValueError, '只用于场景流程'):
                reconstruction_config.validate_overlay(read_yaml(path), label=str(path), trajectory_only=True)
            write_yaml(path, dict(poster=dict(acceptance=dict(maximum_position_std_m=.02))))
            self.assertEqual(
                reconstruction_config.validate_overlay(
                    read_yaml(path), label=str(path), trajectory_only=True)['poster']['acceptance']['maximum_position_std_m'],
                .02,
            )

    def test_all_config_yaml_files_stay_flat_within_depth_three(self):
        def mapping_depth(value) -> int:
            if isinstance(value, dict):
                return 1 + max((mapping_depth(child) for child in value.values()), default=0)
            return 0

        config_files = sorted((PROJECT_ROOT / 'config').rglob('*.yaml'))
        self.assertTrue(config_files)
        for path in config_files:
            with self.subTest(config=str(path.relative_to(PROJECT_ROOT))):
                depth = mapping_depth(read_yaml(path))
                self.assertLessEqual(depth, 3, f'{path} nesting depth {depth} exceeds 3')


