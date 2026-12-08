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
from umi.config.collection_schema import (
    BackendPolicy,
    EdgeTrimPatch,
    EdgeTrimPolicy,
    MapPolicy,
    SyncPolicy,
    normalize_collection,
    validate_collection_defaults,
)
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
        self.assertEqual(set(config.report()['values']), {'sync', 'map', 'poster', 'edge_trim', 'backend'})
        self.assertTrue(collection_schema.default_poster_layout().exists())
        self.assertTrue(config.poster.layout.endswith(('.json', '.pdf')))

    def test_normalizes_declared_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'collection_defaults.yaml'
            write_yaml(path, dict(
                sync=dict(mode='assumed_simultaneous', algorithm='kiwi'),
                map=dict(layout='shared', reference_arm='right'),
                poster=dict(layout='hardware/environment_poster/poster_1000x1500mm_7x11_tag100mm/poster_1000x1500mm_7x11_tag100mm.json'),
                edge_trim=dict(enabled=True, minimum_missing_duration_s=1.5),
                backend=dict(mode='poster_vio', auto_order=['poster_vio', 'scene_map'],
                             poster_vio=dict(base_tag=False)),
            ))
            config = collection_schema.load_defaults(path)
        self.assertEqual(config.sync, SyncPolicy(mode='assumed_simultaneous', algorithm='kiwi'))
        self.assertEqual(config.map, MapPolicy(layout='shared', reference_arm='right'))
        self.assertEqual(config.poster.layout, 'hardware/environment_poster/poster_1000x1500mm_7x11_tag100mm/poster_1000x1500mm_7x11_tag100mm.json')
        self.assertEqual(config.edge_trim, EdgeTrimPolicy(enabled=True, minimum_missing_duration_s=1.5))
        self.assertEqual(config.backend, BackendPolicy(
            mode='poster_vio', auto_order=('poster_vio', 'scene_map'), poster_vio_base_tag=False,
        ))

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
                (('poster', 'layout'), ''),
                (('poster', 'layout'), 123),
                (('poster', 'detection'), True),
                (('edge_trim', 'enabled'), 'yes'),
                (('edge_trim', 'minimum_missing_duration_s'), 0),
                (('backend', 'mode'), 'bogus'),
                (('backend', 'auto_order'), []),
                (('backend', 'auto_order'), ['poster_vio', 'poster_vio']),
                (('backend', 'auto_order'), ['auto']),
                (('backend', 'poster_vio', 'base_tag'), 1),
                (('backend', 'poster_vio', 'base_tag'), {'enabled': True}),
                (('backend', 'poster_vio', 'robust_inertial_seed'), True),
                (('backend', 'edge_trim'), dict(enabled=False)),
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
        for path in (('sync',), ('sync', 'mode'), ('sync', 'algorithm'), ('map', 'layout'),
                     ('poster',), ('poster', 'layout'),
                     ('edge_trim',), ('edge_trim', 'enabled'), ('edge_trim', 'minimum_missing_duration_s'),
                     ('backend', 'mode'), ('backend', 'auto_order'), ('backend', 'poster_vio', 'base_tag')):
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
            schema_version=2,
            capture=dict(kit='kit_001', arms=['left', 'right'], description='shelf'),
            processing=dict(
                poster=dict(layout='poster.json', detection=True),
                backend=dict(mode='auto', scene_map=dict(poster_constraint='staged')),
            ),
        )

    def test_reads_project_defaults_and_honors_explicit_overrides(self):
        with TemporaryDirectory() as directory:
            options = defaults_document()
            options['backend']['mode'] = 'poster_vio'
            options['map'] = dict(layout='per_arm', reference_arm='right')
            with patched_defaults(directory, options):
                minimal = dict(schema_version=2, capture=dict(kit='kit', arms=['left'], mapping={}))
                inherited = normalize_collection(minimal)
                empty_processing = normalize_collection({**minimal, 'processing': {}})
                overridden = normalize_collection({
                    **minimal,
                    'processing': {'backend': {'mode': 'auto'}, 'map': {'layout': 'shared', 'reference_arm': 'right'}},
                })
        self.assertEqual(inherited, empty_processing)
        self.assertEqual(inherited.backend.mode, 'poster_vio')
        self.assertEqual(inherited.map.layout, 'per_arm')
        self.assertEqual(inherited.map.reference_arm, 'right')
        self.assertEqual(overridden.backend.mode, 'auto')
        self.assertEqual(overridden.map.layout, 'shared')
        self.assertEqual(overridden.map.reference_arm, 'right')

    def test_edge_trim_inherits_field_by_field_across_default_batch_and_task(self):
        from umi.config.collection_schema import apply_backend_options
        from umi.config.reconstruction import load_reconstruction
        from umi.scene.models import Scene

        with TemporaryDirectory() as directory:
            options = defaults_document()
            options['edge_trim'] = dict(enabled=False, minimum_missing_duration_s=1.0)
            with patched_defaults(directory, options):
                minimal = dict(schema_version=2, capture=dict(kit='kit', arms=['left']))
                # 1. Batch partial override: only enabled=true -> inherits minimum_missing_duration_s=1.0
                batch_enabled = normalize_collection({**minimal, 'processing': {'edge_trim': {'enabled': True}}})
                self.assertEqual(batch_enabled.edge_trim, EdgeTrimPolicy(enabled=True, minimum_missing_duration_s=1.0))

                # 2. Batch full override + task partial override: task only sets minimum_missing_duration_s=0.5 -> keeps enabled=True
                spec = normalize_collection({
                    **minimal,
                    'processing': {
                        'edge_trim': {'enabled': True, 'minimum_missing_duration_s': 2.0},
                        'tasks': {
                            'take_001': {'edge_trim': {'minimum_missing_duration_s': 0.5}},
                            'take_002': {'edge_trim': {'enabled': False}},
                        },
                    },
                })
                scene = Scene(
                    Path(directory) / 'collection.yaml', 'batch', 'auto', 'left',
                    {}, {}, load_reconstruction(), edge_trim=spec.edge_trim,
                )
                task1 = apply_backend_options(scene, spec.tasks['take_001'].backend, edge_trim=spec.tasks['take_001'].edge_trim)
                task2 = apply_backend_options(scene, spec.tasks['take_002'].backend, edge_trim=spec.tasks['take_002'].edge_trim)
                self.assertEqual(task1.edge_trim, EdgeTrimPolicy(enabled=True, minimum_missing_duration_s=0.5))
                self.assertEqual(task2.edge_trim, EdgeTrimPolicy(enabled=False, minimum_missing_duration_s=2.0))
                self.assertEqual(task2.edge_trim.to_reuse_dict(), {})

            options['edge_trim'] = dict(enabled=True, minimum_missing_duration_s=1.5)
            with patched_defaults(directory, options):
                inherited = normalize_collection(minimal)
                disabled = normalize_collection({**minimal, 'processing': {'edge_trim': {'enabled': False}}})
                self.assertEqual(inherited.edge_trim, EdgeTrimPolicy(enabled=True, minimum_missing_duration_s=1.5))
                self.assertEqual(disabled.edge_trim, EdgeTrimPolicy(enabled=False, minimum_missing_duration_s=1.5))
                self.assertEqual(disabled.edge_trim.to_reuse_dict(), {})

    def test_normalizes_map_poster_reconstruction_and_task_override(self):
        document = self.base()
        document['processing']['backend']['poster_vio'] = dict(base_tag=False)
        document['processing'].update(
            map=dict(layout='per_arm', reference_arm='right', version='map-v1'),
            tasks=dict(take_001=dict(
                arms=['right'], sync='assumed_simultaneous',
                map=dict(epoch='epoch_001'),
                backend=dict(mode='poster_vio', poster_vio=dict(base_tag=True)),
            )),
        )
        normalized = normalize_collection(document)
        self.assertEqual(normalized.map.layout, 'per_arm')
        self.assertEqual(normalized.map.reference_arm, 'right')
        self.assertEqual(normalized.description, 'shelf')
        self.assertEqual(normalized.map.version, 'map-v1')
        self.assertEqual(normalized.tasks['take_001'].arms, ('right',))
        self.assertEqual(normalized.tasks['take_001'].map_epoch, 'epoch_001')
        self.assertEqual(normalized.tasks['take_001'].synchronization, 'assumed_simultaneous')
        self.assertEqual(normalized.tasks['take_001'].backend.mode, 'poster_vio')
        self.assertFalse(normalized.backend.poster_vio_base_tag)
        self.assertTrue(normalized.tasks['take_001'].backend.poster_vio_base_tag)

    def test_omitted_poster_depends_on_backends_instead_of_organizer_layout(self):
        document = dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']))
        inherited = normalize_collection(document)
        explicit = {**document, 'processing': {'backend': {'mode': 'auto'}}}
        self.assertEqual(normalize_collection(explicit).backend, inherited.backend)
        self.assertIsNone(normalize_collection({**document, 'processing': {'poster': None}}).poster.layout)
        map_only = {**document, 'processing': {'backend': {'mode': 'auto', 'auto_order': ['scene_map']}}}
        self.assertIsNone(normalize_collection(map_only).poster.layout)
        map_only['processing']['tasks'] = {'take_001': {'backend': {'mode': 'poster_vio'}}}
        self.assertIsNotNone(normalize_collection(map_only).poster.layout)

    def test_task_keys_mirror_the_batch_keys(self):
        document = self.base()
        document['capture']['instruction'] = 'batch instruction'
        document['processing']['tasks'] = dict(
            take_001={},
            take_002=dict(instruction='own instruction', sync=dict(
                mode='manual', offsets_s=dict(left=0., right=.1), confirmed=True, note='checked',
            )),
        )
        tasks = normalize_collection(document).tasks
        self.assertEqual(tasks['take_001'].instruction, 'batch instruction')
        self.assertEqual(tasks['take_002'].instruction, 'own instruction')
        self.assertEqual(tasks['take_002'].synchronization['offsets_s'], dict(left=0., right=.1))

    def test_task_base_tag_switch_can_inherit_batch_setting(self):
        document = self.base()
        document['processing']['backend']['poster_vio'] = dict(base_tag=False)
        document['processing']['tasks'] = dict(take_001=dict(backend=dict(mode='poster_vio')))
        normalized = normalize_collection(document)
        self.assertIsNone(normalized.tasks['take_001'].backend.poster_vio_base_tag)

    def test_arms_are_required_and_tasks_cannot_expand_them(self):
        document = self.base()
        document['capture'].pop('arms')
        with self.assertRaisesRegex(ValueError, '需要 arms'):
            normalize_collection(document)
        document['capture']['arms'] = ['right']
        document['processing']['tasks'] = dict(take_001=dict(arms=['left']))
        with self.assertRaisesRegex(ValueError, r'tasks\.take_001\.arms'):
            normalize_collection(document)
        for value in (None, [], ['right', 'right'], [['right']]):
            document['processing']['tasks']['take_001']['arms'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_collection(document)

    def test_batch_sync_mode_selects_the_default_for_two_arm_tasks(self):
        document = self.base()
        self.assertIsNone(normalize_collection(document).sync.audio_enabled)
        for mode, enabled in (('audio_auto', True), ('assumed_simultaneous', False)):
            document['processing']['sync'] = dict(mode=mode)
            self.assertIs(normalize_collection(document).sync.audio_enabled, enabled)
        document['processing']['sync'] = dict(algorithm='kiwi')
        self.assertEqual(normalize_collection(document).sync.algorithm, 'kiwi')
        for record in (dict(mode='manual'), dict(mode=True), dict(enabled=True), dict(algorithm='other')):
            document['processing']['sync'] = record
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, r'sync'):
                normalize_collection(document)

    def test_poster_scale_replaces_the_mapping_switches(self):
        document = self.base()
        expected = dict(off=(False, False), diagnose=(True, False), correct=(True, True))
        for scale, (mapping, correction) in expected.items():
            document['processing']['map'] = dict(layout='auto', reference_arm='left', poster_scale=scale)
            spec = normalize_collection(document)
            tags = spec.poster.to_scene_tags(spec.map.poster_scale)
            with self.subTest(scale=scale):
                self.assertEqual((tags['mapping']['enabled'], tags['mapping']['scale']['enabled']),
                                 (mapping, correction))
        document['processing']['map'] = dict(layout='auto', reference_arm='left', poster_scale='on')
        with self.assertRaisesRegex(ValueError, 'map.poster_scale'):
            normalize_collection(document)
        document['processing']['map'] = dict(layout='auto', reference_arm='left', poster_scale='diagnose')
        document['processing']['poster']['detection'] = False
        with self.assertRaisesRegex(ValueError, '冲突'):
            normalize_collection(document)
        document['processing'].pop('poster')
        document['processing']['backend'] = dict(mode='scene_map')
        with self.assertRaisesRegex(ValueError, 'poster.layout'):
            normalize_collection(document)

    def test_poster_constraint_is_one_choice(self):
        document = self.base()
        for value, enabled in (('staged', True), ('joint', True), ('off', False)):
            document['processing']['backend']['scene_map'] = dict(poster_constraint=value)
            with self.subTest(value=value):
                backend = normalize_collection(document).backend
                self.assertEqual((backend.scene_map_poster_constraint, backend.scene_map_poster_constraint_enabled),
                                 (value, enabled))

    def test_rejects_flat_unversioned_non_v2_and_conflicting_task_map_selectors(self):
        with self.assertRaisesRegex(ValueError, 'schema_version: 2'):
            normalize_collection(dict(kit='kit_001', arms=['left']))
        with self.assertRaisesRegex(ValueError, '不支持 schema_version'):
            normalize_collection(dict(schema_version=1, capture=dict(kit='kit_001', arms=['left'])))
        with self.assertRaisesRegex(ValueError, 'processing 必须是配置表'):
            normalize_collection(dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']), processing=None))
        document = self.base()
        document['processing']['tasks'] = dict(take_001=dict(map=dict(epoch='e', version='v')))
        with self.assertRaisesRegex(ValueError, '不能同时'):
            normalize_collection(document)

    def test_unsupported_collection_fields_use_the_same_validation(self):
        for document, field in (
                (dict(schema_version=2, capture=dict(kit='kit_001', recording=dict(arms=['left']))), 'recording'),
                (dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']), processing=dict(scene=dict(description='x'))), 'scene'),
                (dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']), processing=dict(environment_poster=dict(layout_path='p.json'))),
                 'environment_poster'),
                (dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']), processing=dict(map=dict(selection=dict(version='v')))), 'map.selection'),
                (dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']), processing=dict(backend=dict(mode='auto', edge_trim={}))),
                 'backend.edge_trim'),
                (dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']), processing=dict(backend=dict(mode='auto', poster_independent={}))),
                 'backend.poster_independent'),
                (dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']), processing=dict(backend=dict(
                    mode='auto', poster_vio=dict(maximum_observation_gap_s=3.)))),
                 'backend.poster_vio.maximum_observation_gap_s'),
                (dict(schema_version=2, capture=dict(kit='kit_001', arms=['left']), processing=dict(tasks=dict(take_001=dict(synchronization='audio_auto')))),
                 'tasks.take_001.synchronization')):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, rf'未知字段.*{field.rsplit(".", 1)[-1]}'):
                normalize_collection(document)

    def test_rejects_unknown_backend_poster_and_task_fields(self):
        document = self.base()
        document['processing']['reconstruction'] = dict(backend='auto')
        with self.assertRaisesRegex(ValueError, '未知字段.*reconstruction'):
            normalize_collection(document)
        document['processing'].pop('reconstruction')
        for field, value in (('task_constraint', True), ('layout_path', 'p.json')):
            document['processing']['poster'][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'poster 含未知字段'):
                normalize_collection(document)
            document['processing']['poster'].pop(field)
        document['processing']['tasks'] = dict(take_001=dict(reconstruction={}))
        with self.assertRaisesRegex(ValueError, r'tasks\.take_001 含未知字段'):
            normalize_collection(document)

    def test_backend_and_edge_trim_report_invalid_options_at_public_paths(self):
        for section, options, field in (
            ('scene_map', dict(poster_constraint='other'), 'poster_constraint'),
            ('poster_vio', dict(base_tag=None), 'base_tag'),
        ):
            document = dict(
                schema_version=2,
                capture=dict(kit='kit_001', arms=['right']),
                processing=dict(backend={'mode': 'auto', section: options}),
            )
            with self.subTest(section=section, field=field), self.assertRaisesRegex(ValueError, field):
                normalize_collection(document)
        with self.assertRaisesRegex(ValueError, 'minimum_missing_duration_s'):
            normalize_collection(dict(
                schema_version=2,
                capture=dict(kit='kit_001', arms=['right']),
                processing=dict(edge_trim=dict(minimum_missing_duration_s=0)),
            ))

    def test_rejects_invalid_backend_declarations(self):
        for record in (dict(mode=True), dict(mode='auto', extra=True), 'auto'):
            document = dict(schema_version=2, capture=dict(kit='kit_001', arms=['right']), processing=dict(backend=record))
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, 'backend'):
                normalize_collection(document)
        with self.assertRaisesRegex(ValueError, 'reconstruction'):
            normalize_collection(dict(schema_version=2, capture=dict(kit='kit_001', arms=['right']), processing=dict(reconstruction=dict(mode='auto'))))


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


