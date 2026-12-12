"""启动入口、依赖边界和仓库约定。"""

from __future__ import annotations

from tests.fakes.scene_workspace import ProcessingWorkspace, SceneWorkflowWorkspace
import ast
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tests.fakes.registry import write_task_configuration
from umi.apps.solve import build_parser
from umi.viewer.recordings import RecordingCatalog
from umi.viewer.recordings import capture_status
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.infra.paths import KITS_ROOT, PROJECT_ROOT
from umi.store import runs as episodes
from umi.scene import schedule as processing
from umi.scene import schedule as workflow
from umi.scene.collection import batch as batch_inputs
from umi.scene.collection import batch as batch_inputs_task_manifest
from umi.scene.collection import task as episode_inputs
from umi.scene.collection import batch as processing_batch
from umi.scene.collection.resolve import SceneOverrides
from umi.scene.collection.resolve import apply_overrides
from umi.scene.maps import versions as map_repository
from umi.scene.collection.batch import episode_paths as discover_episode_paths
from umi.scene.collection.task import read_episode as read_task_episode
from umi.store import layout


ROOT = PROJECT_ROOT


CURRENT_DOCS = (
    'README.md', 'config/README.md', 'hardware/kits/README.md', 'tasks/README.md',
    'hardware/calibration_targets/README.md', 'hardware/environment_poster/README.md',
    *(str(path.relative_to(ROOT)) for path in sorted((ROOT / 'docs').rglob('*.md'))),
    'umi/calibration/README.md', 'umi/viewer/README.md', 'umi/export/README.md',
    'umi/scene/README.md', 'umi/reconstruction/local_orb/README.md',
    'umi/reconstruction/backends/poster_vio/README.md',
    'umi/reconstruction/backends/poster_independent/README.md',
    'umi/reconstruction/backends/scene_map/README.md',
    'umi/reconstruction/estimation/README.md',
    'umi/perception/README.md', 'umi/perception/gripper/README.md',
    'tools/insv_organizer/README.md',
    *(str(path.relative_to(ROOT)) for path in sorted((ROOT / 'tools/insv_organizer/docs').glob('*.md'))),
)


class DocumentationContractsTests(unittest.TestCase):
    def test_current_document_links_resolve(self):
        for name in CURRENT_DOCS:
            path = ROOT / name
            for target in re.findall(r'\]\(([^\s)]+)\)', path.read_text()):
                if target.startswith(('#', 'http:', 'https:', 'codex:')):
                    continue
                target = target.split('#', 1)[0]
                with self.subTest(document=name, target=target):
                    self.assertTrue((path.parent / target).exists())

    def test_marked_examples_use_production_config_and_cli_parsers(self):
        from ruamel.yaml import YAML
        counts = dict.fromkeys(('scene-expert', 'solve-run', 'collection'), 0)
        for name in CURRENT_DOCS:
            for kind, language, source in re.findall(
                    r'<!-- check: ([\w-]+) -->\s*```(\w+)\n(.*?)```', (ROOT / name).read_text(), re.S):
                with self.subTest(document=name, kind=kind):
                    self.assertIn(kind, counts)
                    counts[kind] += 1
                    if kind == 'scene-expert':
                        self.assertEqual(language, 'yaml')
                        document = YAML(typ='safe').load(source)
                        # 使用正常加载入口，无副本 schema 或模拟配置解析器。
                        with tempfile.TemporaryDirectory() as temporary:
                            path = Path(temporary) / 'expert.yaml'
                            write_yaml(path, document)
                            from umi.config.reconstruction import load_reconstruction
                            apply_overrides(load_reconstruction(), SceneOverrides.load(path))
                    elif kind == 'collection':
                        from umi.config.collection_schema import normalize_collection
                        normalize_collection(YAML(typ='safe').load(source))
                    else:
                        command = shlex.split(source.replace('\\\n', ' '))
                        self.assertEqual(command.pop(0), './umi-solve.sh')
                        parsed = build_parser().parse_args(command)
                        self.assertTrue(parsed.paths)
                        self.assertTrue(parsed.json)
        self.assertTrue(all(counts.values()))

    def test_templates_are_valid_examples_and_excluded_from_discovery(self):
        from umi.viewer.recordings import RecordingCatalog
        from umi.config.collection_schema import normalize_collection
        from umi.scene.collection import kit as kit_inputs
        from umi.store import layout as batch_processing_layout
        normalize_collection(read_yaml(ROOT / 'tasks/example_task/collection.example.yaml'))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks_dir = root / 'tasks'
            shutil.copytree(ROOT / 'tasks/example_task', tasks_dir / 'example_task')
            write_yaml(root / 'kits/example_kit/kit.example.yaml',
                       dict(arms=dict(right=dict(serial='EXAMPLE', gripper=dict(flange_camera='flange_camera.json')))))
            with patch.object(kit_inputs, 'KITS', root / 'kits'), self.assertRaises(OSError):
                kit_inputs.read_kit('example_kit')
            self.assertEqual(batch_processing_layout.configured_batches([tasks_dir / 'example_task']), [])
            self.assertEqual(discover_episode_paths([tasks_dir]), [])
            self.assertEqual(RecordingCatalog(tasks_dir).scan()['recordings'], [])

    def test_yaml_scalar_keys_have_user_facing_comments(self):
        # YAML defaults and examples are user-facing; every scalar declaration
        # must state its unit, candidate values, default or special-value rule.
        import re
        paths = [* (ROOT / 'config').rglob('*.yaml'),
                 * KITS_ROOT.glob('*/kit.yaml'),
                 * (ROOT / 'tasks/example_task').rglob('collection*.yaml')]
        for path in paths:
            if '.pipeline' in path.parts:
                continue
            for number, line in enumerate(path.read_text().splitlines(), 1):
                match = re.match(r'^\s*[A-Za-z_][\w-]*:(?:\s*(.*))?$', line)
                if match and (match.group(1) or '').strip() and '#' not in line:
                    self.fail(f'{path}:{number} scalar YAML key lacks a comment: {line.strip()}')

    def test_scene_call_chain_references_existing_functions(self):
        # 指南的明确阅读入口必须存在；解析 AST，不导入或启动求解器。
        references = {
            'scene/maps/binding.py': ('select_map',),
            'scene/episode/routing.py': ('choose',),
            'reconstruction/backends/scene_map/task.py': ('execute_task', 'solve_arm', 'finish_task'),
            'reconstruction/backends/poster_independent/task.py': ('execute_task', 'solve_task'),
            'scene/episode/run.py': ('run_episode', 'write_arm_result'),
            'scene/episode/publish.py': ('write_bimanual_trajectory', 'write_episode_result'),
            'scene/collection/batch.py': ('read_inputs', 'make_record', 'save_record'),
        }
        guide = (ROOT / 'umi/scene/README.md').read_text()
        for module, functions in references.items():
            tree = ast.parse((ROOT / 'umi' / module).read_text())
            defined = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
            for function in functions:
                with self.subTest(module=module, function=function):
                    self.assertIn(function, defined)
                    self.assertIn(function, guide)

    def test_current_documents_exclude_machine_local_paths(self):
        forbidden = (
            '/mnt/sda/', 'zijianwang', 'umi_traj_out/', 'umi_calib_out/',
            'umi-scene.sh', 'umi/apps/scene.py', 'scenes_root', 'scene_jobs', 'repo_id_namespace',
        )
        for name in CURRENT_DOCS:
            text = (ROOT / name).read_text(encoding='utf-8')
            for token in forbidden:
                with self.subTest(document=name, token=token):
                    self.assertNotIn(token, text)

    def test_example_expert_configs_load_with_production_parser(self):
        from umi.config.reconstruction import load_reconstruction

        examples = sorted((ROOT / 'docs/examples').glob('*.yaml'))
        self.assertTrue(examples)
        for path in examples:
            with self.subTest(example=path.name):
                apply_overrides(load_reconstruction(), SceneOverrides.load(path))


class SharedBoundaryTests(unittest.TestCase):
    def test_domain_packages_do_not_eagerly_import_solvers_or_add_compatibility_exports(self):
        script = '''import importlib, sys
packages = ('umi.perception.poster', 'umi.reconstruction.estimation.fusion',
            'umi.reconstruction.estimation.fixed_map',
            'umi.reconstruction.backends',
            'umi.reconstruction.backends.poster_vio',
            'umi.reconstruction.backends.poster_independent',
            'umi.reconstruction.backends.scene_map',
            'umi.scene.maps', 'umi.perception.gripper', 'umi.scene.episode.inputs',
            'umi.scene', 'umi.viewer')
for name in packages:
    package = importlib.import_module(name)
    assert package.__file__.endswith('/__init__.py'), name
    assert not hasattr(package, 'solve'), name
    assert not hasattr(package, 'MarkerDetector'), name
    assert not hasattr(package, 'read_episode'), name
    assert not hasattr(package, '__getattr__'), name
assert not {'numpy', 'cv2', 'gtsam'} & sys.modules.keys()
print('lightweight')
'''
        with tempfile.TemporaryDirectory() as temp:
            import os
            result = subprocess.run([sys.executable, '-c', script], cwd=temp,
                env=dict(os.environ, PYTHONPATH=str(PROJECT_ROOT)), capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), 'lightweight')
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_mapping_and_shared_cache_do_not_depend_on_workflows(self):
        for path in (PROJECT_ROOT / 'umi/reconstruction/orb_mapping.py', PROJECT_ROOT / 'umi/store/cache.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith(('umi.calibration', 'umi.scene')), str(path))

    def test_shared_visual_code_has_no_business_module_dependencies(self):
        perception = PROJECT_ROOT / 'umi/perception'
        paths = [path for path in perception.rglob('*.py')
                 if not path.relative_to(perception).parts[0] in ('gripper', 'audio')]
        paths.append(PROJECT_ROOT / 'umi/reconstruction/estimation/poster_factors.py')
        for path in paths:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith(('umi.calibration', 'umi.scene', 'umi.apps', 'umi.perception.gripper')), str(path))

    def test_camera_assets_and_models_do_not_import_calibration_or_trajectory_applications(self):
        forbidden = ('umi.calibration', 'umi.scene', 'umi.apps', 'umi.store', 'umi.reconstruction.estimation')
        for path in (PROJECT_ROOT / 'umi/devices').rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module:
                    modules = (node.module,)
                elif isinstance(node, ast.Import):
                    modules = tuple(alias.name for alias in node.names)
                else:
                    continue
                self.assertFalse(any(name == prefix or name.startswith(prefix + '.')
                                     for name in modules for prefix in forbidden), str(path))

    def test_vio_and_fixed_map_algorithms_do_not_import_application_modules(self):
        estimation = PROJECT_ROOT / 'umi/reconstruction/estimation'
        files = [*((PROJECT_ROOT / 'umi/reconstruction/backends/poster_vio').rglob('*.py')),
                 *estimation.joinpath('fixed_map').rglob('*.py'),
                 estimation / 'inertial.py']
        forbidden = ('umi.calibration', 'umi.scene', 'umi.apps', 'umi.config.loader')
        for path in files:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    modules = (node.module or '',)
                elif isinstance(node, ast.Import):
                    modules = tuple(alias.name for alias in node.names)
                else:
                    continue
                if isinstance(node, ast.ImportFrom) and node.module == 'umi.config':
                    modules += tuple(f'{node.module}.{alias.name}' for alias in node.names)
                self.assertFalse(any(module == prefix or module.startswith(prefix + '.')
                                     for module in modules for prefix in forbidden), str(path))

    def test_scene_dispatch_does_not_load_poster_vio_before_selecting_it(self):
        script = (
            "import sys\n"
            "from umi.scene.episode import routing as estimation\n"
            "assert 'poster_vio' in estimation.ESTIMATORS\n"
            "for name in ('poster_vio', 'poster_independent', 'scene_map'):\n"
            "    assert f'umi.reconstruction.backends.{name}' not in sys.modules, name\n"
            "    assert f'umi.reconstruction.backends.{name}.task' not in sys.modules, name\n"
        )
        result = subprocess.run([sys.executable, '-c', script], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_importing_fusion_and_merge_tools_does_not_execute_or_create_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            script = "import sys; sys.argv=['tool','invalid']; from umi.reconstruction.estimation.fusion import solver as fusion; from umi.reconstruction.local_orb import fusion_runner; from umi.perception.orb import merge; print('imported')"
            import os
            environment = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT))
            result = subprocess.run([sys.executable, '-c', script], cwd=temp, env=environment, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), 'imported')
            self.assertEqual(list(Path(temp).iterdir()), [])


class InternalLayoutTests(unittest.TestCase):

    def test_legacy_manifest_locations_are_not_discovered_or_loaded(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary) / 'shelf/batch_001'
            task = batch / 'take_001'
            write_yaml(batch / 'manifest.yaml', {})
            self.assertFalse(layout.is_batch(batch))
            write_yaml(batch / 'batch.yaml', {})
            self.assertFalse(layout.is_batch(batch))
            write_yaml(batch / 'collection.yaml', dict(
                schema_version=2,
                processing=dict(map=dict(layout='shared'), backend=dict(mode='scene_map')),
                capture=dict(kit='rig', arms=['left'])))
            for old in (task / 'episode.yaml', task / '.pipeline/episode.yaml'):
                write_yaml(old, {})
                with self.subTest(path=old), self.assertRaisesRegex(ValueError, '旧清单位置'):
                    episode_inputs.read_episode(old)
            with self.assertRaisesRegex(ValueError, '旧清单位置'):
                batch_inputs.read_batch(batch / 'manifest.yaml')
            current = batch / '.pipeline/tasks/take_001/episode.yaml'
            self.assertEqual(layout.manifest(task, 'episode.yaml'), current)
            self.assertFalse(current.exists())
            self.assertEqual(discover_episode_paths([batch]), [])

    def test_legacy_state_and_run_locations_are_not_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary) / 'shelf/batch_001'
            task = batch / 'take_001'
            write_yaml(batch / 'collection.yaml', dict(
                schema_version=2,
                processing=dict(map=dict(layout='shared'), backend=dict(mode='scene_map')),
                capture=dict(kit='rig', arms=['left'])))
            write_yaml(batch / 'batch.yaml', {})
            for old in (task / 'state.json', task / '.pipeline/state.json'):
                write_json(old, dict(attempt=dict(status='ok')))
            self.assertEqual(layout.read_state(task), {})
            for old_run in (task / 'runs/old', task / '.pipeline/runs/old',
                            layout.metadata(batch / 'take_002', 'runs/old')):
                write_json(layout.metadata(task, 'state.json'), dict(
                    attempt=dict(run=layout.run_reference(task, old_run))))
                with self.subTest(run=old_run), self.assertRaisesRegex(ValueError, '超出所属目录'):
                    layout.read_state(task)
            current = layout.metadata(task, 'runs/current')
            write_json(current / 'error.json', dict(reason='current diagnostic'))
            write_json(layout.metadata(task, 'state.json'), dict(
                attempt=dict(run=layout.run_reference(task, current))))
            self.assertEqual(layout.read_state(task)['attempt']['reason'], 'current diagnostic')

    def test_task_annotations_live_in_collection_yaml(self):
        fixture = self.enterContext(SceneWorkflowWorkspace())
        record = read_yaml(fixture.episode_path)
        for field, value in dict(instruction='拿起盒子', arms=['right'],
                                 synchronization={}).items():
            write_yaml(fixture.episode_path, dict(record, **{field: value}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'episode 字段'):
                episode_inputs.read_episode(fixture.episode_path)
        write_yaml(fixture.episode_path, record)
        write_task_configuration(fixture.task_root, dict(instruction='拿起盒子'))
        self.assertEqual(episode_inputs.read_episode(fixture.episode_path).instruction, '拿起盒子')

    def test_video_discovery_only_uses_arm_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            task = Path(temporary)
            for name in ('videos', 'left', 'right'):
                (task / name).mkdir()
            self.assertEqual(batch_inputs_task_manifest.task_video_sources(task), [task / 'left', task / 'right'])

    def test_unchanged_import_does_not_write_another_report_or_visible_metadata(self):
        fixture = self.enterContext(ProcessingWorkspace())
        processing_batch.prepare_batch(fixture.batch)
        report = layout.metadata(fixture.batch, 'import.json')
        before = (report.read_bytes(), report.stat().st_mtime_ns)
        processing_batch.prepare_batch(fixture.batch)
        self.assertEqual((report.read_bytes(), report.stat().st_mtime_ns), before)
        self.assertEqual({p.name for p in fixture.batch.iterdir()}, {'collection.yaml', 'mapping', 'take_001', '.pipeline'})
        take = fixture.batch / 'take_001'
        self.assertEqual({p.name for p in take.iterdir()}, {'left', 'right'})
        self.assertTrue((layout.metadata(take, 'episode.yaml')).is_file())
        self.assertFalse((layout.metadata(take, 'state.json')).exists())
        self.assertFalse((fixture.batch / 'imports').exists())
        self.assertEqual(discover_episode_paths([fixture.batch]), [layout.metadata(take, 'episode.yaml')])

    def test_identical_failures_share_one_diagnostic_and_keep_previous_success(self):
        fixture = self.enterContext(SceneWorkflowWorkspace())
        fixture.build_scene()
        workflow.run_episode(fixture.episode_path)
        episode = episode_inputs.read_episode(fixture.episode_path)
        success = episode.output.resolve()
        with patch('umi.reconstruction.estimation.fixed_map.fusion.fuse', side_effect=ValueError('same failure')):
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, 'same failure'):
                    workflow.run_episode(fixture.episode_path, force=True)
        self.assertEqual(episode.output.resolve(), success)
        failed = [path.parent for path in layout.metadata(episode.root, 'runs').glob('*/evidence/error.json')]
        self.assertEqual(len(failed), 1)
        self.assertEqual(json.loads((failed[0] / 'error.json').read_text())['reason'], 'same failure')
        self.assertFalse((failed[0] / 'failure.json').exists())
        self.assertFalse((failed[0] / 'error.log').exists())
        raw = json.loads((layout.metadata(episode.root, 'state.json')).read_text())
        self.assertNotIn('reason', raw['attempt'])
        self.assertNotIn('preflight_report', raw['attempt'])
        self.assertEqual(episodes.task_status(read_task_episode(fixture.episode_path, verify=False))['reason'], 'same failure')


    def test_task_declaration_changes_invalidate_result_and_viewer_status(self):
        fixture = self.enterContext(ProcessingWorkspace())
        self.assertEqual(processing.run([fixture.batch])[0]['status'], 'ok')
        take = fixture.batch / 'take_001'
        configuration = fixture.batch / 'collection.yaml'
        map_version = batch_inputs.read_batch(fixture.batch).map_version
        write_task_configuration(take, dict(instruction='拿起盒子'))
        self.assertEqual(episodes.task_status(read_task_episode(take, verify=False))['status'], 'pending')
        self.assertEqual(capture_status(take)['status'], 'pending')
        self.assertEqual(processing.run([take])[0]['status'], 'ok')
        self.assertEqual(batch_inputs.read_batch(fixture.batch).map_version, map_version)
        self.assertEqual(json.loads((take / 'results/episode.json').read_text())['instruction'], '拿起盒子')
        configuration.write_text('# 注释不改变任务\n' + configuration.read_text())
        self.assertEqual(processing.run([take])[0]['status'], 'skipped')
        self.assertEqual(capture_status(take)['status'], 'skipped')
        self.assertEqual(len(RecordingCatalog(take).scan()['recordings']), 1)
        catalog = RecordingCatalog(take)
        entry = catalog.scan()['recordings'][0]
        self.assertTrue(catalog.load(entry['id'])['times'])
        sibling = layout.metadata(fixture.batch / 'take_002', 'runs/secret')
        self.assertFalse(catalog.contains(sibling))

    def test_declared_single_hand_in_bimanual_batch_does_not_require_peer(self):
        fixture = self.enterContext(ProcessingWorkspace())
        take = fixture.batch / 'take_001'
        (take / 'left/VID.insv').unlink()
        write_task_configuration(take, dict(arms=['right']))
        imported = processing_batch.prepare_batch(fixture.batch)
        self.assertEqual(imported['pending'], [])
        self.assertEqual(episode_inputs.read_episode(take).expected_arms, ('right',))
        self.assertEqual(set(episode_inputs.read_episode(take).recordings), {'right'})
        # A contradictory declaration must not silently discard the other camera.
        (take / 'left/VID.insv').write_text('left')
        with self.assertRaisesRegex(ValueError, '预期使用的手'):
            processing_batch.prepare_batch(fixture.batch)

    def test_local_map_pointer_cannot_escape_to_sibling_batch_via_symlink(self):
        fixture = self.enterContext(SceneWorkflowWorkspace())
        fixture.build_scene()
        versions = fixture.scene.map_root / 'versions'
        other = fixture.scene.root / 'other/.pipeline/maps/versions'
        other.parent.mkdir(parents=True)
        versions.rename(other)
        versions.symlink_to(other, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, '越界'):
            map_repository.load_published(fixture.scene)

    def test_import_linter_contracts_have_zero_violations(self):
        import tests.run as test_runner

        self.assertEqual(test_runner.check_import_contracts(), [])

    def test_docs_example_yaml_files_parse_with_production_validators(self):
        from umi.config.reconstruction import load_reconstruction

        examples = sorted((ROOT / 'docs/examples').glob('*.yaml'))
        self.assertTrue(examples)
        defaults = load_reconstruction()
        for path in examples:
            with self.subTest(example=str(path.relative_to(ROOT))):
                resolved = apply_overrides(defaults, SceneOverrides.load(path))
                self.assertGreater(resolved.poster_vio.maximum_position_support_gap_s, 0.0)


