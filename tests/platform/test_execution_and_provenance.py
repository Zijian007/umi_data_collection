"""启动入口、依赖边界和仓库约定。"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from umi.apps import calib as calibration_cli
from umi.apps import scene as scene_cli
from umi.viewer import server as viewer_server
from umi.calibration.pipeline import runtime as calibration_runtime
from umi.infra import provenance
from umi.infra.execution import daemon_map
from umi.infra.paths import PROJECT_ROOT, python_executable
from umi.infra.terminal import Console
from umi.store import retention


class EntrypointPathTests(unittest.TestCase):
    def test_all_launchers_resolve_symlinks_from_another_directory(self):
        project = PROJECT_ROOT
        environment = dict(os.environ, UMI_DEPS=str(project/'.deps'), UMI_PY=sys.executable,
                           UMI_VIEW_PYTHON=sys.executable, UMI_EXPORT_PYTHON=sys.executable)
        environment.pop('PYTHONPATH', None)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for command in ('umi-view.sh', 'umi-scene.sh', 'umi-calib.sh', 'umi-export.sh', 'umi-eval.sh'):
                with self.subTest(command=command):
                    shortcut = directory / command
                    shortcut.symlink_to(project / command)
                    result = subprocess.run([str(shortcut), '--help'], cwd=directory,
                        env=environment, capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f'usage: {command} ', result.stdout)

    def test_scripts_forward_terminal_arguments_verbatim(self):
        cases = (
            ('umi-view.sh', 'umi.viewer', ['scene with spaces', '--port', '0', '--host', '127.0.0.1']),
            ('umi-scene.sh', 'umi.apps.scene', ['first scene', 'second scene', '--jobs', '2', '--dry-run']),
            ('umi-eval.sh', 'umi.apps.eval', ['test recording.insv', '--backend', 'poster_vio', 'poster_independent']),
            ('umi-export.sh', 'umi.apps.export', ['first task', '--output', 'my output', '--fps', '20']),
            ('umi-calib.sh', 'umi.apps.calib', ['run', 'my camera/front', '--tag-size-mm', '24.5', '--dry-run']),
        )
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / 'script directory'
            directory.mkdir()
            interpreter = directory / 'fake python'
            interpreter.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@"\n')
            interpreter.chmod(0o755)
            deps = directory / 'dependencies'
            deps.mkdir()
            (deps / 'env.sh').touch()
            environment = dict(os.environ, UMI_DEPS=str(deps), UMI_PY=str(interpreter),
                               UMI_VIEW_PYTHON=str(interpreter), UMI_EXPORT_PYTHON=str(interpreter))
            for command, module, terminal in cases:
                with self.subTest(command=command):
                    result = subprocess.run([PROJECT_ROOT / command, *terminal], cwd=folder, env=environment,
                        check=True, capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.stdout.split('\0')[:-1], ['-m', module, *terminal])
                    if command == 'umi-scene.sh':
                        legacy = subprocess.run([PROJECT_ROOT / command, 'run', *terminal], cwd=folder, env=environment,
                            check=True, capture_output=True, text=True, timeout=20)
                        self.assertEqual(legacy.stdout.split('\0')[:-1], ['-m', module, 'run', *terminal])


class CalibrationStartupTests(unittest.TestCase):
    def test_help_and_argument_errors_never_select_or_install_solver_environment(self):
        parser_exits = [(['--help'], 0), (['run', '--help'], 0),
                        (['unknown-command'], 2), (['calibrate-rear', 'rear'], 2),
                        (['run'], 2), (['run', 'front', '--a', 'A.insv'], 2), (['run', '--unknown-option'], 2),
                        (['run', 'front', '--resume'], 2), (['run', 'front', '--force'], 2),
                        (['install', '/result', '--force'], 2)]
        with patch.object(calibration_runtime, 'use_calibration_environment') as select_environment:
            for arguments, expected in parser_exits:
                with self.subTest(arguments=arguments), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        calibration_cli.main(arguments, prepare_environment=True)
                    self.assertEqual(error.exception.code, expected)
            for arguments in ([], ['run', 'folder'],
                              ['run', 'rear', '--tag-size-mm', 'nan']):
                with self.subTest(arguments=arguments), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(calibration_cli.main(arguments, prepare_environment=True), 2)
            select_environment.assert_not_called()

    def test_dry_runs_and_verification_stay_in_base_environment(self):
        with patch.object(calibration_runtime, 'use_calibration_environment') as select_environment, \
             patch.object(calibration_cli.workflow, 'run', return_value=0), \
             patch.object(calibration_cli.workflow, 'verify', return_value=0), \
             redirect_stdout(io.StringIO()):
            for arguments in (['run', 'front', '--dry-run'], ['verify', 'C.insv'],
                              ['run', 'rear', '--dry-run']):
                with self.subTest(arguments=arguments):
                    self.assertEqual(calibration_cli.main(arguments, prepare_environment=True), 0)
            select_environment.assert_not_called()

    def test_valid_solves_select_environment_with_original_arguments(self):
        arguments = ['run', 'folder with spaces/front', '--recompute', '--tag-size-mm', '36']
        with patch.object(calibration_runtime, 'use_calibration_environment') as select_environment, \
             patch.object(calibration_cli.workflow, 'run', return_value=0) as run:
            self.assertEqual(calibration_cli.main(arguments, prepare_environment=True), 0)
            select_environment.assert_called_once_with(arguments, install_missing=True)
            self.assertEqual(run.call_args.args[0].folder, Path('folder with spaces/front'))
            self.assertEqual(run.call_args.args[0].tag_size_mm, 36.)
        arguments = ['run', 'folder with spaces/rear', '--recompute']
        with patch.object(calibration_runtime, 'use_calibration_environment') as select_environment, \
             patch.object(calibration_cli.workflow, 'run', return_value=0) as run, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(calibration_cli.main(arguments, prepare_environment=True), 0)
            select_environment.assert_called_once_with(arguments, install_missing=True)
            self.assertEqual(run.call_args.args[0].lens, 'rear')

    def test_check_uses_existing_environment_without_allowing_installation(self):
        with patch.object(calibration_runtime, 'use_calibration_environment') as select_environment, \
             patch.object(calibration_runtime, 'check', return_value=1), \
             patch.object(calibration_cli.inputs, 'board_layout_problems', return_value=[]):
            self.assertEqual(calibration_cli.main(['check'], prepare_environment=True), 1)
            select_environment.assert_called_once_with(['check'], install_missing=False)

    def test_environment_failure_prevents_workflow_execution(self):
        with patch.object(calibration_runtime, 'use_calibration_environment', side_effect=RuntimeError('安装失败')), \
             patch.object(calibration_cli.workflow, 'run') as run, redirect_stderr(io.StringIO()):
            self.assertEqual(calibration_cli.main(['run', 'folder'], prepare_environment=True), 2)
            run.assert_not_called()


class TerminalReportingTests(unittest.TestCase):
    def test_quiet_console_preserves_sinks_and_priority_messages(self):
        lines, events = [], []
        console = Console('场景', quiet=True, line_sink=lines.append, event_sink=events.append)
        child = console.child(recording='take_001')
        with redirect_stderr(io.StringIO()) as output:
            child.write('普通阶段', state='进行中')
            for state in ('回退', '失败', '中断', '错误', '诊断'):
                child.write(f'提示 {state}', state=state)
            child.write('完整审计', state='诊断', visible=False)
            child.write('强制显示', state='日志', visible=False, force_visible=True)
        self.assertNotIn('普通阶段', output.getvalue())
        self.assertNotIn('完整审计', output.getvalue())
        self.assertIn('[take_001][日志] 强制显示', output.getvalue())
        for state in ('回退', '失败', '中断', '错误', '诊断'):
            self.assertIn(f'[{state}] 提示 {state}', output.getvalue())
        self.assertEqual(len(lines), 8)
        self.assertEqual([event['terminal'] for event in events], lines)
        self.assertIn('普通阶段', lines[0])
        self.assertIn('完整审计', lines[-2])

    def test_batch_retention_aggregates_workers_and_prints_warnings_immediately(self):
        def prune(task, removal, *, used_since):
            removal.paths.append(task)
            removal.freed_bytes += 2**20
            removal.skipped.append(f'{task.name} 清理提醒')

        with patch.object(retention, 'prune_task', side_effect=prune), redirect_stderr(io.StringIO()) as output:
            with retention.batch_reporting():
                daemon_map(retention.after_task, [Path('take_001'), Path('take_002')], max_workers=2)
                self.assertIn('take_001 清理提醒', output.getvalue())
                self.assertIn('take_002 清理提醒', output.getvalue())
                self.assertNotIn('共清理', output.getvalue())
                self.assertNotIn('删除', output.getvalue())
            self.assertEqual(output.getvalue().count('共清理'), 1)
            self.assertIn('共清理 2 项', output.getvalue())
            self.assertIn('释放约 2 MB', output.getvalue())


class CommandHelpTests(unittest.TestCase):
    def test_scene_parser_accepts_direct_paths_and_run_alias(self):
        parser = scene_cli.build_parser()
        direct = parser.parse_args(['scenes/test_shelf', '--jobs', '2', '--force'])
        legacy = parser.parse_args(['run', 'scenes/test_shelf', '--jobs', '2', '--force'])
        self.assertEqual(direct, legacy)
        self.assertFalse(direct.verbose)
        for flag in ('-v', '--verbose'):
            self.assertTrue(parser.parse_args(['scenes/test_shelf', flag]).verbose)
        parsed_export = parser.parse_args([
            '--export', '--export-output', 'exports/demo', '--export-repo-id', 'local/demo',
            '--export-fps', '15', '--export-lerobot-version', 'v3.0', '--export-pose-target', 'tcp',
            'scenes/test_shelf',
        ])
        self.assertTrue(parsed_export.export)
        self.assertEqual(parsed_export.export_output, Path('exports/demo'))
        self.assertEqual(parsed_export.export_repo_id, 'local/demo')
        self.assertEqual(parsed_export.export_fps, 15)
        self.assertEqual(parsed_export.export_lerobot_version, 'v3.0')
        self.assertEqual(parsed_export.export_pose_target, 'tcp')
        for help_argv in (['--help'], ['run', '--help']):
            with redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit) as error:
                parser.parse_args(help_argv)
            self.assertEqual(error.exception.code, 0)
            for option in ('--force', '--jobs', '--cores', '--backend', '--expert-config',
                           '--export', '--export-output', '--export-repo-id', '--export-fps',
                           '--export-lerobot-version', '--export-pose-target',
                           '--status', '--show-config', '--dry-run', '--json', '-v, --verbose'):
                self.assertIn(option, output.getvalue())

    def test_shell_launchers_are_thin_documented_wrappers(self):
        root = PROJECT_ROOT
        for script_name in ('umi-scene.sh', 'umi-calib.sh', 'umi-eval.sh', 'umi-export.sh', 'umi-view.sh'):
            lines = (root / script_name).read_text(encoding='utf-8').splitlines()
            header_comments = [line for line in lines[1:] if line.startswith('#')]
            code_lines = [line for line in lines if line.strip() and not line.lstrip().startswith('#')]
            with self.subTest(script=script_name):
                self.assertGreaterEqual(len(header_comments), 3)
                self.assertLessEqual(len(code_lines), 20)
                self.assertTrue(code_lines[-1].startswith('exec ') and code_lines[-1].endswith('"$@"'))

    def test_calibration_help_groups_daily_and_maintenance_commands(self):
        daily = ('precheck', 'run', 'verify', 'install', 'devices')
        tools = ('check', 'recheck', 'uninstall', 'joint', 'base-tag')
        parser = calibration_cli.build_parser()
        daily_help, maintenance_help = parser.format_help().split('日常操作\n')[1].split('维护与诊断\n')
        self.assertEqual(tuple(line.split()[0] for line in daily_help.splitlines() if line.strip()), daily)
        self.assertCountEqual(tuple(line.split()[0] for line in maintenance_help.split('\n\n', 1)[0].splitlines()),
                              tools)

    def test_removed_scene_commands_and_mapping_options_are_rejected(self):
        parser = scene_cli.build_parser()
        for command in (
            *([removed, 'batch'] for removed in ('build', 'status', 'review', 'export', 'clean',
                                                   'check', 'detect-tags', 'evaluate-relative')),
            *(['run', 'batch', option] for option in ('--recompute', '--rebuild-map', '--review', '--out',
                                                      '--full', '--skip-preflight', '-j')),
            ['run', 'batch', '--show-config', '--dry-run'],
            ['init', 'scene'], ['session', 'scene', '--name', 'morning', '--kit', 'rig'],
            ['kit', 'rig', '--left', 'SERIAL'], ['kits'],
            ['batch', 'scene', '--name', 'morning', '--kit', 'rig'],
            ['episode', 'batch', '--name', 'take_001'],
            ['build', 'batch', '--mapping', 'one.insv'], ['build', 'batch', '--mode', 'dual'],
            ['ingest', 'sd', '--session', 'batch'], ['ingest', 'sd', '--batch', 'batch'],
            ['task', 'batch', '--name', 'take_001'],
        ):
            with self.subTest(command=command), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                parser.parse_args(command)
            self.assertEqual(error.exception.code, 2)

    def test_all_user_arguments_have_help(self):
        def check_parser(parser):
            for action in parser._actions:
                if isinstance(action, argparse._SubParsersAction):
                    for command in action.choices.values(): check_parser(command)
                else:
                    self.assertTrue(action.help, (parser.prog, action.dest))
        for builder in (calibration_cli.build_parser, scene_cli.build_parser, viewer_server.build_parser):
            check_parser(builder())

    def test_viewer_port_bounds_are_checked_before_server_start(self):
        parser = viewer_server.build_parser()
        self.assertIsNone(parser.parse_args([]).port)  # YAML resolves the default after parsing.
        self.assertEqual(parser.parse_args(['--port', '0']).port, 0)
        self.assertEqual(parser.parse_args(['--port', '65535']).port, 65535)
        for port in ('-1', '65536', 'not-a-number'):
            with self.subTest(port=port), redirect_stderr(io.StringIO()), \
                 patch.object(viewer_server, 'ThreadingHTTPServer') as server:
                with self.assertRaises(SystemExit) as error:
                    viewer_server.main(['--port', port])
                self.assertEqual(error.exception.code, 2)
                server.assert_not_called()


class InterpreterSelectionTests(unittest.TestCase):
    def test_poster_vio_decode_settings_do_not_require_orb_assets(self):
        from umi.config.reconstruction import load_reconstruction
        from umi.perception.orb import slam
        from umi.perception.video import lens

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch.object(slam, 'validate_engines', side_effect=AssertionError('ORB not needed')), \
                    patch.object(lens, 'prepare_mask', return_value=directory / 'mask.png'):
                prepared = lens.prepare_lens_settings(
                    {'UMI_PY': sys.executable}, lens_settings={'front': 'settings'},
                    front_mask=directory / 'input.png', output=directory / 'settings',
                    video=load_reconstruction().video)
            self.assertTrue(prepared.front_settings.is_file())

    def test_project_interpreter_is_explicit(self):
        self.assertEqual(python_executable({'UMI_PY': 'base'}), 'base')
        self.assertEqual(python_executable({}, default='fallback'), 'fallback')
        with self.assertRaisesRegex(ValueError, 'UMI_PY'):
            python_executable({})

    def test_view_launcher_uses_installed_project_interpreter_without_slam_setup(self):
        launcher = PROJECT_ROOT / 'umi-view.sh'
        with tempfile.TemporaryDirectory() as temporary:
            deps = Path(temporary)
            interpreter = deps / 'env/bin/python'
            interpreter.parent.mkdir(parents=True)
            interpreter.write_text('#!/bin/sh\nprintf "%s\\n" project-python "$@"\n')
            interpreter.chmod(0o755)
            env = dict(os.environ, UMI_DEPS=str(deps))
            env.pop('UMI_VIEW_PYTHON', None)
            result = subprocess.run([str(launcher), '--help'], env=env, text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ['project-python', '-m', 'umi.viewer', '--help'])

    def test_view_launcher_honors_explicit_interpreter(self):
        launcher = PROJECT_ROOT / 'umi-view.sh'
        result = subprocess.run([str(launcher), '--help'],
            env=dict(os.environ, UMI_VIEW_PYTHON=sys.executable), text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('usage: umi-view.sh ', result.stdout)

    def test_viewer_import_does_not_load_scene_or_trajectory_solvers(self):
        code = """
import sys
import umi.viewer.server

unexpected = {'numpy', 'scipy', 'cv2', 'av', 'gtsam', 'umi.scene.schedule'} & sys.modules.keys()
unexpected.update(module for module in sys.modules if module.startswith('umi.reconstruction'))
assert not unexpected, unexpected
"""
        result = subprocess.run([sys.executable, '-c', code], cwd=PROJECT_ROOT,
                                text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)


class FileHashTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'recording.bin'
        self.path.write_bytes(b'a' * 64)
        threshold = patch.object(provenance, 'LARGE_FILE_BYTES', 32)
        threshold.start()
        self.addCleanup(threshold.stop)
        self.addCleanup(provenance.clear_file_hash_cache)

    def test_large_file_is_read_once_until_it_changes(self):
        expected = hashlib.sha256(b'a' * 64).hexdigest()
        with patch.object(hashlib, 'file_digest', wraps=hashlib.file_digest) as digest:
            self.assertEqual(provenance.file_hash(self.path), expected)
            self.assertEqual(provenance.file_hash(self.path), expected)
            self.assertEqual(digest.call_count, 1)
            self.path.write_bytes(b'b' * 64)
            stat = self.path.stat()
            os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
            self.assertEqual(provenance.file_hash(self.path), hashlib.sha256(b'b' * 64).hexdigest())
            self.assertEqual(digest.call_count, 2)

    def test_small_file_is_always_read(self):
        small = self.path.with_name('kit.json')
        small.write_bytes(b'{}')
        with patch.object(hashlib, 'file_digest', wraps=hashlib.file_digest) as digest:
            provenance.file_hash(small)
            provenance.file_hash(small)
            self.assertEqual(digest.call_count, 2)


class CodeRevisionTests(unittest.TestCase):
    def test_git_revision_is_recorded_without_affecting_caches(self):
        revision = provenance.git_revision()
        self.assertEqual(set(revision), {'commit', 'dirty'})
        self.assertFalse(hasattr(provenance, 'code_identity'))
        self.assertFalse(hasattr(provenance, 'engine_identity'))


"""集中存储与去重保持原片/结果身份；旧布局不再读取。"""


