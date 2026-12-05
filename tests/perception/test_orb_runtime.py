"""启动入口、依赖边界和仓库约定。"""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from umi.calibration.pipeline import runtime as calibration_runtime


class SolverEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.dependencies = Path(self.temporary.name)
        self.calibration_python = self.dependencies/'calib_env/bin/python'
        self.solver = self.dependencies/'basalt'
        for name, value in (('DEPS', self.dependencies), ('BASALT', self.solver)):
            patcher = patch.object(calibration_runtime, name, value)
            patcher.start(); self.addCleanup(patcher.stop)

    def executable(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\nexit 0\n')
        path.chmod(0o755)

    def install_files(self, *_arguments, **_options):
        for path in (self.calibration_python, self.solver/'bin/basalt_calibrate', self.solver/'bin/basalt_calibrate_imu'):
            self.executable(path)

    def test_missing_readonly_environment_never_installs_or_executes(self):
        with patch.object(calibration_runtime.subprocess, 'run') as install, patch.object(calibration_runtime.os, 'execv') as execute:
            calibration_runtime.use_calibration_environment(['check'], install_missing=False)
            install.assert_not_called(); execute.assert_not_called()

    def test_check_can_use_installed_python_even_when_solver_is_missing(self):
        self.executable(self.calibration_python)
        with patch.object(calibration_runtime.subprocess, 'run') as install, patch.object(calibration_runtime.os, 'execv') as execute:
            calibration_runtime.use_calibration_environment(['check'], install_missing=False)
            install.assert_not_called()
            execute.assert_called_once_with(str(self.calibration_python),
                [str(self.calibration_python), '-m', 'umi.apps.calib', 'check'])

    def test_solve_installs_once_then_executes_without_losing_argument_boundaries(self):
        arguments = ['run', 'folder with spaces', '--recompute']
        with patch.object(calibration_runtime.subprocess, 'run', side_effect=self.install_files) as install, \
             patch.object(calibration_runtime.os, 'execv') as execute, redirect_stderr(io.StringIO()):
            calibration_runtime.use_calibration_environment(arguments, install_missing=True)
            install.assert_called_once()
            self.assertTrue(install.call_args.kwargs['check'])
            execute.assert_called_once_with(str(self.calibration_python),
                [str(self.calibration_python), '-m', 'umi.apps.calib', *arguments])

    def test_current_calibration_prefix_prevents_recursive_relaunch(self):
        self.install_files()
        with patch.object(calibration_runtime.sys, 'prefix', str(self.calibration_python.parent.parent)), \
             patch.object(calibration_runtime.subprocess, 'run') as install, patch.object(calibration_runtime.os, 'execv') as execute:
            calibration_runtime.use_calibration_environment(['run', 'folder'], install_missing=True)
            install.assert_not_called(); execute.assert_not_called()

    def test_failed_or_incomplete_installation_cannot_start_solver(self):
        for failure in ('exit', 'missing_files'):
            with self.subTest(failure=failure), \
                 patch.object(calibration_runtime.subprocess, 'run', side_effect=(
                     subprocess.CalledProcessError(9, 'installer') if failure == 'exit' else None)), \
                 patch.object(calibration_runtime.os, 'execv') as execute, redirect_stderr(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    calibration_runtime.use_calibration_environment(['run', 'folder'], install_missing=True)
                execute.assert_not_called()


class TrajectoryHealthTests(unittest.TestCase):
    def test_health_check_uses_current_inventory_and_reports_broken_assets(self):
        from umi.apps import check as runtime
        from umi.calibration import devices as inventory
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trajectory = root/'trajectory'
            for relative in ('assets/config/front_x3_r1440_720.yaml',
                             'Vocabulary/ORBvoc.txt', 'solver',
                             'umi_export_atlas'):
                target = trajectory/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text('test')
            hardware_mask = root/'hardware/grippers/masks/front_hand_mask.png'
            hardware_mask.parent.mkdir(parents=True, exist_ok=True)
            hardware_mask.write_bytes(b'test mask')
            healthy = dict(serial='CAMERA', status='active', front_default='001', ok=True, errors=[], versions=[])
            broken = dict(healthy, ok=False, versions=[dict(ok=False, error='资产哈希不一致')])
            with patch.object(runtime, 'ORB_SETTINGS_ROOT', trajectory/'assets/config'), patch.object(runtime, 'PROJECT_ROOT', root), \
                 patch.object(runtime.trajectory_calibration, 'DEFAULT_FRONT_MASK', hardware_mask), \
                 patch.dict(os.environ, dict(ORB3_DIR=str(trajectory), ORB3_VOCAB=str(trajectory/'Vocabulary/ORBvoc.txt'),
                                            ORB3_EXTRA_LD='/engine/extra', LD_LIBRARY_PATH='/unrelated')), \
                 patch.object(runtime.shutil, 'which', return_value='test-tool'), \
                 patch.object(runtime, 'orb_executable',
                               side_effect=lambda _orb, name='x3_mono_slam':
                               trajectory / ('solver' if name == 'x3_mono_slam' else name)), \
                 patch.object(runtime.subprocess, 'run', return_value=SimpleNamespace(stdout='libx264', stderr='', returncode=0)) as execute, \
                 patch.object(runtime.console, 'write') as messages:
                for devices, expected in (([healthy], 0), ([broken], 1), ([], 1)):
                    with self.subTest(devices=devices), patch.object(inventory, 'device_inventory', return_value=devices):
                        self.assertEqual(runtime.check(), expected)
                self.assertTrue(any('资产哈希不一致' in call.args[0] for call in messages.call_args_list))
                probe = execute.call_args_list[-1]
                self.assertEqual(probe.args[0], [str(trajectory / 'solver'), '--help'])
                self.assertEqual(probe.kwargs['cwd'], trajectory)
                libraries = probe.kwargs['env']['LD_LIBRARY_PATH'].split(':')
                self.assertEqual(libraries, [str(trajectory / part) for part in (
                    'lib', 'Thirdparty/DBoW2/lib', 'Thirdparty/g2o/lib')] + ['/engine/extra'])


