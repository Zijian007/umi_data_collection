"""标定输入、阶段产物、验收与报告。"""

from __future__ import annotations

from tests.fakes.calibration_workspace import calibration_simulation, factory_bundle, native_mei
import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from umi.apps import calib as calib_cli
from umi.calibration import acceptance, devices
from umi.calibration import devices as inventory
from umi.calibration import workflow as calibration_workflow
from umi.calibration.pipeline import inputs
from umi.calibration.pipeline import runtime as calibration_runtime
from umi.calibration.solve import basalt
from umi.config import loader as config
from umi.infra import provenance
from umi.infra import provenance as artifact_identity
from umi.infra.files import locked
from umi.solve.collection import kit as kit_inputs
import copy
from argparse import Namespace
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
from tests.fakes.registry import SAMPLE_CAMERA_JSON
from umi.apps import solve as solve_cli
from umi.calibration.models import RunPaths
from umi.devices import calibration_assets as calibration_source
from umi.devices import calibration_assets as origin
from umi.devices.x3 import factory_geometry as optical
from umi.solve.collection import batch as batch_inputs
from umi.solve.collection import batch as batches
from umi.solve.collection import kit as batches_kit
from umi.devices import camera_selection
from umi.solve.take.inputs import prepare as camera_assets
from umi.solve.maps import versions as map_repository
from unittest.mock import patch
from tests.fakes.registry import v2_calibration_bundle
from umi.calibration import result_io
from umi.devices import calibration_assets
from umi.devices import registry
from umi.infra.files import read_yaml, write_json, write_yaml


class CheckpointContractTests(unittest.TestCase):
    def test_rerun_uses_current_gravity_parameters(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)),0)
            original = result_io.read(Path(args.out))
            override=Path(tmp)/'d.yaml'
            override.write_text('gravity:\n  window_s: 0.7\n')
            args.config=override
            commands.clear()
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)),0)
            gravity = next(command for command in commands if 'umi.calibration.imu_physical_check' in command)
            self.assertEqual(gravity[gravity.index('--window-s')+1], '0.7')
            updated = result_io.read(Path(args.out))
            self.assertNotEqual(original['computation'], updated['computation'])

    def test_recheck_uses_result_lock_and_preserves_old_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            calibration_workflow.run(inputs.parse_run_args(args))
            out=Path(args.out)
            original=(out/'run/record.json').read_bytes()
            with locked(out / 'run', name='.lock'):
                self.assertEqual(calibration_workflow.recheck(out,None),2)
            self.assertEqual((out/'run/record.json').read_bytes(),original)
            before=result_io.read(out)
            self.assertEqual(calibration_workflow.recheck(out,None),0)
            after=result_io.read(out)
            self.assertEqual(after['evaluation_history'][-1],before['evaluation'])
            self.assertEqual(after['measurements'],before['measurements'])

    def test_incompatible_method_version_refuses_recheck_and_install_and_resets_on_rerun(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp),mock_install=False) as (args, _, _):
            calibration_workflow.run(inputs.parse_run_args(args))
            out=Path(args.out)
            path=out/'run/record.json'
            doc=json.loads(path.read_text());doc['measurement_version']=999
            path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError): result_io.load_result(out)
            self.assertEqual(calibration_workflow.recheck(out,None),2)
            self.assertEqual(devices.install_bundle(out),2)
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)),0)
            self.assertTrue((out/'report.txt').is_file())
            self.assertFalse((Path(tmp)/'out_v002').exists())

    def test_replacing_parameter_and_manifest_together_still_cannot_reuse_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp),mock_install=False) as (args, _, _):
            calibration_workflow.run(inputs.parse_run_args(args))
            out=Path(args.out)
            raw=json.loads((out/'calibration.json').read_text())
            (raw.get('value0') or raw)['intrinsics'][0]['intrinsics']['fx']+=1
            (out/'calibration.json').write_text(json.dumps(raw))
            manifest=json.loads((out/'manifest.json').read_text())
            manifest['files']['calibration.json']=artifact_identity.file_hash(out/'calibration.json')
            (out/'manifest.json').write_text(json.dumps(manifest))
            calibration_assets.describe(out,'registry') # standalone asset pair is consistent
            with patch.object(registry,'register') as register:
                self.assertEqual(devices.install_bundle(out),2)
                register.assert_not_called()

    def test_verify_launcher_never_installs_basalt(self):
        with tempfile.TemporaryDirectory() as tmp:
            deps=Path(tmp)
            fake=deps/'python'
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            fake.chmod(0o755)
            (deps/'env.sh').write_text(f'export UMI_PY="{fake}"\n')
            for command in ('verify',):
                with self.subTest(command=command):
                    result=subprocess.run([str(calibration_runtime.REPO/'umi-calib.sh'),command,'missing.insv'],
                        env=dict(os.environ,UMI_DEPS=str(deps)),capture_output=True,text=True)
                    self.assertEqual(result.returncode,0)
                    self.assertIn('umi.apps.calib',result.stdout)
                    self.assertIn(command,result.stdout)
                    self.assertNotIn('安装',result.stderr)
                    self.assertFalse((deps/'calib_env').exists())


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        target = self.root / 'registry'
        write_json(target / 'index.json', dict(kind='umi_device_registry', version=3, devices={}))
        for override in (patch.multiple(registry, ROOT=target, INDEX=target / 'index.json', CAMERAS=target / 'cameras'),
                         patch.object(kit_inputs, 'KITS', self.root / 'kits')):
            override.start()
            self.addCleanup(override.stop)
        self.measured = registry.register('camera', factory_bundle(self.root / 'measured', source='measured'))
        self.factory = registry.register('camera', factory_bundle(self.root / 'factory'))
        self.rear = self.add_rear()
        self.kit()

    def add_rear(self, *, source='measured'):
        raw = json.loads(SAMPLE_CAMERA_JSON.read_text())
        raw.update(kind='umi_rear_calibration', camera_serial='camera', lens='rear', validation=dict(verdict='PASS'))
        if source == 'factory':
            bundle = factory_bundle(self.root / 'rear_factory', lens='rear')
            raw['provenance'] = json.loads((bundle / 'manifest.json').read_text())['provenance']
        path = self.root / ('rear_' + source + '.json')
        write_json(path, raw)
        return registry.register_rear(path)['version']

    def kit(self, *, rear=None):
        binding = dict(serial='camera', gripper=dict(flange_camera='flange_camera.json'),
                       intrinsics=dict(front='measured', rear='measured' if rear else 'factory'))
        write_yaml(kit_inputs.KITS / 'test/kit.yaml', dict(arms=dict(right=binding)))
        if rear == 'rear_missing':
            index = registry.load_index()
            index['devices']['camera']['rear_calibration_sources']['measured'] = rear
            registry.save_index(index)

    def command(self, *args):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = calib_cli.main(['devices', '--json', *args])
        return code, json.loads(stream.getvalue())

    def alter_rear(self, change):
        path = registry.rear_path('camera', self.rear)
        directory = path.parent
        raw = json.loads(path.read_text())
        change(raw)
        write_json(path, raw)
        manifest = json.loads((directory / 'manifest.json').read_text())
        manifest['assets']['rear_calibration.json'] = provenance.file_hash(path)
        write_json(directory / 'manifest.json', manifest)

    def test_all_versions_sources_and_front_default_are_listed_without_writes(self):
        before = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()}
        code, result = self.command()
        self.assertEqual(code, 0)
        row = result['devices'][0]
        versions = {v['version']: v for v in row['versions']}
        self.assertEqual(set(versions), {self.measured['calibration_version'], self.factory['calibration_version'], self.rear})
        self.assertEqual(row['calibration_sources'], dict(measured=self.measured['calibration_version'], factory=self.factory['calibration_version']))
        self.assertTrue(versions[self.measured['calibration_version']]['default'])
        self.assertFalse(versions[self.rear]['default'])
        self.assertEqual(versions[self.measured['calibration_version']]['intrinsics_source'], 'measured')
        self.assertEqual(versions[self.factory['calibration_version']]['intrinsics_source'], 'factory')
        after = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before, after)

    def test_missing_optional_rear_reports_unavailable_dual_and_rejects_removed_flags(self):
        code, report = self.command('--kit', 'test')
        self.assertEqual(code, 0)
        self.assertFalse(report['kit']['arms']['right']['dual_calibrations_available'])
        for removed in (('--kit', 'test', '--require-rear'), ('--intrinsics-source', 'factory')):
            with self.assertRaises(SystemExit):
                self.command(*removed)

    def test_explicit_bad_binding_fails_even_when_rear_optional(self):
        self.kit(rear='rear_missing')
        code, result = self.command('--kit', 'test')
        self.assertEqual(code, 1)
        self.assertFalse(result['devices'][0]['ok'])
        self.assertTrue(result['kit']['errors'])

    def test_valid_pair_is_not_claimed_as_combination_validation(self):
        self.kit(rear=self.rear)
        code, result = self.command('--kit', 'test')
        self.assertEqual(code, 0)
        self.assertTrue(result['kit']['arms']['right']['dual_calibrations_available'])
        self.assertEqual(result['kit']['combination_validation'], 'not_checked')
        # Kit selects current measured parameters even though the registry default is factory.
        self.assertEqual(result['kit']['arms']['right']['front']['version'], self.measured['calibration_version'])

    def test_current_kit_allows_independent_sources_and_frozen_binding_still_checks_identity(self):
        from umi.devices.camera_selection import select_calibrated_camera
        factory_rear = self.add_rear(source='factory')
        self.kit()
        path = kit_inputs.KITS / 'test/kit.yaml'
        data = read_yaml(path)
        data['arms']['right']['intrinsics']['rear'] = 'factory'
        write_yaml(path, data)
        self.assertTrue(inventory.kit_status('test')['ok'])
        # A historical fixed binding with no separate rear source still uses
        # the front source, so a mismatched rear file must fail verification.
        scene = SimpleNamespace(tag_layout=None, devices={'camera': dict(calibration=self.measured['calibration_version'],
                                                         intrinsics_source='measured')}, mode='dual',
                                rear_calibrations={'camera': registry.rear_path('camera', factory_rear)})
        with patch.object(registry, 'read_insv_serial', return_value='camera'), self.assertRaisesRegex(ValueError, '来源'):
            select_calibrated_camera(Path('video.insv'), scene.devices, dual=True,
                                     rear_calibrations=scene.rear_calibrations, check_forward_kb4=lambda: None)

    def test_corrupt_historical_version_does_not_hide_valid_version_or_poison_kit(self):
        path = Path(registry.read_front_version('camera', self.factory['calibration_version'])['json'])
        path.write_text('{}')
        code, result = self.command()
        self.assertEqual(code, 1)
        versions = {v['version']: v for v in result['devices'][0]['versions']}
        self.assertFalse(versions[self.factory['calibration_version']]['ok'])
        self.assertTrue(versions[self.measured['calibration_version']]['ok'])
        self.assertEqual(self.command('--kit', 'test')[0], 0)

    def test_rear_inner_identity_and_acceptance_are_checked_even_with_matching_hash(self):
        for field, value in [('camera_serial', 'other'), ('lens', 'front'), ('validation', dict(verdict='FAIL'))]:
            path = registry.rear_path('camera', self.rear)
            original = json.loads(path.read_text())
            with self.subTest(field=field):
                self.alter_rear(lambda raw: raw.update({field: value}))
                self.assertFalse(inventory.lens_version('camera', self.rear, 'rear')['ok'])
            self.alter_rear(lambda raw: raw.update(original))

    def test_rear_payload_must_be_covered_by_hash_manifest(self):
        directory = registry.rear_path('camera', self.rear).parent
        extra = directory / 'unrelated.txt'
        extra.write_text('ok')
        metadata = json.loads((directory / 'manifest.json').read_text())
        metadata['assets'] = {'unrelated.txt': provenance.file_hash(extra)}
        write_json(directory / 'manifest.json', metadata)
        self.assertFalse(inventory.lens_version('camera', self.rear, 'rear')['ok'])

    def test_invalid_sample_and_borrowed_devices_are_not_approved_for_new_collection(self):
        index = registry.load_index()
        for status, owner in [('invalid', 'camera'), ('sample', 'camera'), ('active', 'sample')]:
            with self.subTest(status=status, owner=owner):
                index['devices']['camera'].update(status=status, calibration_owner=owner)
                registry.save_index(index)
                result = inventory.kit_status('test')
                self.assertFalse(result['ok'])
                self.assertTrue(result['errors'])

    def test_missing_kit_and_broken_index_are_machine_readable(self):
        self.assertEqual(self.command('--kit', 'absent')[0], 1)
        registry.INDEX.write_text('{broken')
        code, result = self.command()
        self.assertEqual(code, 2)
        self.assertFalse(result['ok'])
        self.assertTrue(result['errors'])


class DeviceCommandTests(unittest.TestCase):
    def test_devices_dispatches_directly_to_listing(self):
        with patch.object(devices, 'list_devices', return_value=0) as listing:
            self.assertEqual(calib_cli.main(['devices']), 0)
            listing.assert_called_once_with(kit=None, json_output=False, show_all=False)
        with patch.object(devices, 'list_devices', return_value=0) as listing:
            self.assertEqual(calib_cli.main(['devices', '--all']), 0)
            listing.assert_called_once_with(kit=None, json_output=False, show_all=True)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            calib_cli.main(['devices', '--kit', 'kit_001', '--require-rear'])
        self.assertEqual(error.exception.code, 2)

    def test_install_flags_map_to_explicit_device_parameters(self):
        with patch.object(devices, 'install', return_value=0) as install:
            self.assertEqual(calib_cli.main(['install', '/result']), 0)
            install.assert_called_once_with(Path('/result'))
        for removed in ('--force', '--allow-rejected', '--serial'):
            with self.subTest(removed=removed), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                calib_cli.main(['install', '/result', removed])
            self.assertEqual(error.exception.code, 2)

    def test_install_dispatches_front_or_rear_from_one_public_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            front = root / 'front_result'
            rear = root / 'rear_result'
            front.mkdir()
            rear.mkdir()
            (rear / 'rear_calibration.json').write_text('{}')
            with patch.object(devices, 'install_bundle', return_value=3) as front_install, \
                 patch.object(devices, '_install_rear_asset', return_value=4) as rear_install:
                self.assertEqual(devices.install(front), 3)
                self.assertEqual(devices.install(rear), 4)
            front_install.assert_called_once_with(front, camera_serial=None)
            rear_install.assert_called_once_with(rear / 'rear_calibration.json', camera_serial=None)

    def test_install_resolves_result_from_lens_and_date_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / '20261203'
            front_res = session / 'front' / 'calibration_result'
            rear_res = session / 'rear' / 'calibration_result'
            for path in (front_res, rear_res):
                (path / 'run').mkdir(parents=True)
                (path / 'run' / 'record.json').write_text('{}', encoding='utf-8')
            (rear_res / 'rear_calibration.json').write_text('{}', encoding='utf-8')

            with patch.object(devices, 'install_bundle', return_value=0) as front_install, \
                 patch.object(devices, '_install_rear_asset', return_value=0) as rear_install:
                self.assertEqual(devices.install(session / 'front'), 0)
                front_install.assert_called_once_with(front_res.resolve(), camera_serial=None)

            with patch.object(devices, 'install_bundle', return_value=0) as front_install, \
                 patch.object(devices, '_install_rear_asset', return_value=0) as rear_install:
                self.assertEqual(devices.install(session), 0)
                front_install.assert_called_once_with(front_res.resolve(), camera_serial=None)
                rear_install.assert_called_once_with((rear_res / 'rear_calibration.json').resolve(), camera_serial=None)

    def test_install_version_id_rolls_back_atomically_and_devices_folds_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_root = root / 'registry'
            (reg_root / 'cameras').mkdir(parents=True)
            (reg_root / 'index.json').write_text(json.dumps({
                'kind': 'umi_device_registry', 'version': 3, 'devices': {},
            }), encoding='utf-8')
            b1, b2 = root / 'bundle_1', root / 'bundle_2'
            calibration_assets.make_result(
                SAMPLE_CAMERA_JSON, b1,
                provenance=dict(camera_serial='CAM_ROLL', lens='front', intrinsics_source='measured'),
            )
            cal2 = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            cal2['value0']['cam_time_offset_ns'] = 777000
            cal2_path = root / 'cal2.json'
            cal2_path.write_text(json.dumps(cal2), encoding='utf-8')
            calibration_assets.make_result(
                cal2_path, b2,
                provenance=dict(camera_serial='CAM_ROLL', lens='front', intrinsics_source='measured'),
            )

            with patch.multiple(registry, ROOT=reg_root, INDEX=reg_root / 'index.json', CAMERAS=reg_root / 'cameras'):
                first = registry.register(
                    'CAM_ROLL', b1, summary=dict(a_reproj_px=0.81, b_reproj_px=1.02, c_ate_mm=2.9)
                )
                second = registry.register(
                    'CAM_ROLL', b2, summary=dict(a_reproj_px=0.95, b_reproj_px=1.18, c_ate_mm=4.1)
                )
                v1 = first['calibration_version']
                v2 = second['calibration_version']
                self.assertNotEqual(v1, v2)
                self.assertEqual(registry.get('CAM_ROLL')['calibration_version'], v2)

                default_out = io.StringIO()
                with redirect_stdout(default_out):
                    self.assertEqual(calib_cli.main(['devices']), 0)
                default_text = default_out.getvalue()
                self.assertIn(v2, default_text)
                self.assertIn('A=0.95px', default_text)
                self.assertNotIn(v1, default_text)
                self.assertIn('另有 1 个历史归档', default_text)

                all_out = io.StringIO()
                with redirect_stdout(all_out):
                    self.assertEqual(calib_cli.main(['devices', '--all']), 0)
                all_text = all_out.getvalue()
                self.assertIn('* [当前] front', all_text)
                self.assertIn('[归档] front', all_text)
                self.assertIn(v1, all_text)
                self.assertIn('A=0.81px', all_text)

                self.assertEqual(calib_cli.main(['install', v1]), 0)
                self.assertEqual(registry.get('CAM_ROLL')['calibration_version'], v1)

                Path(registry.read_front_version('CAM_ROLL', v2)['json']).write_text('{}', encoding='utf-8')
                self.assertEqual(calib_cli.main(['install', v2]), 2)
                self.assertEqual(registry.get('CAM_ROLL')['calibration_version'], v1)

    def test_help_contains_only_supported_device_commands(self):
        help_text = calib_cli.build_parser().format_help()
        self.assertNotIn('adopt-sample', help_text)
        self.assertNotIn('install-rear', help_text)


class RegistryFallbackTests(unittest.TestCase):
    def test_unknown_camera_has_distinct_error(self):
        with patch.object(registry, "load_index", return_value={"devices": {}}):
            with self.assertRaises(registry.UnknownCameraError):
                registry.get("new-camera")
        self.assertTrue(issubclass(registry.UnknownCameraError, registry.RegistryError))

    def run_verify(self, error, directory):
        video = directory / "C.insv"
        video.touch()
        args = Namespace(config=None, dry_run=False, video=str(video), out=str(directory / "verify"), force=False,
                         cores=None, tag_size_mm=24.0)
        with ExitStack() as stack:
            stack.enter_context(patch.object(calibration_runtime, "check_environment", return_value=True))
            stack.enter_context(patch.object(registry, "read_insv_serial", return_value="camera"))
            stack.enter_context(patch.object(registry, "resolve_insv", side_effect=error))
            stack.enter_context(patch.object(calibration_runtime.console, "write"))
            return calibration_workflow.verify(inputs.parse_verify_args(args))

    def test_broken_registry_is_rejected(self):
        for reason in ("invalid status", "hash mismatch", "incomplete bundle"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                rc = self.run_verify(registry.RegistryError(reason), Path(tmp))
                self.assertEqual(rc, 2)

    def test_unknown_camera_is_rejected_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = self.run_verify(registry.UnknownCameraError("unknown"), Path(tmp))
            self.assertEqual(rc, 2)
            self.assertFalse((Path(tmp) / 'verify').exists())


class SourceTests(unittest.TestCase):
    def test_calibration_source_is_chosen_per_run_and_scene_reads_only_the_kit(self):
        parser = calib_cli.build_parser()
        self.assertEqual(parser.parse_args(['run', 'front']).intrinsics_source, 'measured')
        self.assertEqual(parser.parse_args(['run', 'front', '--intrinsics', 'factory']).intrinsics_source, 'factory')
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            parser.parse_args(['run', 'front', '--intrinsics', 'bogus'])
        self.assertIsNone(parser.parse_args(['devices']).__dict__.get('intrinsics_source'))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            solve_cli.build_parser().parse_args(['batch', '--intrinsics-source', 'factory'])
        with self.assertRaisesRegex(ValueError, '未知项'):
            batches_kit.select_kit(dict(kit='rig', intrinsics_source='factory'))

    def test_measured_and_factory_versions_coexist_and_wrong_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);idx=root/'registry/index.json';write_json(idx,dict(kind='umi_device_registry',version=3,devices={}))
            with patch.multiple(registry,ROOT=idx.parent,INDEX=idx,CAMERAS=idx.parent/'cameras'):
                measured=factory_bundle(root/'measured',source='measured')
                first=registry.register('camera',measured)
                factory=factory_bundle(root/'factory')
                second=registry.register('camera',factory)
                self.assertNotEqual(first['calibration_version'],second['calibration_version'])
                self.assertEqual(registry.get('camera',intrinsics_source='measured')['calibration_version'],first['calibration_version'])
                self.assertEqual(registry.get('camera',intrinsics_source='factory')['calibration_version'],second['calibration_version'])
                with self.assertRaisesRegex(ValueError,'来源'):
                    registry.get('camera',calibration=first['calibration_version'],intrinsics_source='factory')
                self.assertEqual(registry.get('camera')['calibration_version'],first['calibration_version'])
                index = json.loads(idx.read_text())
                record = index['devices']['camera']
                self.assertNotIn('calibration', record)
                record.pop('calibration_sources')
                record['calibration'] = second['calibration_version']
                write_json(idx, index)
                with self.assertRaises(registry.RegistryError):
                    registry.get('camera')

    def test_factory_bundle_refuses_intrinsics_replaced_without_matching_B(self):
        with tempfile.TemporaryDirectory() as d:
            bundle=factory_bundle(Path(d))
            self.assertEqual(calibration_assets.describe(bundle,'user')['intrinsics_source'],'factory')
            raw=json.loads((bundle/'calibration.json').read_text());raw['value0']['intrinsics'][0]['intrinsics']['fx']+=2
            write_json(bundle/'calibration.json',raw)
            manifest=json.loads((bundle/'manifest.json').read_text());manifest['files']['calibration.json']=artifact_identity.file_hash(bundle/'calibration.json');write_json(bundle/'manifest.json',manifest)
            with self.assertRaisesRegex(calibration_assets.CalibrationError,'匹配'):
                calibration_assets.describe(bundle,'user')

    def test_b_solver_cannot_publish_a_different_intrinsic_model(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=json.loads(SAMPLE_CAMERA_JSON.read_text());path=root/'input.json';write_json(path,raw)
            camera=SimpleNamespace(calibration_json=path)
            changed=copy.deepcopy(raw);changed['value0']['intrinsics'][0]['intrinsics']['k1']+=.01;bad=root/'bad.json';write_json(bad,changed)
            execution=SimpleNamespace(paths=RunPaths(root/'result'))
            with patch.object(basalt,'_run_solver',return_value=(bad,{})),self.assertRaisesRegex(ValueError,'改动'):
                basalt.estimate_camera_imu(None,{},camera,config.load('calibration').values.imu,execution)
            self.assertFalse(execution.paths.calibration.exists())

    def test_frozen_kit_keeps_lens_versions_and_rejects_obsolete_profiles(self):
        with tempfile.TemporaryDirectory() as d:
            flange = Path(d) / 'flange_camera.json'
            write_json(flange, dict(units='metres', T_camera_flange=dict(R_rows=np.eye(3).tolist(), t_m=[0., 0., 0.])))
            frozen = dict(serial='camera', calibration='002', rear_calibration='rear_002',
                          intrinsics_source='factory', rear_intrinsics_source='factory', gripper=dict(flange_camera=str(flange)))
            declaration = dict(id='kit', arms=dict(left=frozen))
            self.assertEqual(kit_inputs.validate_kit(declaration)['arms']['left'], frozen)
            frozen['calibrations'] = {'factory': {'front': '002', 'rear': 'rear_002'}}
            with self.assertRaisesRegex(ValueError, '套件资产快照'):
                kit_inputs.validate_kit(declaration)

    def test_map_mismatch_is_rejected_even_with_identical_numeric_intrinsics(self):
        selected=SimpleNamespace(intrinsics_source='factory')
        camera=SimpleNamespace(serial='camera',selected=selected,asset_hashes=dict(front='same'))
        manifest=dict(inputs=dict(cameras=dict(left=dict(serial='camera',assets=dict(front='same'),intrinsics_source='measured'))))
        with self.assertRaisesRegex(ValueError,'来源不同'):
            map_repository.validate_map_calibrations({'left':camera},manifest)
        manifest['inputs']['cameras']['left']['intrinsics_source']='factory'
        map_repository.validate_map_calibrations({'left':camera},manifest)
        manifest['inputs']['cameras']['left']['assets']['front']='changed'
        with self.assertRaisesRegex(ValueError,'标定版本'):
            map_repository.validate_map_calibrations({'left':camera},manifest)

    def test_factory_image_evidence_is_required_and_finite_large_errors_warn(self):
        p=config.load('calibration').values
        a=dict(factory=dict(conversion_forward_pixels=dict(rms=.5,p99=1.),
            recording_ray_difference_degrees=dict(B=dict(maximum=0.))),
            image_validation=dict(common_frames=0,heldout_pixels=dict(rms=None,count=0)),
            coverage=dict(reach_radius_percentile=.8,coverage_percentile=99,coverage_reach_threshold=.5,
                          frames_reaching_by_direction=dict(right=4,left=4,up=4,down=4)))
        self.assertEqual(acceptance.decision(acceptance.assess_factory_intrinsics(a,p.checks,p.factory)).value,'incomplete')
        a['image_validation']=dict(common_frames=12,heldout_pixels=dict(rms=8.,count=100))
        self.assertEqual(acceptance.decision(acceptance.assess_factory_intrinsics(a,p.checks,p.factory)).value,'accepted_with_warnings')
        a['image_validation']['heldout_pixels']['rms']=None
        self.assertEqual(acceptance.decision(acceptance.assess_factory_intrinsics(a,p.checks,p.factory)).value,'incomplete')
        a['image_validation']['heldout_pixels']['rms']=.7
        self.assertEqual(acceptance.decision(acceptance.assess_factory_intrinsics(a,p.checks,p.factory)).value,'accepted')

    def test_new_recording_cannot_silently_replace_the_frozen_factory_intrinsics(self):
        with tempfile.TemporaryDirectory() as d:
            bundle=factory_bundle(Path(d));proof=calibration_assets.describe(bundle,'user')['intrinsics_provenance']
            with patch.object(optical,'read_factory',return_value=native_mei()):origin.check_recording(Path('video.insv'),proof)
            changed=native_mei();changed['lenses'][1]['fx']*=1.02
            with patch.object(optical,'read_factory',return_value=changed),self.assertRaisesRegex(ValueError,'不一致'):
                origin.check_recording(Path('video.insv'),proof)


class BatchSourceTests(unittest.TestCase):
    def test_source_switch_archives_snapshot_and_clears_incompatible_map(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);batch=root/'shelf/batch_001';batch.mkdir(parents=True)
            kits=root/'kits';gripper=kits/'rig/flange_camera.json'
            write_json(gripper,dict(units='metres',camera_serial='camera',camera_lens='front',
                T_camera_flange=dict(R_rows=np.eye(3).tolist(),t_m=[0.,0.,0.]),
                T_flange_camera=dict(R_rows=np.eye(3).tolist(),t_m=[0.,0.,0.])))
            write_yaml(kits/'rig/kit.yaml',dict(arms=dict(left=dict(serial='camera',gripper=dict(flange_camera='flange_camera.json'),
                intrinsics=dict(front='measured',rear='factory')))))
            write_yaml(batch/'collection.yaml',dict(
                schema_version=3,
                processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
                capture=dict(description='', kit='rig', arms=['left'])))
            def current_camera(serial, *, front, rear):
                return dict(serial=serial, calibration='001' if front == 'measured' else '002',
                    rear_calibration='rear_001' if rear == 'measured' else 'rear_002',
                    intrinsics_source=front, rear_intrinsics_source=rear)
            with patch.object(kit_inputs,'KITS',kits), patch.object(registry,'current_camera', side_effect=current_camera), \
                    patch.object(registry,'rear_path',side_effect=lambda serial,version:root/version):
                factory=kit_inputs.read_kit('rig',intrinsics_source='factory')
                video=batch/'mapping/video.insv';video.parent.mkdir();video.write_bytes(b'video')
                metadata=dict(serial='camera',sha256=artifact_identity.file_hash(video))
                with patch.object(batches.x3_metadata,'inspect',return_value=metadata):
                    current=batches.read_inputs(batch,intrinsics_source='measured')
                    path=batches.save_record(current)
                    previous=read_yaml(path);previous['map']=dict(version='deadbeef',manifest_sha256='0'*64);write_yaml(path,previous)
                    selected=replace(current,previous_record=previous,kit=factory,intrinsics_source='factory')
                    batches.save_record(selected)
                record=read_yaml(path)
                self.assertNotIn('map',record)
                session=batch_inputs.read_batch(path)
                self.assertEqual(session.kit['arms']['left']['calibration'],'002')
                archives=path.parent/'snapshots'
                self.assertFalse(archives.exists())
                self.assertEqual(read_yaml(batch/'collection.yaml'), dict(
                    schema_version=3,
                    processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
                    capture=dict(description='', kit='rig', arms=['left'])))

    def test_fixed_map_source_is_checked_without_task_reconstruction(self):
        kit=dict(arms=dict(left=dict(serial='camera',calibration='002',intrinsics_source='factory')))
        manifest=dict(inputs=dict(cameras=dict(left=dict(serial='camera',intrinsics_source='measured',calibration_version='001'))))
        with self.assertRaisesRegex(ValueError,'来源不同'):
            map_repository.validate_map_bindings(kit,manifest)


class SourceConfigurationTests(unittest.TestCase):
    def test_A_evidence_rules_can_be_rechecked_without_changing_computation(self):
        first=config.load('calibration')
        changed=config.load('calibration',overrides={'factory':{'holdout_warn_rms_px':3.,'minimum_holdout_frames':8}})
        self.assertEqual(first.computation_hash,changed.computation_hash)
        self.assertNotEqual(first.evaluation_hash,changed.evaluation_hash)
        geometry=config.load('calibration',overrides={'factory':{'maximum_recording_ray_difference_deg':.2}})
        self.assertNotEqual(first.computation_hash,geometry.computation_hash)


class CurrentLensSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root = self.root / 'registry'
        write_json(root / 'index.json', dict(kind='umi_device_registry', version=3, devices={}))
        for override in (patch.multiple(registry, ROOT=root, INDEX=root/'index.json', CAMERAS=root/'cameras'),
                         patch.object(kit_inputs, 'KITS', self.root/'kits')):
            override.start()
            self.addCleanup(override.stop)
        self.measured = registry.register('camera', factory_bundle(self.root/'measured', source='measured'))
        self.kit_path = kit_inputs.KITS/'rig/kit.yaml'
        write_yaml(self.kit_path, dict(arms=dict(right=dict(serial='camera',
            intrinsics=dict(front='measured', rear='factory'), gripper=dict(flange_camera='flange_camera.json')))))

    def rear(self, source, *, offset=0):
        raw = json.loads(SAMPLE_CAMERA_JSON.read_text())
        raw['value0']['cam_time_offset_ns'] += offset
        raw.update(kind='umi_rear_calibration', camera_serial='camera', lens='rear', validation=dict(verdict='PASS'))
        if source == 'factory':
            bundle = factory_bundle(self.root/'rear_factory', lens='rear')
            raw['provenance'] = json.loads((bundle/'manifest.json').read_text())['provenance']
        path = self.root/'rear.json'
        write_json(path, raw)
        return registry.register_rear(path)['version']

    def test_source_only_kit_defaults_and_readonly_resolution(self):
        original = self.kit_path.read_bytes()
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()}
        selected = kit_inputs.read_kit('rig')['arms']['right']
        self.assertEqual(selected['calibration'], self.measured['calibration_version'])
        self.assertEqual(selected['rear_intrinsics_source'], 'factory')
        self.assertNotIn('rear_calibration', selected)
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()})
        data = read_yaml(self.kit_path)
        del data['arms']['right']['intrinsics']
        write_yaml(self.kit_path, data)
        self.assertEqual(kit_inputs.read_kit('rig')['arms']['right'], selected)
        self.assertNotIn(b'calibration:', original)

    def test_install_updates_current_without_editing_kit_or_frozen_batch(self):
        batch = self.root/'scene/batch'
        write_yaml(batch/'collection.yaml', dict(
            schema_version=3,
            processing=dict(map=dict(layout='shared', reference_arm='left'), backend=dict(mode='scene_map')),
            capture=dict(description='', kit='rig', arms=['right'])))
        first = batches.read_inputs(batch, require_mapping=False)
        path = batches.save_record(first)
        frozen = path.read_bytes()
        original_kit = self.kit_path.read_bytes()
        bundle = factory_bundle(self.root/'new', source='measured')
        manifest = json.loads((bundle/'manifest.json').read_text())
        manifest['provenance']['new_measurement'] = True
        write_json(bundle/'manifest.json', manifest)
        current = registry.register('camera', bundle)
        self.assertNotEqual(current['calibration_version'], self.measured['calibration_version'])
        self.assertEqual(batch_inputs.read_batch(path).kit, first.kit)
        self.assertEqual(path.read_bytes(), frozen)
        self.assertEqual(self.kit_path.read_bytes(), original_kit)
        later = batches.read_inputs(batch, require_mapping=False)
        self.assertEqual(later.kit['arms']['right']['calibration'], current['calibration_version'])
        historical = registry.get('camera', calibration=self.measured['calibration_version'])
        self.assertEqual(historical['bundle_sha256'], self.measured['bundle_sha256'])
        # 更新发生在准备和提交之间时拒绝发布混合选择。
        with self.assertRaisesRegex(ValueError, '准备期间'):
            batches.save_record(replace(first, previous_record=read_yaml(path)))

    def test_each_lens_and_source_has_one_current_choice(self):
        old_rear = self.rear('measured')
        current_rear = self.rear('measured', offset=100)
        factory_rear = self.rear('factory')
        factory = registry.register('camera', factory_bundle(self.root/'factory'))
        self.assertEqual(registry.current_rear_version('camera', 'measured'), current_rear)
        self.assertEqual(registry.current_rear_version('camera', 'factory'), factory_rear)
        self.assertTrue(registry.rear_path('camera', old_rear).is_file())
        report = inventory.device_inventory()[0]
        self.assertEqual({row['version'] for row in report['versions']},
                         {self.measured['calibration_version'], factory['calibration_version'],
                          old_rear, current_rear, factory_rear})
        self.assertEqual(len({(row['lens'], row['intrinsics_source']) for row in report['versions']}), 4)
        chosen = kit_inputs.read_kit('rig')['arms']['right']
        self.assertEqual(chosen['calibration'], self.measured['calibration_version'])
        self.assertEqual(chosen['rear_calibration'], factory_rear)
        self.assertTrue(inventory.kit_status('rig')['ok'])
        self.assertTrue(inventory.kit_status('rig')['arms']['right']['dual_calibrations_available'])

    def test_current_inventory_ignores_archived_parameter_damage(self):
        archived = self.rear('measured')
        current = self.rear('measured', offset=100)
        registry.rear_path('camera', archived).write_text('{}')
        self.assertFalse(inventory.device_inventory()[0]['ok'])
        self.assertTrue(inventory.kit_status('rig')['ok'])
        self.assertTrue(registry.rear_path('camera', current).is_file())

    def test_factory_is_not_invented_for_front_and_measured_rear_is_not_fallback(self):
        with self.assertRaisesRegex(ValueError, '来源'):
            kit_inputs.read_kit('rig', intrinsics_source='factory')
        data = read_yaml(self.kit_path)
        data['arms']['right']['intrinsics']['rear'] = 'measured'
        write_yaml(self.kit_path, data)
        with self.assertRaisesRegex(registry.RegistryError, 'rear measured'):
            kit_inputs.read_kit('rig')

    def test_corrupt_current_rear_never_falls_back_to_factory_derivation(self):
        rear = self.rear('factory')
        registry.rear_path('camera', rear).write_text('{}')
        with patch.object(camera_selection.rear_fallback, 'derive') as derive:
            with self.assertRaisesRegex(registry.RegistryError, '哈希'):
                kit_inputs.read_kit('rig')
        derive.assert_not_called()

    def test_frozen_binding_never_resolves_current_again(self):
        frozen = kit_inputs.read_kit('rig')
        with patch.object(registry, 'current_camera', side_effect=AssertionError('current lookup')):
            self.assertEqual(kit_inputs.validate_kit(frozen), frozen)
        declaration = read_yaml(self.kit_path)
        declaration['id'] = 'rig'
        with self.assertRaisesRegex(ValueError, '资产快照'):
            kit_inputs.validate_kit(declaration)

    def test_measured_front_and_factory_rear_are_selected_independently(self):
        self.rear('factory')
        binding = kit_inputs.read_kit('rig')['arms']['right']
        binding = {key: value for key, value in binding.items() if key not in ('serial', 'gripper')}
        scene = SimpleNamespace(devices={'camera': binding}, mode='dual',
            rear_calibrations=camera_selection.rear_files({'camera': binding}), tag_layout=None,
            parameters=SimpleNamespace(scene_map=SimpleNamespace(poster=SimpleNamespace(tag_fusion_enabled=False))))
        with patch.object(registry, 'read_insv_serial', return_value='camera'), \
             patch.object(calibration_source, 'check_recording'), \
             patch('umi.perception.orb.install.require_forward_kb4'):
            camera = camera_assets.select_camera(Path('video.insv'), scene)
        self.assertEqual(camera.measurements['front']['intrinsics_source'], 'measured')
        self.assertEqual(camera.measurements['rear']['intrinsics_source'], 'factory')

    def test_no_rear_measurement_reports_factory_derivation_and_unavailable_dual(self):
        report = inventory.kit_status('rig')
        self.assertTrue(report['ok'])
        self.assertFalse(report['arms']['right']['dual_calibrations_available'])
        self.assertIn('推导', report['arms']['right']['rear']['error'])

    def test_reinstalling_other_source_does_not_deactivate_measured_result(self):
        registry.register('camera', factory_bundle(self.root/'factory'))
        document = dict(subject=dict(serial='camera', lens='front', intrinsics_source='measured',
            parameter_sha256=self.measured['bundle_sha256']))
        self.assertEqual(devices.activation_status(document)['state'], 'active')

    def test_map_rejects_changed_rear_and_allows_another_camera_source(self):
        self.rear('factory')
        selected = kit_inputs.read_kit('rig')
        manifest = dict(inputs=dict(cameras=dict(right=dict(serial='camera', intrinsics_source='measured',
            calibration_version=self.measured['calibration_version'], assets=dict(rear='old-hash')))))
        with self.assertRaisesRegex(ValueError, '环境镜头'):
            map_repository.validate_map_bindings(selected, manifest)
        manifest['inputs']['cameras']['right']['serial'] = 'another_camera'
        manifest['inputs']['cameras']['right']['intrinsics_source'] = 'factory'
        map_repository.validate_map_bindings(selected, manifest)
        map_repository.validate_map_calibrations({'right': SimpleNamespace(serial='camera',
            selected=SimpleNamespace(intrinsics_source='measured'))}, manifest)

    def test_new_and_old_selection_fields_cannot_be_mixed(self):
        original = read_yaml(self.kit_path)
        for extra in (dict(calibration='001'), dict(calibrations={}), dict(rear_calibration='rear_old'),
                      dict(intrinsics_source='factory'), dict(rear_intrinsics_source='factory')):
            data = deepcopy(original)
            data['arms']['right'].update(extra)
            write_yaml(self.kit_path, data)
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, '当前 kit'):
                kit_inputs.read_kit('rig')

    def test_manual_version_commands_are_retired(self):
        for command in ('upgrade-device', 'activate-calibration'):
            with self.subTest(command=command), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                calib_cli.build_parser().parse_args([command, 'camera'])
            self.assertEqual(error.exception.code, 2)


class RegistryVersionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        kit_root = patch.object(kit_inputs, 'KITS', self.root / 'kits')
        kit_root.start(); self.addCleanup(kit_root.stop)
        target = self.root / 'registry'
        write_json(target / 'index.json', dict(kind='umi_device_registry', version=3,
                   devices={}))
        override = patch.multiple(registry, ROOT=target, INDEX=target / 'index.json',
                                 CAMERAS=target / 'cameras')
        override.start(); self.addCleanup(override.stop)
        self.bundle = v2_calibration_bundle(self.root / 'first')
        registry.register('CAMERA_A', self.bundle)

    def test_index_rejects_conflicting_redundant_serial(self):
        stored = json.loads(registry.INDEX.read_text())
        stored['devices']['CAMERA_A']['serial'] = 'OTHER_CAMERA'
        write_json(registry.INDEX, stored)
        with self.assertRaisesRegex(registry.RegistryError, '序列号不一致'):
            registry.load_index()

    def test_tampered_assets_and_invalid_status_are_rejected(self):
        pinned = registry.pin('CAMERA_A')
        selected = registry.get('CAMERA_A', **pinned)
        Path(selected['json']).write_text('{}')
        with self.assertRaisesRegex(registry.RegistryError, '哈希'):
            registry.get('CAMERA_A', **pinned)
        self.assertFalse(inventory.device_inventory()[0]['ok'])
        stored = registry.load_index()
        stored['devices']['CAMERA_A']['status'] = 'invalid'
        registry.save_index(stored)
        with self.assertRaisesRegex(registry.RegistryError, '状态无效'):
            registry.get('CAMERA_A', **pinned)

    def test_rear_calibration_is_versioned_and_owned_by_device(self):
        rear = json.loads(SAMPLE_CAMERA_JSON.read_text())
        rear.update(kind='umi_rear_calibration', camera_serial='CAMERA_A', lens='rear', validation=dict(verdict='PASS'))
        source = self.root / 'rear.json'
        write_json(source, rear)
        installed = registry.register_rear(source)
        target = registry.rear_path('CAMERA_A', installed['version'])
        self.assertEqual(source.read_bytes(), target.read_bytes())
        self.assertEqual(registry.register_rear(source), installed)
        with self.assertRaises(registry.RegistryError):
            registry.rear_path('CAMERA_B', installed['version'])
        rear['validation']['verdict'] = 'FAIL'
        write_json(source, rear)
        with self.assertRaisesRegex(registry.RegistryError, '验收'):
            registry.register_rear(source)

    def test_flange_camera_registry_install_priority_arm_guard_and_rollback(self):
        from umi.devices import camera_selection, gripper_assets

        def write_flange(path: Path, *, serial: str, arm: str, tz: float) -> Path:
            write_json(path, dict(
                status='MEASURED_HAND_EYE',
                units='metres',
                arm=arm,
                flange_link=f'arm_{arm[0]}_end_link',
                camera_serial=serial,
                camera_lens='front',
                T_camera_flange=dict(R_rows=np.eye(3).tolist(), t_m=[0.0, 0.05, tz]),
                T_flange_camera=dict(R_rows=np.eye(3).tolist(), t_m=[0.0, -0.05, -tz]),
                calibration_summary=dict(used_poses=20, reproj_rmse_px=1.8, loop_board_trans_rms_mm=1.2),
            ))
            return path

        fc_v1 = write_flange(self.root / 'fc_v1.json', serial='CAMERA_A', arm='right', tz=-0.045)
        fc_v2 = write_flange(self.root / 'fc_v2.json', serial='CAMERA_A', arm='right', tz=-0.052)
        self.assertEqual(inventory.install(fc_v1), 0)
        ver1 = registry.current_flange_camera_version('CAMERA_A')
        self.assertIsNotNone(ver1)
        self.assertTrue(ver1.startswith('flange_camera_RA_A_'))

        # Kit without explicit gripper.flange_camera automatically binds the registered per-camera version.
        kit_dir = self.root / 'kits' / 'kit_fc'
        kit_dir.mkdir(parents=True)
        write_yaml(kit_dir / 'kit.yaml', dict(
            arms=dict(right=dict(serial='CAMERA_A', intrinsics=dict(front='measured', rear='factory'))),
        ))
        loaded = kit_inputs.read_kit('kit_fc')
        self.assertEqual(loaded['arms']['right']['flange_camera_calibration'], ver1)
        self.assertNotIn('flange_camera', loaded['arms']['right']['gripper'])
        kit_rep = inventory.kit_status('kit_fc')
        self.assertTrue(kit_rep['ok'])
        self.assertEqual(kit_rep['arms']['right']['flange_camera']['version'], ver1)

        # select_calibrated_camera resolves geometry cleanly from flange_camera_calibration.
        with patch.object(registry, 'read_insv_serial', return_value='CAMERA_A'):
            cam = camera_selection.select_calibrated_camera(
                self.root / 'dummy.insv',
                {'CAMERA_A': loaded['arms']['right']},
                check_forward_kb4=lambda: None,
            )
        self.assertEqual(cam.selected.assets.flange_camera, registry.flange_camera_path('CAMERA_A', ver1))
        self.assertAlmostEqual(cam.selected.geometry['T_camera_flange']['t_m'][2], -0.045)

        # Installing a second version updates current; installing the old version ID rolls back atomically.
        self.assertEqual(inventory.install(fc_v2), 0)
        ver2 = registry.current_flange_camera_version('CAMERA_A')
        self.assertNotEqual(ver1, ver2)
        self.assertEqual(inventory.install(ver1), 0)
        self.assertEqual(registry.current_flange_camera_version('CAMERA_A'), ver1)

        # flange_camera is bound by physical camera-gripper serial, decoupled from logical left/right arm role.
        write_yaml(kit_dir / 'kit.yaml', dict(
            arms=dict(left=dict(serial='CAMERA_A', intrinsics=dict(front='measured', rear='factory'))),
        ))
        loaded_cross_arm = kit_inputs.read_kit('kit_fc')
        self.assertEqual(loaded_cross_arm['arms']['left']['flange_camera_calibration'], ver1)
        self.assertTrue(inventory.kit_status('kit_fc')['ok'])

        # Explicit kit.yaml gripper.flange_camera overrides the registered version.
        manual_fc = write_flange(kit_dir / 'manual_left.json', serial='CAMERA_A', arm='left', tz=-0.061)
        write_yaml(kit_dir / 'kit.yaml', dict(
            arms=dict(left=dict(
                serial='CAMERA_A',
                intrinsics=dict(front='measured', rear='factory'),
                gripper=dict(flange_camera='manual_left.json'),
            )),
        ))
        loaded_manual = kit_inputs.read_kit('kit_fc')
        self.assertNotIn('flange_camera_calibration', loaded_manual['arms']['left'])
        self.assertEqual(loaded_manual['arms']['left']['gripper']['flange_camera'], str(manual_fc.resolve()))
        self.assertTrue(inventory.kit_status('kit_fc')['ok'])
        self.assertAlmostEqual(
            gripper_assets.read_flange_camera_geometry(Path(loaded_manual['arms']['left']['gripper']['flange_camera']))['T_camera_flange']['t_m'][2],
            -0.061,
        )

        # Failed hand-eye calibration (verdict == 'FAIL') is refused at install time.
        failed_fc = self.root / 'fc_fail.json'
        write_json(failed_fc, dict(
            status='MEASURED_HAND_EYE',
            verdict='FAIL',
            units='metres',
            arm='right',
            camera_serial='CAMERA_A',
            T_camera_flange=dict(R_rows=np.eye(3).tolist(), t_m=[0.0, 0.05, -0.045]),
        ))
        self.assertEqual(inventory.install(failed_fc), 2)

    def test_derived_rz180_flange_camera_stale_guard_and_auto_refresh(self):
        from unittest import mock

        from umi.devices import gripper_assets
        from umi.solve.collection import kit as kit_inputs

        kit_dir = self.root / 'kits' / 'single_right_cam_a'
        kit_dir.mkdir(parents=True, exist_ok=True)
        grippers_dir = self.root / 'grippers'
        derived_dir = grippers_dir / 'flange_camera'
        derived_dir.mkdir(parents=True, exist_ok=True)
        for target_mod, attr, val in (
            (gripper_assets, 'DERIVED_FLANGE_CAMERA_DIR', derived_dir),
            (kit_inputs, 'GRIPPERS', grippers_dir),
        ):
            patcher = mock.patch.object(target_mod, attr, val)
            patcher.start()
            self.addCleanup(patcher.stop)

        def write_left_flange(path: Path, *, tz: float) -> Path:
            write_json(path, dict(
                status='MEASURED_HAND_EYE',
                verdict='PASS',
                units='metres',
                arm='left',
                camera_serial='CAMERA_A',
                camera_lens='front',
                T_camera_flange=dict(R_rows=np.eye(3).tolist(), t_m=[0.0, 0.075, tz]),
                T_flange_camera=dict(R_rows=np.eye(3).tolist(), t_m=[0.0, -0.075, -tz]),
            ))
            return path

        fc_v1 = write_left_flange(self.root / 'left_v1.json', tz=-0.043)
        self.assertEqual(inventory.install(fc_v1), 0)
        ver1 = registry.current_flange_camera_version('CAMERA_A')

        # Generate initial cross-arm derived file from ver1.
        derived_path = derived_dir / 'CAMERA_A_right_from_left_rz180.json'
        derived_doc = gripper_assets.derive_rz180_flange_camera(
            gripper_assets.read_flange_camera_geometry(registry.flange_camera_path('CAMERA_A', ver1)),
            serial='CAMERA_A',
            source_version=ver1,
            source_arm='left',
            target_arm='right',
        )
        write_json(derived_path, derived_doc)

        write_yaml(kit_dir / 'kit.yaml', dict(
            arms=dict(right=dict(
                serial='CAMERA_A',
                intrinsics=dict(front='measured', rear='factory'),
                gripper=dict(flange_camera='../../grippers/flange_camera/CAMERA_A_right_from_left_rz180.json'),
            )),
        ))
        loaded = kit_inputs.read_kit('single_right_cam_a')
        self.assertEqual(loaded['arms']['right']['gripper']['flange_camera'], str(derived_path.resolve()))

        # Mismatched camera_serial in explicit override is rejected.
        wrong_serial = kit_dir / 'wrong_serial.json'
        write_json(wrong_serial, dict(derived_doc, camera_serial='OTHER_CAM'))
        write_yaml(kit_dir / 'kit.yaml', dict(
            arms=dict(right=dict(
                serial='CAMERA_A',
                intrinsics=dict(front='measured', rear='factory'),
                gripper=dict(flange_camera='wrong_serial.json'),
            )),
        ))
        with self.assertRaisesRegex(ValueError, '序列号 OTHER_CAM 与相机 CAMERA_A 不一致'):
            kit_inputs.read_kit('single_right_cam_a')

        # Restore derived override; if registry advances without refresh, kit load rejects stale derived file.
        write_yaml(kit_dir / 'kit.yaml', dict(
            arms=dict(right=dict(
                serial='CAMERA_A',
                intrinsics=dict(front='measured', rear='factory'),
                gripper=dict(flange_camera='../../grippers/flange_camera/CAMERA_A_right_from_left_rz180.json'),
            )),
        ))
        fc_v2 = write_left_flange(self.root / 'left_v2.json', tz=-0.055)
        reg_v2 = registry.register_flange_camera(fc_v2)
        ver2 = reg_v2['version']
        with self.assertRaisesRegex(ValueError, '落后于当前注册表版本'):
            kit_inputs.read_kit('single_right_cam_a')

        # Installing via umi-calib install auto-refreshes the derived file to ver2.
        self.assertEqual(inventory.install(fc_v2), 0)
        refreshed = gripper_assets.read_flange_camera_geometry(derived_path)
        self.assertEqual(refreshed['derived_from']['registry_version'], ver2)
        self.assertAlmostEqual(refreshed['T_camera_flange']['t_m'][2], -0.055)
        self.assertAlmostEqual(refreshed['T_camera_flange']['R_rows'][0][0], -1.0)
        self.assertEqual(
            kit_inputs.read_kit('single_right_cam_a')['arms']['right']['gripper']['flange_camera'],
            str(derived_path.resolve()),
        )

        # Rolling back to ver1 via version ID also auto-refreshes the derived file back to ver1.
        self.assertEqual(inventory.install(ver1), 0)
        rolled = gripper_assets.read_flange_camera_geometry(derived_path)
        self.assertEqual(rolled['derived_from']['registry_version'], ver1)
        self.assertAlmostEqual(rolled['T_camera_flange']['t_m'][2], -0.043)

    def test_explicit_flange_camera_rejects_wrong_serial_lens_verdict_and_inverse_even_without_derived_from(self):
        from unittest import mock
        from umi.devices import camera_selection
        from umi.solve.collection import kit as kit_inputs

        kit_dir = self.root / 'kits' / 'kit_check'
        kit_dir.mkdir(parents=True, exist_ok=True)
        valid_r = np.eye(3).tolist()

        def write_raw_fc(name: str, **overrides) -> Path:
            payload = dict(
                status='MEASURED_HAND_EYE',
                verdict='PASS',
                units='metres',
                arm='right',
                camera_serial='CAMERA_A',
                camera_lens='front',
                T_camera_flange=dict(R_rows=valid_r, t_m=[0.0, 0.05, -0.045]),
                T_flange_camera=dict(R_rows=valid_r, t_m=[0.0, -0.05, 0.045]),
            )
            payload.update(overrides)
            path = kit_dir / name
            write_json(path, payload)
            return path

        # 1. Wrong camera serial WITHOUT derived_from (valid SE(3) matrix!) MUST be rejected at kit read and selection.
        wrong_fc = write_raw_fc('other_cam_right.json', camera_serial='M4CP_OTHER')
        write_yaml(kit_dir / 'kit.yaml', dict(
            arms=dict(right=dict(
                serial='CAMERA_A',
                intrinsics=dict(front='measured', rear='factory'),
                gripper=dict(flange_camera='other_cam_right.json'),
            )),
        ))
        with self.assertRaisesRegex(ValueError, '序列号 M4CP_OTHER 与相机 CAMERA_A 不一致'):
            kit_inputs.read_kit('kit_check')
        video = self.root / 'clip.insv'
        video.write_bytes(b'x3-clip')
        with mock.patch.object(registry, 'read_insv_serial', return_value='CAMERA_A'), \
             self.assertRaisesRegex(ValueError, '序列号 M4CP_OTHER 与相机 CAMERA_A 不一致'):
            camera_selection.select_calibrated_camera(
                video,
                {'CAMERA_A': dict(
                    serial='CAMERA_A',
                    calibration=self.root_calib if hasattr(self, 'root_calib') else registry.get('CAMERA_A')['calibration_version'],
                    intrinsics_source='measured',
                    gripper=dict(flange_camera=str(wrong_fc)),
                )},
                check_forward_kb4=lambda: None,
            )

        # 2. Wrong lens / failed verdict / mismatched inverse matrix MUST also be rejected.
        for filename, bad_fields, pattern in (
            ('wrong_lens.json', {'camera_lens': 'rear'}, '镜头'),
            ('fail_verdict.json', {'verdict': 'FAIL'}, 'FAIL'),
            ('bad_inverse.json', {'T_flange_camera': dict(R_rows=valid_r, t_m=[0.2, 0.0, 0.0])}, '互逆'),
        ):
            write_raw_fc(filename, **bad_fields)
            write_yaml(kit_dir / 'kit.yaml', dict(
                arms=dict(right=dict(
                    serial='CAMERA_A',
                    intrinsics=dict(front='measured', rear='factory'),
                    gripper=dict(flange_camera=filename),
                )),
            ))
            with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, pattern):
                kit_inputs.read_kit('kit_check')

    def test_install_bundle_commits_front_and_base_tag_atomically_on_registry_failure(self):
        from unittest import mock
        from tests.calibration.test_joint_refinement import _create_monocular_session

        with tempfile.TemporaryDirectory() as tmp:
            sess = _create_monocular_session(Path(tmp), serial='CAM_BUNDLE_ATOM', with_base_tag=True)
            front_out = sess / 'front/calibration_result'
            self.assertEqual(devices.install_bundle(front_out), 0)
            idx_before = json.loads(registry.INDEX.read_text(encoding='utf-8'))

            # Mutate calibration parameters slightly in another output dir so hashes differ if committed,
            # then fail the second store_version (base_tag) inside register_transaction.
            sess2 = _create_monocular_session(Path(tmp) / 'v2', serial='CAM_BUNDLE_ATOM', front_p=(0.005, 0.001, 0.02), with_base_tag=True)
            front_out2 = sess2 / 'front/calibration_result'
            with mock.patch.object(registry, 'store_version', side_effect=[None, RuntimeError('injected bt failure')]):
                self.assertEqual(devices.install_bundle(front_out2), 2)
            idx_after = json.loads(registry.INDEX.read_text(encoding='utf-8'))
            self.assertEqual(idx_after, idx_before)






