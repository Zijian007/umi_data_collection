"""tests for tools/migrate_v3.py lossless v2 -> v3 migration."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from ruamel.yaml import YAML

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.migrate_v3 import migrate_data_root
from umi.config.collection_schema import normalize_collection
from umi.infra import provenance
from umi.store import layout, runs, task_results


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        YAML().dump(data, stream)


def _create_v2_workspace(root: Path) -> tuple[Path, Path, Path]:
    batch = root / 'tasks' / 'demo_task' / '20261201_001'
    take = batch / 'take_001'
    raw_clip = take / 'right' / 'VID_20261201_100000_00_001.insv'
    raw_clip.parent.mkdir(parents=True, exist_ok=True)
    raw_clip.write_bytes(b'raw-insv')

    _write_yaml(batch / 'collection.yaml', {
        'schema_version': 2,
        'capture': {
            'kit': 'single_right_844t',
            'arms': ['right'],
            'instruction': 'Pick up cup.',
            'mapping': {},
            'tasks': {
                'take_001': {
                    'sequence': 1,
                    'recordings': {
                        'right': {
                            'path': 'take_001/right/VID_20261201_100000_00_001.insv',
                            'sha256': provenance.file_hash(raw_clip),
                            'serial': 'IAQEB26093844T',
                            'captured_at': '2026-12-01T10:00:00',
                        },
                    },
                },
            },
        },
        'processing': {
            'tasks': {
                'take_001': {'instruction': 'Pick up the cup.'},
            },
        },
    })

    manifest_path = batch / '.pipeline' / 'manifest.yaml'
    _write_yaml(manifest_path, {
        'schema_version': 5,
        'scene': 'collection.yaml',
        'resolved_mode': 'shared_front',
        'map_policy': 'latest_prior',
        'kit': {'id': 'single_right_844t', 'arms': {'right': {'serial': 'IAQEB26093844T'}}},
        'expected_arms': ['right'],
    })

    _write_yaml(batch / '.pipeline' / 'map_epochs.yaml', {
        'schema_version': 1,
        'maps': [{'epoch': 'epoch_001', 'map_version': 'v1', 'sequence': 0, 'recording': 'mapping/epoch_001/map.insv'}],
        'tasks': [{'task': 'take_001', 'sequence': 1}],
    })

    take_pipe = batch / '.pipeline' / 'tasks' / 'take_001'
    episode_yaml = take_pipe / 'episode.yaml'
    _write_yaml(episode_yaml, {
        'schema_version': 5,
        'recordings': {
            'right': {
                'serial': 'IAQEB26093844T',
                'path': 'right/VID_20261201_100000_00_001.insv',
                'sha256': provenance.file_hash(raw_clip),
            },
        },
    })

    run_dir = take_pipe / 'runs' / 'run_abc123'
    pub = run_dir / 'published'
    arm_dir = pub / 'right'
    arm_dir.mkdir(parents=True, exist_ok=True)
    traj = arm_dir / 'trajectory.csv'
    traj.write_text('t_episode_s,x,y,z,qx,qy,qz,qw\n0.0,0,0,0,0,0,0,1\n', encoding='utf-8')
    evidence = run_dir / 'evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    diag = evidence / 'diagnostics.json'
    diag.write_text('{}', encoding='utf-8')
    audit = run_dir / 'audit'
    audit.mkdir(parents=True, exist_ok=True)
    (audit / 'run.log').write_text('ok\n', encoding='utf-8')

    old_manifest = {
        'kind': 'umi_scene_episode',
        'schema_version': 9,
        'scene_name': 'demo_task',
        'status': 'ok',
        'name': 'take_001',
        'session': '20261201_001',
        'arms': {'right': 'right'},
        'common_interval_s': [0.0, 1.0],
        'rows': 1,
        'flange_frames': {'right': {'flange_link': 'arm_r_end_link'}},
        'coordinates': {
            'frame_id': 'poster:abc',
            'scope': 'task_poster',
            'backend': 'poster_vio',
            'source_map': None,
            'T_output_map': None,
            'axes': 'poster_plane',
            'units': 'metres',
            'T_output_board': [[0.0, 0.0, -1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        },
        'routing': {'requested_mode': 'auto', 'attempts': [{'backend': 'poster_vio', 'status': 'succeeded'}]},
        'estimate': {},
        'inputs': {
            'episode_manifest_sha256': provenance.file_hash(episode_yaml),
            'task_configuration_sha256': 'cfg_sha',
            'scene_manifest_sha256': 'scene_sha',
            'reuse_identity': {
                'version': 11,
                'mode': 'auto',
                'common': {
                    'episode_manifest_sha256': provenance.file_hash(episode_yaml),
                    'scene_manifest_sha256': 'scene_sha',
                },
                'backends': ['poster_vio'],
                'parameters': {},
                'maps': {},
            },
        },
        'assets': {'right/trajectory.csv': provenance.file_hash(traj)},
        'evidence_assets': {'diagnostics.json': provenance.file_hash(diag)},
        'arm_results': {
            'right': {
                'rows': 1,
                'duration_s': 1.0,
                'path_length_m': 0.0,
                'constraint_fraction': {'full': 1.0, 'imu': 0.0},
                'calibration_used': {},
                'notes': [],
                'fusion': {'environment_poster': {'status': 'fused'}, 'scene_map_priors_used': False},
            },
        },
    }
    (pub / 'episode.json').write_text(json.dumps(old_manifest), encoding='utf-8')

    os.symlink('../.pipeline/tasks/take_001/runs/run_abc123/published', take / 'results')
    os.symlink('../.pipeline/tasks/take_001/runs/run_abc123/audit/run.log', take / 'run.log')

    (take_pipe / 'state.json').write_text(json.dumps({
        'published_run': '../.pipeline/tasks/take_001/runs/run_abc123',
        'attempt': {
            'status': 'ok',
            'run': '../.pipeline/tasks/take_001/runs/run_abc123',
            'manifest_sha256': provenance.file_hash(episode_yaml),
            'session_sha256': provenance.file_hash(manifest_path),
            'task_configuration_sha256': provenance.canonical_hash({'instruction': 'Pick up the cup.', 'expected_arms': ['right']}),
        },
    }), encoding='utf-8')

    (batch / '.pipeline' / 'summary.json').write_text(json.dumps({
        'kind': 'umi_scene_batch_summary',
        'schema_version': 1,
        'scene': 'demo_task',
        'batch': '20261201_001',
        'tasks': [{'name': 'take_001', 'status': 'ok', 'path': str(episode_yaml)}],
    }), encoding='utf-8')

    export_meta = root / 'datasets' / 'demo_task' / 'meta' / 'umi_export.json'
    export_meta.parent.mkdir(parents=True, exist_ok=True)
    export_meta.write_text(json.dumps({
        'arms': ['right'],
        'fps': 30,
        'episodes': [{
            'manifest': str((pub / 'episode.json').resolve()),
            'manifest_digest': provenance.canonical_hash(old_manifest),
        }],
    }), encoding='utf-8')

    return batch, take, export_meta


class MigrateV3Tests(unittest.TestCase):
    def test_dry_run_makes_no_changes_and_migration_is_lossless_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch, take, export_meta = _create_v2_workspace(root)

            # 1. Dry-run reports all planned upgrades without modifying disk
            dry = migrate_data_root(root, dry_run=True)
            self.assertEqual(dry.batches_changed, 1)
            self.assertEqual(dry.collections_upgraded, 1)
            self.assertEqual(dry.pipeline_dirs_renamed, 1)
            self.assertEqual(dry.take_jsons_upgraded, 1)
            self.assertEqual(dry.datasets_upgraded, 1)
            self.assertTrue((batch / '.pipeline' / 'tasks' / 'take_001' / 'episode.yaml').is_file())

            # 2. Real migration
            real = migrate_data_root(root, dry_run=False)
            self.assertEqual(real.batches_changed, 1)
            self.assertEqual(real.datasets_upgraded, 1)

            # collection.yaml validates as strict v3
            spec = normalize_collection(YAML(typ='safe').load((batch / 'collection.yaml').read_text(encoding='utf-8')))
            self.assertIn('take_001', spec.takes)
            self.assertEqual(spec.takes['take_001'].instruction, 'Pick up the cup.')

            # .pipeline/takes/ and take.yaml / take.json / symlinks
            self.assertFalse((batch / '.pipeline' / 'tasks').exists())
            take_yaml = layout.manifest(take, 'take.yaml')
            self.assertTrue(take_yaml.is_file())
            self.assertTrue((take / 'results' / 'take.json').is_file())
            self.assertTrue((take / 'run.log').is_file())

            # task_results validates upgraded take.json v10 with asset hashes intact
            paths = task_results.result_paths(take / 'results')
            manifest = task_results.read_result(paths)
            self.assertEqual(manifest['kind'], 'umi_take')
            self.assertEqual(manifest['schema_version'], 10)
            self.assertEqual(manifest['task_name'], 'demo_task')
            self.assertEqual(manifest['inputs']['reuse_identity']['version'], 12)
            self.assertIn('take_manifest_sha256', manifest['inputs']['reuse_identity']['common'])
            self.assertIn('task_manifest_sha256', manifest['inputs']['reuse_identity']['common'])
            task_results.validate_result(paths, manifest)

            # state.json matches current take.yaml / manifest.yaml / collection.yaml -> status == 'ok', current == True
            state_view = runs.read_task_state(
                take,
                take_yaml,
                batch / '.pipeline' / 'manifest.yaml',
                ('right',),
                {'right': take / 'right' / 'VID_20261201_100000_00_001.insv'},
            )
            self.assertEqual(state_view['status'], 'ok')
            self.assertTrue(state_view['current'])

            # summary.json upgraded to v2
            summary = json.loads((batch / '.pipeline' / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['kind'], 'umi_batch_summary')
            self.assertEqual(summary['schema_version'], 2)
            self.assertEqual(summary['task'], 'demo_task')
            self.assertEqual(summary['takes'][0]['name'], 'take_001')

            # umi_export.json points to take.json with matching manifest_digest for 100% MP4 reuse
            export_doc = json.loads(export_meta.read_text(encoding='utf-8'))
            ep = export_doc['episodes'][0]
            self.assertEqual(ep['manifest'], str(paths.manifest.resolve()))
            self.assertEqual(ep['manifest_digest'], provenance.canonical_hash(manifest))

            # 3. Second run is strictly idempotent (zero changes)
            again = migrate_data_root(root, dry_run=False)
            self.assertEqual(again.batches_changed, 0)
            self.assertEqual(again.datasets_upgraded, 0)

    def test_already_v3_divergent_digests_report_conflicts_and_stay_untouched(self):
        from umi.export.dataset import _video_cache_key

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch, take, export_meta = _create_v2_workspace(root)
            migrate_data_root(root, dry_run=False)

            # 模拟已经是 v3，但批次 manifest.yaml 和 take.json 之后发生实质变更（老摘要已失效）
            manifest_yaml = batch / '.pipeline' / 'manifest.yaml'
            manifest_yaml.write_text(manifest_yaml.read_text(encoding='utf-8') + '\nextra: changed\n', encoding='utf-8')
            state_path = batch / '.pipeline' / 'takes' / 'take_001' / 'state.json'
            old_state = json.loads(state_path.read_text(encoding='utf-8'))

            take_json = (take / 'results' / 'take.json').resolve()
            doc = json.loads(take_json.read_text(encoding='utf-8'))
            doc['instruction'] = 'modified after export'
            take_json.write_text(json.dumps(doc), encoding='utf-8')
            old_export = json.loads(export_meta.read_text(encoding='utf-8'))
            rows_by_arm = {'right': [0, 1, 2]}
            before_cache_key = _video_cache_key(old_export['episodes'][0]['manifest_digest'], rows_by_arm, ('right',))
            current_disk_key = _video_cache_key(provenance.canonical_hash(doc), rows_by_arm, ('right',))
            self.assertNotEqual(before_cache_key, current_disk_key)

            dry = migrate_data_root(root, dry_run=True)
            real = migrate_data_root(root, dry_run=False)
            self.assertEqual((dry.batches_changed, dry.datasets_upgraded), (0, 0))
            self.assertEqual((real.batches_changed, real.datasets_upgraded), (0, 0))
            self.assertEqual(len(dry.conflicts), 2)
            self.assertEqual(len(real.conflicts), 2)
            self.assertEqual(json.loads(state_path.read_text(encoding='utf-8')), old_state)
            self.assertEqual(json.loads(export_meta.read_text(encoding='utf-8')), old_export)

    def test_migrate_script_cli_help_runs_with_empty_pythonpath(self):
        import os
        import subprocess
        import sys

        repo_root = Path(__file__).resolve().parents[3]
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        env['PYTHONPATH'] = ''
        result = subprocess.run(
            [sys.executable, str(repo_root / 'tools' / 'migrate_v3.py'), '--help'],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--dry-run', result.stdout)


if __name__ == '__main__':
    unittest.main()
