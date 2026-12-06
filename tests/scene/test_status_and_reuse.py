"""批次任务执行、状态、并发调度和清理。"""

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
import math
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tests.fakes.registry import read_task_configuration, write_batch, write_kit, write_task_configuration
from umi.apps import scene as cli
from umi.viewer.recordings import RecordingCatalog
from umi.viewer.recordings import capture_status
from umi.devices import registry
from umi.infra import provenance as artifact_identity
from umi.infra.cache import mark_used
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.perception.audio.specialist import AudioSyncEstimate
from umi.reconstruction.backends.scene_map import task as episode_execution
from umi.reconstruction.backends.scene_map import task as scene_reconstruction
from umi.reconstruction.estimation.fixed_map import poster
from umi.reconstruction.backend_result import BackendResult
from umi.reconstruction.backend_result import FusedTrajectory
from umi.scene.episode.inputs import detections as measurements
from umi.scene.maps import epochs as map_epoch_selection
from umi.scene.episode import backend_inputs, routing
from umi.store import retention as cleanup, runs as episodes
from umi.scene.episode import run as trajectory_writers
from umi.scene import schedule as processing
from umi.scene import schedule as workflow
from umi.scene.collection import batch as batch_inputs
from umi.scene.collection import batch as batches
from umi.scene.collection import task as episode_inputs
from umi.scene.collection import batch as processing_batch
from umi.scene.collection import ingest
from umi.scene.collection import kit as kit_inputs
from umi.config.reconstruction import load_reconstruction
from umi.scene.collection.resolve import read_synchronization
from umi.scene.episode.inputs import preflight
from umi.scene.episode.inputs import prepare as recordings
from umi.scene.episode.inputs import sync as synchronization
from umi.scene.maps import binding as map_lifecycle_binding
from umi.scene.maps import epochs as processing_epochs
from umi.scene.collection.batch import episode_paths as discover_episode_paths
from umi.scene.collection.task import read_episode as read_task_episode
from umi.store.coordinates import OutputCoordinates
from umi.store import layout
from umi.store import layout as processing_layout
from umi.scene.episode.inputs.prepare import EpisodeInputs
from umi.store.task_results import pose_rows
from umi.store.task_results import result_paths


class EpisodeLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.f = self.enterContext(SceneWorkflowWorkspace())
        self.f.build_scene()

    def test_registered_pair_publishes_results_with_video(self):
        from umi.infra.provenance import file_hash

        manifest = write_batch(self.f.scene_path, '20261104_001', kit='test_kit',
                               map_version=self.f.bound_map_version())
        session = batch_inputs.read_batch(manifest)
        clips = [ingest.RecordingMetadata(video, 'SERIAL_' + arm, file_hash(video), 1000., 8.)
                 for arm, video in self.f.recording_paths.items()]
        with patch.object(ingest, 'scan_raw_videos', return_value=(clips, [])):
            registered = ingest.register_recordings(session)
        path = Path(registered['episodes'][0]['path'])
        take = session.root / 'take_001'
        self.assertEqual(path, layout.metadata(take, 'episode.yaml'))
        self.assertEqual(capture_status(take)['status'], 'pending')
        for arm, recording in episode_inputs.read_episode(path).recordings.items():
            self.assertEqual(recording.parent, take / arm)
            source = self.f.recording_paths[arm]
            self.f.cameras[recording] = self.f.cameras[source]
            self.f.prepared_recordings[recording] = self.f.prepared_recordings[source]
        write_task_configuration(take, dict(instruction='双手把盒子放入托盘', sync=dict(
            mode='manual', offsets_s=dict(left=0., right=-.12), confirmed=True, note='共同事件，首尾已核验')))

        workflow.run_episode(path)
        self.assertEqual(capture_status(take)['status'], 'ok')
        names = {item['name'] for item in RecordingCatalog(self.f.scene.root).scan()['recordings']}
        self.assertIn('lab/test_kit/20261104_001/take_001', names)
        result = take / 'results'
        self.assertTrue((result / 'left/front.mp4').is_file())
        metadata = json.loads((result / 'episode.json').read_text())
        self.assertEqual(metadata['instruction'], '双手把盒子放入托盘')
        self.assertTrue(metadata['synchronization']['confirmed'])

    def test_same_named_tasks_in_different_batches_remain_distinct_in_viewer(self):
        other_session = self.f.scene.root / '20261025_002/.pipeline/manifest.yaml'
        session_data = read_yaml(self.f.session_path)
        session_data['kit'] = self.f.write_kit('other_kit', batch_inputs.read_batch(self.f.session_path).kit['arms'])
        collection = other_session.parent.parent / 'collection.yaml'
        source_collection = read_yaml(self.f.batch_root / 'collection.yaml')
        source_collection['capture']['kit'] = 'other_kit'
        write_yaml(collection, source_collection)
        write_yaml(other_session, session_data)
        other_episode = layout.owner(other_session) / '.pipeline/tasks/take_001/episode.yaml'
        episode_data = read_yaml(self.f.episode_path)
        episode_data['session'] = str(other_session)
        layout.owner(other_episode).mkdir(parents=True)
        write_yaml(other_episode, episode_data)
        for path in (self.f.episode_path, other_episode):
            workflow.run_episode(path)
        names = {item['name'] for item in RecordingCatalog(self.f.root).scan()['recordings']}
        self.assertIn('lab/test_kit/20261025_001/take_001', names)
        self.assertIn('lab/other_kit/20261025_002/take_001', names)

    def test_right_only_task_publishes_only_right(self):
        data=read_yaml(self.f.episode_path)
        data['recordings'].pop('left')
        write_task_configuration(self.f.task_root, dict(arms=['right']))
        write_yaml(self.f.episode_path,data)
        workflow.run_episode(self.f.episode_path)
        output=self.f.task_root/'results'
        self.assertTrue((output / 'right/trajectory.csv').is_file())
        self.assertFalse((output/'left').exists())
        self.assertFalse((output / 'bimanual.csv').exists())
        status = capture_status(self.f.task_root)
        self.assertEqual(tuple(status['expected_arms']), ('right',))
        self.assertTrue(status['current'])

    def test_cleanup_preserves_run_referenced_by_archived_review(self):
        path = self.f.episode_path
        workflow.run_episode(path)
        state_path = layout.metadata(self.f.task_root, 'state.json')
        state = json.loads(state_path.read_text())
        run = state.pop('published_run')
        from umi.infra.provenance import file_hash

        decision = dict(decision='accepted', reviewer='reviewer', reason='', run=run,
                        result_sha256=file_hash(result_paths(self.f.task_root / run).manifest))
        state['review'] = decision
        state_path.write_text(json.dumps(state))
        episode = read_task_episode(path)
        episodes.record_attempt(episode, 'failed', None, reason='retry failed')
        status = episodes.task_status(read_task_episode(path, verify=False))
        self.assertEqual(status['status'], 'failed')
        self.assertIsNone(status['output'])
        self.assertFalse(status['current'])
        previous = (self.f.task_root / run).resolve()
        self.assertEqual(status['published'], dict(path=str(self.f.task_root / 'results'), run=run))
        entry = RecordingCatalog(self.f.root).scan()['recordings'][0]
        self.assertEqual(entry['published'], status['published'])
        self.assertFalse(entry['current'])
        workflow.run_episode(path, force=True)
        self.assertNotEqual((self.f.task_root / 'results').resolve(), previous)
        self.assertTrue(previous.is_dir())
        self.assertEqual(json.loads(state_path.read_text())['review'], decision)

    def test_reconstruction_failure_reuses_cached_localization_and_keeps_success(self):
        workflow.run_episode(self.f.episode_path)
        output=(self.f.task_root/'results').resolve()
        with patch('umi.reconstruction.estimation.fixed_map.fusion.fuse',side_effect=ValueError('retry fusion')):
            with self.assertRaisesRegex(ValueError,'retry fusion'):
                workflow.run_episode(self.f.episode_path,force=True)
        self.assertEqual((self.f.task_root/'results').resolve(),output)
        state = layout.read_state(self.f.task_root)
        self.assertEqual(set(state), {'attempt', 'published_run'})
        self.assertNotIn('recording_checks', state['attempt'])
        report = self.f.task_root / state['attempt']['preflight_report']
        self.assertTrue(report.is_file())
        self.assertTrue(json.loads(report.read_text())['passed'])
        with patch('umi.reconstruction.orb_mapping.localize',side_effect=AssertionError('cached localization must be reused')), \
                patch('umi.scene.episode.run.reuse_episode', return_value=None):
            workflow.run_episode(self.f.episode_path)

    def test_force_recomputes_cached_stages_and_result(self):
        workflow.run_episode(self.f.episode_path)
        with patch.object(scene_reconstruction.slam, 'localize_with_recovery',
                          wraps=scene_reconstruction.slam.localize_with_recovery) as compute:
            result = workflow.run_episode(self.f.episode_path)
            self.assertEqual(compute.call_count, 0)
            self.assertEqual(result['status'], 'skipped')
            workflow.run_episode(self.f.episode_path, force=True)
        self.assertGreater(compute.call_count, 0)

    def test_damaged_localization_cache_recomputes_only_that_entry(self):
        workflow.run_episode(self.f.episode_path)
        output = self.f.task_root / 'results'
        before = {name: (output / name).read_bytes() for name in
                  ('left/trajectory.csv', 'right/trajectory.csv', 'bimanual.csv')}
        cache_root = layout.metadata(self.f.task_root, 'cache/localization')
        for filename in ('observations.npz', 'recovery.json'):
            with self.subTest(filename=filename):
                next(cache_root.glob('*/' + filename)).write_bytes(b'broken')
                with patch.object(scene_reconstruction.slam, 'localize_with_recovery',
                                  wraps=scene_reconstruction.slam.localize_with_recovery) as compute, \
                        patch('umi.scene.episode.run.reuse_episode', return_value=None):
                    workflow.run_episode(self.f.episode_path)
                self.assertEqual(compute.call_count, 1)
                self.assertEqual({name: (output / name).read_bytes() for name in before}, before)
                audit = json.loads((result_paths(output).evidence / 'diagnostics.json').read_text())['cache']['task']
                statuses = [item['status'] for item in audit if item['stage'] == 'localize']
                self.assertEqual(statuses.count('invalidated'), 1)
                self.assertEqual(statuses.count('computed'), 1)

    def test_map_localization_cache_is_specific_to_the_recording_window(self):
        episode = episode_inputs.read_episode(self.f.episode_path, verify=False)
        original = self.f.prepared_recordings[episode.recordings['right']]
        times = original.video_times_s
        first = replace(original, full_video_times_s=times, video_times_s=times[5:45], source_frame_start=5)
        second = replace(original, full_video_times_s=times, video_times_s=times[10:50], source_frame_start=10)
        manifest = dict(version='fixture', maps={'shared_front': dict(placement=dict(scale=2.3))})

        def localize(recording):
            return scene_reconstruction.localize_with_cache(
                backend_inputs.scene_map_input(EpisodeInputs(episode, {'right': recording}, {}, self.f.root, None, None, None)),
                'right', recording, 'front', self.f.root / 'map.osa', 0, manifest)

        def observations(recording, lens, *args, **kwargs):
            raw = self.f.observations(recording, lens)
            start = recording.source_frame_start
            stop = start + len(recording.video_times_s)
            return replace(raw, imu_times_s=raw.imu_times_s[start:stop],
                           T_reference_camera=raw.T_reference_camera[start:stop],
                           indices=raw.indices[start:stop] - start)

        with patch.object(scene_reconstruction.slam, 'localize_with_recovery',
                          wraps=scene_reconstruction.slam.localize_with_recovery) as compute, \
             patch.object(scene_reconstruction.slam, 'localize', side_effect=observations):
            for recording in (original, first, second, first):
                localize(recording)
        self.assertEqual([call.args[0].source_frame_start for call in compute.call_args_list], [0, 5, 10])

    def test_failed_localization_retains_engine_logs_and_previous_result(self):
        workflow.run_episode(self.f.episode_path)
        previous = (self.f.task_root / 'results').resolve()
        cache_root = layout.metadata(self.f.task_root, 'cache/localization')
        damaged = next(cache_root.glob('*/observations.npz'))
        damaged.write_bytes(b'broken')

        def fail(recording, lens, archive, index, directory, *args):
            directory.mkdir(parents=True)
            (directory / 'engine.log').write_text('localization failed')
            raise OSError('engine failed')

        with patch.object(scene_reconstruction.slam, 'localize_with_recovery', side_effect=fail), \
                self.assertRaisesRegex(OSError, 'engine failed'):
            workflow.run_episode(self.f.episode_path, force=True)
        self.assertEqual((self.f.task_root / 'results').resolve(), previous)
        self.assertTrue(list(cache_root.glob('.*' + '/engine.log')))

    def test_second_arm_failure_keeps_previous_bimanual_result(self):
        workflow.run_episode(self.f.episode_path)
        output = (self.f.task_root/'results').resolve()
        reconstruct = scene_reconstruction.reconstruct_arm_in_scene

        def solve(episode, arm, *args, **kwargs):
            if arm == 'right':
                raise ValueError('right arm failed')
            return reconstruct(episode, arm, *args, **kwargs)

        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=solve):
            with self.assertRaisesRegex(ValueError, 'right arm failed'):
                workflow.run_episode(self.f.episode_path, force=True)
        self.assertEqual((self.f.task_root/'results').resolve(), output)
        state = layout.read_state(self.f.task_root)
        failed_run = self.f.task_root/state['attempt']['run']
        self.assertTrue((failed_run/'evidence/left/trajectory.csv').is_file())
        self.assertFalse((failed_run/'episode.json').exists())
        self.assertEqual(state['attempt']['status'], 'failed')

    def test_result_writer_failure_does_not_publish_partial_bimanual_result(self):
        workflow.run_episode(self.f.episode_path)
        output = (self.f.task_root/'results').resolve()
        before = (output / 'episode.json').read_bytes()
        with patch('umi.scene.episode.publish.write_episode_result', side_effect=OSError('report write failed')):
            with self.assertRaisesRegex(OSError, 'report write failed'):
                workflow.run_episode(self.f.episode_path, force=True)
        self.assertEqual((self.f.task_root/'results').resolve(), output)
        self.assertEqual((output / 'episode.json').read_bytes(), before)
        state = layout.read_state(self.f.task_root)
        self.assertEqual(state['attempt']['status'], 'failed')
        failure = self.f.task_root/state['attempt']['run']/'evidence/error.json'
        self.assertEqual(json.loads(failure.read_text())['reason'], 'report write failed')

    def test_first_processing_binds_map_and_dry_run_does_not(self):
        version = batch_inputs.read_batch(self.f.session_path).map_version
        data=read_yaml(self.f.session_path);data['map']=None;write_yaml(self.f.session_path,data)
        before=self.f.session_path.read_bytes()
        with self.assertRaisesRegex(ValueError, '只读预览不会启动建图'):
            workflow.run_episode(self.f.episode_path, dry_run=True)
        workflow.run_episode(self.f.episode_path,dry_run=True, map_version=version)
        self.assertEqual(self.f.session_path.read_bytes(),before)
        workflow.run_episode(self.f.episode_path, map_version=version)
        self.assertIsNotNone(batch_inputs.read_batch(self.f.session_path).map_version)

    def test_concurrent_first_tasks_bind_the_same_session_map(self):
        data = read_yaml(self.f.session_path)
        version = data['map']['version']
        data['map'] = None
        write_yaml(self.f.session_path, data)
        other = self.f.batch_root / '.pipeline/tasks/take_002/episode.yaml'
        layout.owner(other).mkdir()
        write_yaml(other, read_yaml(self.f.episode_path))
        results = workflow.run_episodes([self.f.episode_path, other], jobs=2, map_version=version)
        self.assertTrue(all(item['status'] == 'ok' for item in results), results)
        self.assertEqual(len({item['frame_id'] for item in results}), 1)

    def test_viewer_marks_published_result_stale_when_session_changes(self):
        workflow.run_episode(self.f.episode_path)
        data = read_yaml(self.f.session_path)
        data['description'] = 'updated session'
        write_yaml(self.f.session_path, data)
        self.assertEqual(episodes.task_status(read_task_episode(self.f.episode_path, verify=False))['status'], 'pending')
        entry = RecordingCatalog(self.f.root).scan()['recordings'][0]
        self.assertEqual(entry['status'], 'pending')
        self.assertFalse(entry['current'])
        self.assertTrue(entry['available'])

    def test_success_state_references_one_result_manifest_with_preflight(self):
        workflow.run_episode(self.f.episode_path)
        state = layout.read_state(self.f.task_root)
        self.assertEqual(set(state), {'attempt', 'published_run'})
        self.assertNotIn('recording_checks', state['attempt'])
        self.assertEqual(set(state['attempt']), {'status', 'run', 'reason', 'manifest_sha256', 'session_sha256', 'task_configuration_sha256'})
        run = self.f.task_root / state['attempt']['run']
        self.assertTrue(json.loads(result_paths(run).manifest.read_text())['preflight']['passed'])
        self.assertFalse((run / 'preflight_report.json').exists())

    def test_viewer_reads_pending_and_incomplete_tasks_without_state_snapshot(self):
        self.assertFalse((self.f.task_root / 'state.json').exists())
        entry = RecordingCatalog(self.f.root).scan()['recordings'][0]
        self.assertEqual(entry['name'], 'lab/test_kit/20261025_001/take_001')
        self.assertEqual(entry['status'], 'pending')
        self.assertFalse(entry['available'])
        data = read_yaml(self.f.episode_path)
        data['recordings'].pop('right')
        write_yaml(self.f.episode_path, data)
        entry = RecordingCatalog(self.f.root).scan()['recordings'][0]
        self.assertEqual(entry['status'], 'incomplete')
        self.assertEqual(episodes.task_status(read_task_episode(self.f.episode_path, verify=False))['status'], 'incomplete')

    def test_bad_yaml_is_isolated_and_json_output_is_machine_readable(self):
        bad=self.f.batch_root/'.pipeline/tasks/bad/episode.yaml'
        bad.parent.mkdir(parents=True);bad.write_text('recordings: [unterminated')
        with redirect_stdout(io.StringIO()) as stdout:
            code=cli.main(['run',str(self.f.session_path),'--jobs','2','--dry-run','--json'])
        result=json.loads(stdout.getvalue())
        self.assertEqual(code,1)
        self.assertEqual({item['status'] for item in result},{'failed'})


"""任务指令、时间同步及结果状态。"""


"""批次 .pipeline/ 保留规则：取代的运行、未引用的地图版本和未用到的缓存会被删除。"""


def run_names(task: Path) -> set[str]:
    return {path.name for path in layout.metadata(task, 'runs').iterdir()}


class TaskCleanupTests(unittest.TestCase):
    def setUp(self):
        self.f = self.enterContext(SceneWorkflowWorkspace())
        self.f.build_scene()
        self.task = self.f.task_root

    def fail_once(self, reason):
        with patch.object(scene_reconstruction, 'reconstruct_arm_in_scene', side_effect=ValueError(reason)), \
                self.assertRaisesRegex(ValueError, reason):
            workflow.run_episode(self.f.episode_path, force=True, parallel_arms=False)

    def test_new_success_replaces_previous_run_and_leaves_no_work_directory(self):
        workflow.run_episode(self.f.episode_path, parallel_arms=False)
        first = result_paths(self.task / 'results').run
        workflow.run_episode(self.f.episode_path, force=True, parallel_arms=False)
        current = result_paths(self.task / 'results').run
        self.assertNotEqual(current, first)
        log = self.task / 'run.log'
        self.assertEqual(log.resolve(), layout.run_audit(current) / 'run.log')
        self.assertIn('轨迹已发布', log.read_text())
        self.assertEqual(run_names(self.task), {first.name, current.name})
        self.assertEqual({path.name for path in first.iterdir()}, {'audit'})
        self.assertIn('轨迹已发布', (first / 'audit/run.log').read_text())
        self.assertFalse(layout.metadata(self.task, 'work').exists())
        self.assertFalse((current / 'work').exists())

    def test_latest_failure_keeps_evidence_and_previous_failure_keeps_audit(self):
        workflow.run_episode(self.f.episode_path, parallel_arms=False)
        success = result_paths(self.task / 'results').run.name
        self.fail_once('first reason')
        first_failure = run_names(self.task) - {success}
        self.assertEqual(len(first_failure), 1)
        first, = first_failure
        log = self.task / 'run.log'
        first_log = log.resolve()
        self.fail_once('second reason')
        self.assertNotEqual(log.resolve(), first_log)
        self.assertIn('second reason', log.read_text())
        names = run_names(self.task)
        self.assertEqual(len(names), 3)
        self.assertIn(success, names)
        state = json.loads(layout.metadata(self.task, 'state.json').read_text())
        self.assertEqual({Path(state['attempt']['run']).name}, names - {success, first})
        previous = layout.metadata(self.task, 'runs') / first
        self.assertEqual({path.name for path in previous.iterdir()}, {'audit'})
        self.assertIn('first reason', first_log.read_text())

    def test_localization_cache_entries_hold_only_their_listed_files(self):
        workflow.run_episode(self.f.episode_path, parallel_arms=False)
        cache = layout.metadata(self.task, 'cache/localization')
        entries = list(cache.iterdir())
        self.assertTrue(entries)
        for entry in entries:
            self.assertFalse(entry.name.startswith('.'))
            listed = json.loads((entry / 'ready.json').read_text())['assets']
            self.assertEqual({path.name for path in entry.iterdir()}, {'ready.json', *listed})

    def test_map_version_freezes_only_mapping_assets(self):
        version = layout.maps(self.f.batch_root) / 'versions' / self.f.bound_map_version()
        for device in (version / 'devices').iterdir():
            if device.is_dir():
                self.assertEqual({path.stem for path in device.iterdir()} - {'front_manifest', 'rear'}, {'front', 'mask'})

    def test_unused_task_cache_entries_are_removed_after_success(self):
        stale = layout.metadata(self.task, 'cache/localization/stale')
        stale.mkdir(parents=True)
        old = time.time() - 3600
        os.utime(stale, (old, old))
        workflow.run_episode(self.f.episode_path, parallel_arms=False)
        self.assertFalse(stale.exists())

    def test_reused_result_does_not_touch_caches(self):
        workflow.run_episode(self.f.episode_path, parallel_arms=False)
        log = self.task / 'run.log'
        original_log = log.readlink()
        log.unlink()
        stale = layout.metadata(self.task, 'cache/localization/stale')
        stale.mkdir(parents=True)
        old = time.time() - 3600
        os.utime(stale, (old, old))
        self.assertEqual(workflow.run_episode(self.f.episode_path, parallel_arms=False)['status'], 'skipped')
        self.assertTrue(stale.exists())
        self.assertEqual(log.readlink(), original_log)

    def test_task_log_entry_preserves_an_existing_user_file(self):
        log = self.task / 'run.log'
        log.write_text('user note')

        result = workflow.run_episode(self.f.episode_path, parallel_arms=False)

        self.assertEqual(result['status'], 'ok')
        self.assertFalse(log.is_symlink())
        self.assertEqual(log.read_text(), 'user note')
        run = result_paths(self.task / 'results').run
        audit_log = layout.run_audit(run) / 'run.log'
        self.assertIn('轨迹已发布', audit_log.read_text())

    def test_failure_log_follows_last_attempt_audit_log(self):
        metadata = layout.internal(self.task)
        failed = metadata / 'runs/failed-run'
        log = layout.run_audit(failed) / 'run.log'
        log.parent.mkdir(parents=True)
        write_json(metadata / 'state.json', dict(attempt=dict(run=layout.run_reference(self.task, failed))))
        log.write_text('attempt failure')
        unrelated = metadata / 'runs/newer/audit/run.log'
        unrelated.parent.mkdir(parents=True)
        unrelated.write_text('unrelated log')
        episodes.restore_task_log_link(self.task)
        self.assertEqual((self.task / 'run.log').resolve(), log)

    def test_omitted_edge_trim_matches_explicit_default_reuse_identity(self):
        from umi.infra.provenance import canonical_hash
        from umi.scene.episode.reuse import episode_inputs as reuse_episode_inputs, result_reuse_identity

        collection_path = self.f.batch_root / 'collection.yaml'
        base_doc = read_yaml(collection_path)

        def build_reuse_hash():
            episode = read_task_episode(self.f.episode_path, verify=False)
            cameras = {arm: self.f.cameras[video] for arm, video in episode.recordings.items()}
            identity = reuse_episode_inputs(episode, cameras, None)
            return canonical_hash(result_reuse_identity(episode, identity, ('poster_vio',)))

        omitted_hash = build_reuse_hash()
        explicit_doc = dict(base_doc)
        explicit_doc['processing'] = dict(base_doc.get('processing', {}),
                                          edge_trim=dict(enabled=True, minimum_missing_duration_s=1.0))
        write_yaml(collection_path, explicit_doc)
        self.assertEqual(build_reuse_hash(), omitted_hash)

