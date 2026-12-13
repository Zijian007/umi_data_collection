"""标定输入、阶段产物、验收与报告。"""

from __future__ import annotations

from tests.fakes.scene_workspace import RegistryVersionWorkspace
from tests.fakes.calibration_workspace import (
    calibration_simulation,
    native_mei,
    sample_mei_offset as offset,
    sample_trajectory,
)
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import av
import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from umi.apps import calib as calib_cli
from umi.calibration import acceptance, devices, reports, result_io
from umi.calibration import workflow as calibration_workflow
from umi.calibration.models import ExecutionOptions, TrajectoryValidation
from umi.calibration.pipeline import board_detection, inputs
from umi.calibration.pipeline import recordings as calibration_recordings
from umi.calibration.pipeline import runtime as calibration_runtime
from umi.calibration.pipeline.inputs import discover_recordings
from umi.calibration.pipeline.steps import StageRunner
from umi.calibration.solve import basalt, board_pnp
from umi.calibration.euroc_to_bag import write_mono_bag
from umi.calibration.validation import gravity, trajectory
from umi.config import loader as config
from umi.devices import calibration_assets, registry
from umi.devices import calibration_assets as calibration
from umi.infra import provenance as artifact_identity
from umi.infra.files import locked, write_json
from umi.calibration.validation import trajectory_metrics
from argparse import Namespace
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from unittest.mock import patch
from tests.fakes.registry import SAMPLE_CAMERA_JSON, device_record
from umi.calibration.models import (
    ROLE_STEPS,
    CameraImuResult,
    Decision,
    GravityResult,
    IntrinsicsResult,
    RunPaths,
    Step,
    VerificationRequest,
)
from umi.calibration.solve import factory_intrinsics as solver
from umi.calibration.validation import factory_comparison as diagnostic
from umi.calibration.validation import factory_comparison as factory
from umi.calibration.validation import trajectory as trajectory_validation
from umi.devices import calibration_assets as tcal
from umi.devices.x3 import factory_geometry as optical


class BagConversionTests(unittest.TestCase):
    def make_dataset(self, root):
        cam, imu = root/'mav0/cam0', root/'mav0/imu0'
        (cam/'data').mkdir(parents=True)
        imu.mkdir(parents=True)
        images = {}
        for k in range(12):
            timestamp = 1_000_000_000 + k * 10_000_000
            pixels = np.arange(48, dtype=np.uint8).reshape(6, 8) + k
            if k % 3 == 1:
                pixels = pixels.astype(np.uint16) * 1000
            elif k % 3 == 2:
                pixels = np.stack((pixels, pixels + 2, pixels + 4), axis=-1)
            cv2.imwrite(str(cam/f'data/{k}.png'), pixels)
            images[timestamp] = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY) if pixels.ndim == 3 else pixels
        # Deliberately unsorted CSV: prefetch order must follow sorted events.
        (cam/'data.csv').write_text(''.join(f'{1_000_000_000 + k * 10_000_000},{k}.png\n' for k in reversed(range(12))))
        (imu/'data.csv').write_text(''.join(f'{t+5_000_000},1,2,3,4,5,6\n' for t in images))
        return images

    def test_parallel_conversion_preserves_bag_bytes_pixels_and_clock(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = self.make_dataset(root)
            serial = write_mono_bag(root, root/'one.bag', cam_time_offset_ns=5_000_000, workers=1)
            parallel = write_mono_bag(root, root/'four.bag', cam_time_offset_ns=5_000_000, workers=4)
            self.assertEqual(serial['bag_sha256'], parallel['bag_sha256'])
            self.assertEqual((parallel['n_images'], parallel['n_imu']), (12, 12))
            types = get_typestore(Stores.ROS1_NOETIC)
            times, image_count, imu_count = [], 0, 0
            with Reader(root/'four.bag') as reader:
                for connection, timestamp, raw in reader.messages():
                    msg = types.deserialize_ros1(raw, connection.msgtype)
                    times.append(timestamp)
                    self.assertEqual(msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec, timestamp)
                    if connection.topic == '/cam0/image_raw':
                        pixels = expected[timestamp-5_000_000]
                        dtype = np.uint16 if msg.encoding == 'mono16' else np.uint8
                        np.testing.assert_array_equal(msg.data.view(dtype).reshape(msg.height, msg.width), pixels)
                        self.assertEqual(msg.header.seq, image_count)
                        self.assertEqual(msg.step, pixels.shape[1] * pixels.dtype.itemsize)
                        image_count += 1
                    else:
                        self.assertEqual((msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z), (1, 2, 3))
                        self.assertEqual((msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z), (4, 5, 6))
                        self.assertEqual(msg.header.seq, imu_count)
                        imu_count += 1
            self.assertEqual(times, sorted(times))
            self.assertEqual((image_count, imu_count), (12, 12))

    def test_missing_image_propagates_and_closes_partial_bag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_dataset(root)
            (root/'mav0/cam0/data/6.png').unlink()
            with self.assertRaisesRegex(FileNotFoundError, '6.png'):
                write_mono_bag(root, root/'partial.bag', workers=4)
            self.assertFalse((root/'partial.bag.manifest.json').exists())
            with Reader(root/'partial.bag') as reader:
                self.assertTrue(all(t < 1_060_000_000 for _, t, _ in reader.messages()))


class CalibrationDirectoryTests(unittest.TestCase):
    def test_both_lenses_resolve_segment_directories_and_flat_recordings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for lens in ('front', 'rear'):
                for layout in ('segments', 'flat'):
                    with self.subTest(lens=lens, layout=layout):
                        folder = root/layout/lens
                        for stage in 'ABCD':
                            video = folder/stage/'VID.INSV' if layout == 'segments' else folder/f'{stage}.INSV'
                            video.parent.mkdir(parents=True, exist_ok=True)
                            video.write_bytes(b'original recording')
                        arguments = calib_cli.build_parser().parse_args(['run', str(folder)])
                        request = inputs.parse_run_args(arguments)
                        with patch.object(registry, 'read_insv_serial', return_value='CAMERA'), \
                             patch.object(inputs.runtime.console, 'write') as messages:
                            recordings = inputs.prepare_inputs(request)
                        self.assertEqual(request.lens, lens)
                        self.assertEqual(tuple(recordings.recordings.items()), tuple(inputs.discover_recordings(folder).items()))
                        self.assertTrue(any(lens in call.args[0] for call in messages.call_args_list))

    def test_invalid_directory_names_stop_before_environment_or_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('20261102', 'rear_ABCD', 'Front', 'front/A'):
                with self.subTest(name=name), \
                     patch.object(calib_cli.runtime, 'use_calibration_environment') as environment, \
                     patch.object(calib_cli.workflow, 'run') as run, redirect_stderr(io.StringIO()):
                    self.assertEqual(calib_cli.main(['run', str(root/name), '--recompute'], prepare_environment=True), 2)
                environment.assert_not_called()
                run.assert_not_called()
            self.assertEqual(list(root.iterdir()), [])

    def test_directory_identity_does_not_depend_on_output_name(self):
        request = inputs.parse_run_args(calib_cli.build_parser().parse_args([
            'run', 'session/rear/', '--out', 'results/front']))
        self.assertEqual(request.lens, 'rear')
        self.assertEqual(request.output_directory, Path('results/front').resolve())

    def test_parse_run_args_reports_lens_and_symmetric_output_without_reading_media(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for lens in ('front', 'rear'):
                with self.subTest(lens=lens):
                    folder = root/lens
                    parsed = calib_cli.build_parser().parse_args(['run', str(folder)])
                    request = inputs.parse_run_args(parsed)
                    self.assertEqual(request.lens, lens)
                    self.assertEqual(request.output_directory, (folder/'calibration_result').resolve())
            self.assertEqual(list(root.iterdir()), [])

    def test_removed_selectors_and_missing_folder_are_argument_errors(self):
        for arguments in (['calibrate-rear', 'rear'], ['run'], ['run', 'rear', '--lens', 'rear'],
                          ['run', '--a', 'A.insv', '--b', 'B.insv', '--c', 'C.insv', '--d', 'D.insv']):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()), \
                 patch.object(calib_cli.runtime, 'use_calibration_environment') as environment:
                with self.assertRaises(SystemExit) as error:
                    calib_cli.main(arguments, prepare_environment=True)
                self.assertEqual(error.exception.code, 2)
                environment.assert_not_called()


class RecordingInputsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def nested(self):
        for stage in "ABCD":
            directory = self.root / stage
            directory.mkdir()
            (directory / "same_original_name.insv").touch()

    def test_nested_layout_uses_stage_names(self):
        self.nested()
        (self.root / "umi_calib_out").mkdir()
        (self.root / "A" / "preview.lrv").touch()
        result = discover_recordings(self.root)
        self.assertEqual(list(result), list("ABCD"))
        for stage, video in result.items():
            self.assertEqual(video.parent.name, stage)

    def test_flat_layout_retains_filename_order(self):
        for name in ("04.insv", "02.insv", "03.insv", "01.INSV"):
            (self.root / name).touch()
        result = discover_recordings(self.root)
        self.assertEqual([p.name for p in result.values()], ["01.INSV", "02.insv", "03.insv", "04.insv"])

    def test_missing_stage_rejected(self):
        (self.root / "A").mkdir()
        (self.root / "A" / "video.insv").touch()
        with self.assertRaisesRegex(ValueError, "缺少 B"):
            discover_recordings(self.root)

    def test_empty_or_multiple_videos_rejected(self):
        self.nested()
        video = self.root / "A" / "same_original_name.insv"
        video.unlink()
        with self.assertRaisesRegex(ValueError, "0 个"):
            discover_recordings(self.root)
        video.touch()
        (self.root / "A" / "retry.insv").touch()
        with self.assertRaisesRegex(ValueError, "2 个"):
            discover_recordings(self.root)

    def test_mixed_layout_rejected(self):
        self.nested()
        (self.root / "extra.insv").touch()
        with self.assertRaisesRegex(ValueError, "同时包含"):
            discover_recordings(self.root)

    def test_missing_folder_rejected(self):
        with self.assertRaisesRegex(ValueError, "不存在"):
            discover_recordings(self.root / "missing")

    def test_flat_incorrect_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "需要正好 4 个"):
            discover_recordings(self.root)


class BackgroundProcessTests(unittest.TestCase):
    def test_affinity_uses_the_shared_cpu_range_syntax(self):
        with patch.object(calibration_runtime.os, 'sched_setaffinity', create=True) as affinity:
            self.assertTrue(calibration_runtime.pin_cores('1,3-5'))
            affinity.assert_called_once_with(0, {1, 3, 4, 5})
            affinity.reset_mock()
            self.assertFalse(calibration_runtime.pin_cores('5-3'))
            affinity.assert_not_called()

    def test_cancellation_reaps_running_child_and_does_not_launch_queued_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ready = root/'ready'
            script = root/'child.py'
            script.write_text('import os, sys, threading\nfrom pathlib import Path\n'
                              'Path(sys.argv[1]).write_text(str(os.getpid()))\nthreading.Event().wait(60)\n')
            cancelled = threading.Event()
            with ThreadPoolExecutor(1) as pool:
                future = pool.submit(calibration_runtime.run_calibration_command, [sys.executable, script, ready], root/'child.log', cancelled=cancelled)
                try:
                    deadline = time.monotonic()+5
                    while not ready.exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertTrue(ready.is_file(), 'child did not start')
                finally:
                    cancelled.set()
                with self.assertRaises(CancelledError):
                    future.result(timeout=5)
            with self.assertRaises(ProcessLookupError):
                os.kill(int(ready.read_text()), 0)
            never = root/'never'
            with self.assertRaises(CancelledError):
                calibration_runtime.run_calibration_command([sys.executable, script, never], root/'cancelled.log', cancelled=cancelled)
            self.assertFalse(never.exists())


class StageCacheTests(unittest.TestCase):
    def test_damaged_artifact_recomputes_and_malformed_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root/'calibration.json'
            calls = []
            doc = dict(measurements={}, execution=dict(steps={}), evaluation=None)
            def solve():
                calls.append(1)
                output.write_text('measured')
                return dict(value=42)
            def execute():
                return StageRunner(root, doc).run(Step.INTRINSICS, {'source': 'same'}, solve, artifacts=(output,))
            execute()
            self.assertEqual(execute(), dict(value=42))
            self.assertEqual(len(calls), 1)
            output.write_text('corrupt')
            execute()
            self.assertEqual(len(calls), 2)
            doc['execution']['steps'][Step.INTRINSICS]['artifacts'] = {'../../outside.json': 'fake'}
            execute()
            self.assertEqual(len(calls), 3)
            checkpoint = root/'run/record.json'
            checkpoint.write_text('interrupted JSON')
            with self.assertRaises(ValueError):
                result_io.read(root)
            self.assertEqual(checkpoint.read_text(), 'interrupted JSON')

    def test_changed_upstream_invalidates_dependents_but_not_independent_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            doc = dict(measurements={}, execution=dict(steps={}), evaluation=None)
            runner = StageRunner(Path(temporary), doc)
            for step in (Step.INTRINSICS, Step.CAMERA_IMU, Step.GRAVITY, Step.TRAJECTORY):
                runner.run(step, {}, lambda: dict(value=1))
            runner.run(Step.INTRINSICS, {'changed':True}, lambda: dict(value=2))
            self.assertEqual(set(doc['measurements']), {Step.INTRINSICS})

    def test_worker_budget_and_invalid_values(self):
        with patch.object(os, 'sched_getaffinity', return_value=set(range(64))):
            self.assertEqual(calibration_recordings.n_workers(), 24)
            self.assertEqual(calibration_recordings.n_workers(8), 8)
        with patch.object(os, 'sched_getaffinity', return_value={0}):
            self.assertEqual(calibration_recordings.n_workers(), 1)
            self.assertEqual(calibration_recordings.n_workers(8), 1)
        for value in (0, -1, True):
            with self.assertRaises(ValueError):
                calibration_recordings.n_workers(value)


class PreparedImageTests(unittest.TestCase):
    def test_prepare_reuses_complete_images_and_recovers_missing_frame_without_pixel_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / 'recording.mp4'
            with av.open(str(video), 'w') as container:
                stream = container.add_stream('mpeg4', rate=60)
                stream.width, stream.height, stream.pix_fmt = 3840, 1920, 'yuv420p'
                for k in range(4):
                    pixels = np.full((1920, 3840), 30 + k * 30, dtype=np.uint8)
                    frame = av.VideoFrame.from_ndarray(pixels, format='gray')
                    frame.pts, frame.time_base = k, Fraction(1, 60)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            expected, names = [], []
            with av.open(str(video)) as container:
                for k, frame in enumerate(container.decode(video=0)):
                    if k % 2:
                        continue
                    name = str(round((float(frame.pts * frame.time_base) + 1.) * 1e9)) + '.png'
                    names.append(name)
                    y = frame.planes[0]
                    expected.append(np.frombuffer(y, np.uint8).reshape(y.height, y.line_size)[:1920, 1920:3840].copy())

            def extract(source, out, **options):
                cam, imu = out / 'mav0/cam0', out / 'mav0/imu0'
                cam.mkdir(parents=True, exist_ok=True)
                imu.mkdir(parents=True, exist_ok=True)
                (cam / 'data.csv').write_text('#timestamp [ns],filename\n' + ''.join(f'{name[:-4]},{name}\n' for name in names))
                (imu / 'data.csv').write_text('#t,wx,wy,wz,ax,ay,az\n1000000000,0,0,0,0,0,9.81\n')
                write_json(out / 'extract_manifest.json', {'source': {'name': source.name}})

            output = root / 'prepared'
            with patch.object(calibration_recordings.extraction, 'extract', side_effect=extract) as extraction:
                calibration_recordings.build(video, output, workers=2)
                calibration_recordings.build(video, output, workers=1)
                self.assertEqual(extraction.call_count, 1)
                for name, pixels in zip(names, expected):
                    np.testing.assert_array_equal(cv2.imread(str(output / 'mav0/cam0/data' / name), 0), pixels)
                (output / 'mav0/cam0/data' / names[-1]).unlink()
                calibration_recordings.build(video, output, workers=2)
                self.assertEqual(extraction.call_count, 2)
                np.testing.assert_array_equal(cv2.imread(str(output / 'mav0/cam0/data' / names[-1]), 0), expected[-1])


class BoardCacheTests(unittest.TestCase):
    def test_corners_round_trip_exactly_and_changed_sampling_or_broken_cache_recomputes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            found = dict(n_frames=6, video_time_s=np.arange(6)/30, shape=(1920, 1920), dets={0: {7: np.arange(8.).reshape(4, 2)}, 2: {}, 4: {2: np.ones((4, 2))}})
            with patch.object(board_detection, 'detect_all', return_value=found) as detect:
                dataset = Mock(return_value=root)
                def run(step=2):
                    return board_detection.detect_cached(dataset, cache=root / 'board.npz',
                        source_identity='same', step=step, workers=3, up=2.)
                run()
                cached = run()
                self.assertEqual(detect.call_count, 1)
                dataset.assert_called_once_with()
                self.assertEqual(cached['shape'], found['shape'])
                self.assertEqual(set(cached['dets']), set(found['dets']))
                for frame, tags in found['dets'].items():
                    for tag, corners in tags.items():
                        np.testing.assert_array_equal(cached['dets'][frame][tag], corners)
                run(step=3)
                self.assertEqual(detect.call_count, 2)
                self.assertEqual(dataset.call_count, 2)
                (root / 'board.npz').write_bytes(b'interrupted write')
                run(step=3)
                self.assertEqual(detect.call_count, 3)

    def test_detection_parallelism_preserves_corners(self):
        class Detector:
            def detect(self, gray):
                return {int(gray[0, 0]): np.array([[1., 1.], [2., 1.], [2., 2.], [1., 2.]])}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cam = root / 'mav0/cam0'
            (cam / 'data').mkdir(parents=True)
            (cam / 'data.csv').write_text(''.join(f'{k},{k}.png\n' for k in range(6)))
            for k in range(6):
                cv2.imwrite(str(cam / f'data/{k}.png'), np.full((16, 16), k, np.uint8))
            sequential = board_detection.detect_all(root, Detector, workers=1, up=2.)
            parallel = board_detection.detect_all(root, Detector, workers=4, up=2.)
            for frame, tags in sequential['dets'].items():
                for tag, corners in tags.items():
                    np.testing.assert_array_equal(parallel['dets'][frame][tag], corners)

            cancelled = threading.Event()
            def stop_after_frame(gray, detector, up):
                cancelled.set()
                return detector.detect(gray)
            with patch.object(board_detection, 'detect_up', side_effect=stop_after_frame) as detect:
                with self.assertRaises(CancelledError):
                    board_detection.detect_cached(root, Detector, cache=root/'cancelled.npz', source_identity='same',
                        step=1, workers=1, up=1., cancelled=cancelled)
                self.assertEqual(detect.call_count, 1)
            self.assertFalse((root/'cancelled.npz').exists())


BASALT_LOG = """\
Total number of messages: 98350
Image size: 2836
Cam 0: 519.642 519.642   719.5   719.5       0       0       0       0
RMS_REPROJ_EVIDENCE stage=cam eval=accepted n=385850 sum_norm=894513.302148 sum_sq=3873874.77583 mean=2.31829286549 rms=3.16857168293
Current error: 3.25224e+06 num_points 385850 mean_error 8.42877 reprojection_error 894513 mean reprojection 2.31829 opt_time 31ms.
RMS_REPROJ_EVIDENCE stage=cam eval=accepted n=385850 sum_norm=327449.075126 sum_sq=364346.704505 mean=0.848643449853 rms=0.971735727435
RMS_REPROJ_EVIDENCE stage=cam eval=linearize n=385850 sum_norm=327449.075126 sum_sq=364346.704505 mean=0.848643449853 rms=0.971735727435
Current error: 364345 num_points 385850 mean_error 0.944267 reprojection_error 327449 mean reprojection 0.848643 opt_time 21ms.
Optimization Converged !!
"""


class SolverLogTests(unittest.TestCase):
    def parse(self, text: str) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'camera_intrinsics.log'
            log.write_text(text)
            return basalt.last_reprojection(log)

    def test_final_step_and_image_count(self):
        metrics = self.parse(BASALT_LOG)
        self.assertEqual(metrics['images'], 2836)
        self.assertEqual(metrics['num_points'], 385850)
        self.assertEqual(metrics['corners_per_frame'], 136.1)
        self.assertAlmostEqual(metrics['mean_reprojection_px'], 0.848643)
        self.assertAlmostEqual(metrics['rms_reprojection_px'], 0.971735727435)
        self.assertGreaterEqual(metrics['rms_reprojection_px'], metrics['mean_reprojection_px'])
        self.assertEqual(metrics['converged'], 1)

    def test_unpatched_or_missing_log_gives_no_values(self):
        unpatched = '\n'.join(line for line in BASALT_LOG.splitlines() if not line.startswith('RMS_REPROJ_EVIDENCE'))
        self.assertIsNone(self.parse(unpatched)['rms_reprojection_px'])
        self.assertEqual(basalt.last_reprojection(Path('/nonexistent/log')), dict(
            converged=0, images=None, num_points=None, mean_reprojection_px=None, rms_reprojection_px=None,
            corners_per_frame=None))

    def test_append_only_log_uses_the_latest_solver_invocation(self):
        old = BASALT_LOG.replace('Image size: 2836', 'Image size: 10').replace('num_points 385850', 'num_points 100')
        current = BASALT_LOG.replace('Image size: 2836', 'Image size: 20').replace('num_points 385850', 'num_points 200')
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'camera_imu.log'
            log.write_text(old + '\n=== UMI_SOLVER_START camera_imu===\n' + current)
            metrics = basalt.last_reprojection(log)
        self.assertEqual(metrics['images'], 20)
        self.assertEqual(metrics['num_points'], 200)
        self.assertEqual(metrics['corners_per_frame'], 10.0)

    def test_rms_is_informational_and_mean_drives_the_threshold(self):
        parameters = config.load('calibration').values.checks
        metrics = dict(corners_per_frame=100., mean_reprojection_px=0.9, rms_reprojection_px=5.0)
        rows = []
        acceptance.solver_fit_checks(rows, 'A', metrics, parameters.intrinsics_minimum_corners, parameters.intrinsics_mean_reprojection_px)
        results = {row['check']: row['result'] for row in rows}
        self.assertEqual(results['内参：重投影误差均值 (px)'], 'OK')
        self.assertEqual(results['内参：重投影误差 RMS (px)'], 'INFO')
        self.assertEqual(acceptance.decision(rows).label, 'PASS')


class GravityEvidenceTests(unittest.TestCase):
    def test_real_tool_recomputes_changed_bias_and_rejects_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = config.load('calibration')
            context = ExecutionOptions(RunPaths(root/'out'), None, 1)
            raw = json.loads(SAMPLE_CAMERA_JSON.read_text())
            values = raw.get('value0', raw)
            values['calib_accel_bias'], values['calib_gyro_bias'] = [0.]*9, [0.]*12
            calibration = root/'calibration.json'
            calibration.write_text(json.dumps(raw))
            folder = root/'ds/mav0/imu0'
            folder.mkdir(parents=True)
            rows = []
            for k in range(600):
                acc = np.zeros(3)
                acc[(k//100)//2] = 9.81 * (1 if (k//100)%2 == 0 else -1)
                rows.append([1000000000+k*10000000, 0, 0, 0, *acc])
            np.savetxt(folder/'data.csv', rows, delimiter=',', fmt=['%d']+['%.8f']*6)
            self.assertAlmostEqual(gravity.validate_gravity(root/'ds', calibration, cfg.values.gravity, context).max_residual, 0.)
            values['calib_accel_bias'][0] = 2.
            calibration.write_text(json.dumps(raw))
            self.assertAlmostEqual(gravity.validate_gravity(root/'ds', calibration, cfg.values.gravity, context).max_residual, 2.)
            with self.assertRaises(FileNotFoundError):
                gravity.validate_gravity(root/'missing', calibration, cfg.values.gravity, context)


class TimeComparisonTests(unittest.TestCase):
    @staticmethod
    def scene_motion(t):
        return np.column_stack((t, .2*np.sin(t), .1*np.cos(t)))

    def test_different_frame_steps_compare_only_common_times(self):
        for step in (1, 2, 3, 4):
            with self.subTest(step=step):
                reference_t = np.arange(0, 360, 2)/60
                trajectory_t = np.arange(0, 360, step)/60
                result = trajectory_metrics.compare(dict(video_time_s=reference_t, p=self.scene_motion(reference_t)),
                                                    trajectory_t, self.scene_motion(trajectory_t))
                self.assertEqual(result['validity'], 'valid')
                self.assertAlmostEqual(result['scale_board_over_trajectory'], 1.)
                self.assertLess(result['ate_se3_rmse_mm'], 1e-9)

    def test_stationary_and_invalid_time_do_not_produce_usable_scale(self):
        t = np.arange(120)/30
        ref = dict(video_time_s=t, p=np.zeros((120,3)))
        result = trajectory_metrics.compare(ref, t, ref['p'])
        self.assertEqual(result['validity'], 'insufficient')
        json.dumps(result, allow_nan=False)
        invalid = t.copy(); invalid[2] = invalid[1]
        self.assertEqual(trajectory_metrics.compare(ref, invalid, ref['p'])['validity'], 'invalid')
        self.assertEqual(acceptance.decision(acceptance.assess_trajectory(TrajectoryValidation(result),
                         config.load('calibration').values.checks)), 'incomplete')

    def test_nan_scale_cannot_pass_acceptance(self):
        result = dict(status='ok', ate_se3_rmse_mm=0., scale_board_over_trajectory=float('nan'),
                      board_extent_m=1., board_frames=120)
        self.assertEqual(acceptance.decision(acceptance.assess_trajectory(TrajectoryValidation(result),
                         config.load('calibration').values.checks)), 'incomplete')


class TimeValidityTests(unittest.TestCase):
    def test_missing_and_nonfinite_samples_are_counted_and_straight_line_is_valid(self):
        t=np.arange(120)/30
        positions=np.column_stack((t, np.zeros_like(t), np.zeros_like(t)))
        samples=positions[::2].copy()
        samples[4,0]=np.nan
        samples[8,0]=np.inf
        result=trajectory_metrics.compare(dict(video_time_s=t,p=positions),t[::2],samples)
        self.assertEqual(result['validity'],'valid')
        self.assertEqual(result['matched_frames'],60)
        self.assertEqual(result['n'],58)
        self.assertEqual(result['excluded_nonfinite'],2)
        self.assertEqual(result['unmatched_board_frames'],60)
        self.assertAlmostEqual(result['scale_board_over_trajectory'],1.)
        json.dumps(result,allow_nan=False)

    def test_malformed_time_ambiguous_matches_and_near_zero_motion_are_not_valid(self):
        t=np.arange(120)/30
        p=TimeComparisonTests.scene_motion(t)
        for invalid in (t[::-1], np.full(120,np.nan), np.r_[t[:10], t[9], t[11:]]):
            with self.subTest(invalid=invalid[:3]):
                self.assertEqual(trajectory_metrics.compare(dict(video_time_s=t,p=p),invalid,p)['validity'],'invalid')
        result=trajectory_metrics.compare(dict(video_time_s=t,p=p),t,p*1e-10)
        self.assertEqual(result['validity'],'insufficient')
        result=trajectory_metrics.compare(dict(video_time_s=t,p=p),t[:10],p[:10])
        self.assertEqual(result['validity'],'insufficient')
        with self.assertRaises(ValueError):
            trajectory_metrics.match_times([0.],[-.0000001,.0000001],1000)

    def test_range_gate_uses_unrounded_values(self):
        from umi.calibration.models import Decision
        cfg=config.load('calibration').values.checks
        for extent,expected in ((.149999,Decision.INCOMPLETE),(.15,Decision.ACCEPTED)):
            rows=[]
            acceptance.trajectory_checks(rows,dict(status='ok',ate_se3_rmse_mm=1., scale_board_over_trajectory=1.,
                board_frames=100,board_extent_m=extent),'candidate',cfg)
            self.assertEqual(acceptance.decision(rows),expected)

    def test_scale_boundaries_are_inclusive_without_subtraction_roundoff(self):
        from umi.calibration.models import Decision
        cfg=config.load('calibration').values.checks
        for scale,expected in ((.97,Decision.ACCEPTED),(1.03,Decision.ACCEPTED),
                (.9,Decision.WARNINGS),(1.1,Decision.WARNINGS),(.89999,Decision.REJECTED),(1.10001,Decision.REJECTED)):
            with self.subTest(scale=scale):
                rows=[]
                acceptance.trajectory_checks(rows,dict(status='ok',ate_se3_rmse_mm=1.,scale_board_over_trajectory=scale,
                    board_frames=100,board_extent_m=1.),'candidate',cfg)
                self.assertEqual(acceptance.decision(rows),expected)


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(100) / 30
        self.p = np.column_stack((self.t / 10, .05*np.sin(self.t), .04*np.cos(self.t)))
        self.reference = dict(video_time_s=self.t, p=self.p, n_frames=len(self.t))
        self.board = config.load('calibration').values.board

    def test_visual_shape_is_invariant_to_map_scale_and_does_not_report_metric_scale(self):
        for scale in (1e-8, 1., 1000.):
            with self.subTest(scale=scale):
                result = trajectory_metrics.compare_visual(self.reference, self.t, self.p*scale)
                self.assertEqual(result['status'], 'ok')
                self.assertLess(result['ate_sim3_rmse_mm'], 1e-8)
                self.assertNotIn('scale_board_over_trajectory', result)
                self.assertNotIn('ate_se3_rmse_mm', result)
        distorted = self.p.copy()
        distorted[:, 1] += .05*np.sin(self.t*10)
        self.assertGreater(trajectory_metrics.compare_visual(self.reference, self.t, distorted)['ate_sim3_rmse_mm'], 20.)

    def test_rejected_map_is_reported_in_c_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            execution = ExecutionOptions(RunPaths(Path(tmp)), None, 1)
            video = Path('C.insv')
            rejected = [dict(index=0, reason='scale divergence')]
            with patch.object(trajectory.registry, 'read_insv_serial', return_value='cam-serial'), \
                 patch.object(trajectory, 'prepare_recording') as prep, \
                 patch.object(trajectory.mapping, 'build'), \
                 patch.object(trajectory.mapping, 'choose_map',
                              side_effect=trajectory.mapping.MapAcceptanceError('cam-serial', 'front', rejected)), \
                 patch.object(trajectory.board_pnp, 'board_reference', return_value=self.reference):
                result = trajectory.trajectory_check(video, {}, execution, grid={}, board=self.board,
                    trajectory_configuration=config.load('calibration').load_trajectory_validation(tag_size_m=.0357),
                    calibration_json=SAMPLE_CAMERA_JSON, bundle='factory', tag='candidate')
            self.assertEqual(prep.call_args.args[2].orb.initial_tag.size_m, .0357)
            self.assertEqual(result['status'], 'trajectory_failed')
            self.assertIn('scale divergence', result['reason'])
            self.assertEqual(result['map_selection'], dict(index=None, rejected=rejected))
            json.dumps(result, allow_nan=False)

    def test_calibration_c_uses_same_engine_and_cache_identity_for_both_lenses(self):
        from umi.calibration.validation import joint_trajectory
        from umi.core.geometry import imu_from_camera
        from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'VID.insv'
            video.write_bytes(b'fixture video')
            times = np.array([0.])
            prepared = SimpleNamespace(video_times_s=times, imu=np.zeros((2, 7)))
            raw = VisualObservations(times, np.eye(4)[None, ...], np.array([0]), 'map')
            fused = SimpleNamespace(T_reference_imu=np.eye(4)[None, ...],
                                    evidence=dict(localization_fraction=1.))
            measured = calibration_assets.read_basalt(SAMPLE_CAMERA_JSON)
            expected_center = imu_from_camera(measured)[:3, 3]
            configuration = config.load('calibration')
            values = configuration.load_trajectory_validation()
            for lens, mask_key in (('front', 'mask'), ('rear', 'rear_mask')):
                with self.subTest(lens=lens):
                    execution = ExecutionOptions(RunPaths(root / lens), '2-3', 1)
                    generator, _ = trajectory.prepare_backend(lens=lens, serial='cam-serial')
                    selection = dict(index=0, rejected=[], placement=dict(
                        scale=1.0, R_ref_map=np.eye(3).tolist(), t_ref_map=[0., 0., 0.]))
                    with patch.object(VisualObservations, 'placed', return_value=raw), \
                         patch.object(trajectory, 'prepare_recording', return_value=prepared) as prep, \
                         patch.object(trajectory.mapping, 'build') as build, \
                         patch.object(trajectory.mapping, 'choose_map', return_value=(selection, raw)), \
                         patch.object(trajectory.fusion, 'fuse', return_value=fused) as fuse, \
                         patch.object(trajectory.board_pnp, 'board_reference', return_value={'n_frames': 1}), \
                         patch.object(trajectory_metrics, 'compare', return_value={'status': 'ok'}) as compare:
                        check = trajectory.trajectory_check(
                            video, {}, execution, calibration_json=SAMPLE_CAMERA_JSON, bundle='measured',
                            tag='candidate', grid={}, board=configuration.values.board,
                            trajectory_configuration=values, generator=generator)
                    self.assertEqual(prep.call_args.kwargs['cores'], '2-3')
                    self.assertEqual(build.call_args.args[1], lens)
                    self.assertEqual(set(fuse.call_args.args[2]), {lens})
                    self.assertEqual(check['status'], 'ok')
                    np.testing.assert_allclose(compare.call_args.args[2], [expected_center])
                    mask = prep.call_args.args[1].files[mask_key]
                    identity = joint_trajectory.visual_cache_identity(
                        artifact_identity.file_hash(video), lens, measured, values.values,
                        joint_trajectory.c_validation_parameters(), mask_sha256=artifact_identity.file_hash(mask))
                    cached = joint_trajectory.load_visual_observations([execution.paths.run_directory], identity)
                    self.assertIsNotNone(cached)
                    np.testing.assert_array_equal(cached[2].indices, raw.indices)


"""Boundary tests for evidence freshness, installed identity and checkpoint dependencies."""


class GravityFailureTests(unittest.TestCase):
    def test_missing_malformed_or_refused_output_does_not_reuse_an_old_success(self):
        cfg=config.load('calibration').values.gravity
        for mode in ('missing','malformed','refused'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                dataset=root/'ds';(dataset/'mav0/imu0').mkdir(parents=True)
                (dataset/'mav0/imu0/data.csv').write_text('0,0,0,0,0,0,9.81')
                execution=ExecutionOptions(RunPaths(root/'out'),None,1)
                old=execution.paths.work/'gravity_check_old'
                old.mkdir(parents=True)
                (old/'imu_calib_physical_check.json').write_text('{"status":"REPORT_ONLY"}')
                def command(argv,*args,**kwargs):
                    dest=Path(argv[argv.index('--out')+1])
                    self.assertNotEqual(dest,old)
                    if mode=='malformed': (dest/'imu_calib_physical_check.json').write_text('{')
                    return 5 if mode=='refused' else 0
                with patch.object(calibration_runtime,'run_calibration_command',side_effect=command):
                    with self.assertRaises(json.JSONDecodeError if mode == 'malformed' else RuntimeError):
                        gravity.validate_gravity(dataset,SAMPLE_CAMERA_JSON,cfg,execution)
                self.assertEqual((old/'imu_calib_physical_check.json').read_text(),'{"status":"REPORT_ONLY"}')


class SolverAdapterTests(unittest.TestCase):
    def test_b_receives_exact_a_snapshot_and_solver_dirs_do_not_share_caches(self):
        from umi.calibration.solve import basalt
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            execution=ExecutionOptions(RunPaths(root/'out'),None,1)
            commands=[]
            initial=SAMPLE_CAMERA_JSON.read_bytes()
            def command(argv,log,**kwargs):
                argv=list(map(str,argv));commands.append(argv)
                if '--result-path' in argv:
                    directory=Path(argv[argv.index('--result-path')+1])
                    if 'basalt_calibrate_imu' in ' '.join(argv):
                        self.assertEqual((directory/'calibration.json').read_bytes(),initial)
                        self.assertFalse((directory/'corners.cereal').exists())
                    (directory/'calibration.json').write_bytes(initial)
                    (directory/'corners.cereal').write_text('solver cache')
                return 0
            with patch.object(calibration_runtime,'run_calibration_command',side_effect=command):
                a=basalt.estimate_intrinsics(root/'A',{},execution)
                self.assertFalse((a.calibration_json.parent/'corners.cereal').exists())
                b=basalt.estimate_camera_imu(root/'B',{},a,config.load('calibration').values.imu,execution)
            self.assertEqual(b.calibration_json.read_bytes(),initial)
            self.assertEqual(len(commands),4)
            self.assertIn('--fixed-scale-opt-offset',commands[-1])
            self.assertIn('--cam-types',commands[1])

    def test_rear_cli_uses_explicit_exit_code_and_preserves_options(self):
        from umi.apps import calib as cli
        with patch('umi.calibration.workflow.run',return_value=1) as run:
            self.assertEqual(cli.main(['run','/data/rear','--recompute']),1)
            self.assertEqual(run.call_args.args[0].lens,'rear')
            self.assertTrue(run.call_args.args[0].force)


"""双镜头档案只读查询：损坏隔离、来源选择与套件缺项的退出语义。"""


class ResultReportTests(unittest.TestCase):
    def test_modern_pair_is_portable_and_tampering_or_wrong_owner_is_rejected(self):
        import shutil
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out, portable = root / 'result', root / 'portable'
            description = calibration.make_result(SAMPLE_CAMERA_JSON, out,
                provenance=dict(camera_serial='camera', lens='front', board=dict(tagSize=.024)))
            portable.mkdir()
            for name in ('calibration.json', 'manifest.json'):
                shutil.copy2(out / name, portable / name)
            self.assertEqual(calibration.describe(portable, 'registry')['id'], description['id'])
            (portable / 'calibration.json').write_text((portable / 'calibration.json').read_text() + ' ')
            with self.assertRaisesRegex(calibration.CalibrationError, '校验失败'):
                calibration.describe(portable, 'registry')
            with patch.object(registry, 'load_index') as load:
                with self.assertRaisesRegex(registry.RegistryError, '序列号'):
                    registry.register('other_camera', out)
            load.assert_not_called()
    def test_registry_always_checks_version_assets(self):
        self.enterContext(RegistryVersionWorkspace())
        sample = registry.get('CAMERA_A')
        for path in (Path(sample['json']),):
            original = artifact_identity.file_hash
            with self.subTest(path=path), patch.object(artifact_identity, 'file_hash', side_effect=lambda value: '0'*64 if Path(value) == path else original(value)):
                with self.assertRaisesRegex(registry.RegistryError, '哈希'):
                    registry.get('CAMERA_A')


    def test_rendering_and_reading_never_execute_or_query_devices(self):

        from umi.calibration import result_io
        from umi.calibration.pipeline.steps import StageRunner
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            from umi.calibration import workflow
            from umi.calibration.pipeline import inputs
            self.assertEqual(workflow.run(inputs.parse_run_args(args)), 0)
            out = Path(args.out)
            before = {str(p.relative_to(out)):p.read_bytes() for p in out.rglob('*') if p.is_file()}
            with patch.object(registry, 'get', side_effect=AssertionError('reader must be pure')), \
                 patch.object(StageRunner, '__init__', side_effect=AssertionError('reader must not decode execution')):
                doc = result_io.load_result(out)
                text = reports.render(doc)
            self.assertIn('结论：PASS', text)
            self.assertIn('./umi-calib.sh install', text)
            self.assertEqual(before, {str(p.relative_to(out)):p.read_bytes() for p in out.rglob('*') if p.is_file()})
            self.assertFalse((out/'run/work').exists())

    @staticmethod
    def empty_registry(root: Path) -> Path:
        target = root/'registry'
        target.mkdir()
        (target/'index.json').write_text(json.dumps(dict(kind='umi_device_registry', version=3, devices={})))
        return target

    def test_manual_install_copies_result_and_updates_activation_snapshot(self):

        from umi.calibration import result_io, workflow
        from umi.calibration.pipeline import inputs
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp), mock_install=False) as (args, _, _):
            target = self.empty_registry(Path(tmp))
            with patch.multiple(registry, ROOT=target, INDEX=target/'index.json', CAMERAS=target/'cameras'):
                self.assertEqual(workflow.run(inputs.parse_run_args(args)), 0)
                out = Path(args.out)
                self.assertEqual(registry.load_index()['devices'], {})
                self.assertEqual(devices.install_bundle(out), 0)
                doc = result_io.load_result(out, complete=True)
                self.assertEqual(doc['activation']['state'], 'active')
                installed = Path(registry.get('camera')['dir'])
                self.assertEqual({p.name for p in installed.iterdir()}, {'manifest.json','calibration.json'})
                self.assertEqual((out/'report.txt').read_bytes(), (installed.parent/'report.txt').read_bytes())

    def test_install_rejects_incomplete_or_wrong_identity_without_registry_write(self):

        from umi.calibration import result_io, workflow
        from umi.calibration.pipeline import inputs
        for case in ('serial', 'incomplete', 'parameters', 'manifest', 'fingerprint', 'locked', 'verify'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp), mock_install=False) as (args, _, _):
                self.assertEqual(workflow.run(inputs.parse_run_args(args)), 0)
                out = Path(args.out)
                doc = result_io.read(out)
                if case == 'incomplete':
                    doc['execution']['status'] = 'interrupted'
                    result_io.write(out, doc)
                elif case == 'parameters':
                    with (out/'calibration.json').open('a') as f: f.write(' ')
                elif case == 'manifest':
                    manifest = json.loads((out/'manifest.json').read_text())
                    manifest['lens'] = 'rear'
                    (out/'manifest.json').write_text(json.dumps(manifest))
                elif case == 'fingerprint':
                    doc['evaluation']['evidence_fingerprint'] = 'changed'
                    result_io.write(out, doc)
                elif case == 'verify':
                    doc['operation']='verify'
                    result_io.write(out, doc)
                from contextlib import nullcontext

                from umi.infra.files import locked
                lock = locked(out / 'run', name='.lock') if case == 'locked' else nullcontext()
                with lock, patch.object(registry, 'register') as register:
                    self.assertEqual(devices.install_bundle(out, camera_serial='other' if case == 'serial' else None), 2)
                    register.assert_not_called()

    def test_rejected_result_can_never_be_installed(self):

        from umi.calibration import workflow
        from umi.calibration.pipeline import inputs
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp),
                trajectory=sample_trajectory(ate=40), mock_install=False) as (args, _, _):
            self.assertEqual(workflow.run(inputs.parse_run_args(args)), 1)
            with self.assertRaises(devices.RejectedResult):
                devices._installable(Path(args.out), 'front')
            with patch.object(registry, 'register') as register:
                self.assertEqual(devices.install_bundle(Path(args.out)), 1)
                register.assert_not_called()

    def test_old_layouts_and_measurement_versions_are_refused_without_writing(self):
        from umi.calibration import result_io
        for version in (1,2,4):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp)
                path=out/'run/record.json'
                path.parent.mkdir()
                path.write_text(json.dumps(dict(kind='umi_calibration_run', schema_version=version)))
                original=path.read_bytes()
                with self.assertRaises(ValueError): result_io.load_result(out)
                self.assertEqual(devices.install_bundle(out), 2)
                self.assertEqual(path.read_bytes(), original)

    def test_errors_and_scale_are_presented_without_claiming_task_accuracy(self):
        data=dict(status='ok', ate_se3_rmse_mm=5.423, ate_se3_p95_mm=10.695,
                  ate_sim3_rmse_mm=1.827, scale_board_over_trajectory=1.076054,
                  board_frames=2076, n=2076, board_extent_m=.40477)
        text='\n'.join(reports.trajectory_error_lines(data))
        for expected in ('5.42', '10.70', '1.83', '1.0761', '-7.07%', '2076', '夹爪尖误差'):
            self.assertIn(expected,text)
        for data in (None,dict(status='trajectory_failed',reason='建图失败')):
            text='\n'.join(reports.trajectory_error_lines(data))
            self.assertIn('无法评估',text)
            self.assertNotIn('0.00',text)


class FrameSelectionAndHardeningTests(unittest.TestCase):
    @staticmethod
    def _tag_quad(cx: float, cy: float, size: float = 40.0) -> np.ndarray:
        h = size / 2.0
        return np.array([[cx - h, cy + h], [cx + h, cy + h], [cx + h, cy - h], [cx - h, cy - h]], dtype=float)

    def test_bag_conversion_filters_timestamps_and_imu_window(self):
        from umi.calibration import euroc_to_bag

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            euroc = root / 'euroc'
            img_dir = euroc / 'mav0/cam0/data'
            imu_dir = euroc / 'mav0/imu0'
            img_dir.mkdir(parents=True)
            imu_dir.mkdir(parents=True)
            ts_list = [1_000_000_000 + i * 33_000_000 for i in range(6)]
            cam_lines = ['#timestamp [ns],filename']
            for ts in ts_list:
                name = f'{ts}.png'
                cv2.imwrite(str(img_dir / name), np.full((32, 32), 120, dtype=np.uint8))
                cam_lines.append(f'{ts},{name}')
            (euroc / 'mav0/cam0/data.csv').write_text('\n'.join(cam_lines) + '\n', encoding='utf-8')
            imu_lines = ['#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z']
            for i in range(20):
                imu_lines.append(f'{1_000_000_000 + i * 10_000_000},0,0,0,0,0,9.81')
            (imu_dir / 'data.csv').write_text('\n'.join(imu_lines) + '\n', encoding='utf-8')
            out_bag = root / 'filtered.bag'
            manifest = euroc_to_bag.write_mono_bag(
                euroc,
                out_bag,
                selected_timestamps_ns=[ts_list[1], ts_list[3], ts_list[4]],
                imu_window_ns=(1_020_000_000, 1_120_000_000),
            )
            self.assertEqual(manifest['source_n_images'], 6)
            self.assertEqual(manifest['n_images'], 3)
            self.assertEqual(manifest['source_n_imu'], 20)
            self.assertEqual(manifest['n_imu'], 11)
            self.assertTrue(manifest['selected_filter_applied'])
            self.assertEqual(manifest['imu_window_ns'], [1_020_000_000, 1_120_000_000])

    def test_b_selection_trims_head_tail_preserves_continuity_and_tracks_gap(self):
        from umi.calibration.solve import frame_selection

        params = replace(
            config.load('calibration').values.camera_imu_selection,
            min_tags=4,
            blur_sharpness_ratio=0.5,
            max_blur_drop_gap_s=0.10,
            minimum_kept_frames=5,
            coarse_toff_prealign_enabled=False,
        )
        # 20 frames at 30 Hz (~33 ms step):
        # 0: isolated single head frame (should be trimmed)
        # 1..3: no board
        # 4..14: sustained visible run, frame 7 is blurry (droppable -> 66 ms gap <= 100 ms),
        #        frames 10,11 missing -> 100 ms gap, frame 12 is blurry (NOT droppable -> would create 133 ms gap!)
        # 15..19: tail no board
        good_dets = {i: self._tag_quad(960 + i * 40, 960) for i in range(6)}
        screened = []
        for idx in range(20):
            ts = 1_000_000_000 + idx * 33_333_333
            if idx in (1, 2, 3, 10, 11, 15, 16, 17, 18, 19):
                dets, sharp = {}, 0.0
            elif idx in (7, 12):
                dets, sharp = good_dets, 0.2
            else:
                dets, sharp = good_dets, 2.0
            screened.append(frame_selection.ScreenedFrame(idx, ts, dets, sharp))

        with tempfile.TemporaryDirectory() as tmp:
            euroc = Path(tmp)
            with patch.object(frame_selection, 'screen_euroc_frames', return_value=screened):
                result = frame_selection.select_camera_imu_frames(euroc, None, None, params)
        self.assertTrue(result['active'])
        kept_indices = [round((t - 1_000_000_000) / 33_333_333) for t in result['selected_timestamps_ns']]
        self.assertNotIn(0, kept_indices)
        self.assertNotIn(7, kept_indices)
        self.assertIn(12, kept_indices)
        self.assertEqual(kept_indices[0], 4)
        self.assertEqual(kept_indices[-1], 14)
        self.assertEqual(result['stats']['trimmed_head_frames'], 4)
        self.assertEqual(result['stats']['trimmed_tail_frames'], 5)
        self.assertEqual(result['stats']['dropped_blur_frames'], 1)
        self.assertAlmostEqual(result['stats']['max_board_gap_s'], 0.1, places=2)

    def test_coarse_time_offset_recovers_known_positive_shift(self):
        from scipy.spatial.transform import Rotation
        from umi.calibration.solve import frame_selection

        true_offset_s = 0.0065
        t_imu = np.arange(0.0, 6.0, 0.002)
        # Smooth multi-peak angular velocity profile along Z.
        wz_imu = 1.5 * np.sin(2.0 * np.pi * 0.45 * t_imu) + 0.9 * np.cos(2.0 * np.pi * 0.85 * t_imu)
        gyro = np.column_stack([np.zeros_like(wz_imu), np.zeros_like(wz_imu), wz_imu])

        t_cam = np.arange(0.2, 5.8, 1.0 / 30.0)
        # Camera time t_cam observes IMU physical time t_cam + true_offset_s.
        t_phys = t_cam + true_offset_s
        theta = (
            -1.5 / (2.0 * np.pi * 0.45) * np.cos(2.0 * np.pi * 0.45 * t_phys)
            + 0.9 / (2.0 * np.pi * 0.85) * np.sin(2.0 * np.pi * 0.85 * t_phys)
        )
        rots = Rotation.from_rotvec(np.column_stack([np.zeros_like(theta), np.zeros_like(theta), theta])).as_matrix()
        est = frame_selection.estimate_coarse_time_offset_ns(t_cam, rots, t_imu, gyro)
        self.assertEqual(est['status'], 'ok')
        self.assertGreater(est['correlation'], 0.95)
        self.assertAlmostEqual(est['offset_ns'] / 1e6, 6.5, delta=0.8)

    def test_a_selection_caps_center_frames_and_preserves_rare_outer_direction(self):
        from umi.calibration.solve import frame_selection

        params = replace(
            config.load('calibration').values.intrinsics_selection,
            target_frames=80,
            max_center_frames=15,
            max_outer_frames_per_sector=20,
            minimum_frames_after_prune=20,
        )
        screened = []
        # 120 center frames + 10 rare bottom-edge outer frames (r ~ 0.85, down direction).
        for idx in range(120):
            dets = {t: self._tag_quad(960 + (t - 3) * 35, 960) for t in range(6)}
            screened.append(frame_selection.ScreenedFrame(idx, 1_000_000_000 + idx * 33_000_000, dets, 2.0))
        rare_ts = set()
        for k in range(10):
            idx = 120 + k
            ts = 1_000_000_000 + idx * 33_000_000
            rare_ts.add(ts)
            dets = {t: self._tag_quad(960 + (t - 3) * 35, 960 + 816) for t in range(6)}
            screened.append(frame_selection.ScreenedFrame(idx, ts, dets, 2.0))

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(frame_selection, 'screen_euroc_frames', return_value=screened):
                res1 = frame_selection.select_intrinsics_frames(Path(tmp), params)
                res2 = frame_selection.select_intrinsics_frames(Path(tmp), params)
        self.assertTrue(res1['active'])
        self.assertEqual(res1['selected_timestamps_ns'], res2['selected_timestamps_ns'])
        self.assertTrue(rare_ts.issubset(set(res1['selected_timestamps_ns'])))
        self.assertLessEqual(res1['stats']['center_frames'], 15)
        self.assertEqual(res1['stats']['outer_frames'], 10)

        # Verify mid-ring frames are never starved when abundant outer, mid, and center frames coexist.
        rich_params = config.load('calibration').values.intrinsics_selection
        rich_screened = []
        frame_id = 0
        # 220 outer frames across all 8 sectors (r ~ 0.82)
        for k in range(220):
            ang = (k % 8) * (np.pi / 4.0)
            cx = 960.0 + 790.0 * np.cos(ang)
            cy = 960.0 + 790.0 * np.sin(ang)
            dets = {t: self._tag_quad(cx + (t % 3 - 1) * 28, cy + (t // 3 - 0.5) * 28) for t in range(6)}
            rich_screened.append(frame_selection.ScreenedFrame(frame_id, 1_000_000_000 + frame_id * 33_000_000, dets, 2.0))
            frame_id += 1
        # 100 mid-ring frames across all 4 quadrants (r ~ 0.64 < 0.75)
        for k in range(100):
            ang = (k % 4) * (np.pi / 2.0) + np.pi / 4.0
            cx = 960.0 + 580.0 * np.cos(ang)
            cy = 960.0 + 580.0 * np.sin(ang)
            dets = {t: self._tag_quad(cx + (t % 3 - 1) * 24, cy + (t // 3 - 0.5) * 24) for t in range(6)}
            rich_screened.append(frame_selection.ScreenedFrame(frame_id, 1_000_000_000 + frame_id * 33_000_000, dets, 2.0))
            frame_id += 1
        # 100 center frames (r < 0.35)
        for k in range(100):
            dets = {t: self._tag_quad(960.0 + (t - 3) * 25, 960.0) for t in range(6)}
            rich_screened.append(frame_selection.ScreenedFrame(frame_id, 1_000_000_000 + frame_id * 33_000_000, dets, 2.0))
            frame_id += 1
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(frame_selection, 'screen_euroc_frames', return_value=rich_screened):
                res_rich = frame_selection.select_intrinsics_frames(Path(tmp), rich_params)
        self.assertGreaterEqual(res_rich['stats']['mid_frames'], 60)
        self.assertGreaterEqual(res_rich['stats']['center_frames'], 50)
        self.assertLessEqual(res_rich['stats']['outer_frames'], 160)

    def test_damping_diagnostics_detects_phase2_lambda_lockup_and_prealign_sumback(self):
        from umi.calibration.models import ExecutionOptions, RunPaths
        from umi.devices import calibration_assets as assets

        locked_log = (
            'Current error: 544122\n'
            '\t[REJECTED] lambda: 6.98e+08 max_inc: 5.8813\n'
            'Optimization Converged !!\n'
            'Current error: 544122\n'
            '\t[ACCEPTED] lambda: 9.21e+08 max_inc: 6.23e-09\n'
            'Optimization Converged !!\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / 'camera_imu.log'
            log.write_text(locked_log, encoding='utf-8')
            diag = basalt.parse_damping_diagnostics(log)
            self.assertTrue(diag['lambda_locked'])
            self.assertEqual(diag['last_phase_iterations'], 1)
            self.assertGreater(diag['last_lambda'], 1e8)

            # Verify estimate_camera_imu blocks lambda lockup with actionable message.
            sample_raw = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            init_path = root / 'init.json'
            init_path.write_text(json.dumps(sample_raw), encoding='utf-8')
            zero_doc = json.loads(json.dumps(sample_raw))
            zero_doc['value0']['cam_time_offset_ns'] = 0
            out_path = root / 'solved.json'
            out_path.write_text(json.dumps(zero_doc), encoding='utf-8')
            paths = RunPaths(root / 'run_out')
            paths.logs.mkdir(parents=True)
            (paths.logs / 'camera_imu.log').write_text(locked_log, encoding='utf-8')
            execution = ExecutionOptions(paths, None, 1, {})
            intr = IntrinsicsResult(init_path, board_pnp.read_kb4(init_path), {}, {})
            with patch.object(basalt, '_run_solver', return_value=(out_path, {})), \
                    self.assertRaisesRegex(ValueError, '阻尼锁死'):
                basalt.estimate_camera_imu(None, {}, intr, config.load('calibration').values.imu, execution)

            # Verify prealign offset sums cleanly back into final calibration.json while preserving optical_hash.
            clean_log = (
                'Current error: 100\n\t[ACCEPTED] lambda: 1e-06\nOptimization Converged !!\n'
                'Current error: 90\n\t[ACCEPTED] lambda: 1e-06\n'
                'Current error: 80\n\t[ACCEPTED] lambda: 1e-06\n'
                'Current error: 75\n\t[ACCEPTED] lambda: 1e-06\nOptimization Converged !!\n'
            )
            (paths.logs / 'camera_imu.log').write_text(clean_log, encoding='utf-8')
            residual_doc = json.loads(json.dumps(sample_raw))
            residual_doc['value0']['cam_time_offset_ns'] = 430_000
            out_path.write_text(json.dumps(residual_doc), encoding='utf-8')
            fake_sel = dict(
                active=True,
                selected_timestamps_ns=[1, 2, 3],
                imu_window_ns=(0, 5),
                prealign_toff_ns=6_000_000,
                stats=dict(
                    enabled=True, active=True, total_frames=10, kept_frames=3,
                    trimmed_head_frames=1, trimmed_tail_frames=1, dropped_low_tag_frames=0,
                    dropped_pnp_frames=0, dropped_blur_frames=0, max_board_gap_s=0.05,
                    valid_frame_fraction=1.0, insufficient_frames=False, pnp_verified=True,
                    coarse_toff=dict(status='ok', offset_ns=6_000_000, correlation=0.95, pairs=50),
                    prealign_toff_ns=6_000_000,
                ),
            )
            with patch.object(basalt.frame_selection, 'select_camera_imu_frames', return_value=fake_sel), \
                    patch.object(basalt, '_run_solver', return_value=(out_path, {'mean_reprojection_px': 0.4})):
                res = basalt.estimate_camera_imu(
                    root, {}, intr, config.load('calibration').values.imu, execution,
                    selection_parameters=config.load('calibration').values.camera_imu_selection,
                )
            self.assertEqual(res.parameters['cam_time_offset_ns'], 6_430_000)
            self.assertEqual(res.solver_metrics['selection']['final_toff_ns'], 6_430_000)
            self.assertEqual(assets.optical_hash(res.parameters), assets.optical_hash(assets.read_basalt(init_path)))

    def test_detect_lm_deadlock_identifies_capped_lambda_loop_without_false_positives(self):
        from umi.calibration.solve import basalt

        def stalled_block(lam: float = 100.0) -> str:
            return (
                '[LINEARIZE] Error: 280771 num points 237741\n'
                + f'\t[REJECTED] lambda:{lam:g} step_quality: -10276.5 max_inc: 0.00108724 Error: 280772\n' * 10
                + 'Current error: 280771 num_points 237741 mean reprojection 0.683048 opt_time 1600ms.\n'
            )

        accepted_block = (
            '[LINEARIZE] Error: 281000 num points 237741\n'
            '\t[REJECTED] lambda:0.1 max_inc: 0.5 Error: 281001\n'
            '\t[ACCEPTED] lambda:0.4 max_inc: 0.2 Error: 280771\n'
            'Current error: 280771 num_points 237741 mean reprojection 0.683048 opt_time 900ms.\n'
        )

        # Normal progress or fewer than 8 stalled rounds must not trigger.
        self.assertIsNone(basalt.detect_lm_deadlock(accepted_block * 12))
        self.assertIsNone(basalt.detect_lm_deadlock(accepted_block + stalled_block(100.0) * 7))

        # Climbing lambda across rounds must not trigger while lambda is still increasing.
        climbing = ''.join(stalled_block(10.0 ** k) for k in range(-4, 5))
        self.assertIsNone(basalt.detect_lm_deadlock(climbing))

        # 8+ consecutive zero-accept rounds at capped lambda triggers deadlock detection.
        deadlocked = accepted_block + stalled_block(100.0) * 8
        info = basalt.detect_lm_deadlock(deadlocked)
        self.assertIsNotNone(info)
        self.assertEqual(info['stalled_iterations'], 8)
        self.assertAlmostEqual(info['last_lambda'], 100.0)
        self.assertAlmostEqual(info['last_max_inc'], 0.00108724)
        self.assertAlmostEqual(info['mean_reprojection_px'], 0.683048, places=5)

        # Previous deadlocked run before SOLVER_MARKER must not poison a new invocation.
        restarted = deadlocked + f'\n{basalt.SOLVER_MARKER}camera_imu===\n' + accepted_block * 3
        self.assertIsNone(basalt.detect_lm_deadlock(restarted))

    def test_solver_watchdog_aborts_deadlocked_child_process_promptly(self):
        from umi.calibration.solve import basalt

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / 'camera_imu.log'
            script = root / 'hang_solver.py'
            script.write_text(
                'import sys, time\n'
                'block = (\n'
                '    "[LINEARIZE] Error: 280771 num points 237741\\n"\n'
                '    + "\\t[REJECTED] lambda:100 step_quality: -10276.5 max_inc: 0.00108724 Error: 280772\\n" * 10\n'
                '    + "Current error: 280771 num_points 237741 mean reprojection 0.683048 opt_time 1600ms.\\n"\n'
                ')\n'
                'for _ in range(9):\n'
                '    sys.stdout.write(block)\n'
                'sys.stdout.flush()\n'
                'time.sleep(30)\n',
                encoding='utf-8',
            )
            t0 = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, 'LM 阻尼死循环'):
                calibration_runtime.run_calibration_command(
                    [sys.executable, str(script)],
                    log,
                    watchdog=lambda: basalt._solver_watchdog(log, 'B'),
                    watchdog_interval_s=0.1,
                )
            self.assertLess(time.monotonic() - t0, 5.0)

    def test_tail_knot_sliver_guard_and_upstream_failure_suggestion(self):
        from umi.calibration import reports
        from umi.calibration.solve import frame_selection

        # 41210.068 ms span -> 0.068 ms past a 10 ms knot; must back off to ~7.9 ms remainder.
        imu_ts = np.arange(850_455_000, 42_060_524_000, 1_000_000, dtype=np.int64)
        imu_ts[-1] = 42_060_523_000
        adjusted = frame_selection._avoid_basalt_tail_knot_sliver(
            imu_ts, 850_000_000, 42_061_179_517, min_hi=41_960_000_000
        )
        last_kept = imu_ts[imu_ts <= adjusted][-1]
        rem_ns = int(last_kept - imu_ts[0]) % 10_000_000
        self.assertGreaterEqual(rem_ns, 5_000_000)
        self.assertLess(rem_ns, 9_000_000)

        # Already well-supported remainder (6.5 ms) must stay unchanged.
        imu_ok = np.arange(850_000_000, 42_057_000_000, 1_000_000, dtype=np.int64)
        imu_ok[-1] = 42_056_500_000
        self.assertEqual(
            frame_selection._avoid_basalt_tail_knot_sliver(imu_ok, 850_000_000, 42_057_000_000, min_hi=41_960_000_000),
            42_057_000_000,
        )

        # When B fails upstream before C runs, do not falsely advise re-recording C.
        doc = dict(
            execution=dict(status='failed', error=dict(step='estimate_camera_imu', reason='deadlock')),
            measurements=dict(estimate_intrinsics=dict(data={})),
        )
        evaluation = dict(checks=[dict(id='trajectory.available', result='UNAVAILABLE', value=None, limit='ok')])
        tips = reports.actionable_suggestions(doc, evaluation)
        self.assertTrue(any('无需重录 C' in t for t in tips))
        self.assertFalse(any('重录 C 段' in t for t in tips))


class AcceptanceUpgradeAndCrossLensTests(unittest.TestCase):
    def test_missing_a_direction_triggers_warn_instead_of_info(self):
        from umi.calibration.models import Decision

        checks = []
        metrics = dict(
            reach_radius_percentile=0.85,
            coverage_percentile=99.0,
            coverage_reach_threshold=0.75,
            frames_reaching_by_direction=dict(right=23, left=25, down=0, up=89),
        )
        acceptance.coverage_checks(checks, metrics, 0.75, minimum_direction_frames=3)
        by_id = {row['id']: row for row in checks}
        self.assertEqual(by_id['intrinsics.coverage_directions']['result'], 'WARN')
        self.assertIn('下0', by_id['intrinsics.coverage_directions']['limit'])
        self.assertEqual(acceptance.decision(checks), Decision.WARNINGS)

    def test_b_accel_excitation_gap_and_negative_toff_trigger_warn(self):
        from umi.calibration.models import CameraImuResult
        from umi.devices import calibration_assets as assets

        params = config.load('calibration').values.checks
        ref = assets.read_basalt(SAMPLE_CAMERA_JSON)
        bad = json.loads(json.dumps(ref))
        bad['cam_time_offset_ns'] = -11_287_000
        result = CameraImuResult(
            Path('unused'),
            bad,
            dict(corners_per_frame=80, mean_reprojection_px=0.5, rms_reprojection_px=0.6,
                 selection=dict(max_board_gap_s=0.95)),
        )
        rows = acceptance.assess_camera_imu(
            result, dict(gyro_norm_p95_rad_s=1.2, accel_norm_std_m_s2=0.15), params
        )
        by_id = {row['id']: row for row in rows}
        self.assertEqual(by_id['camera_imu.accel_excitation']['result'], 'WARN')
        self.assertEqual(by_id['camera_imu.board_gap']['result'], 'WARN')
        self.assertEqual(by_id['camera_imu.time_offset_sign']['result'], 'FAIL')
        self.assertEqual(acceptance.decision(rows).value, 'rejected')

    def test_cross_lens_checks_use_diag_minus1_1_minus1_and_flag_drift(self):
        from scipy.spatial.transform import Rotation

        params = config.load('calibration').values.checks
        front = dict(p=[0.0, 0.0, 0.0], q_xyzw=[0.0, 0.0, 0.0, 1.0], cam_time_offset_ns=6_430_000)

        # Good X3 pair: axial -30 mm, 1.5 deg sensor Z-roll (physical mounting), 0.3 deg tilt, 0.33 ms toff diff.
        R_good = np.diag([-1.0, 1.0, -1.0]) @ Rotation.from_euler('xyz', [0.25, 0.15, -1.5], degrees=True).as_matrix()
        rear_good = dict(
            p=[-0.0012, -0.0003, -0.0300],
            q_xyzw=Rotation.from_matrix(R_good).as_quat().tolist(),
            cam_time_offset_ns=6_100_000,
        )
        rows, summary = acceptance.assess_cross_lens(
            'front', front, dict(lens='rear', version='v1', intrinsics_source='measured', parameters=rear_good), params
        )
        self.assertTrue(all(row['result'] == 'OK' for row in rows), rows)
        self.assertAlmostEqual(summary['axial_baseline_mm'], 30.0, places=2)
        self.assertLess(summary['optical_tilt_deg'], 0.5)

        # Drifted pair: axial 24.80 mm, ~1.7 deg tilt, 1.92 ms toff diff -> WARN + joint guidance.
        R_bad = np.diag([-1.0, 1.0, -1.0]) @ Rotation.from_euler('xyz', [0.9, 1.4, -1.5], degrees=True).as_matrix()
        rear_bad = dict(
            p=[-0.0002, -0.0002, -0.02480],
            q_xyzw=Rotation.from_matrix(R_bad).as_quat().tolist(),
            cam_time_offset_ns=4_510_000,
        )
        rows_bad, summary_bad = acceptance.assess_cross_lens(
            'front', front, dict(lens='rear', version='v2', intrinsics_source='measured', parameters=rear_bad), params
        )
        by_id = {row['id']: row for row in rows_bad}
        self.assertEqual(by_id['cross_lens.axial_baseline']['result'], 'WARN')
        self.assertEqual(by_id['cross_lens.optical_tilt']['result'], 'WARN')
        self.assertEqual(by_id['cross_lens.time_offset_diff']['result'], 'WARN')
        text = '\n'.join(reports.cross_lens_lines(dict(cross_lens=summary_bad, checks=rows_bad)))
        self.assertIn('./umi-calib.sh joint', text)

        # Dual-refined pair with normal X3 hardware tilt (1.3 deg) and paraxial baseline (23.46 mm):
        # axial baseline and tilt are OK, weak monocular B accel is INFO (not WARN), while toff diff still WARNs.
        R_hw = np.diag([-1.0, 1.0, -1.0]) @ Rotation.from_euler('xyz', [0.8, 1.0, -1.0], degrees=True).as_matrix()
        rear_hw = dict(
            p=[0.0009, -0.0007, -0.02346],
            q_xyzw=Rotation.from_matrix(R_hw).as_quat().tolist(),
            cam_time_offset_ns=3_483_000,
        )
        rows_joint, _ = acceptance.assess_cross_lens(
            'front',
            front,
            dict(lens='rear', version='batch_candidate', origin='batch', intrinsics_source='measured', parameters=rear_hw),
            params,
            joint_refined=True,
        )
        by_joint = {row['id']: row for row in rows_joint}
        self.assertEqual(by_joint['cross_lens.axial_baseline']['result'], 'OK')
        self.assertEqual(by_joint['cross_lens.optical_tilt']['result'], 'OK')
        self.assertEqual(by_joint['cross_lens.time_offset_diff']['result'], 'WARN')
        b_rows_joint = acceptance.assess_camera_imu(
            CameraImuResult(None, front, dict(corners_per_frame=120.0, mean_reprojection_px=0.65, rms_reprojection_px=0.80)),
            dict(gyro_norm_p95_rad_s=1.48, accel_norm_std_m_s2=0.263),
            params,
            joint_refined=True,
        )
        by_b_joint = {row['id']: row for row in b_rows_joint}
        self.assertEqual(by_b_joint['camera_imu.accel_excitation']['result'], 'INFO')

        # Severe cross-frame time offset jump (> 3 ms):
        # - against historical installed registry sibling -> WARN only (no single-side recalibration deadlock)
        # - against same-batch paired candidate (origin='batch') -> FAIL (blocks joint install)
        rear_jump = dict(rear_good, cam_time_offset_ns=-11_287_000)
        rows_hist, _ = acceptance.assess_cross_lens(
            'front', front, dict(lens='rear', version='v3', origin='registry', intrinsics_source='measured', parameters=rear_jump), params
        )
        by_hist = {row['id']: row for row in rows_hist}
        self.assertEqual(by_hist['cross_lens.time_offset_diff']['result'], 'WARN')
        self.assertTrue(acceptance.decision(rows_hist).installable)

        rows_pair, summary_pair = acceptance.assess_cross_lens(
            'front', front, dict(lens='rear', version='batch_candidate', origin='batch', intrinsics_source='measured', parameters=rear_jump), params
        )
        by_pair = {row['id']: row for row in rows_pair}
        self.assertEqual(by_pair['cross_lens.time_offset_diff']['result'], 'FAIL')
        self.assertEqual(acceptance.decision(rows_pair).value, 'rejected')
        self.assertEqual(summary_pair['sibling_origin'], 'batch')
        pair_text = '\n'.join(reports.cross_lens_lines(dict(cross_lens=summary_pair, checks=rows_pair)))
        self.assertIn('同批成对联合验收', pair_text)


"""Peripheral workflow regressions; no camera recordings or solver execution required."""


class AcceptanceTests(unittest.TestCase):
    def trajectory(self, ate=5.0, scale=1.0):
        return dict(status="ok", ate_se3_rmse_mm=ate,
                    scale_board_over_trajectory=scale, board_frames=150, board_extent_m=0.2)

    def test_trajectory_gate_boundaries(self):
        for ate, scale, expected in [
            (30, 1, "PASS"), (30.01, 1, "FAIL"),
            (5, 1.029, "PASS"), (5, 1.031, "PASS（有提醒，见报告）"),
            (5, 1.099, "PASS（有提醒，见报告）"), (5, 1.101, "FAIL"),
            (5, 0.899, "FAIL"),
        ]:
            with self.subTest(ate=ate, scale=scale):
                rows = []
                acceptance.trajectory_checks(rows, self.trajectory(ate, scale), "新标定下的", parameters=config.load('calibration').values.checks)
                self.assertEqual(acceptance.decision(rows).label, expected)

    def test_missing_trajectory_fails(self):
        rows = []
        acceptance.trajectory_checks(rows, {"status": "trajectory_failed", "reason": "failure"}, "test", parameters=config.load('calibration').values.checks)
        self.assertEqual(acceptance.decision(rows), Decision.INCOMPLETE)

    def test_insufficient_board_extent_blocks_acceptance(self):
        data = self.trajectory()
        data.update(board_frames=50, board_extent_m=0.1)
        rows = []
        acceptance.trajectory_checks(rows, data, "test", parameters=config.load('calibration').values.checks)
        self.assertEqual(acceptance.decision(rows), Decision.INCOMPLETE)

    def test_info_does_not_affect_verdict(self):
        rows = []
        acceptance.record_check(rows, "sample comparison", 100, None, "informational", code="sample")
        self.assertEqual(rows[0]["result"], "INFO")
        self.assertEqual(acceptance.decision(rows).label, "PASS")

    def test_gravity_failure_and_insufficient_evidence_remain_distinct(self):
        for status, directions, residual, expected in [
            ('REPORT_ONLY', 6, 0.1, 'PASS'),
            ('REPORT_ONLY', 2, 0.1, 'PASS（有提醒，见报告）'),
            ('REPORT_ONLY', 6, 0.4, 'PASS（有提醒，见报告）'),
            ('INSUFFICIENT_QUASI_STATIC_COVERAGE', 0, None, Decision.WARNINGS.label),
            (None, None, None, Decision.INCOMPLETE.label),
        ]:
            with self.subTest(status=status, directions=directions):
                result = GravityResult(status, 100, directions, residual)
                self.assertEqual(acceptance.decision(acceptance.assess_gravity(result, parameters=config.load('calibration').values.checks)).label, expected)


class FullWorkflowTests(unittest.TestCase):
    @contextmanager
    def simulation(self, root, *, fail_command=None, fail_recording=None, trajectory=None, mock_install=True):
        """Keep real orchestration, gates, bundle creation and reporting; fake expensive I/O."""
        folder = root / "front"
        folder.mkdir()
        args = Namespace(config=None, dry_run=False, folder=folder, a=folder / "A.insv", b=folder / "B.insv",
                         c=folder / "C.insv", d=folder / "D.insv", out=str(root / "out"),
                         force=False, cores=None, tag_size_mm=24.0,
                         install=False, workers=1)
        for stage in "ABCD":
            (folder / f"{stage}.insv").write_bytes(f"recording-{stage}".encode())
        commands = []

        def build(video, destination, **kwargs):
            destination.mkdir(parents=True, exist_ok=True)
            (destination/'mav0/imu0').mkdir(parents=True, exist_ok=True)
            (destination/'mav0/imu0/data.csv').write_text('0,0,0,0,0,0,9.81')
            if video.stem == fail_recording:
                raise RuntimeError("unreadable recording")

        def run_calibration_command(command, log, **kwargs):
            command = list(map(str, command))
            commands.append(command)
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a' if kwargs.get('append') else 'w') as stream:
                stream.write('$ ' + ' '.join(command) + '\n')
            if (log.name, kwargs.get('append', False)) == fail_command:
                return 1
            if "--result-path" in command:
                destination = Path(command[command.index("--result-path") + 1])
                (destination / "calibration.json").write_bytes(SAMPLE_CAMERA_JSON.read_bytes())
                (destination / "corners.cereal").touch()
            if any("umi.calibration.imu_physical_check" in part for part in command):
                destination = Path(command[command.index("--out") + 1])
                destination.mkdir(exist_ok=True)
                (destination / "imu_calib_physical_check.json").write_text(json.dumps({
                    "status": "REPORT_ONLY",
                    "provenance": {"calibration_sha256": artifact_identity.file_hash(Path(command[command.index("--calib")+1])), "euroc_roots": [command[command.index('--euroc')+1]],
                        "params": {key: (None if flag is None else cast(command[command.index(flag)+1])) for key, flag, cast in (
                            ('window_s','--window-s',float), ('gyro_max_dps','--gyro-max-dps',float),
                            ('acc_std_max','--acc-std-max',float), ('min_window_samples','--min-window-samples',int),
                            ('gravity','--gravity',float), ('max_gravity_residual',None,float),
                            ('distinct_dir_cos','--distinct-dir-cos',float), ('minimum_span_fraction','--min-window-span-fraction',float))}},
                    "pooled": {"n_windows_qualifying_total": 100,
                               "direction_coverage": {"n_distinct_gravity_directions": 6},
                               "residual_cal_abs_max": 0.1},
                }))
            return 0

        board = dict(reach_radius_percentile=0.8, coverage_percentile=99.0, coverage_reach_threshold=0.75, board_pose_fraction=1, board_distance_m=[0.3, 0.5],
                     frames_reaching_by_direction=dict(right=10, left=10, down=10, up=10))
        with ExitStack() as stack:
            for module, name, value in [
                (calibration_runtime, "check_environment", True), (registry, "read_insv_serial", "camera"),
                (calibration_recordings, "imu_stats", {"gyro_norm_p95_rad_s": 1.0}),
                (basalt, "last_reprojection", {"corners_per_frame": 50, "mean_reprojection_px": 0.5, "rms_reprojection_px": 0.6}),
                (board_pnp, "measure_board_coverage", board),
                (trajectory_validation, "trajectory_check", trajectory or sample_trajectory()),
                (board_detection, "detect_all", dict(n_frames=0, shape=None, dets={}, video_time_s=[])),
            ]:
                stack.enter_context(patch.object(module, name, return_value=value))
            stack.enter_context(patch.object(calibration_runtime, "run_calibration_command", side_effect=run_calibration_command))
            stack.enter_context(patch.object(calibration_recordings, "build", side_effect=build))
            install = stack.enter_context(patch("umi.calibration.devices.install", return_value=0)) if mock_install else None
            yield args, commands, install

    def read_result(self, args):
        return result_io.load_result(Path(args.out))

    def test_measured_a3_size_reaches_candidate_verify_and_recheck(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, _):
            args.tag_size_mm = 35.7
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            calls = trajectory_validation.trajectory_check.call_args_list
            self.assertEqual([call.kwargs['tag'] for call in calls], ['candidate'])
            for call in calls:
                self.assertAlmostEqual(call.kwargs['grid']['tagSize'], .0357)
                self.assertAlmostEqual(call.kwargs['trajectory_configuration'].values.orb.initial_tag.size_m, .0357)
            doc = self.read_result(args)
            self.assertAlmostEqual(doc['computation']['trajectory_validation']['values']['orb']['initial_tag']['size_m'], .0357)
            commands.clear()
            self.assertEqual(calibration_workflow.recheck(Path(args.out), None), 0)
            self.assertEqual(commands, [])
            trajectory_validation.trajectory_check.reset_mock()
            calibration = dict(tcal.describe(Path(args.out), 'registry'), serial='camera')
            with patch.object(registry, 'resolve_insv', return_value=calibration):
                self.assertEqual(calibration_workflow.verify(VerificationRequest(
                    args.c, Path(tmp) / 'verification', args.tag_size_mm)), 0)
            self.assertAlmostEqual(trajectory_validation.trajectory_check.call_args.kwargs[
                'trajectory_configuration'].values.orb.initial_tag.size_m, .0357)
            self.assertEqual(calibration_workflow.recheck(Path(tmp) / 'verification', None), 0)

    def test_completed_run_is_reused_without_rewriting_its_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            output = Path(args.out)
            files = [output / 'run/record.json', output / 'calibration.json', output / 'report.txt']
            original = [path.read_bytes() for path in files]
            commands.clear()
            args.workers = 2
            with patch.object(calibration_recordings, 'build', side_effect=AssertionError('must not decode again')):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertEqual(commands, [])
            self.assertEqual([path.read_bytes() for path in files], original)

    def test_cli_single_directory_reuses_and_resets_in_place_on_recompute_or_changed_input(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, _):
            base = Path(args.out)
            command = ['run', str(args.folder), '--out', str(base)]
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(calib_cli.main([*command, '--dry-run']), 0)
            self.assertEqual(json.loads(output.getvalue())['action'], 'new')
            self.assertFalse(base.exists())
            self.assertFalse((base.parent / f'.{base.name}.calibration-series.lock').exists())
            self.assertEqual(calib_cli.main(command), 0)
            record = base / 'run/record.json'
            original = record.read_bytes()
            self.assertTrue((base / 'run' / '.lock').is_file())
            self.assertFalse((base.parent / f'.{base.name}.calibration-series.lock').exists())
            commands.clear()
            self.assertEqual(calib_cli.main(command), 0)
            self.assertEqual(commands, [])
            self.assertEqual(record.read_bytes(), original)
            self.assertEqual(calib_cli.main([*command, '--recompute']), 0)
            self.assertTrue(commands)
            self.assertFalse(base.with_name('out_v002').exists())
            commands.clear()
            args.c.write_bytes(b'new recording')
            self.assertEqual(calib_cli.main(command), 0)
            self.assertTrue(commands)
            self.assertFalse(base.with_name('out_v002').exists())
            self.assertTrue(record.is_file())

    def test_cli_repeats_incomplete_run_without_resume_flag(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, _):
            command = ['run', str(args.folder), '--out', args.out]
            trajectory_validation.trajectory_check.side_effect = [
                dict(status='trajectory_failed', reason='lost tracking'), sample_trajectory()]
            self.assertEqual(calib_cli.main(command), 1)
            commands.clear()
            self.assertEqual(calib_cli.main(command), 0)
            self.assertEqual(commands, [])
            self.assertEqual(self.read_result(args)['execution']['timings'][Step.TRAJECTORY]['status'], 'computed')

    def test_resume_c_failure_reuses_ab_and_board_detections(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, _):
            trajectory_validation.trajectory_check.side_effect = [dict(status='trajectory_failed', reason='lost tracking'), sample_trajectory()]
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            self.assertTrue((Path(args.out) / 'run/work/C_board.npz').is_file())
            self.assertEqual(board_detection.detect_all.call_count, 2)
            commands.clear()
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertEqual(commands, [])
            self.assertEqual(board_detection.detect_all.call_count, 2)
            self.assertEqual(self.read_result(args)['execution']['timings'][Step.TRAJECTORY]['status'], 'computed')

    def test_c_sampling_change_recomputes_in_place_with_current_sampling(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            override = Path(tmp) / 'sampling.yaml'
            override.write_text('board:\n  validation_step_frames: 2\n')
            args.config = override
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            updated = result_io.load_result(Path(args.out))
            self.assertEqual(updated['computation']['configuration']['values']['board']['validation_step_frames'], 2)
            self.assertFalse((Path(tmp) / 'out_v002').exists())

    def test_imu_parameter_change_recomputes_in_place_with_new_solver_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            override = Path(tmp) / 'imu.yaml'
            override.write_text('imu:\n  gyro_noise: 0.0004\n')
            args.config = override
            commands.clear()
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            command = next(command for command in commands if '--gyro-noise-std' in command)
            self.assertEqual(float(command[command.index('--gyro-noise-std') + 1]), .0004)
            self.assertFalse((Path(tmp) / 'out_v002').exists())

    def test_c_detection_overlaps_a_and_is_shared_with_sample_comparison(self):
        started, solving = threading.Event(), threading.Event()
        detect, solve = calibration_workflow._detect_board, basalt.estimate_intrinsics
        def detect_board(dataset, execution, board, role, identity, **options):
            if role == 'C':
                started.set()
                self.assertTrue(solving.wait(5), 'A solver did not overlap C detection')
                self.assertEqual(execution.workers, 2)
            return detect(dataset, execution, board, role, identity, **options)
        def solve_a(*args):
            self.assertTrue(started.wait(5), 'C detection was not started before A')
            solving.set()
            return solve(*args)
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            args.workers = 4
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(8))), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=detect_board), \
                    patch.object(basalt, 'estimate_intrinsics', side_effect=solve_a):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertEqual([call.args[0].name for call in board_detection.detect_all.call_args_list].count('C'), 1)
            self.assertFalse((Path(args.out) / 'run/work').exists())
            self.assertTrue(self.read_result(args)['execution']['details']['C.detect']['background'])

    def test_solver_failure_cancels_and_joins_c_detection(self):
        started, stopped = threading.Event(), threading.Event()
        detect = calibration_workflow._detect_board
        def detect_board(dataset, execution, board, role, identity, **options):
            if role != 'C':
                return detect(dataset, execution, board, role, identity, **options)
            started.set()
            if options['cancelled'].wait(5):
                stopped.set()
            return {}, {}
        def solve_a(*args):
            self.assertTrue(started.wait(5))
            raise RuntimeError('solver failed')
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            args.workers = 4
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(8))), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=detect_board), \
                    patch.object(basalt, 'estimate_intrinsics', side_effect=solve_a):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            self.assertTrue(stopped.is_set(), 'workflow returned before background detection stopped')
            self.assertEqual(self.read_result(args)['execution']['error']['step'], Step.INTRINSICS)
            self.assertFalse((Path(args.out) / 'run/work/C_board.npz').exists())

    def test_a_detection_and_b_bag_overlap_a_without_duplicate_conversion(self):
        started, solving, detected, converted = (threading.Event() for _ in range(4))
        detect, solve, prepare = calibration_workflow._detect_board, basalt.estimate_intrinsics, basalt.prepare_bag
        def detect_board(dataset, execution, board, role, identity, **options):
            if role == 'A':
                started.set()
                self.assertTrue(solving.wait(5))
                self.assertEqual(execution.workers, 4)
            result = detect(dataset, execution, board, role, identity, **options)
            if role == 'A':
                detected.set()
            return result
        def prepare_bag(*args, **kwargs):
            if kwargs['name'] == 'camera_imu':
                self.assertTrue(detected.is_set(), 'B conversion must follow A detection in one lane')
            result = prepare(*args, **kwargs)
            if kwargs['name'] == 'camera_imu':
                converted.set()
            return result
        def solve_a(*args):
            self.assertTrue(started.wait(5))
            solving.set()
            self.assertTrue(converted.wait(5), 'B bag should be prepared before A finishes')
            return solve(*args)
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, _):
            args.workers = 8
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(16))), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=detect_board), \
                    patch.object(basalt, 'prepare_bag', side_effect=prepare_bag), \
                    patch.object(basalt, 'estimate_intrinsics', side_effect=solve_a):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            conversions = [Path(command[command.index('--out')+1]).name for command in commands if '--euroc' in command and '--out' in command]
            self.assertEqual(conversions.count('camera_intrinsics.bag'), 1)
            self.assertEqual(conversions.count('camera_imu.bag'), 1)
            details = self.read_result(args)['execution']['details']
            self.assertTrue(details['A.detect']['background'])
            self.assertTrue(details['camera_imu.bag']['background'])
            self.assertIn('camera_imu.bag_wait', details)
            with patch.object(basalt, 'prepare_bag', side_effect=AssertionError('completed run must not convert')), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=AssertionError('completed run must not detect')):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)

    def test_a_failure_cancels_detector_and_drops_queued_b_conversion(self):
        started, stopped = threading.Event(), threading.Event()
        detect = calibration_workflow._detect_board
        def detect_board(dataset, execution, board, role, identity, **options):
            if role != 'A':
                return detect(dataset, execution, board, role, identity, **options)
            started.set()
            self.assertTrue(options['cancelled'].wait(5))
            stopped.set()
            raise RuntimeError('cancelled detector')
        def solve_a(*args):
            self.assertTrue(started.wait(5))
            raise RuntimeError('A solver failed')
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, _):
            args.workers = 8
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(16))), \
                    patch.object(calibration_workflow, '_detect_board', side_effect=detect_board), \
                    patch.object(basalt, 'estimate_intrinsics', side_effect=solve_a):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            self.assertTrue(stopped.is_set())
            self.assertEqual(commands, [])
            self.assertEqual(self.read_result(args)['execution']['error']['step'], Step.INTRINSICS)

    def test_background_b_conversion_failure_preserves_a_and_stops_b_solver(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp),
                fail_command=('camera_imu.log', False)) as (args, commands, _):
            args.workers = 8
            with patch.object(calibration_workflow.os, 'sched_getaffinity', return_value=set(range(16))):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            doc = self.read_result(args)
            self.assertIn(Step.INTRINSICS, doc['measurements'])
            self.assertEqual(doc['execution']['error']['step'], Step.CAMERA_IMU)
            self.assertFalse(any('basalt_calibrate_imu' in ' '.join(command) for command in commands))

    def test_changed_checks_apply_on_rerun(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertEqual(self.read_result(args)['evaluation']['decision'], Decision.ACCEPTED)
            override = Path(tmp) / 'strict.yaml'
            override.write_text('checks:\n  ate_fail_mm: 3.0\n  ate_warn_mm: 1.0\n')
            args.config = override
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            self.assertEqual(self.read_result(args)['evaluation']['decision'], Decision.REJECTED)

    def test_corrupted_solver_artifact_triggers_clean_recompute(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            (Path(args.out) / 'calibration.json').write_text('corrupt')
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            tcal.describe(Path(args.out), 'registry')

    def test_locked_output_rejects_concurrent_run(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            before = (Path(args.out) / 'report.txt').read_bytes()
            args.force = True
            with locked(Path(args.out) / 'run', name='.lock'):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 2)
            self.assertEqual((Path(args.out) / 'report.txt').read_bytes(), before)

    def test_untracked_directory_is_reset_cleanly_in_place(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            output = Path(args.out)
            (output / 'run').mkdir(parents=True)
            (output / 'report.txt').write_text('historical result')
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            self.assertNotEqual((output / 'report.txt').read_text(), 'historical result')
            self.assertTrue((output / 'report.txt').is_file())

    def test_resume_verify_skips_decode_detection_and_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            args.video = args.c
            selected = dict(device_record(), serial='camera')
            with patch.object(registry, 'resolve_insv', return_value=selected):
                self.assertEqual(calibration_workflow.verify(inputs.parse_verify_args(args)), 0)
                with patch.object(calibration_recordings, 'build', side_effect=AssertionError('must reuse')):
                    self.assertEqual(calibration_workflow.verify(inputs.parse_verify_args(args)), 0)
            self.assertEqual(trajectory_validation.trajectory_check.call_count, 1)

    def test_cli_verify_reuses_existing_result(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            output = args.c.parent / f'{args.c.stem}_calibration_verification'
            command = ['verify', str(args.c)]
            selected = dict(device_record(), serial='camera')
            with patch.object(registry, 'resolve_insv', return_value=selected):
                self.assertEqual(calib_cli.main(command), 0)
                record = output / 'run/record.json'
                original = record.read_bytes()
                with patch.object(calibration_recordings, 'build', side_effect=AssertionError('must reuse')):
                    self.assertEqual(calib_cli.main(command), 0)
                self.assertEqual(trajectory_validation.trajectory_check.call_count, 1)
                self.assertEqual(record.read_bytes(), original)

    def test_run_writes_installable_bundle_with_mocked_solver(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, install):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            out = Path(args.out)
            report = self.read_result(args)
            self.assertEqual(report['evaluation']['decision'], Decision.ACCEPTED)
            self.assertEqual(report['subject']['serial'], "camera")
            trajectory_validation.trajectory_check.assert_called_once()
            self.assertEqual(trajectory_validation.trajectory_check.call_args.kwargs['tag'], 'candidate')
            self.assertNotIn('sample_trajectory', report['measurements'])
            self.assertEqual({call.args[0].name for call in board_detection.detect_all.call_args_list}, {'A', 'C'})
            self.assertNotIn('coverage', result_io.measurement(report, Step.CAMERA_IMU))
            self.assertNotIn('camera_imu.observations', {row['id'] for row in report['evaluation']['checks']})
            self.assertNotIn('样例轨迹对照', (out / 'report.txt').read_text())
            tcal.describe(out, "registry")
            self.assertEqual(len(commands), 5)  # A bag, A solve, B bag, B solve, D check
            for command in (commands[0], commands[2]):
                self.assertEqual(command[1:3], ['-m', 'umi.calibration.euroc_to_bag'])
            self.assertEqual(commands[4][1:3], ['-m', 'umi.calibration.imu_physical_check'])
            self.assertIn("--fixed-scale-opt-offset", commands[3])
            self.assertFalse((out / "run" / "work").exists())
            self.assertEqual({p.name for p in out.iterdir()}, {"report.txt", "calibration.json", "manifest.json", "run"})
            self.assertFalse((out / "run" / "work" / "camera_imu").exists())
            self.assertTrue((out / "calibration.json").is_file())
            self.assertEqual(list(out.rglob("*.cereal")), [])
            self.assertEqual({str(path.relative_to(out)) for path in out.rglob('*') if path.is_file()}, {
                'report.txt', 'calibration.json', 'manifest.json', 'run/.lock', 'run/record.json',
                'run/logs/camera_intrinsics.log', 'run/logs/camera_imu.log',
                'run/logs/gravity_check.log', 'run/logs/factory_error.log'})  # Fake INSV has no factory metadata.
            document = json.loads((out / 'run/record.json').read_text())
            self.assertEqual(document['execution']['status'], 'complete')
            self.assertEqual(document['schema_version'], 3)
            self.assertNotIn('report', document)
            self.assertNotIn('parameters', document['measurements'][Step.CAMERA_IMU]['data'])
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertEqual(manifest['camera_serial'], 'camera')
            self.assertEqual(manifest['lens'], 'front')
            self.assertNotIn('T_imu_cam', manifest)
            self.assertNotIn('cam_time_offset_ns', manifest)
            self.assertEqual(manifest['files']['calibration.json'], artifact_identity.file_hash(out / 'calibration.json'))
            before = {str(path.relative_to(out)): path.read_bytes() for path in out.rglob('*') if path.is_file()}
            self.assertEqual(result_io.measurement(result_io.load_result(out), Step.TRAJECTORY), result_io.measurement(report, Step.TRAJECTORY))
            self.assertEqual({str(path.relative_to(out)): path.read_bytes() for path in out.rglob('*') if path.is_file()}, before)
            self.assertFalse((out / 'run/work').exists())
            install.assert_not_called()

    def test_interruption_marks_run_incomplete_until_resumed(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            cfg = Path(tmp) / 'new_imu.yaml'
            cfg.write_text('imu:\n  gyro_noise: 0.0003\n')
            args.config = cfg
            with patch.object(basalt, 'estimate_camera_imu', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    calibration_workflow.run(inputs.parse_run_args(args))
            with self.assertRaisesRegex(ValueError, '尚未完成'):
                result_io.load_result(Path(args.out), complete=True)

    def test_solver_failure_preserves_completed_evidence_and_stops(self):
        for failed_log, stage, command_count in [
            (('camera_intrinsics.log', False), Step.INTRINSICS, 1), (('camera_intrinsics.log', True), Step.INTRINSICS, 2),
            (('camera_imu.log', False), Step.CAMERA_IMU, 3), (('camera_imu.log', True), Step.CAMERA_IMU, 4),
        ]:
            with self.subTest(failed_log=failed_log), tempfile.TemporaryDirectory() as tmp:
                with calibration_simulation(Path(tmp), fail_command=failed_log) as (args, commands, install):
                    self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
                    report = self.read_result(args)
                    self.assertEqual(report['evaluation']['decision'], Decision.INCOMPLETE)
                    self.assertEqual(report['execution']['error']['step'], stage)
                    self.assertEqual({role for role, step in ROLE_STEPS.items() if step in report['measurements']}, set("ABCD"))
                    self.assertEqual(Step.INTRINSICS in report['measurements'], stage == Step.CAMERA_IMU)
                    self.assertNotIn(Step.TRAJECTORY, report['measurements'])
                    self.assertEqual(len(commands), command_count)
                    self.assertTrue((Path(args.out) / "run" / "work").exists())
                    self.assertTrue((Path(args.out) / "run" / "logs" / "stage_error.log").is_file())
                    install.assert_not_called()

    def test_extraction_failure_preserves_earlier_imu_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            with calibration_simulation(Path(tmp), fail_recording="B") as (args, commands, install):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
                report = self.read_result(args)
                self.assertEqual(report['execution']['error']['step'], Step.PREPARE_CAMERA_IMU)
                self.assertEqual({role for role, step in ROLE_STEPS.items() if step in report['measurements']}, {"A"})
                self.assertEqual(commands, [])
                self.assertTrue((Path(args.out) / "run" / "work").exists())
                install.assert_not_called()

    def test_failed_stage_retains_work_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            with calibration_simulation(Path(tmp), fail_command=('camera_imu.log', True)) as (args, _, _):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
                self.assertTrue((Path(args.out) / "run" / "work" / "ds" / "B").is_dir())

    def test_unexpected_c_detection_error_writes_failure_report(self):
        def detect(dataset, *args, **kwargs):
            if dataset.name == 'C':
                raise OSError('cannot read board image')
            return dict(n_frames=0, shape=None, dets={}, video_time_s=[])

        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, install):
            with patch.object(board_detection, 'detect_all', side_effect=detect):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            report = self.read_result(args)
            self.assertEqual(report['execution']['error']['step'], Step.TRAJECTORY)
            self.assertIn(Step.CAMERA_IMU, report['measurements'])
            self.assertIn(Step.GRAVITY, report['measurements'])
            self.assertTrue((Path(args.out) / 'manifest.json').is_file())
            self.assertIn('cannot read board image', report['execution']['error']['reason'])
            self.assertTrue((Path(args.out) / 'run' / 'work').exists())
            install.assert_not_called()

    def test_bad_identity_does_not_clear_existing_output_even_with_force(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, commands, install):
            output = Path(args.out)
            output.mkdir()
            saved = output / "previous-result.txt"
            saved.write_text("keep me")
            args.force = True
            with patch.object(registry, "read_insv_serial", side_effect=["camera", "other", "camera", "camera"]):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 2)
            self.assertEqual(saved.read_text(), "keep me")
            self.assertEqual(commands, [])
            install.assert_not_called()

    def test_install_requires_explicit_option_and_passing_verdict(self):
        for ate, expected in [(5.0, 0), (31.0, 1)]:
            with self.subTest(ate=ate), tempfile.TemporaryDirectory() as tmp:
                with calibration_simulation(Path(tmp), trajectory=sample_trajectory(ate=ate)) as (args, _, install):
                    args.install = True
                    self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), expected)
                    if expected == 0:
                        install.assert_called_once_with(Path(args.out), camera_serial="camera")
                    else:
                        install.assert_not_called()

    def test_verify_uses_the_same_measurements_and_report_layout(self):
        for ate, expected in [(5, Decision.ACCEPTED), (15, Decision.WARNINGS), (31, Decision.REJECTED)]:
            with self.subTest(ate=ate), tempfile.TemporaryDirectory() as tmp:
                with calibration_simulation(Path(tmp), trajectory=sample_trajectory(ate=ate)) as (args, commands, install):
                    args.video = args.c
                    args.video.touch()
                    selected = dict(device_record(), serial='camera')
                    with patch.object(registry, 'read_insv_serial', return_value='camera'), patch.object(registry, 'resolve_insv', return_value=selected):
                        self.assertEqual(calibration_workflow.verify(inputs.parse_verify_args(args)), int(expected == Decision.REJECTED))
                    report = self.read_result(args)
                    self.assertEqual(report['evaluation']['decision'], expected)
                    self.assertEqual(result_io.measurement(report, Step.TRAJECTORY)['ate_se3_rmse_mm'], ate)
                    self.assertIn('位置误差 RMSE', (Path(args.out) / 'report.txt').read_text())
                    self.assertEqual({p.name for p in Path(args.out).iterdir()}, {'report.txt', 'run'})
                    self.assertEqual((Path(args.out) / 'run' / 'work').exists(), expected == Decision.REJECTED)
                    self.assertEqual(commands, [])
                    install.assert_not_called()

    def test_verify_failures_identify_the_actual_stage(self):
        cases = [
            (calibration_recordings, 'build', Step.PREPARE_VALIDATION),
            (board_detection, 'detect_all', Step.TRAJECTORY),
            (trajectory_validation, 'trajectory_check', Step.TRAJECTORY),
        ]
        for module, operation, stage in cases:
            for error_type in (RuntimeError, OSError):
                with self.subTest(stage=stage, error=error_type), tempfile.TemporaryDirectory() as tmp:
                    with calibration_simulation(Path(tmp)) as (args, _, install):
                        args.video = args.c
                        args.video.touch()
                        selected = dict(device_record(), serial='camera')

                        def fail(*values, **options):
                            if operation == 'build':
                                values[1].mkdir(parents=True)
                            raise error_type('test failure')

                        with patch.object(registry, 'resolve_insv', return_value=selected), patch.object(module, operation, side_effect=fail):
                            self.assertEqual(calibration_workflow.verify(inputs.parse_verify_args(args)), 1)
                        report = self.read_result(args)
                        self.assertEqual(report['evaluation']['decision'], Decision.INCOMPLETE)
                        self.assertEqual(report['execution']['error']['step'], stage)
                        self.assertEqual(report['execution']['error']['reason'], 'test failure')
                        self.assertTrue(any(row['result'] == 'UNAVAILABLE' for row in report['evaluation']['checks']))
                        text = (Path(args.out) / 'report.txt').read_text()
                        self.assertIn(f'失败阶段：{stage.label}', text)
                        self.assertNotIn('录像读不了', text)
                        log = (Path(args.out) / 'run/logs/stage_error.log').read_text()
                        self.assertIn(error_type.__name__, log)
                        self.assertIn('test failure', log)
                        self.assertTrue((Path(args.out) / 'run/work').exists())
                        install.assert_not_called()

    def test_acceptance_error_preserves_measurements_and_failure_report(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            with patch.object(acceptance, 'assess_intrinsics', side_effect=ValueError('invalid acceptance metric')):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 1)
            report = self.read_result(args)
            self.assertEqual(report['execution']['error']['step'], 'evaluation')
            self.assertEqual(report['execution']['error']['reason'], 'invalid acceptance metric')
            self.assertIn(Step.INTRINSICS, report['measurements'])
            self.assertTrue(set(ROLE_STEPS.values()) <= report['measurements'].keys())
            self.assertTrue((Path(args.out) / 'run/logs/stage_error.log').is_file())

    def test_both_workflows_publish_reports_before_cleanup(self):
        for command in ('run', 'verify'):
            for fail in (False, True):
                with self.subTest(command=command, fail=fail), tempfile.TemporaryDirectory() as tmp:
                    with calibration_simulation(Path(tmp)) as (args, _, _), ExitStack() as stack:
                        if command == 'verify':
                            args.video = args.c
                            args.video.touch()
                            selected = dict(device_record(), serial='camera')
                            stack.enter_context(patch.object(registry, 'resolve_insv', return_value=selected))
                        if fail:
                            stack.enter_context(patch.object(board_detection, 'detect_all', side_effect=RuntimeError('board failure')))
                        original_rmtree = calibration_workflow.shutil.rmtree
                        cleanups = []

                        def cleanup(directory, *values, **options):
                            if Path(directory) == Path(args.out) / 'run/work':
                                published = self.read_result(args)
                                self.assertEqual(published['evaluation']['decision'], Decision.INCOMPLETE if fail else Decision.ACCEPTED)
                                self.assertTrue((Path(args.out) / 'report.txt').is_file())
                                cleanups.append(directory)
                            return original_rmtree(directory, *values, **options)

                        stack.enter_context(patch.object(calibration_workflow.shutil, 'rmtree', side_effect=cleanup))
                        request = inputs.parse_run_args(args) if command == 'run' else inputs.parse_verify_args(args)
                        result = calibration_workflow.run(request) if command == 'run' else calibration_workflow.verify(request)
                        self.assertEqual(result, int(fail))
                        self.assertEqual(len(cleanups), int(not fail))

    def test_interrupted_workflows_keep_checkpoints_and_work(self):
        for command in ('run', 'verify'):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as tmp:
                with calibration_simulation(Path(tmp)) as (args, _, _), ExitStack() as stack:
                    if command == 'verify':
                        args.video = args.c
                        args.video.touch()
                        selected = dict(device_record(), serial='camera')
                        stack.enter_context(patch.object(registry, 'resolve_insv', return_value=selected))
                    stack.enter_context(patch.object(board_detection, 'detect_all', side_effect=KeyboardInterrupt))
                    request = inputs.parse_run_args(args) if command == 'run' else inputs.parse_verify_args(args)
                    with self.assertRaises(KeyboardInterrupt):
                        if command == 'run':
                            calibration_workflow.run(request)
                        else:
                            calibration_workflow.verify(request)
                    self.assertTrue((Path(args.out) / 'run/work').exists())
                    checkpoint = json.loads((Path(args.out) / 'run/record.json').read_text())
                    self.assertTrue(any(item['status'] == 'failed' for item in checkpoint['execution']['timings'].values()))


class ReportAndCliTests(unittest.TestCase):
    def test_run_arguments_still_dispatch(self):
        with patch.object(calibration_workflow, "run", return_value=0) as run:
            rc = calib_cli.main(["run", "front", "--tag-size-mm", "36", "--install"])
            self.assertEqual(rc, 0)
            request = run.call_args.args[0]
            self.assertEqual(request.folder, Path('front'))
            self.assertEqual(request.lens, 'front')
            self.assertIsNone(request.recordings)
            self.assertEqual(request.tag_size_mm, 36)
            self.assertTrue(request.install)

    def test_removed_options_are_rejected_even_for_dry_run(self):
        for removed in ('--resume', '--force', '--workers', '--cores', '--show-config', '--keep-work'):
            with self.subTest(removed=removed), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                calib_cli.main(['run', 'front', '--dry-run', removed])
            self.assertEqual(error.exception.code, 2)

    def test_verify_arguments_dispatch_to_workflow(self):
        with patch.object(calibration_workflow, 'verify', return_value=1) as verify:
            result = calib_cli.main(['verify', 'C.insv', '--tag-size-mm', '36'])
        self.assertEqual(result, 1)
        request = verify.call_args.args[0]
        self.assertEqual(request.video, Path('C.insv'))
        self.assertIsNone(request.output)
        self.assertEqual(request.tag_size_mm, 36)

    def test_invalid_recording_arguments_never_start_workflow(self):
        for folder in ('folder', 'Front', 'rear_ABCD', 'front/A', 'front/rear/A'):
            with self.subTest(folder=folder), patch.object(calibration_workflow, 'run') as run:
                self.assertEqual(calib_cli.main(['run', folder]), 2)
                run.assert_not_called()


"""Factory optical diagnostics: geometry, held-out evidence and workflow isolation."""


class AutomaticWorkflowTests(unittest.TestCase):
    def test_factory_failure_after_metadata_keeps_raw_parameters(self):
        native = dict(consistent=True, recordings={'C': optical.parse_offset(offset())})
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            with patch.object(factory, 'sources', return_value=native), \
                 patch.object(factory, 'compare', side_effect=ValueError('video decode failed')):
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            doc = result_io.load_result(Path(args.out))
            self.assertEqual(result_io.measurement(doc, Step.FACTORY)['native'], native)
            self.assertIn('video decode failed', (Path(args.out)/'report.txt').read_text())

    def test_default_run_records_nonfatal_factory_failure_and_preserves_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            with patch.object(factory, 'sources', side_effect=ValueError('missing offset_v3')) as read:
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
            read.assert_called_once()
            doc = result_io.load_result(Path(args.out))
            self.assertEqual(doc['execution']['status'], 'complete')
            self.assertEqual(result_io.measurement(doc, Step.FACTORY)['status'], 'comparison_failed')
            self.assertIn('missing offset_v3', (Path(args.out)/'report.txt').read_text())
            self.assertTrue((Path(args.out)/'run/logs/factory_error.log').is_file())

    def test_factory_success_is_automatic_and_reused_after_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            root = Path(args.out)
            def compare(*arguments, **options):
                self.assertEqual(options['lens'], 'front')
                self.assertEqual(options['intrinsics_source'], 'measured')
                path = arguments[6]/'factory/comparison.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{}')
                return dict(status='ok', method_version=factory.METHOD_VERSION,
                    mapping_status='fixed', native=dict(consistent=True), views={},
                    artifacts={'factory/comparison.json': artifact_identity.file_hash(path)})
            with patch.object(factory, 'sources', return_value={}), patch.object(factory, 'compare', side_effect=compare) as call:
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
                self.assertFalse((root/'run/work').exists())
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
                self.assertEqual(call.call_count, 1)
                (root/'factory/comparison.json').write_text('changed')
                self.assertEqual(calibration_workflow.run(inputs.parse_run_args(args)), 0)
                self.assertEqual(call.call_count, 2)
                self.assertEqual((root/'factory/comparison.json').read_text(), '{}')


class FactoryWorkflowTests(unittest.TestCase):
    def test_both_lenses_skip_A_solver_validate_A_and_recompute_B(self):
        for lens in ('front','rear'):
            with self.subTest(lens=lens),tempfile.TemporaryDirectory() as d,calibration_simulation(Path(d)) as (args,commands,_):
                from umi.calibration.pipeline.inputs import parse_run_args
                request=parse_run_args(args)
                from dataclasses import replace
                request=replace(request,lens=lens,intrinsics_source='factory')
                def solve_b(dataset,grid,initial,imu,execution,**kw):
                    raw=json.loads(initial.calibration_json.read_text());raw['value0']['cam_time_offset_ns']=1000000
                    write_json(execution.paths.calibration,raw)
                    from umi.calibration.models import CameraImuResult
                    return CameraImuResult(execution.paths.calibration,calibration_assets.read_basalt(execution.paths.calibration),
                        dict(corners_per_frame=100,mean_reprojection_px=.3,rms_reprojection_px=.4))
                found=dict(n_frames=10,video_time_s=np.arange(10,dtype=float),dets={i:{} for i in range(10)})
                validation=dict(common_frames=10,heldout_pixels=dict(count=100,rms=.4),sufficient=True)
                with patch.object(diagnostic,'sources',return_value=dict(recordings={r:native_mei() for r in 'ABCD'},consistent=True)), \
                     patch('umi.perception.orb.install.require_forward_kb4',return_value={}), \
                     patch.object(calibration_workflow,'_detect_board',return_value=(found,dict(elapsed_s=0))), \
                     patch.object(solver,'validate_images',return_value=validation), \
                     patch.object(calibration_workflow,'_compare_factory',return_value={}), \
                     patch.object(basalt,'estimate_camera_imu',side_effect=solve_b) as b, \
                     patch.object(basalt,'estimate_intrinsics') as measured_a:
                    code=calibration_workflow.run(request,trajectory_generator=(lambda *a,**kw:None) if lens=='rear' else None)
                self.assertIn(code,(0,1))
                doc=result_io.load_result(Path(args.out),complete=True)
                self.assertEqual(doc['subject']['intrinsics_source'],'factory')
                self.assertEqual(doc['measurements'][Step.INTRINSICS]['data']['factory']['lens_index'],1 if lens=='front' else 0)
                self.assertIn(Step.GRAVITY,doc['measurements']);self.assertIn(Step.TRAJECTORY,doc['measurements'])
                measured_a.assert_not_called();b.assert_called_once()
                self.assertTrue((Path(args.out)/'factory/intrinsics.json').is_file())
                self.assertEqual(calibration_assets.describe(Path(args.out),'user')['intrinsics_source'],'factory')
                self.assertIn('A 独立验证',(Path(args.out)/'report.txt').read_text())


class ReviewHardeningTests(unittest.TestCase):
    """Regressions for review items 01, 06, and 09."""

    def test_output_target_protection_prevents_overwriting_media_symlinks_and_unrecognized_dirs(self):
        from argparse import Namespace
        import os

        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            root = Path(tmp)
            a_bytes_before = args.a.read_bytes()

            # 1. Input folder itself and parent session dir must be refused without touching raw videos.
            for bad_target in (args.folder, root):
                req = inputs.parse_run_args(Namespace(**{**vars(args), 'out': str(bad_target)}))
                self.assertEqual(calibration_workflow.run(req), 2)
                self.assertTrue(args.a.exists())
                self.assertEqual(args.a.read_bytes(), a_bytes_before)

            # 2. Symlink pointing to a directory must be rejected before .resolve() inside output_directory.
            real_target = root / 'real_out'
            real_target.mkdir()
            (real_target / 'keep.txt').write_text('do-not-delete')
            sym_target = root / 'link_out'
            os.symlink(real_target, sym_target)
            req_sym = inputs.parse_run_args(Namespace(**{**vars(args), 'out': str(sym_target)}))
            with self.assertRaisesRegex(ValueError, '软链接'):
                _ = req_sym.output_directory
            self.assertEqual(calibration_workflow.run(req_sym), 2)
            self.assertEqual((real_target / 'keep.txt').read_text(), 'do-not-delete')

            # 3. Non-empty unrecognized directory (no project marker / alien file) must not be wiped.
            alien_dir = root / 'alien_dir'
            alien_dir.mkdir()
            (alien_dir / 'personal_notes.txt').write_text('keep me')
            req_alien = inputs.parse_run_args(Namespace(**{**vars(args), 'out': str(alien_dir)}))
            self.assertEqual(calibration_workflow.run(req_alien), 2)
            self.assertEqual((alien_dir / 'personal_notes.txt').read_text(), 'keep me')

            # 4. verify() also refuses symlink / parent / video-containing targets.
            verify_sym = root / 'verify_link'
            os.symlink(real_target, verify_sym)
            v_req = inputs.parse_verify_args(Namespace(
                config=None, dry_run=False, video=args.c, out=str(verify_sym),
                force=False, cores=None, tag_size_mm=24.0, workers=1, use_gripper_mask=False,
            ))
            self.assertEqual(calibration_workflow.verify(v_req), 2)
            self.assertEqual((real_target / 'keep.txt').read_text(), 'do-not-delete')

            # 5. Normal dedicated subdirectory still succeeds cleanly.
            sub_out = args.folder / 'custom_sub_result'
            req_ok = inputs.parse_run_args(Namespace(**{**vars(args), 'out': str(sub_out)}))
            self.assertEqual(calibration_workflow.run(req_ok), 0)
            self.assertTrue((sub_out / 'calibration.json').is_file())

    def test_single_lens_run_rejects_duplicate_b_c_renamed_and_hardlinked_recordings_before_open_run(self):
        from argparse import Namespace
        import os

        with tempfile.TemporaryDirectory() as tmp, calibration_simulation(Path(tmp)) as (args, _, _):
            out = Path(args.out)
            (out / 'run').mkdir(parents=True)
            (out / 'report.txt').write_text('keep-previous-report')

            # Renamed byte-identical copy of B placed as C
            args.c.write_bytes(args.b.read_bytes())
            for dry_run in (True, False):
                req = inputs.parse_run_args(Namespace(**{**vars(args), 'dry_run': dry_run}))
                self.assertEqual(calibration_workflow.run(req), 2)
                self.assertEqual((out / 'report.txt').read_text(), 'keep-previous-report')

            # Hardlink from B to C (bypassing precheck)
            args.c.unlink()
            os.link(args.b, args.c)
            req_hl = inputs.parse_run_args(args)
            self.assertEqual(calibration_workflow.run(req_hl), 2)
            self.assertEqual((out / 'report.txt').read_text(), 'keep-previous-report')

    def test_compare_exposes_coverage_and_unmatched_gap_and_gates_sparse_30_of_300_acceptance(self):
        from umi.calibration.validation import trajectory_metrics
        from umi.config import loader as config

        ref_t = np.linspace(0.0, 9.9, 300)
        ref_p = np.column_stack([
            0.3 * np.sin(0.7 * ref_t),
            0.25 * np.cos(0.5 * ref_t),
            0.2 * ref_t / 10.0,
        ])
        ref = dict(video_time_s=ref_t, p=ref_p)

        # Sparse 1-in-10 subsampling -> n=30 >= 30 computable, but only 10% coverage over 300 ref frames!
        sparse_idx = np.arange(0, 300, 10)
        sparse_comp = trajectory_metrics.compare(ref, ref_t[sparse_idx], ref_p[sparse_idx])
        self.assertEqual(sparse_comp['status'], 'ok')
        self.assertEqual(sparse_comp['n'], 30)
        self.assertEqual(sparse_comp['board_frames'], 300)
        self.assertAlmostEqual(sparse_comp['coverage_fraction'], 0.1)
        self.assertGreater(sparse_comp['longest_unmatched_s'], 0.25)

        checks_sparse: list = []
        acceptance.trajectory_checks(checks_sparse, sparse_comp, '测试', config.load('calibration').values.checks)
        cov_row = next(row for row in checks_sparse if row['id'] == 'trajectory.coverage')
        self.assertEqual(cov_row['result'], 'WARN')
        self.assertEqual(acceptance.decision(checks_sparse), Decision.WARNINGS)

        # Dense 80% overlap passes both metric calculation and acceptance coverage gate as OK.
        dense_idx = np.arange(0, 300)
        dense_idx = dense_idx[(dense_idx % 5) != 4]  # 240 / 300 = 80%
        dense_comp = trajectory_metrics.compare(ref, ref_t[dense_idx], ref_p[dense_idx])
        self.assertEqual(dense_comp['status'], 'ok')
        self.assertEqual(dense_comp['n'], 240)
        self.assertAlmostEqual(dense_comp['coverage_fraction'], 0.8)
        checks_dense: list = []
        acceptance.trajectory_checks(checks_dense, dense_comp, '测试', config.load('calibration').values.checks)
        dense_cov = next(row for row in checks_dense if row['id'] == 'trajectory.coverage')
        self.assertEqual(dense_cov['result'], 'OK')


"""当前镜头来源、安装替换、历史冻结与混合来源的业务约定。"""


