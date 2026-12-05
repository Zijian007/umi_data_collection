"""标定输入、阶段产物、验收与报告。"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import av
import cv2
import numpy as np
import test_calibration_workflow as calibration_tests
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from test_calibration_workflow import factory_bundle

from registry_fakes import SAMPLE_CAMERA_JSON

from umi.apps import calib as calib_cli
from umi.calibration import acceptance, devices, reports, result_io
from umi.calibration import devices as inventory
from umi.calibration import workflow as calibration_workflow
from umi.calibration.models import ExecutionOptions, IntrinsicsResult, RunPaths, Step, TrajectoryValidation
from umi.devices.x3.factory_geometry import Kb4Model
from umi.calibration.pipeline import board_detection, inputs
from umi.calibration.pipeline import recordings as calibration_recordings
from umi.calibration.pipeline import runtime as calibration_runtime
from umi.calibration.pipeline.board_detection import GridDetector
from umi.calibration.pipeline.inputs import discover_recordings
from umi.calibration.pipeline.steps import StageRunner
from umi.calibration.solve import basalt, board_pnp
from umi.calibration.euroc_to_bag import write_mono_bag
from umi.calibration.validation import gravity, trajectory
from umi.config import loader as config
from umi.devices import calibration_assets, registry
from umi.devices import calibration_assets as calibration
from umi.infra import provenance
from umi.infra import provenance as artifact_identity
from umi.infra.files import locked, read_yaml, write_json, write_yaml
from umi.calibration.validation import trajectory_metrics
from umi.scene.collection import kit as kit_inputs

# Parallel PNG decoding must preserve ROS messages and close failed outputs.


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


# front/rear 目录决定镜头；错误命名在环境准备和输出写入前拒绝。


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


# Recording layout discovery must preserve stage identity and reject ambiguity.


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


# 标定复用必须校验产物；线程调整和角点缓存不能改变检测或图像数据。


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
        with patch.object(calibration_recordings.os, 'sched_getaffinity', return_value=set(range(64))):
            self.assertEqual(calibration_recordings.n_workers(), 24)
            self.assertEqual(calibration_recordings.n_workers(8), 8)
        with patch.object(calibration_recordings.os, 'sched_getaffinity', return_value={0}):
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


# A/B measurement definitions: solver log parsing, coverage metrics, KB4 type and board layout check.


# Excerpt of a real basalt_calibrate log (IAQEB2609JPAR3, 2026-11-02); first and last optimisation steps.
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


class CoverageMetricTests(unittest.TestCase):
    grid = dict(tagCols=6, tagRows=6, tagSize=.024, tagSpacing=.3)
    kb4 = Kb4Model(500., 500., 720., 720., 0., 0., 0., 0.)

    def found(self):
        # Three frames, farthest corner at r = 0.3, 0.6, 0.9 (radius 960 px), all to the right of the principal point.
        def frame(r):
            x = 720 + r * 960
            return {0: np.array([[x, 720.], [x - 1, 720.], [x - 1, 721.], [x, 721.]])}
        return dict(n_frames=3, video_time_s=np.arange(3)/30, shape=(1920, 1920), dets={0: frame(.3), 1: frame(.6), 2: frame(.9)})

    def test_metric_names_do_not_encode_parameter_values(self):
        board = replace(config.load('calibration').values.board, coverage_percentile=50.0, coverage_reach=0.7)
        metrics = board_pnp.measure_board_coverage(self.found(), self.kb4, self.grid, parameters=board)
        self.assertAlmostEqual(metrics['reach_radius_percentile'], 0.6, places=2)
        self.assertEqual(metrics['coverage_percentile'], 50.0)
        self.assertEqual(metrics['coverage_radius_px'], 960.0)
        self.assertEqual(metrics['coverage_reach_threshold'], 0.7)
        self.assertEqual(metrics['frames_reaching_by_direction'], dict(right=1, left=0, down=0, up=0))
        rows = []
        acceptance.coverage_checks(rows, metrics, 0.5)
        self.assertIn('第 50 百分位', rows[0]['check'])
        self.assertIn('达到 0.7 的帧数', rows[1]['check'])
        self.assertEqual(rows[1]['value'], '1 / 0 / 0 / 0')


class Kb4Tests(unittest.TestCase):
    def test_named_access_and_json_list(self):
        from dataclasses import astuple

        kb4 = board_pnp.read_kb4(SAMPLE_CAMERA_JSON)
        self.assertIsInstance(kb4, Kb4Model)
        self.assertEqual(kb4.principal_point, (kb4.cx, kb4.cy))
        self.assertEqual(json.loads(json.dumps(list(astuple(kb4)))), list(astuple(kb4)))
        stored = IntrinsicsResult(Path('unused'), json.loads(json.dumps(list(astuple(kb4)))), {}, {})
        self.assertEqual(stored.kb4, kb4)
        self.assertEqual(stored.kb4.fx, kb4.fx)


class BoardLayoutTests(unittest.TestCase):
    def test_repository_prints_match_layout(self):
        self.assertEqual(inputs.board_layout_problems(), [])

    def test_measured_sizes_produce_the_existing_basalt_geometry(self):
        for size_mm in (24.0, 36.0, 23.9):
            with self.subTest(size_mm=size_mm):
                self.assertEqual(inputs.load_board(size_mm), dict(
                    tagCols=6, tagRows=6, tagSpacing=.3, tagSize=size_mm / 1000.0))
        for size_mm in (0, -1, float('nan'), float('inf')):
            with self.subTest(size_mm=size_mm), self.assertRaises(ValueError):
                inputs.load_board(size_mm)

    def test_shipped_print_images_decode_with_the_actual_detector(self):
        import cv2
        detector = GridDetector()
        for path in sorted((inputs.BOARD_JSON.parent / 'prints').glob('*.png')):
            with self.subTest(path=path.name):
                found = detector.detect(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
                self.assertEqual(set(found), set(range(36)))
                # Grid IDs increase rightwards, then upwards from the lower left.
                self.assertGreater(found[1][:, 0].mean(), found[0][:, 0].mean())
                self.assertLess(found[6][:, 1].mean(), found[0][:, 1].mean())

    def test_print_with_other_geometry_or_missing_asset_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reference = directory / 'aprilgrid.json'
            reference.write_bytes(inputs.BOARD_JSON.read_bytes())
            prints = directory / 'prints'
            prints.mkdir()
            metadata = json.loads((inputs.BOARD_JSON.parent / 'prints/A3_36mm_meta.json').read_text())
            record = prints / 'A3_36mm_meta.json'
            record.write_text(json.dumps(metadata))
            for name in metadata['files']:
                (prints / name).touch()
            with patch.object(inputs, 'BOARD_JSON', reference):
                self.assertEqual(inputs.board_layout_problems(), [])
                metadata['layout']['rows'] = 7
                record.write_text(json.dumps(metadata))
                problems = inputs.board_layout_problems()
                self.assertEqual(len(problems), 1)
                self.assertIn(record.name, problems[0])
                self.assertIn('行列或间距不同', problems[0])
                metadata['layout']['rows'] = 6
                record.write_text(json.dumps(metadata))
                (prints / metadata['files'][0]).unlink()
                self.assertIn('打印资产不存在', inputs.board_layout_problems()[0])

    def test_incompatible_layout_is_rejected_before_solving(self):
        original = json.loads(inputs.BOARD_JSON.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / 'aprilgrid.json'
            for change in (dict(family='tag25h9'), dict(black_border_bits=1), dict(tagSize=.024),
                           dict(tagRows=0), dict(tagSpacing=float('nan'))):
                with self.subTest(change=change), patch.object(inputs, 'BOARD_JSON', reference):
                    reference.write_text(json.dumps(original | change))
                    with self.assertRaises(ValueError):
                        inputs.load_board(24.)
                    self.assertTrue(inputs.board_layout_problems())


# Real diagnostic subprocess and timestamp comparisons, without a camera or solver.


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
    def motion(t):
        return np.column_stack((t, .2*np.sin(t), .1*np.cos(t)))

    def test_different_frame_steps_compare_only_common_times(self):
        for step in (1, 2, 3, 4):
            with self.subTest(step=step):
                reference_t = np.arange(0, 360, 2)/60
                trajectory_t = np.arange(0, 360, step)/60
                result = trajectory_metrics.compare(dict(video_time_s=reference_t, p=self.motion(reference_t)),
                                                    trajectory_t, self.motion(trajectory_t))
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
        p=TimeComparisonTests.motion(t)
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


# C diagnostics distinguish map geometry from metric scale and preserve rejected attempts.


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


class CheckpointContractTests(unittest.TestCase):
    def test_rerun_uses_current_gravity_parameters(self):
        with tempfile.TemporaryDirectory() as tmp, calibration_tests.FullWorkflowTests().simulation(Path(tmp)) as (args, commands, _):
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
        with tempfile.TemporaryDirectory() as tmp, calibration_tests.FullWorkflowTests().simulation(Path(tmp)) as (args, _, _):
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
        with tempfile.TemporaryDirectory() as tmp, calibration_tests.FullWorkflowTests().simulation(Path(tmp),mock_install=False) as (args, _, _):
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
        with tempfile.TemporaryDirectory() as tmp, calibration_tests.FullWorkflowTests().simulation(Path(tmp),mock_install=False) as (args, _, _):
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
        binding = dict(serial='camera', gripper=dict(tcp='tcp.json'),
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


# Report ordering, activation status, installation and refusal of old result layouts.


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
        from test_scene import RegistryVersionTests
        fixture = RegistryVersionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        sample = registry.get('CAMERA_A')
        for path in (Path(sample['json']),):
            original = artifact_identity.file_hash
            with self.subTest(path=path), patch.object(artifact_identity, 'file_hash', side_effect=lambda value: '0'*64 if Path(value) == path else original(value)):
                with self.assertRaisesRegex(registry.RegistryError, '哈希'):
                    registry.get('CAMERA_A')


    def test_rendering_and_reading_never_execute_or_query_devices(self):
        from test_calibration_workflow import FullWorkflowTests

        from umi.calibration import result_io
        from umi.calibration.pipeline.steps import StageRunner
        with tempfile.TemporaryDirectory() as tmp, FullWorkflowTests().simulation(Path(tmp)) as (args, _, _):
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
        from test_calibration_workflow import FullWorkflowTests

        from umi.calibration import result_io, workflow
        from umi.calibration.pipeline import inputs
        with tempfile.TemporaryDirectory() as tmp, FullWorkflowTests().simulation(Path(tmp), mock_install=False) as (args, _, _):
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
        from test_calibration_workflow import FullWorkflowTests

        from umi.calibration import result_io, workflow
        from umi.calibration.pipeline import inputs
        for case in ('serial', 'incomplete', 'parameters', 'manifest', 'fingerprint', 'locked', 'verify'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp, FullWorkflowTests().simulation(Path(tmp), mock_install=False) as (args, _, _):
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
        from test_calibration_workflow import AcceptanceTests, FullWorkflowTests

        from umi.calibration import workflow
        from umi.calibration.pipeline import inputs
        with tempfile.TemporaryDirectory() as tmp, FullWorkflowTests().simulation(Path(tmp),
                trajectory=AcceptanceTests().trajectory(ate=40), mock_install=False) as (args, _, _):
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

        # Drifted pair: axial 24.80 mm, 1.15 deg tilt, 1.92 ms toff diff -> WARN + joint guidance.
        R_bad = np.diag([-1.0, 1.0, -1.0]) @ Rotation.from_euler('xyz', [0.6, 1.0, -1.5], degrees=True).as_matrix()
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


class PrecheckCliTests(unittest.TestCase):
    def test_precheck_cli_readonly_ok_and_fail_exit_codes(self):
        import io
        from contextlib import redirect_stdout
        from umi.apps import calib as calib_cli
        from umi.calibration import precheck

        with tempfile.TemporaryDirectory() as tmp:
            front = Path(tmp) / 'front'
            for idx, stage in enumerate('ABCD'):
                d = front / stage
                d.mkdir(parents=True)
                (d / f'{stage}.insv').write_bytes(f'fake-{stage}-{idx}'.encode())
            before = sorted(p.relative_to(front) for p in front.rglob('*'))

            ok_seg = lambda s: dict(segment=s, status='OK', video=f'{s}.insv', metrics={}, summary='ok', advice=[])
            with patch.object(registry, 'read_insv_serial', return_value='IAQEB2609JPAR3'), \
                    patch.object(precheck, 'check_a_segment', return_value=ok_seg('A')), \
                    patch.object(precheck, 'check_b_segment', return_value=ok_seg('B')), \
                    patch.object(precheck, 'check_c_segment', return_value=ok_seg('C')), \
                    patch.object(precheck, 'check_d_segment', return_value=ok_seg('D')):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = calib_cli.main(['precheck', str(front), '--json'])
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload['overall'], 'OK')
            self.assertEqual(payload['serial'], 'IAQEB2609JPAR3')
            # Must be strictly read-only.
            self.assertEqual(sorted(p.relative_to(front) for p in front.rglob('*')), before)

            fail_d = dict(segment='D', status='FAIL', video='D.insv', metrics={}, summary='no static', advice=['重录'])
            with patch.object(registry, 'read_insv_serial', return_value='IAQEB2609JPAR3'), \
                    patch.object(precheck, 'check_a_segment', return_value=ok_seg('A')), \
                    patch.object(precheck, 'check_b_segment', return_value=ok_seg('B')), \
                    patch.object(precheck, 'check_c_segment', return_value=ok_seg('C')), \
                    patch.object(precheck, 'check_d_segment', return_value=fail_d):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = calib_cli.main(['precheck', str(front), '--json'])
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(buf.getvalue())['overall'], 'FAIL')

    def test_precheck_mixup_guardrails_catch_duplicates_and_swapped_segments(self):
        from umi.calibration import precheck

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b, c, d = (root / f'{s}.insv' for s in 'ABCD')
            a.write_bytes(b'same-data')
            b.write_bytes(b'same-data')
            c.write_bytes(b'c-data')
            d.write_bytes(b'd-data')
            found = dict(A=a, B=b, C=c, D=d)
            results = [
                dict(segment='A', status='OK', metrics=dict(visible_frames=50, duration_s=40.0, gyro_norm_p95_rad_s=2.1)),
                dict(segment='B', status='OK', metrics=dict(valid_frames=50, duration_s=40.0, gyro_norm_p95_rad_s=0.15)),
                dict(segment='C', status='OK', metrics=dict(duration_s=30.0, gyro_norm_p95_rad_s=1.0)),
                dict(segment='D', status='FAIL', metrics=dict(duration_s=45.0, qualifying_windows=0)),
            ]
            alerts = precheck.check_segment_mixups(found, results)
            codes = {item['code']: item['status'] for item in alerts}
            self.assertEqual(codes.get('mixup.duplicate_recording'), 'FAIL')
            self.assertEqual(codes.get('mixup.b_d_swapped'), 'FAIL')
            self.assertEqual(codes.get('mixup.a_b_swapped'), 'WARN')

    def test_session_batch_orchestration_runs_fronts_then_deferred_base_tag_then_rears(self):
        from umi.apps import calib as calib_cli
        from umi.calibration import workflow as calibration_workflow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cam1 = root / 'CAM1/20261203'
            cam2 = root / 'CAM2/20261203'
            for cam in (cam1, cam2):
                (cam / 'front/E').mkdir(parents=True)
                (cam / 'rear').mkdir(parents=True)

            # --out must be rejected when multiple targets are expanded.
            self.assertEqual(calib_cli.main(['run', str(cam1), '--out', str(root / 'out')]), 2)

            calls = []

            def fake_run(request, *, defer_install=False):
                calls.append((
                    'run',
                    request.folder.parent.parent.name,
                    request.lens,
                    defer_install,
                ))
                return 0

            def fake_pair(front_out, rear_out, *, config_path=None):
                calls.append(('pair', front_out.parent.parent.parent.name))
                return 0

            def fake_install(output_dir):
                calls.append(('install', output_dir.parent.parent.parent.name, output_dir.parent.name))
                return 0

            def fake_deferred(front_dir, request):
                return (front_dir / 'E') if front_dir == cam1 / 'front' else None

            def fake_base_tag(bt_args):
                calls.append(('base-tag', bt_args.inputs[0].parent.parent.parent.name, 'E'))
                return 0

            with patch.object(calibration_workflow, 'run', side_effect=fake_run), \
                    patch.object(calibration_workflow, 'evaluate_pair', side_effect=fake_pair), \
                    patch.object(devices, 'install', side_effect=fake_install), \
                    patch.object(calib_cli, '_needs_deferred_base_tag', side_effect=fake_deferred), \
                    patch.object(calib_cli, '_run_base_tag_calibration', side_effect=fake_base_tag):
                code = calib_cli.main(['run', str(cam1), str(cam2), '--install'], parallel=False)
            self.assertEqual(code, 0)
            self.assertEqual(set(calls[:2]), {('run', 'CAM1', 'front', True), ('run', 'CAM1', 'rear', True)})
            self.assertEqual(set(calls[2:4]), {('run', 'CAM2', 'front', True), ('run', 'CAM2', 'rear', True)})
            self.assertEqual(calls[4:], [
                ('pair', 'CAM1'),
                ('pair', 'CAM2'),
                ('install', 'CAM1', 'front'),
                ('install', 'CAM2', 'front'),
                ('base-tag', 'CAM1', 'E'),
                ('install', 'CAM1', 'rear'),
                ('install', 'CAM2', 'rear'),
            ])

            # If paired cross-lens evaluation fails for CAM1, neither CAM1/front nor CAM1/rear installs.
            calls.clear()

            def fail_cam1_pair(front_out, rear_out, *, config_path=None):
                cam_name = front_out.parent.parent.parent.name
                calls.append(('pair', cam_name))
                return 1 if cam_name == 'CAM1' else 0

            with patch.object(calibration_workflow, 'run', side_effect=fake_run), \
                    patch.object(calibration_workflow, 'evaluate_pair', side_effect=fail_cam1_pair), \
                    patch.object(devices, 'install', side_effect=fake_install), \
                    patch.object(calib_cli, '_needs_deferred_base_tag', return_value=None):
                code = calib_cli.main(['run', str(cam1), str(cam2), '--install'], parallel=False)
            self.assertEqual(code, 1)
            self.assertEqual(set(calls[:2]), {('run', 'CAM1', 'front', True), ('run', 'CAM1', 'rear', True)})
            self.assertEqual(set(calls[2:4]), {('run', 'CAM2', 'front', True), ('run', 'CAM2', 'rear', True)})
            self.assertEqual(calls[4:], [
                ('pair', 'CAM1'),
                ('pair', 'CAM2'),
                ('install', 'CAM2', 'front'),
                ('install', 'CAM2', 'rear'),
            ])

            # If cam1/front fails during parallel front+rear run, paired evaluation and install are skipped.
            calls.clear()

            def fail_cam1_front(request, *, defer_install=False):
                calls.append((request.folder.parent.parent.name, request.lens))
                return 1 if request.folder == cam1 / 'front' else 0

            with patch.object(calibration_workflow, 'run', side_effect=fail_cam1_front), \
                    patch.object(calibration_workflow, 'evaluate_pair', side_effect=fake_pair) as pair_mock:
                code = calib_cli.main(['run', str(cam1)], parallel=False)
            self.assertEqual(code, 1)
            self.assertEqual(set(calls), {('CAM1', 'front'), ('CAM1', 'rear')})
            pair_mock.assert_not_called()

    def test_evaluate_pair_updates_both_reports_and_blocks_severe_time_offset_mismatch(self):
        from scipy.spatial.transform import Rotation
        from umi.calibration import result_io, workflow as calibration_workflow
        from umi.devices import calibration_assets

        def write_candidate(out_dir: Path, *, lens: str, p_vec, q_xyzw, toff_ns: int):
            (out_dir / 'run' / 'work').mkdir(parents=True, exist_ok=True)
            (out_dir / 'run' / 'logs').mkdir(parents=True, exist_ok=True)
            sample = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            t_ic = sample['value0']['T_imu_cam'][0]
            t_ic.update(px=p_vec[0], py=p_vec[1], pz=p_vec[2],
                        qx=q_xyzw[0], qy=q_xyzw[1], qz=q_xyzw[2], qw=q_xyzw[3])
            sample['value0']['cam_time_offset_ns'] = toff_ns
            calib_path = out_dir / 'calibration.json'
            calib_path.write_text(json.dumps(sample), encoding='utf-8')
            digest = artifact_identity.file_hash(calib_path)
            grid = dict(tagCols=6, tagRows=6, tagSpacing=0.3, tagSize=0.024)
            (out_dir / 'manifest.json').write_text(json.dumps(dict(
                kind='umi_camera_calibration_result', schema_version=3, camera_serial='CAM_PAIR',
                lens=lens, intrinsics_source='measured',
                files={'calibration.json': digest}, provenance=dict(board=grid, recordings={}),
            )), encoding='utf-8')
            cfg = config.load('calibration')
            traj_cfg = cfg.load_trajectory_validation(tag_size_m=0.024)
            raw_measurements = dict(
                estimate_intrinsics=dict(
                    calibration_snapshot=json.dumps(sample),
                    solver=dict(converged=1, corners_per_frame=100.0, mean_reprojection_px=0.6, rms_reprojection_px=0.7),
                    coverage=dict(
                        reach_radius_percentile=0.85,
                        coverage_percentile=99.0,
                        coverage_reach_threshold=0.75,
                        board_pose_fraction=0.9,
                        board_distance_m=[0.2, 0.35],
                        frames_reaching_by_direction=dict(right=10, left=10, down=10, up=10),
                    ),
                ),
                estimate_camera_imu=dict(
                    solver=dict(converged=2, corners_per_frame=100.0, mean_reprojection_px=0.8, rms_reprojection_px=0.9),
                ),
                prepare_camera_imu=dict(imu=dict(gyro_norm_p95_rad_s=1.5, accel_norm_std_m_s2=0.6)),
                measure_gravity=dict(status='REPORT_ONLY', max_residual=0.05, directions=6, windows=40),
                validate_trajectory=dict(
                    status='ok', validity='valid', n=200, board_frames=200, board_extent_m=0.35,
                    ate_se3_rmse_mm=8.0, ate_se3_p95_mm=14.0, ate_sim3_rmse_mm=7.5,
                    scale_board_over_trajectory=1.01,
                ),
            )
            measurements = {
                key: dict(data=val, sha256=artifact_identity.canonical_hash(val))
                for key, val in raw_measurements.items()
            }
            doc = dict(
                kind='umi_calibration_run', schema_version=3, measurement_version=1,
                operation='calibrate', output=str(out_dir),
                subject=dict(serial='CAM_PAIR', lens=lens, parameter_file='calibration.json',
                             intrinsics_source='measured', parameter_sha256=digest),
                inputs=dict(grid=dict(tagCols=6, tagRows=6, tagSpacing=0.3, tagSize=0.024),
                            recordings={}),
                computation=dict(configuration=cfg.snapshot(), trajectory_validation=traj_cfg.snapshot(),
                                 intrinsics_source='measured', backend=dict(kind=lens)),
                measurements=measurements,
                execution=dict(status='complete', error=None, steps={}, timings={}, details={}),
                evaluation=dict(decision='accepted', checks=[], policy_version=acceptance.POLICY_VERSION),
                evaluation_history=[],
            )
            doc['evaluation']['evidence_fingerprint'] = result_io.fingerprint(doc)
            result_io.write(out_dir, doc)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            front_out = root / 'front/calibration_result'
            rear_out = root / 'rear/calibration_result'
            R_rear = np.diag([-1.0, 1.0, -1.0]) @ Rotation.from_euler('xyz', [0.2, 0.1, -1.0], degrees=True).as_matrix()
            q_rear = Rotation.from_matrix(R_rear).as_quat().tolist()

            # Case 1: Severe time-offset mismatch (> 3 ms, even when both sides are positive) -> both rejected.
            write_candidate(front_out, lens='front', p_vec=[0.0, 0.0, 0.0], q_xyzw=[0.0, 0.0, 0.0, 1.0], toff_ns=6_000_000)
            write_candidate(rear_out, lens='rear', p_vec=[0.0, 0.0, -0.030], q_xyzw=q_rear, toff_ns=1_000_000)
            self.assertEqual(calibration_workflow.evaluate_pair(front_out, rear_out), 1)
            self.assertEqual(result_io.read(front_out)['evaluation']['decision'], 'rejected')
            self.assertEqual(result_io.read(rear_out)['evaluation']['decision'], 'rejected')
            self.assertTrue((front_out / 'run' / 'work').is_dir())
            self.assertFalse((rear_out / 'rear_calibration.json').exists())
            self.assertIn('同批成对联合验收', (front_out / 'report.txt').read_text(encoding='utf-8'))

            # Case 2: Consistent pair -> both pass, work/ cleaned up, rear_calibration.json published.
            write_candidate(rear_out, lens='rear', p_vec=[0.0, 0.0, -0.030], q_xyzw=q_rear, toff_ns=5_600_000)
            self.assertEqual(calibration_workflow.evaluate_pair(front_out, rear_out), 0)
            self.assertEqual(result_io.read(front_out)['evaluation']['decision'], 'accepted')
            self.assertEqual(result_io.read(rear_out)['evaluation']['decision'], 'accepted')
            self.assertFalse((front_out / 'run' / 'work').exists())
            self.assertFalse((rear_out / 'run' / 'work').exists())
            self.assertTrue((rear_out / 'rear_calibration.json').is_file())

    def test_rear_is_fully_independent_of_front_in_backend_lens_settings_and_registry(self):
        from types import SimpleNamespace
        from umi.config.reconstruction import load_reconstruction
        from umi.devices import calibration_assets
        from umi.perception.video import lens

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. The rear trajectory backend needs neither front calibration nor registry.
            source = SimpleNamespace(camera_serial='CAM_REAR_FIRST')
            generator, identity = trajectory.prepare_backend(
                lens='rear', serial=source.camera_serial, intrinsics_source='measured')
            self.assertTrue(callable(generator))
            self.assertEqual(identity['kind'], 'rear')
            self.assertNotIn('camera', identity)

            # 2. prepare_lens_settings works for rear-only without front or front_mask.
            settings = lens.prepare_lens_settings(
                {},
                lens_settings={'rear': 'rear-yaml'},
                front_mask=None,
                output=root / 'settings',
                video=load_reconstruction().video,
            )
            self.assertIsNone(settings.front_settings)
            self.assertIsNone(settings.front_mask)
            self.assertEqual(settings.rear_settings.read_text(encoding='utf-8'), 'rear-yaml')
            rear_vid = settings.for_video('rear', root / 'rear.mp4')
            self.assertIsNone(rear_vid.mask)

            # 3. registry.register_rear works before front is installed; installing front later keeps rear.
            reg_root = root / '.registry'
            cameras_dir = reg_root / 'cameras'
            index_path = reg_root / 'index.json'
            cameras_dir.mkdir(parents=True)
            index_path.write_text(json.dumps(dict(kind='umi_device_registry', version=3, devices={})), encoding='utf-8')
            sample = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            rear_json = root / 'rear_calibration.json'
            rear_json.write_text(json.dumps(dict(
                sample, kind='umi_rear_calibration', camera_serial='CAM_REAR_FIRST',
                lens='rear', intrinsics_source='measured', validation=dict(verdict='PASS'),
            )), encoding='utf-8')
            bundle = root / 'front_bundle'
            bundle.mkdir()
            calib_file = bundle / 'calibration.json'
            calib_file.write_text(json.dumps(sample), encoding='utf-8')
            (bundle / 'manifest.json').write_text(json.dumps(dict(
                kind='umi_camera_calibration_result', schema_version=3, camera_serial='CAM_REAR_FIRST',
                lens='front', intrinsics_source='measured',
                files={'calibration.json': artifact_identity.file_hash(calib_file)},
            )), encoding='utf-8')

            with patch.object(registry, 'ROOT', reg_root), \
                    patch.object(registry, 'INDEX', index_path), \
                    patch.object(registry, 'CAMERAS', cameras_dir):
                installed_rear = registry.register_rear(rear_json, note='rear first')
                self.assertEqual(installed_rear['serial'], 'CAM_REAR_FIRST')
                inv = devices.device_inventory()
                self.assertEqual(len(inv), 1)
                self.assertTrue(inv[0]['ok'], inv[0])
                with self.assertRaisesRegex(registry.RegistryError, 'front'):
                    registry.get('CAM_REAR_FIRST')
                registry.register('CAM_REAR_FIRST', bundle, note='front second')
                self.assertEqual(
                    registry.current_rear_version('CAM_REAR_FIRST', 'measured'),
                    installed_rear['version'],
                )

    def test_actionable_suggestions_pinpoint_c_dropout_lever_arm_side_and_missing_edges(self):
        # Clean PASS produces zero suggestion clutter.
        self.assertEqual(reports.actionable_suggestions({}, dict(checks=[dict(id='a.corners', result='OK')])), [])

        # C segment ORB dropout + A missing direction + B board gap + cross-lens baseline drift with objective B flaws.
        doc = dict(
            subject=dict(lens='front'),
            measurements=dict(
                estimate_intrinsics=dict(data=dict(coverage=dict(
                    frames_reaching_by_direction=dict(right=20, left=18, down=1, up=30),
                ))),
                estimate_camera_imu=dict(data=dict(
                    solver=dict(mean_reprojection_px=1.05, selection=dict(max_board_gap_s=1.07)),
                )),
                validate_trajectory=dict(data=dict(
                    status='ok', map_position_fraction=0.769, ate_se3_rmse_mm=164.7, ate_sim3_rmse_mm=47.8,
                    scale_board_over_trajectory=0.174,
                )),
            ),
        )
        evaluation = dict(
            checks=[
                dict(id='intrinsics.coverage_directions', result='WARN'),
                dict(id='camera_imu.board_gap', result='WARN'),
                dict(id='cross_lens.axial_baseline', result='WARN'),
                dict(id='trajectory.ate', result='FAIL'),
            ],
            cross_lens=dict(
                axial_baseline_mm=35.01, lateral_offset_mm=3.71, optical_tilt_deg=0.97,
                p_front_mm=[8.56, 15.49, 16.78], p_rear_mm=[8.74, -19.53, 13.25],
                time_offset_front_ms=5.566, time_offset_rear_ms=4.682, time_offset_diff_ms=0.884,
                sibling_lens='rear', sibling_origin='batch',
            ),
        )
        peer_doc = dict(
            subject=dict(lens='rear'),
            measurements=dict(
                estimate_camera_imu=dict(data=dict(
                    solver=dict(mean_reprojection_px=1.30, selection=dict(max_board_gap_s=0.53)),
                )),
            ),
        )
        peer_eval = dict(checks=[
            dict(id='b.reprojection_mean', result='WARN'),
            dict(id='camera_imu.board_gap', result='WARN'),
        ])
        tips = '\n'.join(reports.actionable_suggestions(doc, evaluation, peer_doc=peer_doc, peer_eval=peer_eval))
        self.assertIn('下(1)', tips)
        self.assertIn('±35°–45°', tips)
        self.assertIn('单靠交叉无法直接归因单侧', tips)
        self.assertIn('front/B 断板 1.07 s', tips)
        self.assertIn('rear/B 断板 0.53 s、重投影 1.30 px', tips)
        self.assertIn('视觉位置仅覆盖 77%', tips)

        # Verify scope alignment width (front / rear / 交叉 all align cleanly).
        line_f = reports.format_terminal_check(dict(id='camera_imu.board_gap', result='WARN', value=1.068, limit='<= 0.5'), scope='front', color=False)
        line_r = reports.format_terminal_check(dict(id='camera_imu.board_gap', result='WARN', value=0.534, limit='<= 0.5'), scope='rear', color=False)
        line_c = reports.format_terminal_check(dict(id='cross_lens.axial_baseline', result='WARN', value=35.01, limit='27.5–33.5'), scope='交叉', color=False)
        self.assertIn('[WARN] front · ', line_f)
        self.assertIn('[WARN] rear  · ', line_r)
        self.assertIn('[WARN] 交叉  · ', line_c)

    def test_uninstall_clears_camera_registry_and_archives_for_clean_recalibration(self):
        from umi.apps import calib as calib_cli
        from umi.devices import calibration_assets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_root = root / '.registry'
            cameras_dir = reg_root / 'cameras'
            index_path = reg_root / 'index.json'
            cameras_dir.mkdir(parents=True)
            index_path.write_text(json.dumps(dict(kind='umi_device_registry', version=3, devices={})), encoding='utf-8')

            bundle = root / 'bundle'
            bundle.mkdir()
            sample = json.loads(SAMPLE_CAMERA_JSON.read_text(encoding='utf-8'))
            calib_file = bundle / 'calibration.json'
            calib_file.write_text(json.dumps(sample), encoding='utf-8')
            (bundle / 'manifest.json').write_text(json.dumps(dict(
                kind='umi_camera_calibration_result', schema_version=3, camera_serial='CAM_CLEAN',
                lens='front', intrinsics_source='measured',
                files={'calibration.json': artifact_identity.file_hash(calib_file)},
            )), encoding='utf-8')
            rear_json = root / 'rear_calibration.json'
            rear_payload = dict(sample, kind='umi_rear_calibration', camera_serial='CAM_CLEAN',
                                lens='rear', intrinsics_source='measured', validation=dict(verdict='PASS'))
            rear_json.write_text(json.dumps(rear_payload), encoding='utf-8')

            with patch.object(registry, 'ROOT', reg_root), \
                    patch.object(registry, 'INDEX', index_path), \
                    patch.object(registry, 'CAMERAS', cameras_dir):
                registry.register('CAM_CLEAN', bundle, note='initial')
                registry.register_rear(rear_json, note='initial rear')
                self.assertIsNotNone(devices.lookup_sibling_lens('CAM_CLEAN', 'front'))
                self.assertTrue((cameras_dir / 'CAM_CLEAN').is_dir())

                # Unknown serials are rejected.
                self.assertEqual(calib_cli.main(['uninstall', 'UNKNOWN_CAM']), 2)

                # Uninstall removes index entry and archive dir cleanly while leaving raw source files untouched.
                self.assertEqual(calib_cli.main(['uninstall', 'CAM_CLEAN']), 0)
                self.assertEqual(registry.load_index()['devices'], {})
                self.assertFalse((cameras_dir / 'CAM_CLEAN').exists())
                self.assertIsNone(devices.lookup_sibling_lens('CAM_CLEAN', 'front'))
                self.assertEqual(devices.device_inventory(), [])
                self.assertTrue(bundle.is_dir() and rear_json.is_file())

                # Fresh reinstall works cleanly afterward.
                registry.register('CAM_CLEAN', bundle, note='recalibrated')
                self.assertIn('CAM_CLEAN', registry.load_index()['devices'])


class FisheyeRefinementAndMaskTests(unittest.TestCase):
    def test_radial_weighted_pnp_resists_outer_pupil_shift(self):
        kb4 = Kb4Model(520.0, 520.0, 960.0, 960.0, 0.04, 0.002, -0.001, 0.0)
        model = kb4
        grid = dict(tagCols=6, tagRows=6, tagSpacing=0.3, tagSize=0.04)
        pts3d = board_pnp.grid_points_3d(grid)
        # Place board close enough (z=0.12 m) and shifted so tags span paraxial center to >760 px outer rim.
        T_cb_true = np.eye(4)
        T_cb_true[:3, 3] = np.array([-0.02, -0.09, 0.12])
        T_bc_true = np.linalg.inv(T_cb_true)

        dets = {}
        for tid, corners in pts3d.items():
            pts_cam = corners @ T_cb_true[:3, :3].T + T_cb_true[:3, 3]
            uv_ideal = model.project(pts_cam)
            r = np.hypot(uv_ideal[:, 0] - kb4.cx, uv_ideal[:, 1] - kb4.cy)
            # Simulate 2.5 mm forward entrance-pupil shift on outer-rim rays (r > 700 px).
            shift_z = np.where(r > 700.0, 0.0025, 0.0)
            pts_shifted = pts_cam.copy()
            pts_shifted[:, 2] -= shift_z
            dets[tid] = model.project(pts_shifted)

        solved = board_pnp.pnp_from_detections(dets, kb4, pts3d)
        self.assertIsNotNone(solved)
        err_mm = float(np.linalg.norm(solved['T_bc'][:3, 3] - T_bc_true[:3, 3]) * 1000.0)
        self.assertLess(err_mm, 0.6)
        # Also verify board_corner_sigma_px stays flat inside 680 px and grows smoothly outside.
        s_in = float(board_pnp.board_corner_sigma_px(np.array([960.0, 960.0 + 400.0]), kb4))
        s_out = float(board_pnp.board_corner_sigma_px(np.array([960.0, 960.0 + 820.0]), kb4))
        self.assertAlmostEqual(s_in, 0.6, places=4)
        self.assertGreater(s_out, 4.0)

    def test_bare_ring_mask_tracks_principal_point_without_gripper_cutout(self):
        import cv2
        from umi.config.reconstruction import load_reconstruction
        from umi.perception.video import lens

        measured = dict(cx=988.0, cy=935.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ring_path = lens.write_bare_ring_mask(measured, root / 'bare_ring.png', radius_px=880.0)
            ring = cv2.imread(str(ring_path), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(ring.shape, (1920, 1920))
            self.assertEqual(set(np.unique(ring)), {0, 255})
            # Bare-camera bottom-center region (where gripper silhouette would be 255) remains unmasked (0)!
            self.assertEqual(int(ring[1750, 988]), 0)
            # Asymmetry around (960, 960) proves the disc follows (cx=988, cy=935):
            # (988 + 875 = 1863, 935) is inside (0), while (988 - 885 = 103, 935) is outside (255).
            self.assertEqual(int(ring[935, 1863]), 0)
            self.assertEqual(int(ring[935, 103]), 255)

            # Rear mask flows through prepare_lens_settings when explicitly supplied.
            settings = lens.prepare_lens_settings(
                {},
                lens_settings={'rear': 'rear-yaml'},
                rear_mask=ring_path,
                output=root / 'settings',
                video=load_reconstruction().video,
            )
            rear_vid = settings.for_video('rear', root / 'rear.mp4')
            self.assertIsNotNone(rear_vid.mask)
            self.assertTrue(rear_vid.mask.is_file())

            # compose_gripper_ring_mask preserves gripper cutout while shifting outer ring to (cx, cy).
            fake_gripper = np.zeros((1920, 1920), dtype=np.uint8)
            fake_gripper[1700:1850, 900:1050] = 255
            fg_path = root / 'gripper.png'
            cv2.imwrite(str(fg_path), fake_gripper)
            combined_path = lens.compose_gripper_ring_mask(fg_path, measured, root / 'combined.png', radius_px=880.0)
            combined = cv2.imread(str(combined_path), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(int(combined[1750, 988]), 255)
            self.assertEqual(int(combined[935, 103]), 255)
            self.assertEqual(int(combined[935, 988]), 0)

    def test_intrinsics_monotonicity_gate_and_fov_band_diagnostics(self):
        from umi.calibration.models import Decision
        from umi.devices import calibration_assets as tcal

        reference = tcal.read_basalt(SAMPLE_CAMERA_JSON)
        checks_cfg = config.load('calibration').values.checks
        board_metrics = dict(
            reach_radius_percentile=0.85,
            coverage_percentile=99.0,
            coverage_reach_threshold=0.75,
            board_pose_fraction=0.95,
            board_distance_m=[0.22, 0.45],
            frames_reaching_by_direction=dict(right=8, left=8, down=8, up=8),
            reprojection_by_fov_band=[
                dict(lo_deg=0.0, hi_deg=40.0, corners=400, rms_px=0.19, p95_px=0.35),
                dict(lo_deg=40.0, hi_deg=60.0, corners=300, rms_px=0.25, p95_px=0.48),
                dict(lo_deg=60.0, hi_deg=75.0, corners=180, rms_px=0.34, p95_px=0.66),
                dict(lo_deg=75.0, hi_deg=85.0, corners=60, rms_px=0.46, p95_px=0.88),
            ],
        )
        good_kb4 = [reference['fx'], reference['fy'], reference['cx'], reference['cy'], *reference['k']]
        good_res = IntrinsicsResult(
            Path('unused'),
            good_kb4,
            dict(corners_per_frame=80, mean_reprojection_px=0.25, rms_reprojection_px=0.31),
            board_metrics,
        )
        rows = acceptance.assess_intrinsics(good_res, parameters=checks_cfg)
        by_id = {r['id']: r for r in rows}
        self.assertEqual(by_id['intrinsics.radial_monotonicity']['result'], 'OK')
        self.assertEqual(by_id['intrinsics.fov_band_rms']['result'], 'OK')
        self.assertIn('75–85°: 0.46', by_id['intrinsics.fov_band_rms']['value'])
        self.assertEqual(acceptance.decision(rows), Decision.ACCEPTED)

        # A folded KB4 curve (dr/dtheta <= 0 inside 85 deg) must be rejected with FAIL.
        folded_kb4 = [reference['fx'], reference['fy'], reference['cx'], reference['cy'], -0.35, 0.0, 0.0, 0.0]
        folded_res = IntrinsicsResult(
            Path('unused'),
            folded_kb4,
            dict(corners_per_frame=80, mean_reprojection_px=0.25, rms_reprojection_px=0.31),
            board_metrics,
        )
        folded_rows = acceptance.assess_intrinsics(folded_res, parameters=checks_cfg)
        folded_by_id = {r['id']: r for r in folded_rows}
        self.assertEqual(folded_by_id['intrinsics.radial_monotonicity']['result'], 'FAIL')
        self.assertEqual(acceptance.decision(folded_rows), Decision.REJECTED)




