"""场景轨迹主流程、同步、设备和独立回退。"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from umi.config import audio_sync as sync_config
from umi.infra import provenance
from umi.perception.audio import kiwi as landmark_audio
from umi.perception.audio.specialist import AudioSyncError, AudioSyncEstimate, estimate_offset
from umi.scene.episode.inputs.sync import estimate_audio_sync
from umi.scene.episode.inputs.sync import load_ready_audio_sync


def _bursts(rate: int, duration_s: float, onsets: list[float], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signal = rng.normal(0.0, 0.001, int(duration_s * rate))
    for onset in onsets:
        start = int(onset * rate)
        width = int(0.02 * rate)
        signal[start:start + width] += rng.normal(0.0, 1.0, width)
    return signal


ESTIMATE = AudioSyncEstimate(other_started_later_s=.25, peak_ratio=2., peak_value=3.,
                             sample_rate_hz=16000, max_offset_s=30.)


class AudioSyncTests(unittest.TestCase):
    def test_specialist_short_overlap_keeps_three_independent_checks_and_rejects_periodic_audio(self):
        p = replace(sync_config.load('kiwi'), sample_rate_hz=8000)
        rng = np.random.default_rng(11)
        samples = rng.normal(size=12 * p.sample_rate_hz)
        lag = p.sample_rate_hz // 5
        coarse = replace(ESTIMATE, other_started_later_s=-.21)
        result = landmark_audio._verify_specialist(samples, samples[lag:], coarse, p, 1.3)
        self.assertAlmostEqual(-result.other_started_later_s, .2, delta=1/p.sample_rate_hz)
        self.assertEqual(result.diagnostics['agreed_windows'], 3)
        self.assertGreaterEqual(result.diagnostics['window_duration_s'], 3.)
        self.assertLess(result.diagnostics['window_duration_s'], 6.)
        with self.assertRaisesRegex(AudioSyncError, '每段至少 3 秒'):
            landmark_audio._verify_specialist(samples[:8*p.sample_rate_hz], samples[lag:8*p.sample_rate_hz], coarse, p, 1.3)
        repeated = np.tile(rng.normal(size=p.sample_rate_hz // 8), 96)
        with self.assertRaisesRegex(AudioSyncError, '分窗复核不一致'):
            landmark_audio._verify_specialist(repeated, repeated[lag:], coarse, p, 1.3)

    def test_specialist_candidate_must_agree_with_independent_audio_windows(self):
        p = replace(sync_config.load('kiwi'), sample_rate_hz=8000)
        a = np.random.default_rng(5).normal(size=25 * p.sample_rate_hz)
        b = a[p.sample_rate_hz // 5:]
        coarse = replace(ESTIMATE, other_started_later_s=-.21)
        result = landmark_audio._verify_specialist(a, b, coarse, p, 1.3)
        self.assertAlmostEqual(-result.other_started_later_s, .2, delta=1/p.sample_rate_hz)
        self.assertEqual(result.diagnostics['agreed_windows'], 4)
        with self.assertRaisesRegex(AudioSyncError, '分窗复核不一致'):
            landmark_audio._verify_specialist(a, b, replace(coarse, other_started_later_s=-.05), p, 1.3)

    def test_positive_offset_means_other_started_later(self) -> None:
        rate = 16_000
        onsets = [1.0, 2.7, 5.3, 8.9]
        reference = _bursts(rate, 12.0, onsets, seed=1)
        other = _bursts(rate, 12.0, [time + 0.4 for time in onsets], seed=2)

        result = estimate_offset(reference, other, sample_rate_hz=rate)

        self.assertAlmostEqual(result.other_started_later_s, 0.4, delta=0.01)
        self.assertGreater(result.peak_ratio, 1.3)

    def test_ambiguous_periodic_audio_is_rejected(self) -> None:
        rate = 16_000
        onsets = [float(index) for index in range(1, 7)]
        reference = _bursts(rate, 9.0, onsets, seed=5)
        other = _bursts(rate, 9.0, [time + 0.3 for time in onsets], seed=6)

        with self.assertRaisesRegex(AudioSyncError, "ambiguous"):
            estimate_offset(reference, other, sample_rate_hz=rate)

    def test_silent_audio_is_rejected(self) -> None:
        with self.assertRaisesRegex(AudioSyncError, "silent"):
            estimate_offset(np.zeros(1024), np.zeros(1024))

    def test_landmark_matching_and_refinement_recover_unequal_clips_in_both_directions(self) -> None:
        rate = sync_config.load('kiwi').sample_rate_hz
        rng = np.random.default_rng(7)
        reference = rng.normal(0, .001, 9 * rate)
        onsets = np.cumsum(rng.uniform(.09, .18, 55))
        frequencies = rng.uniform(400, 2600, len(onsets))
        time = np.arange(int(.09 * rate)) / rate
        window = .23 * np.hanning(len(time))
        for onset, frequency in zip(onsets, frequencies):
            start = round(onset * rate)
            reference[start:start + len(time)] += window * np.sin(2 * np.pi * frequency * time)
        for lag in (20177, 31 * rate + 20177):
            other = np.pad(reference * .65, (lag, 9000))
            other += rng.normal(0, .0005, len(other))
            for ref, candidate, expected in ((reference, other, lag), (other, reference, -lag)):
                with self.subTest(lag=expected):
                    result = landmark_audio.estimate_offset(ref, candidate)
                    self.assertAlmostEqual(result.other_started_later_s, expected / rate, delta=2 / rate)
                    self.assertGreaterEqual(result.diagnostics['landmark_votes'], 15)
                    self.assertIsNone(result.peak_ratio)
                    self.assertIsNone(result.max_offset_s)

    def test_kiwi_rejects_audio_with_no_distinctive_landmarks(self) -> None:
        rate = sync_config.load('kiwi').sample_rate_hz
        time = np.arange(4 * rate) / rate
        periodic = .2 * np.sin(2 * np.pi * 440 * time)
        for signal in (periodic, np.round(32768 * periodic) / 32768):
            with self.assertRaisesRegex(AudioSyncError, '持续单频'):
                landmark_audio.estimate_offset(signal, signal)

    def test_pipeline_persists_specialist_session_clock_offset_and_reuses_matching_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / 'left.insv'
            other = root / 'right.insv'
            output = root / 'sync.json'
            reference.write_bytes(b'left')
            other.write_bytes(b'right')
            fake = AudioSyncEstimate(other_started_later_s=0.25, peak_ratio=2.0, peak_value=3.0,
                                     sample_rate_hz=16000, max_offset_s=30.0)
            recordings = {'left': reference, 'right': other}
            with patch('umi.scene.episode.inputs.sync.estimate_offset_from_files', return_value=fake) as estimate:
                first = estimate_audio_sync(recordings, algorithm='specialist', output=output)
                second = estimate_audio_sync(recordings, algorithm='specialist', output=output)

            self.assertEqual(first, second)
            self.assertEqual(first['status'], 'ready')
            self.assertEqual(first['raw_audio_offset_s']['right'], 0.25)
            self.assertEqual(first['offsets_s']['right'], -0.25)
            self.assertEqual(first['video_offset_status'], 'specialist_assumed_video_clock')
            estimate.assert_called_once()

    def test_ready_record_is_consumable_only_with_matching_recordings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / 'left.insv'
            other = root / 'right.insv'
            output = root / 'sync.json'
            reference.write_bytes(b'left')
            other.write_bytes(b'right')
            fake = AudioSyncEstimate(other_started_later_s=0.12, peak_ratio=2.0, peak_value=3.0,
                                     sample_rate_hz=16000, max_offset_s=30.0)
            recordings = {'left': reference, 'right': other}
            with patch('umi.scene.episode.inputs.sync.estimate_offset_from_files', return_value=fake):
                estimate_audio_sync(recordings, algorithm='specialist', output=output)
            result = load_ready_audio_sync(output, recordings, algorithm='specialist')
            self.assertEqual(result['offsets_s'], {'left': 0., 'right': -.12})
            self.assertEqual(result['sync_record_sha256'], provenance.file_hash(output))
            other.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, '指纹已变化'):
                load_ready_audio_sync(output, recordings, algorithm='specialist')

    def test_failed_estimate_is_persisted_and_blocks_repeated_consumption(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / 'left.insv'
            other = root / 'right.insv'
            output = root / 'sync.json'
            reference.write_bytes(b'left')
            other.write_bytes(b'right')
            recordings = {'left': reference, 'right': other}
            with patch('umi.scene.episode.inputs.sync.estimate_offset_from_files',
                       side_effect=AudioSyncError('no common event')):
                with self.assertRaisesRegex(AudioSyncError, '音频同步失败'):
                    estimate_audio_sync(recordings, algorithm='specialist', output=output)
            record = json.loads(output.read_text())
            self.assertEqual(record['status'], 'failed')
            with self.assertRaisesRegex(ValueError, '上次 specialist 音频同步失败'):
                load_ready_audio_sync(output, recordings, algorithm='specialist')


