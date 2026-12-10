"""Tests for Live Studio loudness normalization and merging."""

from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from tts_service.audio_processing import (
    compress_long_silences,
    detect_long_silences,
    normalize_wav_loudness,
)
from tts_service.server import _ensure_live_preview_normalized, _merge_live_audio


def _write_tone(path: Path, amplitude: float, sample_rate: int = 24000) -> None:
    seconds = 2
    positions = np.arange(sample_rate * seconds, dtype=np.float64) / sample_rate
    samples = amplitude * np.sin(2 * np.pi * 440 * positions)
    pcm = np.round(samples * 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(pcm.tobytes())


def _read_pcm(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as source:
        rate = source.getframerate()
        samples = np.frombuffer(
            source.readframes(source.getnframes()), dtype="<i2",
        ).astype(np.float64)
    return samples, rate


def _rms_db(samples: np.ndarray) -> float:
    rms = np.sqrt(np.mean(samples ** 2))
    return float(20 * np.log10(rms / 32767))


class LiveAudioProcessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_loudness_normalization_equalizes_quiet_and_loud_speech(self) -> None:
        quiet = self.directory / "quiet.wav"
        loud = self.directory / "loud.wav"
        _write_tone(quiet, 0.03)
        _write_tone(loud, 0.3)

        normalize_wav_loudness(quiet)
        normalize_wav_loudness(loud)

        quiet_pcm, _ = _read_pcm(quiet)
        loud_pcm, _ = _read_pcm(loud)
        self.assertLess(abs(_rms_db(quiet_pcm) - _rms_db(loud_pcm)), 0.5)
        self.assertLessEqual(np.max(np.abs(quiet_pcm)), 32767)
        self.assertLessEqual(np.max(np.abs(loud_pcm)), 32767)

    def test_merge_exports_one_normalized_24khz_mono_wav(self) -> None:
        first = self.directory / "seg_0000.wav"
        second = self.directory / "seg_0001.wav"
        _write_tone(first, 0.03, sample_rate=16000)
        _write_tone(second, 0.3, sample_rate=24000)
        session = {
            "dir": str(self.directory),
            "segments": [
                {"index": 0, "source": "live", "audio_filename": first.name},
                {"index": 1, "source": "tts", "audio_filename": second.name},
            ],
        }

        filename = _merge_live_audio(session)

        self.assertEqual(filename, "final.wav")
        merged, rate = _read_pcm(self.directory / filename)
        self.assertEqual(rate, 24000)
        self.assertAlmostEqual(len(merged) / rate, 4.0, places=2)
        first_pcm, _ = _read_pcm(first)
        second_pcm, _ = _read_pcm(second)
        self.assertLess(abs(_rms_db(first_pcm) - _rms_db(second_pcm)), 0.5)

    def test_preview_normalizes_legacy_segment_before_playback(self) -> None:
        session_id = "legacy-session"
        session_dir = self.directory / "live_studio" / session_id
        session_dir.mkdir(parents=True)
        segment_path = session_dir / "seg_0000.wav"
        _write_tone(segment_path, 0.03)
        metadata = {
            "session_id": session_id,
            "segments": [{"index": 0, "source": "tts", "status": "generated"}],
        }
        (session_dir / "meta.json").write_text(
            json.dumps(metadata), encoding="utf-8",
        )
        before, _ = _read_pcm(segment_path)

        _ensure_live_preview_normalized(
            session_id,
            segment_path.name,
            segment_path,
            {},
            self.directory,
        )

        after, _ = _read_pcm(segment_path)
        self.assertGreater(_rms_db(after), _rms_db(before) + 10)
        saved = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
        self.assertTrue(saved["segments"][0]["loudness_normalized"])


class LongPauseDetectionTests(unittest.TestCase):
    """句内长停顿只检测、压缩必须由用户确认后调用。"""

    rate = 24000

    def _tone(self, seconds: float = 1.0) -> np.ndarray:
        positions = np.arange(int(self.rate * seconds), dtype=np.float32) / self.rate
        return (0.2 * np.sin(2 * np.pi * 220 * positions)).astype(np.float32)

    def test_detects_internal_silence_over_threshold(self):
        audio = np.concatenate([
            self._tone(), np.zeros(self.rate * 3, dtype=np.float32), self._tone(),
        ])
        regions = detect_long_silences(audio, self.rate)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["duration_ms"], 3000)
        self.assertAlmostEqual(regions[0]["start_ms"], 1000, delta=40)

    def test_ignores_short_and_edge_silence(self):
        short = np.concatenate([
            self._tone(), np.zeros(int(self.rate * 0.6), dtype=np.float32), self._tone(),
        ])
        self.assertEqual(detect_long_silences(short, self.rate), [])
        padded = np.concatenate([
            np.zeros(self.rate, dtype=np.float32),
            self._tone(),
            np.zeros(self.rate * 2, dtype=np.float32),
        ])
        self.assertEqual(detect_long_silences(padded, self.rate), [])

    def test_compress_caps_to_target_with_room_tone(self):
        audio = np.concatenate([
            self._tone(), np.zeros(self.rate * 3, dtype=np.float32), self._tone(),
        ])
        merged, regions = compress_long_silences(audio, self.rate)
        self.assertEqual(len(regions), 1)
        self.assertAlmostEqual(len(merged) / self.rate, 2.5, delta=0.05)
        self.assertEqual(detect_long_silences(merged, self.rate), [])
        mid = merged[int(self.rate * 1.1):int(self.rate * 1.4)]
        floor = float(np.sqrt(np.mean(mid ** 2)))
        self.assertGreater(floor, 0.0)
        self.assertLess(floor, 0.002)


if __name__ == "__main__":
    unittest.main()
