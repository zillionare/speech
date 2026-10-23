"""Mix plan + render: pauses, overlay ducking and timeline extension."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from tts_service.mixer import (
    DEFAULT_SAMPLE_RATE,
    build_mix_plan,
    duck_envelope,
    render_mix,
    write_mix_wav,
)

RATE = DEFAULT_SAMPLE_RATE


def _write_tone(path: Path, seconds: float, amplitude: float = 0.5, freq: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(seconds * RATE))
    t = np.arange(frames) / RATE
    audio = (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), audio, RATE, subtype="PCM_16")


class MixPlanTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        _write_tone(self.tmpdir / "seg_0000.wav", 1.0)
        _write_tone(self.tmpdir / "seg_0001.wav", 1.0)
        _write_tone(self.tmpdir / "ov.wav", 0.3, amplitude=0.05, freq=220.0)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pauses_only_apply_between_segments_with_audio(self):
        plan = build_mix_plan(self.tmpdir, [
            {"index": 0, "audio_filename": "seg_0000.wav", "pause_before_ms": 0},
            {"index": 1, "audio_filename": "seg_0001.wav", "pause_before_ms": 500},
        ])
        self.assertEqual(len(plan.segments), 2)
        self.assertAlmostEqual(plan.segments[1].start_seconds, 1.5, places=3)
        self.assertAlmostEqual(plan.total_seconds, 2.5, places=3)

    def test_missing_audio_is_skipped_without_consuming_its_pause(self):
        plan = build_mix_plan(self.tmpdir, [
            {"index": 0, "audio_filename": "seg_0000.wav", "pause_before_ms": 0},
            {"index": 1, "audio_filename": "missing.wav", "pause_before_ms": 800},
            {"index": 2, "audio_filename": "seg_0001.wav", "pause_before_ms": 500},
        ])
        self.assertEqual([segment.index for segment in plan.segments], [0, 2])
        self.assertAlmostEqual(plan.segments[1].start_seconds, 1.5, places=3)

    def test_overlay_extends_the_segment_and_shifts_the_next_start(self):
        plan = build_mix_plan(self.tmpdir, [
            {"index": 0, "audio_filename": "seg_0000.wav", "pause_before_ms": 0,
             "overlays": [{"file": "ov.wav", "offset_ms": 800, "duration_ms": 600}]},
            {"index": 1, "audio_filename": "seg_0001.wav", "pause_before_ms": 500},
        ])
        self.assertAlmostEqual(plan.segments[0].duration_seconds, 1.4, places=3)
        self.assertAlmostEqual(plan.segments[1].start_seconds, 1.9, places=3)
        self.assertAlmostEqual(plan.total_seconds, 2.9, places=3)

    def test_overlay_without_duration_falls_back_to_file_length(self):
        plan = build_mix_plan(self.tmpdir, [
            {"index": 0, "audio_filename": "seg_0000.wav",
             "overlays": [{"file": "ov.wav", "offset_ms": 0}]},
        ])
        self.assertAlmostEqual(plan.segments[0].overlays[0].duration_ms, 300, delta=5)


class DuckEnvelopeTests(unittest.TestCase):
    def test_full_duck_inside_the_interval_and_unity_outside(self):
        envelope = duck_envelope(
            RATE, RATE, [(int(0.4 * RATE), int(0.3 * RATE), -12.0)],
            ramp_down_ms=0, ramp_up_ms=0,
        )
        self.assertAlmostEqual(float(envelope[100]), 1.0, places=4)
        self.assertAlmostEqual(float(envelope[int(0.5 * RATE)]), 10 ** (-12 / 20), places=4)
        self.assertAlmostEqual(float(envelope[-1]), 1.0, places=4)

    def test_ramps_reach_the_duck_level_after_the_attack(self):
        envelope = duck_envelope(
            RATE, RATE, [(int(0.4 * RATE), int(0.3 * RATE), -12.0)],
            ramp_down_ms=80, ramp_up_ms=250,
        )
        self.assertAlmostEqual(float(envelope[int(0.30 * RATE)]), 1.0, delta=0.02)
        self.assertLess(float(envelope[int(0.39 * RATE)]), 0.5)
        self.assertLess(float(envelope[int(0.43 * RATE)]), 0.4)
        self.assertGreater(float(envelope[int(0.96 * RATE)]), 0.9)


class RenderMixTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        _write_tone(self.tmpdir / "seg_0000.wav", 1.0, amplitude=0.5)
        _write_tone(self.tmpdir / "ov.wav", 0.3, amplitude=0.02, freq=220.0)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _plan(self, overlays=None):
        return build_mix_plan(self.tmpdir, [
            {"index": 0, "audio_filename": "seg_0000.wav", "overlays": overlays or []},
        ])

    def test_without_overlay_the_mix_is_the_speech(self):
        plan = self._plan()
        mix = render_mix(plan, self.tmpdir)
        self.assertEqual(mix.size, RATE)
        self.assertAlmostEqual(float(np.max(np.abs(mix))), 0.5, delta=0.01)

    def test_ai_is_ducked_while_the_human_overlay_plays(self):
        plan = self._plan([{"file": "ov.wav", "offset_ms": 400, "duration_ms": 300}])
        mix = render_mix(plan, self.tmpdir)
        before = float(np.max(np.abs(mix[int(0.1 * RATE):int(0.3 * RATE)])))
        during = float(np.max(np.abs(mix[int(0.45 * RATE):int(0.65 * RATE)])))
        after = float(np.max(np.abs(mix[int(0.95 * RATE):])))
        self.assertAlmostEqual(before, 0.5, delta=0.02)
        # 0.5 * 0.251 + overlay 0.02, well below the un-ducked level.
        self.assertLess(during, 0.2)
        self.assertAlmostEqual(after, 0.5, delta=0.02)

    def test_write_mix_wav_writes_a_pcm16_file_with_the_planned_duration(self):
        plan = self._plan([{"file": "ov.wav", "offset_ms": 400, "duration_ms": 300}])
        target = self.tmpdir / "final.wav"
        duration = write_mix_wav(plan, self.tmpdir, target)
        self.assertAlmostEqual(duration, 1.0, places=3)
        info = sf.info(str(target))
        self.assertEqual(info.samplerate, RATE)
        self.assertEqual(info.channels, 1)
        self.assertTrue(math.isclose(info.frames / info.samplerate, 1.0, abs_tol=0.01))


if __name__ == "__main__":
    unittest.main()
