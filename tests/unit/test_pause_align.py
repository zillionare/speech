"""Post-synthesis pause insertion at inner punctuation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tts_service.config import PauseSettings  # noqa: E402
from tts_service.pause_align import (  # noqa: E402
    _search_window,
    has_inner_pause,
    inner_pauses,
    insert_inner_pauses,
)


def _syllables(count: int, *, rate: int = 24000, tone_ms: int = 120, gap_ms: int = 30) -> np.ndarray:
    """Tone bursts separated by a quiet valley, one burst per syllable."""
    tone = int(rate * tone_ms / 1000)
    gap = int(rate * gap_ms / 1000)
    t = np.arange(tone) / rate
    burst = (0.4 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
    silence = np.zeros(gap, dtype=np.float32)
    return np.concatenate([np.concatenate([burst, silence]) for _ in range(count)])


def _burst(rate: int, tone_ms: int = 120) -> np.ndarray:
    t = np.arange(int(rate * tone_ms / 1000)) / rate
    return (0.4 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)


def _sentence_with_comma_gap(rate: int = 24000, pause_ms: int = 150) -> np.ndarray:
    """Ten syllables, a real pause at the comma, then the last syllable."""
    gap = np.zeros(int(rate * 0.03), dtype=np.float32)
    long_gap = np.zeros(int(rate * pause_ms / 1000), dtype=np.float32)
    parts = []
    for _ in range(10):
        parts.extend([_burst(rate), gap])
    parts.extend([long_gap, _burst(rate), gap])
    return np.concatenate(parts)


def _longest_gap(audio: np.ndarray, rate: int) -> tuple[float, float]:
    frame = int(rate * 0.005)
    count = len(audio) // frame
    rms = np.sqrt((audio[: count * frame].reshape(count, frame) ** 2).mean(axis=1))
    quiet = rms < 1e-4
    best = (0.0, 0.0)
    start = None
    for index, value in enumerate(quiet):
        if value and start is None:
            start = index
        elif not value and start is not None:
            length = (index - start) * frame / rate
            if length > best[1]:
                best = (start * frame / rate, length)
            start = None
    if start is not None:
        length = (count - start) * frame / rate
        if length > best[1]:
            best = (start * frame / rate, length)
    return best


class InnerPauseTests(unittest.TestCase):
    def setUp(self):
        self.settings = PauseSettings(jitter=0.0)

    def test_comma_colon_and_ellipsis_are_inner_pauses(self):
        pauses = inner_pauses("选题是：大模型，以及 Agent……然后继续。", self.settings)
        self.assertEqual([item.char for item in pauses], ["：", "，", "…"])

    def test_final_punctuation_is_not_an_inner_pause(self):
        self.assertEqual(inner_pauses("只有一句话。", self.settings), [])
        self.assertFalse(has_inner_pause("只有一句话。", self.settings))

    def test_number_time_and_url_are_not_pause_points(self):
        text = "价格 1,000 元，比例 1:1，详见 https://a.b，然后继续。"
        pauses = inner_pauses(text, self.settings)
        self.assertEqual([item.char for item in pauses], ["，", "，", "，"])

    def test_pause_uses_the_punctuation_layer(self):
        comma = inner_pauses("甲乙，丙丁。", self.settings)[0]
        colon = inner_pauses("甲乙：丙丁。", self.settings)[0]
        self.assertLess(comma.ms, colon.ms)


class InsertPausesTests(unittest.TestCase):
    def setUp(self):
        self.settings = PauseSettings(jitter=0.0, comma_ms=300)
        self.rate = 24000

    def test_pause_extends_the_gap_the_engine_already_left(self):
        # 11 syllables; the comma comes after the 10th and the model left a
        # 180 ms gap there.
        sentence = "一二三四五六七八九十，好。"
        audio = _sentence_with_comma_gap(self.rate, pause_ms=150)
        before = len(audio) / self.rate
        out, inserted = insert_inner_pauses(
            audio, self.rate, sentence, self.settings,
        )
        self.assertEqual(inserted, 1)
        added = len(out) / self.rate - before
        self.assertGreater(added, 0.08)
        self.assertLess(added, 0.22)
        start, length = _longest_gap(out, self.rate)
        self.assertAlmostEqual(start, 1.47, delta=0.05)
        self.assertGreater(length, 0.27)
        self.assertLess(length, 0.36)

    def test_short_closures_are_never_cut(self):
        # Every "valley" is a 30 ms consonant closure inside a syllable: no
        # real gap exists, so nothing may be inserted (this used to cut words
        # and was heard as a stutter).
        sentence = "一二三四五六七八九十，好。"
        audio = _syllables(11, rate=self.rate)
        out, inserted = insert_inner_pauses(
            audio, self.rate, sentence, self.settings,
        )
        self.assertEqual(inserted, 0)
        self.assertEqual(len(out), len(audio))

    def test_noise_inside_a_word_is_not_a_pause(self):
        # A 200 ms unvoiced stretch (the "ts" of "Agents") is quiet relative to
        # the vowel but still speech; it must not receive any silence.
        sentence = "一二三四五，六。"
        rate = self.rate
        gap = np.zeros(int(rate * 0.03), dtype=np.float32)
        noise = (np.random.default_rng(0).normal(0, 0.012, int(rate * 0.2))
                 .astype(np.float32))
        parts = []
        for _ in range(5):
            parts.extend([_burst(rate), gap])
        parts.extend([_burst(rate), gap, noise, _burst(rate), gap])
        result = insert_inner_pauses(
            np.concatenate(parts), rate, sentence, self.settings,
        )
        self.assertEqual(result[1], 0)

    def test_existing_gap_is_not_doubled(self):
        # A real 350 ms gap already covers the 300 ms comma pause.
        sentence = "一二三四五六七八九十，好。"
        audio = _syllables(11, rate=self.rate, gap_ms=350)
        out, inserted = insert_inner_pauses(
            audio, self.rate, sentence, self.settings,
        )
        self.assertEqual(inserted, 0)
        self.assertEqual(len(out), len(audio))

    def test_no_inner_punctuation_returns_the_same_audio(self):
        audio = _syllables(4, rate=self.rate)
        out, inserted = insert_inner_pauses(
            audio, self.rate, "一二三四。", self.settings,
        )
        self.assertEqual(inserted, 0)
        self.assertEqual(len(out), len(audio))

    def test_search_window_follows_the_speaking_rate(self):
        # Slower speech stretches the clip, so the punctuation guess drifts
        # further and the window has to widen; it stays clamped either way.
        self.assertGreater(_search_window(0.8), _search_window(1.0))
        self.assertLess(_search_window(1.3), _search_window(1.0))
        self.assertGreaterEqual(_search_window(3.0), 0.2)
        self.assertLessEqual(_search_window(0.4), 0.8)

    def test_slower_speed_still_extends_the_real_gap(self):
        sentence = "一二三四五六七八九十，好。"
        audio = _sentence_with_comma_gap(self.rate, pause_ms=150)
        out, inserted = insert_inner_pauses(
            audio, self.rate, sentence, self.settings, speed=0.9,
        )
        self.assertEqual(inserted, 1)
        self.assertGreater(len(out), len(audio))


if __name__ == "__main__":
    unittest.main()
