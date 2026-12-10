"""Text-derived pause plan and beat-by-beat synthesis."""

from __future__ import annotations

import io
import shutil
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tts_service.config import PauseSettings  # noqa: E402
from tts_service.engines.base import GenerationResult, generate_single_with_pauses  # noqa: E402
from tts_service.models import SpeakerResolution  # noqa: E402
from tts_service.pause_plan import (  # noqa: E402
    intra_pauses,
    pause_after_text,
    plan_boundary_pauses,
    split_beats,
    split_sentences,
)


def _wav(
    seconds: float,
    rate: int = 24000,
    tone_seconds: float | None = None,
    gap: tuple[float, float] | None = None,
) -> bytes:
    """WAV with a sine tone, optionally padded with silence on both sides."""
    tone_seconds = seconds if tone_seconds is None else tone_seconds
    audio = np.zeros(int(rate * seconds), dtype=np.float32)
    start = int(rate * (seconds - tone_seconds) / 2)
    frames = int(rate * tone_seconds)
    t = np.arange(frames) / rate
    audio[start:start + frames] = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    if gap is not None:
        gap_start = int(rate * gap[0])
        gap_frames = int(rate * gap[1])
        audio[gap_start:gap_start + gap_frames] = 0.0
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


class SplitBeatsTests(unittest.TestCase):
    def test_splits_on_sentence_endings_and_keeps_punctuation(self):
        self.assertEqual(
            split_beats("你好。今天天气不错！你觉得呢？好……"),
            ["你好。", "今天天气不错！", "你觉得呢？", "好……"],
        )

    def test_long_sentence_is_split_at_clauses(self):
        beats = split_beats("这是一个很长很长的句子，" * 3, max_chars=20)
        self.assertGreater(len(beats), 1)
        self.assertTrue(all(len(beat) <= 20 for beat in beats))
        self.assertTrue(all(beat.endswith("，") for beat in beats))

    def test_short_unpunctuated_text_stays_one_beat(self):
        self.assertEqual(split_beats("人人都想 vibe coding"), ["人人都想 vibe coding"])

    def test_blank_text_has_no_beats(self):
        self.assertEqual(split_beats("   "), [])


class PauseValueTests(unittest.TestCase):
    def setUp(self):
        self.settings = PauseSettings(jitter=0.0)

    def test_punctuation_sets_the_base_pause(self):
        values = [
            pause_after_text("好，", self.settings),
            pause_after_text("好：", self.settings),
            pause_after_text("好；", self.settings),
            pause_after_text("好。", self.settings),
            pause_after_text("好？", self.settings),
            pause_after_text("好…", self.settings),
        ]
        self.assertEqual(values, sorted(values))
        self.assertLess(values[0], values[1])

    def test_colon_gets_its_own_layer_between_comma_and_semicolon(self):
        comma = pause_after_text("好，", self.settings)
        colon = pause_after_text("选题是：", self.settings)
        semicolon = pause_after_text("好；", self.settings)
        self.assertLess(comma, colon)
        self.assertLess(colon, semicolon)

    def test_short_sentence_gets_a_tighter_breath(self):
        self.assertLess(
            pause_after_text("好。", self.settings),
            pause_after_text("今天天气确实很不错。", self.settings),
        )

    def test_style_scales_the_pause(self):
        compact = pause_after_text("今天天气确实很不错。", PauseSettings(style="compact", jitter=0.0))
        natural = pause_after_text("今天天气确实很不错。", PauseSettings(style="natural", jitter=0.0))
        relaxed = pause_after_text("今天天气确实很不错。", PauseSettings(style="relaxed", jitter=0.0))
        self.assertLess(compact, natural)
        self.assertLess(natural, relaxed)

    def test_pause_is_clamped_to_max(self):
        settings = PauseSettings(jitter=0.0, max_ms=200, ellipsis_ms=2000)
        self.assertEqual(pause_after_text("好……", settings), 200)

    def test_jitter_is_deterministic_for_the_same_seed(self):
        settings = PauseSettings()
        first = pause_after_text("今天天气确实很不错。", settings, seed="s1", salt=2)
        second = pause_after_text("今天天气确实很不错。", settings, seed="s1", salt=2)
        self.assertEqual(first, second)


class BoundaryPauseTests(unittest.TestCase):
    def test_first_segment_never_waits(self):
        pauses = plan_boundary_pauses(
            [{"text": "甲。", "speaker": "A"}, {"text": "乙。", "speaker": "A"}],
            PauseSettings(jitter=0.0),
        )
        self.assertEqual(pauses[0], 0)

    def test_speaker_change_waits_at_least_the_speaker_gap(self):
        settings = PauseSettings(jitter=0.0, speaker_change_ms=500, period_ms=100)
        pauses = plan_boundary_pauses(
            [{"text": "甲。", "speaker": "A"}, {"text": "乙。", "speaker": "B"}],
            settings,
        )
        self.assertEqual(pauses[1], 500)

    def test_fixed_style_returns_no_planned_pauses(self):
        pauses = plan_boundary_pauses(
            [{"text": "甲。", "speaker": "A"}, {"text": "乙。", "speaker": "B"}],
            PauseSettings(style="fixed"),
        )
        self.assertEqual(pauses, [0, 0])

    def test_intra_pauses_start_at_zero_and_match_beats(self):
        gaps = intra_pauses(["甲。", "乙。", "丙。"], PauseSettings(jitter=0.0))
        self.assertEqual(len(gaps), 3)
        self.assertEqual(gaps[0], 0.0)
        self.assertTrue(all(gap > 0 for gap in gaps[1:]))


class SentenceSplitTests(unittest.TestCase):
    """整句合成：只按句末切分，句内标点不再单独送进引擎。"""

    def test_clause_punctuation_keeps_the_sentence_whole(self):
        text = "好的，我们开始吧，请大家安静下来听我说完这段话。"
        self.assertEqual(split_sentences(text), [text])

    def test_long_unpunctuated_sentence_is_not_broken_into_phrases(self):
        text = "我们今天的节目想聊一聊人工智能技术在后端服务中的应用场景和未来发展趋势"
        self.assertEqual(split_sentences(text), [text])

    def test_sentence_endings_still_split_and_closers_stay_attached(self):
        text = "他说：“好。”然后走了！你明白吗？"
        self.assertEqual(
            split_sentences(text),
            ["他说：“好。”", "然后走了！", "你明白吗？"],
        )

    def test_number_time_and_domain_do_not_split(self):
        text = "版本 v0.9.1 在 nof1.ai 上跑，比例 3.5，会议定在 10:30 开始。"
        self.assertEqual(split_sentences(text), [text])

    def test_run_on_sentence_is_capped_at_a_clause(self):
        text = "这是一个很长很长的句子，" * 12
        chunks = split_sentences(text, max_chars=60)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 60 for chunk in chunks))
        self.assertEqual("".join(chunks), text)

    def test_pause_plan_only_counts_sentence_boundaries(self):
        texts = split_sentences("甲，乙：丙。丁，戊。")
        gaps = intra_pauses(texts, PauseSettings(jitter=0.0))
        self.assertEqual(len(gaps), 2)
        self.assertEqual(gaps[0], 0.0)
        self.assertGreater(gaps[1], 0)


class PerformanceConfigTests(unittest.TestCase):
    def test_defaults_are_natural(self):
        from tts_service.config import Config

        pauses = Config().performance.pauses
        self.assertEqual(pauses.style, "natural")
        self.assertGreater(pauses.period_ms, pauses.comma_ms)
        self.assertGreater(pauses.colon_ms, pauses.comma_ms)

    def test_nested_yaml_values_are_parsed(self):
        from tts_service.config import Config

        config = Config(performance={"pauses": {
            "style": "relaxed", "period_ms": 500, "jitter": 0,
        }})
        self.assertEqual(config.performance.pauses.style, "relaxed")
        self.assertEqual(config.performance.pauses.period_ms, 500)
        self.assertEqual(config.performance.pauses.jitter, 0)


class _StubEngine:
    """Returns a fixed WAV per call and records the text it was asked for."""

    def __init__(
        self,
        seconds: float = 1.0,
        tone_seconds: float | None = None,
        gap: tuple[float, float] | None = None,
    ):
        self.seconds = seconds
        self.tone_seconds = tone_seconds
        self.gap = gap
        self.calls: list[str] = []

    def generate_single(self, text, voice, output_format="wav", instructions=None, speed=None):
        self.calls.append(text)
        return GenerationResult(
            audio_bytes=_wav(
                self.seconds, tone_seconds=self.tone_seconds, gap=self.gap,
            ),
            output_format="wav",
            generation_seconds=0.01,
            duration_seconds=self.seconds,
            resolved_speakers=[SpeakerResolution(
                requested_name=voice or "default",
                resolved_voice=voice or "default",
                used_default=False,
            )],
        )


class _SpeedStubEngine(_StubEngine):
    """Pretends to be an engine that changes pace natively (IndexTTS)."""

    supports_speed = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.speeds: list[float] = []

    def generate_single(self, text, voice, output_format="wav", instructions=None, speed=None):
        self.speeds.append(speed)
        return super().generate_single(text, voice, output_format, instructions)


class BeatSynthesisTests(unittest.TestCase):
    def test_each_sentence_is_synthesized_and_joined_with_the_planned_pause(self):
        engine = _StubEngine()
        settings = PauseSettings(jitter=0.0, period_ms=300)
        result = generate_single_with_pauses(
            engine, "甲。乙。", voice="A", pause_settings=settings,
        )
        self.assertEqual(engine.calls, ["甲。", "乙。"])
        self.assertEqual(result.segment_count, 2)
        # 2 × 1 s + planned pause for a 2-char sentence (300 ms × 0.7).
        self.assertAlmostEqual(result.duration_seconds, 2.21, places=2)

    def test_engine_padding_is_trimmed_before_joining(self):
        engine = _StubEngine(seconds=1.0, tone_seconds=0.5)
        settings = PauseSettings(jitter=0.0, period_ms=300)
        result = generate_single_with_pauses(
            engine, "甲。乙。", voice="A", pause_settings=settings,
        )
        # 0.5 s tone + 2 × 30 ms margin per clip, plus the planned pause.
        self.assertLess(result.duration_seconds, 2.0)
        self.assertGreater(result.duration_seconds, 1.2)

    def test_single_beat_is_passed_through_unchanged(self):
        engine = _StubEngine()
        result = generate_single_with_pauses(
            engine, "只有一句话。", voice="A",
            pause_settings=PauseSettings(jitter=0.0),
        )
        self.assertEqual(engine.calls, ["只有一句话。"])
        self.assertEqual(result.segment_count, 1)

    def test_inner_punctuation_adds_silence_without_another_engine_call(self):
        # The model already left a 150 ms gap at the comma; the post-processor
        # only extends that gap instead of cutting fresh silence into a word.
        engine = _StubEngine(seconds=1.4, gap=(0.65, 0.15))
        settings = PauseSettings(jitter=0.0, comma_ms=400)
        result = generate_single_with_pauses(
            engine, "甲，乙。", voice="A", pause_settings=settings,
        )
        # 整句一次合成，逗号停顿由后处理插入。
        self.assertEqual(engine.calls, ["甲，乙。"])
        self.assertEqual(result.segment_count, 1)
        self.assertGreater(result.duration_seconds, 1.5)
        self.assertLess(result.duration_seconds, 1.75)

    def test_no_pause_is_cut_into_continuous_speech(self):
        # Without a real gap the comma pause is dropped: cutting silence into
        # running speech is heard as a stutter.
        engine = _StubEngine(seconds=1.0)
        result = generate_single_with_pauses(
            engine, "甲，乙。", voice="A",
            pause_settings=PauseSettings(jitter=0.0, comma_ms=400),
        )
        self.assertEqual(engine.calls, ["甲，乙。"])
        self.assertAlmostEqual(result.duration_seconds, 1.0, places=2)

    def test_fixed_style_uses_one_engine_call(self):
        engine = _StubEngine()
        result = generate_single_with_pauses(
            engine, "甲。乙。", voice="A",
            pause_settings=PauseSettings(style="fixed"),
        )
        self.assertEqual(engine.calls, ["甲。乙。"])
        self.assertEqual(result.segment_count, 1)
        self.assertEqual(result.duration_seconds, 1.0)


class SpeedTests(unittest.TestCase):
    def test_native_engine_receives_the_requested_speed(self):
        engine = _SpeedStubEngine()
        result = generate_single_with_pauses(
            engine, "只有一句话。", voice="A",
            pause_settings=PauseSettings(jitter=0.0), speed=0.75,
        )
        self.assertEqual(engine.speeds, [0.75])
        # 原生变速由模型完成，时长不做二次换算。
        self.assertAlmostEqual(result.duration_seconds, 1.0, places=2)

    def test_speed_is_clamped_to_the_supported_range(self):
        engine = _SpeedStubEngine()
        generate_single_with_pauses(engine, "只有一句话。", voice="A", speed=9.0)
        self.assertEqual(engine.speeds, [2.0])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_non_native_engine_is_time_stretched(self):
        engine = _StubEngine()
        result = generate_single_with_pauses(
            engine, "只有一句话。", voice="A",
            pause_settings=PauseSettings(jitter=0.0), speed=0.5,
        )
        self.assertAlmostEqual(result.duration_seconds, 2.0, places=2)
        audio, rate = sf.read(io.BytesIO(result.audio_bytes), always_2d=True)
        self.assertAlmostEqual(audio.shape[0] / float(rate), 2.0, places=1)


if __name__ == "__main__":
    unittest.main()
