"""Integration tests for ST-LP-008: EndDetector.

All tests call EndDetector methods (update_vad, update_asr, on_speech_start,
on_speech_end, reset) and import LCS/alignment from production code.
No test reimplements LCS or the trigger state machine.
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tts_service.live.end_detector import (
    EndDetector, normalize_text, compute_alignment_ratio,
    is_filler_text, longest_common_subsequence_length, should_auto_complete,
    tail_completion_ratio,
)


class NormalizeTextTests(unittest.TestCase):

    def test_strips_whitespace(self):
        self.assertEqual(normalize_text("  hello world  "), "helloworld")

    def test_removes_punctuation(self):
        result = normalize_text("你好，世界！")
        self.assertNotIn("，", result)
        self.assertNotIn("！", result)

    def test_lowercases(self):
        self.assertEqual(normalize_text("Hello WORLD"), "helloworld")


class FillerTextTests(unittest.TestCase):
    """静音时 ASR 常输出纯语气词，应被识别并丢弃。"""

    def test_repeated_filler_is_filler(self):
        self.assertTrue(is_filler_text("嗯嗯嗯"))
        self.assertTrue(is_filler_text("嗯。嗯！嗯……"))
        self.assertTrue(is_filler_text("呃 额 啊"))

    def test_empty_is_filler(self):
        self.assertTrue(is_filler_text(""))
        self.assertTrue(is_filler_text("   "))

    def test_real_speech_is_not_filler(self):
        self.assertFalse(is_filler_text("大家好"))
        self.assertFalse(is_filler_text("嗯，大家好"))
        self.assertFalse(is_filler_text("coding"))

    def test_punctuation_only_is_filler(self):
        self.assertTrue(is_filler_text("。。。"))


class LCSTests(unittest.TestCase):
    """Call the production LCS function, don't reimplement."""

    def test_identical_strings(self):
        self.assertEqual(longest_common_subsequence_length("abc", "abc"), 3)

    def test_no_common(self):
        self.assertEqual(longest_common_subsequence_length("abc", "xyz"), 0)

    def test_subsequence(self):
        self.assertEqual(longest_common_subsequence_length("ace", "abcde"), 3)

    def test_empty_string(self):
        self.assertEqual(longest_common_subsequence_length("", "abc"), 0)
        self.assertEqual(longest_common_subsequence_length("abc", ""), 0)


class AlignmentRatioTests(unittest.TestCase):
    """Call compute_alignment_ratio, don't reimplement."""

    def test_exact_match(self):
        ratio = compute_alignment_ratio("今天我们聊聊", "今天我们聊聊")
        self.assertAlmostEqual(ratio, 1.0, places=2)

    def test_partial_match(self):
        ratio = compute_alignment_ratio("今天我们", "今天我们聊聊")
        self.assertGreater(ratio, 0.5)
        self.assertLess(ratio, 0.7)

    def test_no_match(self):
        ratio = compute_alignment_ratio("xyz", "abc")
        self.assertEqual(ratio, 0.0)

    def test_unrelated_but_equal_length_not_full_match(self):
        """Equal length but different content should NOT give ratio=1.0"""
        ratio = compute_alignment_ratio("你好世界", "世界你好")
        self.assertLess(ratio, 1.0)

    def test_empty_target(self):
        ratio = compute_alignment_ratio("hello", "")
        self.assertEqual(ratio, 0.0)


class EndDetectorTriggerTests(unittest.TestCase):
    """Call update_asr / update_vad on real EndDetector instances."""

    def test_end_near_triggered(self):
        det = EndDetector("今天我们聊聊人工智能", end_near_threshold=0.8, debounce_ms=0)
        det.on_speech_start()
        trigger = det.update_asr("今天我们聊聊人工智能")
        self.assertEqual(trigger, "end_near")

    def test_end_near_not_triggered_below_threshold(self):
        det = EndDetector("今天我们聊聊人工智能的发展趋势", end_near_threshold=0.85, debounce_ms=0)
        det.on_speech_start()
        trigger = det.update_asr("今天我们")
        self.assertIsNone(trigger)

    def test_end_triggered_by_alignment_and_silence(self):
        det = EndDetector("今天我们聊聊", end_alignment_threshold=0.95,
                          end_silence_ms=100, debounce_ms=0)
        det.on_speech_start()
        det.update_asr("今天我们聊聊")  # triggers end_near first
        # accumulate silence
        for _ in range(10):
            det.update_vad(-60.0, frame_ms=20)  # 200ms total
        trigger = det.update_asr("今天我们聊聊")
        self.assertEqual(trigger, "end")

    def test_end_triggered_by_silence_alone(self):
        det = EndDetector("今天我们聊聊", silence_only_end_ms=200, debounce_ms=0)
        det.on_speech_start()
        det.update_asr("今天")  # low alignment, no trigger
        # accumulate enough silence
        for _ in range(15):
            det.update_vad(-60.0, frame_ms=20)  # 300ms
        trigger = det.update_asr("今天")
        self.assertEqual(trigger, "end")

    def test_user_skipped_after_long_silence(self):
        det = EndDetector("今天我们聊聊", force_end_silence_ms=500, debounce_ms=0)
        det.on_speech_start()
        # accumulate very long silence
        for _ in range(30):
            det.update_vad(-60.0, frame_ms=20)  # 600ms
        trigger = det.update_asr("x")
        self.assertEqual(trigger, "user_skipped")

    def test_end_near_only_triggers_once(self):
        det = EndDetector("今天我们聊聊", end_near_threshold=0.8, debounce_ms=0)
        det.on_speech_start()
        t1 = det.update_asr("今天我们聊聊")
        self.assertEqual(t1, "end_near")
        t2 = det.update_asr("今天我们聊聊")
        self.assertIsNone(t2)


class EndDetectorVADTests(unittest.TestCase):
    """Call update_vad on real EndDetector."""

    def test_silence_increases_counter(self):
        det = EndDetector("test", silence_db_threshold=-45.0)
        det.on_speech_start()
        initial = det.silence_ms
        det.update_vad(-60.0, frame_ms=20)
        self.assertGreater(det.silence_ms, initial)

    def test_speech_resets_counter(self):
        det = EndDetector("test", silence_db_threshold=-45.0)
        det.silence_ms = 500
        det.update_vad(-20.0, frame_ms=20)
        self.assertEqual(det.silence_ms, 0)

    def test_on_speech_start_sets_speaking(self):
        det = EndDetector("test")
        det.on_speech_start()
        self.assertTrue(det.is_speaking)

    def test_on_speech_end_clears_speaking(self):
        det = EndDetector("test")
        det.on_speech_start()
        det.on_speech_end()
        self.assertFalse(det.is_speaking)


class EndDetectorDebounceTests(unittest.TestCase):

    def test_debounce_prevents_duplicate_trigger(self):
        det = EndDetector("今天我们聊聊", debounce_ms=200)
        det.on_speech_start()
        t1 = det.update_asr("今天我们聊聊")
        self.assertIsNotNone(t1)
        t2 = det.update_asr("今天我们聊聊")
        self.assertIsNone(t2)

    def test_trigger_after_debounce_window(self):
        """After debounce window, trigger fires again (after reset)."""
        det = EndDetector("今天我们聊聊", debounce_ms=100)
        det.on_speech_start()
        det.update_asr("今天我们聊聊")  # triggers end_near
        # Reset to simulate a new segment - clears debounce state cleanly
        det.reset()
        det.on_speech_start()
        t = det.update_asr("今天我们聊聊")
        self.assertEqual(t, "end_near")


class EndDetectorVADAutoTriggerTests(unittest.TestCase):
    """Verify update_vad() automatically calls on_speech_start/on_speech_end."""

    def test_loud_frame_triggers_speech_start(self):
        det = EndDetector("test", silence_db_threshold=-45.0)
        self.assertFalse(det.is_speaking)
        det.update_vad(-20.0, frame_ms=20)  # loud frame
        self.assertTrue(det.is_speaking)

    def test_silent_frames_trigger_speech_end(self):
        det = EndDetector("test", silence_db_threshold=-45.0)
        det.update_vad(-20.0, frame_ms=20)  # speech starts
        self.assertTrue(det.is_speaking)
        # Accumulate silence beyond the 50ms threshold
        for _ in range(5):
            det.update_vad(-60.0, frame_ms=20)
        self.assertFalse(det.is_speaking)


class EndDetectorResetTests(unittest.TestCase):

    def test_reset_clears_all_state(self):
        det = EndDetector("今天我们聊聊", debounce_ms=0)
        det.on_speech_start()
        det.update_asr("今天我们聊聊")  # triggers end_near
        det.update_vad(-60.0, frame_ms=20)
        det.reset()
        self.assertEqual(det.silence_ms, 0)
        self.assertFalse(det.is_speaking)
        self.assertEqual(det.alignment_ratio, 0.0)
        self.assertIsNone(det.last_trigger)
        self.assertFalse(det._end_near_triggered)


class EndDetectorFullFlowTests(unittest.TestCase):

    def test_speaker_finishes_segment(self):
        target = "今天我们聊聊人工智能的发展"
        det = EndDetector(target, end_near_threshold=0.75,
                          end_alignment_threshold=0.95,
                          end_silence_ms=100, debounce_ms=0)
        # Speaker starts talking
        det.update_vad(-20.0, frame_ms=20)
        self.assertTrue(det.is_speaking)

        # ASR gradually recognizes
        self.assertIsNone(det.update_asr("今天我们"))
        self.assertEqual(det.update_asr("今天我们聊聊人工智能"), "end_near")
        self.assertIsNone(det.update_asr("今天我们聊聊人工智能的发展"))

        # Speaker pauses
        for _ in range(10):
            det.update_vad(-55.0, frame_ms=20)
        self.assertEqual(det.update_asr("今天我们聊聊人工智能的发展"), "end")


class EndDetectorEdgeCaseTests(unittest.TestCase):

    def test_empty_target_text(self):
        det = EndDetector("", debounce_ms=0)
        det.on_speech_start()
        result = det.update_asr("anything")
        # Empty target -> ratio 0 -> no trigger unless silence
        self.assertIsNone(result)

    def test_punctuation_only_target(self):
        det = EndDetector("，。！", debounce_ms=0)
        det.on_speech_start()
        # Normalized target is empty -> ratio 0
        result = det.update_asr("你好")
        self.assertIsNone(result)


class AutoCompleteTests(unittest.TestCase):
    """演播自动收段：说完 90% 后静音 0.9s 即可进入下一段。

    回归用例来自真实故障：真人录完整段、识别率停在 93%，但 ASR 漏掉
    句尾语气词，token 数永远差一两个，旧规则下永不收段。
    """

    def test_full_tokens_closes_immediately(self):
        # 原快速路径：token 齐全且对齐 ≥85%，不需要等静音。
        self.assertTrue(should_auto_complete(0.93, 10, 10, 0))
        self.assertTrue(should_auto_complete(0.85, 10, 10, 0))

    def test_93_percent_after_one_second_silence_closes(self):
        # ASR 少最后一个词（9/10 tokens）却已对齐 93%：静音兜底收段。
        self.assertTrue(should_auto_complete(0.93, 9, 10, 1000))
        self.assertTrue(should_auto_complete(0.90, 9, 10, 900))

    def test_93_percent_while_still_speaking_does_not_close(self):
        self.assertFalse(should_auto_complete(0.93, 9, 10, 400))

    def test_low_alignment_never_closes_even_after_long_silence(self):
        self.assertFalse(should_auto_complete(0.60, 6, 10, 5000))
        self.assertFalse(should_auto_complete(0.89, 9, 10, 5000))

    def test_full_tokens_closes_at_fast_path_threshold(self):
        # token 齐全且对齐达到 85%：立即收段，不必等静音。
        self.assertFalse(should_auto_complete(0.84, 10, 10, 5000))
        self.assertTrue(should_auto_complete(0.85, 10, 10, 0))

    def test_long_take_needs_the_ending(self):
        """长段落只说到一半、中途换气时，不许因为对齐率高就收段。"""
        # 结尾还没说到（tail=0.3）：换气 1.5 秒也不收。
        self.assertFalse(should_auto_complete(0.97, 60, 62, 1500, tail_ratio=0.3))
        # 结尾说到了：正常收段。
        self.assertTrue(should_auto_complete(0.97, 60, 62, 1000, tail_ratio=0.95))

    def test_missing_tail_still_closes_after_long_silence(self):
        """ASR 把结尾吞了：安静够久仍要收段，不能卡死在 9x%。"""
        self.assertFalse(should_auto_complete(0.97, 60, 62, 1500, tail_ratio=0.3))
        self.assertTrue(should_auto_complete(0.97, 60, 62, 3000, tail_ratio=0.3))

    def test_tail_ratio_tracks_the_ending_only(self):
        target = "第一句讲背景。第二句讲方法。第三句讲结论和下一步计划。"
        # 只说了前半段：整体对齐不低，但结尾覆盖率很低。
        partial = "第一句讲背景第二句讲方法"
        self.assertLess(tail_completion_ratio(partial, target), 0.5)
        # 说完整段：结尾覆盖率接近 1。
        self.assertGreater(tail_completion_ratio(target, target), 0.99)
        # 空文本不会崩，也不会误判完成。
        self.assertEqual(tail_completion_ratio("", target), 0.0)


class SlidingWindowTailTests(unittest.TestCase):
    """结尾判定用固定滑动窗口，长文与短文同一把尺子。

    事故背景：115 字的段落，ASR 识别到 85% 时 tail_ratio 仍只有 0.18
    （旧实现按目标长度的 15% 取窗口，窗口随长度放大），收段一路退到
    3 秒强制静音，用户听感是「说完很久才停」。
    """

    LONG = (
        "没错，一代大师谢幕，让人唏嘘。而把视线转回咱们代码和硅片驱动的量化世界里，"
        "你会发现，刚刚过去的第四季度——从 9 月到 12 月上旬这短短九十多天——"
        "同样划出了一道无比锋利的分水岭。"
    )
    SHORT = "如果要我提炼，脑子里跳出来的就是四个字：祛魅与重构。"

    def test_long_take_tail_rises_once_ending_is_spoken(self):
        from tts_service.live.end_detector import tail_completion_ratio

        # 只说到 85%：结尾窗口还没被覆盖。
        early = tail_completion_ratio(self.LONG[: int(len(self.LONG) * 0.85)], self.LONG)
        # 说到 95%：结尾已经读到。
        late = tail_completion_ratio(self.LONG[: int(len(self.LONG) * 0.95)], self.LONG)
        self.assertLess(early, 0.5)
        self.assertGreaterEqual(late, 0.6)

    def test_long_take_closes_after_600ms_once_ending_spoken(self):
        from tts_service.live.end_detector import (
            compute_alignment_ratio, should_auto_complete, tail_completion_ratio, tokenize_text,
        )

        target_tokens = len(tokenize_text(self.LONG))
        spoken = self.LONG[: int(len(self.LONG) * 0.95)]
        ratio = compute_alignment_ratio(spoken, self.LONG)
        tail = tail_completion_ratio(spoken, self.LONG)
        self.assertTrue(should_auto_complete(ratio, len(tokenize_text(spoken)), target_tokens, 600, tail))

    def test_long_take_does_not_close_midway(self):
        from tts_service.live.end_detector import (
            compute_alignment_ratio, should_auto_complete, tail_completion_ratio, tokenize_text,
        )

        target_tokens = len(tokenize_text(self.LONG))
        for fraction in (0.5, 0.7, 0.85):
            spoken = self.LONG[: int(len(self.LONG) * fraction)]
            ratio = compute_alignment_ratio(spoken, self.LONG)
            tail = tail_completion_ratio(spoken, self.LONG)
            self.assertFalse(
                should_auto_complete(ratio, len(tokenize_text(spoken)), target_tokens, 600, tail),
                f"{fraction:.0%} 就说完了？",
            )

    def test_short_target_requires_the_full_window(self):
        """短目标不能用 0.6 放行：10 个字只读到 6 个不算说完。"""
        from tts_service.live.end_detector import (
            compute_alignment_ratio, should_auto_complete, tail_completion_ratio, tokenize_text,
        )

        target = "今天我们来聊三个重要的话题"
        total = len(tokenize_text(target))
        for cut in range(total - 1, 0, -1):
            spoken = target[:cut]
            ratio = compute_alignment_ratio(spoken, target)
            tail = tail_completion_ratio(spoken, target)
            # 用常规静音阈值（600ms）：3 秒强制兜底是另一条已知路径，
            # 语义是「识别已到 90% 且安静够久」，不属于本条要测的场景。
            self.assertFalse(
                should_auto_complete(ratio, len(tokenize_text(spoken)), total, 600, tail),
                f"短目标读到 {cut}/{total} 就收段了",
            )
        # 读全才收。
        self.assertTrue(
            should_auto_complete(1.0, total, total, 600, 1.0),
        )

    def test_short_target_ignores_forced_silence_fallback(self):
        """短目标即使安静 3 秒也不走强制兜底：12/13 可能只是最后一个词没说清。"""
        from tts_service.live.end_detector import should_auto_complete

        # 13 个 token 的短目标，读到 12 个、安静 3 秒：仍不收。
        self.assertFalse(should_auto_complete(0.92, 12, 13, 3000, 0.90))
        # 长目标同样条件下走兜底（防止 ASR 漏结尾卡死）。
        self.assertTrue(should_auto_complete(0.97, 60, 76, 3000, 0.30))

    def test_mid_sentence_never_closes_on_short_target(self):
        """读到第 6 个字（窗口 60%）但整句只对齐 46%，不能收段。"""
        from tts_service.live.end_detector import (
            compute_alignment_ratio, should_auto_complete, tail_completion_ratio,
        )

        target = "今天我们来聊三个重要的话题"
        spoken = target[:6]
        ratio = compute_alignment_ratio(spoken, target)
        tail = tail_completion_ratio(spoken, target)
        self.assertAlmostEqual(tail, 0.30, places=2)
        self.assertFalse(should_auto_complete(ratio, 6, 13, 600, tail))

    def test_window_is_fixed_regardless_of_target_length(self):
        from tts_service.live import end_detector

        self.assertEqual(end_detector.TAIL_WINDOW_TOKENS, 10)
        # 长文本整句说完必然覆盖窗口。
        self.assertGreaterEqual(
            end_detector.tail_completion_ratio(self.LONG, self.LONG), 0.99,
        )
        self.assertGreaterEqual(
            end_detector.tail_completion_ratio(self.SHORT, self.SHORT), 0.99,
        )


if __name__ == "__main__":
    unittest.main()
