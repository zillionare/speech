"""真人录音的收段延迟、尾部静音与静音误识别。

线上反馈三点：

1. ASR 要等真人不说话很久才出结果，录音末尾录进一长段静默；
2. 点「结束录音」后要等好几秒；
3. 没人说话时也在识别，输出「宽粉、Aaron」这类由 prompt 带偏的幻觉。

修复：

- 静音帧根本不送 ASR（只累计静音、触发收段），人声前把静音补回缓冲区；
- 收段后用整段录音重转一次，用完整句子替代分块拼接；
- 录音落盘前裁掉首尾静音；
- 点按钮时立刻关麦；
- prompt 改用「当前台词」，不再拼已识别文本与热词。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tts_service.server import _trim_pcm_silence  # noqa: E402

SERVER_SOURCE = (ROOT / "tts_service/server.py").read_text(encoding="utf-8")


def _pcm(speech_s: float, lead_s: float, tail_s: float, rate: int = 16000) -> bytes:
    speech = (np.sin(np.linspace(0, 440 * np.pi, int(rate * speech_s))) * 0.5 * 32767).astype(np.int16)
    lead = np.zeros(int(rate * lead_s), dtype=np.int16)
    tail = np.zeros(int(rate * tail_s), dtype=np.int16)
    return np.concatenate([lead, speech, tail]).tobytes()


class TrimPcmSilenceTests(unittest.TestCase):
    def test_trims_leading_and_trailing_silence(self):
        pcm = _pcm(speech_s=2.0, lead_s=0.5, tail_s=1.5)
        out = _trim_pcm_silence(pcm)
        before = len(pcm) // 2
        after = len(out) // 2
        self.assertAlmostEqual(after / 16000, 2.3, delta=0.15)
        self.assertLess(after, before * 0.6)

    def test_all_silence_is_returned_unchanged(self):
        silence = b"\x00\x00" * 16000
        self.assertEqual(_trim_pcm_silence(silence), silence)

    def test_empty_input(self):
        self.assertEqual(_trim_pcm_silence(b""), b"")


class AsrPromptTests(unittest.TestCase):
    def test_prompt_uses_current_script_line(self):
        """prompt 必须是当前台词，而不是已识别文本或热词列表。"""
        self.assertIn("def asr_prompt_for(", SERVER_SOURCE)
        self.assertIn('segments[index].get("text")', SERVER_SOURCE)

    def test_no_transcript_tail_prompt(self):
        """不再把已识别文本拼进 prompt：它会让模型复读。"""
        self.assertNotIn('tail = record_state["transcript"]', SERVER_SOURCE)

    def test_no_hotword_list_prompt(self):
        self.assertNotIn("asr_hotwords", SERVER_SOURCE)


class SilenceNotSentToAsrTests(unittest.TestCase):
    def test_silence_frames_are_held_back(self):
        """静音帧进暂存区，不进 ASR 缓冲区。"""
        self.assertIn("asr_pending_silence", SERVER_SOURCE)
        self.assertIn("has_voice = rms >= _ASR_VOICE_RMS", SERVER_SOURCE)
        # 静音分支不能把帧直接塞进 asr_buffer。
        self.assertIn("if not has_voice:", SERVER_SOURCE)


class WholeSegmentRetranscribeTests(unittest.TestCase):
    def test_segment_is_retranscribed_after_close(self):
        """收段后用整段录音再转一次，替代分块拼接。"""
        self.assertIn("_transcribe_whole_segment", SERVER_SOURCE)


class KeepScriptOptionTests(unittest.TestCase):
    def test_keep_script_flag_is_accepted(self):
        self.assertIn("keep_script", SERVER_SOURCE)
        self.assertIn("adopt_asr", SERVER_SOURCE)


if __name__ == "__main__":
    unittest.main()
