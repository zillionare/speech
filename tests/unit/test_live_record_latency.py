"""真人录音的收段延迟与尾部静音。

线上反馈：ASR 要等真人不说话很久才出结果，导致录音末尾录进一长段静默。
根因有三层：

1. 分块大小 4 秒——说到一半也要等满 4 秒才有识别结果；
2. 收段依赖静音判定，而这段静音会跟着 PCM 一起写进成品；
3. 静音 flush 时把余量补零到整块，零填充反而拖慢识别。

修复：说话中按 1.5 秒小块转写、静音 400ms 立刻 flush（不补零）、
录音落盘前裁掉首尾静音。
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


def _pcm(speech_s: float, lead_s: float, tail_s: float, rate: int = 16000) -> bytes:
    """合成「静音 + 正弦语音 + 静音」的 PCM16 单声道。"""
    speech = (np.sin(np.linspace(0, 440 * np.pi, int(rate * speech_s))) * 0.5 * 32767).astype(np.int16)
    silence = np.zeros(int(rate * (lead_s + tail_s)), dtype=np.int16)
    lead = np.zeros(int(rate * lead_s), dtype=np.int16)
    tail = np.zeros(int(rate * tail_s), dtype=np.int16)
    assert silence.size == lead.size + tail.size
    return np.concatenate([lead, speech, tail]).tobytes()


class TrimPcmSilenceTests(unittest.TestCase):
    def test_trims_leading_and_trailing_silence(self):
        pcm = _pcm(speech_s=2.0, lead_s=0.5, tail_s=1.5)
        out = _trim_pcm_silence(pcm)
        before = len(pcm) // 2
        after = len(out) // 2
        # 2 秒语音 + 两侧各 150ms 保留 = 2.3 秒左右
        self.assertAlmostEqual(after / 16000, 2.3, delta=0.15)
        self.assertLess(after, before * 0.6)

    def test_keeps_small_margin_for_natural_tail(self):
        pcm = _pcm(speech_s=1.0, lead_s=0.0, tail_s=0.0)
        out = _trim_pcm_silence(pcm)
        self.assertGreaterEqual(len(out) // 2, int(16000 * 1.0))

    def test_all_silence_is_returned_unchanged(self):
        silence = b"\x00\x00" * 16000
        self.assertEqual(_trim_pcm_silence(silence), silence)

    def test_empty_input(self):
        self.assertEqual(_trim_pcm_silence(b""), b"")


class AsrLatencyConfigTests(unittest.TestCase):
    def test_live_chunk_is_shorter_than_full_chunk(self):
        """说话中的小块必须明显短于 4 秒整块，否则识别延迟没有改善。"""
        source = Path(ROOT / "tts_service/server.py").read_text(encoding="utf-8")
        self.assertIn("asr_live_chunk_bytes", source)
        self.assertIn("16000 * 2 * 1.5", source)
        # 静音 flush 不再补零：零填充会让 ASR 把静音当语音开头。
        self.assertNotIn(
            'padded = remainder + b"\\x00" * (asr_chunk_bytes - len(remainder))\n                                await asr_queue.put((\n                                    cur, record_state["generation"], padded',
            source,
        )


if __name__ == "__main__":
    unittest.main()
