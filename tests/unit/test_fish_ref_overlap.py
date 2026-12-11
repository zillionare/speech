"""Fish Drama 3 的参考转写稿不能与本次台词重叠。

线上事故：新建的在线演播「on-the-end-of-the-year」，第一句本应是
「欢迎收听本期的《量化好声音》，我是宽粉。」（20 字，约 3 秒），实际输出
9.4 秒，内容来自上一期 prism-insight。

根因：宽粉的参考音频转写稿（`voices/宽粉.txt`）正好以这句开场白开头。
Drama 3 把 `ref_text` 当成「已经说过的上文」，念完参考稿再念台词。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tts_service.engines.fish_drama import _strip_overlap  # noqa: E402

REF = (
    "欢迎收听本期的《量化好声音》，我是宽粉。"
    "今天我们的选题是：大语言模型和 Agent 进入量化交易领域快两年了，"
    "到底走到了哪一步？"
)


class StripOverlapTests(unittest.TestCase):
    def test_removes_sentence_covered_by_spoken_text(self):
        spoken = "欢迎收听本期的《量化好声音》，我是宽粉。"
        self.assertEqual(
            _strip_overlap(REF, spoken),
            "今天我们的选题是：大语言模型和 Agent 进入量化交易领域快两年了，到底走到了哪一步？",
        )

    def test_leaves_ref_untouched_without_overlap(self):
        self.assertEqual(_strip_overlap(REF, "大家好，我是 Aaron。"), REF)

    def test_removes_partial_sentence_overlap(self):
        # 台词只是参考稿第一句的一部分：仍然要整句去掉，避免续读。
        out = _strip_overlap(REF, "欢迎收听本期的《量化好声音》，")
        self.assertTrue(out.startswith("今天我们的选题是"))
        self.assertNotIn("欢迎收听", out)

    def test_ignores_punctuation_differences(self):
        spoken = "欢迎收听本期的量化好声音,我是宽粉"
        self.assertTrue(_strip_overlap(REF, spoken).startswith("今天我们的选题是"))

    def test_empty_inputs_are_safe(self):
        self.assertEqual(_strip_overlap(REF, ""), REF)
        self.assertEqual(_strip_overlap("", "你好"), "")

    def test_returns_ref_when_everything_is_covered(self):
        # 台词覆盖整份参考稿：去完为空，回退到原文（让模型自行处理）。
        self.assertEqual(_strip_overlap(REF, REF), REF)


if __name__ == "__main__":
    unittest.main()
