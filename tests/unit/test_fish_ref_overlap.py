"""Fish Drama 3 的 ref_text 不能与台词重叠。

线上事故：新建的在线演播「on-the-end-of-the-year」，第一句本应是
「欢迎收听本期的《量化好声音》，我是宽粉。」（20 字，约 3 秒），实际输出
9.4 秒，内容来自上一期 prism-insight。

根因：宽粉的参考音频转写稿（`voices/宽粉.txt`）正好以这句开场白开头。
Drama 3 把 `ref_text` 当成「已经说过的上文」，念完参考稿才念台词。

实测它不校验 `ref_text` 与参考音频是否逐字一致，只要求非空，因此改用一段
中性转写即可根治，且不需要用户更换参考音频。
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tts_service.engines.fish_drama import NEUTRAL_REF_TEXT, FishDramaRemoteEngine  # noqa: E402


class NeutralRefTextTests(unittest.TestCase):
    def test_neutral_ref_text_is_non_empty(self):
        # Drama 3 对空 ref_text 返回 400，必须有内容。
        self.assertTrue(NEUTRAL_REF_TEXT.strip())

    def test_neutral_ref_text_has_no_typical_opening(self):
        # 若中性文本里出现常见开场白，仍可能与台词重叠触发续读。
        for phrase in ("欢迎收听", "我是宽粉", "大家好"):
            self.assertNotIn(phrase, NEUTRAL_REF_TEXT)

    def test_request_body_uses_neutral_ref_text(self):
        """无论参考稿写什么，发给 Drama 3 的 ref_text 都是中性文本。"""
        source = inspect.getsource(FishDramaRemoteEngine._call_remote)
        self.assertIn('"ref_text": NEUTRAL_REF_TEXT', source)
        self.assertNotIn('"ref_text": ref_text', source)


if __name__ == "__main__":
    unittest.main()
