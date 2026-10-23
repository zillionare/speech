"""Markdown 剧本解析：注释丢弃、#/## 作为章节、全角冒号说话人。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _parse(text: str):
    from tts_service.engines.base import parse_script

    return parse_script(text)


def _write_wav(path: Path, seconds: float, rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))


class MarkdownScriptTests(unittest.TestCase):
    def test_leading_html_comment_does_not_turn_script_into_narration(self):
        text = (
            "<!-- Openclaw 的机制说明\n第二行注释 -->\n\n"
            "# 第一章\n\n"
            "Aaron: 大家好。\n\nAaron: 第二段。\n"
        )
        segments, chapters, is_tagged = _parse(text)
        self.assertTrue(is_tagged)
        self.assertEqual([s["speaker"] for s in segments], ["Aaron", "Aaron"])
        self.assertEqual([s["text"] for s in segments], ["大家好。", "第二段。"])
        self.assertEqual(len(chapters), 1)
        self.assertEqual(chapters[0]["title"], "第一章")

    def test_only_top_two_heading_levels_become_chapters(self):
        text = "# 一级\n\nAaron: 甲\n\n### 小标题\n\nAaron: 乙\n\n## 二级\n\nAaron: 丙\n"
        segments, chapters, _ = _parse(text)
        self.assertEqual([c["title"] for c in chapters], ["一级", "二级"])
        self.assertEqual([c["before_index"] for c in chapters], [0, 2])
        # 标题不参与朗读
        self.assertEqual([s["text"] for s in segments], ["甲", "乙", "丙"])

    def test_full_width_colon_tag_uses_known_speaker(self):
        text = "Aaron: 甲\n\nAaron： 乙\n\n另外它有一个比较坑的点：这里只是正文。"
        segments, _, _ = _parse(text)
        self.assertEqual([s["speaker"] for s in segments], ["Aaron", "Aaron", "Aaron"])
        self.assertEqual(segments[1]["text"], "乙")
        # 正文里的全角冒号不应被当成说话人
        self.assertIn("另外它有一个比较坑的点：这里只是正文。", segments[2]["text"])

    def test_comments_are_stripped_inside_paragraphs(self):
        segments, _, _ = _parse("Aaron: 开头 <!-- 注释 --> 结尾")
        self.assertEqual(segments[0]["text"], "开头  结尾")

    def test_unclosed_comment_is_dropped(self):
        segments, _, is_tagged = _parse("Aaron: 正文\n<!-- 未闭合注释\n后面都丢掉")
        self.assertTrue(is_tagged)
        self.assertEqual([s["text"] for s in segments], ["正文"])


class ChapterTimingTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        _write_wav(self.tmpdir / "seg_0000.wav", 1.0)
        _write_wav(self.tmpdir / "seg_0001.wav", 2.0)
        self.segments = [
            {"index": 0, "text": "甲", "audio_filename": "seg_0000.wav"},
            {"index": 1, "text": "乙", "audio_filename": "seg_0001.wav"},
        ]

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_chapter_start_seconds_follow_concatenation(self):
        from tts_service.server import _live_chapter_timings

        chapters = [
            {"title": "第一章", "level": 1, "before_index": 0},
            {"title": "第二章", "level": 2, "before_index": 1},
        ]
        timings = _live_chapter_timings(self.tmpdir, self.segments, chapters)
        self.assertEqual([t["start_seconds"] for t in timings], [0.0, 1.0])

    def test_sidecars_cover_the_whole_audio(self):
        from tts_service.server import _live_chapter_timings, _write_chapter_sidecars

        chapters = [{"title": "第一章", "level": 1, "before_index": 1}]
        timings = _live_chapter_timings(self.tmpdir, self.segments, chapters)
        json_name, cue_name = _write_chapter_sidecars(
            {"dir": str(self.tmpdir), "title": "测试节目"}, timings, 3.0,
        )
        payload = json.loads((self.tmpdir / json_name).read_text(encoding="utf-8"))
        self.assertEqual(payload["duration_seconds"], 3.0)
        # 首个章节不在 0 秒时补开场，保证覆盖整段音频
        self.assertEqual([c["title"] for c in payload["chapters"]], ["测试节目", "第一章"])
        cue = (self.tmpdir / cue_name).read_text(encoding="utf-8")
        self.assertIn('FILE "final.wav" WAVE', cue)
        self.assertIn("INDEX 01 00:00:00", cue)
        self.assertIn("INDEX 01 00:01:00", cue)


class LiveStartChapterTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        _write_wav(self.tmpdir / "voices" / "Bowen.wav", 1.0)
        self.app = self._make_app()

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_app(self):
        from tts_service.server import create_app

        config_path = self.tmpdir / "config.yaml"
        config_path.write_text(f"""
model:
  model_id: test
  quantize_bits: 8
  max_segment_chars: 200
  segment_gap_seconds: 1.0
  speaker_gap_seconds: 1.0
voices:
  base_dir: {self.tmpdir / "voices"}
  default_voice: Bowen
  cache_subdir: .cache
  live_speakers: ["Aaron"]
outputs:
  base_dir: {self.tmpdir / "outputs"}
  history_limit: 5
server:
  host: 127.0.0.1
  port: 8125
  log_level: warning
asr:
  enabled: false
live:
  tts_max_seconds: 60
  tts_timeout_seconds: 30
  max_ai_rephrases_per_segment: 2
pid_file: {self.tmpdir / "test.pid"}
""", encoding="utf-8")
        return create_app(str(config_path))

    def test_start_returns_chapters_and_skips_headings(self):
        from fastapi.testclient import TestClient

        text = (
            "<!-- 主播稿 -->\n\n"
            "# 开场\n\n"
            "Aaron: 第一段。\n\n"
            "## 第二部分\n\n"
            "Bowen: 第二段。\n"
        )
        with TestClient(self.app) as client:
            response = client.post("/api/live/start", json={
                "text": text,
                "live_speakers": ["Aaron"],
            })
            self.assertEqual(response.status_code, 200)
            data = response.json()
        self.assertEqual([seg["text"] for seg in data["segments"]], ["第一段。", "第二段。"])
        self.assertEqual([c["title"] for c in data["chapters"]], ["开场", "第二部分"])
        self.assertEqual([c["before_index"] for c in data["chapters"]], [0, 1])

    def test_detail_exposes_segment_offsets_and_total(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            data = client.post("/api/live/start", json={
                "text": "Bowen: 甲。\n\nBowen: 乙。",
                "live_speakers": [],
            }).json()
            sid = data["session_id"]
            # The boundary pause comes from the text and is the same value the
            # driver waits out and the merge inserts, so the timeline includes it.
            pause_seconds = data["segments"][1]["pause_before_ms"] / 1000.0
            session_dir = self.tmpdir / "outputs" / "live_studio" / sid
            _write_wav(session_dir / "seg_0000.wav", 1.0)
            _write_wav(session_dir / "seg_0001.wav", 2.0)

            detail = client.get(f"/api/live/{sid}").json()

        starts = [s["start_seconds"] for s in detail["segments"]]
        self.assertEqual(starts[0], 0.0)
        self.assertAlmostEqual(starts[1], 1.0 + pause_seconds, places=2)
        self.assertAlmostEqual(detail["total_seconds"], 3.0 + pause_seconds, places=2)


if __name__ == "__main__":
    unittest.main()
