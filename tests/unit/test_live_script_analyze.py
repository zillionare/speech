"""剧本角色识别：`/api/live/analyze` 与「划掉误识别角色」。

线上反馈：正文里的冒号（「先往上看：…」、论文列表 `arXiv:…`）被当成角色，
新建会话时提示缺少音色，整份稿子无法开演。现在由后端统一解析，用户可以在
新建对话框里把误识别的名字划掉，那几行并入上一段。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCRIPT = (
    "宽粉：开场。\n"
    "Aaron：回应。\n"
    "宽粉：再问。\n"
    "Aaron：再答。\n"
    "宽粉：继续。\n"
    "Aaron：继续答。\n"
    "先往上看：为了抢人才，量化巨头把招聘提前到了学术源头。\n"
    "宽粉：那往下看呢？\n"
    "* 米兰 ICAIF 2026：《AlphaLeak》（`arXiv:2610.12537`）\n"
)


def _make_app(tmpdir: Path):
    from tts_service.server import create_app

    (tmpdir / "voices").mkdir(parents=True, exist_ok=True)
    config_path = tmpdir / "config.yaml"
    config_path.write_text(f"""
model:
  model_id: test
  quantize_bits: 8
  max_segment_chars: 200
  segment_gap_seconds: 1.0
  speaker_gap_seconds: 1.0
voices:
  base_dir: {tmpdir / "voices"}
  default_voice: Bowen
  cache_subdir: .cache
  live_speakers: []
outputs:
  base_dir: {tmpdir / "outputs"}
  history_limit: 5
server:
  host: 127.0.0.1
  port: 8126
  log_level: warning
asr:
  enabled: false
live:
  tts_max_seconds: 60
  tts_timeout_seconds: 30
  max_ai_rephrases_per_segment: 2
pid_file: {tmpdir / "test.pid"}
""", encoding="utf-8")
    return create_app(str(config_path))


class AnalyzeScriptTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        self.tmpdir = Path(tempfile.mkdtemp())
        self.app = _make_app(self.tmpdir)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        import shutil

        self.client.__exit__(None, None, None)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_analyze_lists_real_speakers_only(self):
        data = self.client.post("/api/live/analyze", json={"text": SCRIPT}).json()
        names = [item["name"] for item in data["speakers"]]
        self.assertEqual(names, ["宽粉", "Aaron"])
        self.assertEqual(data["unknown"], ["宽粉", "Aaron"])
        self.assertTrue(data["is_tagged"])
        # 6 行对话 + 「先往上看」并入上一段，仍是 6 段；最后的论文列表并入末段。
        self.assertEqual(data["segment_count"], 7)
        # 误识别的名字不会出现在角色列表里。
        self.assertNotIn("先往上看", names)

    def test_excluded_speaker_folds_into_previous_paragraph(self):
        # 构造一个确实会被误判为角色的剧本：重复出现两次才算 cast。
        text = SCRIPT.replace(
            "先往上看：为了抢人才，量化巨头把招聘提前到了学术源头。",
            "先往上看：为了抢人才。\n宽粉：嗯。\n先往上看：还有别的。",
        )
        before = self.client.post("/api/live/analyze", json={"text": text}).json()
        self.assertIn("先往上看", [item["name"] for item in before["speakers"]])

        after = self.client.post("/api/live/analyze", json={
            "text": text, "excluded_speakers": ["先往上看"],
        }).json()
        self.assertNotIn("先往上看", [item["name"] for item in after["speakers"]])

        created = self.client.post("/api/live/start", json={
            "text": text, "live_speakers": [], "excluded_speakers": ["先往上看"],
        }).json()
        speakers = {seg["speaker"] for seg in created["segments"]}
        self.assertNotIn("先往上看", speakers)
        self.assertTrue(any("为了抢人才" in seg["text"] for seg in created["segments"]))

    def test_unknown_speakers_are_reported(self):
        data = self.client.post("/api/live/analyze", json={"text": SCRIPT}).json()
        # 音色库里没有宽粉/Aaron，全部应被报告为未匹配。
        self.assertEqual(set(data["unknown"]), {"宽粉", "Aaron"})

    def test_live_speaker_is_not_reported_unknown(self):
        data = self.client.post("/api/live/analyze", json={
            "text": SCRIPT, "live_speakers": ["Aaron"],
        }).json()
        self.assertNotIn("Aaron", data["unknown"])
        aaron = next(item for item in data["speakers"] if item["name"] == "Aaron")
        self.assertTrue(aaron["is_live"])

    def test_empty_text_is_rejected(self):
        response = self.client.post("/api/live/analyze", json={"text": "  "})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
