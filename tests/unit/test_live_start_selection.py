"""在线演播新建：脚本解析继承、真人角色选择与缺失音色校验。

覆盖本次改动：
- `_parse_tagged_dialogue` 让无 tag 的段落继承上一个说话人；
- `/api/live/start` 支持新建时用 live_speakers 指定真人演播角色（忽略大小写）；
- TTS 角色按音色库大小写不敏感解析，缺失音色时标记 status=missing 并回报 missing_voices。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _parse_tagged_dialogue(text: str):
    from tts_service.engines.base import _parse_tagged_dialogue as parse

    return parse(text)


def _write_wav(path: Path) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"\x00\x00" * 24000)


def _make_app(tmpdir: Path):
    from tts_service.server import create_app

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
  live_speakers: ["Aaron"]
outputs:
  base_dir: {tmpdir / "outputs"}
  history_limit: 5
server:
  host: 127.0.0.1
  port: 8124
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


class TaggedDialogueTests(unittest.TestCase):
    def test_untagged_paragraph_inherits_previous_speaker(self):
        text = (
            "speaker1: 这是我的台词,第一段\n\n"
            "这是speaker1的第二段.\n\n"
            "speaker2: 这是speaker2的台词"
        )
        segments, is_tagged = _parse_tagged_dialogue(text)
        self.assertTrue(is_tagged)
        self.assertEqual([s["speaker"] for s in segments], ["speaker1", "speaker1", "speaker2"])
        self.assertEqual(segments[1]["text"], "这是speaker1的第二段.")

    def test_plain_narration_is_not_tagged(self):
        segments, is_tagged = _parse_tagged_dialogue("第一段。\n\n第二段。")
        self.assertFalse(is_tagged)
        self.assertEqual(segments, [])

    def test_continuation_lines_stay_in_segment(self):
        segments, is_tagged = _parse_tagged_dialogue("Aaron: 第一行\n第二行")
        self.assertTrue(is_tagged)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["text"], "第一行\n第二行")


class LiveStartTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        # 放一个音色，用于验证大小写不敏感解析与缺失音色判定。
        _write_wav(self.tmpdir / "voices" / "Bowen.wav")
        self.app = _make_app(self.tmpdir)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_choose_live_speaker_and_flag_missing_voice(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            response = client.post("/api/live/start", json={
                "text": "Aaron: 我来演这一段\n\nBob: 这段交给 AI\n\nAaron: 又轮到我了",
                "live_speakers": ["Aaron"],
            })
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual([seg["source"] for seg in data["segments"]], ["live", "tts", "live"])
            self.assertEqual(data["missing_voices"], ["Bob"])
            missing_seg = data["segments"][1]
            self.assertEqual(missing_seg["status"], "missing")
            self.assertEqual(missing_seg["resolved_voice"], "")

    def test_live_selection_overrides_config_and_ignores_case(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            response = client.post("/api/live/start", json={
                "text": "Aaron: 甲\n\nbob: 乙",
                "live_speakers": ["bob"],  # 小写，且与配置里的 Aaron 不同
            })
            data = response.json()
            self.assertEqual([seg["source"] for seg in data["segments"]], ["tts", "live"])

    def test_tts_speaker_resolves_case_insensitively(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            response = client.post("/api/live/start", json={
                "text": "bowen: 用音色库里的音色",
                "live_speakers": ["bob"],
            })
            data = response.json()
            seg = data["segments"][0]
            self.assertEqual(seg["source"], "tts")
            self.assertEqual(seg["status"], "pending")
            self.assertEqual(data["missing_voices"], [])
            # 大小写不敏感：bowen -> 音色库里的 Bowen.normal
            self.assertEqual(seg["resolved_voice"], "Bowen.normal")


class LiveCharacterRoleTests(unittest.TestCase):
    """角色库里的角色名要能映射到它绑定的参考音色。"""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        _write_wav(self.tmpdir / "voices" / "Bowen.wav")
        self.app = _make_app(self.tmpdir)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _save_character(self, client, name: str, voice_id: str = "") -> None:
        response = client.post("/api/yovoice/call", json={
            "method": "character.save",
            "data": {
                "id": f"char-{name.lower()}",
                "name": name,
                "demoText": "示例台词",
                "settings": {"modelId": "test", "voiceId": voice_id},
            },
        })
        self.assertIn("result", response.json())

    def test_character_name_maps_to_bound_voice(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            # 角色 Eve 的名字与参考音色 Bowen 不同，但演播应按角色绑定的音色合成。
            self._save_character(client, "Eve", "Bowen.normal")
            response = client.post("/api/live/start", json={
                "text": "Eve: 你好，这是角色绑定的音色。",
                "live_speakers": ["Nobody"],
            })
            data = response.json()
            self.assertEqual(data["missing_voices"], [])
            seg = data["segments"][0]
            self.assertEqual(seg["status"], "pending")
            self.assertEqual(seg["resolved_voice"], "Bowen.normal")

            # 会话详情同样要按角色重算，页面刷新后不会退回“缺少音色”。
            detail = client.get(f"/api/live/{data['session_id']}").json()
            self.assertEqual(detail["missing_voices"], [])
            self.assertEqual(detail["segments"][0]["resolved_voice"], "Bowen.normal")

    def test_character_without_voice_is_still_missing(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            self._save_character(client, "Muse")
            response = client.post("/api/live/start", json={
                "text": "Muse: 还没有绑定参考音色。",
                "live_speakers": ["Nobody"],
            })
            data = response.json()
            self.assertEqual(data["missing_voices"], ["Muse"])
            self.assertEqual(data["segments"][0]["status"], "missing")


class LiveVoiceBindingTests(unittest.TestCase):
    """新建演播时可以把剧本角色绑到音色库里的任意音色（调试用）。"""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        _write_wav(self.tmpdir / "voices" / "Bowen.wav")
        _write_wav(self.tmpdir / "voices" / "Elyn.wav")
        self.app = _make_app(self.tmpdir)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _start(self, client, text: str, bindings: dict) -> dict:
        response = client.post("/api/live/start", json={
            "text": text,
            "live_speakers": ["Nobody"],
            "voice_bindings": bindings,
        })
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_binding_overrides_default_resolution(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            data = self._start(
                client,
                "宽粉：第一句。\n\nAaron：第二句。",  # 全角冒号同样要能识别角色
                {"宽粉": "Elyn", "Aaron": "Bowen.normal"},
            )
            self.assertEqual(data["missing_voices"], [])
            self.assertEqual(
                [seg["resolved_voice"] for seg in data["segments"]],
                ["Elyn.normal", "Bowen.normal"],
            )
            self.assertEqual(data["voice_bindings"], {
                "宽粉": "Elyn", "aaron": "Bowen.normal",
            })

    def test_binding_survives_session_reload(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            session_id = self._start(
                client, "宽粉: 刷新后仍用绑定的音色。", {"宽粉": "Elyn"},
            )["session_id"]

        # 新 app 实例：内存会话丢失，只能从磁盘 meta 恢复。
        reloaded_app = _make_app(self.tmpdir)
        with TestClient(reloaded_app) as client:
            detail = client.get(f"/api/live/{session_id}").json()
            self.assertEqual(detail["missing_voices"], [])
            self.assertEqual(detail["segments"][0]["resolved_voice"], "Elyn.normal")

    def test_unknown_bound_voice_is_reported_missing(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            data = self._start(client, "宽粉: 绑定了一个不存在的音色。", {"宽粉": "Ghost"})
            self.assertEqual(data["missing_voices"], ["宽粉"])
            self.assertEqual(data["segments"][0]["status"], "missing")


if __name__ == "__main__":
    unittest.main()
