"""角色试听：浏览器后端要能用角色绑定的参考音色异步生成并清理试听。

覆盖：
- `character.preview` 返回试听 id，并在 `state.previews` 里暴露结果；
- 试听文件可通过 `/api/yovoice/media/outputs/...` 播放；
- `character.discardPreview` 删除试听记录与文件；
- 缺少示例文本时明确报错。
"""

from __future__ import annotations

import io
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_wav(path: Path) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"\x00\x00" * 24000)


class _StubEngine:
    """1 秒静音 WAV，避免单测依赖真实 TTS 服务。"""

    sample_rate = 24000

    def generate_single(self, text: str, voice: str | None, output_format: str = "wav",
                        instructions: str | None = None):
        from tts_service.engines.base import GenerationResult
        from tts_service.models import SpeakerResolution

        buffer = io.BytesIO()
        import wave

        with wave.open(buffer, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(24000)
            handle.writeframes(b"\x00\x00" * 24000)
        return GenerationResult(
            audio_bytes=buffer.getvalue(),
            output_format="wav",
            generation_seconds=0.01,
            duration_seconds=1.0,
            resolved_speakers=[SpeakerResolution(
                requested_name=voice or "default",
                resolved_voice=voice or "default",
                used_default=not voice,
            )],
        )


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
  port: 8125
  log_level: warning
asr:
  enabled: false
live:
  tts_max_seconds: 60
  tts_timeout_seconds: 30
  max_ai_rephrases_per_segment: 2
pid_file: {tmpdir / "test.pid"}
""", encoding="utf-8")
    app = create_app(str(config_path))
    from tts_service import server as srv

    original = srv._resolve_engine
    srv._resolve_engine = lambda request_engine, config, sample_manager: _StubEngine()
    return app, lambda: setattr(srv, "_resolve_engine", original)


def _call(client, method: str, data: dict | None = None) -> dict:
    response = client.post("/api/yovoice/call", json={"method": method, "data": data or {}})
    if response.status_code != 200:
        raise AssertionError(f"HTTP {response.status_code}: {response.text}")
    return response.json()


class CharacterPreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        _write_wav(self.tmpdir / "voices" / "Bowen.wav")
        self.app, self._restore = _make_app(self.tmpdir)

    def tearDown(self):
        self._restore()
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _wait_preview(self, client, preview_id: str) -> dict:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = _call(client, "state.get")["result"]["state"]
            for item in state.get("previews", []):
                if item.get("id") == preview_id:
                    return item
            time.sleep(0.05)
        self.fail("角色试听未在 10 秒内生成")

    def test_preview_generates_audio_and_can_be_discarded(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            response = _call(client, "character.preview", {
                "id": "char-eve",
                "name": "Eve",
                "demoText": "你好，这是角色试听。",
                "settings": {"modelId": "test", "voiceId": "Bowen.normal"},
            })
            preview_id = response["result"]
            self.assertTrue(preview_id)

            preview = self._wait_preview(client, preview_id)
            self.assertEqual(preview["text"], "你好，这是角色试听。")
            self.assertTrue(preview["fileName"].startswith("character-preview-"))
            self.assertGreater(preview["duration"], 0)

            activity = _call(client, "state.get")["result"]["state"]["activity"]
            self.assertEqual(activity["status"], "completed")
            self.assertEqual(activity["requestId"], preview_id)

            media = client.get(f"/api/yovoice/media/outputs/{preview['fileName']}")
            self.assertEqual(media.status_code, 200)
            self.assertGreater(len(media.content), 100)

            self.assertTrue(_call(client, "character.discardPreview", {"id": preview_id})["result"])
            state = _call(client, "state.get")["result"]["state"]
            self.assertEqual(state["previews"], [])
            self.assertEqual(
                client.get(f"/api/yovoice/media/outputs/{preview['fileName']}").status_code, 404
            )

    def test_preview_requires_demo_text(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            response = _call(client, "character.preview", {"name": "Eve", "demoText": ""})
            self.assertEqual(response["error"]["code"], "@yovoice.error.characterInvalid")


if __name__ == "__main__":
    unittest.main()
