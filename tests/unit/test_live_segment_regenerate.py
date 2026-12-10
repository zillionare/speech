"""演播厅：某一条改完文本后，只重新生成这一条。"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tts_service.server as server_mod  # noqa: E402
from tts_service.engines.base import GenerationResult  # noqa: E402
from tts_service.models import SpeakerResolution  # noqa: E402


def _write_wav(path: Path, seconds: float, rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))


class LiveSegmentRegenerateTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self._originals = {
            name: getattr(server_mod, name)
            for name in ("_resolve_engine", "generate_single_with_pauses", "normalize_wav_loudness")
        }
        self.calls: list[dict] = []

        server_mod._resolve_engine = lambda *args, **kwargs: object()

        def fake_generate(engine, **kwargs):
            self.calls.append(kwargs)
            return GenerationResult(
                audio_bytes=_wav_bytes(0.6),
                output_format="wav",
                generation_seconds=0.01,
                duration_seconds=0.6,
                resolved_speakers=[SpeakerResolution(
                    requested_name=kwargs.get("voice") or "default",
                    resolved_voice=kwargs.get("voice") or "default",
                    used_default=False,
                )],
            )

        server_mod.generate_single_with_pauses = fake_generate
        server_mod.normalize_wav_loudness = lambda path: None

        config_path = self.tmpdir / "config.yaml"
        # 给默认音色一个真实参考音频，让角色名能解析到音色。
        _write_wav(self.tmpdir / "voices" / "Bowen.wav", 1.0)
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
  live_speakers: []
outputs:
  base_dir: {self.tmpdir / "outputs"}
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
pid_file: {self.tmpdir / "test.pid"}
""", encoding="utf-8")
        from tts_service.server import create_app

        self.app = create_app(str(config_path))

    def tearDown(self):
        for name, value in self._originals.items():
            setattr(server_mod, name, value)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _start(self, client, text: str, live_speakers: list[str] | None = None) -> tuple[str, Path]:
        data = client.post("/api/live/start", json={
            "text": text,
            "live_speakers": live_speakers or [],
        }).json()
        session_id = data["session_id"]
        return session_id, self.tmpdir / "outputs" / "live_studio" / session_id

    def test_regenerates_only_the_requested_segment(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            session_id, session_dir = self._start(client, "Bowen: 第一段。\n\nBowen: 第二段。")
            # 第二段已有音频，重新生成第一段不能碰它。
            untouched = session_dir / "seg_0001.wav"
            _write_wav(untouched, 1.5)
            before = untouched.stat().st_mtime_ns

            response = client.post(f"/api/live/{session_id}/segment/0/generate", json={})
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()

            detail = client.get(f"/api/live/{session_id}").json()

        self.assertEqual(data["index"], 0)
        self.assertEqual(data["status"], "generated")
        self.assertIn("seg_0000.wav", data["audio_url"])
        self.assertTrue((session_dir / "seg_0000.wav").exists())
        self.assertEqual(untouched.stat().st_mtime_ns, before)
        self.assertEqual(
            [seg["status"] for seg in detail["segments"]],
            ["generated", "generated"],
        )
        self.assertEqual(self.calls[0]["text"], "第一段。")

    def test_live_segment_is_not_generated(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            session_id, _ = self._start(
                client, "Aaron: 我是真人。\n\nBowen: 我是 AI。", ["Aaron"],
            )
            response = client.post(f"/api/live/{session_id}/segment/0/generate", json={})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "LIVE_SEGMENT_NOT_GENERATABLE")

    def test_missing_voice_is_reported(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            session_id, _ = self._start(client, "Nobody: 你好。")
            response = client.post(f"/api/live/{session_id}/segment/0/generate", json={})

        self.assertEqual(response.status_code, 400)
        self.assertIn("MISSING_VOICE", response.json()["detail"])

    def test_unknown_segment_is_not_found(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            session_id, _ = self._start(client, "第一段。")
            response = client.post(f"/api/live/{session_id}/segment/9/generate", json={})

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "SEGMENT_NOT_FOUND")


def _wav_bytes(seconds: float, rate: int = 24000) -> bytes:
    import io

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))
    return buffer.getvalue()


if __name__ == "__main__":
    unittest.main()
