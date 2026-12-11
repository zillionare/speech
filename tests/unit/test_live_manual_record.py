"""手动录音：完全绕开 ASR 与自动收段。

演播里要应付的情况太多——识别不准、正文与台词差太多、只想快速补一段。
手动模式点一下开始录、再点一下停止并保存，服务端不转写、不改稿。
"""

from __future__ import annotations

import base64
import io
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _wav_bytes(seconds: float = 1.0, rate: int = 48000) -> bytes:
    """以 48 kHz 立体声生成一段正弦波，模拟浏览器录音。"""
    import numpy as np

    samples = (np.sin(np.linspace(0, 440 * np.pi, int(rate * seconds))) * 0.4 * 32767).astype(np.int16)
    stereo = np.repeat(samples[:, None], 2, axis=1)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(stereo.tobytes())
    return buffer.getvalue()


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
  live_speakers: ["Aaron"]
outputs:
  base_dir: {tmpdir / "outputs"}
  history_limit: 5
server:
  host: 127.0.0.1
  port: 8127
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


class ManualRecordingTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        self.tmpdir = Path(tempfile.mkdtemp())
        self.app = _make_app(self.tmpdir)
        self.client = TestClient(self.app)
        self.client.__enter__()
        started = self.client.post("/api/live/start", json={
            "text": "Aaron: 大家好，我是 Aaron。\nBowen: 我是 Bowen。\n",
            "live_speakers": ["Aaron"],
        }).json()
        self.session_id = started["session_id"]

    def tearDown(self):
        import shutil

        self.client.__exit__(None, None, None)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_manual_recording_is_saved_without_touching_the_script(self):
        original = self.client.get(f"/api/live/{self.session_id}").json()["segments"][0]["text"]
        payload = base64.b64encode(_wav_bytes()).decode()
        response = self.client.post(
            f"/api/live/{self.session_id}/segment/0/manual-record",
            json={"base64": payload},
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["index"], 0)
        self.assertTrue(data["audio_url"])
        # 原稿保持不变——这正是「保留原文」手动模式的语义。
        self.assertEqual(data["text"], original)

    def test_saved_audio_is_normalized_to_16k_mono(self):
        wav = _wav_bytes(seconds=1.0, rate=48000)
        payload = base64.b64encode(wav).decode()
        self.client.post(
            f"/api/live/{self.session_id}/segment/0/manual-record",
            json={"base64": payload},
        )
        target = (
            self.tmpdir / "outputs" / "live_studio" / self.session_id / "seg_0000.wav"
        )
        self.assertTrue(target.exists())
        with wave.open(str(target)) as handle:
            self.assertEqual(handle.getframerate(), 16000)
            self.assertEqual(handle.getnchannels(), 1)

    def test_segment_becomes_recorded(self):
        payload = base64.b64encode(_wav_bytes()).decode()
        self.client.post(
            f"/api/live/{self.session_id}/segment/0/manual-record",
            json={"base64": payload},
        )
        seg = self.client.get(f"/api/live/{self.session_id}").json()["segments"][0]
        self.assertEqual(seg["status"], "recorded")
        self.assertTrue(seg["audio_filename"])

    def test_missing_audio_is_rejected(self):
        response = self.client.post(
            f"/api/live/{self.session_id}/segment/0/manual-record", json={},
        )
        self.assertEqual(response.status_code, 400)

    def test_unknown_segment_is_rejected(self):
        payload = base64.b64encode(_wav_bytes()).decode()
        response = self.client.post(
            f"/api/live/{self.session_id}/segment/99/manual-record",
            json={"base64": payload},
        )
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
