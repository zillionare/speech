"""End-to-end tests for the Live Studio WS flow.

Unlike test_live_podcast_flow.py (which only exercises the in-process
LiveSessionRegistry state machine), these tests drive the real HTTP +
WebSocket stack: POST /api/live/start -> WS /ws/live/{sid} -> full
frame exchange (segment_start -> audio -> ai_finished -> record_start ->
record_done -> finished) using the local TTS engine.

This is the test that catches WS driver-loop bugs, audio framing issues,
and AI/live alternation deadlocks that state-machine-only tests miss.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_silence_wav(path, seconds: float = 1.0, rate: int = 24000) -> None:
    """写一个静音参考音频，让角色能在音色库里解析到。"""
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))


class _StubEngine:
    """Minimal TTS stub: returns 1s of 24kHz silence as WAV bytes."""
    sample_rate = 24000

    def generate_single(self, text, voice, output_format="wav",
                        instructions=None):
        import io
        import wave
        import numpy as np
        from tts_service.engines.base import GenerationResult
        from tts_service.models import SpeakerResolution
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes((np.zeros(24000, dtype=np.int16)).tobytes())
        return GenerationResult(
            audio_bytes=buf.getvalue(),
            output_format="wav",
            generation_seconds=0.01,
            duration_seconds=1.0,
            resolved_speakers=[SpeakerResolution(
                requested_name=voice or "default",
                resolved_voice=voice or "default",
                used_default=False,
            )],
        )


def _make_app(tmpdir: Path, asr_enabled: bool = False):
    """Build an app whose local engine is stubbed out."""
    from tts_service.server import create_app
    # TTS 角色必须在音色库里解析到，否则演播会按“缺音色”拦下（和线上一致）。
    _write_silence_wav(tmpdir / "voices" / "Bowen.wav")
    config_path = tmpdir / "config.yaml"
    config_path.write_text(f"""
model:
  model_id: test
  quantize_bits: 8
  diffusion_steps: 10
  cfg_scale: 1.0
  max_speech_tokens: 200
  seed: 42
  use_semantic: false
  use_coreml_semantic: false
  use_remote_qwen: false
  qwen_base_url: ""
  max_segment_chars: 200
  stereo: false
  spatial_jitter: false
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
  port: 8123
  log_level: warning
asr:
  enabled: {str(asr_enabled).lower()}
live:
  tts_max_seconds: 60
  tts_timeout_seconds: 30
  max_ai_rephrases_per_segment: 2
pid_file: {tmpdir / "test.pid"}
""", encoding="utf-8")
    app = create_app(str(config_path))
    # Monkey-patch the engine factory so generate_single uses the stub.
    from tts_service import server as srv
    # The app closure captured `engine` and `sample_manager`; we patch the
    # _resolve_engine helper by injecting a stub through the module.
    original_resolve = srv._resolve_engine
    def _stub_resolve(request_engine, config, sm):
        return _StubEngine()
    srv._resolve_engine = _stub_resolve
    return app, lambda: setattr(srv, "_resolve_engine", original_resolve)


class LiveStudioE2ETests(unittest.TestCase):
    """Real HTTP+WS end-to-end for the Live Studio feature."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.app, self._restore = _make_app(self.tmpdir)

    def tearDown(self):
        self._restore()
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_asr_status_is_exposed_without_loading_model(self):
        """The UI can inspect ASR state without blocking on model download."""
        from fastapi.testclient import TestClient
        with TestClient(self.app) as client:
            response = client.get("/api/asr/status")
            self.assertEqual(response.status_code, 200)
            status = response.json()
            self.assertFalse(status["enabled"])
            self.assertFalse(status["ready"])
            self.assertEqual(status["status"], "idle")

    def test_full_ai_live_ai_alternation(self):
        """AI segment -> human segment -> AI segment completes via WS."""
        from fastapi.testclient import TestClient
        with TestClient(self.app) as client:
            resp = client.post("/api/live/start", json={
                "text": "Bowen: 第一句AI。\nAaron: 第二句真人。\nBowen: 第三句AI。",
            })
            self.assertEqual(resp.status_code, 200)
            sid = resp.json()["session_id"]
            segs = resp.json()["segments"]
            self.assertEqual([s["source"] for s in segs], ["tts", "live", "tts"])

            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                received = []
                current_idx = -1
                while len(received) < 50:
                    msg = ws.receive()
                    if msg.get("bytes") is not None:
                        # AI audio frame -> acknowledge playback done
                        self.assertGreater(len(msg["bytes"]), 100)
                        ws.send_text(json.dumps({
                            "type": "ai_finished", "index": current_idx}))
                        continue
                    text = msg.get("text")
                    if not text:
                        break
                    frame = json.loads(text)
                    received.append(frame)
                    if frame["type"] == "segment_start":
                        current_idx = frame["index"]
                    elif frame["type"] == "state" and frame["state"] == "RECORDING":
                        # Send 1s of PCM16 silence for the live segment
                        ws.send_bytes(b"\x00\x00" * 16000)
                        ws.send_text(json.dumps({
                            "type": "record_done", "index": current_idx}))
                    elif frame["type"] == "finished":
                        break

            types = [f["type"] for f in received]
            # Must have gone through all 3 segments
            self.assertIn("finished", types)
            segment_done = [f for f in received if f["type"] == "segment_done"]
            self.assertEqual(len(segment_done), 3)
            for frame in segment_done:
                self.assertTrue(frame["audio_url"])
                audio = client.get(frame["audio_url"])
                self.assertEqual(audio.status_code, 200)
                self.assertIn("audio/wav", audio.headers["content-type"])
            finished = [f for f in received if f["type"] == "finished"][-1]
            self.assertTrue(finished["audio_url"])
            merged = client.get(finished["audio_url"])
            self.assertEqual(merged.status_code, 200)
            self.assertIn("attachment", merged.headers.get("content-disposition", ""))
            exported = client.post(f"/api/live/{sid}/export")
            self.assertEqual(exported.status_code, 200)
            self.assertEqual(exported.json()["filename"], "final.wav")
            exported_audio = client.get(exported.json()["audio_url"])
            self.assertEqual(exported_audio.status_code, 200)
            self.assertIn("attachment", exported_audio.headers.get("content-disposition", ""))
            seg_starts = [f for f in received if f["type"] == "segment_start"]
            self.assertEqual(len(seg_starts), 3)
            self.assertEqual(seg_starts[0]["source"], "tts")
            self.assertEqual(seg_starts[1]["source"], "live")
            self.assertEqual(seg_starts[2]["source"], "tts")
            # State must have entered RECORDING for the live segment
            states = [f["state"] for f in received
                      if f["type"] == "state"]
            self.assertIn("AI_SPEAKING", states)
            self.assertIn("RECORDING", states)
            self.assertIn("FINISHED", states)

    def test_tts_failure_halts_session(self):
        """When TTS raises, the session reports an error and STOPS.

        It must NOT silently skip and continue (that would hide config
        problems from the user).
        """
        from fastapi.testclient import TestClient

        # Replace the stub with one that always fails.
        class _BoomEngine:
            sample_rate = 24000
            def generate_single(self, **kw):
                raise RuntimeError("engine unreachable")

        from tts_service import server as srv
        original = srv._resolve_engine
        srv._resolve_engine = lambda *a, **k: _BoomEngine()
        try:
            with TestClient(self.app) as client:
                resp = client.post("/api/live/start", json={
                    "text": "Bowen: 会失败。",
                })
                sid = resp.json()["session_id"]
                with client.websocket_connect(f"/ws/live/{sid}") as ws:
                    frames = []
                    for _ in range(10):
                        msg = ws.receive()
                        text = msg.get("text")
                        if not text:
                            break
                        f = json.loads(text)
                        frames.append(f)
                        if f["type"] == "error":
                            break
                    types = [f["type"] for f in frames]
                    self.assertIn("error", types)
                    # Must NOT have finished or advanced past the failure
                    self.assertNotIn("finished", types)
                    self.assertNotIn("segment_done", types)
                    # Error message should be user-actionable
                    err = [f for f in frames if f["type"] == "error"][0]
                    self.assertIn("失败", err["message"])
        finally:
            srv._resolve_engine = original

    def test_resumed_session_warms_asr_on_websocket_connect(self):
        """服务重启后继续旧会话：WS 连接要补触发 ASR 预热，而不是直接报未就绪。"""
        from fastapi.testclient import TestClient
        from unittest.mock import patch

        from tts_service.live.asr_engine import ASRResult

        # 1) 用 ASR 关闭的旧实例创建会话，模拟“重启前的磁盘会话”。
        app1, restore1 = _make_app(self.tmpdir, asr_enabled=False)
        try:
            with TestClient(app1) as client:
                resp = client.post("/api/live/start", json={
                    "text": "Bowen: 第一句AI。\nAaron: 第二句真人。",
                })
                self.assertEqual(resp.status_code, 200)
                sid = resp.json()["session_id"]
        finally:
            restore1()

        warmups = []

        class _LazyASR:
            """只有 start_warmup 被调用后才 ready，用来暴露漏预热的问题。"""

            def __init__(self, _cfg, progress_callback=None):
                self._model = None
                self._progress = {
                    "status": "idle", "progress": 0.0,
                    "message": "等待 ASR 模型", "error": None,
                }

            @property
            def is_ready(self):
                return self._model is not None

            @property
            def is_warming(self):
                return False

            @property
            def progress(self):
                return dict(self._progress)

            def start_warmup(self):
                warmups.append(1)
                self._model = lambda *args, **kwargs: {"text": "", "segments": []}
                self._progress.update(status="ready", progress=1.0, message="ASR 模型已就绪")
                return True

            async def transcribe_chunk(self, _pcm):
                return ASRResult(text="", audio_ms=0)

        with patch("tts_service.live.asr_engine.EmbeddedASR", _LazyASR):
            app2, restore2 = _make_app(self.tmpdir, asr_enabled=True)
            try:
                with TestClient(app2) as client:
                    self.assertFalse(client.get("/api/asr/status").json()["ready"])
                    # 刷新页面会先把磁盘会话装回内存
                    self.assertEqual(client.get(f"/api/live/{sid}").status_code, 200)

                    frames = []
                    current = -1
                    with client.websocket_connect(f"/ws/live/{sid}") as ws:
                        while len(frames) < 80:
                            msg = ws.receive()
                            if msg.get("bytes") is not None:
                                ws.send_text(json.dumps({
                                    "type": "ai_finished", "index": current,
                                }))
                                continue
                            frame = json.loads(msg["text"])
                            frames.append(frame)
                            if frame["type"] == "segment_start":
                                current = frame["index"]
                            elif frame["type"] == "state" and frame["state"] == "RECORDING":
                                ws.send_bytes(b"\x00\x00" * 8000)
                                ws.send_text(json.dumps({
                                    "type": "record_done", "index": current,
                                }))
                            elif frame["type"] in {"finished", "error"}:
                                break

                    types = [f["type"] for f in frames]
                    self.assertNotIn("error", types)
                    self.assertIn("finished", types)
                    self.assertTrue(warmups, "WS 连接没有补触发 ASR 预热")
                    self.assertTrue(client.get("/api/asr/status").json()["ready"])
            finally:
                restore2()

    def test_asr_accumulates_chunks_and_auto_completes(self):
        """A final ASR chunk completes a fully matched human segment."""
        from fastapi.testclient import TestClient
        from unittest.mock import patch

        from tts_service.live.asr_engine import ASRResult

        class _FakeASR:
            def __init__(self, _cfg):
                self._calls = 0
                self._ready = True

            @property
            def is_ready(self):
                return self._ready

            @property
            def is_warming(self):
                return False

            @property
            def progress(self):
                return {
                    "status": "ready",
                    "progress": 1.0,
                    "downloaded_bytes": 0,
                    "total_bytes": 0,
                    "message": "ready",
                    "error": None,
                }

            def start_warmup(self):
                return True

            async def transcribe_chunk(self, _pcm):
                self._calls += 1
                text = (
                    "大家好，这一期的播客，是关于 vibe"
                    if self._calls == 1 else "coding"
                )
                return ASRResult(text=text, audio_ms=1000)

        with patch("tts_service.live.asr_engine.EmbeddedASR", _FakeASR):
            app, restore = _make_app(self.tmpdir, asr_enabled=True)
            try:
                with TestClient(app) as client:
                    resp = client.post("/api/live/start", json={
                        "text": "Aaron: 大家好，这一期的播客，是关于 vibe coding\nBowen: 人人都想 vibe coding",
                    })
                    self.assertEqual(resp.status_code, 200)
                    sid = resp.json()["session_id"]

                    speech_frame = b"\x40\x1f" * 4096
                    silence_frame = b"\x00\x00" * 4096
                    frames = []
                    with client.websocket_connect(f"/ws/live/{sid}") as ws:
                        current_idx = -1
                        while len(frames) < 80:
                            msg = ws.receive()
                            if msg.get("bytes") is not None:
                                ws.send_text(json.dumps({
                                    "type": "ai_finished", "index": current_idx,
                                }))
                                continue
                            frame = json.loads(msg["text"])
                            frames.append(frame)
                            if frame["type"] == "segment_start":
                                current_idx = frame["index"]
                            elif frame["type"] == "state" and frame["state"] == "RECORDING":
                                # 20 帧语音(约 5.1s)先凑满一个 4s chunk，剩余语音在
                                # 静音 flush 时作为第二个 chunk 转写；纯静音块会被服务端跳过。
                                for _ in range(20):
                                    ws.send_bytes(speech_frame)
                                for _ in range(8):
                                    ws.send_bytes(silence_frame)
                            elif frame["type"] == "finished":
                                break

                    self.assertIn("record_auto_done", [f["type"] for f in frames])
                    partials = [f["text"] for f in frames if f["type"] == "asr_partial"]
                    self.assertTrue(any("大家好" in text and "coding" in text for text in partials))
                    starts = [f for f in frames if f["type"] == "segment_start"]
                    self.assertEqual([f["source"] for f in starts], ["live", "tts"])
                    self.assertIn("finished", [f["type"] for f in frames])
            finally:
                restore()

    def test_finish_recording_can_adopt_asr_transcript(self):
        """现场演绎：对齐不达标也能强行通过，并用识别结果覆盖原稿。"""
        from fastapi.testclient import TestClient
        from unittest.mock import patch

        from tts_service.live.asr_engine import ASRResult

        spoken = "其实我认为模板和框架的差别没那么重要关键看你怎么用"

        class _FakeASR:
            def __init__(self, _cfg):
                self._ready = True
                self._calls = 0

            @property
            def is_ready(self):
                return self._ready

            @property
            def is_warming(self):
                return False

            @property
            def progress(self):
                return {
                    "status": "ready", "progress": 1.0, "downloaded_bytes": 0,
                    "total_bytes": 0, "message": "ready", "error": None,
                }

            def start_warmup(self):
                return True

            async def transcribe_chunk(self, _pcm):
                self._calls += 1
                # 只第一块出字，避免同一句被拼两遍（这里只关心“回写原稿”）。
                return ASRResult(text=spoken if self._calls == 1 else "", audio_ms=1000)

        with patch("tts_service.live.asr_engine.EmbeddedASR", _FakeASR):
            app, restore = _make_app(self.tmpdir, asr_enabled=True)
            try:
                with TestClient(app) as client:
                    resp = client.post("/api/live/start", json={
                        "text": "Aaron: 这段原稿跟实际说的完全不一样。\nBowen: 下一段。",
                    })
                    self.assertEqual(resp.status_code, 200)
                    sid = resp.json()["session_id"]

                    speech_frame = b"\x40\x1f" * 4096
                    done = None
                    with client.websocket_connect(f"/ws/live/{sid}") as ws:
                        recording = False
                        for _ in range(200):
                            msg = ws.receive()
                            if msg.get("bytes") is not None:
                                continue
                            frame = json.loads(msg["text"])
                            if frame["type"] == "state" and frame["state"] == "RECORDING":
                                recording = True
                                # 约 5 秒人声，凑满一个 ASR 分块。
                                for _ in range(20):
                                    ws.send_bytes(speech_frame)
                                ws.send_text(json.dumps({
                                    "type": "record_done", "index": 0, "adopt_asr": True,
                                }))
                            elif frame["type"] == "segment_done" and frame.get("index") == 0:
                                done = frame
                                break
                            elif frame["type"] == "error":
                                self.fail(f"unexpected error: {frame}")
                        self.assertTrue(recording, "没有进入录音状态")

                    self.assertIsNotNone(done, "没有收到第 1 段的 segment_done")
                    self.assertEqual(done["text"], spoken, "服务端应把识别结果回写原稿")
                    detail = client.get(f"/api/live/{sid}").json()
                    self.assertEqual(detail["segments"][0]["text"], spoken)
                    self.assertEqual(detail["segments"][0]["status"], "recorded")
            finally:
                restore()

    def test_asr_skips_pure_silence_and_filler_results(self):
        """静音块不送 ASR；纯“嗯”结果也不产生 asr_partial。"""
        from fastapi.testclient import TestClient
        from unittest.mock import patch

        from tts_service.live.asr_engine import ASRResult

        calls = []

        class _FakeASR:
            def __init__(self, _cfg):
                self._ready = True

            @property
            def is_ready(self):
                return self._ready

            @property
            def is_warming(self):
                return False

            @property
            def progress(self):
                return {"status": "ready", "progress": 1.0, "downloaded_bytes": 0,
                        "total_bytes": 0, "message": "ready", "error": None}

            def start_warmup(self):
                return True

            async def transcribe_chunk(self, _pcm):
                calls.append(1)
                return ASRResult(text="嗯嗯嗯，呃……", audio_ms=1000)

        with patch("tts_service.live.asr_engine.EmbeddedASR", _FakeASR):
            app, restore = _make_app(self.tmpdir, asr_enabled=True)
            try:
                with TestClient(app) as client:
                    resp = client.post("/api/live/start", json={
                        "text": "Aaron: 这一句只用来验证静音过滤",
                    })
                    sid = resp.json()["session_id"]
                    silence_frame = b"\x00\x00" * 4096
                    frames = []
                    sent = False
                    with client.websocket_connect(f"/ws/live/{sid}") as ws:
                        current_idx = -1
                        while len(frames) < 60:
                            msg = ws.receive()
                            if msg.get("bytes") is not None:
                                ws.send_text(json.dumps({
                                    "type": "ai_finished", "index": current_idx,
                                }))
                                continue
                            frame = json.loads(msg["text"])
                            frames.append(frame)
                            if frame["type"] == "segment_start":
                                current_idx = frame["index"]
                            elif frame["type"] == "state" and frame["state"] == "RECORDING" and not sent:
                                sent = True
                                for _ in range(12):
                                    ws.send_bytes(silence_frame)
                                ws.send_text(json.dumps({
                                    "type": "record_done", "index": current_idx,
                                }))
                            elif frame["type"] == "finished":
                                break

                    self.assertEqual(calls, [])
                    self.assertNotIn("asr_partial", [f["type"] for f in frames])
            finally:
                restore()

    def test_pause_and_resume_during_ai_playback(self):
        """Pause suspends the driver until resume, without losing the segment."""
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            resp = client.post("/api/live/start", json={"text": "Bowen: 可暂停的 AI 段"})
            sid = resp.json()["session_id"]
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                received = []
                while len(received) < 20:
                    msg = ws.receive()
                    if msg.get("bytes") is not None:
                        continue
                    frame = json.loads(msg["text"])
                    received.append(frame)
                    if frame["type"] == "audio":
                        ws.receive()  # binary WAV
                        ws.send_text(json.dumps({"type": "pause"}))
                    elif frame["type"] == "state" and frame["state"] == "PAUSED":
                        ws.send_text(json.dumps({"type": "resume"}))
                    elif frame["type"] == "state" and frame["state"] == "AI_SPEAKING":
                        if any(f["type"] == "state" and f["state"] == "PAUSED" for f in received):
                            ws.send_text(json.dumps({"type": "ai_finished", "index": 0}))
                    elif frame["type"] == "finished":
                        break

            states = [f.get("state") for f in received if f["type"] == "state"]
            self.assertIn("PAUSED", states)
            self.assertIn("AI_SPEAKING", states)
            self.assertIn("finished", [f["type"] for f in received])

    def test_planned_pauses_are_reported_and_baked_into_segment_audio(self):
        """Pauses come from the text: reported in frames and baked into WAVs."""
        import io
        import wave

        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            data = client.post("/api/live/start", json={
                "text": "Bowen: 甲。乙。\nBowen: 丙。",
            }).json()
            sid = data["session_id"]
            self.assertEqual(data["segments"][0]["pause_before_ms"], 0)
            self.assertGreater(data["segments"][1]["pause_before_ms"], 0)

            frames = []
            first_audio_url = None
            current = -1
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                while len(frames) < 40:
                    msg = ws.receive()
                    if msg.get("bytes") is not None:
                        ws.send_text(json.dumps({
                            "type": "ai_finished", "index": current,
                        }))
                        continue
                    frame = json.loads(msg["text"])
                    frames.append(frame)
                    if frame["type"] == "segment_start":
                        current = frame["index"]
                    elif frame["type"] == "segment_done" and first_audio_url is None:
                        first_audio_url = frame["audio_url"]
                    elif frame["type"] == "finished":
                        break

            first_audio = client.get(first_audio_url).content

        starts = [f for f in frames if f["type"] == "segment_start"]
        self.assertEqual(starts[0]["pause_before_ms"], 0)
        self.assertGreater(starts[1]["pause_before_ms"], 0)
        self.assertEqual(starts[0]["pause_after_ms"], starts[1]["pause_before_ms"])

        with wave.open(io.BytesIO(first_audio), "rb") as handle:
            duration = handle.getnframes() / handle.getframerate()
        # Two beats at 1 s each plus the planned inter-sentence pause.
        self.assertGreater(duration, 2.1)
        self.assertLess(duration, 2.6)

    def test_human_overlay_is_saved_ducked_and_baked_into_export(self):
        """抢话：AI 继续播放时人声单独存 overlay，导出时混回本段并延长时长。"""
        import io
        import wave

        import numpy as np
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            data = client.post("/api/live/start", json={
                "text": "Bowen: 甲。\nBowen: 乙。",
            }).json()
            sid = data["session_id"]
            pause_ms = data["segments"][1]["pause_before_ms"]
            self.assertGreater(pause_ms, 0)

            # 0.5s 440Hz 人声替代：16k mono PCM16。
            t = np.arange(8000, dtype=np.float32) / 16000.0
            tone = (np.sin(2 * np.pi * 440 * t) * 0.3 * 32767).astype(np.int16)

            frames = []
            overlay_saved = None
            current = -1
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                while len(frames) < 60:
                    msg = ws.receive()
                    if msg.get("bytes") is not None:
                        # 每个 AI 段的二进制 WAV：第一段先抢话，再上报播完。
                        if current == 0 and overlay_saved is None:
                            ws.send_text(json.dumps({
                                "type": "overlay_start", "index": 0,
                                "offset_ms": 700, "preroll_ms": 0,
                            }))
                            ws.send_bytes(tone.tobytes())
                            ws.send_text(json.dumps({
                                "type": "overlay_end", "index": 0, "duration_ms": 500,
                            }))
                            # AI 播完但人还在说：服务端会等 overlay_end 后再推进。
                            ws.send_text(json.dumps({"type": "ai_finished", "index": 0}))
                        elif current >= 0:
                            ws.send_text(json.dumps({"type": "ai_finished", "index": current}))
                        continue
                    frame = json.loads(msg["text"])
                    frames.append(frame)
                    if frame["type"] == "segment_start":
                        current = frame["index"]
                    elif frame["type"] == "audio":
                        current = frame["index"]
                    elif frame["type"] == "overlay_saved":
                        overlay_saved = frame
                    elif frame["type"] == "finished":
                        break

            self.assertIsNotNone(overlay_saved)
            self.assertEqual(overlay_saved["index"], 0)
            self.assertEqual(overlay_saved["offset_ms"], 700)
            self.assertGreaterEqual(overlay_saved["duration_ms"], 480)
            self.assertLessEqual(overlay_saved["duration_ms"], 520)
            overlay_audio = client.get(overlay_saved["audio_url"])
            self.assertEqual(overlay_audio.status_code, 200)
            self.assertIn("audio/wav", overlay_audio.headers["content-type"])

            detail = client.get(f"/api/live/{sid}").json()
            overlays = detail["segments"][0]["overlays"]
            self.assertEqual(len(overlays), 1)
            self.assertAlmostEqual(float(overlays[0]["duck_db"]), -12.0)
            self.assertEqual(overlays[0]["offset_ms"], 700)

            exported = client.post(f"/api/live/{sid}/export")
            self.assertEqual(exported.status_code, 200)
            final = client.get(exported.json()["audio_url"]).content

        with wave.open(io.BytesIO(final), "rb") as handle:
            duration = handle.getnframes() / handle.getframerate()
        # 段 0 被 overlay 延长到约 1.2s，段 1 为 1.0s，中间保留计划停顿。
        expected = 1.2 + pause_ms / 1000.0 + 1.0
        self.assertAlmostEqual(duration, expected, delta=0.08)
        self.assertAlmostEqual(detail["total_seconds"], duration, delta=0.08)

    def test_manual_restart_from_segment_discards_future_audio(self):
        """A restart command returns to the selected segment."""
        from fastapi.testclient import TestClient
        with TestClient(self.app) as client:
            response = client.post("/api/live/start", json={
                "text": "Bowen: 第一段 AI\nAaron: 真人段\nBowen: 后续 AI",
            })
            sid = response.json()["session_id"]
            frames = []
            restarted = False
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                current = -1
                while len(frames) < 40:
                    msg = ws.receive()
                    if msg.get("bytes") is not None:
                        if restarted:
                            ws.send_text(json.dumps({"type": "ai_finished", "index": current}))
                        continue
                    frame = json.loads(msg["text"])
                    frames.append(frame)
                    if frame["type"] == "segment_start":
                        current = frame["index"]
                    elif frame["type"] == "audio" and not restarted:
                        restarted = True
                        ws.send_text(json.dumps({"type": "restart_from", "index": 1}))
                    elif frame["type"] == "state" and frame["state"] == "RECORDING":
                        ws.send_text(json.dumps({"type": "record_done", "index": current}))
                    elif frame["type"] == "finished":
                        break

            restarts = [f for f in frames if f["type"] == "restart"]
            self.assertEqual(len(restarts), 1)
            self.assertEqual(restarts[0]["to_index"], 1)
            self.assertIn("finished", [f["type"] for f in frames])


if __name__ == "__main__":
    unittest.main()
