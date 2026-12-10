"""演播厅：后台顺序生成 + 前台等待 + 从指定段重录。

- 后台队列只要还有没做好的 AI 段就一段接一段做，不等驱动走到。
- 前台播放只等待：当前 AI 段没做好时进入 GENERATING，等后台完成，不自己合成。
- 非演播状态下“重录这一段”：WS 带 start_index 连接，只丢弃这一段及之后。
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# mlx 只有苹果机上有；CI/其他地方用桩，测试本身不跑模型。
import types  # noqa: E402


def _install_mlx_stubs() -> None:
    if "mlx" in sys.modules:
        return
    try:
        import mlx  # noqa: F401
        return
    except ImportError:
        pass
    mlx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    nn = types.ModuleType("mlx.nn")
    mlx.core = core
    mlx.nn = nn
    for attr in ("array", "zeros", "ones", "concatenate", "split", "astype",
                 "abs", "max", "min", "mean", "sum", "exp", "log", "sqrt",
                 "matmul", "transpose", "reshape", "expand_dims", "squeeze",
                 "tile", "stack", "arange", "linspace", "full", "eye"):
        setattr(core, attr, lambda *a, **kw: None)
    for dt in ("float16", "float32", "bfloat16", "int8", "int16", "int32",
               "uint8", "uint16", "uint32", "bool"):
        setattr(core, dt, dt)

    class _FakeArray:
        def __init__(self):
            self.shape = None
            self.dtype = None

    core.array = lambda *a, **kw: _FakeArray()

    class _Module:
        def __init__(self, *a, **kw):
            pass

        def __call__(self, *a, **kw):
            return None

    nn.Module = _Module
    for attr in ("Linear", "Embedding", "LayerNorm", "RMSNorm", "MultiHeadAttention",
                 "SinusoidalPosEmb", "Sequential", "Identity", "ModuleList"):
        setattr(nn, attr, _Module)
    sys.modules["mlx"] = mlx
    sys.modules["mlx.core"] = core
    sys.modules["mlx.nn"] = nn


_install_mlx_stubs()

import tts_service.server as server_mod  # noqa: E402
from tts_service.engines.base import GenerationResult  # noqa: E402
from tts_service.models import SpeakerResolution  # noqa: E402


def _wav_bytes(seconds: float, rate: int = 24000) -> bytes:
    import io
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))
    return buffer.getvalue()


def _write_wav(path: Path, seconds: float, rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_wav_bytes(seconds, rate))


def _wait_until(predicate, timeout: float = 10.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


class LivePrefetchAndRerecordTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self._originals = {
            name: getattr(server_mod, name)
            for name in ("_resolve_engine", "generate_single_with_pauses", "normalize_wav_loudness")
        }
        self.calls: list[dict] = []

        server_mod._resolve_engine = lambda *args, **kwargs: types.SimpleNamespace(
            sample_rate=24000,
        )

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
  live_speakers: ["Aaron"]
outputs:
  base_dir: {self.tmpdir / "outputs"}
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
            "live_speakers": live_speakers or ["Aaron"],
        }).json()
        session_id = data["session_id"]
        return session_id, self.tmpdir / "outputs" / "live_studio" / session_id

    @staticmethod
    def _recv(ws) -> dict:
        """读下一帧 JSON；音频二进制帧永远跳过。"""
        for _ in range(400):
            message = ws.receive()
            if message.get("bytes") is not None:
                continue
            return json.loads(message["text"])
        raise AssertionError("没有收到文本帧")

    @classmethod
    def _next_frame(cls, ws, wanted: str, predicate=None) -> dict:
        """Skip progress/prefetch/binary frames until the wanted one arrives."""
        for _ in range(400):
            frame = cls._recv(ws)
            if frame.get("type") != wanted:
                continue
            if predicate is None or predicate(frame):
                return frame
        raise AssertionError(f"frame {wanted} not received")

    def test_patch_rejects_stale_text_and_neighbour_duplicates(self):
        """写回保护：过期文本（from 不匹配）与“抄到相邻段”的长文本都要被拒绝。"""
        from fastapi.testclient import TestClient

        long_a = "在工程实践里，把任务拆给多个 Agent，最核心的价值就是视角隔离与工具数据的专有化绑定。"
        long_b = "其次是每个 Agent 先在自己的专业维度内形成独立的判断和证据切片，最后再做汇总。"
        with TestClient(self.app) as client:
            sid, _ = self._start(
                client,
                f"Bowen: {long_a}\n\nBowen: {long_b}\n\nBowen: 第三段。",
            )
            # from 对不上：说明这一段在别处被改过，拒绝写入。
            stale = client.patch(
                f"/api/live/{sid}/segment/1",
                json={"text": "新的第二段。", "from": "不是当前文本"},
            )
            self.assertEqual(stale.status_code, 409)
            # 把第一段的长文本抄进第二段：正是“整句重复”事故的特征，拒绝。
            duplicate = client.patch(
                f"/api/live/{sid}/segment/1",
                json={"text": long_a, "from": long_b},
            )
            self.assertEqual(duplicate.status_code, 409)
            detail = client.get(f"/api/live/{sid}").json()
            self.assertEqual(detail["segments"][1]["text"], long_b)
            # 正常的改词仍然成功。
            ok = client.patch(
                f"/api/live/{sid}/segment/1",
                json={"text": "第二段改好了。", "from": long_b},
            )
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json()["text"], "第二段改好了。")

    def test_prefetch_keeps_generating_while_human_records(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            sid, session_dir = self._start(
                client,
                "Aaron: 第一段真人。\n\nBowen: 第二段 AI。\n\nBowen: 第三段 AI。",
            )
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                # 驱动停在真人段等录音；此时后台泵应把后面两段都合成好。
                self._next_frame(ws, "record_start", lambda f: f.get("index") == 0)
                ready = _wait_until(
                    lambda: (session_dir / "seg_0001.wav").exists()
                    and (session_dir / "seg_0002.wav").exists(),
                )
                self.assertTrue(ready, "后台预生成没有在录音期间完成")
                self.assertEqual(len(self.calls), 2, "两段 AI 都应由后台泵生成")

                # 人工结束这一段：下一段直接用手上的预生成结果，不再调引擎。
                ws.send_json({"type": "record_done", "index": 0})
                self._next_frame(ws, "segment_start", lambda f: f.get("index") == 1)
                self._next_frame(ws, "state", lambda f: f.get("state") == "AI_SPEAKING")
                self._next_frame(ws, "audio", lambda f: f.get("index") == 1)
                self.assertEqual(len(self.calls), 2, "播放预生成音频时不应重复合成")

    def test_text_edit_during_driving_reaches_the_driver(self):
        """演播中改词后，驱动必须读到新文本（GET 详情不能把内存里的段落换成另一份）。

        回归：GET /api/live/{id} 曾经直接替换 session["segments"]，驱动还拿着旧
        列表，于是改了词却仍按旧文本演，并且两边的 audio_filename 互相覆盖。
        """
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            sid, _ = self._start(
                client, "Bowen: 第一段。\n\nBowen: 第二段原文。\n\nBowen: 第三段。",
            )
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                self._next_frame(ws, "audio", lambda f: f.get("index") == 0)
                # 模拟前台刷新/取详情：服务端会把磁盘 meta 合并回内存。
                client.get(f"/api/live/{sid}")
                response = client.patch(
                    f"/api/live/{sid}/segment/1", json={"text": "第二段改过的文本。"},
                )
                self.assertEqual(response.status_code, 200)
                ws.send_json({"type": "ai_finished", "index": 0})
                start = self._next_frame(ws, "segment_start", lambda f: f.get("index") == 1)
                self.assertEqual(start["text"], "第二段改过的文本。")
                self._next_frame(ws, "audio", lambda f: f.get("index") == 1)
                self.assertTrue(
                    any("第二段改过的文本。" == call.get("text") for call in self.calls),
                    "新文本应真的被送进合成，而不是只改在界面上",
                )

    def test_restart_can_replay_without_discarding_audio(self):
        """演播中重新生成某条后从该段重播：discard=false 不能删掉已有音频。"""
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            sid, session_dir = self._start(
                client, "Bowen: 第一段。\n\nBowen: 第二段。\n\nBowen: 第三段。",
            )
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                self._next_frame(ws, "audio", lambda f: f.get("index") == 0)
                ready = _wait_until(lambda: (session_dir / "seg_0002.wav").exists())
                self.assertTrue(ready, "后台预生成没有在播放期间完成")
                ws.send_json({"type": "restart_from", "index": 1, "discard": False})
                restart = self._next_frame(ws, "restart")
                self.assertEqual(restart["to_index"], 1)
                self.assertFalse(restart["discard"])
                self._next_frame(ws, "audio", lambda f: f.get("index") == 1)
                # 第 2、3 段音频都还在，重播不需要重新合成。
                self.assertTrue((session_dir / "seg_0001.wav").exists())
                self.assertTrue((session_dir / "seg_0002.wav").exists())

            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                # 默认（重录）仍然要清掉从这一段起的音频；用真人段验证，
                # AI 段的文件会被后台队列立刻补回来，看不出删除。
                self._next_frame(ws, "audio", lambda f: f.get("index") == 0)
                ws.send_json({"type": "restart_from", "index": 1})
                restart = self._next_frame(ws, "restart")
                self.assertTrue(restart["discard"])

    def test_restart_discard_clears_live_audio(self):
        """默认重演会清掉从该段起的真人录音（要重新录）。"""
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            sid, session_dir = self._start(
                client,
                "Bowen: 第一段。\n\nAaron: 真人一。\n\nAaron: 真人二。",
            )
            _write_wav(session_dir / "seg_0001.wav", 0.4)
            _write_wav(session_dir / "seg_0002.wav", 0.4)
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                self._next_frame(ws, "audio", lambda f: f.get("index") == 0)
                ws.send_json({"type": "restart_from", "index": 1})
                restart = self._next_frame(ws, "restart")
                self.assertTrue(restart["discard"])
                self._next_frame(ws, "record_start", lambda f: f.get("index") == 1)
                self.assertFalse((session_dir / "seg_0001.wav").exists())
                self.assertFalse((session_dir / "seg_0002.wav").exists())

    def test_foreground_waits_for_background_segment(self):
        """当前 AI 段没做好时：前台只进 GENERATING 等待，不自己再合成一遍。"""
        from fastapi.testclient import TestClient

        gate = threading.Event()

        def slow_generate(engine, **kwargs):
            self.calls.append(kwargs)
            gate.wait(5)
            return GenerationResult(
                audio_bytes=_wav_bytes(0.6),
                output_format="wav",
                generation_seconds=0.01,
                duration_seconds=0.6,
                resolved_speakers=[],
            )

        server_mod.generate_single_with_pauses = slow_generate

        with TestClient(self.app) as client:
            sid, session_dir = self._start(client, "Bowen: 需要等后台生成。")
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                self._next_frame(ws, "segment_start", lambda f: f.get("index") == 0)
                # 后台还没做完：播放路径应当停在 GENERATING。
                self._next_frame(ws, "state", lambda f: f.get("state") == "GENERATING")
                self.assertFalse((session_dir / "seg_0000.wav").exists())
                self.assertEqual(len(self.calls), 1, "应当只有后台在生成这一段")

                gate.set()
                self._next_frame(ws, "audio", lambda f: f.get("index") == 0)
                # 前台从头到尾没有重复合成。
                self.assertEqual(len(self.calls), 1)

    def test_background_queue_runs_ahead_of_playback(self):
        """前台还在播第 1 段时，后台已经按顺序把后面的段做完了。"""
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            sid, session_dir = self._start(
                client, "Bowen: 第一段。\n\nBowen: 第二段。\n\nBowen: 第三段。",
            )
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                # 第 1 段已经可以播；此时还没给 ai_finished，前台仍在“播放”。
                self._next_frame(ws, "audio", lambda f: f.get("index") == 0)
                ready = _wait_until(
                    lambda: (session_dir / "seg_0001.wav").exists()
                    and (session_dir / "seg_0002.wav").exists(),
                )
                self.assertTrue(ready, "后台没有在播放期间继续生成后面的段")
                self.assertEqual(len(self.calls), 3, "三段都应由后台队列完成")

                ws.send_json({"type": "ai_finished", "index": 0})
                self._next_frame(ws, "audio", lambda f: f.get("index") == 1)
                self.assertEqual(len(self.calls), 3, "播放已有音频时不应再合成")

    def test_background_failure_reports_and_keeps_queue_moving(self):
        """某段失败：前台收到明确错误而不是一直等；后台继续做后面的段。"""
        from fastapi.testclient import TestClient

        def flaky_generate(engine, **kwargs):
            self.calls.append(kwargs)
            if "第二段" in kwargs.get("text", ""):
                raise RuntimeError("引擎炸了")
            return GenerationResult(
                audio_bytes=_wav_bytes(0.4),
                output_format="wav",
                generation_seconds=0.01,
                duration_seconds=0.4,
                resolved_speakers=[],
            )

        server_mod.generate_single_with_pauses = flaky_generate

        with TestClient(self.app) as client:
            sid, session_dir = self._start(
                client, "Bowen: 第一段。\n\nBowen: 第二段。\n\nBowen: 第三段。",
            )
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                self.assertTrue(
                    _wait_until(lambda: (session_dir / "seg_0002.wav").exists()),
                    "后台遇到失败后仍应继续做后面的段",
                )
                self._next_frame(ws, "audio", lambda f: f.get("index") == 0)
                ws.send_json({"type": "ai_finished", "index": 0})
                error = self._next_frame(ws, "error")
                self.assertIn("第 2 段", error["message"])
                self.assertIn("引擎炸了", error["message"])

    def test_rerecord_from_start_index_keeps_earlier_segments(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app) as client:
            sid, session_dir = self._start(
                client,
                "Bowen: 第一段。\n\nAaron: 第二段真人。\n\nAaron: 第三段真人。\n\nBowen: 第四段。",
            )
            # 模拟“前面已经演完”：所有段都有音频，合并产物也已导出。
            for index in range(4):
                _write_wav(session_dir / f"seg_{index:04d}.wav", 0.4)
            for stale in ("final.wav", "final.m4a", "chapters.json", "chapters.cue"):
                (session_dir / stale).write_bytes(b"old")
            # 演播已经结束/停止，重录仍然要能接上。
            client.post(f"/api/live/{sid}/stop")

            with client.websocket_connect(f"/ws/live/{sid}?start_index=1") as ws:
                frame = self._next_frame(ws, "segment_start")
                self.assertEqual(frame["index"], 1, "应从指定的第 2 段开始重演")
                self.assertTrue(
                    (session_dir / "seg_0000.wav").exists(),
                    "重录点之前的音频必须保留",
                )
                self.assertFalse(
                    (session_dir / "seg_0001.wav").exists(),
                    "重录点及其之后的音频应被丢弃",
                )
                self.assertFalse((session_dir / "seg_0002.wav").exists())
                # 旧合并产物必须一起清掉，否则下载到的还是重录前的整场。
                for stale in ("final.wav", "final.m4a", "chapters.json", "chapters.cue"):
                    self.assertFalse(
                        (session_dir / stale).exists(), f"{stale} 应随重录失效",
                    )

    def test_rerecord_replaces_audio_and_bumps_url_version(self):
        """重录必须真的换掉磁盘上的声音，并给前台一个新的 audio_url。"""
        from fastapi.testclient import TestClient

        short_pcm = b"\x11\x11" * 3200    # 0.2s @16k mono
        long_pcm = b"\x22\x22" * 8000     # 0.5s @16k mono

        with TestClient(self.app) as client:
            sid, session_dir = self._start(client, "Aaron: 真人段。")
            with client.websocket_connect(f"/ws/live/{sid}") as ws:
                self._next_frame(ws, "record_start", lambda f: f.get("index") == 0)
                ws.send_bytes(short_pcm)
                ws.send_json({"type": "record_done", "index": 0})
                first = self._next_frame(ws, "segment_done", lambda f: f.get("index") == 0)
                first_url = first["audio_url"]
                self.assertIn("?v=", first_url, "audio_url 必须带版本号")
                first_bytes = client.get(first_url).content
                # 单段会话录完就会收尾；不关连接，模拟前台还挂着旧 WS。
                self._next_frame(ws, "finished")

                # 非演播状态下重录第 1 段：新连接会接管旧驱动（前端“重录这一段”）。
                with client.websocket_connect(f"/ws/live/{sid}?start_index=0") as ws2:
                    self._next_frame(ws2, "record_start", lambda f: f.get("index") == 0)
                    ws2.send_bytes(long_pcm)
                    ws2.send_json({"type": "record_done", "index": 0})
                    second = self._next_frame(ws2, "segment_done", lambda f: f.get("index") == 0)
                    second_url = second["audio_url"]

                    self.assertNotEqual(first_url, second_url, "重录后 URL 必须变，否则前台会放旧缓存")
                    second_bytes = client.get(second_url).content
                    self.assertNotEqual(first_bytes, second_bytes, "重录后音频内容没有真的被替换")

                    # 重新拉详情（相当于不刷新页面只重新取一次数据）也应是新版本。
                    detail = client.get(f"/api/live/{sid}").json()
                    detail_url = detail["segments"][0]["audio_url"]
                    self.assertNotEqual(detail_url, first_url)
                    self.assertEqual(
                        client.get(detail_url).content, second_bytes,
                    )

            stored = (session_dir / "seg_0000.wav").read_bytes()
            self.assertEqual(stored, second_bytes)
            # 缓存头：同名文件被覆盖时浏览器不能直接吃旧副本。
            response = client.get(second_url)
            self.assertIn("no-cache", response.headers.get("cache-control", ""))


if __name__ == "__main__":
    unittest.main()
