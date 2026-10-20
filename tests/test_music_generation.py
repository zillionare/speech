"""音乐生成链路：引擎请求形状、音乐作品存储与界面状态映射。"""

from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from tts_service.config import Config
from tts_service.engines.yovoice_remote import YovoiceRemoteEngine
from tts_service.music_manager import MusicManager
from tts_service.podcast_manager import PodcastManager
from tts_service.sample_manager import SampleManager
from tts_service.yovoice_api import YovoiceBackend
from tts_service.yovoice_bridge import build_assets, build_state


def _wav_bytes(seconds: float = 0.1) -> bytes:
    output = io.BytesIO()
    sf.write(output, np.zeros(int(24000 * seconds), dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
    return output.getvalue()


def _music_draft(**overrides):
    draft = {
        "id": "m1",
        "kind": "music",
        "title": "夏夜便利店",
        "text": "city pop, warm synths, chill, female vocals",
        "lyrics": "[verse]\n晚风把招牌吹得一闪一闪",
        "instrumental": False,
        "synthesisLanguage": "zh",
        "modelId": "ace-step-1.5-turbo-bf16",
        "modelOptions": {"ace_step": {"duration_seconds": 60}},
    }
    draft.update(overrides)
    return draft


class _Response:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self.body


class MusicEngineTests(unittest.TestCase):
    def _engine(self, token: str = "") -> YovoiceRemoteEngine:
        config = Config()
        config.model.yovoice_base_url = "http://127.0.0.1:8080"
        config.model.yovoice_api_token = token
        voices_dir = Path(tempfile.mkdtemp())
        sf.write(voices_dir / "Aaron.wav", np.zeros(2400, dtype=np.float32), 24000)
        return YovoiceRemoteEngine(config, SampleManager(voices_dir, "Aaron"))

    def test_music_payload_carries_style_lyrics_and_options(self):
        engine = self._engine()
        captured = {}

        def fake(request, timeout=None):
            captured["payload"] = json.loads(request.data.decode())
            captured["url"] = request.full_url
            return _Response(_wav_bytes())

        with patch("tts_service.engines.yovoice_remote.urllib.request.urlopen", fake):
            audio = engine.generate_music(_music_draft())

        self.assertTrue(audio)
        self.assertEqual(captured["url"], "http://127.0.0.1:8080/v1/generate")
        payload = captured["payload"]
        self.assertEqual(payload["text"], "city pop, warm synths, chill, female vocals")
        self.assertEqual(payload["modelId"], "ace-step-1.5-turbo-bf16")
        self.assertEqual(payload["lyrics"], "[verse]\n晚风把招牌吹得一闪一闪")
        self.assertEqual(payload["synthesisLanguage"], "zh")
        self.assertEqual(payload["modelOptions"], {"ace_step": {"duration_seconds": 60}})
        self.assertNotIn("instrumental", payload)

    def test_instrumental_flag_and_token_are_forwarded(self):
        engine = self._engine(token="t" * 32)
        captured = {}

        def fake(request, timeout=None):
            captured["payload"] = json.loads(request.data.decode())
            captured["auth"] = request.headers["Authorization"]
            return _Response(_wav_bytes())

        with patch("tts_service.engines.yovoice_remote.urllib.request.urlopen", fake):
            engine.generate_music(_music_draft(instrumental=True, lyrics=""))

        self.assertTrue(captured["payload"]["instrumental"])
        self.assertNotIn("lyrics", captured["payload"])
        self.assertEqual(captured["auth"], f"Bearer {'t' * 32}")


class MusicManagerTests(unittest.TestCase):
    def _manager(self) -> MusicManager:
        root = Path(tempfile.mkdtemp())
        return MusicManager(root / "music", root)

    def test_draft_round_trip_and_generation_append(self):
        manager = self._manager()
        manager.save_draft(_music_draft())
        manager.append_generation("m1", {"id": "g1", "fileName": "music-g1.wav", "duration": 12.0})

        drafts = manager.list_drafts()
        self.assertEqual([d["id"] for d in drafts], ["m1"])
        self.assertEqual(drafts[0]["kind"], "music")
        self.assertIn("updatedAt", drafts[0])

        generations = manager.list_generations()
        self.assertEqual([g["id"] for g in generations], ["g1"])

    def test_saving_draft_keeps_existing_generations(self):
        manager = self._manager()
        manager.save_draft(_music_draft())
        manager.append_generation("m1", {"id": "g1", "fileName": "music-g1.wav"})
        manager.save_draft(_music_draft(title="改名"))
        self.assertEqual([g["id"] for g in manager.list_generations()], ["g1"])
        self.assertEqual(manager.list_drafts()[0]["title"], "改名")

    def test_update_lyric_times_and_delete_generation(self):
        manager = self._manager()
        manager.save_draft(_music_draft())
        manager.append_generation("m1", {"id": "g1", "fileName": "music-g1.wav"})
        self.assertTrue(manager.update_generation("g1", lyricTimes=[0.5, 3.2]))
        self.assertEqual(manager.generation("g1")["lyricTimes"], [0.5, 3.2])
        self.assertFalse(manager.update_generation("missing", lyricTimes=[1.0]))
        self.assertEqual(manager.delete_generation("g1"), "music-g1.wav")
        self.assertEqual(manager.list_generations(), [])

    def test_delete_draft_returns_audio_filenames(self):
        manager = self._manager()
        manager.save_draft(_music_draft())
        manager.append_generation("m1", {"id": "g1", "fileName": "music-g1.wav"})
        manager.append_generation("m1", {"id": "g2", "fileName": "music-g2.wav"})
        self.assertEqual(sorted(manager.delete_draft("m1")), ["music-g1.wav", "music-g2.wav"])
        self.assertEqual(manager.list_drafts(), [])


class MusicStateTests(unittest.TestCase):
    def test_build_state_includes_music_drafts_and_history(self):
        history = [{
            "id": "g1", "title": "夏夜便利店", "fileName": "music-g1.wav",
            "createdAt": "2026-01-01T00:00:00", "duration": 12.0, "settings": _music_draft(),
        }]
        state = build_state(
            projects=[], voices=[], preferences={},
            music_drafts=[_music_draft()], music_history=history,
        )
        self.assertEqual([d["id"] for d in state["drafts"]], ["m1"])
        self.assertEqual(state["drafts"][0]["kind"], "music")
        self.assertEqual([g["id"] for g in state["history"]], ["g1"])

    def test_build_assets_lists_music_generation(self):
        history = [{
            "id": "g1", "title": "夏夜便利店", "fileName": "music-g1.wav",
            "createdAt": "2026-01-01T00:00:00", "duration": 12.0, "settings": _music_draft(),
        }]
        assets = build_assets(projects=[], voices=[], voice_durations={}, music_history=history)
        self.assertEqual(len(assets), 1)
        self.assertEqual(assets[0]["kind"], "generation")
        self.assertEqual(assets[0]["fileName"], "music-g1.wav")
        self.assertEqual(assets[0]["projectKind"], "music")


class MusicBackendTests(unittest.TestCase):
    def _backend(self) -> tuple[YovoiceBackend, Path]:
        root = Path(tempfile.mkdtemp())
        config = Config()
        config.model.yovoice_base_url = "http://127.0.0.1:8080"
        voices_dir = root / "voices"
        voices_dir.mkdir()
        sf.write(voices_dir / "Aaron.wav", np.zeros(2400, dtype=np.float32), 24000)
        backend = YovoiceBackend(
            config=config,
            sample_manager=SampleManager(voices_dir, "Aaron"),
            podcast_manager=PodcastManager(root / "podcasts", root),
            outputs_dir=root,
            engine_provider=lambda: None,
            preferences_path=root / "preferences.json",
        )
        return backend, root

    def test_music_generation_start_writes_history_and_activity(self):
        backend, root = self._backend()
        captured = {}

        def fake_music(self, draft):
            captured["draft"] = draft
            return _wav_bytes(0.2)

        with patch.object(YovoiceRemoteEngine, "generate_music", fake_music):
            self.assertTrue(backend.handle("generation.start", _music_draft()))
            for _ in range(100):
                if backend.state()["activity"]["status"] != "running":
                    break
                time.sleep(0.02)

        activity = backend.state()["activity"]
        self.assertEqual(activity["status"], "completed")
        self.assertEqual(activity["projectId"], "m1")
        history = backend.state()["history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["settings"]["id"], "m1")
        self.assertTrue((root / history[0]["fileName"]).exists())
        self.assertEqual(captured["draft"]["modelOptions"], {"ace_step": {"duration_seconds": 60}})

    def test_music_draft_save_makes_it_appear_in_state(self):
        backend, _root = self._backend()
        backend.handle("draft.save", _music_draft())
        state = backend.state()
        self.assertEqual([d["id"] for d in state["drafts"]], ["m1"])
        self.assertEqual(state["drafts"][0]["lyrics"], _music_draft()["lyrics"])

    def test_lyric_times_are_persisted_on_music_version(self):
        backend, _root = self._backend()
        backend.music_manager.save_draft(_music_draft())
        backend.music_manager.append_generation("m1", {"id": "g1", "fileName": "music-g1.wav"})
        backend.handle("generation.lyricTimes", {"id": "g1", "times": [0.5, 2.0]})
        self.assertEqual(backend.music_manager.generation("g1")["lyricTimes"], [0.5, 2.0])

    def test_engine_version_is_reported_from_sidecar_status(self):
        backend, _root = self._backend()

        def fake(request, timeout=None):
            if request.full_url.endswith("/v1/status"):
                return _Response(json.dumps({
                    "engineVersion": "v0.9.1", "engineMinimum": "v0.7.4", "runtimeVersion": "v0.9.1",
                }).encode())
            return _Response(json.dumps({"catalog": [], "installed": []}).encode())

        with patch("tts_service.yovoice_api.urllib.request.urlopen", fake):
            result = backend.handle("state.get", {})
        self.assertEqual(result["engine"], {"version": "v0.9.1", "minimum": "v0.7.4"})
        self.assertEqual(result["state"]["runtimeVersion"], "v0.9.1")

    def test_media_delete_removes_music_version_and_file(self):
        backend, root = self._backend()
        backend.music_manager.save_draft(_music_draft())
        (root / "music-g1.wav").write_bytes(_wav_bytes())
        backend.music_manager.append_generation("m1", {"id": "g1", "fileName": "music-g1.wav"})
        backend.handle("media.delete", {"kind": "outputs", "id": "g1"})
        self.assertIsNone(backend.music_manager.generation("g1"))
        self.assertFalse((root / "music-g1.wav").exists())


if __name__ == "__main__":
    unittest.main()
