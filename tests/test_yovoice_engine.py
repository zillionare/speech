"""Unit tests for the remote yovoice engine (no real network access)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from tts_service.config import Config
from tts_service.engines.yovoice_remote import (
    YovoiceRemoteEngine,
    _reference_upload_bytes,
    _smooth_reference_pauses,
)
from tts_service.sample_manager import SampleManager


class _Response:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self.body


class _Router:
    """Fake urlopen that answers the /v1/voices and /v1/generate endpoints."""

    def __init__(self, upload_body: bytes, generate_body: bytes):
        self.upload_body = upload_body
        self.generate_body = generate_body
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        if "/v1/voices" in request.full_url:
            return _Response(self.upload_body)
        if "/v1/generate" in request.full_url:
            return _Response(self.generate_body)
        raise AssertionError(f"unexpected URL: {request.full_url}")

    def by_path(self, path: str) -> list:
        return [r for r in self.requests if path in r.full_url]


def _wav_bytes() -> bytes:
    output = io.BytesIO()
    sf.write(output, np.zeros(2400, dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
    return output.getvalue()


def _make_engine(token: str = "") -> YovoiceRemoteEngine:
    config = Config()
    config.model.yovoice_base_url = "http://127.0.0.1:8080"
    config.model.yovoice_model_id = "index-2.5-q8"
    config.model.yovoice_api_token = token
    config.model.stereo = False
    config.model.spatial_jitter = False
    voices_dir = Path(tempfile.mkdtemp())
    (voices_dir / "Aaron.txt").write_text("这是参考文本。", encoding="utf-8")
    sf.write(voices_dir / "Aaron.wav", np.zeros(2400, dtype=np.float32), 24000)
    manager = SampleManager(voices_dir, "Aaron")
    return YovoiceRemoteEngine(config, manager)


class YovoiceEngineTests(unittest.TestCase):
    def test_upload_once_and_reuse_voice_id(self):
        engine = _make_engine()
        router = _Router(
            json.dumps({"id": "voice-123"}).encode(),
            _wav_bytes(),
        )
        with patch("tts_service.engines.yovoice_remote.urllib.request.urlopen", router):
            engine.generate_single("你好。", None, "wav")
            engine.generate_single("再见。", None, "wav")

        uploads = router.by_path("/v1/voices")
        generates = router.by_path("/v1/generate")
        self.assertEqual(len(uploads), 1)
        self.assertEqual(len(generates), 2)
        self.assertEqual(uploads[0].full_url, "http://127.0.0.1:8080/v1/voices?name=Aaron.normal")

    def test_generate_payload_contains_text_model_and_voice(self):
        engine = _make_engine()
        router = _Router(
            json.dumps({"id": "voice-123"}).encode(),
            _wav_bytes(),
        )
        with patch("tts_service.engines.yovoice_remote.urllib.request.urlopen", router):
            result = engine.generate_single("第一句。", None, "wav")
            engine.generate_single("第二句。", None, "wav")

        payload = json.loads(router.by_path("/v1/generate")[0].data.decode())
        self.assertEqual(payload["text"], "第一句。")
        self.assertEqual(payload["modelId"], "index-2.5-q8")
        self.assertEqual(payload["voiceId"], "voice-123")
        # 参考音频的转写稿随请求发送，帮助模型对齐音色与韵律。
        self.assertEqual(payload["referenceText"], "这是参考文本。")
        self.assertEqual(result.output_format, "wav")

    def test_authorization_header_is_sent(self):
        token = "a" * 40
        engine = _make_engine(token=token)
        router = _Router(
            json.dumps({"id": "voice-123"}).encode(),
            _wav_bytes(),
        )
        with patch("tts_service.engines.yovoice_remote.urllib.request.urlopen", router):
            engine.generate_single("你好。", None, "wav")

        self.assertEqual(router.by_path("/v1/voices")[0].headers["Authorization"], f"Bearer {token}")
        self.assertEqual(router.by_path("/v1/generate")[0].headers["Authorization"], f"Bearer {token}")

    def test_http_failure_surfaces_as_runtime_error(self):
        engine = _make_engine()

        def boom(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, 500, "boom", {}, io.BytesIO(b"server error"),
            )

        with patch("tts_service.engines.yovoice_remote.urllib.request.urlopen", side_effect=boom):
            with self.assertRaises(RuntimeError) as ctx:
                engine.generate_single("你好。", None, "wav")
        self.assertIn("Yovoice HTTP 500", str(ctx.exception))

    def test_nested_voice_id_is_accepted(self):
        engine = _make_engine()
        router = _Router(
            json.dumps({"voice": {"id": "nested-42"}}).encode(),
            _wav_bytes(),
        )
        with patch("tts_service.engines.yovoice_remote.urllib.request.urlopen", router):
            engine.generate_single("你好。", None, "wav")

        payload = json.loads(router.by_path("/v1/generate")[0].data.decode())
        self.assertEqual(payload["voiceId"], "nested-42")


def _tone(seconds: float, sample_rate: int = 24000, amplitude: float = 0.3) -> np.ndarray:
    timeline = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    return amplitude * np.sin(2 * np.pi * 220 * timeline).astype(np.float32)


class ReferenceSmoothingTests(unittest.TestCase):
    def test_long_internal_silence_is_shortened(self):
        sr = 24000
        gap = int(0.30 * sr)
        audio = np.concatenate([_tone(0.30), np.zeros(gap, dtype=np.float32), _tone(0.30)])
        smoothed = _smooth_reference_pauses(audio, sr)
        removed = len(audio) - len(smoothed)
        self.assertGreater(removed, int(0.20 * sr))
        self.assertLess(removed, int(0.27 * sr))

    def test_short_breath_is_kept(self):
        sr = 24000
        audio = np.concatenate([
            _tone(0.30),
            np.zeros(int(0.06 * sr), dtype=np.float32),
            _tone(0.30),
        ])
        smoothed = _smooth_reference_pauses(audio, sr)
        self.assertEqual(len(smoothed), len(audio))

    def test_stereo_channels_are_preserved(self):
        sr = 24000
        mono = np.concatenate([
            _tone(0.20),
            np.zeros(int(0.25 * sr), dtype=np.float32),
            _tone(0.20),
        ])
        stereo = np.stack([mono, mono * 0.5], axis=1)
        smoothed = _smooth_reference_pauses(stereo, sr)
        self.assertEqual(smoothed.ndim, 2)
        self.assertEqual(smoothed.shape[1], 2)
        self.assertLess(len(smoothed), len(stereo))

    def test_upload_bytes_contain_the_smoothed_clip(self):
        directory = Path(tempfile.mkdtemp())
        path = directory / "voice.wav"
        sr = 24000
        audio = np.concatenate([
            _tone(0.30),
            np.zeros(int(0.30 * sr), dtype=np.float32),
            _tone(0.30),
        ])
        sf.write(path, audio, sr, subtype="PCM_16")
        payload = _reference_upload_bytes(path)
        with sf.SoundFile(io.BytesIO(payload)) as handle:
            uploaded = handle.read(dtype="float32", always_2d=True)
        self.assertLess(len(uploaded), len(audio))
        self.assertGreater(len(uploaded), int(0.40 * sr))


if __name__ == "__main__":
    unittest.main()
