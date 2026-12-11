"""Tests for MiniMax provider configuration and API payloads."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from tts_service.config import Config, load_config, save_config_to_yaml
from tts_service.engines.fish_drama import NEUTRAL_REF_TEXT
from tts_service.engines.minimax import MiniMaxEngine
from tts_service.engines.omnivoice import OmniVoiceRemoteEngine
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


def _wav_bytes() -> bytes:
    output = io.BytesIO()
    samples = np.zeros(2400, dtype=np.float32)
    sf.write(output, samples, 24000, format="WAV", subtype="PCM_16")
    return output.getvalue()


class MiniMaxEngineTests(unittest.TestCase):
    def test_native_request_uses_t2a_v2_and_voice_controls(self):
        config = Config()
        config.model.minimax_api_key = "test-key"
        config.model.minimax_base_url = "https://api.minimaxi.com"
        config.model.minimax_model_id = "speech-2.8-hd"
        config.model.minimax_voice_id = "AaronTest"
        config.model.minimax_speed = 1.2
        config.model.minimax_emotion = "happy"
        config.model.stereo = False
        config.model.spatial_jitter = False
        manager = SampleManager(Path(tempfile.mkdtemp()), "Aaron")
        engine = MiniMaxEngine(config, manager)
        response_body = json.dumps({
            "data": {"audio": _wav_bytes().hex()},
            "base_resp": {"status_code": 0, "status_msg": "success"},
        }).encode()

        with patch(
            "tts_service.engines.minimax.urllib.request.urlopen",
            return_value=_Response(response_body),
        ) as request_mock:
            result = engine.generate_single("你好。", None, "wav")

        request = request_mock.call_args.args[0]
        payload = json.loads(request.data.decode())
        self.assertEqual(request.full_url, "https://api.minimaxi.com/v1/t2a_v2")
        self.assertEqual(payload["voice_setting"]["voice_id"], "AaronTest")
        self.assertEqual(payload["voice_setting"]["speed"], 1.2)
        self.assertEqual(payload["voice_setting"]["emotion"], "happy")
        self.assertEqual(result.output_format, "wav")

    def test_compatible_mode_uses_audio_speech_endpoint(self):
        config = Config()
        config.model.minimax_api_mode = "openai"
        config.model.minimax_api_key = "test-key"
        config.model.minimax_base_url = "http://127.0.0.1:4001"
        config.model.minimax_model_id = "minimax-speech-2.8-hd"
        config.model.minimax_voice_id = "alloy"
        config.model.stereo = False
        config.model.spatial_jitter = False
        manager = SampleManager(Path(tempfile.mkdtemp()), "Aaron")
        engine = MiniMaxEngine(config, manager)

        with patch(
            "tts_service.engines.minimax.urllib.request.urlopen",
            return_value=_Response(_wav_bytes()),
        ) as request_mock:
            engine.generate_single("你好。", None, "wav")

        request = request_mock.call_args.args[0]
        payload = json.loads(request.data.decode())
        self.assertEqual(request.full_url, "http://127.0.0.1:4001/v1/audio/speech")
        self.assertEqual(payload["model"], "minimax-speech-2.8-hd")
        self.assertEqual(payload["voice"], "alloy")

    def test_api_keys_are_stored_separately_from_config_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config = Config()
            config.model.qwen_api_key = "qwen-secret"
            config.model.minimax_api_key = "minimax-secret"
            save_config_to_yaml(config, str(config_path))

            yaml_text = config_path.read_text(encoding="utf-8")
            self.assertNotIn("qwen-secret", yaml_text)
            self.assertNotIn("minimax-secret", yaml_text)
            loaded = load_config(str(config_path))
            self.assertEqual(loaded.model.qwen_api_key, "qwen-secret")
            self.assertEqual(loaded.model.minimax_api_key, "minimax-secret")

    def test_omnivoice_sends_reference_audio_and_transcript(self):
        config = Config()
        config.model.omnivoice_base_url = "http://127.0.0.1:8002"
        config.model.omnivoice_model_id = "k2-fsa/OmniVoice"
        config.model.stereo = False
        config.model.spatial_jitter = False
        voices_dir = Path(tempfile.mkdtemp())
        (voices_dir / "Aaron.txt").write_text("这是参考文本。", encoding="utf-8")
        sf.write(voices_dir / "Aaron.wav", np.zeros(2400, dtype=np.float32), 24000)
        manager = SampleManager(voices_dir, "Aaron")
        engine = OmniVoiceRemoteEngine(config, manager)

        with patch(
            "tts_service.engines.omnivoice.urllib.request.urlopen",
            return_value=_Response(_wav_bytes()),
        ) as request_mock:
            result = engine.generate_single("你好。", None, "wav")

        request = request_mock.call_args.args[0]
        payload = json.loads(request.data.decode())
        self.assertEqual(request.full_url, "http://127.0.0.1:8002/v1/audio/speech")
        self.assertEqual(payload["model"], "k2-fsa/OmniVoice")
        self.assertEqual(payload["ref_text"], "这是参考文本。")
        self.assertTrue(payload["ref_audio"])
        self.assertEqual(result.output_format, "wav")


class FishDramaEngineTests(unittest.TestCase):
    """Fish Audio Drama 3：OpenAI 兼容接口 + 表演指令原样透传。"""

    def _engine(self, voices_dir: Path):
        from tts_service.engines.fish_drama import FishDramaRemoteEngine

        (voices_dir / "Aaron.txt").write_text("这是参考文本。", encoding="utf-8")
        sf.write(voices_dir / "Aaron.wav", np.zeros(2400, dtype=np.float32), 24000)
        config = Config()
        config.model.fish_base_url = "http://127.0.0.1:8000"
        config.model.fish_api_key = "1234"
        config.model.fish_model_id = "fish-audio-drama-3-4bit"
        config.model.fish_language = "chinese"
        config.model.stereo = False
        config.model.spatial_jitter = False
        manager = SampleManager(voices_dir, "Aaron")
        return FishDramaRemoteEngine(config, manager)

    def test_sends_reference_audio_and_drama_params(self):
        engine = self._engine(Path(tempfile.mkdtemp()))
        text = "[sighs] 这句用气声。<whisper>小声一点</whisper>"

        with patch(
            "tts_service.engines.fish_drama.urllib.request.urlopen",
            return_value=_Response(_wav_bytes()),
        ) as request_mock:
            result = engine.generate_single(text, None, "wav")

        request = request_mock.call_args.args[0]
        payload = json.loads(request.data.decode())
        self.assertEqual(request.full_url, "http://127.0.0.1:8000/v1/audio/speech")
        self.assertEqual(request.headers["Authorization"], "Bearer 1234")
        self.assertEqual(payload["model"], "fish-audio-drama-3-4bit")
        # 表演指令是普通文本，不能被清洗。
        self.assertEqual(payload["input"], text)
        # ref_text 必须是中性文本：Drama 3 会把它当作「已说过的上文」续读，
        # 参考稿若与台词重叠，就会念出参考稿的剩余部分（见 test_fish_ref_overlap）。
        self.assertEqual(payload["ref_text"], NEUTRAL_REF_TEXT)
        self.assertTrue(payload["ref_audio"])
        self.assertEqual(payload["language"], "chinese")
        self.assertAlmostEqual(payload["temperature"], 0.7)
        self.assertAlmostEqual(payload["top_p"], 0.7)
        self.assertEqual(payload["top_k"], 30)
        # Drama 3 不支持 speed（传非 1.0 会 400/500），必须完全不带该字段。
        self.assertNotIn("speed", payload)
        self.assertEqual(result.output_format, "wav")

    def test_uppercase_compound_is_title_cased(self):
        """连续全大写英文会被 Drama 3 吞掉后半段，发给模型前转 Title Case。"""
        from tts_service.engines.fish_drama import normalize_spoken_text

        engine = self._engine(Path(tempfile.mkdtemp()))
        text = "今天的主角是这个 PRISM-INSIGHT，以及 MCP 协议。"

        with patch(
            "tts_service.engines.fish_drama.urllib.request.urlopen",
            return_value=_Response(_wav_bytes()),
        ) as request_mock:
            engine.generate_single(text, None, "wav")

        payload = json.loads(request_mock.call_args.args[0].data.decode())
        self.assertEqual(payload["input"], "今天的主角是这个 Prism-Insight，以及 MCP 协议。")
        # 单个缩略词保持原样。
        self.assertEqual(normalize_spoken_text("我们用 AI 和 GPU。"), "我们用 AI 和 GPU。")
        self.assertEqual(normalize_spoken_text("AI-AGENT 与 RAG-PIPELINE"), "AI-Agent 与 RAG-Pipeline")

    def test_drama_gets_the_whole_text_in_one_call(self):
        """按句切分会让 Drama 3 沿着参考文本“续读”，整段只发一次。"""
        from tts_service.engines.base import generate_single_with_pauses

        engine = self._engine(Path(tempfile.mkdtemp()))
        text = (
            "欢迎收听本期的《量化好声音》，我是宽粉。"
            "今天我们的选题是：大语言模型和 Agent 进入量化交易领域快两年了，"
            "到底走到了哪一步？"
        )

        with patch(
            "tts_service.engines.fish_drama.urllib.request.urlopen",
            return_value=_Response(_wav_bytes()),
        ) as request_mock:
            generate_single_with_pauses(
                engine,
                text=text,
                voice="Aaron",
                pause_settings=Config().performance.pauses,
            )

        self.assertEqual(request_mock.call_count, 1)
        payload = json.loads(request_mock.call_args.args[0].data.decode())
        self.assertEqual(payload["input"], text)

    def test_resamples_remote_audio_to_project_rate(self):
        engine = self._engine(Path(tempfile.mkdtemp()))
        # 远端 mlx-audio 输出 44.1 kHz；工程其余链路按 24 kHz 组装。
        remote = io.BytesIO()
        sf.write(remote, np.zeros(44100, dtype=np.float32), 44100, format="WAV", subtype="PCM_16")

        with patch(
            "tts_service.engines.fish_drama.urllib.request.urlopen",
            return_value=_Response(remote.getvalue()),
        ):
            result = engine.generate_single("你好。", None, "wav")

        info = sf.info(io.BytesIO(result.audio_bytes))
        self.assertEqual(info.samplerate, 24000)
        self.assertAlmostEqual(info.duration, 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
