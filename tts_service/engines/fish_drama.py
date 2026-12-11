"""Fish Audio Drama 3 远程引擎（omlx / mlx-audio，OpenAI 兼容 /v1/audio/speech）。

Drama 3 是“可以导演”的 TTS：台词里直接写表演指令即可，模型会照做：

- 方括号指令：``[sighs]``、``[barely holding it together]``、``[像是在强忍眼泪]``
- 成对标签：``<whisper>…</whisper>``、``<emphasis>``、``<soft>``、``<fast>``、
  ``<slow>``、``<stress>``、``<forceful>``
- 中途换语种：``<english>…</english>`` 等；音素标注：``<|phoneme_start|>…<|phoneme_end|>``

这些标记都是普通文本，本引擎原样透传，不做任何清洗。

调用骨架沿用 OmniVoice 的 OpenAI 兼容实现（参考音频克隆 + 分段朗读），
只替换请求体，因此这里继承它而不是复制一份 HTTP 代码。
"""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import soundfile as sf

from .base import _read_wav_float, _resample_array
from .omnivoice import OmniVoiceRemoteEngine

# Drama 3 对“连续全大写英文”会漏读：实测 "PRISM-INSIGHT"、"PRISM INSIGHT"
# 只念出前半段，而 "Prism-Insight" / "prism-insight" 能完整念出。
# 缩略词（AI/GPU/API…）单独出现时发音正常，必须保留原样。
_ABBREVIATIONS = {
    "AI", "API", "ASR", "CPU", "CTO", "CEO", "CFO", "CPI", "ETF", "GDP",
    "GPU", "HTTP", "HTTPS", "ID", "IPO", "JSON", "LLM", "MCP", "NPU", "OK",
    "RAG", "SDK", "SQL", "TPU", "TTS", "UI", "URL", "USB", "UX", "YAML",
}
# 连字符连接的复合词，或用空格相连的多个全大写词。
_UPPER_COMPOUND_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]*(?:(?:-|\s+)[A-Z][A-Z0-9]*)+(?![A-Za-z0-9])"
)
_UPPER_TOKEN_RE = re.compile(r"[A-Z][A-Z0-9]*")


def normalize_spoken_text(text: str) -> str:
    """把全大写复合名转成 Title Case，避免 Drama 3 吞掉后半段。

    只改写给模型的文本，不改段落里显示的原文。
    """

    def title(match: re.Match[str]) -> str:
        run = match.group(0)
        if not ("-" in run or " " in run):
            return run
        return _UPPER_TOKEN_RE.sub(
            lambda token: token.group(0)
            if token.group(0) in _ABBREVIATIONS
            else token.group(0).capitalize(),
            run,
        )

    return _UPPER_COMPOUND_RE.sub(title, text)


# Drama 3 把 `ref_text` 当作「已经说过的上文」，会顺着它往下念。参考音频的
# 转写稿经常正好是主播的开场白，于是念到那句台词时会把整份稿子续读完
# （实测 20 字台词输出 9.4 秒，内容是上一期节目）。
#
# 实测它并不校验 `ref_text` 与参考音频是否逐字一致，只要求非空：
# 给一段中性转写，同一句台词从 9.38 秒回到 2.69 秒，且不再依赖台词与参考稿
# 是否重叠。参考音频本身仍参与音色克隆，不受影响。
NEUTRAL_REF_TEXT = "这是一段用于音色克隆的参考录音，内容与本次朗读无关。"


class FishDramaRemoteEngine(OmniVoiceRemoteEngine):
    """mlx-community/fish-audio-drama-3 系列模型。"""

    DEFAULT_MODEL = "fish-audio-drama-3-4bit"
    # 远端（mlx-audio）输出 44.1 kHz；本工程其余链路都按 24 kHz 组装，
    # 这里统一重采样，避免拼停顿/混音时采样率不一致。
    DEFAULT_SAMPLE_RATE = 24000
    # Drama 3 自己会按需切分长文本，并带着前一块的音频继续生成。工程侧若再
    # 按句切分，第一句恰好是参考文本的前缀时会触发“续读”：实测把
    # 「欢迎…我是宽粉。今天…哪一步？」切成两句后，第一句的音频就把第二句
    # 也念了一遍，第二句再念一遍。整段一次送入即可避免。
    split_sentences_for_pauses = False

    def __init__(self, config, sample_manager):
        super().__init__(config, sample_manager)
        self.base_url = getattr(
            config.model, "fish_base_url", "http://192.168.2.102:8000",
        ).rstrip("/")

    def _call_remote(
        self,
        text: str,
        wav_path: Path,
        ref_text: str,
        output_format: str,
        instructions: Optional[str] = None,
    ) -> bytes:
        with open(wav_path, "rb") as handle:
            audio_b64 = base64.b64encode(handle.read()).decode()
        payload: dict = {
            "model": getattr(
                self.config.model, "fish_model_id", self.DEFAULT_MODEL,
            ),
            "input": normalize_spoken_text(text),
            # ref_text 必须非空，但内容不影响音色；用中性转写可彻底避免
            # 「台词是参考稿前缀 → 续读」。见 NEUTRAL_REF_TEXT 的说明。
            "ref_text": NEUTRAL_REF_TEXT,
            "ref_audio": audio_b64,
            "response_format": "wav",
            # Drama 3 的推荐采样参数（见模型卡）。
            "temperature": float(getattr(self.config.model, "fish_temperature", 0.7)),
            "top_p": float(getattr(self.config.model, "fish_top_p", 0.7)),
            "top_k": int(getattr(self.config.model, "fish_top_k", 30)),
        }
        # 注意：Drama 3 明确不支持 speed（mlx-audio 会抛 "does not support
        # speed control"），所以这里绝不带 speed；角色语速统一由
        # generate_single_with_pauses 的 ffmpeg atempo 处理。
        language = str(getattr(self.config.model, "fish_language", "") or "").strip()
        if language:
            payload["language"] = language
        if instructions:
            payload["instructions"] = instructions
        request = urllib.request.Request(
            f"{self.base_url}/v1/audio/speech",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._request_headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                audio_bytes = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Fish Drama 3 HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Fish Drama 3 connection failed: {exc.reason}") from exc

        if output_format != "wav":
            return audio_bytes
        return self._resample_to_native_rate(audio_bytes)

    def _request_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = str(getattr(self.config.model, "fish_api_key", "") or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _resample_to_native_rate(self, audio_bytes: bytes) -> bytes:
        """把远端音频重采样成工程统一采样率（24 kHz）。"""
        parsed = _read_wav_float(audio_bytes)
        if parsed is None:
            return audio_bytes
        audio, rate = parsed
        if rate == self.DEFAULT_SAMPLE_RATE:
            return audio_bytes
        resampled = _resample_array(audio, rate, self.DEFAULT_SAMPLE_RATE)
        buffer = io.BytesIO()
        sf.write(buffer, resampled, self.DEFAULT_SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return buffer.getvalue()