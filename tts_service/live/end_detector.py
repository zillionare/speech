"""End-of-speech detector for live recording.

Full implementation of LCS alignment, VAD, trigger state machine, and debounce.
Tests must import and call these functions, never reimplement.

Full spec: .project/specs/spec.md SPEC-008.
"""

from __future__ import annotations

import time
from typing import Optional


def normalize_text(text: str) -> str:
    """Normalize text for alignment comparison.

    - Strip whitespace
    - Convert traditional Chinese to simplified (zhconv, optional)
    - Remove punctuation
    - Lowercase
    """
    import re
    try:
        import zhconv
        text = zhconv.convert(text, "zh-cn")
    except ImportError:
        pass
    text = re.sub(r"[^\w]", "", text)
    return text.strip().lower()


def longest_common_subsequence_length(a: str, b: str) -> int:
    """Compute the length of the longest common subsequence of two strings."""
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    # Use rolling array for O(min(m,n)) space
    if m < n:
        a, b = b, a
        m, n = n, m
    prev = [0] * (n + 1)
    for i in range(m):
        curr = [0] * (n + 1)
        for j in range(n):
            if a[i] == b[j]:
                curr[j + 1] = prev[j] + 1
            else:
                curr[j + 1] = max(curr[j], prev[j + 1])
        prev = curr
    return prev[n]


def tokenize_text(text: str) -> list[str]:
    """Normalize and tokenize text for alignment.

    - Strip whitespace and control characters
    - Convert traditional Chinese to simplified (zhconv, optional)
    - Lowercase
    - Remove punctuation
    - Group consecutive ASCII letters/digits into words
    - Treat every other character (e.g. CJK) as a single token
    """
    import unicodedata

    try:
        import zhconv
        text = zhconv.convert(text, "zh-cn")
    except ImportError:
        pass
    text = text.lower()
    tokens: list[str] = []
    word_buf: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        # Skip punctuation and whitespace/control characters
        if cat.startswith("P") or cat.startswith("Z") or cat.startswith("C"):
            if word_buf:
                tokens.append("".join(word_buf))
                word_buf = []
            continue
        if ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            word_buf.append(ch)
        else:
            if word_buf:
                tokens.append("".join(word_buf))
                word_buf = []
            tokens.append(ch)
    if word_buf:
        tokens.append("".join(word_buf))
    return tokens


# ASR 在静音/噪声上常见的纯语气词幻觉，例如连续输出“嗯嗯嗯”“呃……”。
_FILLER_CHARS = frozenset("嗯呃额哦噢唔呣唉哎啊")
_FILLER_PUNCT = frozenset(" \t\r\n，。、；：！？,.!?;:…—~～“”‘’\"'()（）【】[]{}-_")


def is_filler_text(text: str) -> bool:
    """判断文本是否只由语气词/标点组成（静音幻觉），空文本也算。

    这类结果不应写入转写记录，否则提词和对齐会被“嗯嗯嗯”污染。
    """
    stripped = text.strip()
    if not stripped:
        return True
    return all(ch in _FILLER_CHARS or ch in _FILLER_PUNCT for ch in stripped)


def compute_alignment_ratio(asr_text: str, target_text: str) -> float:
    """Compute alignment ratio using token-level LCS.

    ratio = len(LCS(tokenize(asr), tokenize(target))) / max(1, len(tokenize(target)))
    """
    asr_tokens = tokenize_text(asr_text)
    target_tokens = tokenize_text(target_text)
    if not target_tokens:
        return 0.0
    lcs_len = longest_common_subsequence_length(asr_tokens, target_tokens)
    return lcs_len / len(target_tokens)


class EndDetector:
    """Detects when a live speaker has finished speaking.

    Call update_vad() with each audio frame's dBFS.
    Call update_asr() with each ASR partial result.
    Call on_speech_start() / on_speech_end() for lifecycle events.
    """

    def __init__(
        self,
        target_text: str,
        silence_db_threshold: float = -45.0,
        end_near_threshold: float = 0.85,
        end_alignment_threshold: float = 0.98,
        end_silence_ms: int = 300,
        force_end_silence_ms: int = 4000,
        silence_only_end_ms: int = 800,
        debounce_ms: int = 200,
    ):
        self.target = target_text
        self.normalized_target = normalize_text(target_text)
        self.silence_db_threshold = silence_db_threshold
        self.end_near_threshold = end_near_threshold
        self.end_alignment_threshold = end_alignment_threshold
        self.end_silence_ms = end_silence_ms
        self.force_end_silence_ms = force_end_silence_ms
        self.silence_only_end_ms = silence_only_end_ms
        self.debounce_ms = debounce_ms

        self.silence_ms = 0
        self.is_speaking = False
        self.alignment_ratio = 0.0
        self.last_trigger: Optional[str] = None
        self.last_trigger_time: float = 0.0
        self._end_near_triggered = False
        self._speech_seen = False

    def reset(self) -> None:
        """Reset all state for a new recording segment."""
        self.silence_ms = 0
        self.is_speaking = False
        self.alignment_ratio = 0.0
        self.last_trigger = None
        self.last_trigger_time = 0.0
        self._end_near_triggered = False
        self._speech_seen = False

    def on_speech_start(self) -> None:
        """Called when VAD detects speech onset."""
        self.is_speaking = True
        self._speech_seen = True
        self.silence_ms = 0

    def on_speech_end(self) -> None:
        """Called when VAD detects speech offset."""
        self.is_speaking = False

    def update_vad(self, dbfs: float, frame_ms: int = 20) -> None:
        """Update VAD state with a frame's dBFS level."""
        if dbfs < self.silence_db_threshold:
            self.silence_ms += frame_ms
            if self.is_speaking and self.silence_ms > 50:
                self.on_speech_end()
        else:
            if not self.is_speaking:
                self.on_speech_start()
            self.silence_ms = 0

    def update_asr(self, asr_text: str) -> Optional[str]:
        """Update alignment with ASR text and check trigger conditions.

        Returns one of: 'end_near', 'end', 'user_skipped', or None.
        """
        self.alignment_ratio = compute_alignment_ratio(asr_text, self.target)

        now = time.time()
        if self.last_trigger and now - self.last_trigger_time < self.debounce_ms / 1000.0:
            return None

        # Stuck / force end (highest priority)
        if self._speech_seen and self.silence_ms >= self.force_end_silence_ms:
            self.last_trigger = "user_skipped"
            self.last_trigger_time = now
            return "user_skipped"

        # End trigger: alignment + silence OR long silence alone
        if (self.alignment_ratio >= self.end_alignment_threshold
                and self.silence_ms >= self.end_silence_ms):
            self.last_trigger = "end"
            self.last_trigger_time = now
            return "end"

        if self._speech_seen and self.silence_ms >= self.silence_only_end_ms:
            self.last_trigger = "end"
            self.last_trigger_time = now
            return "end"

        # End-near trigger for prefetch
        if self.alignment_ratio >= self.end_near_threshold and not self._end_near_triggered:
            self._end_near_triggered = True
            self.last_trigger = "end_near"
            self.last_trigger_time = now
            return "end_near"

        return None
