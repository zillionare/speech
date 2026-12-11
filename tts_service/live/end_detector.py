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


# 自动收段：说完 90% 且静下来接近 1 秒即可收，而不是等 token 数补齐。
# 收段后录音尾部的静音会被裁掉（见 server._trim_pcm_silence），因此这里可以
# 取较短的值：判定越快，真人说完到下一段开始之间的空档越小。
AUTO_COMPLETE_MIN_RATIO = 0.90
AUTO_COMPLETE_SILENCE_MS = 600

# 结尾覆盖率：长段落在中途停顿、或 ASR 多吐了几个词时，整体对齐率可能已经很高，
# 但用户其实还没说完。必须确认“结尾那段话”已经说到了，才能收段。
TAIL_MIN_RATIO = 0.80      # 结尾覆盖率门槛
TAIL_RATIO_SPAN = 0.15     # 结尾取目标文本的 15%
TAIL_RATIO_MIN_TOKENS = 6  # 至少取 6 个 token
TAIL_RATIO_MAX_TOKENS = 30 # 最多取 30 个 token
# 结尾一直没被识别出来、但已经安静很久：认定说完了（防止 ASR 漏结尾导致卡死）。
AUTO_COMPLETE_FORCED_SILENCE_MS = 3000


def tail_completion_ratio(asr_text: str, target_text: str) -> float:
    """目标文本**结尾**那一段被说到的比例（0~1）。

    取目标末尾 ``max(6, 15%)`` 个 token（上限 30），与整段转写求 LCS。
    用户还在说中间部分时，结尾 token 尚未出现，这个值会明显偏低，
    因此可以用它挡住“对齐率够了但其实没说完”的误收段。
    """
    asr_tokens = tokenize_text(asr_text)
    target_tokens = tokenize_text(target_text)
    if not target_tokens:
        return 0.0
    span = min(
        len(target_tokens),
        TAIL_RATIO_MAX_TOKENS,
        max(TAIL_RATIO_MIN_TOKENS, int(len(target_tokens) * TAIL_RATIO_SPAN)),
    )
    tail = target_tokens[-span:]
    matched = longest_common_subsequence_length(asr_tokens, tail)
    return matched / len(tail)


def should_auto_complete(
    ratio: float,
    asr_tokens: int,
    target_tokens: int,
    silence_ms: int,
    tail_ratio: float = 1.0,
) -> bool:
    """Whether a live take can be closed automatically.

    ``ratio`` is the LCS alignment against the target text.  The fast path
    keeps the original rule (all tokens spoken, ratio >= 0.85).  The second
    path exists because ASR routinely drops one final particle or an English
    word: the token count then stays one or two short *forever*, and a take
    that reached 93% would hang instead of advancing.  Speaking almost
    everything and falling silent is a strong enough signal to close.

    ``tail_ratio`` (see :func:`tail_completion_ratio`) guards long takes: a
    pause in the middle of a paragraph, or an ASR result that pads the token
    count, must not close the take before the speaker reaches the last words.
    """
    if ratio < 0.85:
        return False
    if tail_ratio < TAIL_MIN_RATIO:
        # 结尾没说到：可能还在说，也可能 ASR 把结尾吞了。
        # 只有“已经安静很久”才认作说完，避免卡死在 9x%。
        return (
            ratio >= AUTO_COMPLETE_MIN_RATIO
            and silence_ms >= AUTO_COMPLETE_FORCED_SILENCE_MS
        )
    if asr_tokens >= target_tokens:
        return True
    return (
        ratio >= AUTO_COMPLETE_MIN_RATIO
        and silence_ms >= AUTO_COMPLETE_SILENCE_MS
    )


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
