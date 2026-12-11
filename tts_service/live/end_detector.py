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

# 读到哪了：用固定长度 N 的滑动窗口判断，而不是按目标文本的百分比。
#
# 按百分比取（原先取末尾 15%，上限 30）在长文上会失灵：窗口随目标长度放大，
# ASR 只识别到前 85% 时窗口里几乎全是没读到的字，覆盖率长期贴地，收段只能
# 一路退到 3 秒强制静音——用户听感就是“说完很久才停”。
#
# 固定 N 个 token 的窗口只关心「最后 N 个字读到了没有」，长文与短文的判据
# 因此一致：读到哪儿，窗口就跟着滑到哪儿。
TAIL_WINDOW_TOKENS = 10    # 滑动窗口大小（中文按字、英文按词）
# 窗口覆盖率门槛。0.6 的含义：目标最后 10 个字里，听到 6 个以上就算读到了
# 结尾（ASR 常漏掉「的/了」这类虚词，取 1.0 会永远收不了段）。
TAIL_MIN_RATIO = 0.60
# 短目标（≤ 两个窗口）单独一套判据：百分比在几个 token 上过于苛刻。
# 只要结尾读到了、且只差不超过这么多个 token，就认作说完。
TAIL_SHORT_TAIL_RATIO = 0.60
TAIL_SHORT_MAX_MISSING = 2
# 窗口一直没被识别出来、但已经安静很久：认定说完了（防止 ASR 漏结尾导致卡死）。
AUTO_COMPLETE_FORCED_SILENCE_MS = 3000


def tail_completion_ratio(asr_text: str, target_text: str) -> float:
    """输入音频「读到了目标的结尾没有」（0~1），固定窗口滑动判断。

    两边都取末尾 ``TAIL_WINDOW_TOKENS`` 个 token 求 LCS：

    - ASR 说到一半时，它的末尾在目标的**前面**，与目标末尾的窗口对不上；
    - 真正说完时，两边末尾窗口高度重合。

    这个判据与目标长短无关。原先用「目标末尾 15%、上限 30」去对整段 ASR，
    窗口会随长度放大：115 字的段落在识别到 85% 时覆盖率仍只有 0.18，
    收段只能退到 3 秒强制静音。
    """
    asr_tokens = tokenize_text(asr_text)
    target_tokens = tokenize_text(target_text)
    if not target_tokens or not asr_tokens:
        return 0.0
    span = min(len(target_tokens), TAIL_WINDOW_TOKENS)
    tail = target_tokens[-span:]
    # 只拿 ASR 的末尾窗口去比：中间内容说没说到由整体 ratio 管。
    probe = asr_tokens[-span:]
    matched = longest_common_subsequence_length(probe, tail)
    return matched / len(tail)


def spoken_progress(asr_text: str, target_text: str) -> int:
    """识别到的内容在目标文本里推进到第几个 token（滑动定位）。

    在目标里找与「ASR 末尾 ``TAIL_WINDOW_TOKENS`` 个 token」最匹配的位置，
    返回该位置的结束下标。用于判断「用户读到哪儿了」，与目标长短无关。
    """
    asr_tokens = tokenize_text(asr_text)
    target_tokens = tokenize_text(target_text)
    if not target_tokens or not asr_tokens:
        return 0
    window = min(len(asr_tokens), TAIL_WINDOW_TOKENS * 2)
    probe = asr_tokens[-window:]
    best_end = 0
    best_score = 0
    for end in range(1, len(target_tokens) + 1):
        start = max(0, end - len(probe))
        segment = target_tokens[start:end]
        score = longest_common_subsequence_length(probe, segment)
        # 同样得分取更靠后的位置：ASR 的尾巴更可能对应目标的后段。
        if score >= best_score:
            best_score = score
            best_end = end
    return best_end


def _short_target_done(
    ratio: float,
    asr_tokens: int,
    target_tokens: int,
    silence_ms: int,
    tail_ratio: float,
) -> bool:
    """短台词（≤ 两个窗口）的收段判定。

    短句没有“中间”可言：窗口就是整句，tail 与 ratio 测的是同一件事，
    用百分比会过度苛刻——6 个 token 的「大家好，我是 Aaron。」ASR 漏掉
    开头「大家」就只剩 4/6 = 0.67，任何静音都不收段，只能手动点结束。

    改用「缺了几个 token」这把绝对尺子：

    - 已经读到结尾（tail 达标）且只差 1–2 个 token：说完就收；
    - token 数与目标一致：整句都识别到了，立即收（与长句同一语义）；
    - 差得更多：要求整句基本对齐；
    - 其余情况都必须真的安静下来。
    """
    if asr_tokens >= target_tokens and ratio >= 0.85:
        return True
    if silence_ms < AUTO_COMPLETE_SILENCE_MS:
        return False
    missing = max(0, target_tokens - asr_tokens)
    tail_ok = tail_ratio >= TAIL_SHORT_TAIL_RATIO
    if tail_ok and missing <= TAIL_SHORT_MAX_MISSING:
        return True
    return ratio >= 0.85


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
    if target_tokens <= TAIL_WINDOW_TOKENS * 2:
        return _short_target_done(
            ratio, asr_tokens, target_tokens, silence_ms, tail_ratio,
        )
    if ratio < 0.85:
        return False
    if asr_tokens >= target_tokens:
        # token 数与目标完全一致，说明整句都识别到了：结尾自然已经说到，
        # 不必再等 tail_ratio。长句上 tail_ratio 很不灵敏——实测 115 字
        # 的段落在识别到 85% 时 tail 仍只有 0.18，会一路掉到 3 秒强制静音，
        # 用户听感就是“说完很久才收段”。
        return True
    if tail_ratio < TAIL_MIN_RATIO:
        # 结尾没说到：可能还在说，也可能 ASR 把结尾吞了。
        # 只有“已经安静很久”才认作说完，避免卡死在 9x%。
        return (
            ratio >= AUTO_COMPLETE_MIN_RATIO
            and silence_ms >= AUTO_COMPLETE_FORCED_SILENCE_MS
        )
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
