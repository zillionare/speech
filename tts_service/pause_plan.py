"""Text-aware pause planning for TTS performance.

The service used to insert one uniform gap between every pair of segments,
which makes AI dialogue sound rushed ("一句赶一句").  This module derives
pauses from the text itself:

* sentence-ending punctuation (，。！？；…) and sentence length
* speaker changes (a longer beat before the other person answers)
* an optional style preset (compact / natural / relaxed) with jitter

The same plan is consumed by live playback, offline generation and export so
that what the user hears matches what gets rendered.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .config import PauseSettings

# Punctuation groups (Chinese + common ASCII).
_ELLIPSIS = "…"
_QUESTION = "！？!?"
_PERIOD = "。."
_SEMICOLON = "；;"
_COLON = "：:"
_COMMA = "，,、"
_CLOSERS = "”’\"')）】》」』"
_SENTENCE_END = "。！？!?；;…"
# 真正会决定停顿长短的标点（引号/括号只影响切点安全，不参与计时）。
_PAUSE_PUNCT = set(_ELLIPSIS + _QUESTION + _PERIOD + _SEMICOLON + _COLON + _COMMA)
_ALL_PUNCT = _PAUSE_PUNCT | set(_CLOSERS)
# Clause punctuation: every clause ends here and gets an explicit pause.
_CLAUSE_PUNCT = "，,、：:"

_STYLE_SCALE = {
    "compact": 0.72,
    "natural": 1.0,
    "relaxed": 1.38,
    "fixed": 1.0,
}

# A sentence longer than this is split at a strong inner punctuation mark so
# the model does not have to read a run-on paragraph in one go.  Normal
# sentences (including the 60–90 character ones from our scripts) stay whole.
MAX_SENTENCE_CHARS = 160


def _style_scale(settings: PauseSettings) -> float:
    return _STYLE_SCALE.get(getattr(settings, "style", "natural"), 1.0)


def _clamp(value: float, settings: PauseSettings) -> int:
    low = 60
    high = max(low, int(getattr(settings, "max_ms", 1600)))
    return int(max(low, min(value, high)))


def _jitter(settings: PauseSettings, seed: Any, salt: Any) -> float:
    amount = float(getattr(settings, "jitter", 0.12))
    amount = max(0.0, min(amount, 0.5))
    if amount <= 0:
        return 1.0
    rng = random.Random(f"{seed}:{salt}")
    return rng.uniform(1.0 - amount, 1.0 + amount)


@dataclass(frozen=True)
class Beat:
    """One sentence handed to the engine.

    Kept as a small value object for callers that want the pause plan and the
    text together; ``kind`` is always ``"punctuation"`` now that 意群 breaks
    are no longer synthesized separately.
    """

    text: str
    kind: str = "punctuation"


def _period_is_internal(text: str, index: int) -> bool:
    """True for dots inside numbers, versions and domains (``3.5``, ``v0.9``)."""
    before = text[index - 1] if index > 0 else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    if before.isdigit() and after.isdigit():
        return True
    return before in _ASCII_TOKEN and after in _ASCII_TOKEN


_ASCII_TOKEN = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)


def split_sentences(text: str, max_chars: int = MAX_SENTENCE_CHARS) -> list[str]:
    """Split at sentence endings, keeping punctuation and closing quotes.

    Unlike a naive regex this keeps ``3.5``, ``nof1.ai`` and ``v0.9.1`` in one
    piece, so the model sees a real sentence instead of two fragments.  Only
    commas / colons are used as a fallback for run-on sentences longer than
    *max_chars*.
    """
    text = (text or "").strip()
    if not text:
        return []

    sentences: list[str] = []
    buffer: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        buffer.append(char)
        index += 1
        if char not in _SENTENCE_END:
            continue
        if char in _PERIOD and _period_is_internal(text, index - 1):
            continue
        # "……" / "..." is one ending, and "？！" stays together.
        if char in ".…":
            while index < len(text) and text[index] in ".…":
                buffer.append(text[index])
                index += 1
        else:
            while index < len(text) and text[index] in "。！？!?；;":
                buffer.append(text[index])
                index += 1
        while index < len(text) and (
            text[index] in _CLOSERS or text[index].isspace()
        ):
            buffer.append(text[index])
            index += 1
        sentence = "".join(buffer).strip()
        if sentence:
            sentences.append(sentence)
        buffer = []
    rest = "".join(buffer).strip()
    if rest:
        sentences.append(rest)
    return _split_long_sentences(sentences, max_chars)


def _split_long_sentences(sentences: Iterable[str], max_chars: int) -> list[str]:
    """Split only pathological run-on sentences, never normal ones."""
    limit = max(40, int(max_chars))
    result: list[str] = []
    for sentence in sentences:
        current = sentence
        while len(current) > limit:
            cut = _long_sentence_cut(current, limit)
            if cut is None:
                break
            result.append(current[:cut].strip())
            current = current[cut:].strip()
        if current:
            result.append(current)
    return [item for item in result if item]


def _long_sentence_cut(sentence: str, limit: int) -> int | None:
    positions = [
        index + 1
        for index, char in enumerate(sentence[: limit + 1])
        if char in _CLAUSE_PUNCT and 20 <= index + 1 <= limit
    ]
    if positions:
        return max(positions)
    positions = [
        index + 1 for index, char in enumerate(sentence) if char in _CLAUSE_PUNCT
    ]
    return min(positions) if positions else None


def split_units(text: str, settings: PauseSettings) -> list[Beat]:
    """Sentences as synthesis units; no 意群 breaking before synthesis."""
    return [Beat(sentence) for sentence in split_sentences(text)]


def _split_clauses(text: str) -> list[str]:
    """Split a sentence into clauses at comma/colon punctuation, keeping it.

    A colon between digits (``10:30``) is part of a number, not punctuation.
    """
    pieces: list[str] = []
    current = ""
    for index, char in enumerate(text):
        current += char
        if char not in _CLAUSE_PUNCT:
            continue
        if char in _COLON:
            before = text[index - 1] if index > 0 else ""
            after = text[index + 1] if index + 1 < len(text) else ""
            if before.isdigit() and after.isdigit():
                continue
        pieces.append(current)
        current = ""
    if current:
        pieces.append(current)
    return [piece for piece in pieces if piece.strip()]


def split_beats(text: str, max_chars: int = 40) -> list[str]:
    """Split text into sentence-sized "beats", keeping punctuation.

    Beats longer than *max_chars* are further split at clause punctuation so
    a single run-on sentence can still breathe.  Kept for callers that only
    need coarse sentence grouping; synthesis uses :func:`split_units`.
    """
    text = (text or "").strip()
    if not text:
        return []

    beats: list[str] = []
    for sentence in split_sentences(text, max_chars=max(1, int(max_chars))):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max(1, int(max_chars)):
            beats.append(sentence)
            continue
        chunks = _split_clauses(sentence)
        if len(chunks) <= 1:
            beats.append(sentence)
            continue
        current = ""
        for chunk in chunks:
            if current and len(current) + len(chunk) > max_chars:
                beats.append(current)
                current = chunk
            else:
                current += chunk
        if current:
            beats.append(current)
    return beats


def _last_significant_char(text: str) -> str:
    stripped = (text or "").rstrip()
    while stripped and (stripped[-1] in _CLOSERS or stripped[-1].isspace()):
        stripped = stripped[:-1]
    return stripped[-1] if stripped else ""


def pause_after_text(
    text: str,
    settings: PauseSettings,
    seed: Any = 0,
    salt: Any = 0,
) -> int:
    """Pause (milliseconds) that should follow one beat of speech."""
    last = _last_significant_char(text)
    if not last:
        return 0

    if last == _ELLIPSIS:
        base = settings.ellipsis_ms
    elif last in _QUESTION:
        base = settings.question_ms
    elif last in _PERIOD:
        base = settings.period_ms
    elif last in _SEMICOLON:
        base = settings.semicolon_ms
    elif last in _COLON:
        base = settings.colon_ms
    elif last in _COMMA:
        base = settings.comma_ms
    else:
        # No punctuation: keep a sentence-sized breath rather than running on.
        base = settings.period_ms

    length = len(re.sub(r"\s", "", text or ""))
    if length <= 6:
        base *= 0.7
    elif length >= 40:
        base *= 1.15

    base *= _style_scale(settings)
    base *= _jitter(settings, seed, salt)
    return _clamp(base, settings)


def _unit_text(item: Any) -> str:
    if isinstance(item, Beat):
        return item.text
    if isinstance(item, dict):
        return str(item.get("text") or "")
    return str(item)


def intra_pauses(
    beats: Sequence[Any],
    settings: PauseSettings,
    seed: Any = 0,
) -> list[float]:
    """Silence (seconds) before each sentence; the first entry is always 0.

    *beats* may be plain strings or :class:`Beat` items.  Inner punctuation is
    no longer split into its own unit; it is inserted after synthesis (see
    :mod:`tts_service.pause_align`) so the model keeps the sentence context.
    """
    gaps = [0.0]
    for index in range(1, len(beats)):
        ms = pause_after_text(
            _unit_text(beats[index - 1]), settings, seed=seed, salt=index,
        )
        gaps.append(ms / 1000.0)
    return gaps


def _speaker_of(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("speaker") or "")
    return str(getattr(item, "speaker", "") or "")


def _text_of(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("text") or "")
    return str(getattr(item, "text", "") or "")


def plan_boundary_pauses(
    items: Iterable[Any],
    settings: PauseSettings,
    seed: Any = 0,
) -> list[int]:
    """Pause (milliseconds) before each segment; the first entry is 0.

    *items* may be dicts or objects exposing ``text`` and ``speaker``.
    With ``style == "fixed"`` all entries are 0 so callers can fall back to
    their legacy uniform gap.
    """
    segments = list(items)
    if getattr(settings, "style", "natural") == "fixed":
        return [0] * len(segments)

    pauses = [0] * len(segments)
    for index in range(1, len(segments)):
        previous = segments[index - 1]
        current = segments[index]
        value = float(pause_after_text(
            _text_of(previous), settings, seed=seed, salt=index,
        ))
        previous_speaker = _speaker_of(previous)
        current_speaker = _speaker_of(current)
        if previous_speaker and current_speaker and previous_speaker != current_speaker:
            speaker_gap = float(settings.speaker_change_ms) * _style_scale(settings)
            speaker_gap *= _jitter(settings, seed, f"speaker:{index}")
            value = max(value, speaker_gap)
        pauses[index] = _clamp(value, settings)
    return pauses
