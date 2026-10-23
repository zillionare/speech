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
from typing import Any, Iterable, Sequence

from .config import PauseSettings

# Punctuation groups (Chinese + common ASCII).
_ELLIPSIS = "…"
_QUESTION = "！？!?"
_PERIOD = "。."
_SEMICOLON = "；;"
_COMMA = "，,、：:"
_CLOSERS = "”’\"')）】》」』"
_SENTENCE_END = "。！？!?；;…"

_STYLE_SCALE = {
    "compact": 0.72,
    "natural": 1.0,
    "relaxed": 1.38,
    "fixed": 1.0,
}

# Split on sentence-ending punctuation while keeping the delimiter.
_SENTENCE_RE = re.compile(rf"[^{_SENTENCE_END}]+[{_SENTENCE_END}]*")
# Split a long beat at clause punctuation, also keeping the delimiter.
_CLAUSE_RE = re.compile(r"[^，,、：:]+[，,、：:]*")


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


def split_beats(text: str, max_chars: int = 40) -> list[str]:
    """Split text into sentence-sized "beats", keeping punctuation.

    Beats longer than *max_chars* are further split at clause punctuation so
    a single run-on sentence can still breathe.  Short beats are returned as
    they are — prosody is preserved by not splitting at every comma.
    """
    text = (text or "").strip()
    if not text:
        return []

    beats: list[str] = []
    for sentence in _SENTENCE_RE.findall(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max(1, int(max_chars)):
            beats.append(sentence)
            continue
        chunks = [chunk.strip() for chunk in _CLAUSE_RE.findall(sentence) if chunk.strip()]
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


def intra_pauses(
    beats: Sequence[str],
    settings: PauseSettings,
    seed: Any = 0,
) -> list[float]:
    """Silence (seconds) before each beat; the first entry is always 0."""
    gaps = [0.0]
    for index in range(1, len(beats)):
        ms = pause_after_text(beats[index - 1], settings, seed=seed, salt=index)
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
