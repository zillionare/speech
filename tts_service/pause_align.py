"""Insert planned pauses into an already synthesized sentence.

IndexTTS reads the text it is given as one utterance.  Splitting before
synthesis gives us clean, audible pauses but throws away the sentence
context: every clause is re-synthesized as if it were a full sentence, which
flattens the intonation.  This module keeps the sentence intact for the
model and inserts the silence afterwards.

The audio gives us no word timestamps, so the insertion point is estimated
from the text (relative character/syllable weight).  We then only extend a
*real* gap the engine already left near that point — absolute silence, at
least :data:`_MIN_EXISTING_GAP_MS` long.  Anything quieter-looking but still
voiced (a stop closure, the ``ts`` of ``Agents``, a dip between two
syllables) is never cut: inserting silence there is ZSD (zero-fill splice
dropout) and is heard as a stutter ("卡顿").  See the glossary in
``.project/specs/performance-mixing.md``.  When no such gap exists the
planned pause is dropped; the punctuation's own prosody stays untouched.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .config import PauseSettings
from .pause_plan import (
    _ALL_PUNCT,
    _CLOSERS,
    pause_after_text,
)

logger = logging.getLogger("tts_service.pause_align")

# Punctuation that can appear *inside* a sentence and therefore needs a
# post-synthesis pause.  Sentence-final marks are handled by the gap between
# two sentences instead.
_INNER_PUNCT = set("，,、：:…")
_ASCII_TOKEN_RE = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

# Below this remaining gap we do not bother inserting anything.
_MIN_INSERT_MS = 25

# Only a real, audible-free gap may be extended.  ``_QUIET_REL_DB`` is measured
# against the clip peak: speech inside a syllable (closures, fricatives, the
# dip between two syllables) stays above it, so it can never be cut.
_QUIET_REL_DB = -38.0
_MIN_EXISTING_GAP_MS = 60.0
# How far from the estimated punctuation position a gap may sit.  Larger
# windows let the search drift into the next word.
_MAX_SEARCH_S = 0.35


def _search_window(speed: float) -> float:
    """Search tolerance scaled by speaking rate.

    Slower speech (``speed`` < 1) stretches the clip, so the real punctuation
    position moves further from the text-weight estimate; faster speech
    tightens it.  Clamped so an extreme speed cannot turn into a whole-clause
    search.
    """
    try:
        pace = float(speed)
    except (TypeError, ValueError):
        pace = 1.0
    if not math.isfinite(pace) or pace <= 0:
        pace = 1.0
    return max(0.2, min(_MAX_SEARCH_S / pace, 0.8))


@dataclass(frozen=True)
class InnerPause:
    """One punctuation mark inside a sentence and the silence it deserves."""

    index: int
    char: str
    ms: int


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
    )


def _char_weight(char: str) -> float:
    """Rough relative speaking time of one character.

    A Han character is one syllable.  Latin letters are weighted so that an
    average English word lands close to its syllable count (``Agent`` ≈ 2,
    ``TradingAgents`` ≈ 4).  Digits and symbols are rare in the scripts we
    read; the valley snapping absorbs their error.
    """
    if char.isspace():
        return 0.12
    if _is_cjk(char):
        return 1.0
    if char in _ASCII_TOKEN_RE:
        return 0.32
    if char.isdigit():
        return 0.9
    if char in _ALL_PUNCT or char in _CLOSERS:
        return 0.0
    if char in "%~$¥€£@#&*+=/\\|_":
        return 0.4
    return 0.5


def _is_number_or_url(sentence: str, index: int) -> bool:
    """True when the punctuation at *index* belongs to a number or a URL."""
    before = sentence[index - 1] if index > 0 else ""
    after = sentence[index + 1] if index + 1 < len(sentence) else ""
    char = sentence[index]
    if char in ",，、":
        return before.isdigit() and after.isdigit()
    if char in ":：":
        if before.isdigit() and after.isdigit():
            return True
        # https://example.com, urn:uuid:...
        if after in "/\\":
            return True
        if before.isascii() and before.isalnum() and after.isascii() and after.isalnum():
            return True
    return False


def _last_significant(sentence: str) -> int:
    index = len(sentence) - 1
    while index >= 0 and (
        sentence[index].isspace() or sentence[index] in _CLOSERS
    ):
        index -= 1
    return index


def inner_pauses(
    sentence: str,
    settings: PauseSettings,
    seed: object = 0,
    salt: object = 0,
) -> list[InnerPause]:
    """Punctuation marks inside *sentence* (final marks excluded)."""
    if not sentence:
        return []
    final = _last_significant(sentence)
    pauses: list[InnerPause] = []
    index = 0
    while index < len(sentence):
        char = sentence[index]
        if char not in _INNER_PUNCT:
            index += 1
            continue
        # "……" is one pause, not two.
        if char == "…" and index > 0 and sentence[index - 1] == "…":
            index += 1
            continue
        if index >= final:
            index += 1
            continue
        if _is_number_or_url(sentence, index):
            index += 1
            continue
        ms = pause_after_text(
            sentence[: index + 1], settings, seed=seed, salt=f"{salt}:{index}",
        )
        pauses.append(InnerPause(index=index, char=char, ms=int(ms)))
        index += 1
    return pauses


# ── Audio analysis ──────────────────────────────────────────────


def _envelope(
    mono: np.ndarray,
    rate: int,
    hop_ms: float = 10.0,
    win_ms: float = 25.0,
) -> tuple[np.ndarray, float]:
    """Short-time RMS envelope and its hop in seconds."""
    hop = max(1, int(rate * hop_ms / 1000.0))
    win = max(hop, int(rate * win_ms / 1000.0))
    count = 1 + max(0, (len(mono) - win) // hop)
    if len(mono) == 0:
        return np.zeros(1, dtype=np.float32), hop / float(max(1, rate))
    window = np.arange(win)[None, :] + (np.arange(count) * hop)[:, None]
    frames = mono[window]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return rms.astype(np.float32), hop / float(rate)


def _active_bounds(envelope: np.ndarray) -> tuple[int, int]:
    """First/last frame that still carries speech."""
    if envelope.size == 0:
        return 0, 0
    peak = float(envelope.max())
    if peak <= 1e-6:
        return 0, envelope.size - 1
    floor = max(1e-4, float(np.percentile(envelope, 10)))
    threshold = max(peak * 0.02, floor * 1.5)
    active = np.flatnonzero(envelope >= threshold)
    if active.size == 0:
        return 0, envelope.size - 1
    return int(active[0]), int(active[-1])


def _quiet_runs(
    envelope: np.ndarray,
    hop: float,
    peak: float,
) -> list[tuple[float, float]]:
    """Gaps that are already silent in the audio, as *(start_s, end_s)*.

    ``envelope`` is the short-time RMS; *peak* is the sample peak of the clip.
    A run only counts when it is genuinely quiet in absolute terms and lasts
    at least :data:`_MIN_EXISTING_GAP_MS`, so stop closures (~30-60 ms) and
    unvoiced stretches inside a word are excluded.
    """
    if envelope.size == 0 or peak <= 1e-6:
        return []
    threshold = peak * 10.0 ** (_QUIET_REL_DB / 20.0)
    quiet = envelope <= threshold
    # Three quiet frames in a row (30 ms) before it counts as silence.
    counted = np.convolve(
        quiet.astype(np.int8), np.ones(3, dtype=np.int8), mode="same",
    ) == 3
    runs: list[tuple[float, float]] = []
    index = 0
    while index < counted.size:
        if not counted[index]:
            index += 1
            continue
        end = index
        while end < counted.size and counted[end]:
            end += 1
        start_seconds = index * hop
        end_seconds = end * hop
        if (end_seconds - start_seconds) * 1000.0 >= _MIN_EXISTING_GAP_MS:
            runs.append((start_seconds, end_seconds))
        index = end
    return runs


def _expected_times(
    sentence: str,
    pauses: Sequence[InnerPause],
    start_seconds: float,
    end_seconds: float,
) -> list[float]:
    """Map punctuation positions to time by relative character weight."""
    weights = [_char_weight(char) for char in sentence]
    total = sum(weights)
    if total <= 0 or end_seconds <= start_seconds:
        return [start_seconds] * len(pauses)
    result = []
    span = end_seconds - start_seconds
    for pause in pauses:
        before = sum(weights[: pause.index])
        result.append(start_seconds + span * (before / total))
    return result


def insert_inner_pauses(
    audio: np.ndarray,
    rate: int,
    sentence: str,
    settings: PauseSettings,
    seed: object = 0,
    salt: object = 0,
    speed: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Return *(audio, inserted_count)* with inner-punctuation pauses added.

    *audio* is a float array shaped ``(frames, channels)``.  The sentence is
    left intact for the model; only silence is inserted.  *speed* widens or
    narrows the search window so a slowed-down clip is not missed.
    """
    pauses = inner_pauses(sentence, settings, seed=seed, salt=salt)
    if not pauses or audio.size == 0 or rate <= 0:
        return audio, 0

    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    envelope, hop = _envelope(mono, rate)
    smooth = np.convolve(envelope, np.ones(3) / 3.0, mode="same")
    start_frame, end_frame = _active_bounds(smooth)
    start_seconds = start_frame * hop
    end_seconds = (end_frame + 1) * hop
    if end_seconds - start_seconds < 0.2:
        return audio, 0

    expected = _expected_times(sentence, pauses, start_seconds, end_seconds)
    peak = float(np.abs(audio).max())
    # A short window keeps the gap edges sharp: a 25 ms window smears them by
    # ~25 ms on each side and would over-insert silence.
    gap_env, gap_hop = _envelope(mono, rate, hop_ms=5.0, win_ms=10.0)
    runs = _quiet_runs(gap_env, gap_hop, peak)
    if not runs:
        return audio, 0

    channels = audio.shape[1] if audio.ndim > 1 else 1
    insertions: list[tuple[int, int]] = []
    previous = start_seconds
    window = _search_window(speed)

    for pause, target_time in zip(pauses, expected):
        low = max(previous + 0.05, target_time - window)
        high = min(end_seconds - 0.03, target_time + window)
        if high <= low:
            continue

        # Only a real gap the engine already left may be extended.  Extending
        # a dip that is still voiced would cut the word in half.
        near = [run for run in runs if run[1] >= low and run[0] <= high]
        if not near:
            logger.debug(
                "跳过句内停顿 %r（%.3fs 附近没有真实静音）", pause.char, target_time,
            )
            continue
        gap_start, gap_end = min(
            near, key=lambda run: abs((run[0] + run[1]) * 0.5 - target_time),
        )
        existing_ms = (gap_end - gap_start) * 1000.0
        extra_ms = max(0.0, float(pause.ms) - existing_ms)
        if extra_ms < _MIN_INSERT_MS:
            previous = gap_end
            continue

        # Insert in the middle of the gap so the silence stays in one piece.
        chosen_time = (gap_start + gap_end) * 0.5
        sample = int(round(chosen_time * rate))
        if insertions and sample <= insertions[-1][0] + int(0.03 * rate):
            continue
        insertions.append((sample, int(round(extra_ms * rate / 1000.0))))
        previous = gap_end
        logger.debug(
            "句内停顿 %r %.0fms（目标 %.0fms，已有 %.0fms）期望 %.3fs 实际 %.3fs",
            pause.char,
            extra_ms,
            pause.ms,
            existing_ms,
            target_time,
            chosen_time,
        )

    if not insertions:
        return audio, 0

    pieces: list[np.ndarray] = []
    cursor = 0
    for sample, frames in insertions:
        sample = max(cursor, min(sample, audio.shape[0]))
        pieces.append(audio[cursor:sample])
        if audio.ndim > 1:
            silence = np.zeros((frames, channels), dtype=audio.dtype)
        else:
            silence = np.zeros(frames, dtype=audio.dtype)
        pieces.append(silence)
        cursor = sample
    pieces.append(audio[cursor:])
    return np.concatenate(pieces, axis=0), len(insertions)


def has_inner_pause(sentence: str, settings: PauseSettings) -> bool:
    """Cheap check used to preserve the single-call fast path."""
    return bool(inner_pauses(sentence, settings))
