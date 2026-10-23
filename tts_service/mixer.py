"""Mix a live session (speech + planned pauses + human overlays) into one WAV.

P1 keeps the graph deliberately small: every AI/human segment is mono speech,
planned pauses are silent gaps, and an "interrupt" is a human overlay mixed on
top of the AI clip while the AI is ducked.  The same plan feeds export and the
timeline used by the UI, so `final.wav`, chapter markers and durations agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf

DEFAULT_SAMPLE_RATE = 24000
DEFAULT_DUCK_DB = -12.0
DUCK_RAMP_DOWN_MS = 80.0
DUCK_RAMP_UP_MS = 250.0
OVERLAY_GAIN_DB = 0.0


@dataclass(slots=True)
class MixOverlay:
    filename: str
    offset_ms: int
    duration_ms: int
    duck_db: float = DEFAULT_DUCK_DB
    gain_db: float = OVERLAY_GAIN_DB


@dataclass(slots=True)
class MixSegment:
    index: int
    filename: str
    start_seconds: float
    duration_seconds: float
    pause_before_ms: int = 0
    overlays: list[MixOverlay] = field(default_factory=list)

    @property
    def end_seconds(self) -> float:
        return self.start_seconds + self.duration_seconds


@dataclass(slots=True)
class MixPlan:
    segments: list[MixSegment]
    total_seconds: float
    sample_rate: int = DEFAULT_SAMPLE_RATE


def _pause_ms(segment: dict) -> int:
    try:
        value = int(segment.get("pause_before_ms") or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, value)


def _wav_duration(path: Path) -> float:
    try:
        info = sf.info(str(path))
    except Exception:
        return 0.0
    if not info.samplerate:
        return 0.0
    return float(info.frames) / float(info.samplerate)


def _overlays_of(segment: dict, session_dir: Path) -> list[MixOverlay]:
    overlays: list[MixOverlay] = []
    for raw in segment.get("overlays") or []:
        if not isinstance(raw, dict):
            continue
        filename = raw.get("file") or raw.get("filename")
        if not filename or not (session_dir / filename).exists():
            continue
        try:
            offset_ms = max(0, int(raw.get("offset_ms") or 0))
            duration_ms = max(0, int(raw.get("duration_ms") or 0))
        except (TypeError, ValueError):
            continue
        if duration_ms <= 0:
            duration_ms = int(round(_wav_duration(session_dir / filename) * 1000))
        if duration_ms <= 0:
            continue
        try:
            duck_db = float(raw.get("duck_db", DEFAULT_DUCK_DB))
        except (TypeError, ValueError):
            duck_db = DEFAULT_DUCK_DB
        try:
            gain_db = float(raw.get("gain_db", OVERLAY_GAIN_DB))
        except (TypeError, ValueError):
            gain_db = OVERLAY_GAIN_DB
        overlays.append(MixOverlay(
            filename=str(filename),
            offset_ms=offset_ms,
            duration_ms=duration_ms,
            duck_db=duck_db,
            gain_db=gain_db,
        ))
    return overlays


def build_mix_plan(
    session_dir: Path,
    segments: Iterable[dict],
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> MixPlan:
    """Turn session segments into an absolute-time mix plan.

    Missing audio is skipped, pauses only apply between segments that actually
    have audio, and an overlay that runs past its segment extends the segment's
    effective duration so following pauses shift accordingly.
    """
    session_dir = Path(session_dir)
    ordered = sorted(segments, key=lambda item: int(item.get("index", 0)))
    cursor = 0.0
    planned: list[MixSegment] = []
    for segment in ordered:
        index = int(segment.get("index", 0))
        filename = segment.get("audio_filename") or f"seg_{index:04d}.wav"
        path = session_dir / filename
        if not path.exists():
            continue
        duration = _wav_duration(path)
        if duration <= 0:
            continue
        pause_ms = _pause_ms(segment) if planned else 0
        if planned and pause_ms > 0:
            cursor += pause_ms / 1000.0
        overlays = _overlays_of(segment, session_dir)
        effective = duration
        for overlay in overlays:
            effective = max(effective, (overlay.offset_ms + overlay.duration_ms) / 1000.0)
        planned.append(MixSegment(
            index=index,
            filename=filename,
            start_seconds=cursor,
            duration_seconds=effective,
            pause_before_ms=pause_ms,
            overlays=overlays,
        ))
        cursor += effective
    return MixPlan(segments=planned, total_seconds=cursor, sample_rate=sample_rate)


def duck_envelope(
    length: int,
    sample_rate: int,
    intervals: Iterable[tuple[int, int, float]],
    ramp_down_ms: float = DUCK_RAMP_DOWN_MS,
    ramp_up_ms: float = DUCK_RAMP_UP_MS,
) -> np.ndarray:
    """Per-sample gain: 1.0 normally, ducked inside overlay intervals.

    ``intervals`` are ``(start_sample, duration_samples, duck_db)``.  The ramp
    starts just before the interrupt and recovers after it, so an interruption
    never produces a click at the splice.
    """
    gain = np.ones(max(0, length), dtype=np.float32)
    if length <= 0:
        return gain
    down = max(1, int(round(sample_rate * ramp_down_ms / 1000.0)))
    up = max(1, int(round(sample_rate * ramp_up_ms / 1000.0)))
    for start, duration, duck_db in intervals:
        if duration <= 0:
            continue
        target = float(10.0 ** (duck_db / 20.0))
        start = max(0, min(length, int(start)))
        end = max(start, min(length, start + int(duration)))
        if end <= start:
            continue
        ramp_start = max(0, start - down)
        if start > ramp_start:
            ramp = np.linspace(1.0, target, start - ramp_start, endpoint=False, dtype=np.float32)
            gain[ramp_start:start] = np.minimum(gain[ramp_start:start], ramp)
        gain[start:end] = np.minimum(gain[start:end], target)
        ramp_end = min(length, end + up)
        if ramp_end > end:
            ramp = np.linspace(target, 1.0, ramp_end - end, endpoint=False, dtype=np.float32)
            gain[end:ramp_end] = np.minimum(gain[end:ramp_end], ramp)
    return gain


def _resample_mono(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or src_rate <= 0 or dst_rate <= 0 or samples.size < 2:
        return samples
    new_length = max(1, int(round(samples.size * dst_rate / src_rate)))
    old_positions = np.linspace(0.0, 1.0, samples.size)
    new_positions = np.linspace(0.0, 1.0, new_length)
    return np.interp(new_positions, old_positions, samples).astype(np.float32)


def _read_mono(path: Path, sample_rate: int) -> np.ndarray:
    try:
        audio, src_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        return np.zeros(0, dtype=np.float32)
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    mono = audio.mean(axis=1).astype(np.float32)
    return _resample_mono(mono, int(src_rate), sample_rate)


def render_mix(plan: MixPlan, session_dir: Path) -> np.ndarray:
    """Render the plan to mono float32 samples at ``plan.sample_rate``."""
    session_dir = Path(session_dir)
    rate = plan.sample_rate
    total = max(1, int(round(plan.total_seconds * rate)))
    mix = np.zeros(total, dtype=np.float32)
    for segment in plan.segments:
        speech = _read_mono(session_dir / segment.filename, rate)
        if speech.size == 0:
            continue
        start = int(round(segment.start_seconds * rate))
        intervals = [
            (
                int(round(overlay.offset_ms * rate / 1000.0)),
                int(round(overlay.duration_ms * rate / 1000.0)),
                overlay.duck_db,
            )
            for overlay in segment.overlays
        ]
        if intervals:
            speech = speech * duck_envelope(speech.size, rate, intervals)
        end = min(total, start + speech.size)
        if end > start:
            mix[start:end] += speech[: end - start]
        for overlay in segment.overlays:
            voice = _read_mono(session_dir / overlay.filename, rate)
            if voice.size == 0:
                continue
            gain = float(10.0 ** (overlay.gain_db / 20.0))
            voice_start = start + int(round(overlay.offset_ms * rate / 1000.0))
            voice_end = min(total, voice_start + voice.size)
            if voice_end > voice_start and voice_start < total:
                mix[voice_start:voice_end] += voice[: voice_end - voice_start] * gain
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.999:
        mix *= 0.999 / peak
    return mix


def write_mix_wav(plan: MixPlan, session_dir: Path, target: Path) -> float:
    """Render the plan to *target* (PCM16 WAV) and return its duration."""
    samples = render_mix(plan, session_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), samples, plan.sample_rate, format="WAV", subtype="PCM_16")
    return samples.size / float(plan.sample_rate)



