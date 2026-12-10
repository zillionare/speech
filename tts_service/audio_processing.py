"""Shared audio post-processing helpers."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .engines.base import _FFMPEG_PATH

DEFAULT_TARGET_LUFS = -18.0
DEFAULT_TRUE_PEAK_DBTP = -1.0
DEFAULT_LOUDNESS_RANGE_LU = 7.0

# 句内长静音的阈值：只提示真正让听感“断掉”的停顿；段首/段尾不计。
LONG_SILENCE_MIN_MS = 1200
LONG_SILENCE_FRAME_MS = 20
LONG_SILENCE_THRESHOLD = 0.002
LONG_SILENCE_TARGET_MS = 500
LONG_SILENCE_FLOOR_RMS = 0.0004
LONG_SILENCE_FADE_MS = 12


def _mono_audio(audio: np.ndarray) -> np.ndarray:
    if audio.ndim > 1:
        return audio.mean(axis=1)
    return audio


def _silent_runs(mono: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """Return silence runs as *(start_frame, end_frame)* frame indices."""
    frame = max(1, int(rate * LONG_SILENCE_FRAME_MS / 1000))
    if mono.size < frame * 2:
        return []
    count = mono.size // frame
    trimmed = mono[: count * frame].reshape(count, frame)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    silent = rms < LONG_SILENCE_THRESHOLD
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(silent):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, count))
    return runs


def detect_long_silences(
    audio: np.ndarray,
    rate: int,
    min_ms: int = LONG_SILENCE_MIN_MS,
) -> list[dict[str, int]]:
    """Detect *internal* silence runs longer than *min_ms*.

    Leading and trailing silence is excluded: the surrounding pause plan owns
    those, and the user only notices a hole when it lands mid-sentence.
    Returns ``[{"start_ms": int, "duration_ms": int}, ...]``.
    """
    mono = _mono_audio(np.asarray(audio, dtype=np.float32))
    runs = _silent_runs(mono, rate)
    if not runs:
        return []
    frame = max(1, int(rate * LONG_SILENCE_FRAME_MS / 1000))
    total_frames = mono.size // frame
    # 段首/段尾静音由拼接与停顿计划负责，不算“说一半断掉”。
    runs = [run for run in runs if run[0] > 0 and run[1] < total_frames - 1]
    result: list[dict[str, int]] = []
    for start, end in runs:
        duration_ms = int(round((end - start) * LONG_SILENCE_FRAME_MS))
        if duration_ms < min_ms:
            continue
        result.append({
            "start_ms": int(round(start * LONG_SILENCE_FRAME_MS)),
            "duration_ms": duration_ms,
        })
    return result


def detect_long_silences_file(path: Path) -> list[dict[str, int]]:
    try:
        audio, rate = sf.read(Path(path), dtype="float32", always_2d=False)
    except Exception:
        return []
    if audio.size == 0:
        return []
    return detect_long_silences(audio, rate)


def compress_long_silences(
    audio: np.ndarray,
    rate: int,
    min_ms: int = LONG_SILENCE_MIN_MS,
    target_ms: int = LONG_SILENCE_TARGET_MS,
    floor_rms: float = LONG_SILENCE_FLOOR_RMS,
    fade_ms: int = LONG_SILENCE_FADE_MS,
) -> tuple[np.ndarray, list[dict[str, int]]]:
    """Cap internal silences to *target_ms*, keeping low-level room tone.

    Manual-only: called after the user confirms in the UI.  Replacement uses
    faint noise (not digital zero) so the join has no dead-air artefacts.
    """
    regions = detect_long_silences(audio, rate, min_ms=min_ms)
    if not regions:
        return audio, []

    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    channels = data.shape[1]
    target_samples = max(1, int(rate * target_ms / 1000))
    fade_samples = max(1, int(rate * fade_ms / 1000))
    rng = np.random.default_rng(20260101)

    pieces: list[np.ndarray] = []
    cursor = 0
    for region in regions:
        start = int(rate * region["start_ms"] / 1000)
        end = start + int(rate * region["duration_ms"] / 1000)
        end = min(end, data.shape[0])
        if end <= start:
            continue
        pieces.append(data[cursor:start])
        tone = rng.normal(0.0, floor_rms, size=(target_samples, channels))
        # 边缘 12ms 线性淡入/淡出，避免从静音切到噪声时出现台阶。
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)[:, None]
        if target_samples > fade_samples * 2:
            tone[:fade_samples] *= ramp
            tone[-fade_samples:] *= ramp[::-1]
        pieces.append(tone.astype(np.float32))
        cursor = end
    pieces.append(data[cursor:])
    merged = np.concatenate(pieces, axis=0)
    if np.asarray(audio).ndim == 1:
        merged = merged[:, 0]
    return merged, regions


def compress_long_silences_file(
    path: Path,
    min_ms: int = LONG_SILENCE_MIN_MS,
    target_ms: int = LONG_SILENCE_TARGET_MS,
) -> list[dict[str, int]]:
    """Compress internal long silences in place; returns the affected regions."""
    path = Path(path)
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    merged, regions = compress_long_silences(audio, rate, min_ms=min_ms, target_ms=target_ms)
    if not regions:
        return []
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}-tight-",
        suffix=".wav",
        dir=path.parent,
        delete=False,
    ) as temporary:
        output = Path(temporary.name)
    try:
        sf.write(output, merged, rate, format="WAV", subtype="PCM_16")
        output.replace(path)
    finally:
        output.unlink(missing_ok=True)
    return regions


def normalize_wav_loudness(
    path: Path,
    *,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    true_peak_dbtp: float = DEFAULT_TRUE_PEAK_DBTP,
    loudness_range_lu: float = DEFAULT_LOUDNESS_RANGE_LU,
) -> None:
    """Normalize a WAV in place using EBU R128 loudness measurement."""
    path = Path(path)
    info = sf.info(path)
    if info.frames == 0:
        return

    with tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}-normalized-",
        suffix=".wav",
        dir=path.parent,
        delete=False,
    ) as temporary:
        output = Path(temporary.name)

    audio_filter = (
        f"loudnorm=I={target_lufs}:TP={true_peak_dbtp}:"
        f"LRA={loudness_range_lu}"
    )
    command = [
        _FFMPEG_PATH,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-af",
        audio_filter,
        "-ar",
        str(info.samplerate),
        "-ac",
        str(info.channels),
        "-c:a",
        "pcm_s16le",
        str(output),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        if not output.exists() or output.stat().st_size == 0:
            raise RuntimeError("ffmpeg did not produce normalized audio")
        output.replace(path)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"loudness normalization failed: {detail}") from exc
    finally:
        output.unlink(missing_ok=True)
