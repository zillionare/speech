"""FastAPI app for the new worktree implementation."""

from __future__ import annotations

import base64
import io
import json
import time
import uuid
import copy
import subprocess
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional
import wave

import asyncio
import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .audio_processing import (
    compress_long_silences_file,
    detect_long_silences_file,
    normalize_wav_loudness,
)
from .config import TTSProviderProfile, load_config, save_config_to_yaml
from .engines.base import _normalize_speed, generate_single_with_pauses
from .mixer import build_mix_plan, write_mix_wav
from .pause_plan import plan_boundary_pauses
from .models import (
    AppConfigResponse,
    AppConfigUpdateRequest,
    BgmListResponse,
    BgmTrack,
    CreatePodcastRequest,
    GenerateRequest,
    GenerationRecord,
    HealthResponse,
    PodcastListResponse,
    PodcastProject,
    PodcastRequest,
    PruneOutputsRequest,
    PruneOutputsResponse,
    RegenerateSegmentRequest,
    SpeechRequest,
    TranscriptUpdateRequest,
    UpdateGapRequest,
    UpdateSegmentRequest,
    VoiceInfo,
    VoiceListResponse,
    LiveStartRequest,
    LiveStartResponse,
    LiveStopResponse,
    TTSProviderProfileRequest,
    TTSProviderTestRequest,
)
from .podcast_manager import PodcastManager
from .sample_manager import SampleManager, VoiceSample
from .tts_engine import create_engine

import logging

logger = logging.getLogger(__name__)

# 麦克风电平阈值（PCM16 RMS）。低于 _ASR_VOICE_RMS 视为没人说话：
# 这段音频不送 ASR，只用于累计静音、触发收段。留出足够的余量，
# 让正常说话（哪怕是轻声）都能跨过门槛。
_ASR_VOICE_RMS = 400.0


def _voice_info(sample: VoiceSample, default_voice: str) -> VoiceInfo:
    return VoiceInfo(
        speaker=sample.speaker,
        transcript=sample.transcript,
        transcript_preview=sample.transcript_preview,
        cache_ready=sample.cache_path.exists(),
        is_default=sample.speaker == default_voice,
        audio_url=f"/api/voices/{sample.speaker}/audio",
    )


def _configured_tts_provider(config) -> str:
    provider = getattr(config.model, "tts_provider", "")
    if provider in {"local", "qwen", "minimax", "omnivoice", "yovoice"}:
        return provider
    return "qwen" if getattr(config.model, "use_remote_qwen", False) else "local"


def _tts_profile_response(profile: TTSProviderProfile, active_id: str) -> dict:
    return {
        "id": profile.id,
        "name": profile.name,
        "provider": profile.provider,
        "api_mode": profile.api_mode,
        "base_url": profile.base_url,
        "model_id": profile.model_id,
        "voice_id": profile.voice_id,
        "emotion": profile.emotion,
        "speed": profile.speed,
        "volume": profile.volume,
        "pitch": profile.pitch,
        "api_key_configured": bool(profile.api_key),
        "active": profile.id == active_id,
    }


def _resolve_engine(request_engine: str | None, config, sample_manager):
    """Return the appropriate engine based on request override."""
    if request_engine is None:
        return create_engine(config, sample_manager)
    is_remote = getattr(config.model, "use_remote_qwen", False)
    if request_engine == "remote" and _configured_tts_provider(config) == "minimax":
        from .engines.minimax import MiniMaxEngine
        return MiniMaxEngine(config, sample_manager)
    if request_engine == "remote" and _configured_tts_provider(config) == "omnivoice":
        from .engines.omnivoice import OmniVoiceRemoteEngine
        return OmniVoiceRemoteEngine(config, sample_manager)
    if request_engine == "remote" and _configured_tts_provider(config) == "yovoice":
        from .engines.yovoice_remote import YovoiceRemoteEngine
        return YovoiceRemoteEngine(config, sample_manager)
    if request_engine == "remote" and _configured_tts_provider(config) == "fish":
        from .engines.fish_drama import FishDramaRemoteEngine
        return FishDramaRemoteEngine(config, sample_manager)
    if request_engine == "remote" and not is_remote:
        from .engines.qwen_remote import QwenRemoteEngine
        return QwenRemoteEngine(config, sample_manager)
    elif request_engine == "local" and is_remote:
        from .engines.local_vibevoice import LocalVibeVoiceEngine
        return LocalVibeVoiceEngine(config, sample_manager)
    return create_engine(config, sample_manager)


def _discard_live_audio(session: dict, start_index: int) -> None:
    """Discard segment files and statuses from a restart point onward."""
    session_dir = Path(session["dir"])
    for index, segment in enumerate(session["segments"]):
        if index < start_index:
            continue
        filename = segment.get("audio_filename") or f"seg_{index:04d}.wav"
        (session_dir / filename).unlink(missing_ok=True)
        segment.pop("audio_filename", None)
        segment.pop("loudness_normalized", None)
        for overlay in segment.get("overlays") or []:
            name = overlay.get("file") if isinstance(overlay, dict) else None
            if name:
                (session_dir / str(name)).unlink(missing_ok=True)
        segment.pop("overlays", None)
        segment["status"] = "pending"
        (session.get("generation_failures") or {}).pop(index, None)
    (session_dir / "final.wav").unlink(missing_ok=True)
    # 编辑/重录后章节时间戳会失效，连同导出产物一起清掉。
    for stale in ("final.m4a", "chapters.json", "chapters.cue"):
        (session_dir / stale).unlink(missing_ok=True)
    _persist_live_session_segments(session)


def _segment_pause_ms(segment: dict) -> int:
    """Planned pause before this segment, clamped to a sane range."""
    try:
        value = int(segment.get("pause_before_ms") or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, min(value, 5000))


def _ensure_segment_pauses(segments: list[dict], settings, seed) -> None:
    """Fill ``pause_before_ms`` for sessions created before the pause plan."""
    if not segments or all("pause_before_ms" in segment for segment in segments):
        return
    pauses = plan_boundary_pauses(segments, settings, seed=seed)
    for segment, pause_ms in zip(segments, pauses):
        segment.setdefault("pause_before_ms", int(pause_ms))


def _merge_live_audio(session: dict) -> Optional[str]:
    """Normalize and mix all available segments (speech + pauses + overlays).

    The mixer and ``_live_segment_timeline`` share one plan, so the exported
    WAV, chapter markers and segment offsets all agree, including when a human
    interrupt runs past the end of its AI segment.
    """
    session_dir = Path(session["dir"])
    for segment in session["segments"]:
        index = segment.get("index", 0)
        filename = segment.get("audio_filename") or f"seg_{index:04d}.wav"
        path = session_dir / filename
        if not path.exists():
            continue
        if not segment.get("loudness_normalized"):
            normalize_wav_loudness(path)
            segment["loudness_normalized"] = True
            segment["audio_filename"] = filename
    plan = build_mix_plan(session_dir, session["segments"])
    if not plan.segments:
        return None

    output = session_dir / "final.wav"
    write_mix_wav(plan, session_dir, output)
    normalize_wav_loudness(output)
    return output.name


def _transcode_to_segment_wav(source: Path, target: Path) -> None:
    """把任意浏览器录音格式转成演播统一的 16 kHz 单声道 16-bit WAV。

    手动录音直接在浏览器里录（webm/opus 或 wav），格式与自动录音写出的
    seg_*.wav 不同；混音与导出都按 16 kHz 单声道读，这里统一一次。
    """
    from .engines.base import _FFMPEG_PATH

    if not _FFMPEG_PATH:
        raise RuntimeError("ffmpeg 不可用，无法转码手动录音")
    completed = subprocess.run(
        [
            _FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source),
            "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le",
            str(target),
        ],
        capture_output=True,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or b"").decode("utf-8", errors="replace")[:200]
        raise RuntimeError(f"录音转码失败：{detail}")


def _trim_pcm_silence(
    pcm: bytes,
    sample_rate: int = 16000,
    threshold_db: float = -45.0,
    keep_ms: int = 150,
) -> bytes:
    """裁掉录音首尾的静音（PCM16 单声道），保留一小段自然尾音。

    演播收段要靠“说完之后的静音”来判定，但这段静音会跟着麦克风数据一起
    录进成品。裁剪只影响成品与试听，不影响 ASR 与对齐——两者都已完成。
    段与段之间的停顿由混音计划统一插入，不依赖录音里的空白。

    全静音或解析失败时原样返回，避免把正常录音裁成空文件。
    """
    if not pcm:
        return pcm
    try:
        import numpy as np

        from .engines.base import _trim_silence_array

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        trimmed = _trim_silence_array(
            audio.reshape(-1, 1), sample_rate, threshold_db=threshold_db, keep_ms=keep_ms,
        )
        if trimmed.size == 0 or trimmed.shape[0] == audio.shape[0]:
            return pcm
        return (np.clip(trimmed.reshape(-1), -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    except Exception:  # noqa: BLE001 - 裁剪失败不应影响录音本身
        return pcm


def _wav_duration_seconds(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as source:
            rate = source.getframerate() or 1
            return source.getnframes() / rate
    except (OSError, EOFError, wave.Error):
        return 0.0


def _live_segment_timeline(session_dir: Path, segments: list[dict]) -> tuple[dict[int, float], float]:
    """按混音计划算出每段起点与总时长。

    计划与 ``_merge_live_audio`` 同源（含段间停顿与 overlay 延长），
    否则详情页/章节时间戳会比 final.wav 提前。
    """
    plan = build_mix_plan(session_dir, segments)
    by_index = {segment.index: segment for segment in plan.segments}
    starts: dict[int, float] = {}
    total = 0.0
    for segment in sorted(segments, key=lambda item: int(item.get("index", 0))):
        index = int(segment.get("index", 0))
        planned = by_index.get(index)
        if planned is None:
            starts[index] = total
        else:
            starts[index] = planned.start_seconds
            total = planned.end_seconds
    return starts, plan.total_seconds


def _live_chapter_timings(
    session_dir: Path, segments: list[dict], chapters: list[dict],
) -> list[dict]:
    """把章节的 before_index 换算成合并音频里的起始秒数。"""
    starts, total = _live_segment_timeline(session_dir, segments)
    ordered = sorted(segments, key=lambda item: int(item.get("index", 0)))
    timings: list[dict] = []
    for chapter in chapters:
        before = int(chapter.get("before_index", 0))
        start = total
        for segment in ordered:
            index = int(segment.get("index", 0))
            if index >= before:
                start = starts.get(index, total)
                break
        timings.append({
            "title": chapter.get("title", ""),
            "level": int(chapter.get("level", 1)),
            "before_index": before,
            "start_seconds": round(start, 3),
        })
    return timings


def _cue_time(seconds: float) -> str:
    frames = max(0, int(round(seconds * 75)))
    minutes, remainder = divmod(frames, 75 * 60)
    secs, frame = divmod(remainder, 75)
    return f"{minutes:02d}:{secs:02d}:{frame:02d}"


def _ffmetadata_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", " ").replace("=", "\\=").replace(";", "\\;")


def _write_chapter_sidecars(session: dict, timings: list[dict], total: float) -> tuple[str, str]:
    """写出 chapters.json 与 CUE 表，返回两个文件名。"""
    session_dir = Path(session["dir"])
    title = session.get("title") or "Live Studio"
    entries = timings
    # CUE/章节轨道需要覆盖整段音频：首个章节不在 0 秒时补一个开场章节。
    if not entries or entries[0]["start_seconds"] > 0.001:
        entries = [{
            "title": title, "level": 1, "before_index": 0, "start_seconds": 0.0,
        }] + entries

    json_path = session_dir / "chapters.json"
    json_path.write_text(
        json.dumps({
            "title": title,
            "duration_seconds": round(total, 3),
            "chapters": entries,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    cues = ["FILE \"final.wav\" WAVE"]
    for position, entry in enumerate(entries, start=1):
        cues.append(f"  TRACK {position:02d} AUDIO")
        cues.append(f"    TITLE \"{entry['title'].replace(chr(34), chr(39))}\"")
        cues.append(f"    INDEX 01 {_cue_time(entry['start_seconds'])}")
    cue_path = session_dir / "chapters.cue"
    cue_path.write_text("\n".join(cues) + "\n", encoding="utf-8")
    return json_path.name, cue_path.name


def _write_chapters_m4a(session: dict, entries: list[dict], total: float) -> Optional[str]:
    """用 ffmpeg 把合并后的 WAV 转成带章节轨道的 M4A；失败时返回 None。"""
    session_dir = Path(session["dir"])
    source = session_dir / "final.wav"
    if not source.exists() or not entries:
        return None
    try:
        from .engines.base import _FFMPEG_PATH
    except ImportError:
        return None
    if not _FFMPEG_PATH:
        return None

    metadata_path = session_dir / "chapters.ffmeta"
    lines = [";FFMETADATA1", f"title={_ffmetadata_escape(session.get('title') or 'Live Studio')}"]
    for position, entry in enumerate(entries):
        start = entry["start_seconds"]
        end = entries[position + 1]["start_seconds"] if position + 1 < len(entries) else total
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={int(round(start * 1000))}",
            f"END={int(round(end * 1000))}",
            f"title={_ffmetadata_escape(entry['title'])}",
        ])
    metadata_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    target = session_dir / "final.m4a"
    try:
        completed = subprocess.run(
            [
                _FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(source), "-i", str(metadata_path),
                "-map", "0:a", "-map_metadata", "1",
                "-c:a", "aac", "-b:a", "192k",
                str(target),
            ],
            capture_output=True, timeout=180, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        metadata_path.unlink(missing_ok=True)
    if completed.returncode != 0 or not target.exists():
        logger.warning("ffmpeg chapter export failed: %s", completed.stderr[-500:])
        return None
    return target.name


def _persist_live_session_segments(session: dict) -> None:
    """Persist segment processing markers without changing session metadata."""
    meta_path = Path(session["dir"]) / "meta.json"
    if not meta_path.exists():
        return
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata["segments"] = session["segments"]
        meta_path.write_text(
            json.dumps(metadata, ensure_ascii=False), encoding="utf-8",
        )
    except (OSError, TypeError, json.JSONDecodeError):
        logger.warning("Unable to persist Live Studio segment metadata")


def _save_live_overlay(
    session: dict,
    segment: dict,
    pcm: bytes,
    offset_ms: int,
    duck_db: float = -12.0,
) -> Optional[dict]:
    """Write one human interrupt to a WAV and attach it to its segment."""
    if not pcm:
        return None
    from .live.wav_writer import write_wav

    session_dir = Path(session["dir"])
    index = int(segment.get("index", 0))
    existing = segment.setdefault("overlays", [])
    number = len(existing) + 1
    filename = f"seg_{index:04d}_overlay_{number:02d}.wav"
    while (session_dir / filename).exists():
        number += 1
        filename = f"seg_{index:04d}_overlay_{number:02d}.wav"
    path = session_dir / filename
    write_wav(path, pcm, sample_rate=16000, channels=1)
    normalize_wav_loudness(path)
    duration_ms = int(round(len(pcm) / 32))  # 16 kHz mono PCM16 = 32 bytes/ms
    if duration_ms <= 0:
        return None
    entry = {
        "id": f"ov_{number:02d}",
        "file": filename,
        "offset_ms": max(0, int(offset_ms)),
        "duration_ms": duration_ms,
        "duck_db": duck_db,
        "gain_db": 0.0,
    }
    existing.append(entry)
    _persist_live_session_segments(session)
    return entry


def _ensure_live_preview_normalized(
    session_id: str,
    filename: str,
    target: Path,
    sessions: dict[str, dict],
    outputs_dir: Path,
) -> None:
    """Normalize a segment on first preview, including legacy sessions."""
    if filename == "final.wav":
        return

    session = sessions.get(session_id)
    if session is None:
        session_dir = (outputs_dir / "live_studio" / session_id).resolve()
        meta_path = session_dir / "meta.json"
        if not meta_path.exists():
            return
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        segments = metadata.get("segments", [])
        for segment in segments:
            index = segment.get("index", 0)
            expected = segment.get("audio_filename") or f"seg_{index:04d}.wav"
            if expected == filename and not segment.get("loudness_normalized"):
                normalize_wav_loudness(target)
                segment["audio_filename"] = filename
                segment["loudness_normalized"] = True
                metadata["segments"] = segments
                meta_path.write_text(
                    json.dumps(metadata, ensure_ascii=False), encoding="utf-8",
                )
            return
        return

    for segment in session["segments"]:
        index = segment.get("index", 0)
        expected = segment.get("audio_filename") or f"seg_{index:04d}.wav"
        if expected != filename:
            continue
        if not segment.get("loudness_normalized"):
            normalize_wav_loudness(target)
            segment["audio_filename"] = filename
            segment["loudness_normalized"] = True
            _persist_live_session_segments(session)
        return


def create_app(config_path: Optional[str] = None) -> FastAPI:
    config = load_config(config_path)
    sample_manager = SampleManager(config.voices.expanded_base_dir, config.voices.default_voice)
    engine = create_engine(config, sample_manager)

    def reload_engine() -> None:
        """按当前 config 重建长驻引擎。

        切换 / 保存 TTS provider 后必须重建，否则 /api/generate、
        /v1/audio/speech 这些走长驻 engine 的接口仍用旧 provider。
        """
        nonlocal engine
        engine = create_engine(config, sample_manager)

    static_dir = Path(__file__).resolve().parent / "static"
    # 新界面（搬来的 yovoice 工作台）构建产物；缺失时自动回落到旧界面。
    web_dist = Path(__file__).resolve().parent.parent / "web" / "dist"
    outputs_dir = config.outputs.expanded_base_dir
    outputs_dir.mkdir(parents=True, exist_ok=True)
    history: deque[GenerationRecord] = deque(maxlen=config.outputs.history_limit)
    live_speakers_list = list(getattr(config.voices, "live_speakers", []) or [])
    podcast_manager = PodcastManager(
        outputs_dir / "podcasts", outputs_dir,
        live_speakers=live_speakers_list,
        pause_settings=config.performance.pauses,
    )
    bgm_dir = outputs_dir / "bgm"
    bgm_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="Speech Studio",
        description="Qwen-TTS primary dialogue generation and voice management UI with local MLX fallback",
        version="0.3.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=True,
    )
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    no_cache_headers = {
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0",
    }

    @app.get("/legacy", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/legacy/", response_class=HTMLResponse, include_in_schema=False)
    def legacy_index() -> FileResponse:
        return FileResponse(static_dir / "index.html", headers=no_cache_headers)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> FileResponse:
        if (web_dist / "index.html").is_file():
            return FileResponse(web_dist / "index.html", headers=no_cache_headers)
        return FileResponse(static_dir / "index.html", headers=no_cache_headers)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="healthy",
            model=config.model.model_id,
            quantize_bits=config.model.quantize_bits,
            voices_count=len(sample_manager.list_samples()),
            default_voice=config.voices.default_voice,
        )

    @app.get("/api/config", response_model=AppConfigResponse)
    def get_config() -> AppConfigResponse:
        sample_manager.refresh()
        # Return the actual effective default voice (fallback if configured one is missing)
        effective_default = config.voices.default_voice
        if sample_manager.resolve(effective_default) is None:
            samples = sample_manager.list_samples()
            if samples:
                effective_default = samples[0].speaker
        return AppConfigResponse(
            model=config.model.model_id,
            tts_provider=_configured_tts_provider(config),
            quantize_bits=config.model.quantize_bits,
            default_voice=effective_default,
            diffusion_steps=config.model.diffusion_steps,
            cfg_scale=config.model.cfg_scale,
            max_speech_tokens=config.model.max_speech_tokens,
            use_semantic=config.model.use_semantic,
            use_coreml_semantic=config.model.use_coreml_semantic,
            seed=config.model.seed,
            voices_path=str(config.voices.base_dir),
            outputs_path=str(config.outputs.base_dir),
            use_remote_qwen=getattr(config.model, "use_remote_qwen", False),
            qwen_base_url=getattr(config.model, "qwen_base_url", ""),
            qwen_model_id=getattr(config.model, "qwen_model_id", ""),
            qwen_api_key_configured=bool(getattr(config.model, "qwen_api_key", "")),
            minimax_api_mode=getattr(config.model, "minimax_api_mode", "native"),
            minimax_api_key_configured=bool(getattr(config.model, "minimax_api_key", "")),
            minimax_base_url=getattr(config.model, "minimax_base_url", ""),
            minimax_model_id=getattr(config.model, "minimax_model_id", ""),
            minimax_voice_id=getattr(config.model, "minimax_voice_id", ""),
            minimax_emotion=getattr(config.model, "minimax_emotion", ""),
            minimax_speed=getattr(config.model, "minimax_speed", 1.0),
            minimax_volume=getattr(config.model, "minimax_volume", 1.0),
            minimax_pitch=getattr(config.model, "minimax_pitch", 0),
            max_segment_chars=getattr(config.model, "max_segment_chars", 200),
            stereo=getattr(config.model, "stereo", False),
            spatial_jitter=getattr(config.model, "spatial_jitter", False),
            segment_gap_seconds=getattr(config.model, "segment_gap_seconds", 1.0),
            speaker_gap_seconds=getattr(config.model, "speaker_gap_seconds", 1.0),
        )

    @app.post("/api/config", response_model=AppConfigResponse)
    def update_config(request: AppConfigUpdateRequest) -> AppConfigResponse:
        overrides = {}
        if request.voices_path is not None:
            overrides["voices"] = {"base_dir": request.voices_path}
        if request.outputs_path is not None:
            overrides["outputs"] = {"base_dir": request.outputs_path}
        if request.default_voice is not None:
            overrides["voices"] = overrides.get("voices", {})
            overrides["voices"]["default_voice"] = request.default_voice
        if request.diffusion_steps is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["diffusion_steps"] = request.diffusion_steps
        if request.quantize_bits is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["quantize_bits"] = request.quantize_bits
        if request.cfg_scale is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["cfg_scale"] = request.cfg_scale
        if request.max_speech_tokens is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["max_speech_tokens"] = request.max_speech_tokens
        if request.use_semantic is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["use_semantic"] = request.use_semantic
        if request.use_coreml_semantic is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["use_coreml_semantic"] = request.use_coreml_semantic
        if request.seed is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["seed"] = request.seed
        if request.use_remote_qwen is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["use_remote_qwen"] = request.use_remote_qwen
        if request.qwen_base_url is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["qwen_base_url"] = request.qwen_base_url
        if request.qwen_model_id is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["qwen_model_id"] = request.qwen_model_id
        if request.qwen_api_key is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["qwen_api_key"] = request.qwen_api_key
        if request.tts_provider is not None:
            if request.tts_provider not in {"local", "qwen", "minimax", "omnivoice", "yovoice", "fish"}:
                raise HTTPException(status_code=400, detail="Invalid TTS provider")
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["tts_provider"] = request.tts_provider
        if request.minimax_api_mode is not None:
            if request.minimax_api_mode not in {"native", "openai"}:
                raise HTTPException(status_code=400, detail="Invalid MiniMax API mode")
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["minimax_api_mode"] = request.minimax_api_mode
        if request.minimax_api_key is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["minimax_api_key"] = request.minimax_api_key
        if request.minimax_base_url is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["minimax_base_url"] = request.minimax_base_url
        if request.minimax_model_id is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["minimax_model_id"] = request.minimax_model_id
        if request.minimax_voice_id is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["minimax_voice_id"] = request.minimax_voice_id
        if request.minimax_emotion is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["minimax_emotion"] = request.minimax_emotion
        if request.minimax_speed is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["minimax_speed"] = request.minimax_speed
        if request.minimax_volume is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["minimax_volume"] = request.minimax_volume
        if request.minimax_pitch is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["minimax_pitch"] = request.minimax_pitch
        if request.max_segment_chars is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["max_segment_chars"] = request.max_segment_chars
        if request.stereo is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["stereo"] = request.stereo
        if request.spatial_jitter is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["spatial_jitter"] = request.spatial_jitter
        if request.segment_gap_seconds is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["segment_gap_seconds"] = request.segment_gap_seconds
        if request.speaker_gap_seconds is not None:
            overrides["model"] = overrides.get("model", {})
            overrides["model"]["speaker_gap_seconds"] = request.speaker_gap_seconds

        config.apply_overrides(overrides)
        config.ensure_tts_providers()
        if any(
            value is not None
            for value in (
                request.qwen_base_url,
                request.qwen_model_id,
                request.qwen_api_key,
            )
        ):
            for profile in config.tts_providers:
                if profile.provider == "qwen":
                    profile.base_url = config.model.qwen_base_url
                    profile.model_id = config.model.qwen_model_id
                    profile.api_key = config.model.qwen_api_key
        if any(
            value is not None
            for value in (
                request.minimax_api_mode,
                request.minimax_api_key,
                request.minimax_base_url,
                request.minimax_model_id,
                request.minimax_voice_id,
                request.minimax_emotion,
                request.minimax_speed,
                request.minimax_volume,
                request.minimax_pitch,
            )
        ):
            for profile in config.tts_providers:
                if profile.provider == "minimax":
                    profile.api_mode = config.model.minimax_api_mode
                    profile.api_key = config.model.minimax_api_key
                    profile.base_url = config.model.minimax_base_url
                    profile.model_id = config.model.minimax_model_id
                    profile.voice_id = config.model.minimax_voice_id
                    profile.emotion = config.model.minimax_emotion
                    profile.speed = config.model.minimax_speed
                    profile.volume = config.model.minimax_volume
                    profile.pitch = config.model.minimax_pitch
        if config_path:
            save_config_to_yaml(config, config_path)
        # Sync sample_manager with any changed voice settings
        sample_manager.update_settings(
            base_dir=config.voices.expanded_base_dir,
            default_voice=config.voices.default_voice,
        )
        return get_config()

    @app.get("/api/tts/providers")
    def list_tts_providers() -> list[dict]:
        config.ensure_tts_providers()
        return [
            _tts_profile_response(profile, config.active_tts_provider)
            for profile in config.tts_providers
        ]

    @app.post("/api/tts/providers")
    def save_tts_provider(request: TTSProviderProfileRequest) -> dict:
        config.ensure_tts_providers()
        profile_id = request.id or f"{request.provider}-{uuid.uuid4().hex[:8]}"
        existing = next(
            (profile for profile in config.tts_providers if profile.id == profile_id),
            None,
        )
        api_key = request.api_key
        if api_key is None and existing is not None:
            api_key = existing.api_key
        profile = TTSProviderProfile(
            id=profile_id,
            name=request.name.strip(),
            provider=request.provider,
            api_mode=request.api_mode,
            base_url=request.base_url.strip(),
            api_key=(api_key or "").strip(),
            model_id=request.model_id.strip(),
            voice_id=request.voice_id.strip(),
            emotion=request.emotion.strip(),
            speed=request.speed,
            volume=request.volume,
            pitch=request.pitch,
        )
        if existing is None:
            config.tts_providers.append(profile)
        else:
            config.tts_providers[
                config.tts_providers.index(existing)
            ] = profile
        if request.active or not config.active_tts_provider:
            config.active_tts_provider = profile.id
        if config.active_tts_provider == profile.id:
            config.apply_tts_provider(profile.id)
            reload_engine()
        if config_path:
            save_config_to_yaml(config, config_path)
        return _tts_profile_response(profile, config.active_tts_provider)

    @app.post("/api/tts/providers/{provider_id}/activate")
    def activate_tts_provider(provider_id: str) -> dict:
        config.ensure_tts_providers()
        try:
            profile = config.apply_tts_provider(provider_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        reload_engine()
        if config_path:
            save_config_to_yaml(config, config_path)
        return _tts_profile_response(profile, config.active_tts_provider)

    @app.delete("/api/tts/providers/{provider_id}")
    def delete_tts_provider(provider_id: str) -> dict:
        config.ensure_tts_providers()
        if provider_id == config.active_tts_provider:
            raise HTTPException(status_code=409, detail="不能删除当前启用的 TTS 配置")
        before = len(config.tts_providers)
        config.tts_providers = [
            profile for profile in config.tts_providers if profile.id != provider_id
        ]
        if len(config.tts_providers) == before:
            raise HTTPException(status_code=404, detail="TTS 配置不存在")
        if config_path:
            save_config_to_yaml(config, config_path)
        return {"id": provider_id, "deleted": True}

    @app.post("/api/tts/providers/{provider_id}/test")
    async def test_tts_provider(
        provider_id: str, request: TTSProviderTestRequest,
    ) -> dict:
        config.ensure_tts_providers()
        try:
            profile = config.get_tts_provider(provider_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        test_config = copy.deepcopy(config)
        test_config.tts_providers = [copy.deepcopy(profile)]
        test_config.active_tts_provider = profile.id
        test_config.apply_tts_provider(profile.id)
        target_engine = create_engine(test_config, sample_manager)
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: target_engine.generate_single(
                    text=request.text,
                    voice=None,
                    output_format="wav",
                ),
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "id": profile.id,
            "name": profile.name,
            "ok": True,
            "generation_seconds": result.generation_seconds,
            "duration_seconds": result.duration_seconds,
        }

    @app.get("/api/voices", response_model=VoiceListResponse)
    def list_api_voices() -> VoiceListResponse:
        sample_manager.refresh()
        samples = sample_manager.list_samples()
        voices = [_voice_info(sample, config.voices.default_voice) for sample in samples]
        # If configured default voice doesn't exist, mark the first voice as default
        if voices and not any(v.is_default for v in voices):
            voices[0].is_default = True
        return VoiceListResponse(voices=voices)

    @app.post("/api/voices", response_model=VoiceInfo)
    async def upload_voice(
        speaker: Optional[str] = Form(None),
        transcript: str = Form(""),
        overwrite: bool = Form(False),
        audio_file: UploadFile = File(...),
    ) -> VoiceInfo:
        if not audio_file.filename:
            raise HTTPException(status_code=400, detail="Audio file is required")
        # Derive speaker from filename if not provided
        effective_speaker = speaker
        if not effective_speaker:
            effective_speaker = Path(audio_file.filename).stem
        audio_bytes = await audio_file.read()
        try:
            sample = sample_manager.add_voice(speaker=effective_speaker, audio_bytes=audio_bytes, transcript=transcript, overwrite=overwrite)
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _voice_info(sample, config.voices.default_voice)

    @app.put("/api/voices/{speaker}/transcript", response_model=VoiceInfo)
    def update_transcript(speaker: str, request: TranscriptUpdateRequest) -> VoiceInfo:
        sample = sample_manager.update_transcript(speaker, request.transcript)
        return _voice_info(sample, config.voices.default_voice)

    @app.post("/api/voices/{speaker}/cache", response_model=VoiceInfo)
    def warm_voice_cache(speaker: str) -> VoiceInfo:
        sample = engine.ensure_voice_cache_ready(speaker)
        return _voice_info(sample, config.voices.default_voice)

    @app.delete("/api/voices/{speaker}")
    def delete_voice(speaker: str) -> dict[str, str]:
        if speaker == config.voices.default_voice:
            raise HTTPException(status_code=400, detail="Cannot delete the configured default voice")
        try:
            sample_manager.delete_voice(speaker)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"status": "deleted", "speaker": speaker}

    @app.post("/api/outputs/prune", response_model=PruneOutputsResponse)
    def prune_outputs(request: PruneOutputsRequest) -> PruneOutputsResponse:
        """Delete oldest generated audio files, keeping only the most recent *keep_count*."""
        audio_exts = {".wav", ".flac", ".ogg"}
        files = [f for f in outputs_dir.iterdir() if f.is_file() and f.suffix.lower() in audio_exts]
        files_sorted = sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)
        to_keep = files_sorted[:request.keep_count]
        to_delete = files_sorted[request.keep_count:]

        deleted_names: list[str] = []
        for f in to_delete:
            f.unlink(missing_ok=True)
            deleted_names.append(f.name)

        # Sync in-memory history
        keep_set = {f.name for f in to_keep}
        for _ in range(len(history)):
            record = history.popleft()
            if record.filename in keep_set:
                history.append(record)

        return PruneOutputsResponse(
            deleted=deleted_names,
            kept=[f.name for f in to_keep],
        )

    @app.get("/api/voices/{speaker}/audio")
    def get_voice_audio(speaker: str) -> FileResponse:
        sample = sample_manager.resolve(speaker)
        if sample is None:
            raise HTTPException(status_code=404, detail="Voice not found")
        return FileResponse(sample.wav_path, media_type="audio/wav")

    @app.get("/api/generations", response_model=list[GenerationRecord])
    def list_generations() -> list[GenerationRecord]:
        return list(history)

    @app.get("/api/outputs/{filename}")
    def get_generated_audio(filename: str) -> FileResponse:
        output_path = (outputs_dir / filename).resolve()
        if output_path.parent != outputs_dir.resolve() or not output_path.exists():
            raise HTTPException(status_code=404, detail="Output not found")
        return FileResponse(output_path)

    def _store_generation(request_text: str, output_format: str, result) -> GenerationRecord:
        request_id = uuid.uuid4().hex[:12]
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = f"{timestamp}-{request_id}.{output_format}"
        output_path = outputs_dir / filename
        output_path.write_bytes(result.audio_bytes)
        record = GenerationRecord(
            request_id=request_id,
            filename=filename,
            audio_url=f"/api/outputs/{filename}",
            input_text=request_text,
            output_format=output_format,
            duration_seconds=result.duration_seconds,
            generation_seconds=result.generation_seconds,
            resolved_speakers=result.resolved_speakers,
            segment_count=getattr(result, "segment_count", 1),
            created_at=datetime.now().isoformat(),
        )
        history.appendleft(record)
        return record

    @app.post("/api/generate", response_model=GenerationRecord)
    def generate_audio(request: GenerateRequest) -> GenerationRecord:
        target_engine = engine
        if request.engine is not None:
            is_remote = getattr(config.model, "use_remote_qwen", False)
            if request.engine == "remote" and not is_remote:
                from .engines.qwen_remote import QwenRemoteEngine
                target_engine = QwenRemoteEngine(config, sample_manager)
            elif request.engine == "local" and is_remote:
                from .engines.local_vibevoice import LocalVibeVoiceEngine
                target_engine = LocalVibeVoiceEngine(config, sample_manager)
        segment_gap = getattr(config.model, "segment_gap_seconds", 1.0)
        try:
            result = target_engine.generate_dialogue(
                text=request.text,
                output_format=request.output_format,
                preferred_voice=request.voice,
                voice_mapping=request.voice_mapping,
                segment_gap=segment_gap,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _store_generation(request.text, request.output_format, result)

    @app.post("/api/generate/stream")
    def generate_audio_stream(request: GenerateRequest) -> StreamingResponse:
        target_engine = engine
        if request.engine is not None:
            is_remote = getattr(config.model, "use_remote_qwen", False)
            if request.engine == "remote" and not is_remote:
                from .engines.qwen_remote import QwenRemoteEngine
                target_engine = QwenRemoteEngine(config, sample_manager)
            elif request.engine == "local" and is_remote:
                from .engines.local_vibevoice import LocalVibeVoiceEngine
                target_engine = LocalVibeVoiceEngine(config, sample_manager)

        max_chars = getattr(config.model, "max_segment_chars", 200)
        stereo = getattr(config.model, "stereo", False)
        spatial_jitter = getattr(config.model, "spatial_jitter", False)
        segment_gap = getattr(config.model, "segment_gap_seconds", 1.0)

        def event_generator():
            for event in target_engine.generate_with_segmentation_stream(
                text=request.text,
                output_format=request.output_format,
                max_chars=max_chars,
                preferred_voice=request.voice,
                voice_mapping=request.voice_mapping,
                stereo=stereo,
                spatial_jitter=spatial_jitter,
                segment_gap=segment_gap,
            ):
                if event["type"] == "complete":
                    result = event["result"]
                    record = _store_generation(request.text, request.output_format, result)
                    import json
                    yield f"event: complete\ndata: {json.dumps(record.model_dump(), default=str)}\n\n"
                elif event["type"] == "error":
                    import json
                    yield f"event: error\ndata: {json.dumps({'message': event['message']})}\n\n"
                else:
                    import json
                    yield f"event: progress\ndata: {json.dumps(event)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    @app.get("/v1/voices", response_model=VoiceListResponse)
    def list_openai_voices() -> VoiceListResponse:
        return list_api_voices()

    @app.get("/v1/voices/details", response_model=VoiceListResponse)
    def list_openai_voice_details() -> VoiceListResponse:
        return list_api_voices()

    @app.post("/v1/audio/speech")
    def create_speech(request: SpeechRequest) -> StreamingResponse:
        result = engine.generate_single(
            text=request.input,
            voice=request.voice or config.voices.default_voice,
            output_format=request.response_format,
        )
        return StreamingResponse(
            io.BytesIO(result.audio_bytes),
            media_type=f"audio/{request.response_format}",
            headers={
                "Content-Disposition": f"attachment; filename=speech.{request.response_format}",
                "X-Generation-Time": f"{result.generation_seconds:.2f}",
            },
        )

    @app.post("/v1/audio/podcast")
    def create_podcast(request: PodcastRequest) -> StreamingResponse:
        result = engine.generate_dialogue(
            text=request.input,
            output_format=request.response_format,
            voice_mapping=request.voice_mapping,
        )
        return StreamingResponse(
            io.BytesIO(result.audio_bytes),
            media_type=f"audio/{request.response_format}",
            headers={
                "Content-Disposition": f"attachment; filename=podcast.{request.response_format}",
                "X-Generation-Time": f"{result.generation_seconds:.2f}",
            },
        )

    # ── Tone voices ─────────────────────────────────────────

    @app.get("/api/tone-voices/{speaker}")
    def list_tone_voices(speaker: str) -> list[VoiceInfo]:
        sample_manager.refresh()
        return [_voice_info(s, config.voices.default_voice) for s in sample_manager.list_tone_voices(speaker)]

    # ── Podcasts ────────────────────────────────────────────

    @app.post("/api/podcasts", response_model=PodcastProject)
    def create_podcast_project(request: CreatePodcastRequest) -> PodcastProject:
        return podcast_manager.create_project(
            title=request.title,
            text=request.text,
            output_format=request.output_format,
            gap_seconds=request.gap_seconds,
        )

    @app.get("/api/podcasts", response_model=PodcastListResponse)
    def list_podcast_projects() -> PodcastListResponse:
        return PodcastListResponse(podcasts=podcast_manager.list_projects())

    @app.get("/api/podcasts/{project_id}", response_model=PodcastProject)
    def get_podcast_project(project_id: str) -> PodcastProject:
        project = podcast_manager.get_project(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Podcast not found")
        return project

    @app.delete("/api/podcasts/{project_id}")
    def delete_podcast_project(project_id: str) -> dict[str, str]:
        if not podcast_manager.delete_project(project_id):
            raise HTTPException(status_code=404, detail="Podcast not found")
        return {"status": "deleted", "project_id": project_id}

    @app.put("/api/podcasts/{project_id}/gap", response_model=PodcastProject)
    def update_podcast_gap(
        project_id: str,
        request: UpdateGapRequest,
    ) -> PodcastProject:
        try:
            return podcast_manager.update_gap(project_id, request.gap_seconds)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.put("/api/podcasts/{project_id}/segments/{index}", response_model=PodcastProject)
    def update_podcast_segment(
        project_id: str,
        index: int,
        request: UpdateSegmentRequest,
    ) -> PodcastProject:
        try:
            return podcast_manager.update_segment(
                project_id=project_id,
                index=index,
                text=request.text,
                speaker=request.speaker,
                tone=request.tone,
                speed=request.speed,
                pre_pause=request.pre_pause,
                post_pause=request.post_pause,
                bgm_filename=request.bgm_filename,
                bgm_position=request.bgm_position,
                bgm_volume=request.bgm_volume,
                bgm_fade_in=request.bgm_fade_in,
                bgm_fade_out=request.bgm_fade_out,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/podcasts/{project_id}/segments/{index}/insert", response_model=PodcastProject)
    def insert_podcast_segment(project_id: str, index: int) -> PodcastProject:
        try:
            return podcast_manager.insert_segment(project_id, index)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/podcasts/{project_id}/segments/{index}", response_model=PodcastProject)
    def delete_podcast_segment(project_id: str, index: int) -> PodcastProject:
        try:
            return podcast_manager.delete_segment(project_id, index)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/podcasts/{project_id}/segments/{index}/regenerate", response_model=PodcastProject)
    def regenerate_podcast_segment(
        project_id: str,
        index: int,
        request: RegenerateSegmentRequest,
    ) -> PodcastProject:
        target_engine = _resolve_engine(request.engine, config, sample_manager)
        try:
            return podcast_manager.regenerate_segment(
                project_id=project_id,
                index=index,
                engine=target_engine,
                sample_manager=sample_manager,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/podcasts/{project_id}/generate-all", response_model=PodcastProject)
    def generate_all_podcast_segments(
        project_id: str,
        request: RegenerateSegmentRequest,
    ) -> PodcastProject:
        target_engine = _resolve_engine(request.engine, config, sample_manager)
        try:
            return podcast_manager.generate_all_pending(
                project_id=project_id,
                engine=target_engine,
                sample_manager=sample_manager,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── BGM Library ──────────────────────────────────────────

    @app.get("/api/bgm", response_model=BgmListResponse)
    def list_bgm_tracks() -> BgmListResponse:
        tracks: list[BgmTrack] = []
        for f in sorted(bgm_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in {".mp3", ".wav", ".flac", ".ogg"}:
                try:
                    import soundfile as sf
                    info = sf.info(str(f))
                    tracks.append(BgmTrack(filename=f.name, duration_seconds=info.duration))
                except Exception:
                    tracks.append(BgmTrack(filename=f.name, duration_seconds=0.0))
        return BgmListResponse(tracks=tracks)

    @app.post("/api/bgm")
    async def upload_bgm(audio_file: UploadFile = File(...)) -> BgmTrack:
        if not audio_file.filename:
            raise HTTPException(status_code=400, detail="Audio file is required")
        safe_name = Path(audio_file.filename).name
        allowed_exts = {".mp3", ".wav", ".flac", ".ogg"}
        if Path(safe_name).suffix.lower() not in allowed_exts:
            raise HTTPException(status_code=400, detail="Invalid audio file format. Allowed: mp3, wav, flac, ogg")
        target_path = bgm_dir / safe_name
        content = await audio_file.read()
        target_path.write_bytes(content)
        try:
            import soundfile as sf
            info = sf.info(str(target_path))
            return BgmTrack(filename=safe_name, duration_seconds=info.duration)
        except Exception:
            return BgmTrack(filename=safe_name, duration_seconds=0.0)

    def _resolve_bgm_path(filename: str) -> Path:
        target_path = (bgm_dir / filename).resolve()
        try:
            target_path.relative_to(bgm_dir.resolve())
        except ValueError:
            raise HTTPException(status_code=404, detail="BGM track not found")
        if not target_path.exists():
            raise HTTPException(status_code=404, detail="BGM track not found")
        return target_path

    @app.delete("/api/bgm/{filename}")
    def delete_bgm(filename: str) -> dict[str, str]:
        target_path = _resolve_bgm_path(filename)
        target_path.unlink()
        return {"status": "deleted", "filename": filename}

    @app.get("/api/bgm/{filename}")
    def get_bgm_audio(filename: str) -> FileResponse:
        target_path = _resolve_bgm_path(filename)
        return FileResponse(target_path)

    @app.post("/api/podcasts/{project_id}/merge")
    def merge_podcast(project_id: str) -> dict[str, str]:
        try:
            filename = podcast_manager.merge_project(project_id, bgm_dir=bgm_dir)
            return {
                "status": "merged",
                "filename": filename,
                "audio_url": f"/api/outputs/{filename}",
            }
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/podcasts/{project_id}/audio/{filename}")
    def get_podcast_segment_audio(project_id: str, filename: str) -> FileResponse:
        audio_dir = outputs_dir / "podcasts" / project_id
        audio_path = (audio_dir / filename).resolve()
        if audio_path.parent != audio_dir.resolve() or not audio_path.exists():
            raise HTTPException(status_code=404, detail="Audio segment not found")
        return FileResponse(audio_path, media_type="audio/wav")

    # ── Live session services ───────────────────────────────────────────
    from .live.session import (
        LiveSessionRegistry, LiveState, Trigger, IllegalStateTransition,
    )
    from .live.asr_engine import ASRConfig

    live_registry = LiveSessionRegistry(
        asr_config=ASRConfig(**config.asr.model_dump())
    )

    def _asr_status() -> dict:
        asr = live_registry.get_asr()
        status = asr.progress
        status.update({
            "enabled": bool(getattr(config.asr, "enabled", False)),
            "ready": asr.is_ready,
            "warming": asr.is_warming,
            "model": config.asr.model,
        })
        return status

    @app.get("/api/asr/status")
    def get_asr_status() -> dict:
        return _asr_status()

    # ── Live Studio (independent online broadcast) ─────────────────────
    # A self-contained live broadcast: AI segments are TTS-generated and
    # streamed to the client; LIVE (human) segments open the mic only
    # AFTER the previous AI segment finishes playing on the client.

    live_studio_sessions: dict[str, dict] = {}

    def _live_sample(speaker: str):
        """把剧本角色解析成音色：先按名字查音色库，再查角色库绑定的参考音色。

        角色库里保存的角色名可能与参考音色不同（例如角色 Eve 绑定 Elyn），
        因此仅查音色库会误报“角色不存在”。
        """
        sample = sample_manager.resolve(speaker)
        if sample is not None:
            return sample
        target = speaker.strip().lower()
        if not target:
            return None
        try:
            # yovoice_backend 在 create_app 末尾创建，路由执行时已就绪。
            characters = yovoice_backend.characters()
        except NameError:
            return None
        for character in characters:
            if str(character.get("name") or "").strip().lower() != target:
                continue
            settings = character.get("settings") or {}
            voice_id = str(settings.get("voiceId") or "").strip()
            if voice_id:
                return sample_manager.resolve(voice_id)
        return None

    def _live_character_settings(speaker: str) -> dict:
        """角色自己的生成参数（语速等）：按角色名或绑定音色匹配。"""
        target = (speaker or "").strip().lower()
        if not target:
            return {}
        try:
            characters = yovoice_backend.characters()
        except NameError:
            return {}
        for character in characters:
            settings = character.get("settings") or {}
            name = str(character.get("name") or "").strip().lower()
            voice_id = str(settings.get("voiceId") or "").strip().lower()
            if target in {name, voice_id}:
                return settings
        return {}

    def _live_speed(speaker: str) -> float:
        """演播厅也沿用角色的语速设置，否则 0.75 的角色会被按 1.0 朗读。"""
        return _normalize_speed(_live_character_settings(speaker).get("speed"))

    @app.post("/api/live/analyze")
    async def analyze_live_script(request: Request) -> dict:
        """解析剧本，报告识别到的说话人，供新建对话框确认后再创建。

        前端不再自己猜测说话人：它只把用户粘贴的文本送来，由这里用与创建
        会话完全相同的 `parse_script` 给出结果。这样「哪些名字是角色」
        只有一处定义，正文里的冒号不会被前端和后端判成两个答案。

        响应：
        - `speakers`：按首次出现顺序，含段数、是否已有音色、是否真人角色
        - `unknown`：没有匹配音色、也不是真人角色的角色名
        - `is_tagged`：剧本是否带说话人；false 表示会被当成纯旁白
        """
        body = await request.json()
        text = (body.get("text") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="text is required")

        from .engines.base import parse_script

        # 用户在新建对话框里划掉的「不是角色」的名字：解析时按正文处理。
        excluded = {
            str(item).strip()
            for item in (body.get("excluded_speakers") or [])
            if str(item).strip()
        }
        parsed, chapters, is_tagged = parse_script(text, excluded=excluded)
        live_speakers = [str(item).strip() for item in (body.get("live_speakers") or []) if str(item).strip()]
        live_lower = {name.lower() for name in live_speakers}

        sample_manager.refresh()
        order: list[str] = []
        counts: dict[str, int] = {}
        for seg in parsed:
            speaker = (seg.get("speaker") or "").strip()
            if not speaker:
                continue
            key = speaker.lower()
            if key not in counts:
                order.append(speaker)
            counts[key] = counts.get(key, 0) + 1

        speakers = []
        unknown = []
        for name in order:
            is_live = name.lower() in live_lower
            voice = None if is_live else _live_sample(name)
            resolved = voice.speaker if voice is not None else ""
            speakers.append({
                "name": name,
                "segments": counts[name.lower()],
                "is_live": is_live,
                "resolved_voice": resolved,
                "has_voice": bool(resolved),
            })
            if not is_live and not resolved:
                unknown.append(name)

        return {
            "is_tagged": is_tagged,
            "speakers": speakers,
            "unknown": unknown,
            "chapters": len(chapters),
            "segment_count": len(parsed),
        }

    @app.post("/api/live/start")
    async def start_live_studio(request: Request) -> dict:
        """Start a live studio session from a tagged dialogue script.

        Parses the script into segments. Segments whose speaker matches the
        requested live_speakers (or config.voices.live_speakers when omitted)
        are marked LIVE (human); the rest are AI. TTS speakers are resolved
        against the voice library case-insensitively — speakers whose voice is
        missing are flagged so the UI can block playback until it is uploaded.
        Returns a session_id to connect the WebSocket driver.
        """
        body = await request.json()
        text = (body.get("text") or "").strip()
        title = (body.get("title") or "").strip()
        requested_live = [
            str(item).strip() for item in (body.get("live_speakers") or []) if str(item).strip()
        ]
        if not text:
            raise HTTPException(status_code=400, detail="text is required")

        from .engines.base import parse_script, strip_script_markdown
        excluded = {
            str(item).strip()
            for item in (body.get("excluded_speakers") or [])
            if str(item).strip()
        }
        tagged, chapters, is_tagged = parse_script(text, excluded=excluded)
        if not is_tagged:
            # Plain narration（可能仍是 Markdown）：去掉注释/标题后作为一段。
            narration = strip_script_markdown(text)
            tagged = [{"speaker": None, "text": narration or text}]
            chapters = []

        # 真人演播角色：显式传了 live_speakers（哪怕空数组）就以它为准；
        # 只有字段缺省时才回退到配置的 live_speakers。
        if "live_speakers" in body:
            live_speakers = requested_live
        else:
            live_speakers = list(getattr(config.voices, "live_speakers", []) or [])
        live_lower = {name.lower() for name in live_speakers}

        # 新建时的人工音色绑定：{角色名(小写): 音色名}。绑定优先于角色库默认音色，
        # 用于调试（例如 Aaron → aaron.exa，宽粉 → Elyn/Crisp）。
        raw_bindings = body.get("voice_bindings")
        voice_bindings: dict[str, str] = {}
        if isinstance(raw_bindings, dict):
            for key, value in raw_bindings.items():
                name = str(key or "").strip()
                voice_name = str(value or "").strip()
                if name and voice_name:
                    voice_bindings[name.lower()] = voice_name

        sample_manager.refresh()
        missing: list[str] = []
        missing_lower: set[str] = set()
        segs = []
        for i, seg in enumerate(tagged):
            speaker = (seg.get("speaker") or "").strip()
            is_live = bool(speaker) and speaker.lower() in live_lower
            if is_live:
                # 真人演播段：由用户录音，不依赖音色库。
                resolved_voice = speaker
                status = "pending"
                source = "live"
            else:
                source = "tts"
                status = "pending"
                if speaker:
                    bound = voice_bindings.get(speaker.lower())
                    sample = (
                        sample_manager.resolve(bound) if bound else _live_sample(speaker)
                    )
                    if sample is not None:
                        resolved_voice = sample.speaker
                    else:
                        # 角色在音色库与角色库中都找不到：先允许创建，开始演播时由界面拦截。
                        resolved_voice = ""
                        status = "missing"
                        if speaker.lower() not in missing_lower:
                            missing_lower.add(speaker.lower())
                            missing.append(speaker)
                else:
                    resolved_voice = config.voices.default_voice
            segs.append({
                "index": i,
                "text": seg["text"].strip(),
                "speaker": speaker,
                "resolved_voice": resolved_voice,
                "source": source,
                "status": status,
                "speed": _live_speed(speaker or config.voices.default_voice)
                if source == "tts" else 1.0,
            })

        asr_required = bool(getattr(config.asr, "enabled", False)) and any(
            seg["source"] == "live" for seg in segs
        )
        if asr_required:
            live_registry.get_asr().start_warmup()

        session_id = uuid.uuid4().hex[:12]
        session_dir = outputs_dir / "live_studio" / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        # Text-derived pauses, shared by playback, merge and export.
        pauses = plan_boundary_pauses(segs, config.performance.pauses, seed=session_id)
        for seg, pause_ms in zip(segs, pauses):
            seg["pause_before_ms"] = int(pause_ms)

        if not title and segs:
            title = segs[0]["text"].strip()[:30]
        if not title:
            title = session_id

        live_studio_sessions[session_id] = {
            "session_id": session_id,
            "title": title,
            "segments": segs,
            "chapters": chapters,
            "cursor": 0,
            "state": "IDLE",
            "dir": str(session_dir),
            "stop_requested": False,
            "prefetch_locks": {},
            "voice_bindings": voice_bindings,
        }
        # Persist metadata for sidebar history
        import json as _json
        (session_dir / "meta.json").write_text(
            _json.dumps({
                "session_id": session_id,
                "title": title,
                "created_at": datetime.now().isoformat(),
                "segments": segs,
                "chapters": chapters,
                "segment_count": len(segs),
                "first_text": segs[0]["text"][:50] if segs else "",
                "voice_bindings": voice_bindings,
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "session_id": session_id,
            "title": title,
            "segments": segs,
            "chapters": chapters,
            "live_speakers": sorted(live_speakers),
            "missing_voices": missing,
            "voice_bindings": voice_bindings,
            "asr_required": asr_required,
            "asr": _asr_status(),
        }

    def _save_live_meta(session: dict) -> None:
        """把内存里的段状态写回 meta.json，刷新页面后不丢“已生成”。"""
        meta_path = Path(session["dir"]) / "meta.json"
        if not meta_path.exists():
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["segments"] = session["segments"]
            meta["chapters"] = session.get("chapters", [])
            if session.get("voice_bindings") is not None:
                meta["voice_bindings"] = session["voice_bindings"]
            meta_path.write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf-8",
            )
        except Exception:
            pass

    def _live_segment_wav(session: dict, index: int) -> Path:
        return Path(session["dir"]) / f"seg_{index:04d}.wav"

    def _live_next_tts_index(session: dict) -> int | None:
        """找下一个还没做好的 AI 段；没有就返回 None。

        以文件是否存在为准：重录/改词把文件删掉后会被重新排到队里。
        缺音色或已经失败（status=error）的段跳过，避免反复撞同一个错误。
        """
        for index, segment in enumerate(session.get("segments", [])):
            if segment.get("source") != "tts":
                continue
            if not (segment.get("resolved_voice") or "").strip():
                continue
            if segment.get("status") in ("missing", "error"):
                continue
            if _live_segment_wav(session, index).exists():
                continue
            return index
        return None

    async def _live_generation_worker(session: dict) -> None:
        """后台顺序生成所有还没做好的 AI 段。

        与前台播放完全解耦：不看驱动演到哪一段、不等真人录音，只要队列里
        还有未生成的段就一段接一段做；失败记录到 generation_failures 里继续
        做后面的段，前台需要这一段时会拿到“失败”而不是无限等待。
        """
        engine = _resolve_engine(
            session.get("engine_name"), config, sample_manager,
        )
        loop = asyncio.get_event_loop()
        while True:
            index = _live_next_tts_index(session)
            if index is None:
                return
            segment = session["segments"][index]
            text = segment.get("text", "")
            voice = segment["resolved_voice"]
            speed = float(segment.get("speed") or 1.0)
            wav_path = _live_segment_wav(session, index)
            # 上一轮的错误不再拦着这一轮：重试期间前台不应再看到旧失败。
            (session.setdefault("generation_failures", {})).pop(index, None)
            events = session.setdefault("generation_events", {})
            event = events.setdefault(index, asyncio.Event())
            event.clear()
            lock = session.setdefault("prefetch_locks", {}).setdefault(index, asyncio.Lock())
            async with lock:
                try:
                    result = await loop.run_in_executor(
                        None,
                        lambda: generate_single_with_pauses(
                            engine,
                            text=text,
                            voice=voice,
                            output_format="wav",
                            pause_settings=config.performance.pauses,
                            speed=speed,
                        ),
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Live background TTS failed for segment %s: %s", index, exc,
                    )
                    session.setdefault("generation_failures", {})[index] = str(exc)
                    segment["status"] = "error"
                    _save_live_meta(session)
                    event.set()
                    continue

                # 生成期间文本被改掉：这份结果作废，下一轮按新文本重来。
                if (segment.get("text", "") != text
                        or (segment.get("resolved_voice") or "").strip() != voice):
                    event.set()
                    continue

                # 先写临时文件、归一化后再原子改名：前台以“文件存在”为准，
                # 不能让它读到写了一半的 WAV。
                partial_path = wav_path.with_name(f".seg_{index:04d}.partial.wav")
                try:
                    partial_path.write_bytes(result.audio_bytes)
                    await loop.run_in_executor(
                        None, normalize_wav_loudness, partial_path,
                    )
                    # 先把内存状态写好再改名：前台一旦看见文件就已经是“已生成”。
                    segment["audio_filename"] = f"seg_{index:04d}.wav"
                    segment["loudness_normalized"] = True
                    segment["status"] = "generated"
                    partial_path.replace(wav_path)
                    # 只做检测：长静音是否压缩由用户在界面上确认。
                    segment["long_pauses"] = await loop.run_in_executor(
                        None, detect_long_silences_file, wav_path,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    partial_path.unlink(missing_ok=True)
                    logger.warning(
                        "Live background TTS post-process failed for segment %s: %s",
                        index, exc,
                    )
                    session.setdefault("generation_failures", {})[index] = str(exc)
                    segment["status"] = "error"
                    _save_live_meta(session)
                    event.set()
                    continue

            (session.get("generation_failures") or {}).pop(index, None)
            _save_live_meta(session)
            event.set()

            sender = session.get("_driver_send")
            if sender is not None:
                # 只更新该行的“已生成/可试听”，不打断正在进行的录音提示。
                await sender({
                    "type": "segment_prefetched",
                    "index": index,
                    "source": "tts",
                    "audio_url": (
                        f"/api/live/{session['session_id']}/audio/seg_{index:04d}.wav"
                        f"?v={wav_path.stat().st_mtime_ns}"
                    ),
                    "long_pauses": segment.get("long_pauses") or [],
                })

    def ensure_live_generation(
        session: dict, engine_name: str | None = None,
    ) -> None:
        """启动这台会话的后台生成任务（每会话只保留一个，可重复调用）。"""
        if engine_name:
            session["engine_name"] = engine_name
        existing = session.get("generation_task")
        if existing is not None and not existing.done():
            return
        if _live_next_tts_index(session) is None:
            return
        session["generation_task"] = asyncio.create_task(
            _live_generation_worker(session),
        )

    @app.websocket("/ws/live/{session_id}")
    async def ws_live_studio(ws: WebSocket, session_id: str) -> None:
        """Drive a live studio session: AI -> play -> (human record) -> next.

        Protocol (server -> client, JSON text unless noted):
            {"type":"state","state":"AI_SPEAKING"|"RECORDING"|...}
            {"type":"segment_start","index":i,"source":"tts"|"live",
             "speaker":"...","text":"...","resolved_voice":"..."}
            {"type":"audio","index":i}           # followed by binary WAV frame
             {"type":"record_start","index":i,"target_text":"..."}
             {"type":"asr_partial","text":"..."}
             {"type":"alignment","matched":n,"total":n,"ratio":r}
             {"type":"restart","to_index":i,"from_index":j}
             {"type":"segment_done","index":i,"source":"tts"|"live",
              "audio_url":"/api/live/{sid}/audio/{i}"}
            {"type":"finished"}
            {"type":"error","message":"..."}

        Client -> server:
             {"type":"ai_finished","index":i}     # client finished playing AI wav
             {"type":"record_done","index":i}     # human finished recording
             {"type":"restart_from","index":i}    # restart from a clicked segment
             binary frames = PCM16 mono 16kHz mic audio during RECORDING
        """
        session = live_studio_sessions.get(session_id)
        if session is None:
            await ws.close(code=1008, reason="SESSION_NOT_FOUND")
            return
        await ws.accept()

        # 新连接总是解除“已停止”：停止后点“重录”/重新开始时驱动才不会被
        # 残留的 stop_requested 立刻打断。
        session["stop_requested"] = False

        # ?start_index=N：非演播状态下“重录这一段”从这里起重演。
        # 只要显式带了参数（含 0）就说明是重录：丢掉这一段及之后的音频和导出物，
        # 否则服务端还会拿着旧录音/旧合并在那儿，前台听到的仍是老声音。
        rerecord = "start_index" in ws.query_params
        try:
            start_index = int(ws.query_params.get("start_index", "0"))
        except (TypeError, ValueError):
            start_index = 0
        start_index = max(0, min(start_index, len(session.get("segments", [])) - 1))
        if rerecord:
            _discard_live_audio(session, start_index)
            session["cursor"] = start_index

        # 预热 ASR：/api/live/start 只为新建会话触发预热，从磁盘恢复的旧会话
        # （例如服务重启后继续演播）会停在 idle，第一个真人段就会报“模型未就绪”。
        if config.asr.enabled and any(
            seg.get("source") == "live" for seg in session.get("segments", [])
        ):
            live_registry.get_asr().start_warmup()

        # Bind driver：同一会话只跑一台驱动；但“重录/重启”这类显式请求会把
        # 旧连接接管过来（旧连接可能还挂在那儿没关，不能因此把用户挡在外面）。
        previous = session.get("_driver_ws")
        if previous is not None and previous is not ws:
            active_states = {"AI_SPEAKING", "RECORDING", "PAUSED", "GENERATING"}
            already_driving = session.get("state") in active_states
            if already_driving and not rerecord:
                await ws.close(code=1008, reason="driver already connected")
                return
            try:
                await previous.close(code=1000, reason="driver superseded")
            except Exception:
                pass
        session["_driver_ws"] = ws
        session["_driver_task"] = None

        async def send_json(frame: dict) -> None:
            try:
                await ws.send_text(json.dumps(frame, ensure_ascii=False))
            except Exception:
                pass

        async def send_bytes(data: bytes) -> None:
            try:
                await ws.send_bytes(data)
            except Exception:
                pass

        # 后台生成：从会话里第一个没做好的 AI 段开始顺序做完，真人录音时也不停；
        # 每生成完一段会推 segment_prefetched，让该行立刻变成“已生成”。
        session["_driver_send"] = send_json
        ensure_live_generation(session)

        async def wait_for_background_audio(index: int) -> tuple[bool, str]:
            """播放路径只等待：后台把这一段做好，或明确报错。

            返回 (是否就绪, 失败原因)；STOPPED 表示等待期间用户停止。
            前台绝不自己合成，保证“后台顺序生成、前台只消费”的边界。
            """
            wav_path = _live_segment_wav(session, index)
            ensure_live_generation(session)
            events = session.setdefault("generation_events", {})
            event = events.setdefault(index, asyncio.Event())
            while True:
                if wav_path.exists():
                    return True, ""
                if session.get("stop_requested"):
                    return False, "STOPPED"
                failure = (session.get("generation_failures") or {}).get(index)
                if failure is not None:
                    return False, failure
                task = session.get("generation_task")
                if task is None or task.done():
                    # 队列意外退出（例如引擎进程崩溃）时重新拉起来继续等。
                    ensure_live_generation(session)
                try:
                    await asyncio.wait_for(event.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                event.clear()

        asr = live_registry.get_asr()

        async def send_asr_progress() -> None:
            """Forward model download/load progress while the WS is open."""
            if not config.asr.enabled:
                await send_json({
                    "type": "asr_unavailable",
                    "reason": "ASR 未启用，真人段使用手动结束",
                })
                return
            last = None
            while True:
                status = _asr_status()
                comparable = (
                    status.get("status"), status.get("progress"),
                    status.get("downloaded_bytes"), status.get("total_bytes"),
                    status.get("message"), status.get("error"),
                )
                if comparable != last:
                    await send_json({"type": "asr_progress", **status})
                    last = comparable
                if status["ready"] or status["status"] == "error":
                    return
                await asyncio.sleep(0.25)

        async def wait_for_asr() -> bool:
            if not config.asr.enabled:
                return False
            # 兜底：旧会话恢复或服务刚重启时模型可能仍是 idle，这里再触发一次
            # （已 ready / 正在加载时 start_warmup 会直接返回）。
            asr.start_warmup()
            while asr.is_warming:
                await asyncio.sleep(0.25)
            return asr.is_ready

        # Record buffers per segment index
        record_buffers: dict[int, bytearray] = {}
        asr_buffer = bytearray()
        # 静音帧暂存：等人重新开口时补回缓冲区，保证句子连贯；不送 ASR。
        asr_pending_silence = bytearray()
        asr_silence_ms = 0
        asr_chunk_bytes = max(32000, int(16000 * 2 * config.asr.chunk_seconds))
        record_state = {
            "transcript": "",
            "generation": 0,
            "auto_done": False,
            "auto_done_index": -1,
            # 最近一次“听见人声”/“ASR 有新字”的时刻与当前对齐率，
            # 用于静音兜底收段。
            "ratio": 0.0,
            "last_voice_at": 0.0,
            "last_asr_at": 0.0,
        }
        # 分块转写彼此独立，模型看不到这一句应该是什么。把「当前这句台词」
        # 作为 prompt 喂给它，实测是效果最好的一招：
        #   「如果要我提炼，脑子里跳出来的就是四个字：祛魅与重构。」
        #   无 prompt → 「…挑出来的…」；台词 prompt → 全对（含「跳出来」「祛魅」）。
        # 注意不要再拼已识别文本或热词列表：两者都会让模型复读或跑偏。
        def asr_prompt_for(index: int) -> str:
            segments = session.get("segments") or []
            if not (0 <= index < len(segments)):
                return ""
            return (segments[index].get("text") or "").strip()
        asr_queue: asyncio.Queue = asyncio.Queue()
        auto_done_event = asyncio.Event()

        # Human interrupt ("抢话"): recorded while the AI keeps playing, then
        # mixed back into its segment on export.  Purely additive - it does not
        # consume a script slot.
        overlay_state = {
            "active": False,
            "index": -1,
            "offset_ms": 0,
            "duck_db": -12.0,
            "pcm": bytearray(),
            "pending_ai_finished": None,
        }

        async def _transcribe_whole_segment(pcm: bytes, index: int) -> str:
            """用整段录音做一次最终转写。

            分块转写会把一句话切碎（「脑子。」+「这里挑出来的」），拼起来就
            丢字。收段后拿完整音频再转一次，配上当前台词作为 prompt，得到
            接近人工校对质量的整句结果。失败或为空时返回空串，调用方保留
            分块拼接的结果。
            """
            if not pcm or not asr.is_ready:
                return ""
            target = asr_prompt_for(index)
            try:
                # transcribe_chunk 本身是协程，直接 await（不要放进
                # run_in_executor：那要求同步函数，会报
                # "coroutines cannot be used with run_in_executor"）。
                result = await asyncio.wait_for(
                    asr.transcribe_chunk(pcm, prompt=target),
                    timeout=min(30.0, float(config.asr.remote_timeout or 30.0)),
                )
            except Exception as exc:  # noqa: BLE001 - 重转失败不应影响本段
                logger.warning("整段重转失败（segment %s）：%s", index, exc)
                return ""
            return (result.text or "").strip()

        async def start_overlay(frame: dict) -> None:
            if overlay_state["active"]:
                return
            cur = session.get("cursor", 0)
            segs = session["segments"]
            if not (0 <= cur < len(segs)) or segs[cur].get("source") != "tts":
                return
            if session.get("state") != "AI_SPEAKING":
                return
            try:
                offset_ms = max(0, int(frame.get("offset_ms") or 0))
            except (TypeError, ValueError):
                offset_ms = 0
            overlay_state.update(
                active=True, index=cur, offset_ms=offset_ms, pcm=bytearray(),
            )
            await send_json({
                "type": "overlay_started", "index": cur, "offset_ms": offset_ms,
            })

        def discard_overlay() -> None:
            overlay_state.update(
                active=False, index=-1, pcm=bytearray(), pending_ai_finished=None,
            )

        async def finish_overlay() -> Optional[dict]:
            if not overlay_state["active"]:
                return None
            index = int(overlay_state["index"])
            offset_ms = int(overlay_state["offset_ms"])
            duck_db = float(overlay_state["duck_db"])
            pcm = bytes(overlay_state["pcm"])
            overlay_state.update(active=False, index=-1, pcm=bytearray())
            entry = None
            segs = session["segments"]
            if pcm and 0 <= index < len(segs):
                entry = await asyncio.get_event_loop().run_in_executor(
                    None, _save_live_overlay,
                    session, segs[index], pcm, offset_ms, duck_db,
                )
            if entry is not None:
                await send_json({
                    "type": "overlay_saved",
                    "index": index,
                    "overlay_id": entry["id"],
                    "offset_ms": entry["offset_ms"],
                    "duration_ms": entry["duration_ms"],
                    "audio_url": f"/api/live/{session_id}/audio/{entry['file']}",
                })
            else:
                await send_json({"type": "overlay_discarded", "index": index})
            pending = overlay_state["pending_ai_finished"]
            overlay_state["pending_ai_finished"] = None
            return pending

        async def adopt_transcript(index: int) -> Optional[str]:
            """用 ASR 识别结果覆盖原稿（现场演绎强行通过）。

            对齐率不达标时用户可能是有意改词/即兴发挥：以实际说出的内容为准，
            把识别结果写回该段文本，并重算边界停顿。识别为空时不改动原文。
            """
            transcript = (record_state.get("transcript") or "").strip()
            all_segs = session["segments"]
            if not transcript or not (0 <= index < len(all_segs)):
                return None
            segment = all_segs[index]
            if (segment.get("text") or "").strip() == transcript:
                return transcript
            segment["text"] = transcript
            pauses = plan_boundary_pauses(
                all_segs, config.performance.pauses, seed=session_id,
            )
            for item, pause_ms in zip(all_segs, pauses):
                item["pause_before_ms"] = int(pause_ms)
            _save_live_meta(session)
            logger.info(
                "Live segment %s adopted ASR transcript (ratio=%.2f)",
                index, float(record_state.get("ratio") or 0.0),
            )
            return transcript

        async def run_driver():
            nonlocal asr_silence_ms
            segs = session["segments"]
            idx = start_index

            async def restart_from(
                target_index: int, from_index: int, discard: bool = True,
            ) -> None:
                nonlocal asr_silence_ms
                for discarded_index in range(target_index, len(segs)):
                    record_buffers.pop(discarded_index, None)
                asr_buffer.clear()
                asr_silence_ms = 0
                record_state["generation"] += 1
                record_state["transcript"] = ""
                record_state["auto_done"] = False
                record_state["auto_done_index"] = -1
                record_state["ratio"] = 0.0
                record_state["last_voice_at"] = 0.0
                record_state["last_asr_at"] = 0.0
                auto_done_event.clear()
                if discard:
                    _discard_live_audio(session, target_index)
                    # 重演把这一段之后的音频都删了：后台队列会重新扫到并接着做。
                    ensure_live_generation(session)
                else:
                    # 只重播（例如演播中重新生成某一条后从该段再放一遍）：保留音频。
                    session["cursor"] = target_index
                await send_json({
                    "type": "restart",
                    "to_index": target_index,
                    "from_index": from_index,
                    "discard": discard,
                })

            try:
                while idx < len(segs):
                    if session.get("stop_requested"):
                        break
                    seg = segs[idx]
                    session["cursor"] = idx
                    text = seg["text"]

                    pause_ms = _segment_pause_ms(seg) if idx > 0 else 0
                    next_pause_ms = (
                        _segment_pause_ms(segs[idx + 1]) if idx + 1 < len(segs) else 0
                    )
                    await send_json({
                        "type": "segment_start",
                        "index": idx,
                        "source": seg["source"],
                        "speaker": seg["speaker"],
                        "text": text,
                        "resolved_voice": seg["resolved_voice"],
                        "pause_before_ms": pause_ms,
                        "pause_after_ms": next_pause_ms,
                    })
                    if pause_ms > 0:
                        # Let the previous line breathe before the next one.
                        await asyncio.sleep(pause_ms / 1000.0)

                    if seg["source"] == "tts":
                        # 播放与生成完全分开：这里只“等”后台队列把这一段做好。
                        # 缺音色时后台不会排它，必须先把问题抛给用户，避免干等。
                        if (seg.get("status") == "missing"
                                or not (seg.get("resolved_voice") or "").strip()):
                            session["state"] = "ERROR"
                            await send_json({
                                "type": "error",
                                "message": (
                                    f"第 {idx + 1} 段缺少可用音色："
                                    f"{seg.get('speaker') or '—'}。请先在音色库补传后重新开始。"
                                ),
                            })
                            await send_json({"type": "state", "state": "ERROR"})
                            return

                        wav_path = _live_segment_wav(session, idx)
                        if not wav_path.exists():
                            # 还没做好：进入“生成中”并等后台，不做前台合成。
                            session["state"] = "GENERATING"
                            await send_json({"type": "state", "state": "GENERATING"})
                            ready, failure = await wait_for_background_audio(idx)
                            if failure == "STOPPED":
                                break
                            if not ready:
                                seg["status"] = "error"
                                session["state"] = "ERROR"
                                await send_json({
                                    "type": "error",
                                    "message": (
                                        f"第 {idx + 1} 段 TTS 生成失败：{failure}。"
                                        "请检查引擎配置/声音后重新开始。"
                                    ),
                                })
                                await send_json({"type": "state", "state": "ERROR"})
                                return

                        seg["audio_filename"] = f"seg_{idx:04d}.wav"
                        if not seg.get("loudness_normalized"):
                            loop = asyncio.get_event_loop()
                            await loop.run_in_executor(
                                None, normalize_wav_loudness, wav_path,
                            )
                            seg["loudness_normalized"] = True
                        seg["status"] = "generated"
                        session["state"] = "AI_SPEAKING"
                        await send_json({"type": "state", "state": "AI_SPEAKING"})

                        # Send audio frame: JSON header then binary WAV
                        target_engine = _resolve_engine(
                            session.get("engine_name"), config, sample_manager,
                        )
                        audio_bytes = wav_path.read_bytes()
                        await send_json({"type": "audio", "index": idx,
                                         "sample_rate": target_engine.sample_rate})
                        await send_bytes(audio_bytes)

                        # Wait for playback completion or a manual restart.
                        ai_result = await _wait_for(ws, lambda f: (
                            f.get("type") == "ai_finished" and f.get("index") == idx
                        ))
                        if ai_result.get("type") == "restart_from":
                            await restart_from(
                                ai_result["index"], idx,
                                bool(ai_result.get("discard", True)),
                            )
                            idx = ai_result["index"]
                            continue
                    else:
                        # LIVE (human) segment: open mic
                        if config.asr.enabled and not await wait_for_asr():
                            status = _asr_status()
                            session["state"] = "ERROR"
                            await send_json({
                                "type": "error",
                                "message": status.get("error") or "ASR 模型未就绪，请检查模型下载配置后重试。",
                            })
                            await send_json({"type": "state", "state": "ERROR"})
                            return
                        session["state"] = "RECORDING"
                        asr_buffer.clear()
                        asr_silence_ms = 0
                        record_state["generation"] += 1
                        record_state["transcript"] = ""
                        record_state["auto_done"] = False
                        record_state["auto_done_index"] = -1
                        record_state["ratio"] = 0.0
                        record_state["last_voice_at"] = 0.0
                        record_state["last_asr_at"] = 0.0
                        auto_done_event.clear()
                        await send_json({"type": "state", "state": "RECORDING"})
                        await send_json({"type": "record_start", "index": idx,
                                         "target_text": text,
                                         "asr_enabled": config.asr.enabled,
                                         "asr_ready": asr.is_ready})
                        # Wait for the user to finish this segment or restart elsewhere.
                        record_result = await _wait_for(ws, lambda f: (
                            f.get("type") == "record_done" and f.get("index") == idx
                        ))
                        if record_result.get("type") == "restart_from":
                            await restart_from(
                                record_result["index"], idx,
                                bool(record_result.get("discard", True)),
                            )
                            idx = record_result["index"]
                            continue
                        record_state["generation"] += 1
                        auto_done_event.clear()
                        # Flush buffered PCM for this segment to a WAV
                        pcm = bytes(record_buffers.pop(idx, bytearray()))
                        if pcm:
                            wav_path = Path(session["dir"]) / f"seg_{idx:04d}.wav"
                            from .live.wav_writer import write_wav
                            # 收段判定依赖“说完之后的静音”，这段静音会跟着 PCM
                            # 一起录进来。裁掉首尾静音，成品才不会在每段末尾
                            # 拖一段空白（段间停顿由混音计划统一插入）。
                            pcm = _trim_pcm_silence(pcm, sample_rate=16000)
                            write_wav(wav_path, pcm, sample_rate=16000, channels=1)
                            loop = asyncio.get_event_loop()
                            await loop.run_in_executor(
                                None, normalize_wav_loudness, wav_path,
                            )
                            seg["audio_filename"] = f"seg_{idx:04d}.wav"
                            seg["loudness_normalized"] = True
                            seg["status"] = "recorded"
                            # 分块转写会把一句话切碎（「脑子。」+「这里挑出来的」）。
                            # 收段后拿整段录音再转一次，用完整句子作为最终识别
                            # 结果；失败或为空时保留分块拼接的结果。
                            full_text = await _transcribe_whole_segment(pcm, idx)
                            if full_text:
                                record_state["transcript"] = full_text
                        else:
                            seg["status"] = "missing"

                        # 现场演绎：对齐率不达标也允许强行通过。
                        #   adopt_asr=True  → 用识别结果改写原稿
                        #   keep_script=True → 保留原稿，只收下录音（默认路径）
                        if record_result.get("adopt_asr"):
                            await adopt_transcript(idx)
                    audio_url = None
                    if seg.get("audio_filename"):
                        wav_path = Path(session["dir"]) / seg["audio_filename"]
                        # 带版本号：同一段重录后 URL 会变，前台无需刷新就能播到新声音。
                        version = wav_path.stat().st_mtime_ns if wav_path.exists() else 0
                        audio_url = (
                            f"/api/live/{session_id}/audio/{seg['audio_filename']}?v={version}"
                        )
                    await send_json({
                        "type": "segment_done",
                        "index": idx,
                        "source": seg["source"],
                        "audio_url": audio_url,
                        "text": seg["text"],
                        "long_pauses": seg.get("long_pauses") or [],
                    })
                    idx += 1

                loop = asyncio.get_event_loop()
                final_filename = await loop.run_in_executor(
                    None, _merge_live_audio, session,
                )
                final_url = (
                    f"/api/live/{session_id}/audio/{final_filename}?download=true"
                    if final_filename else None
                )
                session["state"] = "FINISHED"
                await send_json({"type": "state", "state": "FINISHED"})
                await send_json({"type": "finished", "audio_url": final_url})
            except Exception as exc:
                session["state"] = "ERROR"
                await send_json({"type": "error", "message": str(exc)})

        # 自动收段：ASR 常漏掉句尾语气词或英文词，token 数会一直差一两个，
        # 只按“token 数 ≥ 目标”会导致永远停在 9x%。说完 90% 后静音 0.9s
        # 也算完成，避免演播卡住必须手动点结束；同时要求“结尾已经说到”，
        # 否则长段落中间换气会被当成说完。
        from .live.end_detector import (
            should_auto_complete, tail_completion_ratio, tokenize_text,
        )

        async def auto_complete_if_ready(cur: int) -> bool:
            if record_state["auto_done"]:
                return False
            if not (0 <= cur < len(session["segments"])):
                return False
            if record_state["ratio"] < 0.90:
                return False
            # 上一次“有人声或有新字”的时刻：麦克风电平没到阈值时，ASR 出字
            # 同样说明用户还在说，不能把这段时间算成静音。
            last_voice_at = max(
                record_state["last_voice_at"], record_state["last_asr_at"],
            )
            if not last_voice_at:
                return False
            silence_ms = int((time.monotonic() - last_voice_at) * 1000)
            target_text = session["segments"][cur]["text"]
            target_tokens = tokenize_text(target_text)
            asr_tokens = tokenize_text(record_state["transcript"])
            if not should_auto_complete(
                float(record_state["ratio"]), len(asr_tokens), len(target_tokens),
                silence_ms,
                tail_completion_ratio(record_state["transcript"], target_text),
            ):
                # 诊断：收段被卡住时把四个判据一起打出来，便于定位是
                # 对齐率不够、结尾没说到，还是静音还没攒够。每段每 2 秒最多一次。
                now = time.monotonic()
                if now - record_state.get("last_block_log", 0.0) >= 2.0:
                    record_state["last_block_log"] = now
                    logger.info(
                        "auto_complete blocked seg=%s ratio=%.2f tokens=%d/%d "
                        "tail=%.2f silence=%dms transcript=%r",
                        cur, float(record_state["ratio"]), len(asr_tokens),
                        len(target_tokens),
                        tail_completion_ratio(record_state["transcript"], target_text),
                        silence_ms, (record_state["transcript"] or "")[-40:],
                    )
                return False
            record_state["auto_done"] = True
            record_state["auto_done_index"] = cur
            await send_json({
                "type": "record_auto_done",
                "index": cur,
                "ratio": record_state["ratio"],
            })
            auto_done_event.set()
            return True

        # Helper to await a matching JSON frame from the client, while
        # routing binary mic frames into record_buffers.
        async def _wait_for(websocket, predicate):
            nonlocal asr_silence_ms
            while True:
                if (
                    auto_done_event.is_set()
                    and record_state["auto_done_index"] != session.get("cursor", 0)
                ):
                    auto_done_event.clear()
                receive_task = asyncio.create_task(websocket.receive())
                auto_task = asyncio.create_task(auto_done_event.wait())
                timeout_task = asyncio.create_task(asyncio.sleep(0.5))
                done, _ = await asyncio.wait(
                    {receive_task, auto_task, timeout_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if auto_task in done and auto_done_event.is_set():
                    receive_task.cancel()
                    timeout_task.cancel()
                    await asyncio.gather(receive_task, timeout_task, return_exceptions=True)
                    return {
                        "type": "record_done",
                        "index": session.get("cursor", 0),
                        "auto": True,
                    }
                if timeout_task in done:
                    # No frame for 500 ms; the speaker likely paused or finished.
                    # Flush any trailing ASR audio so the final words can be
                    # transcribed and auto-completion can fire.
                    receive_task.cancel()
                    auto_task.cancel()
                    await asyncio.gather(receive_task, auto_task, return_exceptions=True)
                    cur = session.get("cursor", 0)
                    if config.asr.enabled and asr.is_ready and asr_buffer:
                        remainder = bytes(asr_buffer)
                        asr_buffer.clear()
                        # 不补零：零填充会让 ASR 把静音当成语音开头，反而更慢。
                        await asr_queue.put((
                            cur, record_state["generation"], remainder,
                            len(record_buffers.get(cur, b"")) // 32,
                        ))
                        asr_silence_ms = 0
                    # 麦克风帧停了（用户说完松手/不再推流）时，ASR 也不会再有
                    # 新结果，这里同样要能靠静音兜底收段，否则会卡在 9x%。
                    if await auto_complete_if_ready(cur):
                        return {"type": "record_done", "index": cur, "auto": True}
                    continue
                timeout_task.cancel()
                auto_task.cancel()
                await asyncio.gather(auto_task, timeout_task, return_exceptions=True)
                msg = receive_task.result()
                if msg["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect()
                if "bytes" in msg and msg["bytes"] is not None:
                    if overlay_state["active"]:
                        # Interrupt audio goes to its own overlay track and is
                        # never fed to ASR/alignment.
                        overlay_state["pcm"].extend(msg["bytes"])
                        continue
                    # Mic PCM frame: buffer under current live cursor
                    cur = session.get("cursor", 0)
                    record_buffers.setdefault(cur, bytearray()).extend(msg["bytes"])
                    if config.asr.enabled and asr.is_ready:
                        samples = np.frombuffer(msg["bytes"], dtype=np.int16)
                        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
                        has_voice = rms >= _ASR_VOICE_RMS
                        if has_voice:
                            record_state["last_voice_at"] = time.monotonic()

                        # 静音帧不进 ASR：模型会把底噪幻听成台词，还会被 prompt
                        # 里的角色名带偏，凭空吐出「宽粉、Aaron」。
                        # 静音期间先把音频暂存，等真的有人声再一起补进缓冲区，
                        # 这样句子前后不会断；暂存最多保留 1 秒。
                        if not has_voice:
                            asr_pending_silence.extend(msg["bytes"])
                            if len(asr_pending_silence) > 32000:
                                del asr_pending_silence[:-32000]
                            asr_silence_ms += len(msg["bytes"]) // 32

                        if has_voice:
                            if asr_silence_ms:
                                # 静音结束、重新开口：把刚过去的静音接上，
                                # 保证这一块的句子连贯。
                                asr_buffer.extend(asr_pending_silence)
                                asr_pending_silence.clear()
                                asr_silence_ms = 0
                            asr_buffer.extend(msg["bytes"])

                        # 分块不能太小：1.5 秒一块会把句子切碎，模型按碎片转写会
                        # 丢字（「脑子里跳出来的」→「脑子。」+「这里挑出来的」）。
                        # 4 秒块 + 当前台词 prompt 的识别质量明显更好。
                        while len(asr_buffer) >= asr_chunk_bytes:
                            chunk = bytes(asr_buffer[:asr_chunk_bytes])
                            del asr_buffer[:asr_chunk_bytes]
                            await asr_queue.put((
                                cur, record_state["generation"], chunk,
                                len(record_buffers.get(cur, b"")) // 32,
                            ))

                        # 说完后的静音达到阈值：把剩余音频立刻送识别，
                        # 不用等下一个 4 秒块边界。
                        if not has_voice and asr_silence_ms >= 400 and asr_buffer:
                            remainder = bytes(asr_buffer)
                            asr_buffer.clear()
                            asr_pending_silence.clear()
                            await asr_queue.put((
                                cur, record_state["generation"], remainder,
                                len(record_buffers.get(cur, b"")) // 32,
                            ))
                            asr_silence_ms = 0

                        if await auto_complete_if_ready(cur):
                            return {"type": "record_done", "index": cur, "auto": True}
                    if (
                        record_state["auto_done"]
                        and record_state["auto_done_index"] == cur
                    ):
                        return {"type": "record_done", "index": cur, "auto": True}
                    continue
                if "text" in msg and msg["text"] is not None:
                    try:
                        frame = json.loads(msg["text"])
                    except json.JSONDecodeError:
                        continue
                    if frame.get("type") == "overlay_start":
                        await start_overlay(frame)
                        continue
                    if frame.get("type") == "overlay_end":
                        pending = await finish_overlay()
                        if pending is not None:
                            return pending
                        continue
                    if frame.get("type") == "pause":
                        discard_overlay()
                        previous_state = session["state"]
                        if previous_state != "PAUSED":
                            session["state"] = "PAUSED"
                            await send_json({"type": "state", "state": "PAUSED"})
                            while True:
                                paused_msg = await websocket.receive()
                                if paused_msg["type"] == "websocket.disconnect":
                                    raise WebSocketDisconnect()
                                if not paused_msg.get("text"):
                                    continue
                                try:
                                    paused_frame = json.loads(paused_msg["text"])
                                except json.JSONDecodeError:
                                    continue
                                if paused_frame.get("type") == "resume":
                                    break
                                if paused_frame.get("type") == "restart_from":
                                    target_index = paused_frame.get("index")
                                    if isinstance(target_index, int) and 0 <= target_index < len(session["segments"]):
                                        discard_overlay()
                                        return {
                                            "type": "restart_from",
                                            "index": target_index,
                                            "discard": bool(paused_frame.get("discard", True)),
                                        }
                            session["state"] = previous_state
                            await send_json({"type": "state", "state": previous_state})
                        continue
                    if frame.get("type") == "resume":
                        continue
                    if frame.get("type") == "restart_from":
                        target_index = frame.get("index")
                        if isinstance(target_index, int) and 0 <= target_index < len(session["segments"]):
                            discard_overlay()
                            return {
                                "type": "restart_from",
                                "index": target_index,
                                "discard": bool(frame.get("discard", True)),
                            }
                        continue
                    # Optional: surface ASR partials to client
                    if frame.get("type") == "asr_partial":
                        await send_json({"type": "asr_partial", "text": frame.get("text", "")})
                        continue
                    if predicate(frame):
                        if overlay_state["active"] and frame.get("type") == "ai_finished":
                            # AI finished while the human is still talking:
                            # hold the advance until overlay_end arrives.
                            overlay_state["pending_ai_finished"] = frame
                            continue
                        if (
                            frame.get("type") == "record_done"
                            and config.asr.enabled
                            and asr.is_ready
                            and asr_buffer
                        ):
                            remainder = bytes(asr_buffer)
                            asr_buffer.clear()
                            # 不补零：零填充会让 ASR 把静音当成语音开头。
                            await asr_queue.put((
                                session.get("cursor", 0),
                                record_state["generation"],
                                remainder,
                                len(record_buffers.get(session.get("cursor", 0), b"")) // 32,
                            ))
                        if frame.get("type") == "record_done" and config.asr.enabled:
                            await asr_queue.join()
                        return frame

        async def asr_worker() -> None:
            """Transcribe queued chunks without blocking WebSocket receive."""
            from .live.end_detector import (
                compute_alignment_ratio, is_filler_text, tokenize_text,
                should_auto_complete,
            )
            while True:
                cur, generation, chunk, audio_ms = await asr_queue.get()
                try:
                    if generation != record_state["generation"]:
                        continue
                    # 纯静音块直接跳过：远程 ASR 容易把静音幻听成“嗯嗯嗯”，
                    # 既污染提词也会拖慢对齐。chunk 末尾用来凑满长度的零填充
                    # 会拉低 RMS，所以只统计到最后一个有效采样点。
                    samples = np.frombuffer(chunk, dtype=np.int16)
                    loud = np.flatnonzero(np.abs(samples.astype(np.int32)) > 40)
                    if loud.size == 0:
                        continue
                    active = samples[: int(loud[-1]) + 1].astype(np.float64)
                    if float(np.sqrt(np.mean(active ** 2))) < 150:
                        continue
                    # 分块转写彼此独立，模型看不到这一句应该是什么。把当前台词
                    # 作为 prompt 喂给它，比「已识别文本」或「热词列表」都准：
                    # 后两者会让模型复读或跑偏（实测出现整段重复与跳字）。
                    asr_prompt = asr_prompt_for(cur)
                    result = await asr.transcribe_chunk(chunk, prompt=asr_prompt)
                    if generation != record_state["generation"] or not result.text:
                        continue
                    chunk_text = result.text.strip()
                    # 低音量噪声仍可能让 ASR 输出纯语气词，这类片段直接丢弃。
                    if is_filler_text(chunk_text):
                        continue
                    if record_state["transcript"]:
                        record_state["transcript"] += " " + chunk_text
                    else:
                        record_state["transcript"] = chunk_text
                    # ASR 出字说明用户仍在说话，静音兜底要从这一刻重新计时。
                    record_state["last_asr_at"] = time.monotonic()
                    await send_json({
                        "type": "asr_partial",
                        "text": record_state["transcript"],
                        "audio_ms": audio_ms,
                    })
                    ratio = compute_alignment_ratio(
                        record_state["transcript"], session["segments"][cur]["text"],
                    )
                    record_state["ratio"] = ratio
                    await send_json({
                        "type": "alignment",
                        "ratio": ratio,
                    })
                    # Fast path: 全部 token 都说到且对齐 ≥85% 时立刻收段；
                    # 漏掉句尾语气词/英文词的情况交给静音兜底（见
                    # _wait_for 里的 auto_complete_if_ready）。
                    # 长段落还要确认“结尾已经说到”，否则中途停顿会被误判成说完。
                    target_text = session["segments"][cur]["text"]
                    target_tokens = tokenize_text(target_text)
                    asr_tokens = tokenize_text(record_state["transcript"])
                    if (not record_state["auto_done"]
                            and should_auto_complete(
                                ratio, len(asr_tokens), len(target_tokens), 0,
                                tail_completion_ratio(record_state["transcript"], target_text),
                            )):
                        record_state["auto_done"] = True
                        record_state["auto_done_index"] = cur
                        await send_json({
                            "type": "record_auto_done",
                            "index": cur,
                            "ratio": ratio,
                        })
                        auto_done_event.set()
                finally:
                    asr_queue.task_done()

        # Download/load progress, ASR, and the segment driver run concurrently.
        asr_progress_task = asyncio.create_task(send_asr_progress())
        asr_worker_task = asyncio.create_task(asr_worker()) if config.asr.enabled else None
        driver_task = asyncio.create_task(run_driver())

        # Keep the WS open; receive loop is handled inside run_driver via _wait_for.
        # We still need to pump receive() to detect disconnects when the driver
        # is NOT waiting (e.g. during TTS generation). We do a lightweight wait.
        try:
            await driver_task
        except WebSocketDisconnect:
            # 被新连接接管时不能把“已停止”写回去，否则新驱动一启动就被打断。
            if session.get("_driver_ws") is ws:
                session["stop_requested"] = True
        finally:
            asr_progress_task.cancel()
            if asr_worker_task is not None:
                asr_worker_task.cancel()
            # 只有当前驱动才有权清理；旧连接的收尾不能动新驱动的绑定。
            if session.get("_driver_ws") is ws:
                session["_driver_ws"] = None
                session["_driver_send"] = None

    @app.get("/api/live/{session_id}/audio/{filename}")
    def get_live_studio_audio(
        session_id: str, filename: str, download: bool = False,
    ) -> FileResponse:
        session_dir = (outputs_dir / "live_studio" / session_id).resolve()
        target = (session_dir / filename).resolve()
        try:
            target.relative_to(session_dir)
        except ValueError:
            raise HTTPException(status_code=404, detail="Audio not found")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Audio not found")
        suffix = target.suffix.lower()
        if suffix == ".wav":
            _ensure_live_preview_normalized(
                session_id, filename, target, live_studio_sessions, outputs_dir,
            )
        if filename == "final.wav":
            download_name = f"live-studio-{session_id}.wav"
        elif filename == "final.m4a":
            download_name = f"live-studio-{session_id}.m4a"
        else:
            download_name = filename
        media_type = {
            ".m4a": "audio/mp4",
            ".cue": "text/plain; charset=utf-8",
            ".json": "application/json",
        }.get(suffix, "audio/wav")
        return FileResponse(
            target,
            media_type=media_type,
            filename=download_name if download else None,
            # 重录会覆盖同名文件：必须让浏览器每次回来问一遍，不能直接吃缓存。
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )

    @app.post("/api/live/{session_id}/stop")
    def stop_live_studio(session_id: str) -> dict:
        session = live_studio_sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        session["stop_requested"] = True
        session["state"] = "FINISHED"
        return {"session_id": session_id, "state": "FINISHED"}

    @app.get("/api/live/sessions")
    def list_live_sessions() -> list:
        """List all live studio sessions from disk."""
        import json as _json
        base = outputs_dir / "live_studio"
        if not base.exists():
            return []
        sessions = []
        for d in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            meta_path = d / "meta.json"
            if meta_path.exists():
                try:
                    meta = _json.loads(meta_path.read_text(encoding="utf-8"))
                    has_final = (d / "final.wav").exists()
                    sessions.append({
                        "session_id": meta.get("session_id", d.name),
                        "title": meta.get("title") or meta.get("first_text", "") or d.name,
                        "created_at": meta.get("created_at", ""),
                        "segment_count": meta.get("segment_count", 0),
                        "first_text": meta.get("first_text", ""),
                        "has_final": has_final,
                    })
                except Exception:
                    pass
        return sessions

    @app.get("/api/live/{session_id}")
    def get_live_session(session_id: str) -> dict:
        """Load a live studio session from disk (or memory) with current audio URLs."""
        import json as _json
        session_dir = (outputs_dir / "live_studio" / session_id).resolve()
        try:
            session_dir.relative_to((outputs_dir / "live_studio").resolve())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid session path")
        if not session_dir.exists():
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        meta_path = session_dir / "meta.json"
        if not meta_path.exists():
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        try:
            meta = _json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"无法读取会话元数据: {exc}") from exc

        segs = meta.get("segments", [])
        chapters = meta.get("chapters", [])
        # 新建时的人工音色绑定随会话持久化，重载后继续优先于角色库默认音色。
        voice_bindings: dict[str, str] = {}
        raw_bindings = meta.get("voice_bindings")
        if isinstance(raw_bindings, dict):
            for key, value in raw_bindings.items():
                name = str(key or "").strip()
                voice_name = str(value or "").strip()
                if name and voice_name:
                    voice_bindings[name.lower()] = voice_name
        # Keep in-memory session in sync so PATCH/WS can operate after a refresh
        session = live_studio_sessions.get(session_id)
        if session is None:
            has_final = (session_dir / "final.wav").exists()
            session = {
                "session_id": session_id,
                "title": meta.get("title", meta.get("first_text", "")),
                "segments": segs,
                "chapters": chapters,
                "cursor": 0,
                "state": "FINISHED" if has_final else "IDLE",
                "dir": str(session_dir),
                "stop_requested": False,
                "prefetch_locks": {},
                "voice_bindings": voice_bindings,
            }
            live_studio_sessions[session_id] = session
        else:
            session["voice_bindings"] = voice_bindings
            # 以磁盘 meta 为准，但必须**原地合并**：WS 驱动在 run_driver 里持有的是
            # 同一个列表对象。直接换成新列表会让驱动继续读旧文本/旧状态，而 PATCH
            # 和后台生成改的是新列表，两边各写各的（曾导致改了词却不生效、
            # audio_filename 写丢、同一段被重复朗读）。
            existing = session.get("segments") or []
            by_index = {int(seg.get("index", 0)): seg for seg in existing}
            merged: list[dict] = []
            for disk_seg in segs:
                index = int(disk_seg.get("index", 0))
                live_seg = by_index.get(index)
                if live_seg is None:
                    merged.append(disk_seg)
                    continue
                live_seg.update(disk_seg)
                # 磁盘上是“待播”但文件其实已经生成好的情况（旧版本留下的），
                # 以文件为准把段状态补回来。
                filename = live_seg.get("audio_filename") or f"seg_{index:04d}.wav"
                if (session_dir / filename).exists():
                    live_seg["audio_filename"] = filename
                    if live_seg.get("status") in (None, "", "pending"):
                        live_seg["status"] = (
                            "recorded" if live_seg.get("source") == "live" else "generated"
                        )
                merged.append(live_seg)
            existing[:] = merged
            session["segments"] = existing
            session["chapters"] = chapters

        # 已导出过的旧会话不加停顿，避免时间戳与 final.wav 不一致。
        if not (session_dir / "final.wav").exists():
            _ensure_segment_pauses(session["segments"], config.performance.pauses, session_id)

        # 依赖当前音色库重新解析 TTS 角色的音色：用户补传音色后刷新会话即可开始演播。
        sample_manager.refresh()
        missing: list[str] = []
        missing_lower: set[str] = set()
        for seg in segs:
            if seg.get("source", "tts") != "tts":
                continue
            speaker = (seg.get("speaker") or "").strip()
            # 角色的语速可能在会话创建后被改过，每次装载都按当前角色设置刷新。
            seg["speed"] = _live_speed(speaker or config.voices.default_voice)
            if not speaker:
                seg["resolved_voice"] = config.voices.default_voice
                continue
            bound = voice_bindings.get(speaker.lower())
            sample = (
                sample_manager.resolve(bound) if bound else _live_sample(speaker)
            )
            if sample is not None:
                seg["resolved_voice"] = sample.speaker
                # 角色/音色是后补的：把之前标记的 missing 恢复成待生成。
                if seg.get("status") == "missing":
                    seg["status"] = "pending"
                continue
            seg["resolved_voice"] = ""
            if seg.get("status") != "missing":
                seg["status"] = "missing"
            if speaker.lower() not in missing_lower:
                missing_lower.add(speaker.lower())
                missing.append(speaker)

        starts, total_duration = _live_segment_timeline(session_dir, segs)
        response_segments = []
        for seg in segs:
            idx = seg.get("index", 0)
            filename = seg.get("audio_filename") or f"seg_{idx:04d}.wav"
            path = session_dir / filename
            has_audio = path.exists()
            source = seg.get("source", "tts")
            status = seg.get("status", "pending")
            if has_audio:
                status = "recorded" if source == "live" else "generated"
            elif source == "tts" and (seg.get("speaker") or "").strip().lower() in missing_lower:
                status = "missing"
            audio_url = (
                f"/api/live/{session_id}/audio/{filename}?v={path.stat().st_mtime_ns}"
                if has_audio else None
            )
            response_segments.append({
                "index": idx,
                "text": seg.get("text", ""),
                "speaker": seg.get("speaker", ""),
                "resolved_voice": seg.get("resolved_voice", ""),
                "source": source,
                "status": status,
                "audio_filename": filename if has_audio else None,
                "audio_url": audio_url,
                "start_seconds": round(starts.get(idx, 0.0), 3),
                "overlays": seg.get("overlays") or [],
            })

        has_final = (session_dir / "final.wav").exists()
        chapters = session.get("chapters") or meta.get("chapters") or []
        return {
            "session_id": session_id,
            "title": session.get("title") or meta.get("title") or meta.get("first_text", ""),
            "created_at": meta.get("created_at", ""),
            "state": session.get("state", "IDLE"),
            "segments": response_segments,
            "chapters": _live_chapter_timings(session_dir, segs, chapters),
            "total_seconds": round(total_duration, 3),
            "missing_voices": missing,
            "voice_bindings": voice_bindings,
            "has_final": has_final,
            "final_audio_url": f"/api/live/{session_id}/audio/final.wav?download=true" if has_final else None,
            "m4a_audio_url": (
                f"/api/live/{session_id}/audio/final.m4a?download=true"
                if (session_dir / "final.m4a").exists() else None
            ),
            "chapters_json_url": (
                f"/api/live/{session_id}/audio/chapters.json?download=true"
                if (session_dir / "chapters.json").exists() else None
            ),
            "chapters_cue_url": (
                f"/api/live/{session_id}/audio/chapters.cue?download=true"
                if (session_dir / "chapters.cue").exists() else None
            ),
        }

    @app.post("/api/live/{session_id}/export")
    def export_live_session(session_id: str) -> dict:
        """Rebuild merged WAV, plus chapter-marked M4A / CUE / JSON sidecars."""
        session = live_studio_sessions.get(session_id)
        if session is None:
            get_live_session(session_id)
            session = live_studio_sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")

        filename = _merge_live_audio(session)
        if filename is None:
            raise HTTPException(status_code=409, detail="NO_AUDIO_SEGMENTS")

        session_dir = Path(session["dir"])
        final_path = session_dir / filename
        total = _wav_duration_seconds(final_path)
        chapters = session.get("chapters") or []
        timings = _live_chapter_timings(session_dir, session["segments"], chapters)
        chapters_file, cue_file = _write_chapter_sidecars(session, timings, total)
        m4a_file = _write_chapters_m4a(session, timings, total) if timings else None

        return {
            "session_id": session_id,
            "filename": filename,
            "audio_url": f"/api/live/{session_id}/audio/{filename}?download=true",
            "duration_seconds": round(total, 3),
            "chapters": timings,
            "m4a_filename": m4a_file,
            "m4a_audio_url": (
                f"/api/live/{session_id}/audio/{m4a_file}?download=true" if m4a_file else None
            ),
            "chapters_filename": chapters_file,
            "chapters_url": f"/api/live/{session_id}/audio/{chapters_file}?download=true",
            "cue_filename": cue_file,
            "cue_url": f"/api/live/{session_id}/audio/{cue_file}?download=true",
        }

    @app.post("/api/live/{session_id}/prefetch")
    async def prefetch_live_tts(session_id: str, request: Request) -> dict:
        """Prefetch TTS audio for all AI segments in the background."""
        session = live_studio_sessions.get(session_id)
        session_dir = (outputs_dir / "live_studio" / session_id).resolve()
        if session is None:
            try:
                session_dir.relative_to((outputs_dir / "live_studio").resolve())
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid session path")
            meta_path = session_dir / "meta.json"
            if not meta_path.exists():
                raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
            import json as _json
            meta = _json.loads(meta_path.read_text(encoding="utf-8"))
            has_final = (session_dir / "final.wav").exists()
            session = {
                "session_id": session_id,
                "title": meta.get("title", meta.get("first_text", "")),
                "segments": meta.get("segments", []),
                "chapters": meta.get("chapters", []),
                "cursor": 0,
                "state": "FINISHED" if has_final else "IDLE",
                "dir": str(session_dir),
                "stop_requested": False,
                "prefetch_locks": {},
            }
            live_studio_sessions[session_id] = session
            _ensure_segment_pauses(
                session["segments"], config.performance.pauses, session_id,
            )

        body = await request.json()
        engine_name = body.get("engine")
        # 后台队列每会话只有一个：把还没做好的 AI 段按顺序全部做完。
        ensure_live_generation(session, engine_name=engine_name)
        return {"session_id": session_id, "prefetch": "started"}

    @app.delete("/api/live/{session_id}")
    def delete_live_session(session_id: str) -> dict:
        import shutil
        session_dir = (outputs_dir / "live_studio" / session_id).resolve()
        try:
            session_dir.relative_to((outputs_dir / "live_studio").resolve())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid session path")
        if not session_dir.exists():
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        removed = live_studio_sessions.pop(session_id, None)
        if removed is not None:
            task = removed.get("generation_task")
            if task is not None and not task.done():
                # 同步端点跑在线程池里：取消要回到任务所在的事件循环。
                task.get_loop().call_soon_threadsafe(task.cancel)
        shutil.rmtree(session_dir, ignore_errors=True)
        return {"session_id": session_id, "deleted": True}

    @app.patch("/api/live/{session_id}/segment/{index}")
    async def update_live_segment(session_id: str, index: int, request: Request) -> dict:
        """Update the text of a segment before or during a live session."""
        session = live_studio_sessions.get(session_id)
        session_dir = (outputs_dir / "live_studio" / session_id).resolve()
        if session is None:
            # Load from disk so edits can happen after a page refresh
            try:
                session_dir.relative_to((outputs_dir / "live_studio").resolve())
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid session path")
            meta_path = session_dir / "meta.json"
            if not meta_path.exists():
                raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
            import json as _json
            meta = _json.loads(meta_path.read_text(encoding="utf-8"))
            has_final = (session_dir / "final.wav").exists()
            session = {
                "session_id": session_id,
                "title": meta.get("title", meta.get("first_text", "")),
                "segments": meta.get("segments", []),
                "chapters": meta.get("chapters", []),
                "cursor": 0,
                "state": "FINISHED" if has_final else "IDLE",
                "dir": str(session_dir),
                "stop_requested": False,
                "prefetch_locks": {},
            }
            live_studio_sessions[session_id] = session
            _ensure_segment_pauses(
                session["segments"], config.performance.pauses, session_id,
            )

        segs = session["segments"]
        position = next(
            (pos for pos, item in enumerate(segs) if int(item.get("index", -1)) == index),
            None,
        )
        if position is None or index < 0 or index >= len(segs):
            raise HTTPException(status_code=404, detail="SEGMENT_NOT_FOUND")
        target = segs[position]
        body = await request.json()
        new_text = (body.get("text") or "").strip()
        if new_text:
            old_text = (target.get("text") or "").strip()
            expected = body.get("from")
            # 乐观并发：客户端带上“它以为的当前文本”。对不上说明这一段在别处被改过，
            # 直接拒绝，避免把一段的文字写到另一段上（整句重复的事故来源）。
            if isinstance(expected, str) and expected.strip() != old_text:
                raise HTTPException(
                    status_code=409,
                    detail="TEXT_CHANGED: 这一段刚刚被改过，请刷新后再修改",
                )
            # 兜底：长文本改成与相邻段完全相同，几乎一定是错位写回，直接拒绝。
            if len(new_text) > 20 and old_text != new_text:
                for offset in (-1, 1):
                    neighbour = position + offset
                    if not (0 <= neighbour < len(segs)):
                        continue
                    if (segs[neighbour].get("text") or "").strip() == new_text:
                        raise HTTPException(
                            status_code=409,
                            detail="DUPLICATE_OF_NEIGHBOR: 与相邻段文本完全相同，已拒绝写入",
                        )
            # If an AI segment's text changed, invalidate any prefetched audio
            # so the driver regenerates it with the new text.
            if old_text != new_text and target.get("source") == "tts":
                old_filename = target.get("audio_filename")
                if old_filename:
                    old_path = Path(session["dir"]) / old_filename
                    old_path.unlink(missing_ok=True)
                target["audio_filename"] = None
                target.pop("loudness_normalized", None)
                target["status"] = "pending"
                # 改词后旧失败不再算数，否则下次演播会拿着旧错误直接中止。
                (session.get("generation_failures") or {}).pop(index, None)
            target["text"] = new_text
            # Text length/punctuation changed the beat that follows, so
            # re-plan every boundary pause for this session.
            pauses = plan_boundary_pauses(segs, config.performance.pauses, seed=session_id)
            for segment, pause_ms in zip(segs, pauses):
                segment["pause_before_ms"] = int(pause_ms)
            # Persist so the edit survives a refresh
            meta_path = Path(session["dir"]) / "meta.json"
            if meta_path.exists():
                try:
                    import json as _json
                    meta = _json.loads(meta_path.read_text(encoding="utf-8"))
                    meta["segments"] = segs
                    meta_path.write_text(_json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                except Exception:
                    pass
        return {"session_id": session_id, "index": index, "text": target["text"]}

    @app.post("/api/live/{session_id}/segment/{index}/generate")
    async def generate_live_segment(session_id: str, index: int, request: Request) -> dict:
        """Regenerate exactly one AI segment, without touching the rest of the script.

        演播厅里改完某一句后，音频会作废成「待播」；此时用户只想补这一条，
        而不是整场重新生成。与后台生成队列共用同一把分段锁，避免抢同一段。
        """
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}

        # 复用详情接口的装载逻辑：会把磁盘会话读进内存、补齐停顿、重解析音色。
        get_live_session(session_id)
        session = live_studio_sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        segs = session["segments"]
        if index < 0 or index >= len(segs):
            raise HTTPException(status_code=404, detail="SEGMENT_NOT_FOUND")

        seg = segs[index]
        if seg.get("source", "tts") != "tts":
            raise HTTPException(status_code=400, detail="LIVE_SEGMENT_NOT_GENERATABLE")
        text = (seg.get("text") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="EMPTY_SEGMENT")
        voice = (seg.get("resolved_voice") or "").strip()
        if not voice:
            missing = (seg.get("speaker") or "").strip()
            raise HTTPException(
                status_code=400,
                detail=f"MISSING_VOICE: {missing}" if missing else "MISSING_VOICE",
            )

        target_engine = _resolve_engine(body.get("engine"), config, sample_manager)
        lock = session.setdefault("prefetch_locks", {}).setdefault(index, asyncio.Lock())
        async with lock:
            wav_path = _live_segment_wav(session, index)
            partial_path = wav_path.with_name(f".seg_{index:04d}.partial.wav")
            try:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: generate_single_with_pauses(
                        target_engine,
                        text=text,
                        voice=voice,
                        output_format="wav",
                        pause_settings=config.performance.pauses,
                        speed=float(seg.get("speed") or 1.0),
                    ),
                )
                partial_path.write_bytes(result.audio_bytes)
                await loop.run_in_executor(None, normalize_wav_loudness, partial_path)
                seg["long_pauses"] = await loop.run_in_executor(
                    None, detect_long_silences_file, partial_path,
                )
                partial_path.replace(wav_path)
            except Exception as exc:
                partial_path.unlink(missing_ok=True)
                logger.warning("Live segment %s generate failed: %s", index, exc)
                raise HTTPException(
                    status_code=500, detail=f"GENERATE_FAILED: {exc}",
                ) from exc

            seg["audio_filename"] = wav_path.name
            seg["loudness_normalized"] = True
            seg["status"] = "generated"
            (session.get("generation_failures") or {}).pop(index, None)

        meta_path = Path(session["dir"]) / "meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["segments"] = segs
                meta_path.write_text(
                    json.dumps(meta, ensure_ascii=False), encoding="utf-8",
                )
            except Exception:
                logger.debug("无法写回会话元数据：%s", session_id, exc_info=True)

        starts, total = _live_segment_timeline(Path(session["dir"]), segs)
        # 带 mtime 版本号，避免浏览器继续播放同名旧文件。
        version = wav_path.stat().st_mtime_ns if wav_path.exists() else 0
        return {
            "session_id": session_id,
            "index": index,
            "status": "generated",
            "audio_filename": wav_path.name,
            "audio_url": f"/api/live/{session_id}/audio/{wav_path.name}?v={version}",
            "duration_seconds": round(_wav_duration_seconds(wav_path), 3),
            "start_seconds": round(starts.get(index, 0.0), 3),
            "total_seconds": round(total, 3),
            "long_pauses": seg.get("long_pauses") or [],
        }

    @app.post("/api/live/{session_id}/segment/{index}/manual-record")
    async def save_manual_recording(session_id: str, index: int, request: Request) -> dict:
        """保存一段手工录音（手动模式）。

        自动收段依赖 ASR 对齐，遇到识别不准时反而会卡住或提前结束。这里给
        用户一条完全绕开 ASR 的路：点一下开始录，再点一下停止并保存，全程
        不转写、不判定，原稿保持不变。

        请求体：``base64``（完整录音）与可选 ``mime``。音频统一转成 16 kHz
        单声道 16-bit PCM，与自动录音写出的 seg_*.wav 保持一致。
        """
        session = live_studio_sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        segs = session["segments"]
        if index < 0 or index >= len(segs):
            raise HTTPException(status_code=404, detail="SEGMENT_NOT_FOUND")

        body = await request.json()
        payload = str(body.get("base64") or "")
        if not payload:
            raise HTTPException(status_code=400, detail="AUDIO_REQUIRED")
        try:
            raw = base64.b64decode(payload, validate=False)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="AUDIO_INVALID") from exc
        if not raw:
            raise HTTPException(status_code=400, detail="AUDIO_EMPTY")
        if len(raw) > 60 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="AUDIO_TOO_LARGE")

        wav_path = _live_segment_wav(session, index)
        tmp_path = wav_path.with_name(f".manual_{index:04d}.src")
        tmp_path.write_bytes(raw)
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, _transcode_to_segment_wav, tmp_path, wav_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        await loop.run_in_executor(None, normalize_wav_loudness, wav_path)

        seg = segs[index]
        seg["audio_filename"] = wav_path.name
        seg["loudness_normalized"] = True
        seg["status"] = "recorded"
        # 手动模式只收下录音，不改稿：内容以用户实际说的为准，但文本保持原样。
        seg["source"] = "live"
        seg.pop("long_pauses", None)
        _save_live_meta(session)
        session["cursor"] = max(int(session.get("cursor") or 0), index)

        version = wav_path.stat().st_mtime_ns if wav_path.exists() else 0
        result = get_live_session(session_id)
        return {
            "session_id": session_id,
            "index": index,
            "audio_url": f"/api/live/{session_id}/audio/{wav_path.name}?v={version}",
            "text": seg.get("text") or "",
            "session": result,
        }

    @app.post("/api/live/{session_id}/segment/{index}/compress-pauses")
    async def compress_live_segment_pauses(session_id: str, index: int) -> dict:
        """压缩一句里过长的句内停顿（人工确认后才调用）。"""
        get_live_session(session_id)
        session = live_studio_sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        segs = session["segments"]
        if index < 0 or index >= len(segs):
            raise HTTPException(status_code=404, detail="SEGMENT_NOT_FOUND")
        seg = segs[index]
        if seg.get("source", "tts") != "tts":
            raise HTTPException(status_code=400, detail="LIVE_SEGMENT_NOT_GENERATABLE")
        wav_path = _live_segment_wav(session, index)
        if not wav_path.exists():
            raise HTTPException(status_code=409, detail="SEGMENT_NOT_GENERATED")

        lock = session.setdefault("prefetch_locks", {}).setdefault(index, asyncio.Lock())
        async with lock:
            loop = asyncio.get_event_loop()
            regions = await loop.run_in_executor(
                None, compress_long_silences_file, wav_path,
            )
            seg["long_pauses"] = await loop.run_in_executor(
                None, detect_long_silences_file, wav_path,
            )
            seg["pauses_compressed"] = True
            seg["audio_filename"] = wav_path.name
            seg["status"] = "generated"
            _save_live_meta(session)

        version = wav_path.stat().st_mtime_ns
        return {
            "session_id": session_id,
            "index": index,
            "audio_filename": wav_path.name,
            "audio_url": f"/api/live/{session_id}/audio/{wav_path.name}?v={version}",
            "duration_seconds": round(_wav_duration_seconds(wav_path), 3),
            "removed_ms": sum(
                max(0, region["duration_ms"] - 500) for region in regions
            ),
            "long_pauses": seg["long_pauses"],
        }

    # ── Legacy Live Podcast routes (kept for compatibility) ────────────

    def _check_no_live_segments(project) -> bool:
        """Return True if project has at least one live segment."""
        from .models import SegmentSource
        return any(seg.source == SegmentSource.LIVE for seg in project.segments)

    @app.post("/api/podcasts/{project_id}/live/start", status_code=201,
              response_model=LiveStartResponse)
    def start_live_session(project_id: str, request: LiveStartRequest) -> LiveStartResponse:
        project = podcast_manager.get_project(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="PROJECT_NOT_FOUND")
        if not _check_no_live_segments(project):
            raise HTTPException(status_code=409, detail="NO_LIVE_SEGMENTS")

        segments = project.segments
        session = live_registry.start_live_session(project_id, segments)

        # Determine initial state based on first segment
        from .models import SegmentSource
        first_seg = segments[0] if segments else None
        if first_seg and first_seg.source == SegmentSource.LIVE:
            session.transition(Trigger.START_RECORDING)
        else:
            session.transition(Trigger.START_AI)

        live_count = sum(1 for s in segments if s.source == SegmentSource.LIVE)
        _persist_session(session)
        return LiveStartResponse(
            session_id=session.session_id,
            project_id=project_id,
            state=session.state.value,
            segment_count=len(segments),
            live_segment_count=live_count,
            asr_enabled=getattr(config.asr, "enabled", False),
            asr_ready=live_registry.get_asr().is_ready,
        )

    @app.post("/api/podcasts/{project_id}/live/{session_id}/stop",
              response_model=LiveStopResponse)
    def stop_live_session(project_id: str, session_id: str) -> LiveStopResponse:
        session = live_registry.get(project_id, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        if not session.can_accept_command():
            raise HTTPException(status_code=409, detail="SESSION_TERMINATED")
        live_registry.stop_live_session(project_id, session_id)
        recorded = [i for i, seg in enumerate(session.segments)
                    if seg.source.value == "live" and seg.audio_filename]
        return LiveStopResponse(
            session_id=session_id,
            state=session.state.value,
            recorded_segments=recorded,
            merged=False,
        )

    @app.post("/api/asr/warmup")
    def warmup_asr() -> dict:
        asr = live_registry.get_asr()
        asr.start_warmup()
        return _asr_status()

    @app.post("/api/podcasts/{project_id}/live/{session_id}/redo/{index}")
    def redo_live_segment(project_id: str, session_id: str, index: int) -> dict:
        """ACC-013-1: Redo a live segment by moving cursor back and deleting old WAV."""
        session = live_registry.get(project_id, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        if index < 0 or index >= len(session.segments):
            raise HTTPException(status_code=400, detail="SEGMENT_INDEX_OUT_OF_RANGE")
        seg = session.segments[index]
        if seg.source.value != "live":
            raise HTTPException(status_code=400, detail="ONLY_LIVE_SEGMENTS_CAN_REDO")
        # Delete old WAV if exists
        audio_dir = outputs_dir / "podcasts" / project_id
        old_wav = audio_dir / f"live_{index:04d}.wav"
        deleted = False
        if old_wav.exists():
            old_wav.unlink()
            deleted = True
        # Move cursor back
        session.cursor = index
        return {"session_id": session_id, "index": index, "previous_wav_deleted": deleted}

    @app.post("/api/podcasts/{project_id}/live/{session_id}/resume")
    def resume_live_session(project_id: str, session_id: str) -> dict:
        """ACC-016-1: Resume a persisted session from disk."""
        # Check if session is in memory
        session = live_registry.get(project_id, session_id)
        if session is not None:
            if session.can_accept_command():
                return {"session_id": session_id, "state": session.state.value,
                        "cursor": session.cursor, "resumed_from_disk": False}
            raise HTTPException(status_code=409, detail="SESSION_TERMINATED")
        # Try loading from disk
        session_json = outputs_dir / "podcasts" / project_id / "live_sessions" / f"{session_id}.json"
        if not session_json.exists():
            raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
        data = json.loads(session_json.read_text(encoding="utf-8"))
        # Reconstruct session in memory
        project = podcast_manager.get_project(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="PROJECT_NOT_FOUND")
        from .live.session import LiveSession, LiveState
        restored = LiveSession(
            session_id=session_id,
            project_id=project_id,
            cursor=data.get("cursor", 0),
            state=LiveState(data.get("state", "IDLE")),
            segments=project.segments,
            started_at=data.get("started_at", 0.0),
        )
        live_registry._sessions[(project_id, session_id)] = restored
        return {"session_id": session_id, "state": restored.state.value,
                "cursor": restored.cursor, "resumed_from_disk": True}

    def _persist_session(session):
        """Write session state to live_sessions/{sid}.json (ACC-016-1)."""
        session_dir = outputs_dir / "podcasts" / session.project_id / "live_sessions"
        session_dir.mkdir(parents=True, exist_ok=True)
        session_json = session_dir / f"{session.session_id}.json"
        import time as _time
        data = {
            "cursor": session.cursor,
            "state": session.state.value,
            "captured_segments": list(session.audio_buffer.keys()),
            "started_at": session.started_at,
            "last_save_at": _time.time(),
        }
        session_json.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @app.websocket("/ws/podcasts/{project_id}/live/{session_id}")
    async def ws_live(ws: WebSocket, project_id: str, session_id: str, role: str = "observe"):
        """ACC-006-1: WebSocket handler for live podcast sessions."""
        session = live_registry.get(project_id, session_id)
        if session is None:
            await ws.close(code=1008, reason="SESSION_NOT_FOUND")
            return

        await ws.accept()

        # Assign driver role
        if role == "driver":
            if hasattr(session, "_driver_ws") and session._driver_ws is not None:
                await ws.close(code=1008, reason="driver already connected")
                return
            session._driver_ws = ws
        if not hasattr(session, "_ws_clients"):
            session._ws_clients = set()
        session._ws_clients.add(ws)

        # Send initial state frame
        from .live.ws_protocol import live_state, encode_json_frame
        await ws.send_text(encode_json_frame(live_state(session.state.value)))

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if "bytes" in msg and msg["bytes"] is not None:
                    # Binary PCM frame from client (driver only)
                    if role != "driver":
                        await ws.close(code=1003, reason="observe role cannot send audio")
                        break
                    pcm = msg["bytes"]
                    if not hasattr(session, "audio_buffer"):
                        session.audio_buffer = {}
                    buf = session.audio_buffer.setdefault(session.cursor, bytearray())
                    buf.extend(pcm)
                elif "text" in msg and msg["text"] is not None:
                    # JSON control frame
                    try:
                        data = json.loads(msg["text"])
                        if data.get("type") == "client_log":
                            pass  # Log if needed
                    except json.JSONDecodeError:
                        pass
        except WebSocketDisconnect:
            pass
        finally:
            session._ws_clients.discard(ws)
            if getattr(session, "_driver_ws", None) is ws:
                session._driver_ws = None

    from .yovoice_api import YovoiceBackend, register_yovoice_api

    ui_state_dir = Path(config_path).resolve().parent if config_path else outputs_dir
    yovoice_backend = YovoiceBackend(
        config=config,
        sample_manager=sample_manager,
        podcast_manager=podcast_manager,
        outputs_dir=outputs_dir,
        engine_provider=lambda: _resolve_engine(None, config, sample_manager),
        preferences_path=ui_state_dir / "preferences.json",
        live_speakers=live_speakers_list,
    )
    register_yovoice_api(app, yovoice_backend)

    # 静态挂载放在最后：只在没有命中任何 API 路由时才接管（/api、/ws 已在前注册）。
    if web_dist.is_dir():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="web")

    return app
