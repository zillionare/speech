"""Pydantic models shared by the API and the UI."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class SegmentSource(str, Enum):
    TTS = "tts"
    LIVE = "live"


class SpeakerResolution(BaseModel):
    requested_name: str
    resolved_voice: str
    used_default: bool
    transcript_preview: Optional[str] = None


class VoiceInfo(BaseModel):
    speaker: str
    transcript: str
    transcript_preview: str
    cache_ready: bool
    is_default: bool
    audio_url: str


class VoiceListResponse(BaseModel):
    voices: List[VoiceInfo]


class GenerationRecord(BaseModel):
    request_id: str
    filename: str
    audio_url: str
    input_text: str
    output_format: Literal["wav", "flac", "ogg"]
    duration_seconds: float
    generation_seconds: float
    resolved_speakers: List[SpeakerResolution]
    segment_count: int = 1
    created_at: Optional[str] = None


class GenerateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=65536)
    output_format: Literal["wav", "flac", "ogg"] = "wav"
    voice: Optional[str] = None
    voice_mapping: Dict[str, str] = Field(default_factory=dict)
    engine: Optional[Literal["local", "remote"]] = None


class SpeechRequest(BaseModel):
    model: Optional[str] = None
    input: str = Field(..., min_length=1, max_length=65536)
    voice: Optional[str] = None
    response_format: Literal["wav", "flac", "ogg"] = "wav"


class PodcastRequest(BaseModel):
    model: Optional[str] = None
    input: str = Field(..., min_length=1, max_length=65536)
    voice_mapping: Dict[str, str] = Field(default_factory=dict)
    response_format: Literal["wav", "flac", "ogg"] = "wav"


class TranscriptUpdateRequest(BaseModel):
    transcript: str = ""


class HealthResponse(BaseModel):
    status: str
    model: str
    quantize_bits: int
    voices_count: int
    default_voice: str


class AppConfigResponse(BaseModel):
    model: str
    tts_provider: str
    quantize_bits: int
    default_voice: str
    diffusion_steps: int
    cfg_scale: float
    max_speech_tokens: int
    use_semantic: bool
    use_coreml_semantic: bool
    seed: int
    voices_path: str
    outputs_path: str
    use_remote_qwen: bool
    qwen_base_url: str
    qwen_model_id: str
    qwen_api_key_configured: bool
    minimax_api_mode: str
    minimax_api_key_configured: bool
    minimax_base_url: str
    minimax_model_id: str
    minimax_voice_id: str
    minimax_emotion: str
    minimax_speed: float
    minimax_volume: float
    minimax_pitch: int
    max_segment_chars: int
    stereo: bool
    spatial_jitter: bool
    segment_gap_seconds: float
    speaker_gap_seconds: float


class AppConfigUpdateRequest(BaseModel):
    voices_path: Optional[str] = None
    outputs_path: Optional[str] = None
    default_voice: Optional[str] = None
    diffusion_steps: Optional[int] = None
    quantize_bits: Optional[int] = None
    cfg_scale: Optional[float] = None
    max_speech_tokens: Optional[int] = None
    use_semantic: Optional[bool] = None
    use_coreml_semantic: Optional[bool] = None
    seed: Optional[int] = None
    use_remote_qwen: Optional[bool] = None
    qwen_base_url: Optional[str] = None
    qwen_model_id: Optional[str] = None
    qwen_api_key: Optional[str] = None
    tts_provider: Optional[str] = None
    minimax_api_mode: Optional[str] = None
    minimax_api_key: Optional[str] = None
    minimax_base_url: Optional[str] = None
    minimax_model_id: Optional[str] = None
    minimax_voice_id: Optional[str] = None
    minimax_emotion: Optional[str] = None
    minimax_speed: Optional[float] = None
    minimax_volume: Optional[float] = None
    minimax_pitch: Optional[int] = None
    max_segment_chars: Optional[int] = None
    stereo: Optional[bool] = None
    spatial_jitter: Optional[bool] = None
    segment_gap_seconds: Optional[float] = None
    speaker_gap_seconds: Optional[float] = None


class TTSProviderProfileRequest(BaseModel):
    id: Optional[str] = None
    name: str = Field(..., min_length=1, max_length=80)
    provider: Literal["qwen", "minimax", "local", "omnivoice", "yovoice", "fish"] = "qwen"
    api_mode: Literal["native", "openai", "local"] = "openai"
    base_url: str = ""
    api_key: Optional[str] = None
    model_id: str = ""
    voice_id: str = ""
    emotion: str = ""
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    volume: float = Field(default=1.0, gt=0.0, le=10.0)
    pitch: int = Field(default=0, ge=-12, le=12)
    active: bool = False


class TTSProviderTestRequest(BaseModel):
    text: str = Field(
        default="你好，这是一次 TTS 配置测试。",
        min_length=1,
        max_length=500,
    )


class PruneOutputsRequest(BaseModel):
    keep_count: int = Field(default=3, ge=0)


class PodcastSegment(BaseModel):
    index: int
    text: str
    speaker: str = ""
    tone: str = ""
    speed_modifier: str = ""
    # 角色 / 演绎里的语速倍数（1.0 = 原速），直接传给支持 speed 的引擎。
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    audio_filename: Optional[str] = None
    duration_seconds: float = 0.0
    generation_seconds: float = 0.0
    status: Literal["pending", "generated", "error", "recorded", "missing"] = "pending"
    pre_pause: float = 0.0
    post_pause: float = 0.0
    bgm_filename: Optional[str] = None
    bgm_position: Literal["before", "after"] = "before"
    bgm_volume: float = 0.15
    bgm_fade_in: float = 2.0
    bgm_fade_out: float = 3.0
    source: SegmentSource = SegmentSource.TTS


class PodcastProject(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    output_format: Literal["wav", "flac", "ogg"] = "wav"
    segments: List[PodcastSegment]
    merged_audio_filename: Optional[str] = None
    gap_seconds: float = 0.5
    live_speakers_override: Optional[List[str]] = None


class PodcastListResponse(BaseModel):
    podcasts: List[PodcastProject]


class CreatePodcastRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=256)
    text: str = Field(..., min_length=1, max_length=65536)
    output_format: Literal["wav", "flac", "ogg"] = "wav"
    gap_seconds: float = 0.5


class UpdateSegmentRequest(BaseModel):
    text: Optional[str] = None
    speaker: Optional[str] = None
    tone: Optional[str] = None
    speed_modifier: Optional[str] = None
    speed: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    pre_pause: Optional[float] = None
    post_pause: Optional[float] = None
    bgm_filename: Optional[str] = None
    bgm_position: Optional[Literal["before", "after"]] = None
    bgm_volume: Optional[float] = None
    bgm_fade_in: Optional[float] = None
    bgm_fade_out: Optional[float] = None


class RegenerateSegmentRequest(BaseModel):
    engine: Optional[Literal["local", "remote"]] = None


class UpdateGapRequest(BaseModel):
    gap_seconds: float = Field(default=0.5, ge=0.0, le=10.0)


class BgmTrack(BaseModel):
    filename: str
    duration_seconds: float


class BgmListResponse(BaseModel):
    tracks: List[BgmTrack]


class PruneOutputsResponse(BaseModel):
    deleted: List[str]
    kept: List[str]


class LiveStartRequest(BaseModel):
    live_only: bool = False
    live_speakers_override: Optional[List[str]] = None


class LiveStartResponse(BaseModel):
    session_id: str
    project_id: str
    state: str
    segment_count: int
    live_segment_count: int
    asr_enabled: bool
    asr_ready: bool


class LiveStopResponse(BaseModel):
    session_id: str
    state: str
    recorded_segments: List[int]
    merged: bool = False
    merge_warnings: List[str] = []


class LiveResumeResponse(BaseModel):
    session_id: str
    state: str
    cursor: int
    captured_segments: List[int]
    asr_ready: bool
