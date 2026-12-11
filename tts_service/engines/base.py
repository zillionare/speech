"""Base TTS engine interface and shared utilities."""

from __future__ import annotations

import io
import math
import re
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf

from ..config import PauseSettings
from ..models import SpeakerResolution
from ..pause_align import has_inner_pause, insert_inner_pauses
from ..pause_plan import intra_pauses, split_sentences


# Parse lines like: Speaker: text
_TAGGED_LINE_RE = re.compile(r"^([^:\n]{1,80}):\s*(.+)$")
# 全角冒号同样常见（中文稿），但正文里的「他说：……」也长得像 tag，
# 因此只接受已经在半角 tag 里出现过的名字，或很短的、不含标点的名字。
_TAGGED_LINE_FULL_RE = re.compile(r"^([^：\n]{1,20})：\s*(.+)$")
_FULL_WIDTH_NAME_MAX = 6
# 半角 tag 的名字上限：真实说话人多是 2–12 字符（`Aaron`、`宽粉`、`Narrator`）。
_HALF_WIDTH_NAME_MAX = 16
_FULL_WIDTH_NAME_FORBIDDEN = set("0123456789。，！？；、…—～·“”‘’《》【】()（）")
# 半角 tag 的额外限制：正文里的英文冒号（URL、`arXiv:2610.12537`、`Note:`）
# 也会命中最宽的正则。真实说话人只由字母、数字、空格和少量连接符组成，
# 且不会以 Markdown 列表符号、引号或反引号开头。
_TAGGED_NAME_FORBIDDEN_CHARS = set("*#>`'\"|[]{}<>=+%/\\@&$^~|")
_TAGGED_NAME_FORBIDDEN_PREFIX = set("*#>`'\"-•·|")
_MARKDOWN_LIST_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
# 剧本开头多少行 tag 视为「cast 登场」，这些名字即使只出现一次也算真实角色。
_CAST_LINES = 6
# 角色名里不会出现的句读与虚词：一旦命中就是正文片段（`先往上看`、`另外它有一个比较坑的点`）。
_FRAGMENT_CHARS = set("，,。；;！!？?、…—～“”‘’《》【】()（）")

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_UNCLOSED_COMMENT_RE = re.compile(r"<!--.*$", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_CHAPTER_MAX_LEVEL = 2
# 剧本顶部的 YAML frontmatter（`---` 包裹的元数据块）。里面的 `title: ...`、
# `description: ...`、`date: ...` 半角冒号长得像 speaker tag：一旦没被剥掉，
# `title` / `date` 就是合法的短名字，会直接变成说话人。
#
# 允许 `---` 前面有 BOM、空行或 `# 标题`（很多编辑器/导出工具会这么排）。
# 但 `---` 前面如果已经是「Speaker: 台词」这种正文，就不算 frontmatter 了。
_FRONTMATTER_RE = re.compile(
    r"\A(?:﻿)?(?:(?:[ \t]*\r?\n)|(?:[ \t]*#{1,6}[^\n]*\r?\n))*"
    r"[ \t]*---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)
# YAML 元数据行的形状：`key: value`，key 是 ASCII 标识符。
_YAML_META_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_-]*\s*:")
# 这些 key 出现即可断定整块是元数据，不是剧本台词。
_META_KEYS = {"title", "date", "description", "author", "tags", "draft", "slug", "cover"}


def _looks_like_frontmatter_block(lines: list[str], start: int) -> bool:
    """`lines[start]` 是 `---`：判断接下来是不是 YAML 元数据块。"""
    if start + 1 >= len(lines):
        return False
    body: list[str] = []
    for line in lines[start + 1:]:
        if line.strip() in {"---", "..."}:
            if not body:
                return False
            meta = sum(1 for item in body if _YAML_META_RE.match(item))
            keys = {
                item.split(":", 1)[0].strip().lower()
                for item in body if _YAML_META_RE.match(item)
            }
            return bool(keys & _META_KEYS) or meta * 2 >= len(body)
        body.append(line)
    return False


def strip_frontmatter(text: str) -> str:
    """去掉剧本顶部的 YAML frontmatter，保留其余内容。

    先尝试正则快路径；不匹配时按行判断，覆盖 `---` 前有 BOM/空行/标题、
    或收尾用 `...` 的写法。
    """
    stripped = _FRONTMATTER_RE.sub("", text, count=1)
    if stripped != text:
        return stripped
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        content = line.strip()
        if not content or content.startswith("#"):
            continue
        if content == "---" and _looks_like_frontmatter_block([item.rstrip("\r\n") for item in lines], index):
            # 找到收尾行后整块丢弃。
            for end in range(index + 1, len(lines)):
                if lines[end].strip() in {"---", "..."}:
                    return "".join(lines[:index] + lines[end + 1:])
        break

    # 残缺的 frontmatter：开头少了 `---`，但前几行全是 YAML 元数据，
    # 后面跟着一个孤立的 `---`。直接丢掉这一段元数据。
    plain = [item.rstrip("\r\n") for item in lines]
    if plain and _YAML_META_RE.match(plain[0]):
        keys = {
            item.split(":", 1)[0].strip().lower()
            for item in plain if _YAML_META_RE.match(item)
        }
        if keys & _META_KEYS:
            for end, item in enumerate(plain):
                if item.strip() in {"---", "..."}:
                    return "".join(lines[end + 1:])
    return text



def _strip_markdown_comments(text: str) -> str:
    """去掉 Markdown/HTML 注释 `<!-- ... -->`（含未闭合的尾部注释）。"""
    cleaned = _HTML_COMMENT_RE.sub("", text)
    return _UNCLOSED_COMMENT_RE.sub("", cleaned)


def strip_script_markdown(text: str) -> str:
    """去掉 frontmatter、注释与标题行，得到可朗读的纯文本（用于无 speaker 的纯旁白稿）。"""
    kept = []
    for raw in _strip_markdown_comments(strip_frontmatter(text)).splitlines():
        line = raw.strip()
        if not line or _HEADING_RE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def _is_full_width_speaker(name: str, known: set[str]) -> bool:
    """全角 `Name：台词` 是否真的是说话人。

    中文正文里的「他说：……」与 tag 同形，因此只接受：已出现过的名字、
    或短小且不含标点的名字。`先往上看：…` 这种动宾短语以动词开头，
    用「后面紧跟一行同角色台词」的上下文才判定不准，因此额外要求名字
    不是以常见副词/动词开头的长句片段。
    """
    if not name or any(char in _FULL_WIDTH_NAME_FORBIDDEN for char in name):
        return False
    if name.lower() in known:
        return True
    if _is_sentence_fragment(name):
        return False
    return len(name) <= _FULL_WIDTH_NAME_MAX and " " not in name


def _is_sentence_fragment(name: str) -> bool:
    """名字里含句读或虚词，基本可断定是正文片段而非角色名。"""
    return any(char in name for char in _FRAGMENT_CHARS)


def _is_half_width_speaker(name: str, known: set[str]) -> bool:
    """半角 `Name: text` 是否真的是说话人，而不是正文里的一处冒号。

    半角 tag 的正则范围很宽（允许 80 个字符），因此 URL、`arXiv:2610.12537`、
    Markdown 列表行都会命中。已出现过的说话人一律信任；否则要求名字短、
    无空格、不含标点与列表符号。
    """
    if not name:
        return False
    if name.lower() in known:
        return True
    # YAML frontmatter 的 key（title/date/description…）长得完全像说话人。
    # 即使 frontmatter 没被剥掉，也不能把它们当角色。
    if name.strip().lower() in _META_KEYS:
        return False
    if any(char in _TAGGED_NAME_FORBIDDEN_CHARS for char in name):
        return False
    if name[0] in _TAGGED_NAME_FORBIDDEN_PREFIX:
        return False
    if len(name) > _HALF_WIDTH_NAME_MAX or " " in name:
        return False
    if _is_sentence_fragment(name):
        return False
    if name.endswith((".", "。", "?", "？", "!", "！", ":", "：")):
        return False
    return True


def parse_script(
    text: str,
    excluded: Optional[set[str]] = None,
) -> tuple[list[dict], list[dict], bool]:
    """解析 Markdown 剧本，返回 (段列表, 章节列表, 是否识别出 speaker)。

    规则：
    - `<!-- ... -->` 注释整段丢弃。
    - `#`/`##` 标题作为章节标记，不参与朗读；`###` 及更深的标题也跳过朗读，
      但不计入章节。
    - 每一行 `Speaker: 台词`（半角或全角冒号）开一个新段；不带 tag 的行是
      同一段内的续行。空行结束当前段；空行之后没有 tag 的段落继承上一个
      说话人。第一行正文就没有 tag 时视为纯旁白，返回 ([], [], False)。

    ``excluded``：用户确认「这不是说话人」的名字（小写）。命中时该行按正文
    处理，与它同名但不是 tag 的行照常继承上一个说话人。

    chapters 项：{"title": str, "level": int, "before_index": int}
    """
    excluded_lower = {name.strip().lower() for name in (excluded or set()) if name and name.strip()}
    cleaned = _strip_markdown_comments(strip_frontmatter(text))
    lines = cleaned.splitlines()

    # 预扫描只收集「像说话人」的 tag：正文里 `先往上看:`、`arXiv:...` 这类冒号
    # 一旦被收进 known_speakers，就会让后续判断无条件信任它们。
    #
    # 再说一次出现次数：真正的角色会反复发言，正文里长成 tag 的句子通常只出现
    # 一次。因此只出现一次、且不是剧本第一个 tag 的候选名按正文处理；这样
    # `先往上看：…` 不会被拆成一个只讲一句的假角色。
    candidate_counts: dict[str, int] = {}
    for raw in lines:
        stripped = raw.strip()
        if _MARKDOWN_LIST_RE.match(stripped) or _HEADING_RE.match(stripped):
            continue
        match = _TAGGED_LINE_RE.match(stripped)
        name = None
        if match:
            name = match.group(1).strip()
            if not _is_half_width_speaker(name, set()):
                name = None
        else:
            full = _TAGGED_LINE_FULL_RE.match(stripped)
            if full and _is_full_width_speaker(full.group(1).strip(), set()):
                name = full.group(1).strip()
        if name:
            key = name.lower()
            candidate_counts[key] = candidate_counts.get(key, 0) + 1
    known_speakers: set[str] = {
        name for name, count in candidate_counts.items() if count >= 2
    }
    # 开头几行确立「cast」：剧本通常以角色轮番开场，开头的 tag 即使只出现
    # 一次也认作真实角色。这样单幕剧本、只发言一次的角色不会被误吞，
    # 而正文中间长成 tag 的句子（`先往上看：…`）又不会被拆成假角色。
    cast_lines = 0
    for raw in lines:
        stripped = raw.strip()
        if not stripped or _MARKDOWN_LIST_RE.match(stripped) or _HEADING_RE.match(stripped):
            continue
        half = _TAGGED_LINE_RE.match(stripped)
        if half and _is_half_width_speaker(half.group(1).strip(), set()):
            known_speakers.add(half.group(1).strip().lower())
        else:
            full = _TAGGED_LINE_FULL_RE.match(stripped)
            if not (full and _is_full_width_speaker(full.group(1).strip(), set())):
                continue
            known_speakers.add(full.group(1).strip().lower())
        cast_lines += 1
        if cast_lines >= _CAST_LINES:
            break

    segments: list[dict] = []
    chapters: list[dict] = []
    last_speaker: str | None = None
    current: dict | None = None
    after_blank = True
    first_content = True
    is_tagged = False

    def flush() -> None:
        if current and current["lines"]:
            segments.append({"speaker": current["speaker"], "text": "\n".join(current["lines"])})

    for raw in lines:
        line = raw.strip()
        if not line:
            flush()
            current = None
            after_blank = True
            continue

        heading = _HEADING_RE.match(line)
        if heading:
            flush()
            current = None
            level = len(heading.group(1))
            if level <= _CHAPTER_MAX_LEVEL:
                chapters.append({
                    "title": heading.group(2).strip(),
                    "level": level,
                    "before_index": len(segments),
                })
            after_blank = True
            continue

        match = _TAGGED_LINE_RE.match(line)
        speaker = None
        speech = ""
        if match and match.group(1).strip().lower() in excluded_lower:
            # 用户已确认这不是角色：按正文处理。
            speaker = None
        elif match and _is_half_width_speaker(match.group(1).strip(), known_speakers):
            speaker = match.group(1).strip()
            speech = match.group(2).strip()
        else:
            full = _TAGGED_LINE_FULL_RE.match(line)
            # 全角冒号在中文正文里极常见（「先往上看：为了……」），单看形状分不出
            # 是不是 tag，因此只承认预扫描里出现过的名字。
            if (
                full
                and full.group(1).strip().lower() in known_speakers
                and full.group(1).strip().lower() not in excluded_lower
                and _is_full_width_speaker(full.group(1).strip(), known_speakers)
            ):
                speaker = full.group(1).strip()
                speech = full.group(2).strip()
        if speaker is None and _MARKDOWN_LIST_RE.match(line):
            # 列表行永远是正文（参考资料、要点清单），不是说话人。
            speaker = None

        if speaker is not None:
            flush()
            last_speaker = speaker
            known_speakers.add(speaker.lower())
            current = {"speaker": last_speaker, "lines": [speech]}
            is_tagged = True
        elif current is not None and not after_blank:
            # 同一段内的续行，归入当前段。
            current["lines"].append(line)
        else:
            # 新段落里没有 tag 的行：继承上一个说话人。
            if first_content and last_speaker is None:
                return [], [], False
            flush()
            current = {"speaker": last_speaker, "lines": [line]}

        after_blank = False
        first_content = False

    flush()
    return segments, chapters, is_tagged


def _parse_tagged_dialogue(text: str) -> tuple[list[dict], bool]:
    """兼容旧调用方：只关心段与是否带 tag。"""
    segments, _chapters, is_tagged = parse_script(text)
    return segments, is_tagged


def _find_ffmpeg() -> str:
    """Locate ffmpeg binary; fallback to common paths."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    for candidate in (
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ):
        if Path(candidate).exists():
            return candidate
    return "ffmpeg"


_FFMPEG_PATH = _find_ffmpeg()


@dataclass(slots=True)
class GenerationResult:
    audio_bytes: bytes
    output_format: str
    generation_seconds: float
    duration_seconds: float
    resolved_speakers: list[SpeakerResolution]
    segment_count: int = 1


class BaseEngine(ABC):
    """Abstract base class for TTS engines."""

    # Engines that speak slower/faster natively (e.g. IndexTTS `speed`) set
    # this; everyone else gets a pitch-preserving ffmpeg time-stretch instead.
    supports_speed: bool = False

    # Drama 3 这类模型自带长文本切分；工程侧再按句切分会让它把参考文本当成
    # 上下文继续往下读（见 FishDramaRemoteEngine），因此关掉句级切分。
    split_sentences_for_pauses: bool = True

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Native output sample rate of this engine in Hz."""
        ...

    @abstractmethod
    def generate_single(
        self,
        text: str,
        voice: Optional[str],
        output_format: str = "wav",
        instructions: Optional[str] = None,
    ) -> GenerationResult:
        ...

    @abstractmethod
    def generate_dialogue(
        self,
        text: str,
        output_format: str = "wav",
        preferred_voice: Optional[str] = None,
        voice_mapping: Optional[dict[str, str]] = None,
        instructions: Optional[str] = None,
        segment_gap: Optional[float] = None,
    ) -> GenerationResult:
        ...

    def _generate_with_segmentation(
        self,
        text: str,
        output_format: str,
        max_chars: int,
        preferred_voice: Optional[str] = None,
        voice_mapping: Optional[dict[str, str]] = None,
        segment_gap: float = 1.0,
        instructions: Optional[str] = None,
    ) -> GenerationResult:
        """Segment long text, generate each part, concatenate with ffmpeg.

        Caller should ensure len(text) > max_chars; this method also guards
        against a single segment to avoid unnecessary concatenation overhead.
        """
        from ..segmentation import segment_dialogue, segment_long_text

        text = _strip_markdown_headings(text)

        # Detect if dialogue or plain narration
        is_dialogue = any(
            line.strip().startswith("Speaker ") or ":" in line.strip()
            for line in text.splitlines()
            if line.strip()
        )

        if is_dialogue:
            segments = segment_dialogue(text, max_chars)
        else:
            segments = [
                type("Seg", (), {"text": s, "speaker": None})()
                for s in segment_long_text(text, max_chars)
            ]

        # Single segment: delegate directly to avoid concat overhead
        if len(segments) == 1:
            return generate_single_with_pauses(
                self,
                text=segments[0].text,
                voice=segments[0].speaker or preferred_voice,
                output_format=output_format,
                instructions=instructions,
            )

        audio_parts: list[bytes] = []
        total_gen_seconds = 0.0
        total_duration_seconds = 0.0
        all_resolutions: list[SpeakerResolution] = []
        seen_speakers: set[str] = set()

        for seg in segments:
            mapped_voice = voice_mapping.get(seg.speaker) if voice_mapping and seg.speaker else seg.speaker
            result = generate_single_with_pauses(
                self,
                text=seg.text,
                voice=mapped_voice or preferred_voice,
                output_format=output_format,
                instructions=instructions,
            )
            audio_parts.append(result.audio_bytes)
            total_gen_seconds += result.generation_seconds
            total_duration_seconds += result.duration_seconds
            for spk in result.resolved_speakers:
                if spk.resolved_voice not in seen_speakers:
                    seen_speakers.add(spk.resolved_voice)
                    all_resolutions.append(spk)

        gaps = _compute_gaps(len(segments), segment_gap)
        final_audio = _concatenate_audio_segments(audio_parts, output_format, gaps=gaps)
        return GenerationResult(
            audio_bytes=final_audio,
            output_format=output_format,
            generation_seconds=total_gen_seconds,
            duration_seconds=total_duration_seconds,
            resolved_speakers=all_resolutions,
            segment_count=len(segments),
        )

    def generate_with_segmentation_stream(
        self,
        text: str,
        output_format: str,
        max_chars: int,
        preferred_voice: Optional[str] = None,
        voice_mapping: Optional[dict[str, str]] = None,
        stereo: bool = False,
        spatial_jitter: bool = False,
        segment_gap: float = 1.0,
        instructions: Optional[str] = None,
    ):
        """Generator that yields progress dicts and finally a complete result dict.

        Yields:
            {"type": "progress", "current": int, "total": int, "text": str}
            {"type": "complete", "result": GenerationResult}
            {"type": "error", "message": str}
        """
        from ..segmentation import segment_dialogue, segment_long_text

        try:
            text = _strip_markdown_headings(text)

            is_dialogue = any(
                line.strip().startswith("Speaker ") or ":" in line.strip()
                for line in text.splitlines()
                if line.strip()
            )

            if is_dialogue:
                segments = segment_dialogue(text, max_chars)
            else:
                segments = [
                    type("Seg", (), {"text": s, "speaker": None})()
                    for s in segment_long_text(text, max_chars)
                ]

            if len(segments) == 1:
                yield {"type": "progress", "current": 1, "total": 1, "text": segments[0].text[:60]}
                result = generate_single_with_pauses(
                    self,
                    text=segments[0].text,
                    voice=segments[0].speaker or preferred_voice,
                    output_format=output_format,
                    instructions=instructions,
                )
                audio_bytes, duration = self._apply_postprocess_effects(
                    result.audio_bytes, output_format, stereo, spatial_jitter
                )
                result = GenerationResult(
                    audio_bytes=audio_bytes,
                    output_format=result.output_format,
                    generation_seconds=result.generation_seconds,
                    duration_seconds=duration,
                    resolved_speakers=result.resolved_speakers,
                    segment_count=result.segment_count,
                )
                yield {"type": "complete", "result": result}
                return

            audio_parts: list[bytes] = []
            total_gen_seconds = 0.0
            total_duration_seconds = 0.0
            all_resolutions: list[SpeakerResolution] = []
            seen_speakers: set[str] = set()

            for i, seg in enumerate(segments, start=1):
                preview = seg.text[:60] + ("..." if len(seg.text) > 60 else "")
                yield {"type": "progress", "current": i, "total": len(segments), "text": preview}
                mapped_voice = voice_mapping.get(seg.speaker) if voice_mapping and seg.speaker else seg.speaker
                result = generate_single_with_pauses(
                    self,
                    text=seg.text,
                    voice=mapped_voice or preferred_voice,
                    output_format=output_format,
                    instructions=instructions,
                )
                audio_parts.append(result.audio_bytes)
                total_gen_seconds += result.generation_seconds
                total_duration_seconds += result.duration_seconds
                for spk in result.resolved_speakers:
                    if spk.resolved_voice not in seen_speakers:
                        seen_speakers.add(spk.resolved_voice)
                        all_resolutions.append(spk)

            gaps = _compute_gaps(len(segments), segment_gap)
            final_audio = _concatenate_audio_segments(audio_parts, output_format, gaps=gaps)
            final_audio, final_duration = self._apply_postprocess_effects(
                final_audio, output_format, stereo, spatial_jitter
            )
            complete_result = GenerationResult(
                audio_bytes=final_audio,
                output_format=output_format,
                generation_seconds=total_gen_seconds,
                duration_seconds=final_duration,
                resolved_speakers=all_resolutions,
                segment_count=len(segments),
            )
            yield {"type": "complete", "result": complete_result}
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}

    def _apply_postprocess_effects(
        self,
        audio_bytes: bytes,
        output_format: str,
        stereo: bool,
        spatial_jitter: bool,
    ) -> tuple[bytes, float]:
        """Hook for subclasses to customize post-processing.

        Default delegates to _apply_audio_effects.
        """
        return _apply_audio_effects(audio_bytes, output_format, stereo, spatial_jitter)


def _generate_silence(duration_seconds: float, sample_rate: int, output_path: Path, channels: int = 1) -> None:
    """Generate a silent audio file of given duration."""
    layout = "mono" if channels == 1 else "stereo"
    cmd = [
        _FFMPEG_PATH, "-y",
        "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl={layout}",
        "-t", str(duration_seconds),
        "-acodec", "pcm_s16le",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _strip_markdown_headings(text: str) -> str:
    """Remove markdown heading lines and HTML comments."""
    # Strip inline HTML comments first
    text = _HTML_COMMENT_RE.sub("", text)
    lines = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            lines.append(line)
        elif stripped.startswith("#") and not stripped.startswith("##") and len(stripped) > 1 and stripped[1] == " ":
            # '# heading' — skip it
            continue
        elif stripped.startswith("##"):
            # '## heading' or more — skip it
            continue
        else:
            lines.append(line)
    return "\n".join(lines)


def _compute_gaps(segment_count: int, segment_gap: float) -> list[float]:
    """Return list of silence durations before each segment.

    gaps[0] is always 0.0. All subsequent gaps use the uniform segment_gap.
    """
    return [0.0] + [segment_gap] * (segment_count - 1)


def _concatenate_audio_segments(
    segments: list[bytes],
    output_format: str,
    sample_rate: int = 24000,
    gaps: list[float] | None = None,
    pre_pauses: list[float] | None = None,
    post_pauses: list[float] | None = None,
    base_gap: float = 0.0,
) -> bytes:
    """Concatenate multiple audio byte segments using ffmpeg concat demuxer.

    Legacy mode: pass *gaps* — inserts silence before each segment.
        gaps[0] is ignored (first segment starts immediately).

    Per-segment pause mode: pass *pre_pauses* and *post_pauses*.
        Silence before segment i is:
            pre_pauses[i]                       (i == 0)
            base_gap + pre_pauses[i] + post_pauses[i-1]   (i > 0)
        Silence after the last segment is post_pauses[-1] (if > 0).
    """
    if len(segments) == 1 and not pre_pauses and not post_pauses and (not gaps or gaps[0] == 0):
        return segments[0]

    # Detect channel count from the first segment so silence matches
    channels = 1
    try:
        info = sf.info(io.BytesIO(segments[0]))
        channels = info.channels
    except Exception:
        pass

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        all_files: list[Path] = []

        use_pause_mode = pre_pauses is not None or post_pauses is not None

        if use_pause_mode:
            pre_pauses = pre_pauses or [0.0] * len(segments)
            post_pauses = post_pauses or [0.0] * len(segments)
            for i, seg_bytes in enumerate(segments):
                if i == 0:
                    silence_dur = pre_pauses[i]
                else:
                    silence_dur = base_gap + pre_pauses[i] + post_pauses[i - 1]
                if silence_dur > 0:
                    silence_path = tmp_path / f"sil_pre_{i:04d}.wav"
                    _generate_silence(silence_dur, sample_rate, silence_path, channels=channels)
                    all_files.append(silence_path)
                seg_path = tmp_path / f"seg_{i:04d}.{output_format}"
                seg_path.write_bytes(seg_bytes)
                all_files.append(seg_path)
            # Append silence after the last segment if post_pause is set
            if post_pauses and post_pauses[-1] > 0:
                silence_path = tmp_path / f"sil_post_{len(segments) - 1:04d}.wav"
                _generate_silence(post_pauses[-1], sample_rate, silence_path, channels=channels)
                all_files.append(silence_path)
        else:
            gaps = gaps or [0.0] * len(segments)
            for i, seg_bytes in enumerate(segments):
                if gaps[i] > 0:
                    silence_path = tmp_path / f"sil_{i:04d}.wav"
                    _generate_silence(gaps[i], sample_rate, silence_path, channels=channels)
                    all_files.append(silence_path)
                seg_path = tmp_path / f"seg_{i:04d}.{output_format}"
                seg_path.write_bytes(seg_bytes)
                all_files.append(seg_path)

        list_file = tmp_path / "concat_list.txt"
        list_file.write_text(
            "\n".join(f"file '{f.name}'" for f in all_files),
            encoding="utf-8",
        )

        output_path = tmp_path / f"output.{output_format}"
        cmd = [
            _FFMPEG_PATH,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        return output_path.read_bytes()


def _engine_pause_settings(engine: Any) -> PauseSettings:
    """Pause settings configured for *engine* (natural defaults otherwise)."""
    performance = getattr(getattr(engine, "config", None), "performance", None)
    pauses = getattr(performance, "pauses", None)
    return pauses if isinstance(pauses, PauseSettings) else PauseSettings()


def _read_wav_float(data: bytes) -> tuple[np.ndarray, int] | None:
    """Decode WAV bytes to a float32 (frames, channels) array."""
    try:
        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception:
        return None
    if audio.size == 0 or rate <= 0:
        return None
    return audio, int(rate)


def _trim_silence_array(
    audio: np.ndarray,
    rate: int,
    threshold_db: float = -45.0,
    keep_ms: int = 30,
) -> np.ndarray:
    """Drop leading/trailing silence but keep a short natural margin.

    Engines pad each sentence with silence; keeping that pad would double up
    with the planned pause.  The threshold is relative to the clip peak so
    quiet recordings still trim correctly.  All-silent clips are returned
    unchanged.
    """
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-6:
        return audio
    threshold = peak * (10.0 ** (threshold_db / 20.0))
    envelope = np.max(np.abs(audio), axis=1)
    loud = np.flatnonzero(envelope >= threshold)
    if loud.size == 0:
        return audio
    keep = int(rate * max(0, keep_ms) / 1000.0)
    start = max(0, int(loud[0]) - keep)
    end = min(audio.shape[0], int(loud[-1]) + 1 + keep)
    if start == 0 and end == audio.shape[0]:
        return audio
    return audio[start:end]


def _trim_wav_silence(
    data: bytes,
    threshold_db: float = -45.0,
    keep_ms: int = 30,
) -> bytes:
    """Trim leading/trailing silence from WAV bytes (non-WAV passthrough)."""
    parsed = _read_wav_float(data)
    if parsed is None:
        return data
    audio, rate = parsed
    trimmed = _trim_silence_array(audio, rate, threshold_db, keep_ms)
    if trimmed.shape == audio.shape:
        return data
    buffer = io.BytesIO()
    sf.write(buffer, trimmed, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _resample_array(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or src_rate <= 0 or dst_rate <= 0 or audio.shape[0] < 2:
        return audio
    new_length = max(1, int(round(audio.shape[0] * dst_rate / src_rate)))
    old_positions = np.linspace(0.0, 1.0, audio.shape[0])
    new_positions = np.linspace(0.0, 1.0, new_length)
    channels = [np.interp(new_positions, old_positions, audio[:, c]) for c in range(audio.shape[1])]
    return np.stack(channels, axis=1).astype(np.float32)


def _match_channels(audio: np.ndarray, channels: int) -> np.ndarray:
    if audio.shape[1] == channels:
        return audio
    if audio.shape[1] < channels:
        return np.repeat(audio, channels, axis=1)
    return np.repeat(audio.mean(axis=1, keepdims=True), channels, axis=1)


def _convert_audio_bytes(data: bytes, output_format: str) -> bytes:
    """Convert WAV bytes to *output_format* with ffmpeg."""
    if output_format == "wav":
        return data
    with tempfile.TemporaryDirectory() as tmpdir:
        source = Path(tmpdir) / "source.wav"
        target = Path(tmpdir) / f"target.{output_format}"
        source.write_bytes(data)
        subprocess.run(
            [_FFMPEG_PATH, "-y", "-i", str(source), str(target)],
            check=True,
            capture_output=True,
        )
        return target.read_bytes()


MIN_SPEED = 0.5
MAX_SPEED = 2.0


def _normalize_speed(speed: Any) -> float:
    try:
        value = float(speed)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value) or value <= 0:
        return 1.0
    return max(MIN_SPEED, min(value, MAX_SPEED))


def _speed_filters(speed: float) -> str:
    """atempo filter chain covering the full 0.5–2.0× range."""
    factors: list[float] = []
    remaining = speed
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={factor:.6f}" for factor in factors)


def _apply_speed_bytes(data: bytes, output_format: str, speed: float) -> bytes:
    """Change pace without shifting pitch (ffmpeg atempo)."""
    speed = _normalize_speed(speed)
    if abs(speed - 1.0) < 1e-3:
        return data
    with tempfile.TemporaryDirectory() as tmpdir:
        source = Path(tmpdir) / "source.wav"
        target = Path(tmpdir) / f"target.{output_format}"
        source.write_bytes(data)
        subprocess.run(
            [
                _FFMPEG_PATH, "-y", "-i", str(source),
                "-filter:a", _speed_filters(speed), str(target),
            ],
            check=True,
            capture_output=True,
        )
        return target.read_bytes()


def _generate_beat(
    engine: BaseEngine,
    text: str,
    voice: Optional[str],
    output_format: str,
    instructions: Optional[str],
    speed: float,
    native_speed: bool,
) -> GenerationResult:
    """One engine call, passing *speed* natively when the engine understands it."""
    if native_speed and abs(speed - 1.0) > 1e-3:
        return engine.generate_single(
            text=text,
            voice=voice,
            output_format=output_format,
            instructions=instructions,
            speed=speed,
        )
    return engine.generate_single(
        text=text,
        voice=voice,
        output_format=output_format,
        instructions=instructions,
    )


def _scaled_single_result(
    engine: BaseEngine,
    text: str,
    voice: Optional[str],
    output_format: str,
    instructions: Optional[str],
    speed: float,
    native_speed: bool,
) -> GenerationResult:
    """Synthesize one unit and time-stretch it when speed is not native."""
    result = _generate_beat(engine, text, voice, output_format, instructions, speed, native_speed)
    if native_speed or abs(speed - 1.0) < 1e-3:
        return result
    audio = _apply_speed_bytes(result.audio_bytes, result.output_format, speed)
    return GenerationResult(
        audio_bytes=audio,
        output_format=result.output_format,
        generation_seconds=result.generation_seconds,
        duration_seconds=result.duration_seconds / speed,
        resolved_speakers=result.resolved_speakers,
        segment_count=result.segment_count,
    )


def generate_single_with_pauses(
    engine: BaseEngine,
    text: str,
    voice: Optional[str],
    output_format: str = "wav",
    instructions: Optional[str] = None,
    pause_settings: Optional[PauseSettings] = None,
    speed: float = 1.0,
) -> GenerationResult:
    """Synthesize whole sentences, then insert pauses at inner punctuation.

    Splitting at every comma gives clean pauses but hands the model only one
    clause at a time; every clause then ends like a standalone sentence and
    the intonation flattens.  Instead we keep each sentence in one engine call
    (the model sees the full context) and add the planned silence afterwards
    (:mod:`tts_service.pause_align`), snapped to a syllable valley.

    *speed* is forwarded to engines that support it natively (IndexTTS via
    yovoice); other engines get a pitch-preserving ffmpeg time-stretch.
    A single sentence without inner punctuation (or ``style == "fixed"``)
    falls back to one plain call.
    """
    settings = pause_settings or _engine_pause_settings(engine)
    speed = _normalize_speed(speed)
    native_speed = bool(getattr(engine, "supports_speed", False))
    if (
        getattr(settings, "style", "natural") == "fixed"
        or not getattr(engine, "split_sentences_for_pauses", True)
    ):
        sentences = [text]
    else:
        sentences = split_sentences(text)
    if not sentences:
        return _scaled_single_result(
            engine, text, voice, output_format, instructions, speed, native_speed,
        )
    if len(sentences) == 1 and not has_inner_pause(sentences[0], settings):
        return _scaled_single_result(
            engine,
            sentences[0],
            voice,
            output_format,
            instructions,
            speed,
            native_speed,
        )

    audio_parts: list[bytes] = []
    total_gen_seconds = 0.0
    all_resolutions: list[SpeakerResolution] = []
    seen_speakers: set[str] = set()
    for sentence in sentences:
        result = _generate_beat(
            engine, sentence, voice, "wav", instructions, speed, native_speed,
        )
        part = result.audio_bytes
        if not native_speed and abs(speed - 1.0) > 1e-3:
            part = _apply_speed_bytes(part, "wav", speed)
        part = _insert_inner_pauses(
            part, sentence, settings, seed=voice or text,
            salt=len(audio_parts), speed=speed,
        )
        audio_parts.append(part)
        total_gen_seconds += result.generation_seconds
        for spk in result.resolved_speakers:
            if spk.resolved_voice not in seen_speakers:
                seen_speakers.add(spk.resolved_voice)
                all_resolutions.append(spk)

    gaps = intra_pauses(sentences, settings, seed=voice or text)

    # Assemble in memory so planned pauses stay sample-accurate.
    parsed = [_read_wav_float(part) for part in audio_parts]
    if all(item is not None for item in parsed):
        clips = [item for item in parsed if item is not None]
        target_rate = clips[0][1]
        target_channels = max(clip[0].shape[1] for clip in clips)
        pieces: list[np.ndarray] = []
        for index, (audio, rate) in enumerate(clips):
            audio = _match_channels(_trim_silence_array(audio, rate), target_channels)
            audio = _resample_array(audio, rate, target_rate)
            if index > 0 and gaps[index] > 0:
                pieces.append(np.zeros(
                    (int(round(gaps[index] * target_rate)), target_channels),
                    dtype=np.float32,
                ))
            pieces.append(audio)
        assembled = np.concatenate(pieces, axis=0)
        buffer = io.BytesIO()
        sf.write(buffer, assembled, target_rate, format="WAV", subtype="PCM_16")
        wav_bytes = buffer.getvalue()
        duration_seconds = assembled.shape[0] / float(target_rate)
    else:
        # Some engine returned something soundfile cannot decode: let ffmpeg
        # handle the join and still honor the planned pauses.
        wav_bytes = _concatenate_audio_segments(audio_parts, "wav", gaps=gaps)
        duration_seconds = sum(
            beat_duration for beat_duration in (
                _wav_duration_from_bytes(part) for part in audio_parts
            )
        ) + sum(gaps)

    final_audio = _convert_audio_bytes(wav_bytes, output_format)
    return GenerationResult(
        audio_bytes=final_audio,
        output_format=output_format,
        generation_seconds=total_gen_seconds,
        duration_seconds=duration_seconds,
        resolved_speakers=all_resolutions,
        segment_count=len(sentences),
    )


def _insert_inner_pauses(
    part: bytes,
    sentence: str,
    settings: PauseSettings,
    seed: object = 0,
    salt: object = 0,
    speed: float = 1.0,
) -> bytes:
    """Add the planned inner-punctuation silence to one sentence clip."""
    parsed = _read_wav_float(part)
    if parsed is None:
        return part
    audio, rate = parsed
    audio = _trim_silence_array(audio, rate)
    audio, inserted = insert_inner_pauses(
        audio, rate, sentence, settings, seed=seed, salt=salt, speed=speed,
    )
    if not inserted:
        return part
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _wav_duration_from_bytes(data: bytes) -> float:
    try:
        info = sf.info(io.BytesIO(data))
        return info.frames / float(info.samplerate or 1)
    except Exception:
        return 0.0


def _apply_spatial_jitter(audio: np.ndarray, sr: int) -> np.ndarray:
    """Apply very slow complementary gain modulation to L/R channels.

    Simulates a speaker's head subtly turning left/right while talking.
    Frequency ~0.15 Hz (6.7 s per cycle), depth ±3% (about ±0.5 dB).
    This is inaudible as an "effect" but adds a gentle sense of movement.
    """
    if audio.ndim == 1:
        audio = np.column_stack([audio, audio])
    elif audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)

    t = np.arange(len(audio)) / sr
    freq = 0.15  # ~6.7 seconds per full cycle
    depth = 0.03  # ±3% — barely perceptible, no quality loss

    left_gain = 1.0 + depth * np.sin(2 * math.pi * freq * t)
    right_gain = 1.0 - depth * np.sin(2 * math.pi * freq * t)

    audio[:, 0] *= left_gain
    audio[:, 1] *= right_gain
    return audio


def _apply_audio_effects(
    audio_bytes: bytes,
    output_format: str,
    stereo: bool = False,
    spatial_jitter: bool = False,
) -> tuple[bytes, float]:
    """Apply stereo conversion and spatial jitter.

    Stereo + spatial jitter are done in numpy (lossless quality).

    Returns (audio_bytes, duration_seconds).
    """
    if not stereo and not spatial_jitter:
        info = sf.info(io.BytesIO(audio_bytes))
        return audio_bytes, info.duration

    audio, sr = sf.read(io.BytesIO(audio_bytes))
    if audio.ndim == 1:
        audio = np.column_stack([audio, audio])
    elif audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)

    if spatial_jitter:
        audio = _apply_spatial_jitter(audio, sr)

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    buf.seek(0)
    audio_bytes = buf.read()

    if output_format != "wav":
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            input_path = tmp_path / "input.wav"
            input_path.write_bytes(audio_bytes)
            output_path = tmp_path / f"output.{output_format}"
            cmd = [
                _FFMPEG_PATH, "-y",
                "-i", str(input_path),
                str(output_path),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            audio_bytes = output_path.read_bytes()

    info = sf.info(io.BytesIO(audio_bytes))
    return audio_bytes, info.duration


def create_engine(config, sample_manager) -> BaseEngine:
    """Factory for the configured TTS provider."""
    provider = getattr(config.model, "tts_provider", "")
    if provider == "minimax":
        from .minimax import MiniMaxEngine
        return MiniMaxEngine(config, sample_manager)
    if provider == "omnivoice":
        from .omnivoice import OmniVoiceRemoteEngine
        return OmniVoiceRemoteEngine(config, sample_manager)
    if provider == "yovoice":
        from .yovoice_remote import YovoiceRemoteEngine
        return YovoiceRemoteEngine(config, sample_manager)
    if provider == "fish":
        from .fish_drama import FishDramaRemoteEngine
        return FishDramaRemoteEngine(config, sample_manager)
    if provider == "local":
        from .local_vibevoice import LocalVibeVoiceEngine
        return LocalVibeVoiceEngine(config, sample_manager)
    if provider == "qwen" or getattr(config.model, "use_remote_qwen", False):
        from .qwen_remote import QwenRemoteEngine
        return QwenRemoteEngine(config, sample_manager)
    from .local_vibevoice import LocalVibeVoiceEngine
    return LocalVibeVoiceEngine(config, sample_manager)
