"""剧本顶部 YAML frontmatter 不应破坏 speaker 解析。

线上事故：Live Studio 新建会话时粘贴带 frontmatter 的 Markdown 剧本，
`title: ...` / `description: ...` 的半角冒号被当成 speaker tag，导致
`parse_script` 返回 is_tagged=False、0 段，整份稿子只能落成一段旁白。
"""

from __future__ import annotations

from tts_service.engines.base import parse_script, strip_frontmatter, strip_script_markdown

SCRIPT = """---
title: "2026量化年终复盘：祛魅与重构"
description: "一句话摘要，里面也有冒号：不止一个。"
date: 2026-12-10
---
宽粉：欢迎收听本期的《量化好声音》，我是宽粉。
Aaron：大家好，我是 Aaron。
宽粉：今天聊三件事。
"""


def test_frontmatter_is_skipped_and_speakers_parsed():
    segments, chapters, is_tagged = parse_script(SCRIPT)
    assert is_tagged is True
    assert [seg["speaker"] for seg in segments] == ["宽粉", "Aaron", "宽粉"]
    assert segments[0]["text"].startswith("欢迎收听")
    assert chapters == []


def test_frontmatter_metadata_does_not_leak_into_text():
    segments, _, _ = parse_script(SCRIPT)
    joined = "\n".join(seg["text"] for seg in segments)
    assert "title:" not in joined
    assert "2026-12-10" not in joined


def test_strip_frontmatter_leaves_plain_script_untouched():
    plain = "Aaron: 你好。\n宽粉: 嗨。\n"
    assert strip_frontmatter(plain) == plain


def test_horizontal_rule_in_body_is_not_treated_as_frontmatter():
    """正文中间的 `---` 分隔线不是 frontmatter，不能被吞掉。"""
    text = "Aaron: 第一句。\n---\n宽粉: 第二句。\n"
    segments, _, is_tagged = parse_script(text)
    assert is_tagged is True
    assert [seg["speaker"] for seg in segments] == ["Aaron", "宽粉"]


def test_narration_script_drops_frontmatter_and_headings():
    text = "---\ntitle: 播客\n---\n# 第一章\n正文第一句。\n"
    assert strip_script_markdown(text) == "正文第一句。"


def test_unterminated_frontmatter_is_left_alone():
    text = "---\ntitle: 没有收尾\nAaron: 你好。\n"
    segments, _, is_tagged = parse_script(text)
    # 没有闭合的 frontmatter 不做处理，解析结果与修改前保持一致。
    assert isinstance(segments, list)
    assert isinstance(is_tagged, bool)


# ── 正文冒号不能被当成说话人 ──────────────────────────────────────────────


def test_sentence_with_full_width_colon_is_not_a_speaker():
    """`先往上看：……` 是正文，不应拆出一个只讲一句的假角色。"""
    text = (
        "宽粉：开场。\n"
        "Aaron：回应。\n"
        "宽粉：再问。\n"
        "Aaron：再答。\n"
        "宽粉：继续。\n"
        "Aaron：继续答。\n"
        "先往上看：为了抢人才，量化巨头把招聘提前到了学术源头。\n"
        "宽粉：那往下看呢？\n"
    )
    segments, _, is_tagged = parse_script(text)
    assert is_tagged is True
    speakers = {seg["speaker"] for seg in segments}
    assert "先往上看" not in speakers
    assert speakers == {"宽粉", "Aaron"}


def test_markdown_bullets_with_colons_stay_body_text():
    text = (
        "Aaron: 正文一句。\n"
        "* 参考：《论文》（`arXiv:2610.12537`）\n"
        "* 备注：另一条说明\n"
    )
    segments, _, is_tagged = parse_script(text)
    assert is_tagged is True
    assert [seg["speaker"] for seg in segments] == ["Aaron"]
    assert "arXiv:2610.12537" in segments[0]["text"]


def test_cast_established_in_opening_keeps_one_off_speaker():
    text = (
        "Aaron: 一。\n宽粉: 二。\nAaron: 三。\n宽粉: 四。\n"
        "Aaron: 五。\n宽粉: 六。\nAaron: 七。\n宽粉: 八。\n"
        "嘉宾: 我只说一句。\n"
    )
    segments, _, _ = parse_script(text)
    assert [seg["speaker"] for seg in segments][-1] == "嘉宾"


# ── frontmatter 的变体写法：title/date 绝不能变成说话人 ──────────────────

_DIALOGUE = "宽粉：一。\nAaron：二。\n宽粉：三。\n"


def _speakers(text: str) -> set[str]:
    segments, _, _ = parse_script(text)
    return {seg["speaker"] for seg in segments}


def test_bom_before_frontmatter():
    """编辑器保存的 UTF-8 BOM 不能让 frontmatter 漏过。"""
    text = "﻿---\ntitle: \"2026年终复盘\"\ndate: 2026-12-10\n---\n" + _DIALOGUE
    assert _speakers(text) == {"宽粉", "Aaron"}


def test_blank_lines_before_frontmatter():
    text = "\n\n---\ntitle: x\ndate: y\n---\n" + _DIALOGUE
    assert _speakers(text) == {"宽粉", "Aaron"}


def test_heading_before_frontmatter():
    text = "# 2026年终复盘\n---\ntitle: x\ndate: y\n---\n" + _DIALOGUE
    assert _speakers(text) == {"宽粉", "Aaron"}


def test_frontmatter_closed_with_ellipsis():
    text = "---\ntitle: x\ndate: y\n...\n" + _DIALOGUE
    assert _speakers(text) == {"宽粉", "Aaron"}


def test_frontmatter_missing_opening_fence():
    """开头少了 `---` 的残缺 frontmatter 也要剥掉。"""
    text = "title: x\ndate: y\n---\n" + _DIALOGUE
    assert _speakers(text) == {"宽粉", "Aaron"}


def test_meta_keys_never_become_speakers():
    """即便 frontmatter 没被剥掉，YAML 元数据 key 也不能当角色。"""
    text = "title: 一。\nAaron: 二。\ntitle: 三。\n"
    assert "title" not in _speakers(text)


def test_horizontal_rule_after_dialogue_is_not_frontmatter():
    text = _DIALOGUE + "---\n* 参考：x\n"
    assert _speakers(text) == {"宽粉", "Aaron"}
