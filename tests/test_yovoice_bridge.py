"""草稿还原成作品字段：重点覆盖「界面选中的音色」是否落到段的 speaker。"""

from __future__ import annotations

import unittest

from tts_service.yovoice_bridge import draft_to_project


def _draft(**overrides):
    draft = {
        "id": "p1",
        "title": "测试",
        "text": "",
        "voiceId": None,
        "subtitles": {"speakers": [], "cues": []},
    }
    draft.update(overrides)
    return draft


def _cue(speaker_id: str, text: str = "第一句。", **overrides):
    cue = {"id": f"cue-{speaker_id}", "speakerId": speaker_id, "start": 0.0, "end": 1.0, "text": text}
    cue.update(overrides)
    return cue


class DraftToProjectVoiceTests(unittest.TestCase):
    def test_speaker_picked_voice_wins_over_role_name(self):
        draft = _draft(
            subtitles={
                "speakers": [{"id": "spk-1", "sourceName": "女生", "settings": {"voiceId": "Elyn.normal"}}],
                "cues": [_cue("spk-1")],
            }
        )
        project = draft_to_project(draft)
        self.assertEqual(project["segments"][0]["speaker"], "Elyn.normal")

    def test_empty_role_name_falls_back_to_picked_voice(self):
        draft = _draft(
            subtitles={
                "speakers": [{"id": "spk-1", "sourceName": "", "settings": {"voiceId": "Elyn.normal"}}],
                "cues": [_cue("spk-1")],
            }
        )
        project = draft_to_project(draft)
        self.assertEqual(project["segments"][0]["speaker"], "Elyn.normal")

    def test_role_name_is_used_when_no_voice_is_picked(self):
        draft = _draft(
            subtitles={
                "speakers": [{"id": "spk-1", "sourceName": "Aaron", "settings": {"voiceId": None}}],
                "cues": [_cue("spk-1")],
            }
        )
        project = draft_to_project(draft)
        self.assertEqual(project["segments"][0]["speaker"], "Aaron")

    def test_untagged_text_uses_draft_level_voice(self):
        draft = _draft(text="今天天气不错。", voiceId="Elyn.normal")
        project = draft_to_project(draft)
        self.assertTrue(project["segments"])
        self.assertTrue(all(segment["speaker"] == "Elyn.normal" for segment in project["segments"]))

    def test_tagged_text_keeps_its_own_speaker(self):
        draft = _draft(text="Elyn: 你好。\nAaron: 你好。", voiceId="aaron.exa")
        project = draft_to_project(draft)
        self.assertEqual([segment["speaker"] for segment in project["segments"]], ["Elyn", "Aaron"])

    def test_cue_performance_voice_overrides_speaker(self):
        draft = _draft(
            subtitles={
                "speakers": [{"id": "spk-1", "sourceName": "旁白", "settings": {"voiceId": "Aaron.normal"}}],
                "cues": [_cue("spk-1", performance={"id": "perf-1", "name": "激动", "settings": {"voiceId": "aaron.excited"}})],
            }
        )
        project = draft_to_project(draft)
        self.assertEqual(project["segments"][0]["speaker"], "aaron.excited")

    def test_cue_voice_matches_speaker_name_round_trip(self):
        """speaker 落库后重建草稿，界面应看到同一个音色。"""
        draft = _draft(
            subtitles={
                "speakers": [{"id": "spk-1", "sourceName": "", "settings": {"voiceId": "Elyn.normal"}}],
                "cues": [_cue("spk-1")],
            }
        )
        project = draft_to_project(draft)
        rebuilt = _speaker_voice_of(project["segments"][0]["speaker"])
        self.assertEqual(rebuilt, "Elyn.normal")


def _speaker_voice_of(name: str) -> str:
    from tts_service.yovoice_bridge import _speaker_voice

    return _speaker_voice({"sourceName": name, "settings": {"voiceId": name}})


if __name__ == "__main__":
    unittest.main()
