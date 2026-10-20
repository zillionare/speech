"""音乐作品存储：原样保存音乐草稿与它生成的各个版本。

播客作品用 `PodcastProject`（分段、说话人）描述配音，装不下音乐草稿的
`kind` / `lyrics` / `modelOptions` 等字段，所以音乐单独存一份。界面读的
`draft` 与 `Generation` 都从这里出，音频文件直接放在 outputs 目录下。
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


class MusicManager:
    """管理音乐草稿（kind=music）与其生成版本的持久化。"""

    def __init__(self, drafts_dir: Path, outputs_dir: Path):
        self.drafts_dir = Path(drafts_dir)
        self.outputs_dir = Path(outputs_dir)
        self.drafts_dir.mkdir(parents=True, exist_ok=True)

    # ── 草稿 ────────────────────────────────────────────────

    def save_draft(self, draft: dict[str, Any]) -> dict[str, Any]:
        draft = dict(draft)
        record = self._read(self._path(str(draft.get("id") or "")))
        now = datetime.now().isoformat()
        draft["createdAt"] = draft.get("createdAt") or record.get("draft", {}).get("createdAt") or now
        draft["updatedAt"] = now
        record["id"] = draft["id"]
        record["draft"] = draft
        record.setdefault("generations", [])
        self._write(record)
        return draft

    def list_drafts(self) -> list[dict[str, Any]]:
        drafts = []
        for path in sorted(self.drafts_dir.glob("*.json")):
            draft = self._read(path).get("draft")
            if isinstance(draft, dict) and draft.get("id"):
                drafts.append(draft)
        return drafts

    def delete_draft(self, draft_id: str) -> list[str]:
        """删除草稿及其版本记录，返回需要清理的音频文件名。"""
        if not draft_id:
            return []
        path = self._path(draft_id)
        record = self._read(path)
        filenames = [
            str(item.get("fileName"))
            for item in record.get("generations") or []
            if isinstance(item, dict) and item.get("fileName")
        ]
        path.unlink(missing_ok=True)
        return filenames

    # ── 生成版本 ────────────────────────────────────────────

    def list_generations(self) -> list[dict[str, Any]]:
        generations = []
        for path in sorted(self.drafts_dir.glob("*.json")):
            for item in self._read(path).get("generations") or []:
                if isinstance(item, dict):
                    generations.append(item)
        return generations

    def append_generation(self, draft_id: str, generation: dict[str, Any]) -> None:
        record = self._read(self._path(draft_id))
        record["id"] = draft_id
        record.setdefault("draft", {})
        record.setdefault("generations", []).append(generation)
        self._write(record)

    def generation(self, generation_id: str) -> Optional[dict[str, Any]]:
        for path in self.drafts_dir.glob("*.json"):
            for item in self._read(path).get("generations") or []:
                if isinstance(item, dict) and item.get("id") == generation_id:
                    return item
        return None

    def update_generation(self, generation_id: str, **fields: Any) -> bool:
        for path in self.drafts_dir.glob("*.json"):
            record = self._read(path)
            hit = False
            for item in record.get("generations") or []:
                if isinstance(item, dict) and item.get("id") == generation_id:
                    item.update(fields)
                    hit = True
            if hit:
                self._write(record)
                return True
        return False

    def delete_generation(self, generation_id: str) -> Optional[str]:
        """删除一个版本，返回它的音频文件名（不存在时返回 None）。"""
        for path in self.drafts_dir.glob("*.json"):
            record = self._read(path)
            kept, removed = [], None
            for item in record.get("generations") or []:
                if isinstance(item, dict) and item.get("id") == generation_id:
                    removed = item
                else:
                    kept.append(item)
            if removed is not None:
                record["generations"] = kept
                self._write(record)
                return str(removed.get("fileName") or "")
        return None

    def new_audio_filename(self) -> str:
        return f"music-{uuid.uuid4().hex}.wav"

    def audio_path(self, filename: str) -> Path:
        return self.outputs_dir / filename

    # ── 内部 ────────────────────────────────────────────────

    def _path(self, draft_id: str) -> Path:
        return self.drafts_dir / f"{draft_id}.json"

    def _read(self, path: Path) -> dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, record: dict[str, Any]) -> None:
        draft_id = str(record.get("id") or "")
        if not draft_id:
            return
        record["updatedAt"] = datetime.now().isoformat()
        self._path(draft_id).write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
