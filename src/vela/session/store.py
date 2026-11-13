"""Filesystem session store.

Transcripts are append-only JSONL; metadata is written atomically.  Nothing here
holds state in memory, which is what makes ``resume`` work from a different
process: the store is the source of truth, the SQLite index is only an index.

Layout::

    <home>/sessions/<session-id>/
        meta.json          # atomic rewrite
        thread.jsonl       # append-only transcript
        notes.md           # durable facts saved by the agent
        runs/<run-id>/events.jsonl
        summary_<ts>.md    # produced by compaction
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from vela.session.model import Session
from vela.util.jsonl import append_jsonl, read_json, read_jsonl, write_json_atomic
from vela.util.time import now_iso

logger = logging.getLogger(__name__)

Message = dict[str, Any]


class SessionStore:
    """Path layout and atomic file operations for one session tree."""
    def __init__(self, root: Path) -> None:
        self._root = root.expanduser()

    @property
    def root(self) -> Path:
        return self._root

    def session_dir(self, session_id: str) -> Path:
        return self._root / session_id

    def exists(self, session_id: str) -> bool:
        return (self.session_dir(session_id) / "meta.json").exists()

    def ensure(self, session_id: str) -> Path:
        """Create the session directory tree."""
        directory = self.session_dir(session_id)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    # -- metadata ----------------------------------------------------------

    def write_meta(self, session: Session) -> None:
        self.ensure(session.id)
        write_json_atomic(self.session_dir(session.id) / "meta.json", session.to_dict())

    def read_meta(self, session_id: str) -> Session:
        """Read and validate the session metadata file."""
        payload = read_json(self.session_dir(session_id) / "meta.json")
        if not isinstance(payload, dict):
            raise ValueError(f"meta.json for {session_id} is not an object")
        return Session.from_dict(payload)

    def session_ids(self) -> list[str]:
        if not self._root.exists():
            return []
        return sorted(
            child.name
            for child in self._root.iterdir()
            if child.is_dir() and (child / "meta.json").exists()
        )

    # -- transcript --------------------------------------------------------

    def append_message(
        self,
        session_id: str,
        role: str,
        content: Any,
        *,
        run_id: str | None = None,
        fsync: bool = True,
    ) -> None:
        """Append one message to the transcript."""
        # Append-only by design: a crash can truncate the tail, but it cannot
        # corrupt turns that were already shown to the user.
        record: dict[str, Any] = {"ts": now_iso(), "role": role, "content": content}
        if run_id:
            record["run_id"] = run_id
        append_jsonl(self.session_dir(session_id) / "thread.jsonl", record, fsync=fsync)

    def append_messages(
        self, session_id: str, messages: list[Message], *, run_id: str | None = None
    ) -> int:
        """Append several messages in one write."""
        written = 0
        for message in messages:
            role = str(message.get("role", ""))
            if role not in ("user", "assistant"):
                logger.warning("skipping message with unsupported role %r", role)
                continue
            self.append_message(
                session_id, role, message.get("content", ""), run_id=run_id, fsync=False
            )
            written += 1
        return written

    def read_messages(self, session_id: str) -> list[Message]:
        """Read the transcript as provider-ready messages.

        A crash can leave a trailing assistant message whose ``tool_use`` blocks
        have no matching ``tool_result``.  Such a tail is trimmed, because
        replaying it produces an invalid request on every provider.
        """
        records = read_jsonl(self.session_dir(session_id) / "thread.jsonl")
        messages: list[Message] = []
        for record in records:
            role = record.get("role")
            if role not in ("user", "assistant"):
                continue
            messages.append({"role": role, "content": record.get("content", "")})
        return trim_orphan_tool_calls(messages)

    def count_messages(self, session_id: str) -> int:
        return len(read_jsonl(self.session_dir(session_id) / "thread.jsonl"))

    def replace_transcript(self, session_id: str, messages: list[Message]) -> None:
        """Rewrite the transcript after compaction, keeping a timestamped backup."""
        path = self.session_dir(session_id) / "thread.jsonl"
        if path.exists():
            backup = path.with_name(f"thread_{now_iso().replace(':', '')}.jsonl.bak")
            path.replace(backup)
        for message in messages:
            self.append_message(
                session_id, str(message["role"]), message.get("content", ""), fsync=False
            )

    def write_summary(self, session_id: str, text: str) -> Path:
        """Persist a compaction summary next to the transcript."""
        directory = self.ensure(session_id)
        path = directory / f"summary_{now_iso().replace(':', '')}.md"
        path.write_text(text, encoding="utf-8")
        return path

    # -- notes -------------------------------------------------------------

    def read_notes(self, session_id: str) -> str:
        path = self.session_dir(session_id) / "notes.md"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def append_note(self, session_id: str, content: str, category: str = "general") -> None:
        path = self.ensure(session_id) / "notes.md"
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"## {category} ({now_iso()})\n{content.strip()}\n\n")

    # -- runs --------------------------------------------------------------

    def run_dir(self, session_id: str, run_id: str) -> Path:
        """Directory holding one run's event log."""
        directory = self.session_dir(session_id) / "runs" / run_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory


def trim_orphan_tool_calls(messages: list[Message]) -> list[Message]:
    """Drop a trailing assistant message with unmatched ``tool_use`` blocks."""
    pending: set[str] = set()
    last_balanced = 0
    for index, message in enumerate(messages, start=1):
        content = message.get("content")
        if isinstance(content, list):
            if message.get("role") == "assistant":
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        pending.add(str(block.get("id", "")))
            elif message.get("role") == "user":
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        pending.discard(str(block.get("tool_use_id", "")))
        if not pending:
            last_balanced = index
    if pending:
        logger.warning("trimming %d unmatched tool_use block(s) from transcript", len(pending))
        return messages[:last_balanced]
    return messages


__all__ = ["SessionStore", "trim_orphan_tool_calls"]
