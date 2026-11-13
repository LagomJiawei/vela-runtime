"""Session model."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

SCHEMA_VERSION = 1


class SessionMode(StrEnum):
    """How a session is used: interactive chat versus one-shot run."""
    CHAT = "chat"
    ONE_SHOT = "one_shot"


class SessionStatus(StrEnum):
    """Lifecycle state of a session."""
    ACTIVE = "active"
    WAITING = "waiting"
    CLOSED = "closed"


@dataclass(slots=True)
class Session:
    """A conversation container.

    ``message_count`` and ``last_run_id`` are denormalised into ``meta.json`` and
    the SQLite index so that listing sessions never has to read transcripts.
    """

    id: str
    created_at: str
    updated_at: str
    mode: str = SessionMode.CHAT
    status: str = SessionStatus.ACTIVE
    title: str = ""
    cwd: str = ""
    message_count: int = 0
    last_run_id: str | None = None
    run_ids: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "mode": str(self.mode),
            "status": str(self.status),
            "title": self.title,
            "cwd": self.cwd,
            "message_count": self.message_count,
            "last_run_id": self.last_run_id,
            "run_ids": list(self.run_ids),
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Session:
        return cls(
            id=str(data["id"]),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            mode=str(data.get("mode", SessionMode.CHAT)),
            status=str(data.get("status", SessionStatus.ACTIVE)),
            title=str(data.get("title", "")),
            cwd=str(data.get("cwd", "")),
            message_count=int(data.get("message_count", 0)),
            last_run_id=(
                str(data["last_run_id"]) if data.get("last_run_id") is not None else None
            ),
            run_ids=[str(run_id) for run_id in data.get("run_ids", [])],
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )

    def is_closed(self) -> bool:
        return self.status == SessionStatus.CLOSED


__all__ = ["SCHEMA_VERSION", "Session", "SessionMode", "SessionStatus"]
