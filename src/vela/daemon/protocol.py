"""Daemon wire protocol: newline-delimited JSON over TCP loopback.

Every request carries the token read from the state file.  That is not a
replacement for OS-level access control — loopback plus a file only the owner
can read is the boundary — but it stops any local process that finds the port
from driving the agent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vela.errors import VelaError

STATE_VERSION = 1

#: Application-level error codes (HTTP-like, but this is not HTTP).
UNAUTHORIZED = 4001
INVALID_REQUEST = 4002
NOT_FOUND = 4004
CONFLICT = 4009
INTERNAL = 5000


class DaemonError(VelaError):
    """Transport or protocol failure carrying an application error code."""
    def __init__(self, message: str, *, code: int = INTERNAL) -> None:
        super().__init__(message)
        self.code = code


@dataclass(slots=True)
class DaemonRequest:
    """One request frame; ``id`` correlates the reply and stream events."""
    method: str
    params: dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "method": self.method, "params": self.params}


@dataclass(slots=True)
class DaemonState:
    """Published binding: host, port, token and pid, written by the server."""
    host: str
    port: int
    token: str
    pid: int
    started_at: str
    version: int = STATE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "host": self.host,
            "port": self.port,
            "token": self.token,
            "pid": self.pid,
            "started_at": self.started_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DaemonState:
        if int(data.get("version", 0)) != STATE_VERSION:
            raise DaemonError(
                f"unsupported daemon state version: {data.get('version')}", code=INVALID_REQUEST
            )
        return cls(
            host=str(data["host"]),
            port=int(data["port"]),
            token=str(data["token"]),
            pid=int(data.get("pid", 0)),
            started_at=str(data.get("started_at", "")),
        )


def encode(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def decode(line: bytes | str) -> dict[str, Any]:
    """Parse one frame, mapping malformed input to a protocol error."""
    text = line.decode("utf-8") if isinstance(line, bytes) else line
    text = text.strip()
    if not text:
        raise DaemonError("empty request", code=INVALID_REQUEST)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DaemonError(f"malformed JSON: {exc}", code=INVALID_REQUEST) from exc
    if not isinstance(parsed, dict):
        raise DaemonError("request must be a JSON object", code=INVALID_REQUEST)
    return parsed


def ok(request_id: str, result: dict[str, Any]) -> dict[str, Any]:
    return {"id": request_id, "ok": True, "result": result}


def error(request_id: str, exc: DaemonError) -> dict[str, Any]:
    return {
        "id": request_id,
        "ok": False,
        "error": {"code": exc.code, "message": str(exc)},
    }


def event(request_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """A streaming frame belonging to ``request_id`` but not its final answer."""
    return {"id": request_id, "event": payload}


def write_state(path: Path, state: DaemonState) -> None:
    """Publish the binding atomically so clients never read a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
    try:  # best effort on Windows, meaningful on POSIX
        path.chmod(0o600)
    except OSError:  # pragma: no cover - platform dependent
        pass


def read_state(path: Path) -> DaemonState:
    """Read the published binding, with actionable errors when absent."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DaemonError(
            f"no daemon state at {path}; start one with 'vela serve'", code=NOT_FOUND
        ) from exc
    except json.JSONDecodeError as exc:
        raise DaemonError(f"corrupt daemon state at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DaemonError(f"corrupt daemon state at {path}")
    return DaemonState.from_dict(payload)


def clear_state(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


__all__ = [
    "CONFLICT",
    "DaemonError",
    "DaemonRequest",
    "DaemonState",
    "INTERNAL",
    "INVALID_REQUEST",
    "NOT_FOUND",
    "STATE_VERSION",
    "UNAUTHORIZED",
    "clear_state",
    "decode",
    "encode",
    "error",
    "event",
    "ok",
    "read_state",
    "write_state",
]
