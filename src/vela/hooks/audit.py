"""Audit hook with a tamper-evident hash chain.

Every record includes ``prev_hash`` and ``hash`` where
``hash = sha256(prev_hash + canonical_json(record_without_hash))``.  Removing or
editing a line breaks the chain, which :func:`verify_audit_log` reports — an
audit trail that cannot detect its own truncation is not an audit trail.

The hook both consumes tool events (parameters and results) and subscribes to
blocking events, so a call refused by policy or by another hook still leaves a
record.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from vela.events.bus import EventBus
from vela.events.models import Event, HookInvoked, ToolBlocked
from vela.hooks.types import BaseHook, HookContext, HookEvent, HookOutcome
from vela.util.jsonl import append_jsonl, read_jsonl
from vela.util.redact import redact
from vela.util.time import now_iso

_PREVIEW_CHARS = 400


def _canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _digest(prev_hash: str, record: dict[str, Any]) -> str:
    payload = prev_hash + _canonical(record)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AuditHook(BaseHook):
    """Writes a hash-chained record for every decision and every call."""
    name = "audit"
    events = frozenset(
        {
            HookEvent.PRE_TOOL_USE,
            HookEvent.POST_TOOL_USE,
            HookEvent.TOOL_ERROR,
            HookEvent.RUN_START,
            HookEvent.RUN_END,
        }
    )
    priority = 10

    def __init__(self, path: Path, *, fsync: bool = False) -> None:
        self._path = path
        self._fsync = fsync
        self._lock = asyncio.Lock()
        self._seq = 0
        self._prev_hash = ""
        self._restore_chain()

    def _restore_chain(self) -> None:
        for record in read_jsonl(self._path):
            self._seq = int(record.get("seq", self._seq))
            self._prev_hash = str(record.get("hash", self._prev_hash))

    async def __call__(self, context: HookContext) -> HookOutcome | None:
        record: dict[str, Any] = {
            "event": str(context.event),
            "run_id": context.run_id,
            "session_id": context.session_id,
            "call_id": context.call_id,
            "tool": context.tool,
            "step": context.step,
        }
        if context.event is HookEvent.PRE_TOOL_USE:
            record["params"] = context.params
        if context.result is not None:
            record["result"] = {
                "is_error": context.result.is_error,
                "error_type": context.result.error_type,
                "preview": context.result.content[:_PREVIEW_CHARS],
            }
        if context.error:
            record["error"] = context.error[: _PREVIEW_CHARS * 2]
            record["error_class"] = context.error_class

        await self._write(record)
        return None

    def attach(self, bus: EventBus) -> None:
        """Record calls that never reached execution."""
        bus.subscribe(self._on_event, event_type=ToolBlocked)
        bus.subscribe(self._on_event, event_type=HookInvoked)

    async def _on_event(self, event: Event) -> None:
        if isinstance(event, ToolBlocked):
            await self._write(
                {
                    "event": "tool.blocked",
                    "run_id": event.run_id,
                    "call_id": event.call_id,
                    "tool": event.tool,
                    "stage": event.stage,
                    "reason": event.reason,
                }
            )
        elif isinstance(event, HookInvoked) and event.decision == "block":
            await self._write(
                {
                    "event": "hook.blocked",
                    "run_id": event.run_id,
                    "hook": event.hook,
                    "target_event": event.event,
                    "reason": event.reason,
                }
            )

    async def _write(self, record: dict[str, Any]) -> None:
        async with self._lock:
            self._seq += 1
            entry = {
                "seq": self._seq,
                "ts": now_iso(),
                **redact(record),
                "prev_hash": self._prev_hash,
            }
            entry["hash"] = _digest(self._prev_hash, entry)
            append_jsonl(self._path, entry, fsync=self._fsync)
            self._prev_hash = entry["hash"]


def verify_audit_log(path: Path) -> tuple[bool, int, int | None]:
    """Verify the hash chain.

    Returns ``(ok, record_count, first_bad_seq)``; ``first_bad_seq`` is ``None``
    when the chain is intact.
    """
    records = read_jsonl(path)
    prev = ""
    for index, record in enumerate(records, start=1):
        stored_hash = str(record.get("hash", ""))
        body = {key: value for key, value in record.items() if key != "hash"}
        if str(body.get("prev_hash", "")) != prev or _digest(prev, body) != stored_hash:
            return False, len(records), int(record.get("seq", index))
        prev = stored_hash
    return True, len(records), None


__all__ = ["AuditHook", "verify_audit_log"]
