"""JSONL trace writer.

The writer is intentionally boring: one record per line, appended with a lock so
that concurrent tool executions cannot interleave partial lines.  It is safe to
attach to any bus and it silently disables itself if the file cannot be opened —
losing a trace must never abort a run.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from vela.events.bus import EventBus
from vela.events.models import Event, LlmToken
from vela.util.jsonl import append_jsonl

logger = logging.getLogger(__name__)


class JsonlTraceWriter:
    """Append every published event to a JSONL file."""

    def __init__(
        self,
        path: Path,
        *,
        include_tokens: bool = False,
        fsync: bool = False,
    ) -> None:
        self._path = path
        self._include_tokens = include_tokens
        self._fsync = fsync
        self._lock = asyncio.Lock()
        self._closed = False

    async def __aenter__(self) -> JsonlTraceWriter:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self._closed = True

    def attach(self, bus: EventBus) -> None:
        bus.subscribe(self.handle)

    async def handle(self, event: Event) -> None:
        """Append the event to the JSONL trace."""
        if self._closed:
            return
        if isinstance(event, LlmToken) and not self._include_tokens:
            return
        async with self._lock:
            try:
                append_jsonl(self._path, event.to_record(), fsync=self._fsync)
            except OSError:
                logger.exception("trace write failed path=%s — detaching", self._path)
                self._closed = True


def read_trace(path: Path) -> list[dict[str, object]]:
    """Read a trace file back for the ``vela trace`` command."""
    from vela.util.jsonl import read_jsonl

    return read_jsonl(path)
