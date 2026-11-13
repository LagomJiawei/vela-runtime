"""Daemon client.

One connection per client, one request in flight at a time.  Streaming frames
(``event``) are handed to a callback as they arrive; the call returns when the
final ``result``/``error`` frame for its id shows up.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from typing import Any

from vela.daemon.protocol import (
    DaemonError,
    DaemonState,
    decode,
    encode,
)

EventCallback = Callable[[dict[str, Any]], None]


class DaemonClient:
    """One-request-at-a-time client for the resident service."""
    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        token: str,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._token = token

    @classmethod
    async def connect(
        cls, state: DaemonState, *, timeout_s: float = 10.0
    ) -> DaemonClient:
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(state.host, state.port), timeout=timeout_s
            )
        except (OSError, TimeoutError) as exc:
            raise DaemonError(
                f"cannot reach daemon at {state.host}:{state.port}: {exc}"
            ) from exc
        return cls(reader, writer, state.token)

    async def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        on_event: EventCallback | None = None,
        timeout_s: float = 900.0,
    ) -> dict[str, Any]:
        """Send one request, forwarding stream frames until the final reply."""
        request_id = uuid.uuid4().hex
        payload = {
            "id": request_id,
            "method": method,
            "params": {**(params or {}), "token": self._token},
        }
        self._writer.write(encode(payload))
        await self._writer.drain()

        async def _await_response() -> dict[str, Any]:
            while True:
                line = await self._reader.readline()
                if not line:
                    raise DaemonError("daemon closed the connection")
                frame = decode(line)
                if str(frame.get("id")) != request_id:
                    continue
                if "event" in frame:
                    if on_event is not None:
                        on_event(dict(frame["event"]))
                    continue
                if frame.get("ok"):
                    result = frame.get("result")
                    return dict(result) if isinstance(result, dict) else {"value": result}
                error = frame.get("error") or {}
                raise DaemonError(
                    str(error.get("message", "daemon error")),
                    code=int(error.get("code", 5000)),
                )

        try:
            return await asyncio.wait_for(_await_response(), timeout=timeout_s)
        except TimeoutError as exc:
            raise DaemonError(f"{method} timed out after {timeout_s:.0f}s") from exc

    async def close(self) -> None:
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except Exception:  # pragma: no cover - already closed
            pass

    async def __aenter__(self) -> DaemonClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()


__all__ = ["DaemonClient", "EventCallback"]
