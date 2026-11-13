"""Daemon server.

One TCP listener on loopback, one request/response frame per line.  Runs are
bounded by ``daemon.max_concurrent_runs`` and serialised per session, because two
concurrent runs on the same transcript would interleave into nonsense.

The server owns no protocol state beyond that: sessions live on disk, so a
restarted daemon can serve a session created before it started.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hmac
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vela import __version__
from vela.agent.runner import AgentRunner
from vela.daemon.protocol import (
    INTERNAL,
    NOT_FOUND,
    UNAUTHORIZED,
    DaemonError,
    DaemonState,
    decode,
    encode,
    error,
    event,
    ok,
    write_state,
)
from vela.session import SessionManager
from vela.util.time import now_iso

logger = logging.getLogger(__name__)

RunnerFactory = Callable[[int | None], AgentRunner]


class DaemonServer:
    """Loopback service: authenticated runs, session queries, streaming."""
    def __init__(
        self,
        runner_factory: RunnerFactory,
        *,
        token: str,
        host: str = "127.0.0.1",
        port: int = 0,
        max_concurrent_runs: int = 2,
        state_path: Path | None = None,
        sessions: SessionManager | None = None,
    ) -> None:
        self._runner_factory = runner_factory
        self._token = token
        self._host = host
        self._port = port
        self._state_path = state_path
        self._sessions_override = sessions
        self._server: asyncio.AbstractServer | None = None
        self._closing = asyncio.Event()
        self._slots = asyncio.Semaphore(max(1, max_concurrent_runs))
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._write_locks: dict[int, asyncio.Lock] = {}
        self._active = 0
        self._state: DaemonState | None = None

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> DaemonState:
        """Bind the listener, publish the state file and return the binding."""
        self._server = await asyncio.start_server(self._handle, self._host, self._port)
        socket = (self._server.sockets or [None])[0]
        if socket is None:  # pragma: no cover - cannot happen for TCP
            raise DaemonError("server started without a socket")
        bound_port = int(socket.getsockname()[1])
        self._state = DaemonState(
            host=self._host,
            port=bound_port,
            token=self._token,
            pid=os.getpid(),
            started_at=now_iso(),
        )
        if self._state_path is not None:
            write_state(self._state_path, self._state)
        logger.info("daemon listening on %s:%d", self._host, bound_port)
        return self._state

    @property
    def state(self) -> DaemonState | None:
        return self._state

    @property
    def port(self) -> int:
        return self._state.port if self._state else 0

    async def serve_forever(self) -> None:
        if self._server is None:
            raise DaemonError("start() must be called first")
        async with self._server:
            await self._closing.wait()

    async def stop(self) -> None:
        """Stop accepting connections and release the listener."""
        self._closing.set()
        server = self._server
        if server is not None:
            server.close()
            with contextlib.suppress(Exception):
                await server.wait_closed()

    # -- connection handling -----------------------------------------------

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Serve one connection: decode, authorise, dispatch, reply."""
        lock = asyncio.Lock()
        self._write_locks[id(writer)] = lock
        try:
            while True:
                line = await reader.readline()
                if not line:
                    return
                try:
                    message = decode(line)
                except DaemonError as exc:
                    await self._send(writer, error("", exc))
                    continue
                await self._process(message, writer)
        except (ConnectionResetError, asyncio.IncompleteReadError):
            return
        finally:
            self._write_locks.pop(id(writer), None)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _process(
        self, message: dict[str, Any], writer: asyncio.StreamWriter
    ) -> None:
        """Authenticate one frame and turn exceptions into error replies."""
        request_id = str(message.get("id") or "")
        method = message.get("method")
        params = message.get("params") or {}
        if not isinstance(method, str) or not isinstance(params, dict):
            await self._send(writer, error(request_id, DaemonError("invalid request")))
            return

        try:
            token = str(params.get("token") or "")
            if not hmac.compare_digest(token, self._token):
                raise DaemonError("invalid or missing token", code=UNAUTHORIZED)
            result = await self._dispatch(method, params, request_id, writer)
            await self._send(writer, ok(request_id, result))
        except DaemonError as exc:
            await self._send(writer, error(request_id, exc))
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("daemon request %s failed", method)
            await self._send(writer, error(request_id, DaemonError(
                f"{type(exc).__name__}: {exc}", code=INTERNAL
            )))

    async def _dispatch(
        self,
        method: str,
        params: dict[str, Any],
        request_id: str,
        writer: asyncio.StreamWriter,
    ) -> dict[str, Any]:
        """Route one method to its implementation."""
        if method == "ping":
            return {
                "version": __version__,
                "pid": os.getpid(),
                "active_runs": self._active,
            }
        if method == "run":
            return await self._run(params, request_id, writer)
        if method == "sessions.list":
            sessions = self._sessions().list_sessions(
                limit=int(params.get("limit") or 20),
                query=params.get("query"),
                status=params.get("status"),
            )
            return {"sessions": [session.to_dict() for session in sessions]}
        if method == "sessions.history":
            session_id = str(params.get("session_id") or "")
            if not session_id:
                raise DaemonError("session_id is required")
            manager = self._sessions()
            try:
                messages = manager.history(session_id)
            except Exception as exc:
                raise DaemonError(str(exc), code=NOT_FOUND) from exc
            limit = int(params.get("limit") or 50)
            return {"session_id": session_id, "messages": messages[-limit:]}
        if method == "sessions.close":
            session_id = str(params.get("session_id") or "")
            try:
                session = self._sessions().close(session_id)
            except Exception as exc:
                raise DaemonError(str(exc), code=NOT_FOUND) from exc
            return {"session": session.to_dict()}
        if method == "stop":
            self._closing.set()
            return {"stopping": True}
        raise DaemonError(f"unknown method: {method}")

    async def _run(
        self, params: dict[str, Any], request_id: str, writer: asyncio.StreamWriter
    ) -> dict[str, Any]:
        """Execute a goal under the global and per-session concurrency limits."""
        goal = str(params.get("goal") or "").strip()
        if not goal:
            raise DaemonError("goal is required")
        session_id = params.get("session_id") or None
        stream = bool(params.get("stream", True))
        max_steps = params.get("max_steps")

        async with self._slots:
            self._active += 1
            try:
                runner = self._runner_factory(
                    int(max_steps) if isinstance(max_steps, int) else None
                )

                async def on_token(text: str) -> None:
                    if stream:
                        await self._send(writer, event(request_id, {"type": "token",
                                                                    "text": text}))

                lock = self._lock_for(str(session_id)) if session_id else None
                if lock is None:
                    result = await runner.run(
                        goal,
                        session_id=session_id,
                        provider=params.get("provider"),
                        model=params.get("model"),
                        on_token=on_token,
                    )
                else:
                    async with lock:
                        result = await runner.run(
                            goal,
                            session_id=session_id,
                            provider=params.get("provider"),
                            model=params.get("model"),
                            on_token=on_token,
                        )
            finally:
                self._active -= 1
        return dataclasses.asdict(result)

    def _lock_for(self, session_id: str) -> asyncio.Lock:
        """One lock per session so concurrent runs cannot interleave."""
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    def _sessions(self) -> SessionManager:
        if self._sessions_override is not None:
            return self._sessions_override
        return self._runner_factory(None).sessions

    async def _send(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        """Write one frame under the connection's write lock."""
        lock = self._write_locks.get(id(writer))
        data = encode(payload)
        if lock is None:
            writer.write(data)
            await writer.drain()
            return
        async with lock:
            writer.write(data)
            await writer.drain()


__all__ = ["DaemonServer", "RunnerFactory"]
