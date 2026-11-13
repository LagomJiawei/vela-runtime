"""MCP client over stdio.

One subprocess per configured server.  Requests are multiplexed by id; a reader
task dispatches responses to waiting futures, so concurrent tool calls do not
serialise.  If the process dies, every pending request fails with a message that
names the server and echoes its last stderr lines — an MCP server that crashes
silently is the hardest failure to debug.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
from collections.abc import Mapping
from typing import Any

from vela.config.models import McpServerConfig
from vela.mcp.protocol import (
    CLIENT_NAME,
    CLIENT_VERSION,
    INTERNAL_ERROR,
    PROTOCOL_VERSION,
    JsonRpcNotification,
    JsonRpcRequest,
    McpError,
    decode_message,
    encode_message,
    render_content,
)

logger = logging.getLogger(__name__)

_STDERR_TAIL = 5


class McpClient:
    """One MCP server subprocess, with requests multiplexed by id."""
    def __init__(
        self, server: McpServerConfig, *, env: Mapping[str, str] | None = None
    ) -> None:
        self._server = server
        self._env = dict(env or {})
        self._process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._stderr_reader: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._write_lock = asyncio.Lock()
        self._next_id = 0
        self._stderr_tail: list[str] = []
        self._closed = False
        self.server_info: dict[str, Any] = {}
        self.protocol_version: str = ""

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        """Spawn the server, start its readers and perform the handshake."""
        if self._process is not None:
            return
        if not self._server.command.strip():
            raise McpError(f"mcp server {self._server.name!r} has no command")

        merged_env = dict(os.environ)
        merged_env.update(self._env)
        merged_env.update(self._server.env)

        try:
            self._process = await asyncio.create_subprocess_exec(
                self._server.command,
                *self._server.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self._server.cwd or None,
                env=merged_env,
            )
        except OSError as exc:
            raise McpError(
                f"cannot start mcp server {self._server.name!r}: {exc}"
            ) from exc

        self._reader = asyncio.create_task(self._read_loop(), name=f"mcp-{self._server.name}")
        self._stderr_reader = asyncio.create_task(self._drain_stderr())
        await self._initialize()

    async def close(self) -> None:
        """Terminate the server and fail any request still waiting."""
        if self._closed:
            return
        self._closed = True
        for task in (self._reader, self._stderr_reader):
            if task is not None:
                task.cancel()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(McpError("client closed"))
        self._pending.clear()

        process = self._process
        self._process = None
        if process is not None and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
        for task in (self._reader, self._stderr_reader):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def __aenter__(self) -> McpClient:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    # -- protocol ----------------------------------------------------------

    async def request(
        self, method: str, params: dict[str, Any] | None = None, *, timeout_s: float | None = None
    ) -> dict[str, Any]:
        """Send a request and await its reply, honouring the timeout."""
        process = self._process
        if process is None or process.stdin is None:
            raise McpError(f"mcp server {self._server.name!r} is not running")

        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future

        payload = JsonRpcRequest(id=request_id, method=method, params=params or {}).to_dict()
        try:
            async with self._write_lock:
                process.stdin.write(encode_message(payload))
                await process.stdin.drain()
            result = await asyncio.wait_for(
                future, timeout=timeout_s or self._server.timeout_s
            )
        except TimeoutError as exc:
            limit = timeout_s or self._server.timeout_s
            readable = f"{limit * 1000:.0f}ms" if limit < 1 else f"{limit:.0f}s"
            raise McpError(
                f"{self._server.name}: {method} timed out after {readable}"
            ) from exc
        finally:
            self._pending.pop(request_id, None)
        return result

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a notification, which has no reply."""
        process = self._process
        if process is None or process.stdin is None:
            raise McpError(f"mcp server {self._server.name!r} is not running")
        payload = JsonRpcNotification(method=method, params=params or {}).to_dict()
        async with self._write_lock:
            process.stdin.write(encode_message(payload))
            await process.stdin.drain()

    async def list_tools(self) -> list[dict[str, Any]]:
        """Fetch the server's tool definitions."""
        result = await self.request("tools/list")
        tools = result.get("tools")
        if not isinstance(tools, list):
            raise McpError(f"{self._server.name}: tools/list returned no tools array")
        return [tool for tool in tools if isinstance(tool, dict) and tool.get("name")]

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Invoke one remote tool and return its raw result."""
        result = await self.request(
            "tools/call", {"name": name, "arguments": dict(arguments)}
        )
        if not isinstance(result, dict):
            raise McpError(f"{self._server.name}: tools/call returned a non-object result")
        return result

    async def call_tool_text(self, name: str, arguments: Mapping[str, Any]) -> tuple[str, bool]:
        """Call a tool and flatten its content; returns ``(text, is_error)``."""
        result = await self.call_tool(name, arguments)
        content = result.get("content")
        text = render_content(content) if isinstance(content, list) else str(content or "")
        return text, bool(result.get("isError"))

    # -- internals ---------------------------------------------------------

    async def _initialize(self) -> None:
        """Negotiate the protocol version and report client identity."""
        result = await self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": CLIENT_NAME, "version": CLIENT_VERSION},
            },
            timeout_s=self._server.timeout_s,
        )
        self.protocol_version = str(result.get("protocolVersion", ""))
        info = result.get("serverInfo")
        self.server_info = dict(info) if isinstance(info, dict) else {}
        await self.notify("notifications/initialized")

    async def _read_loop(self) -> None:
        """Dispatch inbound frames until the process exits."""
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                try:
                    message = decode_message(line)
                except McpError:
                    logger.warning(
                        "mcp %s sent an unparsable line: %r",
                        self._server.name,
                        line[:200],
                    )
                    continue
                self._dispatch(message)
        except asyncio.CancelledError:
            raise
        finally:
            reason = self._death_reason()
            for future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(McpError(reason))
            self._pending.clear()

    def _dispatch(self, message: dict[str, Any]) -> None:
        """Resolve or fail the future waiting on one frame."""
        request_id = message.get("id")
        if request_id is None:
            # Notification or server-initiated request: nothing to do yet.
            logger.debug("mcp %s notification: %s", self._server.name, message.get("method"))
            return
        future = self._pending.pop(int(request_id), None)
        if future is None or future.done():
            return
        error = message.get("error")
        if isinstance(error, dict):
            future.set_exception(
                McpError(
                    f"{self._server.name}: {error.get('message', 'unknown error')}",
                    code=int(error.get("code", INTERNAL_ERROR)),
                    data=error.get("data"),
                )
            )
            return
        result = message.get("result")
        future.set_result(result if isinstance(result, dict) else {"value": result})

    async def _drain_stderr(self) -> None:
        """Keep a short stderr tail so a crash can be explained."""
        process = self._process
        if process is None or process.stderr is None:
            return
        try:
            while True:
                line = await process.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if not text:
                    continue
                self._stderr_tail.append(text)
                del self._stderr_tail[:-_STDERR_TAIL]
                logger.debug("mcp %s stderr: %s", self._server.name, text)
        except asyncio.CancelledError:
            raise

    def _death_reason(self) -> str:
        """Describe why the subprocess ended, with the stderr tail."""
        code = self._process.returncode if self._process is not None else None
        tail = " | ".join(self._stderr_tail[-3:]) or "no stderr output"
        return f"mcp server {self._server.name!r} exited (code={code}): {tail}"


def python_server_command(script: str) -> tuple[str, list[str]]:
    """Helper for tests and demos: run an MCP server written in Python."""
    return sys.executable, [script]


__all__ = ["McpClient", "python_server_command"]
