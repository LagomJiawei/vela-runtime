"""MCP server: expose this runtime's tools to other MCP clients.

Tool calls go through the same executor as the agent loop, so hooks (audit,
guard) and the permission policy apply here too.  There is no interactive
channel on stdio — a prompt would corrupt the protocol — so anything the policy
would ask about is denied with an explanatory message, and ``permissions.mode =
allow`` is the explicit way to opt into unattended execution.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from vela import __version__
from vela.agent.executor import ExecutorSettings, ToolExecutor
from vela.config.models import Config
from vela.events.bus import EventBus
from vela.hooks import build_manager
from vela.llm.types import ToolCall
from vela.mcp.protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    PROTOCOL_VERSION,
    McpError,
    decode_message,
    encode_message,
    error_response,
    success_response,
    text_content,
)
from vela.permissions import PermissionManager, PermissionPolicy
from vela.permissions.manager import DenyAllAsker
from vela.tools.base import BaseTool
from vela.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

#: Exposed unless the caller names a different set: reading is safe to publish,
#: writing and shell access are opt-in.
DEFAULT_SERVER_TOOLS: tuple[str, ...] = (
    "read_file",
    "list_dir",
    "glob_files",
    "grep_files",
)

SERVER_NAME = "vela-mcp"


class McpServer:
    """Exposes this runtime's tools to MCP clients over stdio."""
    def __init__(
        self,
        registry: ToolRegistry,
        *,
        config: Config,
        workspace: Path,
        name: str = SERVER_NAME,
        version: str = __version__,
    ) -> None:
        self._registry = registry
        self._config = config
        self._workspace = workspace
        self._name = name
        self._version = version
        self._bus = EventBus()
        self._executor = ToolExecutor(
            registry,
            bus=self._bus,
            config=config.agent,
            settings=ExecutorSettings(workspace=workspace, run_id="mcp-server"),
            hooks=build_manager(config.hooks, workspace, bus=self._bus),
            permissions=PermissionManager(
                PermissionPolicy(config.permissions, workspace),
                asker=DenyAllAsker(),
                timeout_s=0,
            ),
        )
        self._call_counter = 0

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        workspace: Path,
        tools: Iterable[str] | None = None,
    ) -> McpServer:
        """Build a server exposing a chosen subset of the builtin tools."""
        from vela.tools.builtin import build_tool_registry

        names = list(tools) if tools is not None else list(DEFAULT_SERVER_TOOLS)
        registry = build_tool_registry(include=names)
        missing = sorted(set(names) - set(registry.names()))
        if missing:
            raise McpError(f"unknown tools requested: {', '.join(missing)}", code=INVALID_PARAMS)
        return cls(registry, config=config, workspace=workspace)

    # -- request handling --------------------------------------------------

    async def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Handle one decoded message; ``None`` means "no response expected"."""
        method = message.get("method")
        request_id = message.get("id")
        if not isinstance(method, str):
            return error_response(request_id, INVALID_PARAMS, "missing method")

        if request_id is None:
            # Notification (e.g. notifications/initialized): nothing to answer.
            logger.debug("mcp notification: %s", method)
            return None

        try:
            if method == "initialize":
                return success_response(request_id, self._initialize_result())
            if method == "ping":
                return success_response(request_id, {})
            if method == "tools/list":
                return success_response(request_id, {"tools": self._tool_definitions()})
            if method == "tools/call":
                return success_response(request_id, await self._call_tool(message.get("params")))
        except McpError as exc:
            return error_response(request_id, exc.code, str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("mcp tools/call failed")
            return error_response(request_id, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")

        return error_response(request_id, METHOD_NOT_FOUND, f"unknown method: {method}")

    def _initialize_result(self) -> dict[str, Any]:
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": self._name, "version": self._version},
        }

    def _tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.input_schema,
            }
            for tool in self._tools()
        ]

    def _tools(self) -> list[BaseTool]:
        """Resolve the registry's tools in name order."""
        tools: list[BaseTool] = []
        for name in self._registry.names():
            tool = self._registry.get(name)
            if tool is not None:
                tools.append(tool)
        return tools

    async def _call_tool(self, params: Any) -> dict[str, Any]:
        """Execute one tool call through the shared executor."""
        if not isinstance(params, dict):
            raise McpError("tools/call requires params", code=INVALID_PARAMS)
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise McpError("tools/call requires a tool name", code=INVALID_PARAMS)
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise McpError("arguments must be an object", code=INVALID_PARAMS)

        tool = self._registry.get(name)
        if tool is None:
            raise McpError(f"unknown tool: {name}", code=INVALID_PARAMS)

        self._call_counter += 1
        call = ToolCall(id=f"mcp-{self._call_counter}", name=name, input=arguments)
        outcome = await self._executor.execute(call)
        result = outcome.result
        payload: dict[str, Any] = {
            "content": [text_content(result.content)],
            "isError": result.is_error,
        }
        if result.error_type:
            payload["_meta"] = {"errorType": result.error_type}
        return payload

    # -- stdio transport ---------------------------------------------------

    async def serve_stdio(self) -> None:
        """Read newline-delimited JSON from stdin, answer on stdout.

        Everything else (logs, warnings) must go to stderr: a stray ``print``
        would be parsed as a protocol message by the client.
        """
        stdin = sys.stdin.buffer
        stdout = sys.stdout.buffer
        while True:
            line = await asyncio.to_thread(stdin.readline)
            if not line:
                return
            try:
                message = decode_message(line)
            except McpError as exc:
                await self._write(stdout, error_response(None, exc.code, str(exc)))
                continue

            response = await self.handle(message)
            if response is not None:
                await self._write(stdout, response)

    async def _write(self, stream: Any, payload: dict[str, Any]) -> None:
        """Write one frame without blocking the event loop."""
        data = encode_message(payload)

        def _flush() -> None:
            stream.write(data)
            stream.flush()

        await asyncio.to_thread(_flush)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self._name,
            "version": self._version,
            "tools": [tool.name for tool in self._tools()],
            "workspace": str(self._workspace),
            "permission_mode": self._config.permissions.mode,
        }


__all__ = ["DEFAULT_SERVER_TOOLS", "SERVER_NAME", "McpServer"]
