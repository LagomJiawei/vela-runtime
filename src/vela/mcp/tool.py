"""Adapt MCP tools to the runtime's tool contract.

MCP servers describe their tools with JSON Schema at runtime, so the classes are
built dynamically: one subclass per remote tool, with ``name``/``description``/
``input_schema`` in the class dict and the client bound on the instance.

Access is declared opaque.  A remote tool may do anything — the client cannot
prove otherwise — and a scheduler must not parallelise on an unverified promise.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, ClassVar

from vela.mcp.client import McpClient
from vela.mcp.protocol import McpError
from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult

_INVALID_NAME = re.compile(r"[^A-Za-z0-9_-]")
_MAX_NAME = 64


class McpToolBase(BaseTool):
    """Behaviour shared by every generated MCP tool class."""

    capabilities: ClassVar[frozenset[str]] = frozenset({"mcp.call"})

    def __init__(self, server: str, remote_name: str, client: McpClient) -> None:
        self.server = server
        self.remote_name = remote_name
        self._client = client

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.serialize(f"mcp:{self.server}")

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Call the remote tool and flatten its content into a result."""
        try:
            text, is_error = await self._client.call_tool_text(self.remote_name, params)
        except McpError as exc:
            return ToolResult.error(f"MCP call failed: {exc}", "mcp_error")
        if is_error:
            return ToolResult.error(text or "(the MCP tool reported an error)", "mcp_tool_error")
        return ToolResult.ok(text or "(the MCP tool returned no text content)")


def tool_name(prefix: str, server: str, remote: str) -> str:
    """Provider-safe name: ``mcp__<server>__<tool>`` with illegal characters removed.

    Anthropic and OpenAI both require ``[A-Za-z0-9_-]{1,64}``, while MCP allows
    dots and slashes in tool names, so the remote name is sanitised and the
    original is kept for the actual call.
    """
    parts = [part for part in (prefix, server, remote) if part]
    candidate = "__".join(parts) if parts else "mcp_tool"
    sanitised = _INVALID_NAME.sub("_", candidate)[:_MAX_NAME]
    return sanitised or "mcp_tool"


def build_mcp_tool(
    *,
    prefix: str,
    server: str,
    definition: Mapping[str, Any],
    client: McpClient,
) -> BaseTool:
    """Generate a tool class from one MCP definition."""
    remote = str(definition["name"])
    schema = definition.get("inputSchema")
    if not isinstance(schema, dict):
        schema = {"type": "object", "properties": {}}
    attrs: dict[str, Any] = {
        "name": tool_name(prefix, server, remote),
        "description": str(
            definition.get("description") or f"{remote} (MCP server {server})"
        ),
        "input_schema": schema,
        "__doc__": f"MCP tool {remote!r} from server {server!r}.",
    }
    cls = type(f"McpTool_{server}_{remote}", (McpToolBase,), attrs)
    return cls(server, remote, client)  # type: ignore[no-any-return]


__all__ = ["McpToolBase", "build_mcp_tool", "tool_name"]
