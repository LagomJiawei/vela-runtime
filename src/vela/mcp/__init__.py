"""Model Context Protocol support: stdio client, tool adapter and server."""

from __future__ import annotations

from vela.mcp.client import McpClient
from vela.mcp.manager import McpManager
from vela.mcp.protocol import McpError
from vela.mcp.server import DEFAULT_SERVER_TOOLS, McpServer
from vela.mcp.tool import McpToolBase, build_mcp_tool, tool_name

__all__ = [
    "DEFAULT_SERVER_TOOLS",
    "McpClient",
    "McpError",
    "McpManager",
    "McpServer",
    "McpToolBase",
    "build_mcp_tool",
    "tool_name",
]
