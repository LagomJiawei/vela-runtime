"""MCP lifecycle: start configured servers, expose their tools, close cleanly."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from vela.config.models import McpConfig, McpServerConfig
from vela.mcp.client import McpClient
from vela.mcp.protocol import McpError
from vela.mcp.tool import build_mcp_tool
from vela.tools.base import BaseTool

logger = logging.getLogger(__name__)


class McpManager:
    """Starts configured MCP servers, exposes their tools, closes them."""
    def __init__(self, config: McpConfig, *, env: Mapping[str, str] | None = None) -> None:
        self._config = config
        self._env = dict(env or {})
        self._clients: dict[str, McpClient] = {}
        self._tools: list[BaseTool] = []
        self._failures: dict[str, str] = {}

    @property
    def tools(self) -> list[BaseTool]:
        return list(self._tools)

    @property
    def failures(self) -> dict[str, str]:
        return dict(self._failures)

    async def start(self) -> list[BaseTool]:
        """Connect every enabled server, returning the tools that came up.

        With ``mcp.strict`` the first failure aborts; otherwise the server is
        skipped and its reason is kept for ``vela mcp list``.  A missing MCP
        server should degrade the tool set, not kill the run.
        """
        for name, server in self._config.servers.items():
            if not server.enabled:
                continue
            try:
                self._tools.extend(await self._connect(server))
            except (McpError, OSError) as exc:
                self._failures[name] = str(exc)
                if self._config.strict:
                    await self.close()
                    raise
                logger.warning("mcp server %s unavailable: %s", name, exc)
        return self.tools

    async def _connect(self, server: McpServerConfig) -> list[BaseTool]:
        """Start one server and adapt its tools to the runtime contract."""
        client = McpClient(server, env=self._env)
        await client.start()
        self._clients[server.name] = client
        definitions = await client.list_tools()
        logger.info(
            "mcp server %s connected (%d tools, protocol %s)",
            server.name,
            len(definitions),
            client.protocol_version or "unknown",
        )
        return [
            build_mcp_tool(
                prefix=self._config.tool_prefix,
                server=server.name,
                definition=definition,
                client=client,
            )
            for definition in definitions
        ]

    async def close(self) -> None:
        for name, client in list(self._clients.items()):
            try:
                await client.close()
            except Exception:  # pragma: no cover - shutdown must not raise
                logger.debug("closing mcp server %s failed", name, exc_info=True)
        self._clients.clear()

    def describe(self) -> list[dict[str, Any]]:
        """Summarise connection state and tools per configured server."""
        rows: list[dict[str, Any]] = []
        for name, server in sorted(self._config.servers.items()):
            client = self._clients.get(name)
            rows.append(
                {
                    "server": name,
                    "command": " ".join([server.command, *server.args]).strip(),
                    "enabled": server.enabled,
                    "connected": client is not None,
                    "protocol_version": client.protocol_version if client else "",
                    "server_name": str(client.server_info.get("name", "")) if client else "",
                    "tools": [
                        tool.name
                        for tool in self._tools
                        if getattr(tool, "server", None) == name
                    ],
                    "error": self._failures.get(name, ""),
                }
            )
        return rows

    async def __aenter__(self) -> McpManager:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()


__all__ = ["McpManager"]
