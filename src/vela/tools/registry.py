"""Tool registry."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext


class ToolRegistry:
    """Name → tool lookup with schema export and per-run whitelisting."""

    def __init__(self, tools: Iterable[BaseTool] = ()) -> None:
        self._tools: dict[str, BaseTool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def subset(self, allowed: Iterable[str] | None) -> ToolRegistry:
        """Restrict to ``allowed`` names (skills use this as a whitelist)."""
        if allowed is None:
            return self
        keep = set(allowed)
        return ToolRegistry(tool for name, tool in self._tools.items() if name in keep)

    def schemas(self) -> list[dict[str, Any]]:
        return [self._tools[name].schema() for name in self.names()]

    def access_for(
        self, name: str, params: Mapping[str, Any], ctx: ToolContext
    ) -> ToolAccess:
        """Best-effort access declaration.

        An unknown tool or a tool that raises while describing itself is treated
        as opaque: the scheduler must not parallelise on a promise it cannot
        verify.
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolAccess.serialize(f"unknown:{name}")
        try:
            return tool.access(params, ctx)
        except Exception:
            return ToolAccess.serialize(name)


__all__ = ["ToolRegistry"]
