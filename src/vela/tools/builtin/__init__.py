"""Builtin tools and the default registry builder."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from vela.tools.base import BaseTool
from vela.tools.builtin.edit_file import EditFileTool
from vela.tools.builtin.glob_files import GlobFilesTool
from vela.tools.builtin.grep_files import GrepFilesTool
from vela.tools.builtin.list_dir import ListDirTool
from vela.tools.builtin.note_save import NoteSaveTool
from vela.tools.builtin.read_file import ReadFileTool
from vela.tools.builtin.shell import ShellTool
from vela.tools.builtin.write_file import WriteFileTool
from vela.tools.registry import ToolRegistry

NoteSink = Callable[[str, str], None]


def builtin_tools(*, notes: NoteSink | None = None) -> list[BaseTool]:
    """Instantiate the builtin tool set for one run."""
    tools: list[BaseTool] = [
        ReadFileTool(),
        WriteFileTool(),
        EditFileTool(),
        ListDirTool(),
        GlobFilesTool(),
        GrepFilesTool(),
        ShellTool(),
    ]
    if notes is not None:
        tools.append(NoteSaveTool(notes))
    return tools


def build_tool_registry(
    *,
    notes: NoteSink | None = None,
    include: Iterable[str] | None = None,
) -> ToolRegistry:
    """Create a registry with the builtin tools (optionally whitelisted)."""
    allowed = set(include) if include is not None else None
    tools = [
        tool for tool in builtin_tools(notes=notes)
        if allowed is None or tool.name in allowed
    ]
    return ToolRegistry(tools)


__all__ = [
    "EditFileTool",
    "GlobFilesTool",
    "GrepFilesTool",
    "ListDirTool",
    "NoteSaveTool",
    "ReadFileTool",
    "ShellTool",
    "WriteFileTool",
    "build_tool_registry",
    "builtin_tools",
]
