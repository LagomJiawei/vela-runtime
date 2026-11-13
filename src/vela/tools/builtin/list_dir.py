"""``list_dir`` — list directory entries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult
from vela.tools.builtin._fs import SKIP_DIRS, format_size


class ListDirParams(BaseModel):
    """Arguments for ``list_dir``."""
    model_config = ConfigDict(extra="ignore")
    path: str = "."
    recursive: bool = False
    include_hidden: bool = False
    max_entries: int = Field(default=300, ge=1, le=5000)


class ListDirTool(BaseTool):
    """Lists one directory, with sizes and hidden-entry control."""
    name: ClassVar[str] = "list_dir"
    description: ClassVar[str] = (
        "List files and directories. Directories are suffixed with '/'. "
        "Heavyweight directories (.git, node_modules, .venv, caches) are skipped."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory path (default '.')."},
            "recursive": {"type": "boolean", "description": "Walk subdirectories."},
            "include_hidden": {"type": "boolean", "description": "Include dotfiles."},
            "max_entries": {"type": "integer", "description": "Cap on returned entries."},
        },
        "required": [],
    }
    params_model = ListDirParams
    capabilities = frozenset({"fs.read"})

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.read(ctx.resolve(str(params.get("path", "."))))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """List entries with types and sizes."""
        root = ctx.resolve(str(params.get("path", ".")))
        if not root.exists():
            return ToolResult.error(f"directory not found: {params.get('path')}", "not_found")
        if not root.is_dir():
            return ToolResult.error(f"not a directory: {params.get('path')}", "invalid_argument")

        include_hidden = bool(params.get("include_hidden", False))
        recursive = bool(params.get("recursive", False))
        limit = int(params.get("max_entries", 300))

        entries: list[str] = []
        try:
            iterator = root.rglob("*") if recursive else root.iterdir()
            for item in sorted(iterator, key=lambda path: (not path.is_dir(), str(path))):
                parts = item.relative_to(root).parts
                if any(part in SKIP_DIRS for part in parts):
                    continue
                if not include_hidden and any(part.startswith(".") for part in parts):
                    continue
                relative = item.relative_to(root).as_posix()
                if item.is_dir():
                    entries.append(f"d {relative}/")
                else:
                    try:
                        size = format_size(item.stat().st_size)
                    except OSError:
                        size = "?"
                    entries.append(f"f {relative} ({size})")
                if len(entries) >= limit:
                    entries.append(f"… truncated at {limit} entries")
                    break
        except OSError as exc:
            return ToolResult.error(f"cannot list {params.get('path')}: {exc}", "runtime_error")

        if not entries:
            return ToolResult.ok(f"{root}: empty")
        return ToolResult.ok(f"{root} ({len(entries)} entries)\n" + "\n".join(entries))


__all__ = ["ListDirTool"]
