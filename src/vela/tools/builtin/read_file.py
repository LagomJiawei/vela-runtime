"""``read_file`` — read a text file, optionally a line range."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult
from vela.tools.builtin._fs import read_text_capped


class ReadFileParams(BaseModel):
    """Arguments for ``read_file``."""
    model_config = ConfigDict(extra="ignore")
    path: str
    start_line: int = Field(default=1, ge=1)
    max_lines: int = Field(default=2000, ge=1, le=20_000)


class ReadFileTool(BaseTool):
    """Reads a file inside the workspace, with size and binary guards."""
    name: ClassVar[str] = "read_file"
    description: ClassVar[str] = (
        "Read a UTF-8 text file and return numbered lines. "
        "Relative paths resolve against the workspace root. "
        "Files larger than 512 KB are truncated; use start_line/max_lines for long files."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, relative to the workspace."},
            "start_line": {"type": "integer", "description": "1-based first line (default 1)."},
            "max_lines": {"type": "integer", "description": "Maximum lines to return."},
        },
        "required": ["path"],
    }
    params_model = ReadFileParams
    capabilities = frozenset({"fs.read"})

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.read(ctx.resolve(str(params["path"])))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Read the requested file and return its text or a clear error."""
        resolved = ctx.resolve(str(params["path"]))
        if not resolved.exists():
            return ToolResult.error(f"file not found: {params['path']}", "not_found")
        if resolved.is_dir():
            return ToolResult.error(f"is a directory: {params['path']}", "invalid_argument")
        try:
            text, truncated = read_text_capped(resolved)
        except ValueError as exc:
            return ToolResult.error(str(exc), "invalid_argument")
        except OSError as exc:
            return ToolResult.error(f"cannot read {params['path']}: {exc}", "runtime_error")

        lines = text.splitlines()
        start = int(params.get("start_line", 1))
        max_lines = int(params.get("max_lines", 2000))
        window = lines[start - 1 : start - 1 + max_lines]
        numbered = "\n".join(f"{start + index:>6}\t{line}" for index, line in enumerate(window))
        header = f"{resolved.name}: lines {start}-{start + len(window) - 1} of {len(lines)}"
        if truncated:
            header += " (file truncated at 512 KB)"
        if len(lines) > start - 1 + max_lines:
            header += f" (use start_line={start + max_lines} to continue)"
        return ToolResult.ok(f"{header}\n{numbered}" if numbered else f"{header}\n<empty>")


__all__ = ["ReadFileTool"]
