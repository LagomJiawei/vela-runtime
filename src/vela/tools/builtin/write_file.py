"""``write_file`` — create or overwrite a text file."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult


class WriteFileParams(BaseModel):
    """Arguments for ``write_file``."""
    model_config = ConfigDict(extra="ignore")
    path: str
    content: str
    create_parents: bool = True


class WriteFileTool(BaseTool):
    """Creates or overwrites a file inside the workspace."""
    name: ClassVar[str] = "write_file"
    description: ClassVar[str] = (
        "Write text to a file, creating parent directories when needed. "
        "Overwrites existing content — read the file first if you intend to edit it."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Destination path."},
            "content": {"type": "string", "description": "Full file content."},
            "create_parents": {"type": "boolean", "description": "Create missing parents."},
        },
        "required": ["path", "content"],
    }
    params_model = WriteFileParams
    capabilities = frozenset({"fs.write"})

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.write(ctx.resolve(str(params["path"])))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Write content, creating parent directories as needed."""
        resolved = ctx.resolve(str(params["path"]))
        if resolved.is_dir():
            return ToolResult.error(f"is a directory: {params['path']}", "invalid_argument")
        try:
            if params.get("create_parents", True):
                resolved.parent.mkdir(parents=True, exist_ok=True)
            content = str(params["content"])
            resolved.write_text(content, encoding="utf-8", newline="\n")
        except OSError as exc:
            return ToolResult.error(f"cannot write {params['path']}: {exc}", "runtime_error")
        lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return ToolResult.ok(
            f"wrote {len(content.encode('utf-8'))} bytes ({lines} lines) to {resolved}",
            bytes=len(content.encode("utf-8")),
            path=str(resolved),
        )


__all__ = ["WriteFileTool"]
