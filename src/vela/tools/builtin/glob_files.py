"""``glob_files`` — find files by pattern."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult
from vela.tools.builtin._fs import SKIP_DIRS


class GlobParams(BaseModel):
    """Arguments for ``glob_files``."""
    model_config = ConfigDict(extra="ignore")
    pattern: str
    path: str = "."
    max_results: int = Field(default=200, ge=1, le=2000)


class GlobFilesTool(BaseTool):
    """Finds paths by pattern under the workspace."""
    name: ClassVar[str] = "glob_files"
    description: ClassVar[str] = (
        "Find files matching a glob pattern, e.g. '**/*.py' or 'src/**/test_*.py'. "
        "Returns workspace-relative paths sorted alphabetically."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern."},
            "path": {"type": "string", "description": "Base directory (default '.')."},
            "max_results": {"type": "integer", "description": "Result cap."},
        },
        "required": ["pattern"],
    }
    params_model = GlobParams
    capabilities = frozenset({"fs.read"})

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.read(ctx.resolve(str(params.get("path", "."))))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Expand the pattern and return matching paths."""
        base = ctx.resolve(str(params.get("path", ".")))
        if not base.is_dir():
            return ToolResult.error(f"not a directory: {params.get('path')}", "invalid_argument")
        pattern = str(params["pattern"]).lstrip("/\\")
        limit = int(params.get("max_results", 200))
        try:
            matches = sorted(
                item
                for item in base.glob(pattern)
                if item.is_file() and not any(part in SKIP_DIRS for part in item.parts)
            )
        except (ValueError, OSError) as exc:
            return ToolResult.error(f"invalid pattern {pattern!r}: {exc}", "invalid_argument")

        if not matches:
            return ToolResult.ok(f"no files matched {pattern!r} under {base}")
        lines = [item.relative_to(base).as_posix() for item in matches[:limit]]
        suffix = f"\n… {len(matches) - limit} more" if len(matches) > limit else ""
        return ToolResult.ok(f"{len(matches)} match(es)\n" + "\n".join(lines) + suffix)


__all__ = ["GlobFilesTool"]
