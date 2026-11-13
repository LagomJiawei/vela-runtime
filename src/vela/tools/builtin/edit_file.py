"""``edit_file`` — exact-string replacement with uniqueness enforcement."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult
from vela.tools.builtin._fs import read_text_capped


class EditFileParams(BaseModel):
    """Arguments for ``edit_file``."""
    model_config = ConfigDict(extra="ignore")
    path: str
    old_string: str
    new_string: str
    replace_all: bool = False


class EditFileTool(BaseTool):
    """Exact-string replacement with an occurrence guard."""
    name: ClassVar[str] = "edit_file"
    description: ClassVar[str] = (
        "Replace an exact string in a file. "
        "Fails if old_string is missing or appears more than once (unless replace_all=true), "
        "which prevents accidental edits to the wrong location."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to edit."},
            "old_string": {"type": "string", "description": "Exact text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence."},
        },
        "required": ["path", "old_string", "new_string"],
    }
    params_model = EditFileParams
    capabilities = frozenset({"fs.read", "fs.write"})

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        path = ctx.resolve(str(params["path"]))
        return ToolAccess(reads=frozenset({path}), writes=frozenset({path}))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Replace the first (or all) exact occurrences."""
        resolved = ctx.resolve(str(params["path"]))
        if not resolved.is_file():
            return ToolResult.error(f"file not found: {params['path']}", "not_found")
        old = str(params["old_string"])
        new = str(params["new_string"])
        if old == new:
            return ToolResult.error("old_string and new_string are identical", "invalid_argument")
        try:
            text, _ = read_text_capped(resolved)
        except OSError as exc:
            return ToolResult.error(f"cannot read {params['path']}: {exc}", "runtime_error")

        occurrences = text.count(old)
        if occurrences == 0:
            return ToolResult.error(
                f"old_string not found in {params['path']}", "invalid_argument"
            )
        if occurrences > 1 and not params.get("replace_all", False):
            return ToolResult.error(
                f"old_string appears {occurrences} times in {params['path']}; "
                "add surrounding context or set replace_all=true",
                "invalid_argument",
            )

        updated = text.replace(old, new) if params.get("replace_all") else text.replace(old, new, 1)
        try:
            resolved.write_text(updated, encoding="utf-8", newline="\n")
        except OSError as exc:
            return ToolResult.error(f"cannot write {params['path']}: {exc}", "runtime_error")
        replaced = occurrences if params.get("replace_all") else 1
        return ToolResult.ok(
            f"replaced {replaced} occurrence(s) in {resolved}", replacements=replaced
        )


__all__ = ["EditFileTool"]
