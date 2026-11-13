"""``note_save`` — persist a durable fact into the session notes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult


class NoteSaveParams(BaseModel):
    """Arguments for ``note_save``."""
    model_config = ConfigDict(extra="ignore")
    content: str = Field(min_length=1)
    category: str = "general"


class NoteSaveTool(BaseTool):
    """Appends a durable note to the current session."""
    name: ClassVar[str] = "note_save"
    description: ClassVar[str] = (
        "Save a durable fact (a decision, a discovered constraint, a user preference) "
        "to the session notes so it survives context compaction."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The fact to remember."},
            "category": {"type": "string", "description": "Optional grouping label."},
        },
        "required": ["content"],
    }
    params_model = NoteSaveParams
    capabilities = frozenset({"session.notes"})

    def __init__(self, sink: Callable[[str, str], None]) -> None:
        self._sink = sink

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess(exclusive=frozenset({"session-notes"}))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Append the note to the session's notes file."""
        content = str(params["content"]).strip()
        category = str(params.get("category", "general")).strip() or "general"
        try:
            self._sink(content, category)
        except Exception as exc:  # note storage must never crash a run
            return ToolResult.error(f"cannot save note: {exc}", "runtime_error")
        return ToolResult.ok(f"note saved ({category}, {len(content)} chars)")


__all__ = ["NoteSaveTool"]
