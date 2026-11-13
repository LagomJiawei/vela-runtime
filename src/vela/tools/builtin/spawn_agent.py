"""``spawn_agent`` — delegate a subtask to a child agent.

The tool is a thin adapter: it owns the model-facing schema and the access
declaration, while the runner supplies the implementation (it needs the
provider registry, the session store and the depth budget).  Keeping the
handler injected avoids a circular import between tools and agent.

Access is declared opaque: a child agent may touch anything, so the scheduler
must never run it concurrently with another call on the assumption that it only
reads.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult

SpawnHandler = Callable[[dict[str, Any]], Awaitable[ToolResult]]


class SpawnAgentParams(BaseModel):
    """Arguments for ``spawn_agent``."""
    goal: str = Field(min_length=1, description="What the child agent must accomplish")
    context: str = Field(
        default="",
        description="Facts the child needs that are not in its own context",
    )
    max_steps: int | None = Field(
        default=None, ge=1, le=32, description="Optional step budget for the child"
    )


class SpawnAgentTool(BaseTool):
    """Delegates a self-contained subtask to a child agent."""
    name: ClassVar[str] = "spawn_agent"
    description: ClassVar[str] = (
        "Delegate a self-contained subtask to a child agent with its own fresh context. "
        "Use it when a subtask would otherwise flood this conversation with intermediate "
        "tool output, or when two independent investigations can run at the same time. "
        "The child cannot see this conversation: pass every fact it needs through context. "
        "It returns a status and a summary, not its transcript."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "What the child agent must accomplish, stated self-containedly",
            },
            "context": {
                "type": "string",
                "description": "Facts, paths and constraints the child needs",
            },
            "max_steps": {
                "type": "integer",
                "description": "Optional step budget for the child (1-32)",
            },
        },
        "required": ["goal"],
    }
    params_model: ClassVar[type[BaseModel] | None] = SpawnAgentParams
    capabilities: ClassVar[frozenset[str]] = frozenset({"agent.spawn"})

    def __init__(self, spawn: SpawnHandler) -> None:
        self._spawn = spawn

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.serialize("subagent")

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        return await self._spawn(dict(params))


__all__ = ["SpawnAgentParams", "SpawnAgentTool", "SpawnHandler"]
