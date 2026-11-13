"""Hook contract.

Hooks are the extension point for cross-cutting behaviour that must not live in
the loop: auditing, blocking, redaction, metrics, policy overlays.  They are
observers with veto power, not another way to execute tools.

Ordering and failure semantics are defined by :class:`vela.hooks.manager.HookManager`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from vela.tools.base import ToolResult


class HookEvent(StrEnum):
    """Events a hook can subscribe to; values are the persisted names."""
    PRE_TOOL_USE = "pre_tool_use"
    POST_TOOL_USE = "post_tool_use"
    TOOL_ERROR = "tool_error"
    RUN_START = "run_start"
    RUN_END = "run_end"
    SESSION_START = "session_start"
    SESSION_END = "session_end"


@dataclass(slots=True)
class HookContext:
    """Everything a hook may inspect.  Mutating ``params`` requires an outcome."""

    event: HookEvent
    tool: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    result: ToolResult | None = None
    error: str | None = None
    error_class: str | None = None
    run_id: str = ""
    session_id: str = ""
    call_id: str = ""
    step: int = 0
    workspace: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class HookOutcome:
    """A hook's verdict.  ``block`` stops the tool call before execution."""

    action: str = "allow"  # "allow" | "block" | "modify"
    reason: str = ""
    params: dict[str, Any] | None = None

    @classmethod
    def block(cls, reason: str) -> HookOutcome:
        return cls(action="block", reason=reason)

    @classmethod
    def modify(cls, params: dict[str, Any], reason: str = "") -> HookOutcome:
        return cls(action="modify", params=params, reason=reason)


class Hook(Protocol):
    """A hook is any object with this shape."""

    name: str
    events: frozenset[HookEvent]
    priority: int

    async def __call__(self, context: HookContext) -> HookOutcome | None: ...


class BaseHook:
    """Convenience base with sensible defaults."""

    name: str = "hook"
    events: frozenset[HookEvent] = frozenset()
    priority: int = 100
    enabled: bool = True

    async def __call__(self, context: HookContext) -> HookOutcome | None:
        raise NotImplementedError


__all__ = ["BaseHook", "Hook", "HookContext", "HookEvent", "HookOutcome"]
