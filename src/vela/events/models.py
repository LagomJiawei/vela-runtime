"""Typed runtime events.

Events are the only observability contract between the runtime core and its
consumers (trace writer, hook audit log, CLI renderer, tests).  They are plain
dataclasses rather than pydantic models: they are created on the hot path for
every token and every tool call, and they are never validated from untrusted
input.

Each event carries a stable ``type`` string so that persisted JSONL traces stay
readable even after the code moves on.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

from vela.util.redact import redact
from vela.util.time import now_iso


@dataclass(slots=True, kw_only=True)
class Event:
    """Base event.  ``ts`` is always timezone-aware UTC ISO-8601."""

    type: ClassVar[str] = "event"
    ts: str = field(default_factory=now_iso)

    def to_record(self, *, redact_values: bool = True) -> dict[str, Any]:
        """Serialise to a JSON-ready mapping with the type discriminator."""
        payload: dict[str, Any] = {"type": self.type}
        for item in fields(self):
            payload[item.name] = getattr(self, item.name)
        return redact(payload) if redact_values else payload


# --------------------------------------------------------------------------- #
# Run / step lifecycle
# --------------------------------------------------------------------------- #


@dataclass(slots=True, kw_only=True)
class RunStarted(Event):
    """A run began: goal, model and workspace."""
    type: ClassVar[str] = "run.started"
    run_id: str
    goal: str
    session_id: str = ""
    provider: str = ""
    model: str = ""
    workspace: str = ""


@dataclass(slots=True, kw_only=True)
class RunFinished(Event):
    """A run ended with status, steps and token totals."""
    type: ClassVar[str] = "run.finished"
    run_id: str
    status: str
    steps: int = 0
    reason: str | None = None
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True, kw_only=True)
class StepStarted(Event):
    """A model call is about to happen, with the prompt size."""
    type: ClassVar[str] = "step.started"
    run_id: str
    step: int
    context_tokens: int = 0
    context_window: int = 0


@dataclass(slots=True, kw_only=True)
class StepFinished(Event):
    """The model call returned: stop reason and tool-call count."""
    type: ClassVar[str] = "step.finished"
    run_id: str
    step: int
    stop_reason: str
    tool_calls: int = 0
    duration_ms: int = 0


@dataclass(slots=True, kw_only=True)
class ModelSelected(Event):
    """Provider and model resolved for this run."""
    type: ClassVar[str] = "llm.model_selected"
    run_id: str
    provider: str
    model: str
    context_window: int
    reason: str = "configured"


@dataclass(slots=True, kw_only=True)
class LlmUsage(Event):
    """Token usage for one step, measured against the real window."""
    type: ClassVar[str] = "llm.usage"
    run_id: str
    step: int
    input_tokens: int
    output_tokens: int
    context_window: int
    context_pct: float
    cached_input_tokens: int = 0
    estimated_input_tokens: int = 0


@dataclass(slots=True, kw_only=True)
class LlmToken(Event):
    """Streaming delta.  High volume — excluded from traces unless enabled."""

    type: ClassVar[str] = "llm.token"
    run_id: str
    step: int
    token: str


# --------------------------------------------------------------------------- #
# Tool execution
# --------------------------------------------------------------------------- #


@dataclass(slots=True, kw_only=True)
class ToolsPlanned(Event):
    """Result of dependency analysis for one assistant turn.

    ``batches`` is a list of call-id groups: batches run sequentially, calls
    inside a batch run concurrently.  ``conflicts`` lists the reason each call
    was pushed out of the previous batch, which makes the scheduler auditable.
    """

    type: ClassVar[str] = "tools.planned"
    run_id: str
    step: int
    parallel: bool
    batches: list[list[str]] = field(default_factory=list)
    conflicts: list[dict[str, str]] = field(default_factory=list)


@dataclass(slots=True, kw_only=True)
class ToolStarted(Event):
    """A tool call entered execution, with its batch index."""
    type: ClassVar[str] = "tool.started"
    run_id: str
    call_id: str
    tool: str
    params: dict[str, Any] = field(default_factory=dict)
    batch: int = 0


@dataclass(slots=True, kw_only=True)
class ToolFinished(Event):
    """A tool call succeeded; carries elapsed time and a preview."""
    type: ClassVar[str] = "tool.finished"
    run_id: str
    call_id: str
    tool: str
    elapsed_ms: int
    output_bytes: int = 0
    preview: str = ""


@dataclass(slots=True, kw_only=True)
class ToolFailed(Event):
    """A tool call raised; carries the error class and attempt number."""
    type: ClassVar[str] = "tool.failed"
    run_id: str
    call_id: str
    tool: str
    error_class: str
    message: str
    attempt: int = 1
    elapsed_ms: int = 0


@dataclass(slots=True, kw_only=True)
class ToolBlocked(Event):
    """A tool call never reached execution — blocked by a hook or by policy."""

    type: ClassVar[str] = "tool.blocked"
    run_id: str
    call_id: str
    tool: str
    stage: str
    reason: str
    batch: int = 0


@dataclass(slots=True, kw_only=True)
class PermissionRequested(Event):
    """A call needs approval; emitted before the prompt."""
    type: ClassVar[str] = "permission.requested"
    run_id: str
    call_id: str
    tool: str
    preview: str = ""
    capabilities: list[str] = field(default_factory=list)
    session_id: str = ""


@dataclass(slots=True, kw_only=True)
class PermissionDecided(Event):
    """The approval outcome and where it came from."""
    type: ClassVar[str] = "permission.decided"
    run_id: str
    call_id: str
    decision: str
    reason: str = ""
    source: str = "policy"


@dataclass(slots=True, kw_only=True)
class HookInvoked(Event):
    """A hook ran, with its decision and elapsed time."""
    type: ClassVar[str] = "hook.invoked"
    run_id: str
    hook: str
    event: str
    decision: str
    reason: str = ""
    elapsed_ms: int = 0


# --------------------------------------------------------------------------- #
# Sessions and context management
# --------------------------------------------------------------------------- #


@dataclass(slots=True, kw_only=True)
class SessionOpened(Event):
    """Session created or resumed, with its message count."""
    type: ClassVar[str] = "session.opened"
    session_id: str
    mode: str
    resumed: bool = False
    message_count: int = 0


@dataclass(slots=True, kw_only=True)
class SessionClosed(Event):
    """Session was closed explicitly."""
    type: ClassVar[str] = "session.closed"
    session_id: str


@dataclass(slots=True, kw_only=True)
class SessionIndexRebuilt(Event):
    """The SQLite index was rebuilt from disk."""
    type: ClassVar[str] = "session.index_rebuilt"
    sessions: int
    runs: int


@dataclass(slots=True, kw_only=True)
class ContextCompacted(Event):
    """Compaction replaced older turns; before/after token counts."""
    type: ClassVar[str] = "context.compacted"
    run_id: str
    session_id: str = ""
    before_tokens: int = 0
    after_tokens: int = 0
    kept_messages: int = 0


__all__ = [
    "ContextCompacted",
    "Event",
    "HookInvoked",
    "LlmToken",
    "LlmUsage",
    "ModelSelected",
    "PermissionDecided",
    "PermissionRequested",
    "RunFinished",
    "RunStarted",
    "SessionClosed",
    "SessionIndexRebuilt",
    "SessionOpened",
    "StepFinished",
    "StepStarted",
    "ToolBlocked",
    "ToolFailed",
    "ToolFinished",
    "ToolStarted",
    "ToolsPlanned",
]
