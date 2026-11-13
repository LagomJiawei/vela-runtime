"""Execution context for one agent run.

The context owns the conversation history and the token accounting.  Tool
results are appended as **one** user message in the model's original call
order, even when they were produced concurrently — ordering guarantees that a
transcript stays replayable by any provider.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vela.llm.types import LlmResponse, Usage, assistant_blocks

DEFAULT_SYSTEM = (
    "You are a capable engineering assistant. "
    "Use the available tools to accomplish the user's goal. "
    "When the goal is complete, reply with the final answer and stop calling tools. "
    "Prefer reading before writing, and keep tool calls independent where possible."
)


@dataclass(slots=True)
class ExecutionContext:
    """One run's conversation, token totals and terminal status."""
    run_id: str
    goal: str
    max_steps: int = 24
    messages: list[dict[str, Any]] = field(default_factory=list)
    system_prompt_override: str | None = None
    global_context: str = ""
    project_context: str = ""
    session_notes: str = ""
    step: int = 0
    status: str = "running"  # running | success | failed
    reason: str | None = None
    result: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls_total: int = 0
    #: Set by the compactor when it replaced ``messages`` wholesale, so the
    #: persistence layer rewrites the transcript instead of appending a slice.
    compacted: bool = False

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages = [{"role": "user", "content": self.goal}]

    @classmethod
    def from_history(
        cls,
        *,
        run_id: str,
        goal: str,
        history: list[dict[str, Any]],
        max_steps: int,
        **kwargs: Any,
    ) -> ExecutionContext:
        """Build a context that continues an existing transcript.

        ``history`` already contains the new user message (the session appends it
        before starting the run), so it is used verbatim.
        """
        context = cls(run_id=run_id, goal=goal, max_steps=max_steps, **kwargs)
        if history:
            context.messages = [dict(message) for message in history]
        return context

    # -- prompt ------------------------------------------------------------

    def system_prompt(self) -> str:
        """Compose the system prompt from override, global, project and notes."""
        parts = [self.system_prompt_override or DEFAULT_SYSTEM]
        if self.global_context.strip():
            parts.append("\n\n## Global context\n" + self.global_context.strip())
        if self.project_context.strip():
            parts.append("\n\n## Project context\n" + self.project_context.strip())
        if self.session_notes.strip():
            parts.append(
                "\n\n## Session notes\n"
                + self.session_notes.strip()
                + "\n\nPersist durable facts with note_save."
            )
        return "".join(parts)

    # -- history -----------------------------------------------------------

    def add_assistant(self, response: LlmResponse) -> None:
        """Append the assistant turn verbatim so thinking blocks survive replay."""
        blocks = assistant_blocks(response)
        if blocks:
            self.messages.append({"role": "assistant", "content": blocks})
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens

    def add_tool_results(self, results: list[tuple[str, str, bool]]) -> None:
        """Append every tool result of one step as a single user message.

        ``results`` is ``(tool_call_id, content, is_error)`` in call order.
        """
        if not results:
            return
        blocks: list[dict[str, Any]] = []
        for call_id, content, is_error in results:
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": content,
            }
            if is_error:
                block["is_error"] = True
            blocks.append(block)
        self.messages.append({"role": "user", "content": blocks})

    def add_usage(self, usage: Usage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens

    # -- lifecycle ---------------------------------------------------------

    def is_done(self) -> bool:
        return self.status != "running"

    def mark_success(self, result: str = "") -> None:
        self.status = "success"
        self.result = result

    def mark_failed(self, reason: str) -> None:
        self.status = "failed"
        self.reason = reason

    def last_usage(self) -> tuple[int, int]:
        return self.input_tokens, self.output_tokens


__all__ = ["DEFAULT_SYSTEM", "ExecutionContext"]
