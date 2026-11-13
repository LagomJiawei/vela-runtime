"""Provider-neutral request/response types.

The shapes here are deliberately close to the Anthropic Messages API because
its content-block model is the most expressive of the mainstream APIs; OpenAI
payloads are converted into it at the edge (see :mod:`vela.llm.convert`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ToolCall:
    """A model-requested tool invocation, before validation."""
    id: str
    name: str
    input: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Usage:
    """Token counts for one call, with the window they were measured against."""
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    #: Window of the model that produced this usage — never a global default.
    context_window: int = 0
    #: Tokenizer-based estimate of the prompt, for cross-checking provider counts.
    estimated_input_tokens: int = 0

    @property
    def context_pct(self) -> float:
        if self.context_window <= 0:
            return 0.0
        return self.input_tokens / self.context_window

    def cost_usd(self, input_price: float | None, output_price: float | None) -> float | None:
        """Cost of this usage at the given per-million-token prices.

        Returns ``None`` when the model has no price in the catalog — an unknown
        price must stay unknown rather than be reported as zero.  Cached input
        tokens are billed at the full input rate, which over-estimates rather
        than under-estimates when a provider discounts them.
        """
        if input_price is None or output_price is None:
            return None
        return (
            self.input_tokens / 1_000_000 * input_price
            + self.output_tokens / 1_000_000 * output_price
        )


@dataclass(slots=True)
class LlmRequest:
    """Provider-neutral request: model, messages, tools and limits."""
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    system: str | None = None
    max_output_tokens: int = 4096
    temperature: float | None = None
    stream: bool = True


@dataclass(slots=True)
class LlmResponse:
    """Provider-neutral reply: text, tool calls, stop reason and usage."""
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str  # end_turn | tool_use | max_tokens | error
    usage: Usage
    model: str
    provider: str
    #: Reasoning blocks that must be echoed back verbatim on the next turn.
    thinking_blocks: list[dict[str, Any]] = field(default_factory=list)
    raw_stop_reason: str | None = None

    @property
    def wants_tools(self) -> bool:
        return self.stop_reason == "tool_use" and bool(self.tool_calls)


def assistant_blocks(response: LlmResponse) -> list[dict[str, Any]]:
    """Convert a response into the assistant content blocks stored in history."""
    blocks: list[dict[str, Any]] = list(response.thinking_blocks)
    if response.text:
        blocks.append({"type": "text", "text": response.text})
    for call in response.tool_calls:
        blocks.append(
            {"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}
        )
    return blocks


__all__ = ["LlmRequest", "LlmResponse", "ToolCall", "Usage", "assistant_blocks"]
