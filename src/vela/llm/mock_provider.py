"""Deterministic scripted provider.

This is not a toy: it is what makes the repository's demos and integration
tests reproducible offline.  Every end-to-end example (parallel tools, hooks,
session resume) drives the real runtime through this provider, so the evidence
does not depend on a paid API key or on network weather.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vela.llm.base import LlmProvider, ProviderError, TokenCallback
from vela.llm.types import LlmRequest, LlmResponse, ToolCall, Usage
from vela.models import ModelSpec
from vela.tokens.base import BaseTokenCounter


@dataclass(slots=True)
class MockTurn:
    """One scripted assistant turn."""

    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    delay_s: float = 0.0
    error: str | None = None

    def __post_init__(self) -> None:
        parsed = [self._normalise_call(call, index) for index, call in enumerate(self.tool_calls)]
        self.tool_calls = parsed
        if not self.stop_reason:
            self.stop_reason = "tool_use" if parsed else "end_turn"

    @staticmethod
    def _normalise_call(call: dict[str, Any] | Any, index: int) -> dict[str, Any]:
        if not isinstance(call, dict) or "name" not in call:
            raise ValueError(f"mock tool call #{index} needs a name")
        return {
            "id": str(call.get("id") or f"call_{index + 1}"),
            "name": str(call["name"]),
            "input": dict(call.get("input") or {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MockTurn:
        """Build a turn from its JSON representation."""
        calls = data.get("tool_calls") or []
        if not isinstance(calls, list):
            raise ValueError("mock turn tool_calls must be a list")
        return cls(
            text=str(data.get("text") or ""),
            tool_calls=calls,
            stop_reason=str(data.get("stop_reason") or ""),
            input_tokens=data.get("input_tokens"),
            output_tokens=data.get("output_tokens"),
            delay_s=float(data.get("delay_s") or 0.0),
            error=data.get("error"),
        )


class MockProvider(LlmProvider):
    """Replays a fixed script, one turn per call."""

    name = "mock"

    def __init__(
        self,
        spec: ModelSpec,
        *,
        counter: BaseTokenCounter,
        turns: list[MockTurn] | None = None,
        fallback_text: str = "mock script exhausted",
        timeout_s: float = 120.0,
    ) -> None:
        super().__init__(spec, timeout_s=timeout_s)
        self._counter = counter
        self._turns = list(turns or [])
        self._fallback_text = fallback_text
        self._cursor = 0
        self._lock = asyncio.Lock()
        self.calls: list[LlmRequest] = []

    @classmethod
    def from_file(
        cls,
        path: Path,
        spec: ModelSpec,
        *,
        counter: BaseTokenCounter,
    ) -> MockProvider:
        """Load a scripted conversation from disk."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_turns = payload.get("turns", payload) if isinstance(payload, dict) else payload
        if not isinstance(raw_turns, list):
            raise ValueError(f"mock script {path} must be a list or {{'turns': [...]}}")
        turns = [MockTurn.from_dict(item) for item in raw_turns]
        return cls(
            spec,
            counter=counter,
            turns=turns,
            fallback_text=str(payload.get("fallback_text", "mock script exhausted"))
            if isinstance(payload, dict)
            else "mock script exhausted",
        )

    @property
    def remaining(self) -> int:
        return max(0, len(self._turns) - self._cursor)

    async def complete(
        self, request: LlmRequest, on_token: TokenCallback | None = None
    ) -> LlmResponse:
        """Replay the next scripted turn, streaming its text in chunks."""
        async with self._lock:
            self.calls.append(request)
            if self._cursor < len(self._turns):
                turn = self._turns[self._cursor]
                self._cursor += 1
            else:
                turn = MockTurn(text=self._fallback_text)

        if turn.delay_s:
            await asyncio.sleep(turn.delay_s)
        if turn.error:
            raise ProviderError(turn.error)

        text = turn.text
        if text and on_token is not None:
            # Stream in small chunks so the CLI exercises the streaming path.
            for chunk in _chunks(text, 8):
                await on_token(chunk)

        estimated_input = self._counter.count_request(
            system=request.system, messages=request.messages, tools=request.tools
        )
        usage = Usage(
            input_tokens=(
                turn.input_tokens if turn.input_tokens is not None else estimated_input
            ),
            output_tokens=(
                turn.output_tokens
                if turn.output_tokens is not None
                else self._counter.count_text(text)
            ),
            context_window=self.spec.context_window,
            estimated_input_tokens=estimated_input,
        )
        return LlmResponse(
            text=text,
            tool_calls=[
                ToolCall(id=call["id"], name=call["name"], input=call["input"])
                for call in turn.tool_calls
            ],
            stop_reason=turn.stop_reason or "end_turn",
            usage=usage,
            model=self.spec.id,
            provider=self.name,
        )


def _chunks(text: str, size: int) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)]


__all__ = ["MockProvider", "MockTurn"]
