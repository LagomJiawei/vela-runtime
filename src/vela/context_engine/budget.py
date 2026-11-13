"""Context budgeting.

Two levers, both driven by the real tokenizer:

* **read-time truncation** — an old tool result that is 40k tokens long is not
  worth replaying in full on every subsequent turn;
* **window reporting** — what the current transcript costs against the model's
  real window, broken down by role, so ``vela doctor`` can answer "why did this
  run hit the ceiling".
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vela.tokens.base import BaseTokenCounter

_TRUNCATION_MARKER = "\n…[tool result truncated: {omitted} characters omitted]"


def truncate_tool_results(
    messages: Sequence[Mapping[str, Any]],
    counter: BaseTokenCounter,
    *,
    limit_tokens: int = 8000,
    keep_tokens: int = 3000,
) -> list[dict[str, Any]]:
    """Trim oversized ``tool_result`` blocks in place (on a copy).

    Truncation is only applied to historical results: the newest message keeps
    its full content so the model can act on what it just received.
    """
    output: list[dict[str, Any]] = [dict(message) for message in messages]
    if limit_tokens <= 0:
        return output

    for message in output[:-1]:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        new_blocks: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                new_blocks.append(block)
                continue
            raw = block.get("content", "")
            if not isinstance(raw, str):
                new_blocks.append(block)
                continue
            if counter.count_text(raw) <= limit_tokens:
                new_blocks.append(block)
                continue
            kept = counter.truncate(raw, keep_tokens, marker="")
            omitted = len(raw) - len(kept)
            marker = _TRUNCATION_MARKER.format(omitted=omitted)
            new_blocks.append({**block, "content": kept + marker})
        message["content"] = new_blocks
    return output


def window_report(
    *,
    counter: BaseTokenCounter,
    messages: Sequence[Mapping[str, Any]],
    system: str | None = None,
    tools: Sequence[Mapping[str, Any]] = (),
    context_window: int = 0,
) -> dict[str, Any]:
    """Token breakdown for a request, with a per-role split."""
    per_role: dict[str, int] = {}
    for message in messages:
        role = str(message.get("role", "unknown"))
        per_role[role] = per_role.get(role, 0) + counter.count_message(message)

    system_tokens = counter.count_system(system)
    tool_tokens = counter.count_tools(tools)
    total = system_tokens + tool_tokens + sum(per_role.values())
    return {
        "tokenizer": counter.name,
        "messages": len(messages),
        "system_tokens": system_tokens,
        "tool_schema_tokens": tool_tokens,
        "message_tokens": per_role,
        "total_tokens": total,
        "context_window": context_window,
        "context_pct": (total / context_window) if context_window else 0.0,
        "fits": context_window <= 0 or total < context_window,
    }


def largest_messages(
    counter: BaseTokenCounter, messages: Sequence[Mapping[str, Any]], limit: int = 5
) -> list[dict[str, Any]]:
    """The most expensive messages — the first place to look when trimming."""

    @dataclass(slots=True)
    class _Scored:
        """One message's token cost, sorted to find the expensive parts of a prompt."""
        index: int
        role: str
        tokens: int
        preview: str

        def as_dict(self) -> dict[str, Any]:
            return {
                "index": self.index,
                "role": self.role,
                "tokens": self.tokens,
                "preview": self.preview,
            }

    scored = [
        _Scored(
            index=index,
            role=str(message.get("role", "unknown")),
            tokens=counter.count_message(message),
            preview=json.dumps(message.get("content"), ensure_ascii=False)[:120],
        )
        for index, message in enumerate(messages)
    ]
    scored.sort(key=lambda item: item.tokens, reverse=True)
    return [item.as_dict() for item in scored[:limit]]


__all__ = ["largest_messages", "truncate_tool_results", "window_report"]
