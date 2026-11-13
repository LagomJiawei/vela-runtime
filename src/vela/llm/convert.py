"""Translation between the internal (Anthropic-shaped) message model and
OpenAI-compatible chat completions.

Doing this at the edge keeps the runtime's history format single-sourced: a
session transcript written while using one provider can be resumed with
another, which is one of the point of a provider registry.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

_FINISH_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}


def _text_of(content: Any) -> str:
    """Flatten a content value into text for providers without blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, Mapping) and block.get("type") in ("text", "input_text")
        )
    return ""


def to_openai_messages(
    system: str | None, messages: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Flatten block-structured history into OpenAI chat messages."""
    converted: list[dict[str, Any]] = []
    if system:
        converted.append({"role": "system", "content": system})

    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")

        if isinstance(content, str):
            converted.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            converted.append({"role": role, "content": str(content)})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                kind = block.get("type")
                if kind == "text":
                    text_parts.append(str(block.get("text", "")))
                elif kind == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(block.get("id", "")),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name", "")),
                                "arguments": json.dumps(
                                    block.get("input") or {}, ensure_ascii=False
                                ),
                            },
                        }
                    )
            entry: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            converted.append(entry)
            continue

        # user: tool results must be their own messages, before any user text
        tool_messages: list[dict[str, Any]] = []
        text_parts = []
        for block in content:
            if not isinstance(block, Mapping):
                continue
            kind = block.get("type")
            if kind == "tool_result":
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id", "")),
                        "content": _text_of(block.get("content", "")),
                    }
                )
            elif kind == "text":
                text_parts.append(str(block.get("text", "")))
        converted.extend(tool_messages)
        if text_parts:
            converted.append({"role": "user", "content": "".join(text_parts)})

    return converted


def to_openai_tools(schemas: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": str(schema.get("name", "")),
                "description": str(schema.get("description", "")),
                "parameters": schema.get("input_schema") or {"type": "object", "properties": {}},
            },
        }
        for schema in schemas
    ]


def from_openai_finish_reason(reason: str | None) -> str:
    return _FINISH_REASONS.get(str(reason), "end_turn")


__all__ = ["from_openai_finish_reason", "to_openai_messages", "to_openai_tools"]
