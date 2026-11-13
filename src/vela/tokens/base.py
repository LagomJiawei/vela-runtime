"""Token counting primitives.

Estimating tokens as ``len(text) // 4`` under-counts Chinese by roughly a factor
of four, which is exactly the failure mode that makes context management fire at
the wrong moment.  A counter here is a first-class object with a name, so every
token number that reaches a log can be attributed to a concrete tokenizer.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

#: Per-message framing overhead charged by chat APIs (role markers, separators).
MESSAGE_OVERHEAD = 4
#: Per-block framing overhead for content blocks.
BLOCK_OVERHEAD = 3
#: Conservative flattened cost of an image block; providers bill differently.
IMAGE_TOKENS = 1_600
#: Tool schema framing overhead.
TOOL_OVERHEAD = 8


class BaseTokenCounter(ABC):
    """Abstract counter: subclasses only implement :meth:`count_text`."""

    name: str = "base"

    @abstractmethod
    def count_text(self, text: str) -> int:
        """Number of tokens in a plain string."""

    # -- composed counts ---------------------------------------------------

    def count_system(self, system: str | None) -> int:
        if not system:
            return 0
        return self.count_text(system) + MESSAGE_OVERHEAD

    def count_block(self, block: Mapping[str, Any]) -> int:
        """Count one content block, dispatching on its type."""
        block_type = str(block.get("type", ""))
        if block_type in ("text", "input_text"):
            return self.count_text(str(block.get("text", ""))) + BLOCK_OVERHEAD
        if block_type == "thinking":
            return self.count_text(str(block.get("thinking", ""))) + BLOCK_OVERHEAD
        if block_type == "tool_use":
            payload = block.get("input", {})
            serialised = json.dumps(payload, ensure_ascii=False, default=str)
            return (
                self.count_text(str(block.get("name", "")))
                + self.count_text(serialised)
                + BLOCK_OVERHEAD
            )
        if block_type == "tool_result":
            return self._count_tool_result(block) + BLOCK_OVERHEAD
        if block_type in ("image", "image_url"):
            return IMAGE_TOKENS
        # Unknown block type: fall back to its JSON representation.
        return self.count_text(json.dumps(block, ensure_ascii=False, default=str))

    def _count_tool_result(self, block: Mapping[str, Any]) -> int:
        """Count a tool result, including nested text blocks."""
        content = block.get("content", "")
        if isinstance(content, str):
            return self.count_text(content)
        if isinstance(content, list):
            total = 0
            for item in content:
                if isinstance(item, Mapping) and item.get("type") == "text":
                    total += self.count_text(str(item.get("text", "")))
                else:
                    total += self.count_text(json.dumps(item, ensure_ascii=False, default=str))
            return total
        return self.count_text(str(content))

    def count_message(self, message: Mapping[str, Any]) -> int:
        """Count one message's role, content and block overhead."""
        content = message.get("content", "")
        total = MESSAGE_OVERHEAD
        if isinstance(content, str):
            total += self.count_text(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping):
                    total += self.count_block(block)
                else:
                    total += self.count_text(str(block))
        else:
            total += self.count_text(str(content))
        return total

    def count_messages(self, messages: Sequence[Mapping[str, Any]]) -> int:
        return sum(self.count_message(message) for message in messages)

    def count_tool_schema(self, schema: Mapping[str, Any]) -> int:
        body = json.dumps(schema, ensure_ascii=False, default=str)
        return self.count_text(body) + TOOL_OVERHEAD

    def count_tools(self, schemas: Sequence[Mapping[str, Any]]) -> int:
        return sum(self.count_tool_schema(schema) for schema in schemas)

    def count_request(
        self,
        *,
        system: str | None,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> int:
        """Total prompt size for one API call."""
        return (
            self.count_system(system)
            + self.count_messages(messages)
            + self.count_tools(tools)
        )

    def truncate(self, text: str, limit: int, *, marker: str = "\n…[truncated]") -> str:
        """Trim ``text`` so that the result fits ``limit`` tokens.

        Uses bisection on the encoded length rather than a chars-per-token
        guess, so a CJK paragraph and an English paragraph both honour the cap.
        """
        if limit <= 0:
            return ""
        if self.count_text(text) <= limit:
            return text
        if self.count_text(marker) > limit:
            return ""
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            # Measure the final string including the marker: token counts are
            # rounded per call, so `count(prefix) + count(marker)` can exceed the
            # budget by one even when each part fits.
            if self.count_text(text[:mid] + marker) <= limit:
                low = mid
            else:
                high = mid - 1
        return text[:low] + marker


class TokenizerUnavailable(RuntimeError):
    """The requested tokenizer could not be loaded (missing cache / offline)."""


__all__ = [
    "BLOCK_OVERHEAD",
    "BaseTokenCounter",
    "IMAGE_TOKENS",
    "MESSAGE_OVERHEAD",
    "TOOL_OVERHEAD",
    "TokenizerUnavailable",
]
