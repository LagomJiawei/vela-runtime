"""Context compaction.

When a transcript approaches the model's window, the older half is replaced by a
structured handoff summary while the most recent turns are kept verbatim.

Two details that matter:

* the split point is moved to a real turn boundary, so a ``tool_result`` never
  ends up separated from the ``tool_use`` that produced it;
* the benefit is measured with the model's tokenizer — if the summary does not
  actually reduce the count, compaction is abandoned rather than performed for
  its own sake.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vela.agent.context import ExecutionContext
from vela.events.bus import EventBus
from vela.events.models import ContextCompacted
from vela.llm.base import ChatModel
from vela.llm.types import LlmRequest
from vela.tokens.base import BaseTokenCounter

logger = logging.getLogger(__name__)

_SUMMARY_PROMPT = """\
Compress the conversation below into a handoff summary for another assistant that
will continue the task. Use exactly these sections:

## 1. Goal
## 2. Completed work (files, commands, decisions)
## 3. Constraints and discoveries
## 4. Current state
## 5. Remaining work
## 6. Critical values (ids, paths, exact error strings)

Be concise. Omit reasoning, keep conclusions.
"""

_SYSTEM = "You compress agent transcripts into faithful handoff summaries."


@dataclass(slots=True)
class CompactionResult:
    """Outcome of a compaction attempt: new messages and measured savings."""
    summary: str
    before_tokens: int
    after_tokens: int
    removed_messages: int
    kept_messages: int

    @property
    def saved_tokens(self) -> int:
        return max(0, self.before_tokens - self.after_tokens)

    @property
    def saved_pct(self) -> float:
        if self.before_tokens <= 0:
            return 0.0
        return self.saved_tokens / self.before_tokens


class Compactor:
    """Replaces older turns with a summary as the prompt nears the window."""
    def __init__(
        self,
        *,
        counter: BaseTokenCounter,
        bus: EventBus | None = None,
        keep_recent_turns: int = 4,
        session_id: str = "",
        on_summary: Callable[[str], None] | None = None,
        on_replace: Callable[[list[dict[str, Any]]], None] | None = None,
        min_reduction: float = 0.1,
    ) -> None:
        self._counter = counter
        self._bus = bus
        self._keep_recent_turns = max(1, keep_recent_turns)
        self._session_id = session_id
        self._on_summary = on_summary
        self._on_replace = on_replace
        self._min_reduction = min_reduction

    async def compact(
        self,
        context: ExecutionContext,
        provider: ChatModel,
        *,
        focus: str = "",
    ) -> CompactionResult | None:
        """Summarise older turns if the result actually shrinks the prompt."""
        messages = list(context.messages)
        if len(messages) < 4:
            return None

        split = self._split_index(messages)
        if split <= 0 or split >= len(messages):
            return None

        prefix, recent = messages[:split], messages[split:]
        before = self._counter.count_messages(messages)

        prompt = _SUMMARY_PROMPT
        if focus.strip():
            prompt += f"\n\nPay particular attention to: {focus.strip()}"
        try:
            response = await provider.complete(
                LlmRequest(
                    model=provider.model,
                    messages=[
                        {"role": "user", "content": prompt + "\n\n---\n\n" + _render(prefix)}
                    ],
                    tools=[],
                    system=_SYSTEM,
                    max_output_tokens=2048,
                    stream=False,
                )
            )
        except Exception:
            logger.exception("compaction summarisation failed")
            return None

        summary = response.text.strip()
        if not summary:
            logger.warning("compaction produced an empty summary")
            return None

        replacement: list[dict[str, Any]] = [
            {"role": "user", "content": "## Handoff summary\n" + summary},
            {"role": "assistant", "content": "Understood — continuing from that summary."},
            *recent,
        ]
        after = self._counter.count_messages(replacement)

        # A summary that barely saves tokens costs an extra model call and loses
        # detail: replace the transcript only when the reduction is material.
        if before > 0 and (before - after) / before < self._min_reduction:
            logger.info(
                "compaction skipped: %d -> %d tokens is not a sufficient reduction", before, after
            )
            return None

        context.messages = replacement
        context.compacted = True

        if self._on_summary is not None:
            try:
                self._on_summary(summary)
            except Exception:
                logger.exception("failed to persist compaction summary")
        if self._on_replace is not None:
            try:
                self._on_replace(replacement)
            except Exception:
                logger.exception("failed to rewrite transcript after compaction")

        result = CompactionResult(
            summary=summary,
            before_tokens=before,
            after_tokens=after,
            removed_messages=len(prefix),
            kept_messages=len(recent) + 2,
        )
        if self._bus is not None:
            await self._bus.publish(
                ContextCompacted(
                    run_id=context.run_id,
                    session_id=self._session_id,
                    before_tokens=before,
                    after_tokens=after,
                    kept_messages=result.kept_messages,
                )
            )
        logger.info(
            "compacted run=%s %d -> %d tokens (%d messages removed)",
            context.run_id, before, after, len(prefix),
        )
        return result

    # -- split selection ---------------------------------------------------

    def _split_index(self, messages: Sequence[dict[str, Any]]) -> int:
        """Index of the first message to keep verbatim.

        Only a plain user message is an acceptable boundary: keeping a
        ``tool_result`` without its ``tool_use`` would produce an invalid request.
        """
        target = len(messages) - self._keep_recent_turns * 2
        index = max(0, target)
        while index < len(messages):
            message = messages[index]
            if message.get("role") == "user" and isinstance(message.get("content"), str):
                return index
            index += 1
        return 0


def _render(messages: Sequence[dict[str, Any]]) -> str:
    """Render messages into the plain text the summariser reads."""
    chunks: list[str] = []
    for message in messages:
        role = str(message.get("role", "unknown")).upper()
        content = message.get("content", "")
        if isinstance(content, str):
            chunks.append(f"[{role}]\n{content}")
            continue
        if isinstance(content, list):
            blocks: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "text":
                    blocks.append(str(block.get("text", "")))
                elif kind == "tool_use":
                    blocks.append(
                        f"<tool_call name={block.get('name')} id={block.get('id')}>\n"
                        f"{block.get('input', {})}\n</tool_call>"
                    )
                elif kind == "tool_result":
                    blocks.append(
                        f"<tool_result id={block.get('tool_use_id')}>\n"
                        f"{str(block.get('content', ''))[:2000]}\n</tool_result>"
                    )
            chunks.append(f"[{role}]\n" + "\n".join(blocks))
    return "\n\n".join(chunks)


__all__ = ["CompactionResult", "Compactor"]
