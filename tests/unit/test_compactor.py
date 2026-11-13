"""Compaction: turn-boundary splits, measured savings and refusal to shrink."""

from __future__ import annotations

from vela.agent.context import ExecutionContext
from vela.context_engine import Compactor
from vela.context_engine.budget import (
    largest_messages,
    truncate_tool_results,
    window_report,
)
from vela.events import ContextCompacted, EventBus
from vela.llm import LlmRequest, LlmResponse, MockProvider, MockTurn, Usage
from vela.models import resolve_model
from vela.tokens import CalibratedCounter, TokenCounterRegistry


class SummaryProvider:
    """Provider stub that returns a fixed summary."""

    name = "stub"
    model = "stub-1"
    context_window = 8000

    def __init__(self, summary: str = "SUMMARY", *, fail: bool = False) -> None:
        self.summary = summary
        self.fail = fail
        self.requests: list[LlmRequest] = []

    async def complete(self, request: LlmRequest, on_token: object = None) -> LlmResponse:
        self.requests.append(request)
        if self.fail:
            raise RuntimeError("summary failed")
        return LlmResponse(
            text=self.summary,
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=100, output_tokens=10, context_window=8000),
            model=self.model,
            provider=self.name,
        )


def long_context(turns: int = 8, body: str = "内容" * 200) -> ExecutionContext:
    context = ExecutionContext(run_id="r", goal="start", max_steps=5)
    for index in range(turns):
        context.messages.append({"role": "assistant", "content": f"step {index}"})
        context.messages.append({"role": "user", "content": body})
    return context


async def test_compaction_replaces_old_turns_with_summary() -> None:
    counter = CalibratedCounter()
    bus = EventBus()
    events: list[object] = []
    bus.subscribe(events.append)
    compactor = Compactor(counter=counter, bus=bus, keep_recent_turns=2)
    context = long_context()
    before_count = len(context.messages)

    result = await compactor.compact(context, SummaryProvider())
    assert result is not None
    assert result.after_tokens < result.before_tokens
    assert len(context.messages) < before_count
    assert context.compacted is True
    assert context.messages[0]["content"].startswith("## Handoff summary")
    assert any(isinstance(event, ContextCompacted) for event in events)


async def test_compaction_keeps_recent_messages_verbatim() -> None:
    counter = CalibratedCounter()
    compactor = Compactor(counter=counter, keep_recent_turns=2)
    context = long_context()
    original_tail = [dict(message) for message in context.messages[-3:]]

    await compactor.compact(context, SummaryProvider())
    assert context.messages[-3:] == original_tail
    assert context.messages[1]["content"] == "Understood — continuing from that summary."


async def test_compaction_never_orphans_tool_results() -> None:
    counter = CalibratedCounter()
    compactor = Compactor(counter=counter, keep_recent_turns=1)
    context = ExecutionContext(run_id="r", goal="g")
    context.messages = [
        {"role": "user", "content": "start " + "x" * 2000},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "read_file", "input": {}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "result " * 500},
        ]},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "next " + "y" * 2000},
    ]

    await compactor.compact(context, SummaryProvider())
    # The first message after the handoff pair must be a plain user message.
    assert isinstance(context.messages[2]["content"], str)


async def test_compaction_abandoned_when_not_worthwhile() -> None:
    counter = CalibratedCounter()
    compactor = Compactor(counter=counter, keep_recent_turns=4, min_reduction=0.99)
    context = long_context(turns=3)
    original = list(context.messages)
    result = await compactor.compact(context, SummaryProvider(summary="短"))
    assert result is None
    assert context.messages == original


async def test_compaction_survives_provider_failure() -> None:
    counter = CalibratedCounter()
    compactor = Compactor(counter=counter, keep_recent_turns=1)
    context = long_context()
    original = list(context.messages)
    result = await compactor.compact(context, SummaryProvider(fail=True))
    assert result is None
    assert context.messages == original


async def test_compaction_too_short_is_noop() -> None:
    compactor = Compactor(counter=CalibratedCounter())
    context = ExecutionContext(run_id="r", goal="g")
    assert await compactor.compact(context, SummaryProvider()) is None


async def test_summary_is_persisted_via_callback() -> None:
    saved: list[str] = []
    replaced: list[list[dict[str, object]]] = []
    compactor = Compactor(
        counter=CalibratedCounter(),
        keep_recent_turns=1,
        on_summary=saved.append,
        on_replace=replaced.append,
    )
    context = long_context()
    await compactor.compact(context, SummaryProvider(summary="handoff text"))
    assert saved == ["handoff text"]
    assert len(replaced) == 1


def test_truncate_tool_results_only_touches_history() -> None:
    counter = CalibratedCounter()
    big = "结果" * 3000
    messages = [
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": big},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t2", "content": big},
        ]},
    ]
    trimmed = truncate_tool_results(messages, counter, limit_tokens=100, keep_tokens=50)
    assert len(trimmed[0]["content"][0]["content"]) < len(big)
    assert "truncated" in trimmed[0]["content"][0]["content"]
    assert trimmed[1]["content"][0]["content"] == big  # newest untouched


def test_window_report_breaks_down_tokens() -> None:
    counter = CalibratedCounter()
    report = window_report(
        counter=counter,
        messages=[{"role": "user", "content": "你好"}, {"role": "assistant", "content": "hi"}],
        system="be brief",
        tools=[],
        context_window=1000,
    )
    assert report["total_tokens"] > 0
    assert report["message_tokens"]["user"] > 0
    assert report["fits"] is True
    assert report["context_pct"] < 1


def test_largest_messages_sorted() -> None:
    counter = CalibratedCounter()
    messages = [
        {"role": "user", "content": "short"},
        {"role": "user", "content": "长" * 500},
    ]
    top = largest_messages(counter, messages, limit=2)
    assert top[0]["index"] == 1


def test_compactor_uses_real_counter() -> None:
    """Token accounting must come from the counter, not a character estimate."""
    counter = TokenCounterRegistry(backend="heuristic").for_model("claude-sonnet-4-5")
    compactor = Compactor(counter=counter, keep_recent_turns=1)
    assert compactor._counter.name == counter.name


def test_mock_provider_still_available_for_demos() -> None:
    spec = resolve_model("mock-1")
    provider = MockProvider(
        spec,
        counter=TokenCounterRegistry(backend="heuristic").for_spec(spec),
        turns=[MockTurn(text="x")],
    )
    assert provider.remaining == 1
