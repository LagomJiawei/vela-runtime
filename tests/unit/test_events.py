"""Event serialisation: type discriminators, redaction and bus isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from vela.events import EventBus, JsonlTraceWriter, LlmToken, LlmUsage, ToolStarted
from vela.events.bus import collecting_bus


def test_to_record_has_type_discriminator() -> None:
    event = ToolStarted(run_id="r1", call_id="c1", tool="read_file", params={"path": "a.txt"})
    record = event.to_record()
    assert record["type"] == "tool.started"
    assert record["tool"] == "read_file"
    assert record["ts"].endswith("+00:00")


def test_to_record_redacts_credentials() -> None:
    event = ToolStarted(
        run_id="r1",
        call_id="c1",
        tool="shell",
        params={"command": "export API_KEY=supersecretvalue123"},
    )
    command = event.to_record()["params"]["command"]
    assert "supersecretvalue123" not in command


async def test_subscribers_receive_events_in_order() -> None:
    seen: list[str] = []
    bus = EventBus()

    async def first(event: object) -> None:
        seen.append("first")

    def second(event: object) -> None:
        seen.append("second")

    bus.subscribe(first)
    bus.subscribe(second)
    await bus.publish(LlmUsage(run_id="r", step=1, input_tokens=1, output_tokens=1,
                               context_window=1000, context_pct=0.001))
    assert seen == ["first", "second"]


async def test_subscriber_exception_does_not_break_publish() -> None:
    bus = EventBus()
    received: list[object] = []

    async def broken(event: object) -> None:
        raise RuntimeError("boom")

    bus.subscribe(broken)
    bus.subscribe(lambda event: received.append(event))
    await bus.publish(LlmToken(run_id="r", step=0, token="hi"))
    assert len(received) == 1


async def test_strict_bus_propagates() -> None:
    bus = EventBus(strict=True)

    async def broken(event: object) -> None:
        raise RuntimeError("boom")

    bus.subscribe(broken)
    with pytest.raises(RuntimeError):
        await bus.publish(LlmToken(run_id="r", step=0, token="hi"))


async def test_type_filter() -> None:
    bus = EventBus()
    usage: list[object] = []
    bus.subscribe(lambda event: usage.append(event), event_type=LlmUsage)
    bus.subscribe(lambda event: None)
    await bus.publish(LlmToken(run_id="r", step=0, token="x"))
    await bus.publish(
        LlmUsage(run_id="r", step=0, input_tokens=3, output_tokens=2,
                 context_window=100, context_pct=0.03)
    )
    assert len(usage) == 1


async def test_unsubscribe_is_idempotent() -> None:
    bus = EventBus()
    calls: list[object] = []
    remove = bus.subscribe(lambda event: calls.append(event))
    remove()
    remove()
    await bus.publish(LlmToken(run_id="r", step=0, token="x"))
    assert calls == []


async def test_writer_roundtrip_and_token_filtering(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    bus = EventBus()
    writer = JsonlTraceWriter(path, include_tokens=False)
    writer.attach(bus)
    await bus.publish(LlmToken(run_id="r", step=0, token="secret-token"))
    await bus.publish(
        LlmUsage(run_id="r", step=0, input_tokens=5, output_tokens=1,
                 context_window=100, context_pct=0.05)
    )
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 1
    assert '"llm.usage"' in lines[0]


async def test_collecting_bus_helper() -> None:
    sink: list[object] = []
    bus = collecting_bus(sink)  # type: ignore[arg-type]
    await bus.publish(LlmToken(run_id="r", step=0, token="x"))
    assert len(sink) == 1
