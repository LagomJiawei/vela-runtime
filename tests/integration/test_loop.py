"""End-to-end loop behaviour: concurrency, ordering, hooks and blocking."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from vela.agent import AgentLoop, ExecutionContext
from vela.config.models import AgentConfig, PermissionsConfig
from vela.events import EventBus, ToolBlocked, ToolsPlanned
from vela.hooks import CommandGuardHook, HookContext, HookEvent, HookManager, HookOutcome
from vela.llm import MockProvider, MockTurn
from vela.models import resolve_model
from vela.permissions import PermissionManager, PermissionPolicy
from vela.tokens import TokenCounterRegistry
from vela.tools import BaseTool, ToolAccess, ToolContext, ToolRegistry, ToolResult
from vela.tools.builtin import ReadFileTool


class SleepTool(BaseTool):
    """Reads a distinct file after a configurable delay (simulated I/O)."""

    name: ClassVar[str] = "sleep_read"
    description: ClassVar[str] = "read a file slowly"
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "delay": {"type": "number"},
        },
        "required": ["path"],
    }
    capabilities = frozenset({"fs.read"})

    def __init__(self) -> None:
        self.started: list[float] = []
        self.finished: list[float] = []

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.read(ctx.resolve(str(params["path"])))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        self.started.append(time.monotonic())
        await asyncio.sleep(float(params.get("delay", 0.2)))
        self.finished.append(time.monotonic())
        return ToolResult.ok(f"read {params['path']}")


class BoomTool(BaseTool):
    """Tool that always raises, to exercise failure handling."""
    name: ClassVar[str] = "boom"
    description: ClassVar[str] = "always fails"
    input_schema: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    capabilities = frozenset()

    def __init__(self) -> None:
        self.calls = 0

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.none()

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        self.calls += 1
        raise RuntimeError("exploded")


def _provider(turns: list[MockTurn]) -> MockProvider:
    spec = resolve_model("mock-1")
    counter = TokenCounterRegistry(backend="heuristic").for_spec(spec)
    return MockProvider(spec, counter=counter, turns=turns)


def _context(goal: str = "do the thing", max_steps: int = 6) -> ExecutionContext:
    return ExecutionContext(run_id="run-test", goal=goal, max_steps=max_steps)


async def _run(
    turns: list[MockTurn],
    tools: list[BaseTool],
    tmp_path: Path,
    *,
    config: AgentConfig | None = None,
    permissions: PermissionManager | None = None,
    hooks: HookManager | None = None,
) -> tuple[ExecutionContext, list[object]]:
    events: list[object] = []
    bus = EventBus()
    bus.subscribe(events.append)
    loop = AgentLoop(
        _provider(turns),
        ToolRegistry(tools),
        bus,
        config=config or AgentConfig(max_steps=6),
        workspace=tmp_path,
        permissions=permissions,
        hooks=hooks,
    )
    context = _context(max_steps=(config or AgentConfig()).max_steps)
    await loop.run(context)
    return context, events


async def test_parallel_tools_are_faster_than_serial(tmp_path: Path) -> None:
    tool = SleepTool()
    calls = [
        {"name": "sleep_read", "input": {"path": f"f{index}.txt", "delay": 0.2}}
        for index in range(5)
    ]
    turns = [
        MockTurn(tool_calls=calls, stop_reason="tool_use"),
        MockTurn(text="done"),
    ]

    started = time.monotonic()
    context, _ = await _run(
        turns, [tool], tmp_path, config=AgentConfig(max_steps=4, max_tool_concurrency=8)
    )
    parallel_elapsed = time.monotonic() - started
    assert context.status == "success"

    started = time.monotonic()
    await _run(
        turns,
        [SleepTool()],
        tmp_path,
        config=AgentConfig(max_steps=4, max_tool_concurrency=8, parallel_tools="off"),
    )
    serial_elapsed = time.monotonic() - started

    # Five 200 ms tools: ~0.2 s parallel vs ~1.0 s serial.
    assert parallel_elapsed < serial_elapsed / 2
    assert parallel_elapsed < 0.6


async def test_results_are_appended_in_call_order(tmp_path: Path) -> None:
    tool = SleepTool()
    calls = [
        {"id": "call_slow", "name": "sleep_read", "input": {"path": "slow.txt", "delay": 0.15}},
        {"id": "call_fast", "name": "sleep_read", "input": {"path": "fast.txt", "delay": 0.01}},
    ]
    turns = [MockTurn(tool_calls=calls, stop_reason="tool_use"), MockTurn(text="done")]
    context, _ = await _run(turns, [tool], tmp_path)

    tool_message = context.messages[-2]
    assert tool_message["role"] == "user"
    assert [block["tool_use_id"] for block in tool_message["content"]] == [
        "call_slow",
        "call_fast",
    ]
    assert "slow.txt" in tool_message["content"][0]["content"]
    assert "fast.txt" in tool_message["content"][1]["content"]


async def test_conflicting_calls_are_not_parallel(tmp_path: Path) -> None:
    """A write and a read of the same path must not overlap."""
    target = tmp_path / "same.txt"
    target.write_text("x", encoding="utf-8")
    calls = [
        {"name": "write_file", "input": {"path": "same.txt", "content": "y"}},
        {"name": "read_file", "input": {"path": "same.txt"}},
    ]
    turns = [MockTurn(tool_calls=calls, stop_reason="tool_use"), MockTurn(text="done")]
    from vela.tools.builtin import WriteFileTool

    context, events = await _run(turns, [WriteFileTool(), ReadFileTool()], tmp_path)

    planned = [event for event in events if isinstance(event, ToolsPlanned)]
    assert planned[0].parallel is False
    assert len(planned[0].batches) == 2
    assert planned[0].conflicts[0]["reason"] == "write-read"
    # The read observed the write's effect.
    result_block = context.messages[-2]["content"][1]
    assert "y" in result_block["content"]


async def test_parallel_reads_of_the_same_file_are_allowed(tmp_path: Path) -> None:
    """Read-read is not a conflict: concurrent readers cannot corrupt state."""
    (tmp_path / "shared.txt").write_text("x", encoding="utf-8")
    tool = SleepTool()
    calls = [
        {"name": "sleep_read", "input": {"path": "shared.txt", "delay": 0.1}},
        {"name": "sleep_read", "input": {"path": "shared.txt", "delay": 0.1}},
    ]
    turns = [MockTurn(tool_calls=calls, stop_reason="tool_use"), MockTurn(text="done")]
    _, events = await _run(turns, [tool], tmp_path)
    planned = [event for event in events if isinstance(event, ToolsPlanned)]
    assert planned[0].parallel is True
    # Both started before either finished.
    assert tool.started[1] < tool.finished[0]


async def test_hook_blocks_a_tool_call(tmp_path: Path) -> None:
    class Blocker:
        """Hook that blocks every call, to exercise the blocked path."""
        name = "blocker"
        events = frozenset({HookEvent.PRE_TOOL_USE})
        priority = 5
        enabled = True

        async def __call__(self, context: HookContext) -> HookOutcome | None:
            return HookOutcome.block("no reads today")

    hooks = HookManager([Blocker()])
    turns = [
        MockTurn(tool_calls=[{"name": "read_file", "input": {"path": "x.txt"}}],
                 stop_reason="tool_use"),
        MockTurn(text="understood"),
    ]
    (tmp_path / "x.txt").write_text("content", encoding="utf-8")

    context, events = await _run(turns, [ReadFileTool()], tmp_path, hooks=hooks)
    assert context.status == "success"
    result_block = context.messages[-2]["content"][0]
    assert result_block["is_error"] is True
    assert "blocked (hook)" in result_block["content"]
    assert any(isinstance(event, ToolBlocked) and event.stage == "hook" for event in events)


async def test_permission_denial_becomes_tool_error(tmp_path: Path) -> None:
    policy = PermissionPolicy(
        PermissionsConfig(mode="deny", workspace_roots=[str(tmp_path)]), tmp_path
    )
    manager = PermissionManager(policy, asker=None)
    turns = [
        MockTurn(
            tool_calls=[{"name": "read_file", "input": {"path": "../../../etc/passwd"}}],
            stop_reason="tool_use",
        ),
        MockTurn(text="cannot"),
    ]
    context, events = await _run(
        turns, [ReadFileTool()], tmp_path, permissions=manager
    )
    result_block = context.messages[-2]["content"][0]
    assert result_block["is_error"] is True
    assert "blocked (permission)" in result_block["content"]
    assert any(
        isinstance(event, ToolBlocked) and event.stage == "permission" for event in events
    )


async def test_guard_hook_blocks_dangerous_shell(tmp_path: Path) -> None:
    class Noop:
        """Hook that never decides, to exercise pass-through."""
        name = "noop"
        events = frozenset({HookEvent.PRE_TOOL_USE})
        priority = 99
        enabled = True

        async def __call__(self, context: HookContext) -> HookOutcome | None:
            return None

    from vela.tools.builtin import ShellTool

    hooks = HookManager([CommandGuardHook(), Noop()])
    turns = [
        MockTurn(
            tool_calls=[{"name": "shell", "input": {"command": 'bash -c "rm -rf /"'}}],
            stop_reason="tool_use",
        ),
        MockTurn(text="refused"),
    ]
    policy = PermissionPolicy(
        PermissionsConfig(mode="allow", workspace_roots=[str(tmp_path)]), tmp_path
    )
    context, _ = await _run(
        turns,
        [ShellTool()],
        tmp_path,
        permissions=PermissionManager(policy),
        hooks=hooks,
    )
    result_block = context.messages[-2]["content"][0]
    assert result_block["is_error"] is True
    assert "guard hook" in result_block["content"]
    assert not (tmp_path / "should_not_exist").exists()


async def test_tool_exception_is_reported_and_run_continues(tmp_path: Path) -> None:
    boom = BoomTool()
    turns = [
        MockTurn(tool_calls=[{"name": "boom", "input": {}}], stop_reason="tool_use"),
        MockTurn(text="recovered"),
    ]
    context, _ = await _run(
        turns, [boom], tmp_path, config=AgentConfig(max_steps=4, tool_retries=1)
    )
    result_block = context.messages[-2]["content"][0]
    assert result_block["is_error"] is True
    assert "exploded" in result_block["content"]
    assert boom.calls == 2  # one retry for a transient runtime error
    assert context.status == "success"
    assert context.result == "recovered"


async def test_max_steps_terminates(tmp_path: Path) -> None:
    turns = [
        MockTurn(tool_calls=[{"name": "sleep_read", "input": {"path": "a", "delay": 0}}],
                 stop_reason="tool_use")
        for _ in range(10)
    ]
    context, _ = await _run(
        turns, [SleepTool()], tmp_path, config=AgentConfig(max_steps=2)
    )
    assert context.status == "failed"
    assert context.reason == "exceeded_max_steps"
    assert context.step == 2


async def test_empty_tool_list_on_tool_use_ends_cleanly(tmp_path: Path) -> None:
    turns = [MockTurn(text="nothing to do", stop_reason="tool_use")]
    context, _ = await _run(turns, [SleepTool()], tmp_path)
    assert context.status == "success"
    assert context.result == "nothing to do"


async def test_tool_input_schema_is_sent_to_provider(tmp_path: Path) -> None:
    provider = _provider([MockTurn(text="ok")])
    loop = AgentLoop(
        provider,
        ToolRegistry([ReadFileTool()]),
        EventBus(),
        config=AgentConfig(max_steps=2),
        workspace=tmp_path,
    )
    await loop.run(_context())
    assert provider.calls[0].tools[0]["name"] == "read_file"


async def test_llm_failure_marks_run_failed(tmp_path: Path) -> None:
    turns = [MockTurn(error="rate limited")]
    context, _ = await _run(turns, [SleepTool()], tmp_path)
    assert context.status == "failed"
    assert context.reason == "llm_error"
