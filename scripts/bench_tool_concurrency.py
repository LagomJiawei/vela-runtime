"""Measure serial vs dependency-aware parallel tool execution.

The measured path is the production path: a real ``AgentLoop`` schedules the
calls, a real ``ToolExecutor`` runs them, and the same ``ToolAccess`` declarations
drive both runs.  The only difference between the two cases is
``agent.parallel_tools``.

Usage::

    python scripts/bench_tool_concurrency.py            # writes benchmarks/results/
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

REPO = Path(__file__).resolve().parents[1]
try:  # prefer the installed package, fall back to the source tree
    import vela  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(REPO / "src"))

from vela.agent import AgentLoop, ExecutionContext  # noqa: E402
from vela.config.models import AgentConfig  # noqa: E402
from vela.events import EventBus, ToolsPlanned  # noqa: E402
from vela.llm import MockProvider, MockTurn  # noqa: E402
from vela.models import resolve_model  # noqa: E402
from vela.tokens import TokenCounterRegistry  # noqa: E402
from vela.tools import BaseTool, ToolAccess, ToolContext, ToolRegistry, ToolResult  # noqa: E402

TOOL_LATENCY_MS = 200
TOOL_CALLS = 5
CONCURRENCY = 8
REPETITIONS = 3


class IoReadTool(BaseTool):
    """Stands in for a 200 ms network/file read."""

    name: ClassVar[str] = "io_read"
    description: ClassVar[str] = "read a resource with simulated I/O latency"
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "delay_ms": {"type": "number"}},
        "required": ["path"],
    }

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.read(ctx.resolve(str(params["path"])))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        await asyncio.sleep(float(params.get("delay_ms", TOOL_LATENCY_MS)) / 1000)
        return ToolResult.ok(f"read {params['path']}")


class IoWriteTool(BaseTool):
    """Declares a write so the scheduler must order it against a later read."""

    name: ClassVar[str] = "io_write"
    description: ClassVar[str] = "write a resource with simulated I/O latency"
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "delay_ms": {"type": "number"}},
        "required": ["path"],
    }

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.write(ctx.resolve(str(params["path"])))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        await asyncio.sleep(float(params.get("delay_ms", TOOL_LATENCY_MS)) / 1000)
        return ToolResult.ok(f"wrote {params['path']}")


def build_workspace(root: Path) -> list[Path]:
    files = []
    for index in range(TOOL_CALLS):
        path = root / f"resource_{index}.txt"
        path.write_text(f"payload {index}", encoding="utf-8")
        files.append(path)
    return files


def _turns(files: list[Path], delay_ms: int) -> list[MockTurn]:
    calls = [
        {"name": "io_read", "input": {"path": str(path), "delay_ms": delay_ms}}
        for path in files
    ]
    return [MockTurn(tool_calls=calls, stop_reason="tool_use"), MockTurn(text="done")]


async def run_case(workspace: Path, files: list[Path], *, parallel: bool) -> dict[str, Any]:
    spec = resolve_model("mock-1")
    counter = TokenCounterRegistry(backend="heuristic").for_spec(spec)
    elapsed: list[float] = []
    batches: list[list[str]] = []
    conflicts: list[dict[str, str]] = []

    for _ in range(REPETITIONS):
        provider = MockProvider(spec, counter=counter, turns=_turns(files, TOOL_LATENCY_MS))
        bus = EventBus()
        planned: list[ToolsPlanned] = []

        def collect(event: object, sink: list[ToolsPlanned] = planned) -> None:
            if isinstance(event, ToolsPlanned):
                sink.append(event)

        bus.subscribe(collect)
        loop = AgentLoop(
            provider,
            ToolRegistry([IoReadTool()]),
            bus,
            config=AgentConfig(
                max_steps=4,
                parallel_tools="auto" if parallel else "off",
                max_tool_concurrency=CONCURRENCY,
            ),
            workspace=workspace,
        )
        context = ExecutionContext(run_id="bench", goal="read five resources", max_steps=4)
        started = time.monotonic()
        await loop.run(context)
        elapsed.append((time.monotonic() - started) * 1000)
        if planned:
            batches = planned[0].batches
            conflicts = planned[0].conflicts

    return {
        "mode": "parallel" if parallel else "serial",
        "runs_ms": [round(value, 1) for value in elapsed],
        "median_ms": round(statistics.median(elapsed), 1),
        "batches": batches,
        "batch_count": len(batches),
        "conflicts": conflicts,
    }


async def run_conflict_case(workspace: Path) -> dict[str, Any]:
    """A write, an independent read and a read of the written path.

    Expect two batches: the dependent read cannot share the writer's batch, the
    independent read can share either.
    """
    spec = resolve_model("mock-1")
    counter = TokenCounterRegistry(backend="heuristic").for_spec(spec)
    target = workspace / "conflict.txt"
    provider = MockProvider(
        spec,
        counter=counter,
        turns=[
            MockTurn(
                tool_calls=[
                    {"name": "io_write",
                     "input": {"path": str(target), "delay_ms": 50}},
                    {"name": "io_read",
                     "input": {"path": str(workspace / "other.txt"), "delay_ms": 50}},
                    {"name": "io_read",
                     "input": {"path": str(target), "delay_ms": 50}},
                ],
                stop_reason="tool_use",
            ),
            MockTurn(text="done"),
        ],
    )
    bus = EventBus()
    planned: list[ToolsPlanned] = []
    bus.subscribe(
        lambda event: planned.append(event) if isinstance(event, ToolsPlanned) else None
    )
    loop = AgentLoop(
        provider,
        ToolRegistry([IoReadTool(), IoWriteTool()]),
        bus,
        config=AgentConfig(max_steps=4, max_tool_concurrency=CONCURRENCY),
        workspace=workspace,
    )
    started = time.monotonic()
    await loop.run(ExecutionContext(run_id="bench-conflict", goal="write then read", max_steps=4))
    elapsed = (time.monotonic() - started) * 1000
    plan = planned[0]
    return {
        "calls": 3,
        "batch_count": len(plan.batches),
        "parallel": plan.parallel,
        "batches": plan.batches,
        "conflicts": plan.conflicts,
        "elapsed_ms": round(elapsed, 1),
    }


async def collect_report() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="vela-bench-") as tmp:
        workspace = Path(tmp)
        files = build_workspace(workspace)
        (workspace / "other.txt").write_text("x", encoding="utf-8")

        serial = await run_case(workspace, files, parallel=False)
        parallel = await run_case(workspace, files, parallel=True)
        conflict = await run_conflict_case(workspace)

    speedup = serial["median_ms"] / parallel["median_ms"] if parallel["median_ms"] else 0.0
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": sys.platform,
        "tool_latency_ms": TOOL_LATENCY_MS,
        "tool_calls": TOOL_CALLS,
        "max_concurrency": CONCURRENCY,
        "repetitions": REPETITIONS,
        "serial": serial,
        "parallel": parallel,
        "speedup": round(speedup, 2),
        "overhead_ms": round(parallel["median_ms"] - TOOL_LATENCY_MS, 1),
        "conflict_case": conflict,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "benchmarks" / "results" / "tool_concurrency.json",
    )
    args = parser.parse_args()
    report = asyncio.run(collect_report())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"{TOOL_CALLS} tools × {TOOL_LATENCY_MS} ms, median of {REPETITIONS} runs")
    print(f"  serial   {report['serial']['median_ms']:>7.1f} ms  "
          f"({report['serial']['batch_count']} batch(es))")
    print(f"  parallel {report['parallel']['median_ms']:>7.1f} ms  "
          f"({report['parallel']['batch_count']} batch(es))")
    print(f"  speedup  {report['speedup']}×")
    print(f"  conflict case: {report['conflict_case']['batch_count']} batch(es), "
          f"parallel={report['conflict_case']['parallel']}")
    print(f"  written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
