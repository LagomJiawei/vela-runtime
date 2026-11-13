"""Trace recording.

Every run gets its own JSONL file: ``<home>/traces/<run_id>.jsonl``.  Reading it
back powers ``vela trace`` without a database, and the file is safe to attach to
a bug report (credentials are redacted at serialisation time).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vela.config.models import Config
from vela.events.bus import EventBus
from vela.events.writer import JsonlTraceWriter
from vela.events.writer import read_trace as _read_trace


def trace_path(config: Config, run_id: str) -> Path:
    return config.paths.traces_dir / f"{run_id}.jsonl"


@dataclass(slots=True)
class TraceRecorder:
    """Writes one JSONL trace per run, redacting as it serialises."""
    path: Path
    writer: JsonlTraceWriter

    @classmethod
    def attach(
        cls,
        config: Config,
        run_id: str,
        bus: EventBus,
        *,
        include_tokens: bool | None = None,
        fsync: bool | None = None,
    ) -> TraceRecorder:
        """Subscribe to the bus and open the run's trace file."""
        config.paths.traces_dir.mkdir(parents=True, exist_ok=True)
        writer = JsonlTraceWriter(
            trace_path(config, run_id),
            include_tokens=(
                config.trace.include_tokens if include_tokens is None else include_tokens
            ),
            fsync=config.trace.fsync if fsync is None else fsync,
        )
        writer.attach(bus)
        return cls(path=trace_path(config, run_id), writer=writer)

    async def close(self) -> None:
        await self.writer.__aexit__()


def read_trace(path: Path) -> list[dict[str, object]]:
    return _read_trace(path)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a trace into the numbers people actually ask for."""
    counts: dict[str, int] = {}
    tool_durations: dict[str, list[int]] = {}
    blocked = 0
    errors = 0
    totals: dict[str, int] = {}

    for record in records:
        kind = str(record.get("type", "unknown"))
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "tool.finished":
            tool = str(record.get("tool", "?"))
            tool_durations.setdefault(tool, []).append(int(record.get("elapsed_ms", 0) or 0))
        elif kind == "tool.blocked":
            blocked += 1
        elif kind == "tool.failed":
            errors += 1
        elif kind == "llm.usage":
            totals["input_tokens"] = totals.get("input_tokens", 0) + int(
                record.get("input_tokens", 0) or 0
            )
            totals["output_tokens"] = totals.get("output_tokens", 0) + int(
                record.get("output_tokens", 0) or 0
            )

    timings = {
        tool: {
            "calls": len(values),
            "total_ms": sum(values),
            "max_ms": max(values) if values else 0,
            "mean_ms": int(sum(values) / len(values)) if values else 0,
        }
        for tool, values in sorted(tool_durations.items())
    }
    return {
        "events": len(records),
        "counts": counts,
        "tools": timings,
        "blocked_calls": blocked,
        "failed_calls": errors,
        **totals,
    }


def format_event(record: dict[str, Any]) -> str:
    """One-line human rendering used by ``vela trace``."""
    kind = record.get("type", "?")
    ts = str(record.get("ts", ""))[11:23]
    if kind == "tools.planned":
        batches = record.get("batches") or []
        shape = " | ".join(f"{len(batch)}" for batch in batches)
        return f"{ts}  {kind:<22} step={record.get('step')} batches=[{shape}]"
    if kind.startswith("tool."):
        tool = record.get("tool", "?")
        extra = ""
        if kind == "tool.finished":
            extra = f"{record.get('elapsed_ms')}ms"
        elif kind == "tool.blocked":
            extra = f"{record.get('stage')}: {record.get('reason')}"
        elif kind == "tool.failed":
            extra = f"{record.get('error_class')}: {str(record.get('message'))[:60]}"
        return f"{ts}  {kind:<22} {tool} {extra}".rstrip()
    if kind == "llm.usage":
        pct = float(record.get("context_pct", 0) or 0) * 100
        return (
            f"{ts}  {kind:<22} in={record.get('input_tokens')} "
            f"out={record.get('output_tokens')} ctx={pct:.1f}%"
        )
    if kind in ("run.started", "run.finished"):
        return f"{ts}  {kind:<22} {record.get('status') or str(record.get('goal'))[:60]}"
    return f"{ts}  {kind}"


__all__ = [
    "TraceRecorder",
    "format_event",
    "read_trace",
    "summarize",
    "trace_path",
]
