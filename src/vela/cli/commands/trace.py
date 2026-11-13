"""``vela trace`` — inspect a run trace."""

from __future__ import annotations

import argparse
from pathlib import Path

from vela.cli import render
from vela.config.loader import load_config
from vela.tracing import format_event, read_trace, summarize, trace_path


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela trace`` and its options."""
    parser = subparsers.add_parser("trace", help="show the event trace of a run")
    parser.add_argument("run", help="run id or path to a .jsonl trace")
    parser.add_argument("--config", help="explicit config TOML path")
    parser.add_argument("--summary", action="store_true", help="aggregate instead of listing")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="show only the first N events")
    parser.set_defaults(handler=handle)


def handle(args: argparse.Namespace) -> int:
    """Print either every event or an aggregated summary."""
    path = Path(args.run).expanduser()
    if not path.exists():
        config = load_config(explicit=args.config)
        path = trace_path(config, args.run)
    if not path.exists():
        render.print_error(f"trace not found: {args.run}")
        return 1

    records = read_trace(path)
    if args.json:
        render.print_json(records if not args.summary else summarize(records))
        return 0

    if args.summary:
        stats = summarize(records)
        print(render.style(str(path), "bold"))
        print(render.format_kv([
            ("events", stats["events"]),
            ("blocked calls", stats["blocked_calls"]),
            ("failed calls", stats["failed_calls"]),
            ("input tokens", stats.get("input_tokens", 0)),
            ("output tokens", stats.get("output_tokens", 0)),
        ]))
        if stats["tools"]:
            print("\ntools")
            rows = [
                [name, str(info["calls"]), f"{info['total_ms']}ms", f"{info['mean_ms']}ms"]
                for name, info in stats["tools"].items()
            ]
            print(render.format_table(["tool", "calls", "total", "mean"], rows))
        return 0

    shown = records[: args.limit] if args.limit else records
    for record in shown:
        print(format_event(record))
    if args.limit and len(records) > args.limit:
        print(render.style(f"… {len(records) - args.limit} more", "dim"))
    return 0
