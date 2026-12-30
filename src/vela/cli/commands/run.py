"""``vela run`` — execute one agent task."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses

from vela.agent.runner import RunResult
from vela.cli import render
from vela.cli.context import add_common_options, build_runner, load_runtime_config
from vela.errors import VelaError


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela run`` and its options."""
    parser = subparsers.add_parser("run", help="run a single agent task")
    parser.add_argument("goal", nargs="?", help="task description")
    parser.add_argument("-g", "--goal-text", dest="goal_text", help="task description")
    parser.add_argument("--session", help="continue an existing session id")
    parser.add_argument("--mode", choices=["chat", "one_shot"], default="chat")
    add_common_options(parser)
    parser.set_defaults(handler=handle)


def handle(args: argparse.Namespace) -> int:
    """Resolve configuration, execute the goal and print the outcome."""
    goal = args.goal_text or args.goal
    if not goal:
        render.print_error("a goal is required: vela run \"<task>\"")
        return 2

    config = load_runtime_config(args)
    streaming = not (args.quiet or args.json)
    on_token = render.print_token if streaming else None

    runner = build_runner(config, args)
    try:
        result = asyncio.run(
            runner.run(
                goal,
                session_id=args.session,
                provider=args.provider,
                model=args.model,
                mode=args.mode,
                on_token=on_token,
            )
        )
    except VelaError as exc:
        render.print_error(str(exc))
        return 1

    if streaming:
        print()

    if args.json:
        render.print_json(dataclasses.asdict(result))
        return 0 if result.status == "success" else 1

    _print_summary(result, streamed=streaming)
    return 0 if result.status == "success" else 1


def _print_summary(result: RunResult, *, streamed: bool) -> None:
    """Print status, tokens, cost, session and trace for a finished run."""
    status = result.status
    ok = status == "success"
    marker = (
        render.style(render.glyph("✓", "ok"), "green")
        if ok
        else render.style(render.glyph("✗", "FAIL"), "red")
    )
    seconds = result.duration_ms / 1000
    print(
        f"{marker} {status} in {seconds:.1f}s · {result.steps} step(s) · "
        f"{result.tool_calls} tool call(s)"
    )
    if result.reason:
        print(render.style(f"  reason: {result.reason}", "yellow"))
    window = result.metadata.get("context_window", 0)
    pct = (result.input_tokens / window * 100) if window else 0.0
    cost = result.metadata.get("cost_usd")
    cost_note = f" · ${cost:.4f}" if isinstance(cost, (int, float)) else " · cost n/a"
    print(
        render.style(
            f"  tokens in={result.input_tokens} out={result.output_tokens} "
            f"({pct:.1f}% of {window} window, {result.metadata.get('tokenizer')})"
            f"{cost_note}",
            "dim",
        )
    )
    print(render.style(f"  session {result.session_id}", "dim"))
    if result.trace_path:
        print(render.style(f"  trace   {result.trace_path}", "dim"))
    if result.result and not streamed:
        print("\n" + str(result.result))
