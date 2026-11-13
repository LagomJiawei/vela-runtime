"""``vela chat`` — multi-turn session in the terminal."""

from __future__ import annotations

import argparse
import asyncio

from vela.agent.runner import AgentRunner
from vela.cli import render
from vela.cli.context import add_common_options, build_runner, load_runtime_config
from vela.errors import VelaError
from vela.util.time import monotonic_ms

_HELP = """commands:
  /help            show this help
  /session         print the session id and message count
  /history         print the last turns (role + preview)
  /exit, /quit     leave the session
"""


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela chat`` and its options."""
    parser = subparsers.add_parser("chat", help="start or continue a chat session")
    parser.add_argument("--session", help="session id to continue")
    add_common_options(parser)
    parser.set_defaults(handler=handle)


def handle(args: argparse.Namespace) -> int:
    """Read lines, run each turn and print tokens as they stream."""
    config = load_runtime_config(args)
    runner = build_runner(config, args)
    session_id = args.session
    print(render.style("vela chat — /help for commands, /exit to leave", "dim"))
    return asyncio.run(chat_loop(runner, session_id, args, config))


async def chat_loop(
    runner: AgentRunner, session_id: str | None, args: argparse.Namespace, config: object
) -> int:
    while True:
        try:
            message = await asyncio.to_thread(input, render.style("\nyou> ", "cyan"))
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        text = message.strip()
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        if text == "/help":
            print(_HELP)
            continue
        if text == "/session":
            print(
                f"session {session_id or '<new>'} "
                f"({_message_count(runner, session_id)} messages)"
            )
            continue
        if text == "/history":
            _print_history(runner, session_id)
            continue

        started = monotonic_ms()
        print(render.style("assistant> ", "magenta"), end="")
        try:
            result = await runner.run(
                text,
                session_id=session_id,
                provider=args.provider,
                model=args.model,
                on_token=render.print_token,
            )
        except VelaError as exc:
            render.print_error(f"\n{exc}")
            continue
        session_id = result.session_id
        print()
        print(
            render.style(
                f"  [{result.status} · {result.steps} step(s) · "
                f"{int(monotonic_ms() - started)}ms · "
                f"in={result.input_tokens} out={result.output_tokens}]",
                "dim",
            )
        )
        if result.status != "success" and result.reason:
            render.print_error(f"  reason: {result.reason}")


def _message_count(runner: AgentRunner, session_id: str | None) -> int:
    if not session_id:
        return 0
    return len(runner.sessions.history(session_id))


def _print_history(runner: AgentRunner, session_id: str | None, limit: int = 6) -> None:
    if not session_id:
        print("no session yet")
        return
    for message in runner.sessions.history(session_id)[-limit:]:
        role = message.get("role")
        content = message.get("content")
        preview = _preview(content)
        print(f"  {str(role):<9} {preview}")


def _preview(content: object, limit: int = 100) -> str:
    """Print a one-line preview of a tool result."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif block.get("type") == "tool_use":
                    parts.append(f"<{block.get('name')}>")
                elif block.get("type") == "tool_result":
                    parts.append("<tool_result>")
        text = " ".join(parts)
    else:
        text = str(content)
    text = text.replace("\n", " ")
    return text[:limit] + ("…" if len(text) > limit else "")
