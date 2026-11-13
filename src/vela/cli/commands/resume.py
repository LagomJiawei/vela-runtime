"""``vela resume`` — continue a stored session after a restart."""

from __future__ import annotations

import argparse
import asyncio

from vela.cli import render
from vela.cli.commands.chat import chat_loop
from vela.cli.context import add_common_options, build_runner, load_runtime_config
from vela.errors import VelaError


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela resume`` and its options."""
    parser = subparsers.add_parser(
        "resume", help="continue a session by id (works in a new process)"
    )
    parser.add_argument("session_id")
    parser.add_argument("goal", nargs="?", help="one-off message; omit for interactive mode")
    add_common_options(parser)
    parser.set_defaults(handler=handle)


def handle(args: argparse.Namespace) -> int:
    """Load the session, run one more goal and print the result."""
    config = load_runtime_config(args)
    runner = build_runner(config, args)

    try:
        session, history = runner.sessions.resume(args.session_id)
    except VelaError as exc:
        render.print_error(str(exc))
        return 1

    preamble = (
        f"resumed {session.id} · {len(history)} messages · {session.status}"
    )
    if args.json:
        # Keep stdout parseable: the JSON document must be the only output.
        render.print_status(preamble)
    else:
        print(render.style(preamble, "dim"))
        if session.title:
            print(render.style(f"  title: {session.title}", "dim"))

    if args.goal:
        try:
            result = asyncio.run(
                runner.run(
                    args.goal,
                    session_id=session.id,
                    provider=args.provider,
                    model=args.model,
                    on_token=None if args.quiet or args.json else render.print_token,
                )
            )
        except VelaError as exc:
            render.print_error(str(exc))
            return 1
        if args.json:
            render.print_json(
                {
                    "run_id": result.run_id,
                    "status": result.status,
                    "result": result.result,
                    "steps": result.steps,
                    "session_id": result.session_id,
                }
            )
            return 0 if result.status == "success" else 1
        print()
        print(result.result)
        return 0 if result.status == "success" else 1

    return asyncio.run(chat_loop(runner, session.id, args, config))
