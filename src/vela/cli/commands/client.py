"""``vela client`` — talk to a running daemon."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from vela.cli import render
from vela.cli.context import load_runtime_config
from vela.daemon.client import DaemonClient
from vela.daemon.protocol import DaemonError, read_state
from vela.errors import VelaError


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela client`` and its subcommands."""
    parser = subparsers.add_parser("client", help="call a running daemon")
    parser.add_argument("--config", help="explicit config TOML path")
    parser.add_argument("--json", action="store_true")
    sub = parser.add_subparsers(dest="client_command", metavar="<action>")

    sub.add_parser("ping", help="check liveness").set_defaults(handler=_ping)

    run = sub.add_parser("run", help="start a run and stream its tokens")
    run.add_argument("goal")
    run.add_argument("--session", help="continue an existing session")
    run.add_argument("--model")
    run.add_argument("--provider")
    run.add_argument("--no-stream", action="store_true")
    run.set_defaults(handler=_run)

    sessions = sub.add_parser("sessions", help="list sessions known to the daemon")
    sessions.add_argument("--limit", type=int, default=20)
    sessions.add_argument("--query")
    sessions.set_defaults(handler=_sessions)

    sub.add_parser("stop", help="ask the daemon to shut down").set_defaults(handler=_stop)

    parser.set_defaults(handler=_usage)


def _usage(args: argparse.Namespace) -> int:
    render.print_error("usage: vela client {ping|run|sessions|stop}")
    return 2


def _state(args: argparse.Namespace) -> Any:
    config = load_runtime_config(args)
    return read_state(config.daemon.state_path)


async def _with_client(args: argparse.Namespace, operation: Any) -> Any:
    """Open a daemon connection, run the operation, always close."""
    state = _state(args)
    client = await DaemonClient.connect(state)
    try:
        return await operation(client)
    finally:
        await client.close()


def _ping(args: argparse.Namespace) -> int:
    """Report daemon liveness, version and active runs."""
    try:
        result = asyncio.run(_with_client(args, lambda client: client.call("ping")))
    except (VelaError, OSError) as exc:
        render.print_error(str(exc))
        return 1
    if args.json:
        render.print_json(result)
    else:
        print(
            f"daemon alive · version {result.get('version')} · pid {result.get('pid')} · "
            f"{result.get('active_runs', 0)} active run(s)"
        )
    return 0


def _run(args: argparse.Namespace) -> int:
    """Stream one daemon run and print its summary."""
    def on_event(payload: dict[str, Any]) -> None:
        if payload.get("type") == "token":
            render.print_token(str(payload.get("text", "")))

    async def operation(client: DaemonClient) -> dict[str, Any]:
        return await client.call(
            "run",
            {
                "goal": args.goal,
                "session_id": args.session,
                "model": args.model,
                "provider": args.provider,
                "stream": not (args.no_stream or args.json),
            },
            on_event=on_event,
        )

    try:
        result = asyncio.run(_with_client(args, operation))
    except (VelaError, OSError) as exc:
        render.print_error(str(exc))
        return 1

    if args.json:
        render.print_json(result)
        return 0 if result.get("status") == "success" else 1

    print()
    print(
        render.style(
            f"  {result.get('status')} · {result.get('steps')} step(s) · "
            f"in={result.get('input_tokens')} out={result.get('output_tokens')} · "
            f"session {result.get('session_id')}",
            "dim",
        )
    )
    return 0 if result.get("status") == "success" else 1


def _sessions(args: argparse.Namespace) -> int:
    """List sessions known to the daemon."""
    try:
        result = asyncio.run(
            _with_client(
                args,
                lambda client: client.call(
                    "sessions.list", {"limit": args.limit, "query": args.query}
                ),
            )
        )
    except (VelaError, OSError) as exc:
        render.print_error(str(exc))
        return 1

    rows = result.get("sessions") or []
    if args.json:
        render.print_json(rows)
        return 0
    if not rows:
        print("no sessions")
        return 0
    table = [
        [
            str(row.get("id")),
            str(row.get("status")),
            str(row.get("message_count")),
            str(row.get("updated_at", ""))[:19],
            str(row.get("title", ""))[:40],
        ]
        for row in rows
    ]
    print(render.format_table(["session", "status", "msgs", "updated", "title"], table))
    return 0


def _stop(args: argparse.Namespace) -> int:
    """Ask the daemon to shut down."""
    try:
        result = asyncio.run(_with_client(args, lambda client: client.call("stop")))
    except DaemonError as exc:
        render.print_error(str(exc))
        return 1
    except (VelaError, OSError) as exc:
        render.print_error(str(exc))
        return 1
    print("daemon stopping" if result.get("stopping") else "daemon did not confirm")
    return 0
