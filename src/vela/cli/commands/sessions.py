"""``vela sessions`` — list, inspect, rebuild and remove stored sessions."""

from __future__ import annotations

import argparse
import shutil

from vela.cli import render
from vela.config.loader import load_config
from vela.errors import VelaError
from vela.session import SessionManager, build_session_manager


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela sessions`` and its subcommands."""
    parser = subparsers.add_parser("sessions", help="inspect stored sessions")
    parser.add_argument("--config", help="explicit config TOML path")
    sub = parser.add_subparsers(dest="sessions_command", metavar="<action>")

    listing = sub.add_parser("list", help="list recent sessions")
    listing.add_argument("--limit", type=int, default=20)
    listing.add_argument("--query", help="filter by title or id")
    listing.add_argument("--status", choices=["active", "waiting", "closed"])
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(handler=_list)

    show = sub.add_parser("show", help="show one session")
    show.add_argument("session_id")
    show.add_argument("--messages", type=int, default=8, help="how many messages to print")
    show.add_argument("--json", action="store_true")
    show.set_defaults(handler=_show)

    remove = sub.add_parser("rm", help="delete a session and its transcript")
    remove.add_argument("session_id")
    remove.add_argument("--yes", action="store_true", help="confirm deletion")
    remove.set_defaults(handler=_remove)

    rebuild = sub.add_parser("rebuild", help="rebuild the SQLite index from disk")
    rebuild.set_defaults(handler=_rebuild)

    parser.set_defaults(handler=_usage)


def _manager(args: argparse.Namespace) -> SessionManager:
    config = load_config(explicit=getattr(args, "config", None))
    return build_session_manager(config)


def _usage(args: argparse.Namespace) -> int:
    render.print_error("usage: vela sessions {list|show|rm|rebuild}")
    return 2


def _list(args: argparse.Namespace) -> int:
    """Print sessions from the index, newest first."""
    sessions = _manager(args).list_sessions(
        limit=args.limit, query=args.query, status=args.status
    )
    if args.json:
        render.print_json([session.to_dict() for session in sessions])
        return 0
    if not sessions:
        print("no sessions")
        return 0
    rows = [
        [
            session.id,
            str(session.status),
            str(session.message_count),
            session.updated_at[:19],
            session.title[:50] or "(untitled)",
        ]
        for session in sessions
    ]
    print(render.format_table(["session", "status", "msgs", "updated", "title"], rows))
    return 0


def _show(args: argparse.Namespace) -> int:
    """Print metadata, recent messages and run records for one session."""
    manager = _manager(args)
    try:
        session = manager.get(args.session_id)
        history = manager.history(args.session_id)
        runs = manager.runs(args.session_id)
    except VelaError as exc:
        render.print_error(str(exc))
        return 1

    if args.json:
        render.print_json(
            {
                "session": session.to_dict(),
                "runs": runs,
                "messages": history[-args.messages :],
            }
        )
        return 0

    print(render.style(session.id, "bold"))
    print(
        render.format_kv(
            [
                ("title", session.title or "(untitled)"),
                ("status", session.status),
                ("mode", session.mode),
                ("messages", session.message_count),
                ("created", session.created_at[:19]),
                ("updated", session.updated_at[:19]),
                ("workspace", session.cwd),
            ]
        )
    )
    if runs:
        print("\nruns")
        for run in runs:
            print(
                f"  {run['run_id']}  {run['status']:<8} steps={run['steps']}  "
                f"{str(run.get('finished_at') or '')[:19]}"
            )
    print("\nmessages")
    for message in history[-args.messages :]:
        role = str(message.get("role"))
        print(f"  {role:<9} {_preview(message.get('content'))}")
    return 0


def _remove(args: argparse.Namespace) -> int:
    """Delete one session after confirming it exists."""
    manager = _manager(args)
    try:
        session = manager.get(args.session_id)
    except VelaError as exc:
        render.print_error(str(exc))
        return 1

    directory = manager.store.session_dir(session.id)
    if not args.yes:
        print(f"would delete {directory} ({session.message_count} messages)")
        print("re-run with --yes to confirm")
        return 1

    shutil.rmtree(directory, ignore_errors=True)
    manager.index.delete_session(session.id)
    print(f"deleted {session.id}")
    return 0


def _rebuild(args: argparse.Namespace) -> int:
    """Rebuild the index from the session directories."""
    manager = _manager(args)
    sessions, runs = manager.rebuild_index()
    print(f"index rebuilt: {sessions} session(s), {runs} run(s)")
    return 0


def _preview(content: object, limit: int = 110) -> str:
    """Shorten a message for the summary view."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                parts.append(str(block.get("text", "")))
            elif kind == "tool_use":
                parts.append(f"<{block.get('name')}>")
            elif kind == "tool_result":
                parts.append("<tool_result>")
        text = " ".join(parts)
    else:
        text = str(content)
    text = text.replace("\n", " ").strip()
    return text[:limit] + ("…" if len(text) > limit else "")
