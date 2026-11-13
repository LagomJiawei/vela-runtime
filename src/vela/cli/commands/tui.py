"""``vela tui`` — interactive terminal UI (requires the ``tui`` extra)."""

from __future__ import annotations

import argparse
from pathlib import Path

from vela.agent.runner import AgentRunner
from vela.cli import render
from vela.cli.context import load_runtime_config
from vela.errors import VelaError
from vela.permissions.manager import PermissionAsker


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela tui`` and its options."""
    parser = subparsers.add_parser("tui", help="interactive terminal UI")
    parser.add_argument("--session", help="session id to continue")
    parser.add_argument("--model", help="model id")
    parser.add_argument("--provider", help="provider name")
    parser.add_argument("--max-steps", type=int, help="override the step budget")
    parser.add_argument("--config", help="explicit config TOML path")
    parser.set_defaults(handler=handle)


def handle(args: argparse.Namespace) -> int:
    """Build the app around a fresh runner and start it."""
    try:
        from vela.tui.app import build_app
    except ImportError:
        render.print_error("the terminal UI needs Textual: pip install 'vela-runtime[tui]'")
        return 1

    config = load_runtime_config(args)
    workspace = Path.cwd()

    def factory(asker: PermissionAsker) -> AgentRunner:
        return AgentRunner(
            config,
            workspace=workspace,
            asker=asker,
            max_steps=args.max_steps,
        )

    app = build_app(
        factory,
        session_id=args.session,
        provider=args.provider,
        model=args.model,
    )
    try:
        app.run()
    except VelaError as exc:
        render.print_error(str(exc))
        return 1
    return 0
