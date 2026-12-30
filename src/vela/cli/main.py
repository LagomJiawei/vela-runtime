"""Command line entry point.

Subcommands are imported lazily: ``vela --version`` and ``vela --help`` must not
pull in the LLM stack (or require credentials) just to print a string.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from vela import __version__
from vela.cli import render
from vela.errors import VelaError


def build_parser() -> argparse.ArgumentParser:
    """Build the full command tree; register modules in display order."""
    parser = argparse.ArgumentParser(
        prog="vela",
        description="vela-runtime — dependency-aware agent runtime",
        epilog="Run 'vela <command> --help' for command options.",
    )
    parser.add_argument("--version", action="version", version=f"vela-runtime {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    from vela.cli.commands import (
        chat,
        client,
        doctor,
        mcp,
        resume,
        run,
        serve,
        sessions,
        tokens,
        trace,
        tui,
    )

    for module in (
        run,
        chat,
        resume,
        sessions,
        tokens,
        trace,
        mcp,
        serve,
        client,
        tui,
        doctor,
    ):
        module.register(subparsers)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, dispatch to the handler and return its exit code."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    render.ensure_safe_output()
    if not arguments:
        build_parser().print_help()
        return 2

    parser = build_parser()
    args = parser.parse_args(arguments)

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2

    try:
        return int(handler(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        print()
        return 130
    except VelaError as exc:
        render.print_error(str(exc))
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
