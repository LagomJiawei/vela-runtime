"""Shared CLI plumbing: configuration, approval prompt, runner construction."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import TextIO

from vela.agent.runner import AgentRunner
from vela.config.loader import load_config
from vela.config.models import Config
from vela.errors import ConfigError, VelaError
from vela.permissions.manager import PermissionRequest


class CliAsker:
    """Interactive approval prompt.

    A non-interactive stdin (pipe, CI, cron) cannot consent, so it never grants:
    an unattended process must configure ``mode=allow`` explicitly to run tools
    that would otherwise prompt.
    """

    def __init__(self, *, stream: TextIO | None = None) -> None:
        self._stream: TextIO = stream or sys.stderr

    async def ask(self, request: PermissionRequest) -> str:
        """Prompt on the terminal; non-interactive input is refused."""
        if not sys.stdin.isatty():
            print(
                "  no TTY for approval — denying (configure [permissions] mode=allow "
                "for unattended runs)",
                file=self._stream,
                flush=True,
            )
            return "deny_once"

        print("\n── approval required ──────────────────────────────", file=self._stream)
        print(f"  tool       {request.tool}", file=self._stream)
        print(f"  args       {request.preview}", file=self._stream)
        print(f"  capability {request.capability_summary}", file=self._stream)
        print(f"  reason     {request.verdict.reason}", file=self._stream)

        prompt = "  allow? [y]once  [a]lways  [n]o  [d]eny always: "
        answer = (await asyncio.to_thread(input, prompt)).strip().lower()
        return {
            "y": "allow_once",
            "a": "always_allow",
            "n": "deny_once",
            "d": "always_deny",
        }.get(answer, "deny_once")


def load_runtime_config(args: argparse.Namespace) -> Config:
    explicit = getattr(args, "config", None)
    try:
        return load_config(explicit=explicit)
    except ConfigError as exc:
        raise VelaError(f"configuration error: {exc}") from exc


def build_runner(
    config: Config,
    args: argparse.Namespace,
    *,
    workspace: Path | None = None,
    allowed_tools: list[str] | None = None,
) -> AgentRunner:
    return AgentRunner(
        config,
        workspace=workspace or Path.cwd(),
        asker=CliAsker(),
        max_steps=getattr(args, "max_steps", None),
        allowed_tools=allowed_tools,
    )


def run_async(coro: object) -> object:
    return asyncio.run(coro)  # type: ignore[arg-type]


def add_common_options(parser: argparse.ArgumentParser) -> None:
    """Attach the options every command shares."""
    parser.add_argument("--model", help="model id (e.g. gpt-4o, deepseek-chat)")
    parser.add_argument("--provider", help="provider name from configuration")
    parser.add_argument("--config", help="explicit config TOML path")
    parser.add_argument("--max-steps", type=int, help="override the step budget")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--quiet", action="store_true", help="do not stream tokens")


__all__ = [
    "CliAsker",
    "add_common_options",
    "build_runner",
    "load_runtime_config",
    "run_async",
]
