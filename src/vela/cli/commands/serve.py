"""``vela serve`` — run the resident daemon."""

from __future__ import annotations

import argparse
import asyncio
import secrets
import sys
from pathlib import Path

from vela.agent.runner import AgentRunner
from vela.cli import render
from vela.cli.context import load_runtime_config
from vela.daemon.protocol import clear_state
from vela.daemon.server import DaemonServer
from vela.errors import VelaError
from vela.session import build_session_manager


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela serve`` and its options."""
    parser = subparsers.add_parser("serve", help="run the local daemon (loopback TCP)")
    parser.add_argument("--host", help="bind address (default from config, 127.0.0.1)")
    parser.add_argument("--port", type=int, help="port (0 picks a free one)")
    parser.add_argument("--config", help="explicit config TOML path")
    parser.add_argument("--print-token", action="store_true", help="print the access token")
    parser.add_argument("--json", action="store_true", help="machine-readable startup line")
    parser.set_defaults(handler=handle)


def handle(args: argparse.Namespace) -> int:
    """Build the runner factory and run the daemon until stopped."""
    config = load_runtime_config(args)
    workspace = Path.cwd()
    token = secrets.token_urlsafe(32)
    sessions = build_session_manager(config)
    state_path = config.daemon.state_path

    def factory(max_steps: int | None) -> AgentRunner:
        return AgentRunner(
            config,
            workspace=workspace,
            sessions=sessions,
            max_steps=max_steps,
        )

    server = DaemonServer(
        factory,
        token=token,
        host=args.host or config.daemon.host,
        port=config.daemon.port if args.port is None else args.port,
        max_concurrent_runs=config.daemon.max_concurrent_runs,
        state_path=state_path,
        sessions=sessions,
    )

    async def _run() -> None:
        """Start the server, announce the binding and wait for shutdown."""
        state = await server.start()
        payload = {
            "host": state.host,
            "port": state.port,
            "state": str(state_path),
            "pid": state.pid,
        }
        if args.json:
            render.print_json({**payload, "token": token if args.print_token else "<redacted>"})
        else:
            print(f"daemon listening on {state.host}:{state.port}")
            print(render.style(f"  state  {state_path}", "dim"))
            token_hint = "printed above" if args.print_token else "in state file"
            print(render.style(f"  token  {token_hint}", "dim"))
            if args.print_token:
                print(f"  token  {token}")
        try:
            await server.serve_forever()
        finally:
            await server.stop()
            clear_state(state_path)

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        return 0
    except VelaError as exc:
        render.print_error(str(exc))
        return 1
    except OSError as exc:
        render.print_error(f"cannot bind {args.host or config.daemon.host}:{args.port}: {exc}")
        return 1
    finally:
        print(render.style("daemon stopped", "dim"), file=sys.stderr)
    return 0
