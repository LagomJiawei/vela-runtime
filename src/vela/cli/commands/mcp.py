"""``vela mcp`` — inspect MCP servers, call a tool, or serve this runtime over MCP."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from vela.cli import render
from vela.cli.context import load_runtime_config
from vela.errors import VelaError
from vela.mcp.client import McpClient
from vela.mcp.manager import McpManager
from vela.mcp.server import McpServer


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela mcp`` and its subcommands."""
    parser = subparsers.add_parser("mcp", help="Model Context Protocol servers and tools")
    parser.add_argument("--config", help="explicit config TOML path")
    sub = parser.add_subparsers(dest="mcp_command", metavar="<action>")

    listing = sub.add_parser("list", help="show configured servers (optionally connect)")
    listing.add_argument("--connect", action="store_true", help="start servers and list tools")
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(handler=_list)

    call = sub.add_parser("call", help="call one tool on a configured server")
    call.add_argument("server", help="server name from [mcp.servers.*]")
    call.add_argument("tool", help="remote tool name")
    call.add_argument("--args", default="{}", help="JSON object of arguments")
    call.set_defaults(handler=_call)

    serve = sub.add_parser("serve", help="expose this runtime's tools over MCP (stdio)")
    serve.add_argument(
        "--tools",
        help="comma-separated tool names (default: read-only set)",
    )
    serve.add_argument("--workspace", help="workspace root for tool paths")
    serve.set_defaults(handler=_serve)

    parser.set_defaults(handler=_usage)


def _usage(args: argparse.Namespace) -> int:
    render.print_error("usage: vela mcp {list|call|serve}")
    return 2


def _list(args: argparse.Namespace) -> int:
    """Show configured servers, optionally connecting to list their tools."""
    config = load_runtime_config(args)
    servers = config.mcp.servers
    if not servers:
        print("no MCP servers configured ([mcp.servers.<name>] in config.toml)")
        return 0

    rows: list[dict[str, Any]] = []
    if args.connect:
        async def _run() -> list[dict[str, Any]]:
            manager = McpManager(config.mcp)
            try:
                await manager.start()
                return manager.describe()
            finally:
                await manager.close()

        rows = asyncio.run(_run())
    else:
        rows = [
            {
                "server": name,
                "command": " ".join([server.command, *server.args]).strip(),
                "enabled": server.enabled,
                "connected": False,
                "tools": [],
                "error": "",
            }
            for name, server in sorted(servers.items())
        ]

    if args.json:
        render.print_json(rows)
        return 0

    table = [
        [
            str(row["server"]),
            "yes" if row["enabled"] else "no",
            "yes" if row["connected"] else "-",
            str(row.get("command", "")),
            ", ".join(row.get("tools") or []) or str(row.get("error") or ""),
        ]
        for row in rows
    ]
    print(render.format_table(["server", "enabled", "up", "command", "tools / error"], table))
    if not args.connect:
        print(render.style("  (pass --connect to start servers and list their tools)", "dim"))
    return 0


def _call(args: argparse.Namespace) -> int:
    """Call one remote tool and print its text result."""
    config = load_runtime_config(args)
    server = config.mcp.servers.get(args.server)
    if server is None:
        render.print_error(
            f"unknown MCP server {args.server!r}; configured: "
            f"{', '.join(sorted(config.mcp.servers)) or '<none>'}"
        )
        return 1
    try:
        arguments = json.loads(args.args)
    except json.JSONDecodeError as exc:
        render.print_error(f"--args is not valid JSON: {exc}")
        return 2
    if not isinstance(arguments, dict):
        render.print_error("--args must be a JSON object")
        return 2

    async def _run() -> tuple[str, bool]:
        client = McpClient(server)
        try:
            await client.start()
            return await client.call_tool_text(args.tool, arguments)
        finally:
            await client.close()

    try:
        text, is_error = asyncio.run(_run())
    except VelaError as exc:
        render.print_error(str(exc))
        return 1

    if is_error:
        render.print_error(text)
        return 1
    print(text)
    return 0


def _serve(args: argparse.Namespace) -> int:
    """Expose this runtime's tools over stdio for another MCP client."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    config = load_runtime_config(args)
    workspace = Path(args.workspace).expanduser().resolve() if args.workspace else Path.cwd()
    tools = (
        [name.strip() for name in args.tools.split(",") if name.strip()]
        if args.tools
        else None
    )
    try:
        server = McpServer.from_config(config, workspace=workspace, tools=tools)
    except VelaError as exc:
        render.print_error(str(exc))
        return 1

    print(
        render.style(
            f"serving {', '.join(server.describe()['tools'])} over stdio "
            f"(permissions mode={config.permissions.mode})",
            "dim",
        ),
        file=sys.stderr,
        flush=True,
    )
    asyncio.run(server.serve_stdio())
    return 0
