#!/usr/bin/env python
"""Minimal MCP server over stdio — used by tests and demos.

Deliberately dependency-free: it implements just enough of the protocol
(``initialize``, ``notifications/initialized``, ``ping``, ``tools/list``,
``tools/call``) to exercise the client end to end.

Nothing may be written to stdout except protocol messages; diagnostics go to
stderr, because a stray ``print`` would be parsed as a message.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the given text back.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "text to echo"}},
            "required": ["text"],
        },
    },
    {
        "name": "add",
        "description": "Add two integers.",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
    {
        "name": "slow.echo",
        "description": "Echo after a delay, to exercise timeouts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "delay_ms": {"type": "integer", "minimum": 0},
            },
            "required": ["text"],
        },
    },
    {
        "name": "fail",
        "description": "Always report an error result.",
        "inputSchema": {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        },
    },
]


def reply(message_id: object, result: Any) -> None:
    _write({"jsonrpc": "2.0", "id": message_id, "result": result})


def fail(message_id: object, code: int, message: str) -> None:
    _write({"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": message}})


def _write(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "echo":
        return {"content": [{"type": "text", "text": str(arguments.get("text", ""))}]}
    if name == "add":
        total = int(arguments.get("a", 0)) + int(arguments.get("b", 0))
        return {"content": [{"type": "text", "text": str(total)}]}
    if name == "slow.echo":
        time.sleep(float(arguments.get("delay_ms", 0)) / 1000)
        return {"content": [{"type": "text", "text": str(arguments.get("text", ""))}]}
    if name == "fail":
        return {
            "content": [{"type": "text", "text": str(arguments.get("message", "failed"))}],
            "isError": True,
        }
    raise KeyError(name)


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            fail(None, -32700, "malformed JSON")
            continue

        method = message.get("method")
        message_id = message.get("id")
        params = message.get("params") or {}

        if message_id is None:
            # Notification; no response is allowed.
            continue

        if method == "initialize":
            reply(
                message_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "echo-demo", "version": "0.1.0"},
                },
            )
        elif method == "ping":
            reply(message_id, {})
        elif method == "tools/list":
            reply(message_id, {"tools": TOOLS})
        elif method == "tools/call":
            name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            try:
                reply(message_id, call_tool(name, dict(arguments)))
            except KeyError:
                fail(message_id, -32602, f"unknown tool: {name}")
        else:
            fail(message_id, -32601, f"unknown method: {method}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

