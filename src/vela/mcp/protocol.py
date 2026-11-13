"""MCP wire protocol: JSON-RPC 2.0 over newline-delimited JSON.

The Model Context Protocol uses one JSON object per line on stdio.  This module
owns the framing, the request/response shapes and the error type, so the client,
the server and the tests all agree on one encoding.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from vela.errors import VelaError

PROTOCOL_VERSION = "2024-11-05"
CLIENT_NAME = "vela"
CLIENT_VERSION = "0.1.0"

#: JSON-RPC error codes used by MCP.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class McpError(VelaError):
    """Transport, protocol or tool error."""

    def __init__(self, message: str, *, code: int = INTERNAL_ERROR, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data

    def __str__(self) -> str:
        return f"[{self.code}] {super().__str__()}"


@dataclass(slots=True)
class JsonRpcRequest:
    """A JSON-RPC request frame."""
    id: int
    method: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": self.id, "method": self.method}
        if self.params:
            payload["params"] = self.params
        return payload


@dataclass(slots=True)
class JsonRpcNotification:
    """A JSON-RPC notification, which expects no response."""
    method: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": self.method}
        if self.params:
            payload["params"] = self.params
        return payload


def encode_message(message: Mapping[str, Any]) -> bytes:
    """Serialise one message as a single line, as stdio transport requires."""
    return (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def decode_message(line: bytes | str) -> dict[str, Any]:
    """Parse one line into a message, raising :class:`McpError` on garbage."""
    text = line.decode("utf-8") if isinstance(line, bytes) else line
    text = text.strip()
    if not text:
        raise McpError("empty message", code=PARSE_ERROR)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise McpError(f"malformed JSON: {exc}", code=PARSE_ERROR) from exc
    if not isinstance(parsed, dict):
        raise McpError("message must be a JSON object", code=INVALID_REQUEST)
    if parsed.get("jsonrpc") != "2.0":
        raise McpError("missing jsonrpc=2.0", code=INVALID_REQUEST)
    return parsed


def success_response(request_id: int | str | None, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def error_response(
    request_id: int | str | None, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    """Build a JSON-RPC error frame."""
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def text_content(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def render_content(blocks: list[Any]) -> str:
    """Flatten MCP content blocks into the text a tool result carries.

    Text is passed through; images and resources are described rather than
    silently dropped, because a model reading "(image omitted)" can still decide
    what to do next.
    """
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "image":
            mime = block.get("mimeType", "image")
            parts.append(f"[image: {mime}]")
        elif kind == "resource":
            resource = block.get("resource") or {}
            parts.append(f"[resource: {resource.get('uri', 'unknown')}]")
        else:
            parts.append(f"[{kind}]")
    return "\n".join(part for part in parts if part)


__all__ = [
    "CLIENT_NAME",
    "CLIENT_VERSION",
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "McpError",
    "PARSE_ERROR",
    "PROTOCOL_VERSION",
    "JsonRpcNotification",
    "JsonRpcRequest",
    "decode_message",
    "encode_message",
    "error_response",
    "render_content",
    "success_response",
    "text_content",
]
