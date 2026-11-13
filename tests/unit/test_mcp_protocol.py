"""MCP framing: JSON-RPC envelopes, content rendering, provider-safe names."""

from __future__ import annotations

import pytest

from vela.mcp.protocol import (
    PARSE_ERROR,
    McpError,
    decode_message,
    encode_message,
    error_response,
    render_content,
    success_response,
    text_content,
)
from vela.mcp.tool import tool_name


def test_encode_decode_roundtrip() -> None:
    payload = {"jsonrpc": "2.0", "id": 7, "method": "tools/list"}
    line = encode_message(payload)
    assert line.endswith(b"\n")
    assert line.count(b"\n") == 1
    assert decode_message(line) == payload


def test_decode_rejects_malformed_json() -> None:
    with pytest.raises(McpError) as excinfo:
        decode_message(b"{not json")
    assert excinfo.value.code == PARSE_ERROR


def test_decode_rejects_missing_envelope() -> None:
    with pytest.raises(McpError):
        decode_message(b'{"id": 1, "result": {}}')


def test_response_helpers() -> None:
    assert success_response(1, {"ok": True})["result"] == {"ok": True}
    error = error_response(2, -32601, "nope")
    assert error["error"] == {"code": -32601, "message": "nope"}


def test_render_content_preserves_information() -> None:
    rendered = render_content(
        [
            text_content("hello"),
            {"type": "image", "mimeType": "image/png"},
            {"type": "resource", "resource": {"uri": "file:///tmp/a.txt"}},
            {"type": "audio"},
            "raw",
        ]
    )
    assert "hello" in rendered
    assert "[image: image/png]" in rendered
    assert "[resource: file:///tmp/a.txt]" in rendered
    assert "[audio]" in rendered
    assert "raw" in rendered


def test_tool_name_is_provider_safe() -> None:
    assert tool_name("mcp", "demo", "echo") == "mcp__demo__echo"
    assert tool_name("mcp", "demo", "slow.echo") == "mcp__demo__slow_echo"
    assert tool_name("mcp", "demo", "a" * 200).__len__() == 64


def test_tool_name_keeps_a_usable_fallback() -> None:
    assert tool_name("", "", "...") == "___"
