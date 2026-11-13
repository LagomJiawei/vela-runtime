"""MCP client against the bundled example server."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from vela.config.models import McpServerConfig
from vela.mcp.client import McpClient
from vela.mcp.protocol import INVALID_PARAMS, McpError

SERVER = Path(__file__).resolve().parents[2] / "examples" / "mcp_echo_server.py"


@pytest.fixture
def server_config() -> McpServerConfig:
    return McpServerConfig(
        name="demo",
        command=sys.executable,
        args=[str(SERVER)],
        timeout_s=10.0,
    )


async def test_initialize_and_list_tools(server_config: McpServerConfig) -> None:
    client = McpClient(server_config)
    try:
        await client.start()
        assert client.protocol_version == "2024-11-05"
        assert client.server_info["name"] == "echo-demo"

        tools = await client.list_tools()
        names = {tool["name"] for tool in tools}
        assert names == {"echo", "add", "slow.echo", "fail"}
        echo_schema = next(tool for tool in tools if tool["name"] == "echo")
        assert echo_schema["inputSchema"]["required"] == ["text"]
    finally:
        await client.close()


async def test_call_tool_returns_text(server_config: McpServerConfig) -> None:
    client = McpClient(server_config)
    try:
        await client.start()
        text, is_error = await client.call_tool_text("echo", {"text": "hello mcp"})
        assert text == "hello mcp"
        assert is_error is False

        total, _ = await client.call_tool_text("add", {"a": 2, "b": 3})
        assert total == "5"
    finally:
        await client.close()


async def test_tool_error_flag_is_preserved(server_config: McpServerConfig) -> None:
    client = McpClient(server_config)
    try:
        await client.start()
        text, is_error = await client.call_tool_text("fail", {"message": "nope"})
        assert text == "nope"
        assert is_error is True
    finally:
        await client.close()


async def test_unknown_tool_raises_protocol_error(server_config: McpServerConfig) -> None:
    client = McpClient(server_config)
    try:
        await client.start()
        with pytest.raises(McpError) as excinfo:
            await client.call_tool("does-not-exist", {})
        assert excinfo.value.code == INVALID_PARAMS
        assert "unknown tool" in str(excinfo.value)
    finally:
        await client.close()


async def test_request_timeout(server_config: McpServerConfig) -> None:
    client = McpClient(server_config)
    try:
        await client.start()
        server_config.timeout_s = 0.05  # only the slow call should hit this
        with pytest.raises(McpError, match="timed out"):
            await client.request(
                "tools/call",
                {"name": "slow.echo", "arguments": {"text": "x", "delay_ms": 300}},
            )
    finally:
        await client.close()


async def test_close_is_idempotent(server_config: McpServerConfig) -> None:
    client = McpClient(server_config)
    await client.start()
    await client.close()
    await client.close()
    with pytest.raises(McpError, match="not running"):
        await client.request("ping")


async def test_missing_binary_reports_a_clear_error() -> None:
    client = McpClient(
        McpServerConfig(name="ghost", command="definitely-not-a-binary-xyz", args=[])
    )
    with pytest.raises(McpError, match="cannot start"):
        await client.start()
