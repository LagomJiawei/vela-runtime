"""MCP server: protocol surface and policy enforcement."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from vela.config.loader import load_config
from vela.config.models import Config, McpServerConfig
from vela.mcp.client import McpClient
from vela.mcp.protocol import INVALID_PARAMS, METHOD_NOT_FOUND, McpError
from vela.mcp.server import McpServer


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return load_config(
        env={"VELA_HOME": str(tmp_path / "home")}, cwd=tmp_path, read_dotenv=False
    )


async def test_initialize_and_tool_listing(config: Config, tmp_path: Path) -> None:
    server = McpServer.from_config(config, workspace=tmp_path)
    init = await server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init is not None
    assert init["result"]["protocolVersion"] == "2024-11-05"
    assert init["result"]["serverInfo"]["name"] == "vela-mcp"

    listing = await server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert listing is not None
    names = {tool["name"] for tool in listing["result"]["tools"]}
    assert names == {"read_file", "list_dir", "glob_files", "grep_files"}
    assert "write_file" not in names
    assert "shell" not in names


async def test_tool_call_reads_a_file(config: Config, tmp_path: Path) -> None:
    config.permissions.mode = "allow"
    (tmp_path / "note.txt").write_text("mcp can read this", encoding="utf-8")
    server = McpServer.from_config(config, workspace=tmp_path, tools=["read_file"])

    response = await server.handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "read_file", "arguments": {"path": "note.txt"}},
        }
    )
    assert response is not None
    result = response["result"]
    assert result["isError"] is False
    assert "mcp can read this" in result["content"][0]["text"]


async def test_policy_denial_is_reported_as_a_tool_error(
    config: Config, tmp_path: Path
) -> None:
    # mode=interactive with no TTY: anything that would prompt is denied.
    server = McpServer.from_config(config, workspace=tmp_path, tools=["read_file"])
    response = await server.handle(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "read_file", "arguments": {"path": "../../etc/passwd"}},
        }
    )
    assert response is not None
    result = response["result"]
    assert result["isError"] is True
    assert "blocked" in result["content"][0]["text"].lower()


async def test_unknown_tool_and_method(config: Config, tmp_path: Path) -> None:
    server = McpServer.from_config(config, workspace=tmp_path)
    unknown_tool = await server.handle(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "rm_rf", "arguments": {}},
        }
    )
    assert unknown_tool is not None
    assert unknown_tool["error"]["code"] == INVALID_PARAMS

    unknown_method = await server.handle(
        {"jsonrpc": "2.0", "id": 6, "method": "resources/list"}
    )
    assert unknown_method is not None
    assert unknown_method["error"]["code"] == METHOD_NOT_FOUND


async def test_notifications_get_no_response(config: Config, tmp_path: Path) -> None:
    server = McpServer.from_config(config, workspace=tmp_path)
    assert await server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_unknown_requested_tools_are_rejected(config: Config, tmp_path: Path) -> None:
    with pytest.raises(McpError, match="unknown tools"):
        McpServer.from_config(config, workspace=tmp_path, tools=["read_file", "nope"])


async def test_stdio_end_to_end_through_the_cli(config: Config, tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "hello.txt").write_text("served over stdio", encoding="utf-8")

    server_config = McpServerConfig(
        name="vela",
        command=sys.executable,
        args=["-m", "vela", "mcp", "serve", "--workspace", str(workspace)],
        env={
            "VELA_HOME": str(tmp_path / "home"),
            "VELA_PERMISSIONS__MODE": "allow",
            "VELA_TOKENS__BACKEND": "heuristic",
        },
        cwd=str(workspace),
        timeout_s=30.0,
    )
    client = McpClient(server_config)
    try:
        await client.start()
        names = {tool["name"] for tool in await client.list_tools()}
        assert "read_file" in names
        text, is_error = await client.call_tool_text("read_file", {"path": "hello.txt"})
        assert is_error is False
        assert "served over stdio" in text
    finally:
        await client.close()
