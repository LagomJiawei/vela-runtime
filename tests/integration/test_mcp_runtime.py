"""Running an agent whose tool set comes from an MCP server."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from vela.agent.runner import AgentRunner
from vela.config.loader import load_config
from vela.config.models import Config, McpServerConfig, ProviderConfig
from vela.errors import VelaError
from vela.llm import MockProvider, MockTurn
from vela.llm.registry import ProviderRegistry
from vela.models import resolve_model
from vela.tokens import TokenCounterRegistry

SERVER = Path(__file__).resolve().parents[2] / "examples" / "mcp_echo_server.py"


class FixedProviderRegistry(ProviderRegistry):
    """One shared provider so scripted turns advance per call."""
    def __init__(self, provider: MockProvider) -> None:
        self._shared = provider

    def resolve(self, *, provider: str | None = None, model: str | None = None) -> MockProvider:
        return self._shared

    def available_providers(self) -> list[str]:
        return ["mock"]

    def describe(self) -> list[dict[str, Any]]:
        return []


def make_config(tmp_path: Path) -> Config:
    config = load_config(
        env={"VELA_HOME": str(tmp_path / "home")}, cwd=tmp_path, read_dotenv=False
    )
    config.llm.provider = "mock"
    config.llm.providers["mock"] = ProviderConfig(
        name="mock", kind="mock", default_model="mock-1"
    )
    config.llm.default_model = "mock-1"
    config.permissions.mode = "allow"
    config.mcp.enabled = True
    config.mcp.servers["demo"] = McpServerConfig(
        name="demo", command=sys.executable, args=[str(SERVER)], timeout_s=20.0
    )
    return config


def provider(turns: list[dict[str, Any]]) -> MockProvider:
    spec = resolve_model("mock-1")
    counter = TokenCounterRegistry(backend="heuristic").for_spec(spec)
    return MockProvider(
        spec, counter=counter, turns=[MockTurn.from_dict(turn) for turn in turns]
    )


async def test_mcp_tools_are_callable_from_the_loop(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    turns: list[dict[str, Any]] = [
        {
            "tool_calls": [
                {"name": "mcp__demo__echo", "input": {"text": "through mcp"}}
            ]
        },
        {"text": "done"},
    ]
    runner = AgentRunner(
        config,
        workspace=workspace,
        env={},
        providers=FixedProviderRegistry(provider(turns)),
    )
    result = await runner.run("use the mcp tool")

    assert result.status == "success"
    history = runner.sessions.history(result.session_id or "")
    blocks = [
        block
        for message in history
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    assert blocks and blocks[0].get("is_error", False) is False
    assert "through mcp" in blocks[0]["content"]


async def test_unavailable_server_degrades_the_tool_set(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.mcp.servers["demo"] = McpServerConfig(
        name="demo", command="definitely-not-a-binary-xyz", args=[], timeout_s=2.0
    )
    workspace = tmp_path / "ws"
    workspace.mkdir()

    runner = AgentRunner(
        config,
        workspace=workspace,
        env={},
        providers=FixedProviderRegistry(provider([{"text": "still works"}])),
    )
    result = await runner.run("carry on without mcp")
    assert result.status == "success"
    assert result.result == "still works"


async def test_strict_mode_aborts_when_a_server_is_missing(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.mcp.strict = True
    config.mcp.servers["demo"] = McpServerConfig(
        name="demo", command="definitely-not-a-binary-xyz", args=[], timeout_s=2.0
    )
    workspace = tmp_path / "ws"
    workspace.mkdir()

    runner = AgentRunner(
        config,
        workspace=workspace,
        env={},
        providers=FixedProviderRegistry(provider([{"text": "unused"}])),
    )
    with pytest.raises(VelaError):
        await runner.run("this should fail")
