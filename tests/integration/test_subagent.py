"""``spawn_agent`` behaviour: isolation, depth limits and failure propagation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vela.agent.runner import AgentRunner
from vela.config.loader import load_config
from vela.config.models import Config, ProviderConfig
from vela.llm import MockProvider, MockTurn
from vela.llm.registry import ProviderRegistry
from vela.models import resolve_model
from vela.session import build_session_manager
from vela.tokens import TokenCounterRegistry


class SharedProviderRegistry(ProviderRegistry):
    """One provider instance for parent and child, so scripted turns advance."""

    def __init__(self, provider: MockProvider) -> None:
        self._shared = provider

    def resolve(self, *, provider: str | None = None, model: str | None = None) -> MockProvider:
        return self._shared

    def available_providers(self) -> list[str]:
        return ["mock"]

    def describe(self) -> list[dict[str, Any]]:
        return []


@pytest.fixture
def config(tmp_path: Path) -> Config:
    config = load_config(
        env={"VELA_HOME": str(tmp_path / "home")}, cwd=tmp_path, read_dotenv=False
    )
    config.llm.provider = "mock"
    config.llm.providers["mock"] = ProviderConfig(
        name="mock", kind="mock", default_model="mock-1"
    )
    config.llm.default_model = "mock-1"
    config.agent.max_steps = 6
    # These tests exercise delegation, not the approval flow: allow the calls.
    config.permissions.mode = "allow"
    return config


def provider_for(turns: list[dict[str, Any]]) -> MockProvider:
    spec = resolve_model("mock-1")
    counter = TokenCounterRegistry(backend="heuristic").for_spec(spec)
    return MockProvider(
        spec, counter=counter, turns=[MockTurn.from_dict(turn) for turn in turns]
    )


def build(config: Config, tmp_path: Path, turns: list[dict[str, Any]]) -> AgentRunner:
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    return AgentRunner(
        config,
        workspace=workspace,
        env={},
        providers=SharedProviderRegistry(provider_for(turns)),
    )


def tool_result_blocks(runner: AgentRunner, session_id: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for message in runner.sessions.history(session_id):
        content = message.get("content")
        if isinstance(content, list):
            blocks.extend(
                block
                for block in content
                if isinstance(block, dict) and block.get("type") == "tool_result"
            )
    return blocks


async def test_child_runs_in_isolation_and_returns_a_summary(
    config: Config, tmp_path: Path
) -> None:
    turns: list[dict[str, Any]] = [
        {
            "tool_calls": [
                {
                    "name": "spawn_agent",
                    "input": {
                        "goal": "count the files",
                        "context": "the directory is the workspace",
                    },
                }
            ]
        },
        {"text": "there are 3 files"},
        {"text": "parent finished"},
    ]
    runner = build(config, tmp_path, turns)
    result = await runner.run("delegate the counting")

    assert result.status == "success"
    assert result.result == "parent finished"

    blocks = tool_result_blocks(runner, result.session_id or "")
    assert blocks and blocks[0].get("is_error", False) is False
    assert "there are 3 files" in blocks[0]["content"]

    sessions = runner.sessions.list_sessions()
    assert len(sessions) == 2  # parent and child are persisted independently


async def test_child_failure_is_reported_as_a_tool_error(
    config: Config, tmp_path: Path
) -> None:
    config.subagent.max_steps = 1
    turns: list[dict[str, Any]] = [
        {"tool_calls": [{"name": "spawn_agent", "input": {"goal": "loop forever"}}]},
        {"tool_calls": [{"name": "list_dir", "input": {"path": "."}}]},
        {"text": "parent recovered"},
    ]
    runner = build(config, tmp_path, turns)
    result = await runner.run("delegate something impossible")

    assert result.status == "success"
    assert result.result == "parent recovered"
    blocks = tool_result_blocks(runner, result.session_id or "")
    assert blocks and blocks[0]["is_error"] is True
    assert "status: failed" in blocks[0]["content"]


def test_subagent_tool_is_not_exposed_at_max_depth(
    config: Config, tmp_path: Path
) -> None:
    config.subagent.max_depth = 0
    runner = build(config, tmp_path, turns=[{"text": "done"}])
    registry = runner._build_registry(runner.sessions.note_sink("sess-x"))  # noqa: SLF001
    assert "spawn_agent" not in registry.names()


def test_subagent_respects_the_allowed_tool_list(config: Config, tmp_path: Path) -> None:
    runner = AgentRunner(
        config,
        workspace=tmp_path,
        env={},
        providers=SharedProviderRegistry(provider_for([{"text": "done"}])),
        allowed_tools=["read_file"],
    )
    registry = runner._build_registry(runner.sessions.note_sink("sess-y"))  # noqa: SLF001
    assert registry.names() == ["read_file"]


async def test_child_session_is_one_shot_and_closed(config: Config, tmp_path: Path) -> None:
    turns: list[dict[str, Any]] = [
        {"tool_calls": [{"name": "spawn_agent", "input": {"goal": "say hi"}}]},
        {"text": "hi"},
        {"text": "ok"},
    ]
    runner = build(config, tmp_path, turns)
    result = await runner.run("delegate")
    sessions = build_session_manager(config).list_sessions()
    child = next(session for session in sessions if session.id != result.session_id)
    assert child.mode == "one_shot"
    assert child.status == "closed"
