"""TUI behaviour, driven headlessly through Textual's test pilot."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

textual = pytest.importorskip("textual")

from textual.widgets import Input  # noqa: E402

from vela.agent.runner import AgentRunner  # noqa: E402
from vela.config.loader import load_config  # noqa: E402
from vela.config.models import Config, ProviderConfig  # noqa: E402
from vela.llm import MockProvider, MockTurn  # noqa: E402
from vela.llm.registry import ProviderRegistry  # noqa: E402
from vela.models import resolve_model  # noqa: E402
from vela.session import build_session_manager  # noqa: E402
from vela.tokens import TokenCounterRegistry  # noqa: E402
from vela.tui.app import VelaApp  # noqa: E402
from vela.tui.asker import ApprovalScreen  # noqa: E402


class FixedProviderRegistry(ProviderRegistry):
    """One shared provider so scripted turns advance per submit."""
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
    return config


def provider(turns: list[dict[str, Any]]) -> MockProvider:
    spec = resolve_model("mock-1")
    counter = TokenCounterRegistry(backend="heuristic").for_spec(spec)
    return MockProvider(
        spec, counter=counter, turns=[MockTurn.from_dict(turn) for turn in turns]
    )


def make_app(tmp_path: Path, turns: list[dict[str, Any]], *, mode: str = "allow") -> VelaApp:
    config = make_config(tmp_path)
    config.permissions.mode = mode  # type: ignore[assignment]
    sessions = build_session_manager(config)

    def factory(asker: Any) -> AgentRunner:
        return AgentRunner(
            config,
            workspace=tmp_path,
            asker=asker,
            sessions=sessions,
            providers=FixedProviderRegistry(provider(turns)),
        )

    return VelaApp(factory)


async def test_submit_renders_the_answer(tmp_path: Path) -> None:
    app = make_app(tmp_path, [{"text": "answer from tui"}])
    async with app.run_test() as pilot:
        await pilot.pause()
        result = await app.submit("hello")
        await pilot.pause()

    assert result is not None
    assert result.status == "success"
    assert any("answer from tui" in line for line in app.transcript)
    assert any(line.startswith("you") for line in app.transcript)
    assert app.last_result is not None


async def test_enter_key_submits(tmp_path: Path) -> None:
    app = make_app(tmp_path, [{"text": "typed answer"}])
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one("#prompt", Input)
        prompt.value = "typed question"
        await pilot.press("enter")
        await app.wait_idle()
        await pilot.pause()

    assert app.last_result is not None
    assert any("typed answer" in line for line in app.transcript)


async def test_approval_modal_can_deny_a_tool_call(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("top secret", encoding="utf-8")
    turns: list[dict[str, Any]] = [
        {"tool_calls": [{"name": "read_file", "input": {"path": "../../../etc/passwd"}}]},
        {"text": "understood"},
    ]
    app = make_app(tmp_path, turns, mode="interactive")

    async with app.run_test() as pilot:
        await pilot.pause()
        task = asyncio.create_task(app.submit("read the secret"))
        for _ in range(100):
            if isinstance(app.screen, ApprovalScreen):
                break
            await pilot.pause()
        assert isinstance(app.screen, ApprovalScreen)
        await pilot.click("#deny")
        result = await task
        await pilot.pause()

    assert result is not None
    assert result.status == "success"
    assert app.last_result is not None
    assert any("understood" in line for line in app.transcript)

    # The denial reached the model as a tool error rather than aborting the run.
    assert app._runner is not None  # noqa: SLF001 - test introspection
    history = app._runner.sessions.history(result.session_id or "")  # noqa: SLF001
    results = [
        block
        for message in history
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    assert results and results[0].get("is_error") is True
    assert "blocked" in results[0]["content"].lower()


async def test_approval_modal_can_allow_once(tmp_path: Path) -> None:
    # `git status` is not an allow-listed binary, so policy asks before running it.
    turns: list[dict[str, Any]] = [
        {"tool_calls": [{"name": "shell", "input": {"command": "git status"}}]},
        {"text": "ran it"},
    ]
    app = make_app(tmp_path, turns, mode="interactive")

    async with app.run_test() as pilot:
        await pilot.pause()
        task = asyncio.create_task(app.submit("check the repo"))
        for _ in range(100):
            if isinstance(app.screen, ApprovalScreen):
                break
            await pilot.pause()
        assert isinstance(app.screen, ApprovalScreen)
        await pilot.click("#allow")
        result = await task
        await pilot.pause()

    assert result is not None
    assert result.status == "success"
    assert any("ran it" in line for line in app.transcript)
