"""Daemon: authentication, runs, streaming and lifecycle."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from vela.agent.runner import AgentRunner
from vela.config.loader import load_config
from vela.config.models import Config, ProviderConfig
from vela.daemon.client import DaemonClient
from vela.daemon.protocol import UNAUTHORIZED, DaemonError, DaemonState, read_state
from vela.daemon.server import DaemonServer
from vela.llm import MockProvider, MockTurn
from vela.llm.registry import ProviderRegistry
from vela.models import resolve_model
from vela.session import SessionManager, build_session_manager
from vela.tokens import TokenCounterRegistry


class FixedProviderRegistry(ProviderRegistry):
    """One shared provider so scripted turns advance across runs."""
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
    return config


def make_provider(text: str) -> MockProvider:
    spec = resolve_model("mock-1")
    counter = TokenCounterRegistry(backend="heuristic").for_spec(spec)
    return MockProvider(spec, counter=counter, turns=[MockTurn(text=text)])


def factory_for(
    config: Config, workspace: Path, sessions: SessionManager, provider: MockProvider
) -> Any:
    def factory(max_steps: int | None) -> AgentRunner:
        return AgentRunner(
            config,
            workspace=workspace,
            sessions=sessions,
            providers=FixedProviderRegistry(provider),
            max_steps=max_steps,
        )

    return factory


def state_of(server: DaemonServer) -> DaemonState:
    state = server.state
    assert state is not None
    return state


@pytest.fixture
async def daemon(tmp_path: Path) -> AsyncIterator[DaemonServer]:
    config = make_config(tmp_path)
    sessions = build_session_manager(config)
    server = DaemonServer(
        factory_for(config, tmp_path, sessions, make_provider("hello from the daemon")),
        token="test-token",
        port=0,
        state_path=tmp_path / "daemon.json",
        sessions=sessions,
    )
    await server.start()
    task = asyncio.create_task(server.serve_forever())
    try:
        yield server
    finally:
        await server.stop()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def test_ping_requires_the_token(daemon: DaemonServer) -> None:
    client = await DaemonClient.connect(state_of(daemon))
    try:
        client._token = "wrong"  # noqa: SLF001 - deliberately bad credential
        with pytest.raises(DaemonError) as excinfo:
            await client.call("ping")
        assert excinfo.value.code == UNAUTHORIZED
    finally:
        await client.close()


async def test_ping_ok(daemon: DaemonServer) -> None:
    client = await DaemonClient.connect(state_of(daemon))
    try:
        result = await client.call("ping")
        assert result["version"]
        assert result["active_runs"] == 0
    finally:
        await client.close()


async def test_run_streams_tokens_and_returns_a_summary(daemon: DaemonServer) -> None:
    client = await DaemonClient.connect(state_of(daemon))
    tokens: list[str] = []
    try:
        result = await client.call(
            "run",
            {"goal": "say hello", "stream": True},
            on_event=lambda payload: tokens.append(str(payload.get("text", ""))),
        )
    finally:
        await client.close()

    assert result["status"] == "success"
    assert result["result"] == "hello from the daemon"
    assert "".join(tokens) == "hello from the daemon"


async def test_run_without_streaming_sends_no_events(daemon: DaemonServer) -> None:
    client = await DaemonClient.connect(state_of(daemon))
    events: list[dict[str, Any]] = []
    try:
        result = await client.call(
            "run", {"goal": "quiet", "stream": False}, on_event=events.append
        )
    finally:
        await client.close()
    assert result["status"] == "success"
    assert events == []


async def test_sessions_are_visible_through_the_daemon(daemon: DaemonServer) -> None:
    client = await DaemonClient.connect(state_of(daemon))
    try:
        run = await client.call("run", {"goal": "remember 7", "stream": False})
        listing = await client.call("sessions.list", {"limit": 5})
        history = await client.call(
            "sessions.history", {"session_id": run["session_id"], "limit": 10}
        )
    finally:
        await client.close()

    ids = [session["id"] for session in listing["sessions"]]
    assert run["session_id"] in ids
    assert [message["role"] for message in history["messages"]] == ["user", "assistant"]


async def test_concurrent_runs_on_one_session_are_serialised(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    sessions = build_session_manager(config)
    server = DaemonServer(
        factory_for(config, tmp_path, sessions, make_provider("ok")),
        token="t",
        port=0,
        sessions=sessions,
    )
    await server.start()
    task = asyncio.create_task(server.serve_forever())
    first = await DaemonClient.connect(state_of(server))
    second = await DaemonClient.connect(state_of(server))
    try:
        session_id = (await first.call("run", {"goal": "one", "stream": False}))["session_id"]
        results = await asyncio.gather(
            first.call("run", {"goal": "two", "session_id": session_id, "stream": False}),
            second.call("run", {"goal": "three", "session_id": session_id, "stream": False}),
        )
        assert all(result["status"] == "success" for result in results)
        history = await asyncio.to_thread(sessions.history, session_id)
        assert sum(1 for message in history if message["role"] == "user") == 3
    finally:
        await first.close()
        await second.close()
        await server.stop()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def test_stop_sets_the_shutdown_flag(daemon: DaemonServer) -> None:
    client = await DaemonClient.connect(state_of(daemon))
    try:
        assert (await client.call("stop"))["stopping"] is True
    finally:
        await client.close()


async def test_cli_daemon_end_to_end(tmp_path: Path) -> None:
    """Start the real CLI daemon, ping it, run a goal, then stop it."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    script = tmp_path / "script.json"
    script.write_text(json.dumps({"turns": [{"text": "from cli daemon"}]}), encoding="utf-8")
    home = tmp_path / "home"
    state_path = home / "daemon.json"

    env = dict(os.environ)
    env.update(
        {
            "VELA_HOME": str(home),
            "VELA_LLM__PROVIDER": "mock",
            "VELA_LLM__PROVIDERS__MOCK__KIND": "mock",
            "VELA_LLM__DEFAULT_MODEL": "mock-1",
            "VELA_MOCK_SCRIPT": str(script),
            "VELA_PERMISSIONS__MODE": "allow",
            "VELA_TOKENS__BACKEND": "heuristic",
        }
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "vela",
        "serve",
        "--json",
        "--port",
        "0",
        cwd=workspace,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        for _ in range(150):
            if state_path.exists():
                break
            if process.returncode is not None:
                break
            await asyncio.sleep(0.1)
        if not state_path.exists():
            if process.returncode is None:
                process.kill()
            await process.wait()
            stderr = await process.stderr.read() if process.stderr else b""
            pytest.fail(f"daemon did not start: {stderr.decode('utf-8', 'replace')[-800:]}")

        client = await DaemonClient.connect(read_state(state_path))
        try:
            # pid equality with the launcher is not portable (Windows shims), but
            # the daemon must report the pid it wrote to its state file.
            assert (await client.call("ping"))["pid"] == read_state(state_path).pid
            run = await client.call("run", {"goal": "hello", "stream": False})
            assert run["result"] == "from cli daemon"
            await client.call("stop")
        finally:
            await client.close()
        await asyncio.wait_for(process.wait(), timeout=20)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
