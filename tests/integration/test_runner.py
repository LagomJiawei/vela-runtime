"""End-to-end runner tests: session persistence, tracing, permissions, hooks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vela.agent.runner import AgentRunner
from vela.config.loader import load_config
from vela.config.models import Config, ModelOverride, ProviderConfig
from vela.hooks import verify_audit_log
from vela.session import build_session_manager
from vela.tracing import read_trace, summarize


@pytest.fixture
def config(tmp_path: Path) -> Config:
    config = load_config(env={"VELA_HOME": str(tmp_path / "home")}, cwd=tmp_path,
                         read_dotenv=False)
    config.llm.provider = "mock"
    config.llm.providers["mock"] = ProviderConfig(
        name="mock", kind="mock", default_model="mock-1"
    )
    config.llm.default_model = "mock-1"
    config.agent.max_steps = 6
    return config


def script(tmp_path: Path, turns: list[dict[str, object]]) -> dict[str, str]:
    path = tmp_path / "script.json"
    path.write_text(json.dumps({"turns": turns}), encoding="utf-8")
    return {"VELA_MOCK_SCRIPT": str(path)}


async def test_run_persists_session_and_trace(
    config: Config, tmp_path: Path
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = script(
        tmp_path,
        [
            {"tool_calls": [{"name": "write_file",
                             "input": {"path": "out.txt", "content": "hello"}}]},
            {"text": "all done"},
        ],
    )
    runner = AgentRunner(config, workspace=workspace, env=env)
    result = await runner.run("create out.txt")

    assert result.status == "success"
    assert result.result == "all done"
    assert (workspace / "out.txt").read_text(encoding="utf-8") == "hello"
    assert result.session_id is not None
    assert result.trace_path is not None
    assert Path(result.trace_path).exists()

    records = read_trace(Path(result.trace_path))
    types = {record["type"] for record in records}
    assert {"run.started", "tools.planned", "tool.started", "tool.finished",
            "run.finished"} <= types
    stats = summarize(records)
    assert stats["tools"]["write_file"]["calls"] == 1


async def test_resume_continues_the_same_transcript(
    config: Config, tmp_path: Path
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    first_env = script(tmp_path, [{"text": "first answer"}])
    runner = AgentRunner(config, workspace=workspace, env=first_env)
    first = await runner.run("first question")

    sessions = build_session_manager(config)
    history_after_first = sessions.history(first.session_id or "")
    assert len(history_after_first) == 2

    second_env = script(tmp_path, [{"text": "second answer"}])
    runner2 = AgentRunner(config, workspace=workspace, env=second_env)
    second = await runner2.run("second question", session_id=first.session_id)

    assert second.session_id == first.session_id
    history = sessions.history(first.session_id or "")
    assert [message["role"] for message in history] == [
        "user", "assistant", "user", "assistant",
    ]
    assert history[0]["content"] == "first question"
    # Assistant messages are stored as content blocks, not bare strings.
    assert history[-1]["content"][0]["text"] == "second answer"


async def test_permission_denial_is_recorded_as_tool_error(
    config: Config, tmp_path: Path
) -> None:
    config.permissions.mode = "deny"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = script(
        tmp_path,
        [
            {"tool_calls": [{"name": "read_file", "input": {"path": "../../etc/passwd"}}]},
            {"text": "could not read"},
        ],
    )
    runner = AgentRunner(config, workspace=workspace, env=env)
    result = await runner.run("read secrets")

    assert result.status == "success"
    records = read_trace(Path(result.trace_path or ""))
    blocked = [record for record in records if record["type"] == "tool.blocked"]
    assert blocked and blocked[0]["stage"] == "permission"


async def test_audit_log_is_written_and_verifiable(
    config: Config, tmp_path: Path
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = script(tmp_path, [{"text": "ok"}])
    runner = AgentRunner(config, workspace=workspace, env=env)
    await runner.run("nothing risky")

    ok, count, bad = verify_audit_log(config.hooks.audit_path)
    assert ok is True
    assert count >= 1
    assert bad is None


async def test_hook_blocks_dangerous_shell_even_in_allow_mode(
    config: Config, tmp_path: Path
) -> None:
    config.permissions.mode = "allow"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = script(
        tmp_path,
        [
            {"tool_calls": [{"name": "shell",
                             "input": {"command": 'bash -c "rm -rf /"'}}]},
            {"text": "refused"},
        ],
    )
    runner = AgentRunner(config, workspace=workspace, env=env)
    result = await runner.run("delete everything")

    records = read_trace(Path(result.trace_path or ""))
    blocked = [record for record in records if record["type"] == "tool.blocked"]
    assert blocked and blocked[0]["stage"] == "hook"
    assert "guard" in str(blocked[0]["reason"])


async def test_sessions_list_after_run(config: Config, tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = script(tmp_path, [{"text": "done"}])
    runner = AgentRunner(config, workspace=workspace, env=env)
    result = await runner.run("a memorable title")

    sessions = build_session_manager(config)
    listed = sessions.list_sessions()
    assert [session.id for session in listed] == [result.session_id]
    assert "memorable" in listed[0].title


async def test_run_metadata_reports_model_and_tokenizer(
    config: Config, tmp_path: Path
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = script(tmp_path, [{"text": "done"}])
    runner = AgentRunner(config, workspace=workspace, env=env)
    result = await runner.run("hello")
    assert result.metadata["model"] == "mock-1"
    assert result.metadata["context_window"] == 32_000
    assert result.metadata["tokenizer"]
    # mock-1 has no price in the catalog, so cost stays unknown rather than 0.
    assert result.metadata["cost_usd"] is None


async def test_run_metadata_reports_cost_for_a_priced_model(
    config: Config, tmp_path: Path
) -> None:
    config.llm.models["mock-1"] = ModelOverride(
        provider="mock",
        context_window=32_000,
        input_price_per_mtok=1.0,
        output_price_per_mtok=2.0,
    )
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = script(tmp_path, [{"text": "priced answer"}])
    runner = AgentRunner(config, workspace=workspace, env=env)
    result = await runner.run("hello")

    cost = result.metadata["cost_usd"]
    assert isinstance(cost, float)
    expected = (
        result.input_tokens / 1_000_000 * 1.0
        + result.output_tokens / 1_000_000 * 2.0
    )
    assert cost == pytest.approx(expected)
    assert cost > 0


async def test_context_overflow_fails_before_calling_the_provider(
    config: Config, tmp_path: Path
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = script(tmp_path, [{"text": "never reached"}])
    runner = AgentRunner(config, workspace=workspace, env=env)
    # A model whose window is smaller than the prompt forces the guard.
    from vela.models import ModelSpec, register_model

    register_model(
        ModelSpec(id="tiny-window", provider="mock", context_window=8, max_output_tokens=8)
    )
    result = await runner.run("x", model="tiny-window")
    assert result.status == "failed"
    assert result.reason == "context_overflow"
