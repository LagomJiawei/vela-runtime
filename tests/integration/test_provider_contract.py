"""Live contract tests against a real provider: Alibaba Cloud Bailian (DashScope).

Opt-in on purpose: the rest of the suite is offline and deterministic, so these
are the only tests that exercise SSE, tool-call deltas, usage and cost against
a real service.  Enable with::

    VELA_LIVE_CONTRACT=1 DASHSCOPE_API_KEY=sk-... python -m pytest tests/integration/test_provider_contract.py -q
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from vela.agent.runner import AgentRunner
from vela.config.loader import load_config
from vela.llm.registry import ProviderRegistry
from vela.llm.types import LlmRequest
from vela.tokens import TokenCounterRegistry
from vela.tools.builtin import build_tool_registry

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("VELA_LIVE_CONTRACT") != "1"
        or not os.environ.get("DASHSCOPE_API_KEY", "").strip(),
        reason="live provider contract test: set VELA_LIVE_CONTRACT=1 and DASHSCOPE_API_KEY",
    ),
]

MODEL = os.environ.get("VELA_LIVE_MODEL", "qwen-plus")
TOOL_PROMPT = (
    'Call the read_file tool with exactly this argument: {"path": "notes.txt"}. '
    "Make the tool call; do not reply with prose."
)


async def test_dashscope_stream_assembles_tool_call_with_usage(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["VELA_HOME"] = str(tmp_path / "home")
    config = load_config(env=env, cwd=tmp_path, read_dotenv=False)
    registry = ProviderRegistry(
        config.llm, TokenCounterRegistry.from_config(config.tokens), env=env
    )
    provider = registry.resolve(provider="dashscope", model=MODEL)
    tools = [
        schema
        for schema in build_tool_registry().schemas()
        if schema["name"] in ("read_file", "write_file")
    ]
    try:
        response = await provider.complete(
            LlmRequest(
                model=MODEL,
                messages=[{"role": "user", "content": TOOL_PROMPT}],
                tools=tools,
                max_output_tokens=128,
                temperature=0.0,
                stream=True,
            )
        )
    finally:
        await provider.aclose()

    assert response.stop_reason == "tool_use"
    assert response.tool_calls, "streamed tool-call deltas did not assemble"
    call = response.tool_calls[0]
    assert call.id
    assert call.name == "read_file"
    assert call.input == {"path": "notes.txt"}
    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens > 0


async def test_dashscope_agent_run_drives_real_tools(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = dict(os.environ)
    env.update(
        {
            "VELA_HOME": str(tmp_path / "home"),
            "VELA_LLM__PROVIDER": "dashscope",
            "VELA_LLM__DEFAULT_MODEL": MODEL,
            "VELA_PERMISSIONS__MODE": "allow",
        }
    )
    config = load_config(env=env, cwd=workspace, read_dotenv=False)
    runner = AgentRunner(config, workspace=workspace, env=env, max_steps=6)
    result = await runner.run(
        "Use write_file to create contract.txt with exactly this content: LIVE-CONTRACT-OK\n"
        "Then use read_file to read contract.txt back. "
        "Finally reply with the exact content of the file and nothing else."
    )

    assert result.status == "success"
    assert "LIVE-CONTRACT-OK" in result.result
    assert (workspace / "contract.txt").read_text(encoding="utf-8").strip() == "LIVE-CONTRACT-OK"
    assert result.tool_calls >= 2
    assert result.input_tokens > 0
    assert result.output_tokens > 0
    cost = result.metadata.get("cost_usd")
    assert isinstance(cost, float)
    assert cost > 0

    assert result.trace_path is not None
    lines = Path(result.trace_path).read_text(encoding="utf-8").splitlines()
    types = {json.loads(line)["type"] for line in lines if line.strip()}
    assert {"run.started", "llm.usage", "tool.started", "tool.finished", "run.finished"} <= types
