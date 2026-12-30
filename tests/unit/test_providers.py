"""Providers: registry resolution, streaming assembly, retries, conversion."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from vela.config.models import LlmConfig, ProviderConfig
from vela.errors import ConfigError, UnknownProviderError
from vela.llm import (
    AnthropicProvider,
    LlmRequest,
    MockProvider,
    MockTurn,
    OpenAICompatibleProvider,
    ProviderRegistry,
    to_openai_messages,
)
from vela.models import ModelSpec
from vela.tokens import TokenCounterRegistry


def _spec(model: str, window: int = 200_000, encoding: str = "cl100k_base") -> ModelSpec:
    return ModelSpec(
        id=model, provider="test", context_window=window, max_output_tokens=4096, encoding=encoding
    )


def _counter() -> TokenCounterRegistry:
    return TokenCounterRegistry(backend="heuristic")


def _sse(events: list[tuple[str, dict[str, object]]]) -> bytes:
    parts = []
    for name, payload in events:
        parts.append(f"event: {name}\ndata: {json.dumps(payload)}\n\n")
    return "".join(parts).encode("utf-8")


def _transport(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


async def test_anthropic_stream_parses_text_tools_and_usage() -> None:
    body = _sse(
        [
            ("message_start", {"type": "message_start", "message": {"usage": {
                "input_tokens": 120, "cache_read_input_tokens": 10}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "text_delta", "text": "Hello"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "text_delta", "text": " there"}}),
            ("content_block_start", {"type": "content_block_start", "index": 1,
                                     "content_block": {"type": "tool_use", "id": "toolu_1",
                                                       "name": "read_file", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                     "delta": {"type": "input_json_delta",
                                               "partial_json": '{"path": "a.txt"}'}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            ("message_delta", {"type": "message_delta",
                               "delta": {"stop_reason": "tool_use"},
                               "usage": {"output_tokens": 42}}),
            ("message_stop", {"type": "message_stop"}),
        ]
    )
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    spec = _spec("claude-sonnet-4-5")
    provider = AnthropicProvider(
        spec,
        api_key="sk-test",
        counter=_counter().for_model(spec.id),
        transport=_transport(handler),
    )
    tokens: list[str] = []

    async def on_token(text: str) -> None:
        tokens.append(text)

    response = await provider.complete(
        LlmRequest(model=spec.id, messages=[{"role": "user", "content": "hi"}]), on_token
    )
    await provider.aclose()

    assert response.text == "Hello there"
    assert tokens == ["Hello", " there"]
    assert response.stop_reason == "tool_use"
    assert response.tool_calls[0].name == "read_file"
    assert response.tool_calls[0].input == {"path": "a.txt"}
    assert response.usage.input_tokens == 120
    assert response.usage.context_window == 200_000
    assert response.usage.context_pct == pytest.approx(120 / 200_000)
    assert captured[0].headers["x-api-key"] == "sk-test"
    assert json.loads(captured[0].content)["stream"] is True


async def test_anthropic_unary_ignores_stream() -> None:
    payload = {
        "model": "claude-haiku-4-5",
        "content": [{"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }

    spec = _spec("claude-haiku-4-5", window=200_000)
    provider = AnthropicProvider(
        spec,
        api_key="sk-test",
        counter=_counter().for_model(spec.id),
        transport=_transport(lambda request: httpx.Response(200, json=payload)),
    )
    response = await provider.complete(
        LlmRequest(model=spec.id, messages=[{"role": "user", "content": "hi"}], stream=False)
    )
    await provider.aclose()
    assert response.text == "done"
    assert response.stop_reason == "end_turn"


async def test_anthropic_http_error_is_not_silent() -> None:
    spec = _spec("claude-sonnet-4-5")
    provider = AnthropicProvider(
        spec,
        api_key="sk-test",
        counter=_counter().for_model(spec.id),
        transport=_transport(lambda request: httpx.Response(401, json={"error": "bad key"})),
    )
    with pytest.raises(Exception, match="401"):
        await provider.complete(
            LlmRequest(model=spec.id, messages=[{"role": "user", "content": "hi"}])
        )
    await provider.aclose()


async def test_openai_stream_assembles_tool_call_deltas() -> None:
    chunks = [
        {"choices": [{"delta": {"content": "checking"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_9",
                                                "function": {"name": "read_file",
                                                             "arguments": '{"path":'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
            "arguments": ' "b.txt"}'}}]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 9}},
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"

    spec = _spec("gpt-4o", window=128_000, encoding="o200k_base")
    provider = OpenAICompatibleProvider(
        spec,
        api_key="sk-test",
        counter=_counter().for_model(spec.id),
        transport=_transport(lambda request: httpx.Response(200, content=body.encode())),
    )
    response = await provider.complete(
        LlmRequest(model=spec.id, messages=[{"role": "user", "content": "hi"}])
    )
    await provider.aclose()

    assert response.text == "checking"
    assert response.stop_reason == "tool_use"
    assert response.tool_calls[0].input == {"path": "b.txt"}
    assert response.usage.input_tokens == 50
    assert response.usage.context_window == 128_000


def test_openai_message_conversion() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "read it"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "on it"},
                {"type": "tool_use", "id": "t1", "name": "read_file",
                 "input": {"path": "a.txt"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "file body"},
                {"type": "text", "text": "now continue"},
            ],
        },
    ]
    converted = to_openai_messages("be brief", messages)
    assert converted[0] == {"role": "system", "content": "be brief"}
    assert converted[2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert converted[3] == {"role": "tool", "tool_call_id": "t1", "content": "file body"}
    assert converted[4] == {"role": "user", "content": "now continue"}


async def test_mock_provider_replays_turns_and_reports_usage() -> None:
    spec = _spec("mock-1", window=32_000)
    provider = MockProvider(
        spec,
        counter=_counter().for_model(spec.id),
        turns=[
            MockTurn(text="thinking", tool_calls=[{"id": "c1", "name": "list_dir",
                                                   "input": {"path": "."}}],
                     stop_reason="tool_use"),
            MockTurn(text="finished"),
        ],
    )
    first = await provider.complete(
        LlmRequest(model=spec.id, messages=[{"role": "user", "content": "hi"}])
    )
    second = await provider.complete(
        LlmRequest(model=spec.id, messages=[{"role": "user", "content": "again"}])
    )
    third = await provider.complete(
        LlmRequest(model=spec.id, messages=[{"role": "user", "content": "again"}])
    )
    assert first.stop_reason == "tool_use"
    assert first.tool_calls[0].name == "list_dir"
    assert second.text == "finished"
    assert third.text == "mock script exhausted"
    assert first.usage.input_tokens > 0


def test_mock_provider_loads_script_file(tmp_path: Path) -> None:
    path = tmp_path / "script.json"
    path.write_text(
        json.dumps({"turns": [{"text": "one"}, {"tool_calls": [{"name": "read_file",
                                                                 "input": {"path": "x"}}]}]}),
        encoding="utf-8",
    )
    spec = _spec("mock-1", window=32_000)
    provider = MockProvider.from_file(path, spec, counter=_counter().for_model(spec.id))
    assert provider.remaining == 2


def test_registry_resolves_configured_provider() -> None:
    llm = LlmConfig(provider="openai")
    llm.providers["openai"] = ProviderConfig(
        name="openai", kind="openai", base_url="https://api.openai.com/v1"
    )
    registry = ProviderRegistry(
        llm,
        _counter(),
        env={"OPENAI_API_KEY": "sk-test"},
        transport=_transport(lambda request: httpx.Response(200, json={})),
    )
    provider = registry.resolve(model="gpt-4o")
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.context_window == 128_000


def test_registry_requires_credentials() -> None:
    llm = LlmConfig(provider="anthropic")
    registry = ProviderRegistry(llm, _counter(), env={})
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        registry.resolve()


def test_registry_rejects_unknown_provider() -> None:
    registry = ProviderRegistry(LlmConfig(), _counter(), env={})
    with pytest.raises(UnknownProviderError, match="not configured"):
        registry.resolve(provider="nope")


def test_registry_accepts_declared_model_override() -> None:
    llm = LlmConfig(provider="anthropic")
    from vela.config.models import ModelOverride

    llm.models["internal-model"] = ModelOverride(provider="anthropic", context_window=32_768)
    registry = ProviderRegistry(
        llm,
        _counter(),
        env={"ANTHROPIC_API_KEY": "sk-test"},
        transport=_transport(lambda request: httpx.Response(200, json={})),
    )
    provider = registry.resolve(model="internal-model")
    assert provider.context_window == 32_768


def test_registry_switches_models_within_one_provider() -> None:
    llm = LlmConfig(provider="anthropic")
    registry = ProviderRegistry(
        llm,
        _counter(),
        env={"ANTHROPIC_API_KEY": "sk-test"},
        transport=_transport(lambda request: httpx.Response(200, json={})),
    )
    small = registry.resolve(model="claude-haiku-4-5")
    large = registry.resolve(model="claude-sonnet-4-5")
    assert small.model != large.model
    assert small.context_window == large.context_window == 200_000


def test_registry_describe_hides_secrets() -> None:
    registry = ProviderRegistry(
        LlmConfig(), _counter(), env={"ANTHROPIC_API_KEY": "sk-super-secret"}
    )
    rows = registry.describe()
    serialised = json.dumps(rows)
    assert "sk-super-secret" not in serialised
    assert rows[0]["credential_present"] is True


async def test_builtin_dashscope_provider_resolves_qwen_plus() -> None:
    """The catalog knows qwen-plus; the default config must know its endpoint too."""
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "model": "qwen-plus",
                "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 1},
            },
        )

    registry = ProviderRegistry(
        LlmConfig(provider="dashscope"),
        _counter(),
        env={"DASHSCOPE_API_KEY": "sk-dash-test"},
        transport=_transport(handler),
    )
    provider = registry.resolve()
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.model == "qwen-plus"
    assert provider.context_window == 131_072

    response = await provider.complete(
        LlmRequest(model="qwen-plus", messages=[{"role": "user", "content": "ping"}],
                   stream=False)
    )
    await provider.aclose()

    assert response.text == "pong"
    assert str(captured[0].url) == (
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    )
    assert captured[0].headers["authorization"] == "Bearer sk-dash-test"


def test_dashscope_provider_requires_its_own_key_env() -> None:
    registry = ProviderRegistry(LlmConfig(provider="dashscope"), _counter(), env={})
    with pytest.raises(ConfigError, match="DASHSCOPE_API_KEY"):
        registry.resolve()
