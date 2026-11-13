"""Anthropic Messages API provider (streaming and non-streaming)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from vela.llm.base import LlmProvider, ProviderError, TokenCallback
from vela.llm.http import iter_sse, post_json
from vela.llm.types import LlmRequest, LlmResponse, ToolCall, Usage
from vela.models import ModelSpec
from vela.tokens.base import BaseTokenCounter

_DEFAULT_BASE_URL = "https://api.anthropic.com"
_API_VERSION = "2023-06-01"

_STOP_REASONS = {
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "pause_turn": "end_turn",
    "refusal": "end_turn",
}


class AnthropicProvider(LlmProvider):
    """Anthropic Messages API, streaming and non-streaming."""
    name = "anthropic"

    def __init__(
        self,
        spec: ModelSpec,
        *,
        api_key: str,
        counter: BaseTokenCounter,
        base_url: str | None = None,
        timeout_s: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(spec, timeout_s=timeout_s)
        self._api_key = api_key
        self._counter = counter
        self._base_url = (base_url or _DEFAULT_BASE_URL).rstrip("/")
        headers = {
            "x-api-key": api_key,
            "anthropic-version": _API_VERSION,
            "content-type": "application/json",
            "accept": "text/event-stream",
        }
        if extra_headers:
            headers.update(extra_headers)
        self._headers = headers
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    # -- request building --------------------------------------------------

    def _payload(self, request: LlmRequest, *, stream: bool) -> dict[str, Any]:
        """Build the Messages API body for this request."""
        payload: dict[str, Any] = {
            "model": self.spec.id,
            "max_tokens": max(1, min(request.max_output_tokens, self.spec.max_output_tokens)),
            "messages": request.messages,
            "stream": stream,
        }
        if request.system:
            payload["system"] = [
                {
                    "type": "text",
                    "text": request.system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        if request.tools:
            tools = [dict(schema) for schema in request.tools]
            # Cache the tool block: it is stable across every turn of a run.
            tools[-1] = {**tools[-1], "cache_control": {"type": "ephemeral"}}
            payload["tools"] = tools
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        return payload

    def _usage(self, input_tokens: int, output_tokens: int, cached: int,
               request: LlmRequest) -> Usage:
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached,
            context_window=self.spec.context_window,
            estimated_input_tokens=self._counter.count_request(
                system=request.system, messages=request.messages, tools=request.tools
            ),
        )

    # -- public API --------------------------------------------------------

    async def complete(
        self, request: LlmRequest, on_token: TokenCallback | None = None
    ) -> LlmResponse:
        if request.stream:
            return await self._stream(request, on_token)
        return await self._unary(request)

    async def _unary(self, request: LlmRequest) -> LlmResponse:
        """Non-streaming call, parsed into the neutral response shape."""
        url = f"{self._base_url}/v1/messages"
        data = await post_json(
            self._client, url, headers=self._headers, payload=self._payload(request, stream=False)
        )
        blocks = data.get("content") or []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        thinking: list[dict[str, Any]] = []
        for block in blocks:
            kind = block.get("type")
            if kind == "text":
                text_parts.append(str(block.get("text", "")))
            elif kind == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id", "")),
                        name=str(block.get("name", "")),
                        input=dict(block.get("input") or {}),
                    )
                )
            elif kind == "thinking":
                thinking.append(
                    {
                        "type": "thinking",
                        "thinking": block.get("thinking", ""),
                        "signature": block.get("signature", ""),
                    }
                )
        usage_raw = data.get("usage") or {}
        usage = self._usage(
            int(usage_raw.get("input_tokens", 0)),
            int(usage_raw.get("output_tokens", 0)),
            int(usage_raw.get("cache_read_input_tokens", 0) or 0),
            request,
        )
        return LlmResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=_STOP_REASONS.get(str(data.get("stop_reason")), "end_turn"),
            usage=usage,
            model=str(data.get("model", self.spec.id)),
            provider=self.name,
            thinking_blocks=thinking,
            raw_stop_reason=data.get("stop_reason"),
        )

    async def _stream(
        self, request: LlmRequest, on_token: TokenCallback | None
    ) -> LlmResponse:
        """Streaming call: assemble blocks from SSE deltas."""
        url = f"{self._base_url}/v1/messages"
        text_parts: list[str] = []
        thinking: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        pending_tool: dict[str, Any] | None = None
        tool_json: list[str] = []

        input_tokens = 0
        output_tokens = 0
        cached_tokens = 0
        stop_reason = "end_turn"

        async for event in iter_sse(
            self._client, url, headers=self._headers, payload=self._payload(request, stream=True)
        ):
            data = event.json()
            kind = data.get("type") or event.event

            if kind == "message_start":
                message = data.get("message") or {}
                usage_raw = message.get("usage") or {}
                input_tokens = int(usage_raw.get("input_tokens", 0))
                cached_tokens = int(usage_raw.get("cache_read_input_tokens", 0) or 0)
                continue

            if kind == "content_block_start":
                block = data.get("content_block") or {}
                if block.get("type") == "tool_use":
                    pending_tool = {
                        "id": str(block.get("id", "")),
                        "name": str(block.get("name", "")),
                    }
                    tool_json = []
                elif block.get("type") == "thinking":
                    thinking.append(
                        {
                            "type": "thinking",
                            "thinking": str(block.get("thinking", "")),
                            "signature": str(block.get("signature", "")),
                        }
                    )
                continue

            if kind == "content_block_delta":
                delta = data.get("delta") or {}
                delta_type = delta.get("type")
                if delta_type == "text_delta":
                    text = str(delta.get("text", ""))
                    if text:
                        text_parts.append(text)
                        if on_token is not None:
                            await on_token(text)
                elif delta_type == "input_json_delta":
                    tool_json.append(str(delta.get("partial_json", "")))
                elif delta_type == "thinking_delta" and thinking:
                    thinking[-1]["thinking"] += str(delta.get("thinking", ""))
                elif delta_type == "signature_delta" and thinking:
                    thinking[-1]["signature"] = str(delta.get("signature", ""))
                continue

            if kind == "content_block_stop":
                if pending_tool is not None:
                    raw = "".join(tool_json).strip() or "{}"
                    try:
                        parsed = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ProviderError(
                            f"tool input for {pending_tool['name']} is not valid JSON: {raw[:200]}"
                        ) from exc
                    tool_calls.append(
                        ToolCall(
                            id=pending_tool["id"],
                            name=pending_tool["name"],
                            input=parsed if isinstance(parsed, dict) else {},
                        )
                    )
                    pending_tool = None
                    tool_json = []
                continue

            if kind == "message_delta":
                delta = data.get("delta") or {}
                if "stop_reason" in delta and delta["stop_reason"]:
                    stop_reason = _STOP_REASONS.get(str(delta["stop_reason"]), "end_turn")
                usage_raw = data.get("usage") or {}
                if "output_tokens" in usage_raw:
                    output_tokens = int(usage_raw["output_tokens"])
                continue

            if kind == "error":
                error = data.get("error") or {}
                raise ProviderError(
                    f"anthropic stream error: {error.get('type')}: {error.get('message')}"
                )

        return LlmResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=self._usage(input_tokens, output_tokens, cached_tokens, request),
            model=self.spec.id,
            provider=self.name,
            thinking_blocks=thinking,
        )


__all__ = ["AnthropicProvider"]
