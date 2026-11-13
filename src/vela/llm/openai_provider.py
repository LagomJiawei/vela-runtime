"""OpenAI-compatible chat completions provider.

Works against api.openai.com and any gateway that speaks the same wire format
(DeepSeek, DashScope compatible mode, vLLM, Ollama's OpenAI endpoint, …), which
is why it takes ``base_url`` rather than hard-coding a vendor.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from vela.llm.base import LlmProvider, ProviderError, TokenCallback
from vela.llm.convert import from_openai_finish_reason, to_openai_messages, to_openai_tools
from vela.llm.http import iter_sse, post_json
from vela.llm.types import LlmRequest, LlmResponse, ToolCall, Usage
from vela.models import ModelSpec
from vela.tokens.base import BaseTokenCounter


class OpenAICompatibleProvider(LlmProvider):
    """Chat-completions format, for any compatible gateway."""
    name = "openai"

    def __init__(
        self,
        spec: ModelSpec,
        *,
        api_key: str,
        counter: BaseTokenCounter,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(spec, timeout_s=timeout_s)
        self._counter = counter
        self._base_url = base_url.rstrip("/")
        headers = {
            "authorization": f"Bearer {api_key}",
            "content-type": "application/json",
            "accept": "text/event-stream",
        }
        if extra_headers:
            headers.update(extra_headers)
        self._headers = headers
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _payload(self, request: LlmRequest, *, stream: bool) -> dict[str, Any]:
        """Build the chat-completions body, converting block content."""
        payload: dict[str, Any] = {
            "model": self.spec.id,
            "messages": to_openai_messages(request.system, request.messages),
            "max_tokens": max(1, min(request.max_output_tokens, self.spec.max_output_tokens)),
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if request.tools:
            payload["tools"] = to_openai_tools(request.tools)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        return payload

    def _usage(
        self, usage_raw: dict[str, Any], request: LlmRequest
    ) -> Usage:
        """Map provider usage fields onto the neutral shape."""
        prompt = int(usage_raw.get("prompt_tokens", 0) or 0)
        completion = int(usage_raw.get("completion_tokens", 0) or 0)
        cached = int((usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
        return Usage(
            input_tokens=prompt,
            output_tokens=completion,
            cached_input_tokens=cached,
            context_window=self.spec.context_window,
            estimated_input_tokens=self._counter.count_request(
                system=request.system, messages=request.messages, tools=request.tools
            ),
        )

    async def complete(
        self, request: LlmRequest, on_token: TokenCallback | None = None
    ) -> LlmResponse:
        if request.stream:
            return await self._stream(request, on_token)
        return await self._unary(request)

    async def _unary(self, request: LlmRequest) -> LlmResponse:
        """Non-streaming call, including tool-call arguments."""
        url = f"{self._base_url}/chat/completions"
        data = await post_json(
            self._client, url, headers=self._headers, payload=self._payload(request, stream=False)
        )
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("provider returned no choices")
        message = choices[0].get("message") or {}
        tool_calls = [
            ToolCall(
                id=str(call.get("id", "")),
                name=str((call.get("function") or {}).get("name", "")),
                input=_parse_arguments((call.get("function") or {}).get("arguments")),
            )
            for call in message.get("tool_calls") or []
        ]
        return LlmResponse(
            text=str(message.get("content") or ""),
            tool_calls=tool_calls,
            stop_reason=from_openai_finish_reason(choices[0].get("finish_reason")),
            usage=self._usage(data.get("usage") or {}, request),
            model=str(data.get("model", self.spec.id)),
            provider=self.name,
            raw_stop_reason=choices[0].get("finish_reason"),
        )

    async def _stream(
        self, request: LlmRequest, on_token: TokenCallback | None
    ) -> LlmResponse:
        """Streaming call: accumulate text and tool-call deltas."""
        url = f"{self._base_url}/chat/completions"
        text_parts: list[str] = []
        partial_calls: dict[int, dict[str, Any]] = {}
        usage_raw: dict[str, Any] = {}
        finish_reason: str | None = None

        async for event in iter_sse(
            self._client, url, headers=self._headers, payload=self._payload(request, stream=True)
        ):
            if event.data.strip() == "[DONE]":
                break
            data = event.json()
            if data.get("usage"):
                usage_raw = data["usage"]
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
                    text_parts.append(str(content))
                    if on_token is not None:
                        await on_token(str(content))
                for call_delta in delta.get("tool_calls") or []:
                    index = int(call_delta.get("index", 0))
                    entry = partial_calls.setdefault(
                        index, {"id": "", "name": "", "arguments": ""}
                    )
                    if call_delta.get("id"):
                        entry["id"] = str(call_delta["id"])
                    function = call_delta.get("function") or {}
                    if function.get("name"):
                        entry["name"] = str(function["name"])
                    if function.get("arguments"):
                        entry["arguments"] += str(function["arguments"])
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])

        tool_calls = [
            ToolCall(
                id=str(entry["id"]) or f"call_{index}",
                name=str(entry["name"]),
                input=_parse_arguments(entry["arguments"]),
            )
            for index, entry in sorted(partial_calls.items())
        ]
        return LlmResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=from_openai_finish_reason(finish_reason),
            usage=self._usage(usage_raw, request),
            model=self.spec.id,
            provider=self.name,
            raw_stop_reason=finish_reason,
        )


def _parse_arguments(raw: Any) -> dict[str, Any]:
    """Parse tool arguments; malformed JSON becomes an empty object."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
    except json.JSONDecodeError as exc:
        raise ProviderError(f"tool arguments are not valid JSON: {str(raw)[:200]}") from exc
    return parsed if isinstance(parsed, dict) else {}


__all__ = ["OpenAICompatibleProvider"]
