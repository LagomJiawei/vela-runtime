"""HTTP / SSE retry policy: transient errors retry, partial output never does."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import vela.llm.http as http
from vela.llm.base import ProviderError


class _FailingStream(httpx.AsyncByteStream):
    """Yields one SSE event, then fails mid-stream like a dropped connection."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'data: {"chunk": 1}\n\n'
        raise httpx.ReadError("connection dropped")


def _transport(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


@pytest.fixture
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record requested backoff delays instead of sleeping through them."""
    delays: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(http, "asyncio", SimpleNamespace(sleep=_fake_sleep))
    return delays


async def _collect_sse(client: httpx.AsyncClient) -> list[Any]:
    return [
        event
        async for event in http.iter_sse(
            client,
            "https://provider.test/v1/chat/completions",
            headers={"content-type": "application/json"},
            payload={"stream": True},
        )
    ]


async def test_iter_sse_retries_429_then_succeeds(no_backoff: list[float]) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": "slow down"})
        body = b'data: {"chunk": "ok"}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=_transport(handler)) as client:
        events = await _collect_sse(client)

    assert len(calls) == 2
    assert no_backoff == [1.0]
    assert [event.data for event in events] == ['{"chunk": "ok"}', "[DONE]"]


async def test_iter_sse_never_retries_after_partial_output(no_backoff: list[float]) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, stream=_FailingStream())

    seen: list[str] = []
    async with httpx.AsyncClient(transport=_transport(handler)) as client:
        with pytest.raises(ProviderError) as excinfo:
            async for event in http.iter_sse(
                client,
                "https://provider.test/v1/chat/completions",
                headers={"content-type": "application/json"},
                payload={"stream": True},
            ):
                seen.append(event.data)

    assert seen == ['{"chunk": 1}']
    assert len(calls) == 1
    assert excinfo.value.retryable is True
    assert no_backoff == []


async def test_iter_sse_does_not_retry_non_retryable_status(no_backoff: list[float]) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(401, json={"error": "bad key"})

    async with httpx.AsyncClient(transport=_transport(handler)) as client:
        with pytest.raises(ProviderError) as excinfo:
            await _collect_sse(client)

    assert excinfo.value.status == 401
    assert excinfo.value.retryable is False
    assert len(calls) == 1
    assert no_backoff == []


async def test_post_json_retries_transport_error_then_succeeds(no_backoff: list[float]) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=_transport(handler)) as client:
        data = await http.post_json(
            client,
            "https://provider.test/v1/chat/completions",
            headers={"content-type": "application/json"},
            payload={"stream": False},
        )

    assert data == {"ok": True}
    assert len(calls) == 2
    assert no_backoff == [1.0]


async def test_post_json_gives_up_after_max_attempts(no_backoff: list[float]) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, json={"error": "unavailable"})

    async with httpx.AsyncClient(transport=_transport(handler)) as client:
        with pytest.raises(ProviderError) as excinfo:
            await http.post_json(
                client,
                "https://provider.test/v1/chat/completions",
                headers={"content-type": "application/json"},
                payload={"stream": False},
            )

    assert excinfo.value.status == 503
    assert excinfo.value.retryable is True
    assert len(calls) == 3
    assert no_backoff == [1.0, 2.0]
