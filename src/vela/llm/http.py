"""Shared HTTP/SSE plumbing for network providers.

Two behaviours are centralised here:

* **SSE parsing.** Both Anthropic and OpenAI stream over server-sent events but
  frame them slightly differently; this module yields raw ``(event, data)``
  pairs and lets each provider interpret them.
* **Retry policy.** Transient transport errors and 429/5xx are retried with
  exponential backoff — but only before the first token has been emitted.
  Retrying after partial output would duplicate text, so it is refused.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from vela.llm.base import ProviderError

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


@dataclass(slots=True)
class SseEvent:
    """One parsed server-sent event: name, data and id."""
    event: str | None
    data: str

    def json(self) -> dict[str, Any]:
        """Parse the event payload, refusing non-object data."""
        try:
            parsed = json.loads(self.data)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"malformed SSE payload: {self.data[:200]}") from exc
        if not isinstance(parsed, dict):
            raise ProviderError(f"unexpected SSE payload type: {type(parsed).__name__}")
        return parsed


def _backoff(attempt: int, base: float) -> float:
    return float(base * (2 ** (attempt - 1)))


async def iter_sse(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_attempts: int = 3,
    backoff_s: float = 1.0,
) -> AsyncIterator[SseEvent]:
    """POST ``payload`` and yield SSE events, retrying transient failures."""
    attempt = 0
    while True:
        attempt += 1
        emitted = False
        try:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    message = f"{response.status_code} from {url}: {body[:400]}"
                    retryable = response.status_code in _RETRYABLE_STATUS
                    if retryable and attempt < max_attempts:
                        logger.warning("provider HTTP %s — retrying (%d/%d)",
                                       response.status_code, attempt, max_attempts)
                        await asyncio.sleep(_backoff(attempt, backoff_s))
                        continue
                    raise ProviderError(message, retryable=retryable,
                                        status=response.status_code)

                async for event in _parse_sse(response):
                    emitted = True
                    yield event
                return
        except (httpx.TransportError, httpx.HTTPError) as exc:
            if emitted or attempt >= max_attempts:
                raise ProviderError(
                    f"transport error after {attempt} attempt(s): {exc}", retryable=True
                ) from exc
            logger.warning("transport error (%s) — retrying (%d/%d)", exc, attempt, max_attempts)
            await asyncio.sleep(_backoff(attempt, backoff_s))


async def _parse_sse(response: httpx.Response) -> AsyncIterator[SseEvent]:
    """Parse an SSE stream into events, ignoring comment lines."""
    event_name: str | None = None
    data_lines: list[str] = []
    async for raw_line in response.aiter_lines():
        line = raw_line.rstrip("\r")
        if not line:
            if data_lines:
                yield SseEvent(event=event_name, data="\n".join(data_lines))
            event_name, data_lines = None, []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
    if data_lines:
        yield SseEvent(event=event_name, data="\n".join(data_lines))


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_attempts: int = 3,
    backoff_s: float = 1.0,
) -> dict[str, Any]:
    """POST and decode JSON, retrying transient failures."""
    attempt = 0
    while True:
        attempt += 1
        try:
            response = await client.post(url, headers=headers, json=payload)
        except httpx.TransportError as exc:
            if attempt >= max_attempts:
                raise ProviderError(f"transport error: {exc}", retryable=True) from exc
            await asyncio.sleep(_backoff(attempt, backoff_s))
            continue

        if response.status_code >= 400:
            retryable = response.status_code in _RETRYABLE_STATUS
            if retryable and attempt < max_attempts:
                await asyncio.sleep(_backoff(attempt, backoff_s))
                continue
            raise ProviderError(
                f"{response.status_code} from {url}: {response.text[:400]}",
                retryable=retryable,
                status=response.status_code,
            )

        try:
            parsed = response.json()
        except json.JSONDecodeError as exc:
            raise ProviderError("provider returned non-JSON response") from exc
        if not isinstance(parsed, dict):
            raise ProviderError("provider returned an unexpected JSON root")
        return parsed


__all__ = ["SseEvent", "iter_sse", "post_json"]
