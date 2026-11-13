"""Provider contract.

A provider is responsible for exactly three things: turn a
:class:`~vela.llm.types.LlmRequest` into a :class:`~vela.llm.types.LlmResponse`,
report usage, and stream tokens.  Everything else — retries at the tool level,
context management, permissions — belongs to the runtime.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Protocol

from vela.llm.types import LlmRequest, LlmResponse
from vela.models import ModelSpec

TokenCallback = Callable[[str], Awaitable[None]]


class ChatModel(Protocol):
    """The minimal model surface a consumer may depend on.

    Loop and compactor only need an id and one completion, so they accept this
    protocol instead of the full provider: a test stub satisfies it without
    inheriting transport, retries or credentials.
    """

    @property
    def model(self) -> str: ...

    async def complete(
        self, request: LlmRequest, on_token: TokenCallback | None = None
    ) -> LlmResponse: ...


class ProviderError(Exception):
    """A provider call failed.  ``retryable`` guides the caller, not the wire."""

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class LlmProvider(ABC):
    """Base class for all providers."""

    #: Registry key, e.g. ``anthropic``.
    name: str = "base"

    def __init__(self, spec: ModelSpec, *, timeout_s: float = 120.0) -> None:
        self.spec = spec
        self.timeout_s = timeout_s

    @property
    def model(self) -> str:
        return self.spec.id

    @property
    def context_window(self) -> int:
        return self.spec.context_window

    @abstractmethod
    async def complete(
        self, request: LlmRequest, on_token: TokenCallback | None = None
    ) -> LlmResponse:
        """Execute one completion, optionally streaming text deltas to ``on_token``."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook, not an abstract method
        """Release transport resources.  Providers without state need not override."""

    async def __aenter__(self) -> LlmProvider:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


__all__ = ["ChatModel", "LlmProvider", "ProviderError", "TokenCallback"]
