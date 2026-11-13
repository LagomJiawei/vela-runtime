"""Asynchronous event bus.

Two properties matter here:

1. **A subscriber failure must never fail a run.**  Observability is best-effort;
   an unwritable trace file should degrade, not abort the agent.
2. **Ordering is preserved per publish.**  Subscribers are awaited in
   registration order so a renderer that sees ``tool.started`` is guaranteed to
   see ``tool.finished`` afterwards.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable
from typing import TypeVar

from vela.events.models import Event

logger = logging.getLogger(__name__)

EventHandler = Callable[[Event], Awaitable[None] | None]
E = TypeVar("E", bound=Event)


class EventBus:
    """Minimal in-process pub/sub with error isolation."""

    def __init__(self, *, strict: bool = False) -> None:
        self._subscribers: list[tuple[EventHandler, type[Event] | None]] = []
        self._strict = strict
        self._published = 0

    @property
    def published(self) -> int:
        """Number of events published — used by tests to assert wiring."""
        return self._published

    def subscribe(
        self, handler: EventHandler, *, event_type: type[Event] | None = None
    ) -> Callable[[], None]:
        """Register a handler; returns an idempotent unsubscribe callable."""
        entry = (handler, event_type)
        self._subscribers.append(entry)

        def unsubscribe() -> None:
            try:
                self._subscribers.remove(entry)
            except ValueError:  # pragma: no cover - double unsubscribe
                pass

        return unsubscribe

    async def publish(self, event: Event) -> None:
        self._published += 1
        for handler, event_type in tuple(self._subscribers):
            if event_type is not None and not isinstance(event, event_type):
                continue
            try:
                result = handler(event)
                if isinstance(result, Awaitable):
                    await result
            except Exception:
                if self._strict:
                    raise
                logger.exception(
                    "event handler failed type=%s handler=%s", event.type, handler
                )

    async def publish_all(self, events: Iterable[Event]) -> None:
        for event in events:
            await self.publish(event)


def collecting_bus(sink: list[Event]) -> EventBus:
    """Build a bus whose only subscriber appends to ``sink`` (test helper)."""
    bus = EventBus()

    def _collect(event: Event) -> None:
        sink.append(event)

    bus.subscribe(_collect)
    return bus
