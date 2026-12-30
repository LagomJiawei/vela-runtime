"""Hook pipeline.

Semantics, chosen so that hooks cannot make the runtime less safe:

* hooks run in ascending ``priority`` (lower = earlier), stable within equal
  priorities (registration order);
* a ``block`` outcome stops the pipeline and the tool call;
* a ``modify`` outcome replaces the parameters, and **later hooks see the
  modified parameters** — so a redaction hook cannot be bypassed by ordering;
* a hook that raises or times out is isolated: with ``fail_closed=False`` it is
  logged and skipped, with ``fail_closed=True`` the call is blocked.  An audit
  hook failing must not silently disable auditing *and* execution.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine, Iterable
from typing import Any, cast

from vela.events.bus import EventBus
from vela.events.models import HookInvoked
from vela.hooks.types import Hook, HookContext, HookEvent, HookOutcome
from vela.util.time import monotonic_ms

logger = logging.getLogger(__name__)


class HookManager:
    """Runs hooks by priority with timeout and failure isolation."""
    def __init__(
        self,
        hooks: Iterable[Hook] = (),
        *,
        bus: EventBus | None = None,
        timeout_s: float = 5.0,
        fail_closed: bool = False,
    ) -> None:
        self._hooks: list[Hook] = []
        self._bus = bus
        self._timeout_s = timeout_s
        self._fail_closed = fail_closed
        for hook in hooks:
            self.register(hook)

    # -- registration ------------------------------------------------------

    def register(self, hook: Hook) -> None:
        """Register a hook; order is decided by priority at run time."""
        if any(existing.name == hook.name for existing in self._hooks):
            raise ValueError(f"hook {hook.name!r} is already registered")
        self._hooks.append(hook)
        self._hooks.sort(key=lambda item: item.priority)

    def names(self) -> list[str]:
        return [hook.name for hook in self._hooks]

    def iter_hooks(self) -> tuple[Hook, ...]:
        """Registered hooks, in execution order (used to attach bus subscribers)."""
        return tuple(self._hooks)

    def __len__(self) -> int:
        return len(self._hooks)

    # -- execution ---------------------------------------------------------

    async def run(self, event: HookEvent, context: HookContext) -> HookOutcome:
        """Run every hook registered for ``event``; return the aggregate outcome."""
        if context.event is not event:
            context = HookContext(
                event=event,
                tool=context.tool,
                params=context.params,
                result=context.result,
                error=context.error,
                error_class=context.error_class,
                run_id=context.run_id,
                session_id=context.session_id,
                call_id=context.call_id,
                step=context.step,
                workspace=context.workspace,
                metadata=context.metadata,
            )

        final = HookOutcome()
        for hook in self._hooks:
            if not getattr(hook, "enabled", True):
                continue
            if event not in hook.events:
                continue

            started = monotonic_ms()
            outcome: HookOutcome | None
            try:
                outcome = await self._invoke(hook, context)
            except TimeoutError:
                outcome = self._on_failure(hook, event, f"timed out after {self._timeout_s}s")
            except Exception as exc:
                outcome = self._on_failure(hook, event, f"raised {type(exc).__name__}: {exc}")

            elapsed = int(monotonic_ms() - started)
            if outcome is None:
                await self._publish(hook, event, "allow", "", elapsed, context.run_id)
                continue

            await self._publish(
                hook, event, outcome.action, outcome.reason, elapsed, context.run_id
            )

            if outcome.action == "modify" and outcome.params is not None:
                context.params = outcome.params
                final = HookOutcome(
                    action="allow", reason=outcome.reason or final.reason, params=context.params
                )
                continue

            if outcome.action == "block":
                return HookOutcome(action="block", reason=outcome.reason or f"{hook.name} blocked")

        return final

    async def _invoke(self, hook: Hook, context: HookContext) -> HookOutcome | None:
        """Call a hook with a timeout, isolating any failure.

        A hook may be a coroutine function or a plain function returning an
        outcome; both are allowed by the protocol, so the raw value is untyped
        until the cast below pins the declared return type.
        """
        raw: Any = hook(context)
        if not asyncio.iscoroutine(raw):  # pragma: no cover - sync hooks
            return cast(HookOutcome | None, raw)
        coro = cast(Coroutine[Any, Any, HookOutcome | None], raw)
        if self._timeout_s > 0:
            return await asyncio.wait_for(coro, timeout=self._timeout_s)
        return await coro

    def _on_failure(self, hook: Hook, event: HookEvent, message: str) -> HookOutcome | None:
        """Report a broken hook and decide whether the call survives it."""
        logger.warning("hook %s failed during %s: %s", hook.name, event, message)
        if self._fail_closed:
            return HookOutcome.block(
                f"hook {hook.name} failed and fail_closed is enabled: {message}"
            )
        return None

    async def _publish(
        self,
        hook: Hook,
        event: HookEvent,
        decision: str,
        reason: str,
        elapsed: int,
        run_id: str,
    ) -> None:
        if self._bus is None:
            return
        await self._bus.publish(
            HookInvoked(
                run_id=run_id,
                hook=hook.name,
                event=str(event),
                decision=decision,
                reason=reason,
                elapsed_ms=elapsed,
            )
        )


def build_hook_manager(
    hooks: Iterable[Hook],
    *,
    bus: EventBus | None = None,
    timeout_s: float = 5.0,
    fail_closed: bool = False,
) -> HookManager:
    return HookManager(hooks, bus=bus, timeout_s=timeout_s, fail_closed=fail_closed)


__all__ = ["HookManager", "build_hook_manager"]
