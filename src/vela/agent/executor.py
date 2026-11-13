"""Tool execution pipeline.

One call, one code path:

``pre hooks → validation → permission → execute (retry/timeout) → post/error hooks``

Centralising it means hooks, permissions, tracing and retries cannot be bypassed
by adding a new tool or a new caller.  Every failure mode becomes a
:class:`~vela.tools.base.ToolResult` with an error class, never an exception that
would abort the run.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from vela.config.models import AgentConfig
from vela.events.bus import EventBus
from vela.events.models import (
    PermissionDecided,
    PermissionRequested,
    ToolBlocked,
    ToolFailed,
    ToolFinished,
    ToolStarted,
)
from vela.hooks.manager import HookManager
from vela.hooks.types import HookContext, HookEvent
from vela.llm.types import ToolCall
from vela.permissions.manager import PermissionManager
from vela.tools.base import ToolContext, ToolResult
from vela.tools.registry import ToolRegistry
from vela.util.time import monotonic_ms

logger = logging.getLogger(__name__)

_PREVIEW_CHARS = 200


@dataclass(slots=True)
class CallOutcome:
    """What happened to one call: result, stage, timing and attempt count."""
    call: ToolCall
    result: ToolResult
    elapsed_ms: int = 0
    stage: str = "executed"  # executed | blocked | failed
    batch: int = 0
    attempts: int = 1


@dataclass(slots=True)
class ExecutorSettings:
    """Per-run values the executor needs, kept out of tool signatures."""
    workspace: Path
    run_id: str = ""
    session_id: str = ""
    step: int = 0
    env: dict[str, str] = field(default_factory=dict)
    preview_chars: int = _PREVIEW_CHARS


class ToolExecutor:
    """The single path a call takes: hook, validate, permit, invoke, hook."""
    def __init__(
        self,
        registry: ToolRegistry,
        *,
        bus: EventBus,
        config: AgentConfig,
        settings: ExecutorSettings,
        hooks: HookManager | None = None,
        permissions: PermissionManager | None = None,
    ) -> None:
        self._registry = registry
        self._bus = bus
        self._config = config
        self._settings = settings
        self._hooks = hooks
        self._permissions = permissions

    # -- batch execution ---------------------------------------------------

    async def execute_batch(self, calls: list[ToolCall], *, batch: int = 0) -> list[CallOutcome]:
        """Run ``calls`` concurrently, bounded by ``max_tool_concurrency``.

        Results are returned in input order regardless of completion order.
        """
        if not calls:
            return []
        semaphore = asyncio.Semaphore(max(1, self._config.max_tool_concurrency))

        async def run(call: ToolCall) -> CallOutcome:
            async with semaphore:
                return await self.execute(call, batch=batch)

        tasks = [asyncio.create_task(run(call)) for call in calls]
        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        outcomes: list[CallOutcome] = []
        for call, item in zip(calls, gathered, strict=True):
            if isinstance(item, CallOutcome):
                outcomes.append(item)
            elif isinstance(item, BaseException):
                logger.exception("tool task crashed: %s", item)
                outcomes.append(
                    CallOutcome(
                        call=call,
                        result=ToolResult.error(f"internal error: {item}", "runtime_error"),
                        stage="failed",
                        batch=batch,
                    )
                )
        return outcomes

    # -- single call -------------------------------------------------------

    async def execute(self, call: ToolCall, *, batch: int = 0) -> CallOutcome:
        """Run one call through hooks, validation, permissions and retries."""
        started = monotonic_ms()
        ctx = ToolContext(
            workspace=self._settings.workspace,
            session_id=self._settings.session_id,
            run_id=self._settings.run_id,
            env=self._settings.env,
        )
        hook_context = HookContext(
            event=HookEvent.PRE_TOOL_USE,
            tool=call.name,
            params=dict(call.input),
            run_id=self._settings.run_id,
            session_id=self._settings.session_id,
            call_id=call.id,
            step=self._settings.step,
            workspace=self._settings.workspace,
        )

        # 1. pre hooks ------------------------------------------------------
        if self._hooks is not None:
            outcome = await self._hooks.run(HookEvent.PRE_TOOL_USE, hook_context)
            if outcome.action == "block":
                return await self._blocked(call, batch, "hook", outcome.reason, started)
            if outcome.params is not None:
                call = ToolCall(id=call.id, name=call.name, input=outcome.params)
                hook_context.params = outcome.params

        tool = self._registry.get(call.name)
        if tool is None:
            return await self._failed(
                call, batch, "unknown_tool", f"unknown tool: {call.name}", started
            )

        # 2. validation -----------------------------------------------------
        params: dict[str, Any]
        try:
            params = tool.validate(call.input)
        except ValidationError as exc:
            return await self._failed(call, batch, "schema_error", str(exc), started)
        except Exception as exc:  # defensive: a broken validator is not fatal
            return await self._failed(call, batch, "schema_error", str(exc), started)

        # 3. permission -----------------------------------------------------
        if self._permissions is not None:
            preview = _preview(params, self._settings.preview_chars)
            verdict = await self._permissions.authorize(
                tool=call.name,
                params=params,
                call_id=call.id,
                session_id=self._settings.session_id,
                preview=preview,
            )
            if verdict.needs_approval:  # defensive; authorize never returns ASK
                return await self._blocked(
                    call, batch, "permission", verdict.reason, started
                )
            await self._bus.publish(
                PermissionDecided(
                    run_id=self._settings.run_id,
                    call_id=call.id,
                    decision=str(verdict.decision),
                    reason=verdict.reason,
                    source=verdict.rule,
                )
            )
            if not verdict.allowed:
                return await self._blocked(call, batch, "permission", verdict.reason, started)

        # 4. execute --------------------------------------------------------
        await self._bus.publish(
            ToolStarted(
                run_id=self._settings.run_id,
                call_id=call.id,
                tool=call.name,
                params=params,
                batch=batch,
            )
        )

        result, attempts = await self._invoke_with_retry(tool, params, ctx)
        elapsed = int(monotonic_ms() - started)

        if result.is_error:
            await self._bus.publish(
                ToolFailed(
                    run_id=self._settings.run_id,
                    call_id=call.id,
                    tool=call.name,
                    error_class=result.error_type or "runtime_error",
                    message=result.content,
                    attempt=attempts,
                    elapsed_ms=elapsed,
                )
            )
            await self._run_post_hooks(
                HookEvent.TOOL_ERROR, call, params, result, error_class=result.error_type
            )
            return CallOutcome(
                call=call, result=result, elapsed_ms=elapsed, stage="failed",
                batch=batch, attempts=attempts,
            )

        await self._bus.publish(
            ToolFinished(
                run_id=self._settings.run_id,
                call_id=call.id,
                tool=call.name,
                elapsed_ms=elapsed,
                output_bytes=len(result.content.encode("utf-8")),
                preview=result.content[: self._settings.preview_chars],
            )
        )
        await self._run_post_hooks(HookEvent.POST_TOOL_USE, call, params, result)
        return CallOutcome(
            call=call, result=result, elapsed_ms=elapsed, stage="executed",
            batch=batch, attempts=attempts,
        )

    # -- internals ---------------------------------------------------------

    async def _invoke_with_retry(
        self, tool: Any, params: dict[str, Any], ctx: ToolContext
    ) -> tuple[ToolResult, int]:
        """Invoke with bounded retries; only retryable errors are retried."""
        attempts = 0
        max_attempts = max(0, self._config.tool_retries) + 1
        last: ToolResult | None = None

        while attempts < max_attempts:
            attempts += 1
            try:
                result = await asyncio.wait_for(
                    tool.invoke(params, ctx), timeout=self._config.tool_timeout_s
                )
            except TimeoutError:
                return (
                    ToolResult.error(
                        f"tool timed out after {self._config.tool_timeout_s:.0f}s", "timeout"
                    ),
                    attempts,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                result = ToolResult.error(f"{type(exc).__name__}: {exc}", "runtime_error")

            last = result
            if not result.is_error:
                return result, attempts
            # Only transient failures are retried; a schema or exit-code error
            # will fail identically on a second attempt.
            if result.error_type not in ("runtime_error", "rate_limited"):
                return result, attempts
            if attempts < max_attempts:
                await asyncio.sleep(self._config.retry_backoff_s * (2 ** (attempts - 1)))

        assert last is not None
        return last, attempts

    async def _run_post_hooks(
        self,
        event: HookEvent,
        call: ToolCall,
        params: dict[str, Any],
        result: ToolResult,
        *,
        error_class: str | None = None,
    ) -> None:
        if self._hooks is None:
            return
        await self._hooks.run(
            event,
            HookContext(
                event=event,
                tool=call.name,
                params=params,
                result=result,
                error=None if not result.is_error else result.content,
                error_class=error_class,
                run_id=self._settings.run_id,
                session_id=self._settings.session_id,
                call_id=call.id,
                step=self._settings.step,
                workspace=self._settings.workspace,
            ),
        )

    async def _blocked(
        self, call: ToolCall, batch: int, stage: str, reason: str, started: float
    ) -> CallOutcome:
        await self._bus.publish(
            ToolBlocked(
                run_id=self._settings.run_id,
                call_id=call.id,
                tool=call.name,
                stage=stage,
                reason=reason,
                batch=batch,
            )
        )
        return CallOutcome(
            call=call,
            result=ToolResult.error(
                f"Call blocked ({stage}): {reason}. "
                "Do not retry this call as-is; choose a different approach or ask the user.",
                "blocked",
            ),
            elapsed_ms=int(monotonic_ms() - started),
            stage="blocked",
            batch=batch,
        )

    async def _failed(
        self, call: ToolCall, batch: int, error_class: str, message: str, started: float
    ) -> CallOutcome:
        """Record a failure at the current stage and return its outcome."""
        await self._bus.publish(
            ToolFailed(
                run_id=self._settings.run_id,
                call_id=call.id,
                tool=call.name,
                error_class=error_class,
                message=message,
                elapsed_ms=int(monotonic_ms() - started),
            )
        )
        await self._run_post_hooks(
            HookEvent.TOOL_ERROR,
            call,
            dict(call.input),
            ToolResult.error(message, error_class),
            error_class=error_class,
        )
        return CallOutcome(
            call=call,
            result=ToolResult.error(message, error_class),
            elapsed_ms=int(monotonic_ms() - started),
            stage="failed",
            batch=batch,
        )


def _preview(params: dict[str, Any], limit: int) -> str:
    """Shorten tool output for the event record, preserving the head."""
    parts = []
    for key, value in params.items():
        text = str(value)
        if len(text) > 40:
            text = text[:40] + "…"
        parts.append(f"{key}={text}")
    joined = ", ".join(parts)
    return joined[:limit]


def permission_request_event(run_id: str, request: Any) -> PermissionRequested:
    """Adapter used by the runner to surface approval requests as events."""
    return PermissionRequested(
        run_id=run_id,
        call_id=request.call_id,
        tool=request.tool,
        preview=request.preview,
        capabilities=[str(cap) for cap in request.verdict.capabilities],
        session_id=request.session_id,
    )


__all__ = [
    "CallOutcome",
    "ExecutorSettings",
    "ToolExecutor",
    "permission_request_event",
]
