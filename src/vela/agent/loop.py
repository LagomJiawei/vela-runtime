"""The agent loop.

One iteration is ``plan → act → observe``:

* **plan** — one LLM call with the current history;
* **observe** — the assistant message is appended verbatim (thinking blocks
  included, because providers require them back);
* **act** — tool calls are scheduled by dependency and executed concurrently
  where safe; results are appended as a single user message in call order;
* terminate on ``end_turn``, on step exhaustion, or on an unrecoverable error.

Token accounting is delegated to the model's real tokenizer
(:mod:`vela.tokens`), and the reported ``context_pct`` uses the model's real
window (:mod:`vela.models`) — no global default.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

from vela.agent.context import ExecutionContext
from vela.agent.executor import ExecutorSettings, ToolExecutor
from vela.agent.scheduler import plan_schedule
from vela.config.models import AgentConfig
from vela.events.bus import EventBus
from vela.events.models import (
    LlmToken,
    LlmUsage,
    ModelSelected,
    StepFinished,
    StepStarted,
    ToolsPlanned,
)
from vela.hooks.manager import HookManager
from vela.llm.base import ChatModel, LlmProvider, ProviderError
from vela.llm.types import LlmRequest, LlmResponse
from vela.permissions.manager import PermissionManager
from vela.tokens.base import BaseTokenCounter
from vela.tools.base import ToolContext
from vela.tools.registry import ToolRegistry
from vela.util.time import monotonic_ms

logger = logging.getLogger(__name__)

TokenSink = Callable[[str], Awaitable[None] | None]


class Compactor(Protocol):
    """Structural type of the compactor the loop accepts."""

    async def compact(self, context: ExecutionContext, provider: ChatModel) -> Any: ...


class AgentLoop:
    """One run: plan, call the model, execute tools, observe, until done."""
    def __init__(
        self,
        provider: LlmProvider,
        registry: ToolRegistry,
        bus: EventBus,
        *,
        config: AgentConfig,
        workspace: Path,
        hooks: HookManager | None = None,
        permissions: PermissionManager | None = None,
        max_output_tokens: int = 4096,
        stream: bool = True,
        compactor: Compactor | None = None,
        compact_threshold: float = 0.0,
        session_id: str = "",
        counter: BaseTokenCounter | None = None,
        on_token: TokenSink | None = None,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._bus = bus
        self._config = config
        self._workspace = workspace
        self._hooks = hooks
        self._permissions = permissions
        self._max_output_tokens = max_output_tokens
        self._stream = stream
        self._compactor = compactor
        self._compact_threshold = compact_threshold
        self._session_id = session_id
        self._counter = counter
        self._on_token = on_token
        self._model_announced = False

    async def run(self, context: ExecutionContext) -> None:
        await self._announce_model(context)

        while not context.is_done():
            context.step += 1
            step_started = monotonic_ms()
            await self._bus.publish(
                StepStarted(
                    run_id=context.run_id,
                    step=context.step,
                    context_tokens=self._estimate_tokens(context),
                    context_window=self._provider.context_window,
                )
            )

            response = await self._call_llm(context)
            if response is None:
                return

            context.add_assistant(response)
            await self._publish_usage(context, response)

            executed = 0
            if response.wants_tools:
                executed = await self._act(context, response)
            elif response.stop_reason == "max_tokens" and response.tool_calls:
                # The output limit truncated a tool call; keep the transcript
                # balanced so the next turn is accepted by the API.
                for call in response.tool_calls:
                    context.add_tool_results(
                        [
                            (
                                call.id,
                                "Error: output token limit reached before this tool call could "
                                "complete. Break the task into smaller steps.",
                                True,
                            )
                        ]
                    )
                context.mark_failed("max_tokens")

            if not context.is_done():
                if response.stop_reason == "end_turn" or (
                    response.stop_reason == "tool_use" and not response.tool_calls
                ):
                    context.mark_success(response.text)
                elif context.step >= context.max_steps:
                    context.mark_failed("exceeded_max_steps")

            await self._bus.publish(
                StepFinished(
                    run_id=context.run_id,
                    step=context.step,
                    stop_reason=response.stop_reason,
                    tool_calls=executed,
                    duration_ms=int(monotonic_ms() - step_started),
                )
            )

            await self._maybe_compact(context, response)

    # -- steps -------------------------------------------------------------

    async def _announce_model(self, context: ExecutionContext) -> None:
        """Publish the resolved model before the first request."""
        if self._model_announced:
            return
        self._model_announced = True
        await self._bus.publish(
            ModelSelected(
                run_id=context.run_id,
                provider=self._provider.name,
                model=self._provider.model,
                context_window=self._provider.context_window,
            )
        )

    def _estimate_tokens(self, context: ExecutionContext) -> int:
        if self._counter is None:
            return 0
        return self._counter.count_request(
            system=context.system_prompt(),
            messages=context.messages,
            tools=self._registry.schemas(),
        )

    async def _call_llm(self, context: ExecutionContext) -> LlmResponse | None:
        """Issue one model call, streaming tokens and accumulating usage."""
        estimated = self._estimate_tokens(context)
        window = self._provider.context_window
        if self._counter is not None and window > 0 and estimated >= window:
            logger.warning(
                "context overflow run=%s estimated=%d window=%d", context.run_id, estimated, window
            )
            context.mark_failed("context_overflow")
            return None

        request = LlmRequest(
            model=self._provider.model,
            messages=context.messages,
            tools=self._registry.schemas(),
            system=context.system_prompt(),
            max_output_tokens=self._max_output_tokens,
            stream=self._stream,
        )

        async def on_token(text: str) -> None:
            if self._on_token is not None:
                result = self._on_token(text)
                if isinstance(result, Awaitable):
                    await result
            await self._bus.publish(
                LlmToken(run_id=context.run_id, step=context.step, token=text)
            )

        try:
            return await self._provider.complete(request, on_token)
        except asyncio.CancelledError:
            context.mark_failed("cancelled")
            raise
        except ProviderError as exc:
            logger.warning("provider error run_id=%s: %s", context.run_id, exc)
            context.mark_failed("llm_error")
            return None
        except Exception:
            logger.exception("unexpected provider failure run_id=%s", context.run_id)
            context.mark_failed("llm_error")
            return None

    async def _publish_usage(self, context: ExecutionContext, response: LlmResponse) -> None:
        usage = response.usage
        await self._bus.publish(
            LlmUsage(
                run_id=context.run_id,
                step=context.step,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                context_window=usage.context_window,
                context_pct=usage.context_pct,
                cached_input_tokens=usage.cached_input_tokens,
                estimated_input_tokens=usage.estimated_input_tokens,
            )
        )

    async def _act(self, context: ExecutionContext, response: LlmResponse) -> int:
        """Plan the turn's tool calls, run the batches and collect ordered results."""
        calls = response.tool_calls
        tool_ctx = ToolContext(
            workspace=self._workspace,
            session_id=self._session_id,
            run_id=context.run_id,
        )
        # Access is declared per concrete argument: the same tool can be read-only
        # for one path and exclusive for another, so it cannot be a class constant.
        accesses = [
            self._registry.access_for(call.name, call.input, tool_ctx) for call in calls
        ]
        schedule = plan_schedule(
            calls, accesses, parallel=self._config.parallel_tools != "off"
        )
        await self._bus.publish(
            ToolsPlanned(
                run_id=context.run_id,
                step=context.step,
                parallel=schedule.parallel,
                batches=[[planned.call.id for planned in batch] for batch in schedule.batches],
                conflicts=schedule.conflicts,
            )
        )

        executor = ToolExecutor(
            self._registry,
            bus=self._bus,
            config=self._config,
            settings=ExecutorSettings(
                workspace=self._workspace,
                run_id=context.run_id,
                session_id=self._session_id,
                step=context.step,
            ),
            hooks=self._hooks,
            permissions=self._permissions,
        )

        # Keyed by the model's call index, not by completion order: a batch may
        # finish in any order, but the transcript has to replay deterministically.
        outcomes: dict[int, tuple[str, str, bool]] = {}
        for batch_index, batch in enumerate(schedule.batches):
            batch_calls = [planned.call for planned in batch]
            results = await executor.execute_batch(batch_calls, batch=batch_index)
            for planned, outcome in zip(batch, results, strict=True):
                outcomes[planned.index] = (
                    outcome.call.id,
                    outcome.result.content,
                    outcome.result.is_error,
                )

        ordered = [outcomes[index] for index in sorted(outcomes)]
        context.add_tool_results(ordered)
        context.tool_calls_total += len(ordered)
        return len(ordered)

    async def _maybe_compact(self, context: ExecutionContext, response: LlmResponse) -> None:
        if (
            self._compactor is None
            or self._compact_threshold <= 0
            or context.is_done()
            or response.stop_reason != "tool_use"
            or response.usage.context_window <= 0
            or response.usage.context_pct < self._compact_threshold
        ):
            return
        try:
            await self._compactor.compact(context, self._provider)
        except Exception:
            # Compaction is an optimisation; never fail a run because of it.
            logger.exception("compaction failed run_id=%s", context.run_id)


__all__ = ["AgentLoop", "Compactor", "TokenSink"]
