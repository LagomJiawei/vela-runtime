"""Agent runner — the assembled runtime.

Responsibilities:

* resolve provider, model, tokenizer, permissions and hooks from configuration;
* open (or resume) a session and build the execution context from its history;
* attach tracing and run the loop;
* persist the resulting transcript and run record, and return a summary.

Everything below this layer (loop, executor, scheduler) is deliberately free of
configuration and filesystem knowledge, which is what keeps them testable.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vela.agent.context import ExecutionContext
from vela.agent.loop import AgentLoop
from vela.config.models import Config
from vela.context_engine.compactor import Compactor
from vela.errors import VelaError
from vela.events.bus import EventBus
from vela.events.models import (
    PermissionRequested,
    RunFinished,
    RunStarted,
    SessionOpened,
)
from vela.hooks import build_manager
from vela.hooks.types import HookContext, HookEvent
from vela.llm.base import LlmProvider
from vela.llm.registry import ProviderRegistry
from vela.llm.types import Usage
from vela.mcp.manager import McpManager
from vela.permissions import PermissionManager, PermissionPolicy
from vela.permissions.manager import DenyAllAsker, PermissionAsker
from vela.session import SessionManager, SessionMode, build_session_manager
from vela.tokens import TokenCounterRegistry
from vela.tools.base import ToolResult
from vela.tools.builtin import build_tool_registry
from vela.tools.builtin.spawn_agent import SpawnAgentTool
from vela.tools.registry import ToolRegistry
from vela.tracing import TraceRecorder
from vela.util.ids import new_run_id
from vela.util.time import monotonic_ms, now_iso

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RunResult:
    """Everything a caller needs to know about a finished run."""
    run_id: str
    status: str
    result: str
    steps: int = 0
    reason: str | None = None
    session_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0
    trace_path: str | None = None
    tool_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentRunner:
    """Assembles provider, session, hooks, tracing and tools for one run."""
    def __init__(
        self,
        config: Config,
        *,
        workspace: Path | None = None,
        bus: EventBus | None = None,
        asker: PermissionAsker | None = None,
        sessions: SessionManager | None = None,
        transport: Any = None,
        env: dict[str, str] | None = None,
        max_steps: int | None = None,
        allowed_tools: list[str] | None = None,
        providers: ProviderRegistry | None = None,
        subagent_depth: int = 0,
    ) -> None:
        self._config = config
        self._workspace = (workspace or Path.cwd()).resolve()
        self._bus = bus or EventBus()
        self._asker = asker or DenyAllAsker()
        self._max_steps = max_steps or config.agent.max_steps
        self._allowed_tools = allowed_tools
        self._env = env
        self._depth = subagent_depth
        self._subagent_slots = asyncio.Semaphore(max(1, config.subagent.max_parallel))

        config.ensure_directories()
        self._tokens = TokenCounterRegistry.from_config(config.tokens)
        self._providers = providers or ProviderRegistry(
            config.llm, self._tokens, transport=transport, env=env
        )
        self._sessions = sessions or build_session_manager(config)

    # -- introspection -----------------------------------------------------

    @property
    def sessions(self) -> SessionManager:
        return self._sessions

    @property
    def workspace(self) -> Path:
        return self._workspace

    # -- public API --------------------------------------------------------

    async def run(
        self,
        goal: str,
        *,
        session_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        mode: str = SessionMode.CHAT,
        on_token: Any = None,
    ) -> RunResult:
        """Execute one goal end to end and return a summary of the run."""
        run_id = new_run_id()
        started_at = now_iso()
        started = monotonic_ms()

        llm = self._providers.resolve(provider=provider, model=model)
        session, history = self._prepare_session(goal, session_id, mode)
        notes_sink = self._sessions.note_sink(session.id)

        registry = self._build_registry(notes_sink)
        mcp_manager: McpManager | None = None
        if self._config.mcp.enabled and self._config.mcp.servers:
            mcp_manager = McpManager(self._config.mcp, env=self._env)
            try:
                for tool in await mcp_manager.start():
                    if tool.name not in registry:
                        registry.register(tool)
            except VelaError:
                await mcp_manager.close()
                raise
        policy = PermissionPolicy(self._config.permissions, self._workspace)
        permissions = PermissionManager(
            policy,
            asker=self._asker,
            timeout_s=self._config.permissions.timeout_s,
            on_request=self._on_permission_request(run_id),
        )
        hooks = build_manager(self._config.hooks, self._workspace, bus=self._bus)
        for hook in hooks.iter_hooks():
            attach = getattr(hook, "attach", None)
            if callable(attach):
                attach(self._bus)

        recorder = (
            TraceRecorder.attach(self._config, run_id, self._bus)
            if self._config.trace.enabled
            else None
        )

        counter = self._tokens.for_spec(llm.spec)
        compactor = Compactor(
            counter=counter,
            bus=self._bus,
            keep_recent_turns=self._config.compaction.keep_recent_turns,
            session_id=session.id,
            on_summary=self._summary_writer(session.id),
            on_replace=self._transcript_writer(session.id),
        )

        context = ExecutionContext.from_history(
            run_id=run_id,
            goal=goal,
            history=history,
            max_steps=self._max_steps,
            global_context=_read_context(Path("~/.vela/context.md")),
            project_context=_read_context(self._workspace / ".vela" / "context.md"),
            session_notes=self._sessions.notes(session.id),
            system_prompt_override=None,
        )
        prefill_len = len(history)

        await self._bus.publish(
            RunStarted(
                run_id=run_id,
                goal=goal,
                session_id=session.id,
                provider=llm.name,
                model=llm.model,
                workspace=str(self._workspace),
            )
        )
        await self._bus.publish(
            SessionOpened(
                session_id=session.id,
                mode=str(session.mode),
                resumed=session_id is not None,
                message_count=len(history),
            )
        )
        await hooks.run(
            HookEvent.RUN_START,
            HookContext(
                event=HookEvent.RUN_START,
                run_id=run_id,
                session_id=session.id,
                workspace=self._workspace,
                metadata={"goal": goal, "model": llm.model, "provider": llm.name},
            ),
        )

        loop = AgentLoop(
            llm,
            registry,
            self._bus,
            config=self._config.agent,
            workspace=self._workspace,
            hooks=hooks,
            permissions=permissions,
            max_output_tokens=self._config.llm.max_output_tokens,
            stream=self._config.llm.stream,
            compactor=compactor,
            compact_threshold=self._config.compaction.auto_threshold,
            session_id=session.id,
            counter=counter,
            on_token=on_token,
        )
        try:
            await loop.run(context)
        finally:
            await self._persist(session.id, context, prefill_len, run_id, started_at)
            duration = int(monotonic_ms() - started)
            await self._bus.publish(
                RunFinished(
                    run_id=run_id,
                    status=context.status,
                    steps=context.step,
                    reason=context.reason,
                    duration_ms=duration,
                    input_tokens=context.input_tokens,
                    output_tokens=context.output_tokens,
                )
            )
            await hooks.run(
                HookEvent.RUN_END,
                HookContext(
                    event=HookEvent.RUN_END,
                    run_id=run_id,
                    session_id=session.id,
                    workspace=self._workspace,
                    error=context.reason,
                    metadata={
                        "status": context.status,
                        "steps": context.step,
                        "duration_ms": duration,
                    },
                ),
            )
            if recorder is not None:
                await recorder.close()
            if mcp_manager is not None:
                await mcp_manager.close()
            await _aclose(llm)

        return RunResult(
            run_id=run_id,
            status=context.status,
            result=context.result,
            steps=context.step,
            reason=context.reason,
            session_id=session.id,
            input_tokens=context.input_tokens,
            output_tokens=context.output_tokens,
            duration_ms=int(monotonic_ms() - started),
            trace_path=str(recorder.path) if recorder is not None else None,
            tool_calls=context.tool_calls_total,
            metadata={
                "provider": llm.name,
                "model": llm.model,
                "context_window": llm.context_window,
                "tokenizer": counter.name,
                "compacted": context.compacted,
                "started_at": started_at,
                "cost_usd": Usage(
                    input_tokens=context.input_tokens,
                    output_tokens=context.output_tokens,
                ).cost_usd(
                    llm.spec.input_price_per_mtok,
                    llm.spec.output_price_per_mtok,
                ),
            },
        )

    # -- helpers -----------------------------------------------------------

    def _build_registry(self, notes_sink: Callable[[str, str], None]) -> ToolRegistry:
        """Assemble the tool set for this run, including optional subagents."""
        registry = build_tool_registry(notes=notes_sink, include=self._allowed_tools)
        if not self._should_expose_subagent():
            return registry
        registry.register(SpawnAgentTool(self._spawn_subagent))
        return registry

    def _should_expose_subagent(self) -> bool:
        """Whether depth and whitelist allow the spawn tool here."""
        limits = self._config.subagent
        if not limits.enabled or self._depth >= limits.max_depth:
            return False
        if self._allowed_tools is not None and SpawnAgentTool.name not in self._allowed_tools:
            return False
        return True

    async def _spawn_subagent(self, params: dict[str, Any]) -> ToolResult:
        """Run one child agent and return a summary the parent can act on."""
        limits = self._config.subagent
        goal = str(params.get("goal") or "").strip()
        if not goal:
            return ToolResult.error("spawn_agent requires a non-empty goal", "schema_error")
        if self._depth >= limits.max_depth:
            return ToolResult.error(
                f"subagent depth limit reached (max_depth={limits.max_depth})", "subagent_limit"
            )

        context = str(params.get("context") or "").strip()
        prompt = goal if not context else f"{goal}\n\nContext provided by the parent:\n{context}"
        requested = params.get("max_steps")
        child_steps = limits.max_steps
        if isinstance(requested, int) and requested > 0:
            child_steps = min(requested, limits.max_steps)

        async with self._subagent_slots:
            child = AgentRunner(
                self._config,
                workspace=self._workspace,
                bus=self._bus,
                asker=self._asker,
                sessions=self._sessions,
                env=self._env,
                providers=self._providers,
                max_steps=child_steps,
                allowed_tools=self._allowed_tools,
                subagent_depth=self._depth + 1,
            )
            try:
                result = await child.run(prompt, mode=SessionMode.ONE_SHOT)
            except VelaError as exc:
                return ToolResult.error(f"subagent failed to start: {exc}", "subagent_failed")

        summary = result.result.strip() or "(the child produced no final message)"
        data = {
            "run_id": result.run_id,
            "session_id": result.session_id,
            "steps": result.steps,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "status": result.status,
            "depth": self._depth + 1,
        }
        if result.status != "success":
            return ToolResult.error(
                f"status: {result.status}\nreason: {result.reason or 'unknown'}\n\n{summary}",
                "subagent_failed",
            )
        return ToolResult.ok(
            f"status: success\nsteps: {result.steps}\n\n{summary}",
            **data,
        )

    def _prepare_session(
        self, goal: str, session_id: str | None, mode: str
    ) -> tuple[Any, list[dict[str, Any]]]:
        """Create or resume the session and append the user message."""
        if session_id:
            self._sessions.resume(session_id)  # reopen + validate
            self._sessions.append_user_message(session_id, goal)
            session = self._sessions.get(session_id)
            return session, self._sessions.history(session_id)

        session = self._sessions.create(mode=mode, cwd=self._workspace)
        self._sessions.append_user_message(session.id, goal)
        return session, self._sessions.history(session.id)

    async def _persist(
        self,
        session_id: str,
        context: ExecutionContext,
        prefill_len: int,
        run_id: str,
        started_at: str,
    ) -> None:
        try:
            if context.compacted:
                self._sessions.store.replace_transcript(session_id, context.messages)
            else:
                self._sessions.append_messages(
                    session_id, context.messages[prefill_len:], run_id=run_id
                )
            self._sessions.finish_run(
                session_id,
                run_id=run_id,
                status=context.status,
                steps=context.step,
                result=context.result,
                reason=context.reason,
                started_at=started_at,
            )
        except Exception:
            logger.exception("failed to persist run %s", run_id)

    def _summary_writer(self, session_id: str) -> Callable[[str], None]:
        def _write(text: str) -> None:
            self._sessions.store.write_summary(session_id, text)

        return _write

    def _transcript_writer(self, session_id: str) -> Callable[[list[dict[str, Any]]], None]:
        def _write(messages: list[dict[str, Any]]) -> None:
            self._sessions.store.replace_transcript(session_id, messages)

        return _write

    def _on_permission_request(self, run_id: str) -> Any:
        async def _emit(request: Any) -> None:
            await self._bus.publish(
                PermissionRequested(
                    run_id=run_id,
                    call_id=request.call_id,
                    tool=request.tool,
                    preview=request.preview,
                    capabilities=[str(cap) for cap in request.verdict.capabilities],
                    session_id=request.session_id,
                )
            )

        return _emit


def _read_context(path: Path) -> str:
    try:
        return path.expanduser().read_text(encoding="utf-8")
    except OSError:
        return ""


async def _aclose(provider: LlmProvider) -> None:
    try:
        await provider.aclose()
    except Exception:  # pragma: no cover - close failures are not actionable
        logger.debug("provider close failed", exc_info=True)


__all__ = ["AgentRunner", "RunResult", "VelaError"]
