"""Permission manager: policy + interactive approval + grant caching.

Caching is capability-scoped, never tool-scoped.  "Always allow" on
``fs.write:/repo/notes.md`` must not silently allow ``fs.write:/etc/passwd``,
and it must never grant ``proc.exec`` as a side effect.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from vela.permissions.capabilities import Capability, Decision, Verdict
from vela.permissions.policy import PermissionPolicy
from vela.util.jsonl import write_json_atomic

logger = logging.getLogger(__name__)

ALLOW_DECISIONS = frozenset({"allow_once", "always_allow"})
DENY_DECISIONS = frozenset({"deny_once", "always_deny"})


@dataclass(slots=True)
class PermissionRequest:
    """What a human (or an approval service) sees before deciding."""

    call_id: str
    tool: str
    params: dict[str, object]
    verdict: Verdict
    session_id: str = ""
    preview: str = ""

    @property
    def capability_summary(self) -> str:
        return ", ".join(str(cap) for cap in self.verdict.capabilities) or self.tool


class PermissionAsker(Protocol):
    """Interface a UI implements to answer an approval prompt."""
    async def ask(self, request: PermissionRequest) -> str: ...


class DenyAllAsker:
    """Used when no interactive channel exists."""

    async def ask(self, request: PermissionRequest) -> str:
        return "deny_once"


@dataclass(slots=True)
class GrantStore:
    """Session + persisted capability grants."""

    path: Path | None = None
    persist: bool = False
    session: dict[str, str] = field(default_factory=dict)
    persistent: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.path is not None and self.path.exists():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
                grants = payload.get("grants", {}) if isinstance(payload, dict) else {}
                self.persistent = {
                    str(key): str(value) for key, value in grants.items()
                    if value in ("allow", "deny")
                }
            except (OSError, json.JSONDecodeError):
                logger.warning("ignoring unreadable grant file %s", self.path)

    def lookup(self, capability: Capability) -> str | None:
        key = capability.key
        return self.session.get(key) or self.persistent.get(key)

    def remember(self, capability: Capability, decision: str, *, session_only: bool) -> None:
        """Cache a decision at capability scope, never at tool scope."""
        key = capability.key
        self.session[key] = decision
        if session_only:
            return
        self.persistent[key] = decision
        if self.persist and self.path is not None:
            write_json_atomic(self.path, {"version": 1, "grants": self.persistent})

    def describe(self) -> dict[str, int]:
        return {"session": len(self.session), "persistent": len(self.persistent)}


class PermissionManager:
    """Wraps :class:`PermissionPolicy` with approval and caching."""

    def __init__(
        self,
        policy: PermissionPolicy,
        *,
        asker: PermissionAsker | None = None,
        timeout_s: float = 60.0,
        grants: GrantStore | None = None,
        on_request: Callable[[PermissionRequest], Awaitable[None]] | None = None,
    ) -> None:
        self._policy = policy
        self._asker = asker
        self._timeout_s = timeout_s
        self._grants = grants or GrantStore()
        self._on_request = on_request

    @property
    def policy(self) -> PermissionPolicy:
        return self._policy

    def evaluate(self, tool: str, params: dict[str, object]) -> Verdict:
        return self._policy.evaluate(tool, params)

    async def authorize(
        self,
        *,
        tool: str,
        params: dict[str, object],
        call_id: str = "",
        session_id: str = "",
        preview: str = "",
    ) -> Verdict:
        """Decide, prompt when needed, and cache the operator's answer."""
        verdict = self._policy.evaluate(tool, params)
        if verdict.decision is Decision.ALLOW or verdict.decision is Decision.DENY:
            return verdict

        cached = self._cached_verdict(verdict)
        if cached is not None:
            return cached

        request = PermissionRequest(
            call_id=call_id,
            tool=tool,
            params=params,
            verdict=verdict,
            session_id=session_id,
            preview=preview,
        )
        if self._on_request is not None:
            await self._on_request(request)

        if self._asker is None:
            return Verdict(
                Decision.DENY,
                "approval required but no interactive approver is available",
                verdict.capabilities,
                rule="no-approver",
            )

        try:
            if self._timeout_s > 0:
                raw = await asyncio.wait_for(self._asker.ask(request), timeout=self._timeout_s)
            else:
                raw = await self._asker.ask(request)
        except TimeoutError:
            return Verdict(
                Decision.DENY,
                f"approval timed out after {self._timeout_s:.0f}s",
                verdict.capabilities,
                rule="timeout",
            )
        except Exception as exc:  # an asker bug must not grant access
            logger.exception("permission asker failed")
            return Verdict(
                Decision.DENY,
                f"approval channel failed: {exc}",
                verdict.capabilities,
                rule="asker-error",
            )

        decision = raw.strip().lower()
        if decision in ALLOW_DECISIONS:
            if decision == "always_allow":
                self._remember(verdict.capabilities, "allow", session_only=False)
            return Verdict(
                Decision.ALLOW,
                f"approved by user ({decision})",
                verdict.capabilities,
                rule="user-approved",
            )

        if decision in DENY_DECISIONS:
            if decision == "always_deny":
                self._remember(verdict.capabilities, "deny", session_only=False)
            return Verdict(
                Decision.DENY,
                f"denied by user ({decision})",
                verdict.capabilities,
                rule="user-denied",
            )

        return Verdict(
            Decision.DENY,
            f"unrecognised approval response: {decision!r}",
            verdict.capabilities,
            rule="invalid-response",
        )

    # -- internals ---------------------------------------------------------

    def _cached_verdict(self, verdict: Verdict) -> Verdict | None:
        """Reuse a stored grant only for the same capabilities."""
        if not verdict.capabilities:
            return None
        decisions = {self._grants.lookup(cap) for cap in verdict.capabilities}
        if "deny" in decisions:
            return Verdict(
                Decision.DENY, "a required capability is persistently denied",
                verdict.capabilities, rule="cached-deny",
            )
        if decisions == {"allow"}:
            return Verdict(
                Decision.ALLOW, "all required capabilities were previously approved",
                verdict.capabilities, rule="cached-allow",
            )
        return None

    def _remember(
        self, capabilities: tuple[Capability, ...], decision: str, *, session_only: bool
    ) -> None:
        for capability in capabilities:
            self._grants.remember(capability, decision, session_only=session_only)
