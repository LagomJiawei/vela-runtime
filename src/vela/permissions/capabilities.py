"""Capabilities and the capability allow-list.

A capability names *what* an operation does to *what* resource:
``fs.write:/repo/main.py``, ``proc.exec:git``, ``net.http:api.github.com``.
Permissions are then about capabilities, not tool names — approving
``read_file`` must not implicitly approve ``shell``.

Matching is glob-based and case-insensitive on Windows.  A pattern ending in
``/`` is treated as a directory prefix, so ``fs.read:/repo/`` covers the tree.
"""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass, field
from enum import StrEnum


class CapabilityKind(StrEnum):
    """The resource families the policy reasons about."""
    FS_READ = "fs.read"
    FS_WRITE = "fs.write"
    PROC_EXEC = "proc.exec"
    NET_HTTP = "net.http"
    SESSION_NOTES = "session.notes"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class Capability:
    """One concrete permission, for example ``fs.write:/repo/a.txt``."""
    kind: str
    target: str = ""

    def __str__(self) -> str:
        return f"{self.kind}:{self.target}" if self.target else self.kind

    @property
    def key(self) -> str:
        """Stable cache key (case-folded on Windows)."""
        text = str(self)
        return text.casefold() if os.name == "nt" else text


class Decision(StrEnum):
    """Policy verdict: allow, ask or deny, with the capabilities covered."""
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class Verdict:
    """Outcome of policy evaluation, with the reason kept for the audit trail."""

    decision: Decision
    reason: str
    capabilities: tuple[Capability, ...] = ()
    rule: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOW

    @property
    def needs_approval(self) -> bool:
        return self.decision is Decision.ASK


def _fold(value: str) -> str:
    return value.casefold() if os.name == "nt" else value


def matches(pattern: str, capability: str) -> bool:
    """Glob match with directory-prefix support.

    A pattern ending in ``/`` matches the directory itself *and* its subtree, so
    ``fs.read:/repo/`` covers both ``fs.read:/repo`` and ``fs.read:/repo/a.py``.
    """
    pattern_folded = _fold(pattern)
    value_folded = _fold(capability)
    if pattern_folded.endswith("/"):
        return value_folded == pattern_folded.rstrip("/") or value_folded.startswith(
            pattern_folded
        )
    if pattern_folded.endswith(":*"):
        return value_folded.startswith(pattern_folded[:-1])
    return fnmatch.fnmatchcase(value_folded, pattern_folded)


@dataclass(slots=True)
class CapabilitySet:
    """Allow/deny patterns; deny always wins."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = field(default_factory=tuple)

    def permits(self, capability: Capability) -> bool:
        """Whether this decision allows the capability without a prompt."""
        text = str(capability)
        if any(matches(pattern, text) for pattern in self.deny):
            return False
        return any(matches(pattern, text) for pattern in self.allow)

    def denied(self, capability: Capability) -> bool:
        return any(matches(pattern, str(capability)) for pattern in self.deny)

    def explain(self, capability: Capability) -> str:
        """Human-readable reason for the decision."""
        text = str(capability)
        for pattern in self.deny:
            if matches(pattern, text):
                return f"denied by pattern {pattern!r}"
        return f"not covered by any allow rule ({len(self.allow)} rule(s))"


__all__ = [
    "Capability",
    "CapabilityKind",
    "CapabilitySet",
    "Decision",
    "Verdict",
    "matches",
]
