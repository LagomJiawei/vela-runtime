"""Declared side effects — the input to dependency analysis.

A tool that cannot describe what it touches cannot be parallelised safely.  Each
tool therefore returns a :class:`ToolAccess` for a concrete argument set, and the
scheduler builds a conflict graph from those declarations.  This is what allows
five independent reads to overlap while a read-modify-write sequence stays
ordered.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from vela.util.paths import path_globs_overlap, paths_overlap


def _key(path: Path) -> str:
    text = os.path.normpath(str(path))
    return text.casefold() if os.name == "nt" else text


@dataclass(frozen=True, slots=True)
class ToolAccess:
    """Resources a tool call reads, writes, or occupies exclusively.

    ``opaque`` marks a call whose effects cannot be described (a shell command
    that shells out to an unknown program, an MCP tool).  Opaque calls conflict
    with everything, including each other — the scheduler degrades to ordered
    execution rather than assuming safety it cannot prove.
    """

    reads: frozenset[Path] = field(default_factory=frozenset)
    writes: frozenset[Path] = field(default_factory=frozenset)
    exclusive: frozenset[str] = field(default_factory=frozenset)
    opaque: bool = False

    @classmethod
    def none(cls) -> ToolAccess:
        return cls()

    @classmethod
    def read(cls, *paths: Path) -> ToolAccess:
        return cls(reads=frozenset(paths))

    @classmethod
    def write(cls, *paths: Path) -> ToolAccess:
        return cls(writes=frozenset(paths))

    @classmethod
    def serialize(cls, reason: str) -> ToolAccess:
        """Always run alone."""
        return cls(exclusive=frozenset({reason}), opaque=True)

    def is_empty(self) -> bool:
        return not (self.reads or self.writes or self.exclusive or self.opaque)

    def describe(self) -> dict[str, object]:
        return {
            "reads": sorted(_key(path) for path in self.reads),
            "writes": sorted(_key(path) for path in self.writes),
            "exclusive": sorted(self.exclusive),
            "opaque": self.opaque,
        }


def conflict_reason(left: ToolAccess, right: ToolAccess) -> str | None:
    """Return a human-readable reason the two calls must not overlap.

    ``None`` means they are safe to run concurrently.
    """
    if left.opaque or right.opaque:
        return "opaque-effect"

    shared_exclusive = left.exclusive & right.exclusive
    if shared_exclusive:
        return f"exclusive:{sorted(shared_exclusive)[0]}"

    # A write conflicts with any access to an overlapping path.  The label is
    # orientation-independent: it names the kind of hazard, not which call came
    # first, so the same pair always produces the same reason.
    for write in left.writes:
        for read in right.reads:
            if path_globs_overlap(write, read):
                return "write-read"
        for other_write in right.writes:
            if path_globs_overlap(write, other_write):
                return "write-write"

    for write in right.writes:
        for read in left.reads:
            if path_globs_overlap(write, read):
                return "write-read"
        for other_write in left.writes:  # pragma: no cover - covered above
            if path_globs_overlap(write, other_write):
                return "write-write"

    return None


def calls_conflict(left: ToolAccess, right: ToolAccess) -> bool:
    return conflict_reason(left, right) is not None


def merge_access(accesses: list[ToolAccess]) -> ToolAccess:
    """Union of several calls' effects (used for nested/sub-agent reporting)."""
    reads: set[Path] = set()
    writes: set[Path] = set()
    exclusive: set[str] = set()
    opaque = False
    for access in accesses:
        reads |= set(access.reads)
        writes |= set(access.writes)
        exclusive |= set(access.exclusive)
        opaque = opaque or access.opaque
    return ToolAccess(
        reads=frozenset(reads),
        writes=frozenset(writes),
        exclusive=frozenset(exclusive),
        opaque=opaque,
    )


__all__ = [
    "ToolAccess",
    "calls_conflict",
    "conflict_reason",
    "merge_access",
    "paths_overlap",
]
