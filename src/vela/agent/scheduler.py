"""Dependency-aware scheduling of tool calls.

A single assistant turn can contain several tool calls.  Running them one by one
sums their latencies; running all of them at once corrupts state as soon as two
calls touch the same file.  This module computes the schedule the loop uses:

1. each call exposes a :class:`~vela.tools.access.ToolAccess` (read/write sets,
   exclusive resources, opacity);
2. a call is placed in the earliest batch in which it conflicts with no member;
3. batches run sequentially, calls inside a batch run concurrently.

Greedy earliest-fit preserves program order between conflicting calls (a write
never jumps ahead of an earlier read of the same path) while allowing
independent calls to overlap.  When a conflict pushes a call to a later batch,
the reason is recorded and emitted as ``tools.planned``, so a serialised run can
always be explained.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vela.llm.types import ToolCall
from vela.tools.access import ToolAccess, conflict_reason


@dataclass(slots=True)
class PlannedCall:
    """A call plus the access declaration that decides its batch."""
    index: int
    call: ToolCall
    access: ToolAccess
    batch: int = 0


@dataclass(slots=True)
class Schedule:
    """Ordered batches plus the reasons calls could not share one."""
    batches: list[list[PlannedCall]] = field(default_factory=list)
    conflicts: list[dict[str, str]] = field(default_factory=list)

    @property
    def parallel(self) -> bool:
        return any(len(batch) > 1 for batch in self.batches)

    @property
    def max_batch_size(self) -> int:
        return max((len(batch) for batch in self.batches), default=0)

    def ordered(self) -> list[PlannedCall]:
        return sorted(
            (planned for batch in self.batches for planned in batch),
            key=lambda planned: planned.index,
        )


def plan_schedule(
    calls: list[ToolCall],
    accesses: list[ToolAccess],
    *,
    parallel: bool = True,
) -> Schedule:
    """Group ``calls`` into batches that may run concurrently."""
    if len(calls) != len(accesses):
        raise ValueError("calls and accesses must have the same length")

    schedule = Schedule()
    if not parallel:
        for index, (call, access) in enumerate(zip(calls, accesses, strict=True)):
            schedule.batches.append([PlannedCall(index=index, call=call, access=access)])
        return schedule

    for index, (call, access) in enumerate(zip(calls, accesses, strict=True)):
        placed = False
        for batch_index, batch in enumerate(schedule.batches):
            reason: str | None = None
            for existing in batch:
                reason = conflict_reason(access, existing.access)
                if reason is not None:
                    break
            if reason is None:
                batch.append(PlannedCall(index=index, call=call, access=access,
                                         batch=batch_index))
                placed = True
                break

        if placed:
            continue

        if schedule.batches:
            # Record why this call could not join the first batch.
            first_batch = schedule.batches[0]
            for existing in first_batch:
                reason = conflict_reason(access, existing.access)
                if reason is not None:
                    schedule.conflicts.append(
                        {
                            "call": call.id,
                            "tool": call.name,
                            "blocked_by": existing.call.id,
                            "blocking_tool": existing.call.name,
                            "reason": reason,
                        }
                    )
                    break

        schedule.batches.append(
            [PlannedCall(index=index, call=call, access=access, batch=len(schedule.batches))]
        )

    return schedule


__all__ = ["PlannedCall", "Schedule", "plan_schedule"]
