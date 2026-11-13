"""Scheduler: batching by declared access, conflict reporting, call ordering."""

from __future__ import annotations

from pathlib import Path

import pytest

from vela.agent.scheduler import plan_schedule
from vela.llm.types import ToolCall
from vela.tools.access import ToolAccess


def call(call_id: str, name: str = "read_file") -> ToolCall:
    return ToolCall(id=call_id, name=name, input={})


def test_independent_calls_share_one_batch(tmp_path: Path) -> None:
    calls = [call("a"), call("b"), call("c")]
    accesses = [ToolAccess.read(tmp_path / name) for name in ("a.txt", "b.txt", "c.txt")]
    schedule = plan_schedule(calls, accesses)
    assert len(schedule.batches) == 1
    assert schedule.max_batch_size == 3
    assert schedule.parallel is True


def test_write_then_read_of_same_path_is_ordered(tmp_path: Path) -> None:
    target = tmp_path / "shared.txt"
    calls = [call("write", "write_file"), call("read")]
    accesses = [ToolAccess.write(target), ToolAccess.read(target)]
    schedule = plan_schedule(calls, accesses)
    assert len(schedule.batches) == 2
    assert schedule.batches[0][0].call.id == "write"
    assert schedule.conflicts[0]["reason"] == "write-read"
    assert schedule.conflicts[0]["blocked_by"] == "write"


def test_two_writes_conflict(tmp_path: Path) -> None:
    target = tmp_path / "same.txt"
    schedule = plan_schedule(
        [call("w1"), call("w2")], [ToolAccess.write(target), ToolAccess.write(target)]
    )
    assert len(schedule.batches) == 2
    assert schedule.conflicts[0]["reason"] == "write-write"


def test_directory_write_conflicts_with_child_read(tmp_path: Path) -> None:
    schedule = plan_schedule(
        [call("w"), call("r")],
        [ToolAccess.write(tmp_path), ToolAccess.read(tmp_path / "nested" / "f.txt")],
    )
    assert len(schedule.batches) == 2


def test_opaque_calls_serialise(tmp_path: Path) -> None:
    schedule = plan_schedule(
        [call("s1", "shell"), call("r"), call("s2", "shell")],
        [ToolAccess.serialize("shell"), ToolAccess.read(tmp_path / "a"), ToolAccess.serialize("shell")],
    )
    assert [len(batch) for batch in schedule.batches] == [1, 1, 1]
    assert schedule.parallel is False


def test_parallel_off_forces_single_batches(tmp_path: Path) -> None:
    calls = [call("a"), call("b")]
    accesses = [ToolAccess.read(tmp_path / "a"), ToolAccess.read(tmp_path / "b")]
    schedule = plan_schedule(calls, accesses, parallel=False)
    assert [len(batch) for batch in schedule.batches] == [1, 1]


def test_greedy_earliest_fit_reuses_later_batches(tmp_path: Path) -> None:
    target = tmp_path / "x"
    # a: write x, b: read y (independent of a), c: read x (conflicts with a only)
    calls = [call("a"), call("b"), call("c")]
    accesses = [
        ToolAccess.write(target),
        ToolAccess.read(tmp_path / "y"),
        ToolAccess.read(target),
    ]
    schedule = plan_schedule(calls, accesses)
    assert [[p.call.id for p in batch] for batch in schedule.batches] == [["a", "b"], ["c"]]


def test_ordered_preserves_call_order(tmp_path: Path) -> None:
    calls = [call("a"), call("b")]
    accesses = [ToolAccess.write(tmp_path / "x"), ToolAccess.read(tmp_path / "x")]
    schedule = plan_schedule(calls, accesses)
    assert [p.call.id for p in schedule.ordered()] == ["a", "b"]


def test_length_mismatch_rejected() -> None:
    with pytest.raises(ValueError):
        plan_schedule([call("a")], [])
