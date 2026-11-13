"""Sessions: durable transcripts, index rebuilds, resume and crash trimming."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vela.errors import SessionNotFoundError
from vela.session import (
    SessionIndex,
    SessionManager,
    SessionMode,
    SessionStatus,
    SessionStore,
    trim_orphan_tool_calls,
)


def manager(root: Path) -> SessionManager:
    return SessionManager(SessionStore(root / "sessions"), SessionIndex(root / "index.db"))


def test_create_writes_meta_and_index(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    session = sessions.create(title="first task")
    assert session.id.startswith("sess-")
    assert (tmp_path / "sessions" / session.id / "meta.json").exists()
    assert sessions.index.get_session(session.id) is not None
    assert sessions.get(session.id).title == "first task"


def test_append_and_read_messages(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    session = sessions.create()
    sessions.append_user_message(session.id, "hello")
    sessions.append_messages(
        session.id, [{"role": "assistant", "content": "hi there"}], run_id="run-1"
    )
    history = sessions.history(session.id)
    assert [message["role"] for message in history] == ["user", "assistant"]
    assert sessions.get(session.id).message_count == 2
    assert sessions.get(session.id).last_run_id == "run-1"


def test_session_survives_process_restart(tmp_path: Path) -> None:
    """A brand-new manager sees the previously created session and its history."""
    first = manager(tmp_path)
    session = first.create(title="long task")
    first.append_user_message(session.id, "step one")
    first.append_messages(session.id, [{"role": "assistant", "content": "did one"}])
    first.close(session.id)

    # ---- new "process": fresh objects, no shared memory ----
    second = manager(tmp_path)
    restored = second.get(session.id)
    assert restored.title == "long task"
    assert restored.status == SessionStatus.CLOSED

    resumed, history = second.resume(session.id)
    assert resumed.status == SessionStatus.WAITING
    assert [message["content"] for message in history] == ["step one", "did one"]

    second.append_user_message(session.id, "step two")
    assert len(second.history(session.id)) == 3


def test_list_is_ordered_by_recency(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    older = sessions.create(title="older")
    newer = sessions.create(title="newer")
    sessions.touch(older.id)
    listed = sessions.list_sessions()
    assert {session.id for session in listed} == {older.id, newer.id}
    assert listed[0].id == older.id


def test_list_query_filters_titles(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    sessions.create(title="refactor scheduler")
    sessions.create(title="write docs")
    found = sessions.list_sessions(query="scheduler")
    assert len(found) == 1
    assert "scheduler" in found[0].title


def test_missing_session_raises(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    with pytest.raises(SessionNotFoundError):
        sessions.get("sess-does-not-exist")
    assert sessions.try_get("sess-does-not-exist") is None


def test_stale_index_entry_is_dropped(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    session = sessions.create()
    # Simulate a deleted transcript directory with a surviving index row.
    import shutil

    shutil.rmtree(tmp_path / "sessions" / session.id)
    with pytest.raises(SessionNotFoundError):
        sessions.get(session.id)
    assert sessions.index.get_session(session.id) is None


def test_index_rebuild_from_disk(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    one = sessions.create(title="one")
    two = sessions.create(title="two")
    sessions.append_user_message(one.id, "x")

    (tmp_path / "index.db").unlink()
    fresh = manager(tmp_path)
    assert fresh.index.count() == (0, 0)  # derived data was lost

    written, _ = fresh.rebuild_index()
    assert written == 2
    assert {session.id for session in fresh.list_sessions()} == {one.id, two.id}


def test_list_auto_rebuilds_a_lost_index(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    session = sessions.create(title="survivor")
    (tmp_path / "index.db").unlink()

    fresh = manager(tmp_path)
    listed = fresh.list_sessions()
    assert [item.id for item in listed] == [session.id]


def test_run_completion_updates_status(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    session = sessions.create(mode=SessionMode.ONE_SHOT)
    sessions.append_user_message(session.id, "do it")
    finished = sessions.finish_run(
        session.id,
        run_id="run-9",
        status="success",
        steps=3,
        result="done",
        reason=None,
        started_at="2026-01-01T00:00:00+00:00",
    )
    assert finished.status == SessionStatus.CLOSED
    runs = sessions.runs(session.id)
    assert runs[0]["run_id"] == "run-9"
    assert runs[0]["steps"] == 3


def test_trim_orphan_tool_calls() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "read_file", "input": {}},
            ],
        },
    ]
    assert trim_orphan_tool_calls(messages) == [{"role": "user", "content": "go"}]


def test_balanced_tool_calls_are_kept() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
        },
    ]
    assert len(trim_orphan_tool_calls(messages)) == 3


def test_notes_sink(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    session = sessions.create()
    sessions.note_sink(session.id)("rate limit is 60 rpm", "constraint")
    assert "rate limit" in sessions.notes(session.id)


def test_closed_session_rejects_new_messages(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    session = sessions.create()
    sessions.close(session.id)
    with pytest.raises(SessionNotFoundError, match="closed"):
        sessions.append_user_message(session.id, "more")


def test_replace_transcript_keeps_backup(tmp_path: Path) -> None:
    sessions = manager(tmp_path)
    session = sessions.create()
    sessions.append_user_message(session.id, "old content")
    store = sessions.store
    store.replace_transcript(
        session.id, [{"role": "user", "content": "summary"}]
    )
    assert [m["content"] for m in store.read_messages(session.id)] == ["summary"]
    backups = list((tmp_path / "sessions" / session.id).glob("thread_*.jsonl.bak"))
    assert len(backups) == 1
