"""Session manager.

The manager keeps **no authoritative in-memory state**.  Creating, loading and
resuming all go through the store (transcripts/metadata) and the index (queries).
That is what makes a session survive a process restart: the next process reads
``meta.json``, replays ``thread.jsonl`` and continues — no daemon required.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vela.config.models import SessionConfig
from vela.errors import SessionNotFoundError
from vela.session.index import SessionIndex
from vela.session.model import Session, SessionMode, SessionStatus
from vela.session.store import SessionStore
from vela.util.ids import new_session_id
from vela.util.time import now_iso

logger = logging.getLogger(__name__)


class SessionManager:
    """Filesystem is authoritative; the index only accelerates listing."""
    def __init__(
        self,
        store: SessionStore,
        index: SessionIndex,
        *,
        config: SessionConfig | None = None,
    ) -> None:
        self._store = store
        self._index = index
        self._config = config or SessionConfig()

    @property
    def store(self) -> SessionStore:
        return self._store

    @property
    def index(self) -> SessionIndex:
        return self._index

    # -- creation ----------------------------------------------------------

    def create(
        self,
        *,
        mode: str = SessionMode.CHAT,
        title: str = "",
        cwd: Path | None = None,
    ) -> Session:
        """Create a session directory, meta record and index entry."""
        timestamp = now_iso()
        session = Session(
            id=new_session_id(),
            created_at=timestamp,
            updated_at=timestamp,
            mode=str(mode),
            status=str(SessionStatus.ACTIVE),
            title=title[: self._config.title_max_chars],
            cwd=str(cwd or Path.cwd()),
        )
        self._store.write_meta(session)
        self._index.upsert_session(session)
        return session

    # -- reads -------------------------------------------------------------

    def get(self, session_id: str) -> Session:
        """Load a session by id, repairing the index from disk when needed."""
        session = self._index.get_session(session_id)
        on_disk = self._store.exists(session_id)

        if on_disk:
            if session is None:
                session = self._store.read_meta(session_id)
                self._index.upsert_session(session)
            return session

        if session is not None:
            # Stale index entry: the transcript directory is gone.
            self._index.delete_session(session_id)
        raise SessionNotFoundError(f"session not found: {session_id}")

    def try_get(self, session_id: str) -> Session | None:
        try:
            return self.get(session_id)
        except SessionNotFoundError:
            return None

    def resume(self, session_id: str) -> tuple[Session, list[dict[str, object]]]:
        """Return the session and its replayable history.

        A closed session is reopened explicitly: resuming is a deliberate act,
        not an accident, and the caller needs to know it succeeded.
        """
        session = self.get(session_id)
        if session.status == SessionStatus.CLOSED:
            session.status = SessionStatus.WAITING
        session.updated_at = now_iso()
        self._store.write_meta(session)
        self._index.upsert_session(session)
        return session, self._store.read_messages(session_id)

    def history(self, session_id: str) -> list[dict[str, Any]]:
        self.get(session_id)  # existence check with index repair
        return self._store.read_messages(session_id)

    def list_sessions(
        self,
        *,
        limit: int = 20,
        query: str | None = None,
        status: str | None = None,
    ) -> list[Session]:
        """List sessions from the index, rebuilding it once if empty."""
        sessions = self._index.list_sessions(limit=limit, query=query, status=status)
        if sessions:
            return sessions
        # Empty index but populated disk: rebuild once, then retry.
        if self._store.session_ids():
            self.rebuild_index()
            return self._index.list_sessions(limit=limit, query=query, status=status)
        return []

    def runs(self, session_id: str, *, limit: int = 20) -> list[dict[str, object]]:
        return self._index.list_runs(session_id, limit=limit)

    # -- writes ------------------------------------------------------------

    def append_user_message(self, session_id: str, content: str) -> Session:
        """Append a user message and update title and counters."""
        session = self.get(session_id)
        if session.is_closed():
            raise SessionNotFoundError(f"session {session_id} is closed")
        self._store.append_message(session_id, "user", content)
        session.message_count = self._store.count_messages(session_id)
        session.updated_at = now_iso()
        if not session.title:
            session.title = content.strip().replace("\n", " ")[: self._config.title_max_chars]
        self._persist(session)
        return session

    def append_messages(
        self, session_id: str, messages: list[dict[str, object]], *, run_id: str | None = None
    ) -> Session:
        """Append a batch of messages and refresh the counters."""
        session = self.get(session_id)
        self._store.append_messages(session_id, messages, run_id=run_id)
        session.message_count = self._store.count_messages(session_id)
        session.updated_at = now_iso()
        if run_id and run_id not in session.run_ids:
            session.run_ids.append(run_id)
            session.last_run_id = run_id
        self._persist(session)
        return session

    def finish_run(
        self,
        session_id: str,
        *,
        run_id: str,
        status: str,
        steps: int,
        result: str,
        reason: str | None,
        started_at: str,
        finished_at: str | None = None,
    ) -> Session:
        """Record the run outcome and close one-shot sessions."""
        session = self.get(session_id)
        session.updated_at = now_iso()
        session.last_run_id = run_id
        if run_id not in session.run_ids:
            session.run_ids.append(run_id)
        session.message_count = self._store.count_messages(session_id)
        if session.mode == SessionMode.ONE_SHOT:
            session.status = SessionStatus.CLOSED
        else:
            session.status = SessionStatus.WAITING
        self._persist(session)
        self._index.record_run(
            run_id=run_id,
            session_id=session_id,
            status=status,
            steps=steps,
            started_at=started_at,
            finished_at=finished_at or now_iso(),
            reason=reason,
            result=result,
        )
        return session

    def close(self, session_id: str) -> Session:
        """Mark a session closed; resuming it reopens it explicitly."""
        session = self.get(session_id)
        session.status = SessionStatus.CLOSED
        session.updated_at = now_iso()
        self._persist(session)
        return session

    def touch(self, session_id: str) -> Session:
        """Update the modification time without changing content."""
        session = self.get(session_id)
        session.updated_at = now_iso()
        self._persist(session)
        return session

    # -- notes -------------------------------------------------------------

    def notes(self, session_id: str) -> str:
        return self._store.read_notes(session_id)

    def note_sink(self, session_id: str) -> Callable[[str, str], None]:
        """Callable handed to ``NoteSaveTool``."""

        def _save(content: str, category: str) -> None:
            self._store.append_note(session_id, content, category)

        return _save

    # -- maintenance -------------------------------------------------------

    def rebuild_index(self) -> tuple[int, int]:
        return self._index.rebuild(self._store)

    def _persist(self, session: Session) -> None:
        self._store.write_meta(session)
        self._index.upsert_session(session)


__all__ = ["SessionManager"]
