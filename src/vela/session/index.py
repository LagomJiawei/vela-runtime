"""SQLite session index.

Why an index at all when transcripts already live in files?  Listing sessions,
filtering by title and resuming by id are O(n) directory scans otherwise, and
``sessions list`` becomes unusable with a few thousand transcripts.  The index
is derived data: it can always be rebuilt from disk, and
:meth:`SessionIndex.rebuild` does exactly that.

WAL mode plus a busy timeout keeps concurrent CLI processes from corrupting each
other; every write is a short transaction.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from vela.session.model import Session
from vela.session.store import SessionStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,
    mode            TEXT NOT NULL,
    status          TEXT NOT NULL,
    title           TEXT NOT NULL DEFAULT '',
    cwd             TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    message_count   INTEGER NOT NULL DEFAULT 0,
    last_run_id     TEXT,
    run_ids         TEXT NOT NULL DEFAULT '[]',
    schema_version  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_status  ON sessions(status);

CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    status      TEXT NOT NULL,
    steps       INTEGER NOT NULL DEFAULT 0,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    reason      TEXT,
    result      TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id, started_at DESC);
"""


class SessionIndex:
    """SQLite index over session directories; rebuildable from disk."""
    def __init__(self, path: Path) -> None:
        self._path = path.expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open the database, creating the schema and directory if needed."""
        connection = sqlite3.connect(str(self._path), timeout=10.0)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    # -- writes ------------------------------------------------------------

    def upsert_session(self, session: Session) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO sessions (id, mode, status, title, cwd, created_at, updated_at,
                                      message_count, last_run_id, run_ids, schema_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    mode=excluded.mode,
                    status=excluded.status,
                    title=excluded.title,
                    cwd=excluded.cwd,
                    updated_at=excluded.updated_at,
                    message_count=excluded.message_count,
                    last_run_id=excluded.last_run_id,
                    run_ids=excluded.run_ids
                """,
                (
                    session.id,
                    str(session.mode),
                    str(session.status),
                    session.title,
                    session.cwd,
                    session.created_at,
                    session.updated_at,
                    session.message_count,
                    session.last_run_id,
                    json.dumps(session.run_ids),
                    session.schema_version,
                ),
            )

    def record_run(
        self,
        *,
        run_id: str,
        session_id: str,
        status: str,
        steps: int,
        started_at: str,
        finished_at: str | None = None,
        reason: str | None = None,
        result: str | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runs (run_id, session_id, status, steps, started_at, finished_at,
                                  reason, result)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status,
                    steps=excluded.steps,
                    finished_at=excluded.finished_at,
                    reason=excluded.reason,
                    result=excluded.result
                """,
                (
                    run_id,
                    session_id,
                    status,
                    steps,
                    started_at,
                    finished_at,
                    reason,
                    (result or "")[:2000],
                ),
            )

    def delete_session(self, session_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    # -- reads -------------------------------------------------------------

    def get_session(self, session_id: str) -> Session | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return _row_to_session(row) if row is not None else None

    def list_sessions(
        self, *, limit: int = 20, status: str | None = None, query: str | None = None
    ) -> list[Session]:
        """Query sessions, newest first, with optional filters."""
        clauses: list[str] = []
        parameters: list[object] = []
        if status:
            clauses.append("status = ?")
            parameters.append(status)
        if query:
            clauses.append("(title LIKE ? OR id LIKE ?)")
            pattern = f"%{query}%"
            parameters.extend([pattern, pattern])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        parameters.append(limit)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM sessions {where} ORDER BY updated_at DESC LIMIT ?",
                parameters,
            ).fetchall()
        return [_row_to_session(row) for row in rows]

    def list_runs(self, session_id: str, *, limit: int = 20) -> list[dict[str, object]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM runs WHERE session_id = ? ORDER BY started_at DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def count(self) -> tuple[int, int]:
        with self._connect() as connection:
            sessions = connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            runs = connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        return int(sessions), int(runs)

    # -- recovery ----------------------------------------------------------

    def rebuild(self, store: SessionStore) -> tuple[int, int]:
        """Repopulate the index from ``meta.json`` files.

        Used when the index is missing, deleted or from an incompatible version.
        Run rows are not recoverable from metadata alone and are recreated as
        ``unknown`` placeholders so history keeps its shape.
        """
        sessions = 0
        runs = 0
        for session_id in store.session_ids():
            try:
                session = store.read_meta(session_id)
            except (OSError, ValueError, KeyError):
                continue
            self.upsert_session(session)
            sessions += 1
            for run_id in session.run_ids:
                self.record_run(
                    run_id=run_id,
                    session_id=session.id,
                    status="unknown",
                    steps=0,
                    started_at=session.updated_at,
                )
                runs += 1
        return sessions, runs


def _row_to_session(row: sqlite3.Row) -> Session:
    """Rebuild a Session from one index row."""
    payload = dict(row)
    payload["run_ids"] = json.loads(payload.get("run_ids") or "[]")
    return Session.from_dict(payload)


__all__ = ["SessionIndex"]
