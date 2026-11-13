"""Persistent sessions: model, filesystem store, SQLite index, manager."""

from __future__ import annotations

from pathlib import Path

from vela.config.models import Config
from vela.session.index import SessionIndex
from vela.session.manager import SessionManager
from vela.session.model import (
    SCHEMA_VERSION,
    Session,
    SessionMode,
    SessionStatus,
)
from vela.session.store import SessionStore, trim_orphan_tool_calls


def build_session_manager(config: Config) -> SessionManager:
    """Wire a manager for ``config`` (creating directories if needed)."""
    config.ensure_directories()
    store = SessionStore(config.paths.sessions_dir)
    index = SessionIndex(config.paths.index_path)
    return SessionManager(store, index, config=config.session)


def build_manager_at(root: Path, *, index_path: Path | None = None) -> SessionManager:
    """Build a manager rooted at an explicit directory (tests, demos)."""
    store = SessionStore(root)
    return SessionManager(store, SessionIndex(index_path or root / "index.db"))


__all__ = [
    "SCHEMA_VERSION",
    "Session",
    "SessionIndex",
    "SessionManager",
    "SessionMode",
    "SessionStatus",
    "SessionStore",
    "build_manager_at",
    "build_session_manager",
    "trim_orphan_tool_calls",
]
