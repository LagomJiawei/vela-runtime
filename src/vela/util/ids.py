"""Identifier generation.

Ids are prefixed by kind so that a stray id in a log line is self-describing,
and they embed a UTC timestamp so that lexical order approximates creation
order even before the SQLite index is consulted.
"""

from __future__ import annotations

import secrets

_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


def _suffix(length: int = 10) -> str:
    return "".join(secrets.choice(_ALPHABET) for _ in range(length))


def new_session_id() -> str:
    """Create a session id, e.g. ``sess-20260101t101500z-k3m9x1ab``."""
    from vela.util.time import timestamp_slug

    return f"sess-{timestamp_slug().lower()}-{_suffix(8)}"


def new_run_id() -> str:
    """Create a run id, e.g. ``run-20260101t101500z-4f2c9d``."""
    from vela.util.time import timestamp_slug

    return f"run-{timestamp_slug().lower()}-{_suffix(6)}"


def new_turn_id() -> str:
    """Create a turn id used to correlate one user message with its tool calls."""
    return f"turn-{_suffix(12)}"
