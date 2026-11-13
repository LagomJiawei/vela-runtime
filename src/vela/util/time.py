"""Time helpers.

All timestamps that leave the process are timezone-aware UTC ISO-8601 strings,
so transcripts produced on machines in different zones remain sortable.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime


def now_iso() -> str:
    """Current UTC time as an ISO-8601 string with microseconds."""
    return datetime.now(UTC).isoformat()


def timestamp_slug() -> str:
    """Compact UTC timestamp suitable for filenames (``20260101T101500Z``)."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def monotonic_ms() -> float:
    """Monotonic milliseconds — the only clock used for latency measurement."""
    return time.monotonic() * 1000.0


def parse_iso(value: str) -> datetime:
    """Parse an ISO-8601 string, tolerating a trailing ``Z``."""
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
