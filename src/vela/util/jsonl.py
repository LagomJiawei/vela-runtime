"""Append-only JSON Lines helpers.

Transcripts and audit logs are append-only by design: a crash can lose the tail
of the last line, but it can never corrupt earlier records.  Readers therefore
skip unparsable lines instead of failing the whole file.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def append_jsonl(path: Path, record: dict[str, Any], *, fsync: bool = False) -> None:
    """Append one JSON object as a single line, creating parents as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")
        if fsync:
            handle.flush()
            os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank and malformed lines.

    A truncated final line is expected after a hard kill; silently ignoring it
    keeps ``resume`` usable instead of turning one bad byte into a dead session.
    """
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
    return records


def write_json_atomic(path: Path, payload: Any, *, fsync: bool = True) -> None:
    """Write JSON via temp-file + ``os.replace`` so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            handle.write("\n")
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    """Read JSON, raising the original decode error for the caller to surface."""
    return json.loads(path.read_text(encoding="utf-8"))
