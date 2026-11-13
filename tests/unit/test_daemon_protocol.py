"""Daemon wire format: framing, state file round-trip, version checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from vela.daemon.protocol import (
    INVALID_REQUEST,
    DaemonError,
    DaemonState,
    clear_state,
    decode,
    encode,
    read_state,
    write_state,
)


def test_encode_decode_roundtrip() -> None:
    payload = {"id": "1", "method": "ping", "params": {"token": "t"}}
    assert decode(encode(payload)) == payload
    assert encode(payload).endswith(b"\n")


def test_decode_rejects_garbage() -> None:
    with pytest.raises(DaemonError) as excinfo:
        decode(b"{oops")
    assert excinfo.value.code == INVALID_REQUEST


def test_state_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "daemon.json"
    state = DaemonState(host="127.0.0.1", port=1234, token="secret", pid=42,
                        started_at="2026-01-01T00:00:00+00:00")
    write_state(path, state)
    restored = read_state(path)
    assert restored.port == 1234
    assert restored.token == "secret"
    clear_state(path)
    assert not path.exists()


def test_state_version_is_checked(tmp_path: Path) -> None:
    path = tmp_path / "daemon.json"
    path.write_text('{"version": 99, "host": "h", "port": 1, "token": "t"}', encoding="utf-8")
    with pytest.raises(DaemonError, match="version"):
        read_state(path)


def test_missing_state_points_at_the_fix(tmp_path: Path) -> None:
    with pytest.raises(DaemonError, match="vela serve"):
        read_state(tmp_path / "missing.json")
