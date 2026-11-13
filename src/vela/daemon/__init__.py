"""Resident service: loopback TCP daemon plus its client."""

from __future__ import annotations

from vela.daemon.client import DaemonClient
from vela.daemon.protocol import (
    DaemonError,
    DaemonRequest,
    DaemonState,
    clear_state,
    read_state,
    write_state,
)
from vela.daemon.server import DaemonServer

__all__ = [
    "DaemonClient",
    "DaemonError",
    "DaemonRequest",
    "DaemonServer",
    "DaemonState",
    "clear_state",
    "read_state",
    "write_state",
]
