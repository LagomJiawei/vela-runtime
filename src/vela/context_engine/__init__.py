"""Context budgeting and compaction."""

from __future__ import annotations

from vela.context_engine.budget import (
    largest_messages,
    truncate_tool_results,
    window_report,
)
from vela.context_engine.compactor import CompactionResult, Compactor

__all__ = [
    "CompactionResult",
    "Compactor",
    "largest_messages",
    "truncate_tool_results",
    "window_report",
]
