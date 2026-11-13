"""Shared helpers for filesystem tools."""

from __future__ import annotations

from pathlib import Path

MAX_FILE_BYTES = 512 * 1024
SKIP_DIRS = frozenset(
    {".git", ".hg", ".svn", "__pycache__", ".venv", "node_modules", ".mypy_cache", ".pytest_cache"}
)


def decode_text(raw: bytes) -> tuple[str, bool]:
    """Decode bytes, returning ``(text, was_truncated_at_binary)``.

    A NUL byte in the first 8 KiB is treated as a binary marker; the caller
    turns that into a tool error rather than feeding mojibake to the model.
    """
    if b"\x00" in raw[:8192]:
        return "", True
    return raw.decode("utf-8", errors="replace"), False


def read_text_capped(path: Path, limit: int = MAX_FILE_BYTES) -> tuple[str, bool]:
    """Read a text file with a byte cap and binary detection."""
    raw = path.read_bytes()
    truncated = len(raw) > limit
    text, binary = decode_text(raw[:limit])
    if binary:
        raise ValueError(f"{path} looks like a binary file")
    return text, truncated


def is_probably_binary(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"\x00" in handle.read(2048)
    except OSError:
        return True


def format_size(size: int) -> str:
    """Render a byte count for tool output."""
    if size < 1024:
        return f"{size}B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f}K"
    return f"{size / (1024 * 1024):.1f}M"


__all__ = [
    "MAX_FILE_BYTES",
    "SKIP_DIRS",
    "decode_text",
    "format_size",
    "is_probably_binary",
    "read_text_capped",
]
