"""Terminal output helpers.

Deliberately dependency-free: ANSI styling is applied only when stdout is a TTY
and ``NO_COLOR`` is unset, so piped output stays parseable and snapshot-friendly.
"""

from __future__ import annotations

import json
import os
import sys

_RESET = "\033[0m"
_COLORS = {
    "dim": "\033[2m",
    "bold": "\033[1m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "cyan": "\033[36m",
}


def supports_color(stream: object | None = None) -> bool:
    target = stream or sys.stdout
    return bool(getattr(target, "isatty", lambda: False)()) and not os.environ.get("NO_COLOR")


def stream_can_encode(text: str, stream: object | None = None) -> bool:
    """Whether ``stream`` (stdout by default) can encode ``text`` without error."""
    target = stream or sys.stdout
    encoding = getattr(target, "encoding", None) or "utf-8"
    try:
        text.encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def glyph(utf8_text: str, fallback: str, *, stream: object | None = None) -> str:
    """Return ``utf8_text`` when the stream can render it, ``fallback`` otherwise."""
    return utf8_text if stream_can_encode(utf8_text, stream) else fallback


def ensure_safe_output() -> None:
    """Degrade unencodable characters instead of crashing on narrow consoles.

    Windows processes whose stdout is a pipe or a file (CI runners, redirects)
    fall back to the ANSI code page — cp1252 on GitHub runners — where glyphs
    such as ``✓`` do not exist.  ``errors="replace"`` turns that crash into a
    visible ``?``; known markers additionally use :func:`glyph` fallbacks.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):  # pragma: no cover - detached stream
                pass


def style(text: str, color: str) -> str:
    if not supports_color():
        return text
    return f"{_COLORS.get(color, '')}{text}{_RESET}"


def print_status(text: str) -> None:
    print(style(text, "dim"), file=sys.stderr, flush=True)


def print_error(text: str) -> None:
    print(style(text, "red"), file=sys.stderr, flush=True)


def print_token(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def print_json(payload: object) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def format_kv(rows: list[tuple[str, object]], *, indent: int = 2) -> str:
    """Render aligned key/value pairs for summary blocks."""
    width = max((len(key) for key, _ in rows), default=0)
    pad = " " * indent
    return "\n".join(f"{pad}{key.ljust(width)}  {value}" for key, value in rows)


def format_table(headers: list[str], rows: list[list[str]], *, max_width: int = 60) -> str:
    """Render a simple aligned table without external dependencies."""
    if not rows:
        return ""
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], min(len(cell), max_width))

    def render(cells: list[str]) -> str:
        padded = [
            cell[: max_width].ljust(widths[index]) for index, cell in enumerate(cells)
        ]
        return "  ".join(padded).rstrip()

    lines = [render(headers), "  ".join("-" * width for width in widths)]
    lines.extend(render(row) for row in rows)
    return "\n".join(lines)


__all__ = [
    "ensure_safe_output",
    "format_kv",
    "format_table",
    "glyph",
    "print_error",
    "print_json",
    "print_status",
    "print_token",
    "stream_can_encode",
    "style",
    "supports_color",
]
