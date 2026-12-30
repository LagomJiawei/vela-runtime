"""CLI render helpers: glyph fallbacks and safe output on narrow encodings."""

from __future__ import annotations

import io
import sys

import pytest

from vela.cli import render


def test_glyph_falls_back_when_stream_cannot_encode_it() -> None:
    narrow = io.TextIOWrapper(io.BytesIO(), encoding="ascii", errors="strict")
    wide = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
    assert render.glyph("✓", "ok", stream=narrow) == "ok"
    assert render.glyph("✓", "ok", stream=wide) == "✓"
    assert render.stream_can_encode("✓", narrow) is False
    assert render.stream_can_encode("✓", wide) is True


def test_ensure_safe_output_degrades_unencodable_glyphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = io.BytesIO()
    narrow = io.TextIOWrapper(raw, encoding="ascii", errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", narrow)
    render.ensure_safe_output()
    print("✓ ok")
    assert "? ok" in raw.getvalue().decode("ascii")
