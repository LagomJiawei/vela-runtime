"""tiktoken-backed counter.

``tiktoken`` downloads its BPE ranks on first use.  In an air-gapped deployment
that download fails, so the failure is translated into
:class:`TokenizerUnavailable` and the registry decides whether to fall back.
"""

from __future__ import annotations

import os
from pathlib import Path

from vela.tokens.base import BaseTokenCounter, TokenizerUnavailable


class TiktokenCounter(BaseTokenCounter):
    """Exact BPE counting for a given encoding."""

    def __init__(self, encoding_name: str, *, model: str | None = None) -> None:
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - declared dependency
            raise TokenizerUnavailable("tiktoken is not installed") from exc

        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception as exc:  # network / unknown encoding / corrupt cache
            raise TokenizerUnavailable(
                f"cannot load tiktoken encoding {encoding_name!r}: {exc}"
            ) from exc

        self._encoding_name = encoding_name
        self.name = f"tiktoken:{encoding_name}"

    @property
    def encoding_name(self) -> str:
        return self._encoding_name

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        # disallowed_special=() keeps literal "<|endoftext|>" in user data countable
        return len(self._encoding.encode(text, disallowed_special=()))


def configure_cache(cache_dir: Path | None) -> None:
    """Point tiktoken at a writable cache directory before first use.

    tiktoken reads ``TIKTOKEN_CACHE_DIR`` at call time, so this must run before
    any counter is constructed.
    """
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache_dir)


__all__ = ["TiktokenCounter", "configure_cache"]
