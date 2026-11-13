"""Calibrated heuristic counter — the offline fallback.

Constants were measured against ``cl100k_base`` on a mixed Chinese/English
corpus (see ``scripts/bench_tokenizer_accuracy.py`` and ``BENCHMARKS.md``):

* one CJK ideograph ≈ 1.05 token
* one CJK punctuation mark ≈ 0.6 token
* one ASCII character ≈ 1/4.6 token
* one space ≈ 0.2 token

A flat ``len(text) // 4`` estimate under-counts Chinese input by roughly 4x.
This fallback is still an approximation, but a calibrated one whose error is
reported rather than assumed.
"""

from __future__ import annotations

import unicodedata

from vela.tokens.base import BaseTokenCounter


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x4E00 <= code <= 0x9FFF  # CJK unified ideographs
        or 0x3400 <= code <= 0x4DBF  # extension A
        or 0xF900 <= code <= 0xFAFF  # compatibility ideographs
        or 0x3040 <= code <= 0x30FF  # hiragana + katakana
        or 0xAC00 <= code <= 0xD7AF  # hangul syllables
        or 0x20000 <= code <= 0x2FA1F  # extensions B-F
    )


def _is_cjk_punctuation(char: str) -> bool:
    code = ord(char)
    return 0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFF65


class CalibratedCounter(BaseTokenCounter):
    """Character-class estimator with no network or model dependency."""

    name = "calibrated-heuristic"

    def __init__(
        self,
        *,
        cjk_tokens_per_char: float = 1.05,
        ascii_chars_per_token: float = 4.6,
        cjk_punctuation_tokens: float = 0.6,
        whitespace_tokens: float = 0.2,
        other_non_ascii_tokens: float = 0.6,
    ) -> None:
        self._cjk_per_char = cjk_tokens_per_char
        self._ascii_per_token = ascii_chars_per_token
        self._cjk_punct = cjk_punctuation_tokens
        self._whitespace = whitespace_tokens
        self._other = other_non_ascii_tokens

    def count_text(self, text: str) -> int:
        """Estimate tokens from character classes; no network, no cache."""
        if not text:
            return 0
        total = 0.0
        ascii_run = 0

        def flush_ascii() -> None:
            nonlocal total, ascii_run
            if ascii_run:
                total += ascii_run / self._ascii_per_token
                ascii_run = 0

        for char in text:
            if char.isascii():
                if char.isspace():
                    flush_ascii()
                    total += self._whitespace
                else:
                    ascii_run += 1
                continue

            flush_ascii()
            if _is_cjk(char):
                total += self._cjk_per_char
            elif _is_cjk_punctuation(char):
                total += self._cjk_punct
            elif unicodedata.category(char).startswith("P"):
                total += self._cjk_punct
            else:
                total += self._other

        flush_ascii()
        return max(1, round(total))


__all__ = ["CalibratedCounter", "_is_cjk", "_is_cjk_punctuation"]
