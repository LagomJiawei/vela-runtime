"""Secret redaction for logs, audit records and traces.

Audit output is the one place where tool arguments are written to disk
verbatim, which makes it the most likely place to leak a credential.  Redaction
runs before serialisation, on strings only, and is deliberately conservative:
false positives (a masked id) are cheap, false negatives are not.
"""

from __future__ import annotations

import re
from typing import Any

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(sk-[A-Za-z0-9_\-]{8,})"), "sk-***REDACTED***"),
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{8,})"), "gh*_***REDACTED***"),
    (re.compile(r"\b(AKIA[0-9A-Z]{12,})"), "AKIA***REDACTED***"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1***REDACTED***"),
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\b(\s*[=:]\s*)['\"]?([^\s'\"]{6,})"),
     r"\1\2***REDACTED***"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
     "***REDACTED PRIVATE KEY***"),
)

_REDACTED_KEY = "***REDACTED***"
_SENSITIVE_KEYS = frozenset(
    {"api_key", "apikey", "authorization", "token", "secret", "password", "access_token"}
)


def redact_text(text: str) -> str:
    """Mask credential-shaped substrings in a single string."""
    result = text
    for pattern, replacement in _PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def redact(value: Any, *, depth: int = 0) -> Any:
    """Recursively redact strings and sensitive mapping keys.

    Depth is bounded so a pathological structure cannot blow the stack.
    """
    if depth > 8:
        return "***TRUNCATED***"
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text.lower() in _SENSITIVE_KEYS:
                cleaned[key_text] = _REDACTED_KEY
            else:
                cleaned[key_text] = redact(item, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return type(value)(redact(item, depth=depth + 1) for item in value)
    return value
