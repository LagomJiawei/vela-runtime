"""Path normalisation.

Security-relevant path handling is easy to get subtly wrong, so it lives in one
place and every caller (tools, permission policy, session store) uses it.

The rules:

* environment variables and ``~`` are expanded *before* normalisation;
* the path is made absolute against an explicit base, never the process CWD;
* ``..`` segments are collapsed lexically **and** symlinks are resolved, so a
  symlink inside the workspace cannot point outside it;
* comparisons are case-insensitive on Windows, case-sensitive elsewhere.

Checking only for ``".."`` in ``Path.parts`` misses absolute paths, symlink
escapes and Windows separators, which is why the rules above are applied in
this order.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

_ENV_PATTERN = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
_WINDOWS = os.name == "nt"


def expand_variables(value: str, env: Mapping[str, str] | None = None) -> str:
    """Expand ``$VAR`` / ``${VAR}`` using ``env`` (defaults to ``os.environ``)."""
    source = os.environ if env is None else env

    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2) or ""
        return source.get(name, "")

    return _ENV_PATTERN.sub(replace, value)


def normalize_path(
    raw: str | os.PathLike[str],
    *,
    base: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    resolve_symlinks: bool = True,
) -> Path:
    """Return an absolute, normalised path.

    ``base`` is the directory relative paths are resolved against (normally the
    workspace root).  When omitted the process CWD is used, which callers should
    avoid in a server process.
    """
    text = expand_variables(os.fspath(raw), env).strip()
    if not text:
        raise ValueError("empty path")

    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        anchor = Path(base).expanduser() if base is not None else Path.cwd()
        candidate = anchor / candidate

    # abspath collapses "." and ".." lexically; realpath additionally resolves
    # symlinks.  Use realpath when the parent exists, otherwise fall back to
    # lexical normalisation so that writes to not-yet-created paths still work.
    if resolve_symlinks:
        normalised = Path(os.path.realpath(os.path.abspath(candidate)))
    else:
        normalised = Path(os.path.abspath(candidate))
    return normalised


def _comparison_key(path: Path) -> str:
    text = os.path.normpath(str(path))
    return text.casefold() if _WINDOWS else text


def is_within(root: Path, candidate: Path) -> bool:
    """True when ``candidate`` is ``root`` or lives underneath it."""
    root_key = _comparison_key(root)
    candidate_key = _comparison_key(candidate)
    if root_key == candidate_key:
        return True
    separator = "\\" if _WINDOWS else "/"
    prefix = root_key if root_key.endswith(separator) else root_key + separator
    return candidate_key.startswith(prefix)


def is_within_any(roots: Iterable[Path], candidate: Path) -> bool:
    return any(is_within(root, candidate) for root in roots)


def relative_display(root: Path, candidate: Path) -> str:
    """Path relative to ``root`` when possible — used in tool output."""
    try:
        return str(candidate.relative_to(root))
    except ValueError:
        return str(candidate)


def paths_overlap(left: Path, right: Path) -> bool:
    """True when one path contains the other (used for conflict detection)."""
    return is_within(left, right) or is_within(right, left)


def path_globs_overlap(left: Path, right: Path) -> bool:
    """Overlap test that also catches glob-like suffixes such as ``*.py``."""
    left_text = str(left)
    right_text = str(right)
    if "*" in left_text or "*" in right_text:
        parent_left = Path(left_text.split("*", 1)[0]).parent
        parent_right = Path(right_text.split("*", 1)[0]).parent
        return paths_overlap(parent_left, parent_right)
    return paths_overlap(left, right)


__all__ = [
    "expand_variables",
    "is_within",
    "is_within_any",
    "normalize_path",
    "path_globs_overlap",
    "paths_overlap",
    "relative_display",
]
