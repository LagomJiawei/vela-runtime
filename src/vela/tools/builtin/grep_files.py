"""``grep_files`` — search file contents with a regular expression."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from vela.tools.access import ToolAccess
from vela.tools.base import BaseTool, ToolContext, ToolResult
from vela.tools.builtin._fs import SKIP_DIRS, is_probably_binary

_MAX_FILES_SCANNED = 2000
_MAX_FILE_BYTES = 256 * 1024


class GrepParams(BaseModel):
    """Arguments for ``grep_files``."""
    model_config = ConfigDict(extra="ignore")
    pattern: str
    path: str = "."
    file_glob: str | None = None
    case_sensitive: bool = True
    max_matches: int = Field(default=100, ge=1, le=1000)


class GrepFilesTool(BaseTool):
    """Regex search across files, with binary and size skips."""
    name: ClassVar[str] = "grep_files"
    description: ClassVar[str] = (
        "Search file contents with a regular expression and return 'path:line: text' matches. "
        "Optional file_glob narrows the scanned files (e.g. '*.py')."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Python regular expression."},
            "path": {"type": "string", "description": "Directory or file to search."},
            "file_glob": {"type": "string", "description": "Only scan files matching this glob."},
            "case_sensitive": {"type": "boolean", "description": "Default true."},
            "max_matches": {"type": "integer", "description": "Match cap."},
        },
        "required": ["pattern"],
    }
    params_model = GrepParams
    capabilities = frozenset({"fs.read"})

    def access(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolAccess:
        return ToolAccess.read(ctx.resolve(str(params.get("path", "."))))

    async def invoke(self, params: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Scan candidates and return matching lines with locations."""
        flags = 0 if params.get("case_sensitive", True) else re.IGNORECASE
        try:
            regex = re.compile(str(params["pattern"]), flags)
        except re.error as exc:
            return ToolResult.error(f"invalid regex: {exc}", "invalid_argument")

        root = ctx.resolve(str(params.get("path", ".")))
        if not root.exists():
            return ToolResult.error(f"path not found: {params.get('path')}", "not_found")

        candidates = self._candidates(root, params.get("file_glob"))
        limit = int(params.get("max_matches", 100))
        matches: list[str] = []
        scanned = 0

        for path in candidates:
            if scanned >= _MAX_FILES_SCANNED:
                break
            scanned += 1
            if is_probably_binary(path):
                continue
            try:
                if path.stat().st_size > _MAX_FILE_BYTES:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            display = path.relative_to(root).as_posix() if root.is_dir() else path.name
            for number, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    snippet = line.strip()
                    if len(snippet) > 240:
                        snippet = snippet[:240] + "…"
                    matches.append(f"{display}:{number}: {snippet}")
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break

        if not matches:
            return ToolResult.ok(
                f"no matches for {params['pattern']!r} ({scanned} file(s) scanned)"
            )
        return ToolResult.ok(
            f"{len(matches)} match(es) in {scanned} file(s)\n" + "\n".join(matches),
            matches=len(matches),
        )

    @staticmethod
    def _candidates(root: Path, file_glob: str | None) -> list[Path]:
        """Yield files to scan, bounded by the workspace and ignore rules."""
        if root.is_file():
            return [root]
        pattern = f"**/{file_glob}" if file_glob else "**/*"
        results: list[Path] = []
        for item in root.glob(pattern):
            if not item.is_file():
                continue
            if any(part in SKIP_DIRS for part in item.parts):
                continue
            results.append(item)
        return sorted(results)


__all__ = ["GrepFilesTool"]
