"""Builtin tools: validation, path confinement, truncation and error results."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from vela.tools import ToolContext
from vela.tools.access import ToolAccess, conflict_reason
from vela.tools.builtin import (
    EditFileTool,
    GlobFilesTool,
    GrepFilesTool,
    ListDirTool,
    NoteSaveTool,
    ReadFileTool,
    ShellTool,
    WriteFileTool,
    build_tool_registry,
)
from vela.tools.registry import ToolRegistry


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(workspace=tmp_path)


async def test_write_then_read_roundtrip(ctx: ToolContext, tmp_path: Path) -> None:
    write = WriteFileTool()
    result = await write.invoke({"path": "sub/note.txt", "content": "line one\nline two\n"}, ctx)
    assert not result.is_error
    assert (tmp_path / "sub" / "note.txt").read_text(encoding="utf-8") == "line one\nline two\n"

    read = ReadFileTool()
    result = await read.invoke({"path": "sub/note.txt"}, ctx)
    assert "line one" in result.content
    assert "1\t" in result.content or "     1\t" in result.content


async def test_read_missing_file_is_a_tool_error(ctx: ToolContext) -> None:
    result = await ReadFileTool().invoke({"path": "nope.txt"}, ctx)
    assert result.is_error
    assert result.error_type == "not_found"


async def test_read_line_window(ctx: ToolContext, tmp_path: Path) -> None:
    target = tmp_path / "many.txt"
    target.write_text("\n".join(f"line {index}" for index in range(1, 101)), encoding="utf-8")
    result = await ReadFileTool().invoke({"path": "many.txt", "start_line": 10, "max_lines": 3}, ctx)
    assert "line 10" in result.content
    assert "line 12" in result.content
    assert "line 13" not in result.content
    assert "start_line=13" in result.content


async def test_edit_requires_unique_match(ctx: ToolContext, tmp_path: Path) -> None:
    (tmp_path / "dup.txt").write_text("same\nsame\n", encoding="utf-8")
    tool = EditFileTool()
    ambiguous = await tool.invoke(
        {"path": "dup.txt", "old_string": "same", "new_string": "other"}, ctx
    )
    assert ambiguous.is_error
    assert "appears 2 times" in ambiguous.content

    replaced = await tool.invoke(
        {"path": "dup.txt", "old_string": "same", "new_string": "other", "replace_all": True}, ctx
    )
    assert not replaced.is_error
    assert (tmp_path / "dup.txt").read_text(encoding="utf-8") == "other\nother\n"


async def test_edit_missing_anchor_is_an_error(ctx: ToolContext, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    result = await EditFileTool().invoke(
        {"path": "a.txt", "old_string": "absent", "new_string": "x"}, ctx
    )
    assert result.is_error
    assert result.error_type == "invalid_argument"


async def test_list_dir_skips_heavy_directories(ctx: ToolContext, tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print(1)", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x", encoding="utf-8")
    result = await ListDirTool().invoke({"path": "."}, ctx)
    assert "src/" in result.content
    assert ".git" not in result.content


async def test_glob_and_grep(ctx: ToolContext, tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
    (tmp_path / "pkg" / "c.txt").write_text("beta in text\n", encoding="utf-8")

    globbed = await GlobFilesTool().invoke({"pattern": "**/*.py"}, ctx)
    assert "a.py" in globbed.content
    assert "c.txt" not in globbed.content

    matched = await GrepFilesTool().invoke({"pattern": r"def beta"}, ctx)
    assert "b.py:1" in matched.content

    narrowed = await GrepFilesTool().invoke({"pattern": "beta", "file_glob": "*.txt"}, ctx)
    assert "c.txt:1" in narrowed.content
    assert "b.py" not in narrowed.content


async def test_grep_rejects_invalid_regex(ctx: ToolContext) -> None:
    result = await GrepFilesTool().invoke({"pattern": "([unclosed"}, ctx)
    assert result.is_error
    assert result.error_type == "invalid_argument"


async def test_shell_runs_in_workspace(ctx: ToolContext, tmp_path: Path) -> None:
    result = await ShellTool().invoke({"command": "echo vela-shell"}, ctx)
    assert not result.is_error
    assert "vela-shell" in result.content


async def test_shell_reports_nonzero_exit(ctx: ToolContext) -> None:
    result = await ShellTool().invoke(
        {"command": f'"{sys.executable}" -c "import sys; sys.exit(3)"'}, ctx
    )
    assert result.is_error
    assert result.error_type == "nonzero_exit"
    assert "[exit 3]" in result.content


async def test_shell_timeout_kills_the_process(ctx: ToolContext) -> None:
    result = await ShellTool().invoke(
        {"command": f'"{sys.executable}" -c "import time; time.sleep(10)"', "timeout_s": 1},
        ctx,
    )
    assert result.is_error
    assert result.error_type == "timeout"


async def test_note_tool_uses_the_sink(ctx: ToolContext) -> None:
    saved: list[tuple[str, str]] = []
    tool = NoteSaveTool(lambda content, category: saved.append((content, category)))
    result = await tool.invoke({"content": "API rate limit is 60 rpm", "category": "constraint"}, ctx)
    assert not result.is_error
    assert saved == [("API rate limit is 60 rpm", "constraint")]


def test_registry_schemas_and_subset() -> None:
    registry = build_tool_registry()
    names = registry.names()
    assert {"read_file", "write_file", "shell"} <= set(names)
    schemas = registry.schemas()
    assert all({"name", "description", "input_schema"} <= set(schema) for schema in schemas)

    subset = registry.subset(["read_file"])
    assert subset.names() == ["read_file"]


def test_registry_rejects_duplicate_registration() -> None:
    registry = ToolRegistry([ReadFileTool()])
    with pytest.raises(ValueError, match="already registered"):
        registry.register(ReadFileTool())


def test_registry_unknown_tool_is_treated_as_opaque(ctx: ToolContext) -> None:
    access = ToolRegistry().access_for("ghost", {}, ctx)
    assert access.opaque is True


def test_access_declarations(ctx: ToolContext, tmp_path: Path) -> None:
    assert ReadFileTool().access({"path": "a.txt"}, ctx).reads
    assert WriteFileTool().access({"path": "a.txt", "content": ""}, ctx).writes
    shell = ShellTool().access({"command": "rm -rf /"}, ctx)
    assert shell.opaque is True


def test_conflict_detection_matrix(tmp_path: Path) -> None:
    file_a = tmp_path / "a.txt"
    file_b = tmp_path / "b.txt"
    read_a = ToolAccess.read(file_a)
    write_a = ToolAccess.write(file_a)
    read_b = ToolAccess.read(file_b)
    write_b = ToolAccess.write(file_b)

    assert conflict_reason(read_a, read_b) is None
    assert conflict_reason(read_a, write_a) == "write-read"
    assert conflict_reason(write_a, write_a) == "write-write"
    assert conflict_reason(write_a, read_b) is None
    assert conflict_reason(write_a, write_b) is None
    assert conflict_reason(ToolAccess.serialize("shell"), read_a) == "opaque-effect"


def test_directory_write_conflicts_with_child_read(tmp_path: Path) -> None:
    directory = ToolAccess.write(tmp_path)
    child = ToolAccess.read(tmp_path / "nested" / "file.txt")
    assert conflict_reason(directory, child) == "write-read"
