"""CLI smoke tests — the same entry point a user runs, in a subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(tmp_path: Path, script: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "VELA_HOME": str(tmp_path / "home"),
            "VELA_LLM__PROVIDER": "mock",
            "VELA_LLM__PROVIDERS__MOCK__KIND": "mock",
            "VELA_LLM__DEFAULT_MODEL": "mock-1",
            "VELA_MOCK_SCRIPT": str(script),
            "VELA_PERMISSIONS__MODE": "allow",
            "VELA_TOKENS__BACKEND": "heuristic",
            "NO_COLOR": "1",
        }
    )
    return env


def _run(args: list[str], env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "vela", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    directory = tmp_path / "ws"
    directory.mkdir()
    return directory


def test_version_exits_zero(workspace: Path) -> None:
    result = _run(["--version"], dict(os.environ), workspace)
    assert result.returncode == 0
    assert "vela-runtime" in result.stdout


def test_run_creates_file_and_session(workspace: Path, tmp_path: Path) -> None:
    script = REPO_ROOT / "examples" / "mock_demo.json"
    env = _env(tmp_path, script)

    result = _run(["run", "create hello.txt"], env, workspace)
    assert result.returncode == 0, result.stderr
    assert "success" in result.stdout
    assert (workspace / "hello.txt").read_text(encoding="utf-8") == "hello from vela\n"

    listing = _run(["sessions", "list", "--json"], env, workspace)
    sessions = json.loads(listing.stdout)
    assert len(sessions) == 1
    assert sessions[0]["message_count"] == 4


def test_run_summary_survives_an_ascii_console(workspace: Path, tmp_path: Path) -> None:
    """Regression: Windows CI pipes (cp1252) crashed printing the ✓ glyph."""
    env = _env(tmp_path, REPO_ROOT / "examples" / "mock_demo.json")
    env["PYTHONIOENCODING"] = "ascii"
    result = _run(["run", "create hello.txt"], env, workspace)
    assert result.returncode == 0, result.stderr
    assert "ok success" in result.stdout


def test_run_json_output_is_machine_readable(workspace: Path, tmp_path: Path) -> None:
    script = REPO_ROOT / "examples" / "mock_demo.json"
    env = _env(tmp_path, script)
    result = _run(["run", "create hello.txt", "--json"], env, workspace)
    payload = json.loads(result.stdout)
    assert payload["status"] == "success"
    assert payload["metadata"]["model"] == "mock-1"
    assert payload["session_id"].startswith("sess-")
    # Unpriced models report null rather than a fabricated zero.
    assert payload["metadata"]["cost_usd"] is None


def test_resume_continues_in_a_new_process(workspace: Path, tmp_path: Path) -> None:
    env = _env(tmp_path, REPO_ROOT / "examples" / "mock_demo.json")
    first = _run(["run", "create hello.txt", "--json"], env, workspace)
    session_id = json.loads(first.stdout)["session_id"]

    # A different process, with a different script, resumes the same session.
    second_script = tmp_path / "second.json"
    second_script.write_text(
        json.dumps({"turns": [{"text": "still here"}]}), encoding="utf-8"
    )
    env["VELA_MOCK_SCRIPT"] = str(second_script)
    second = _run(["resume", session_id, "and now?"], env, workspace)

    assert second.returncode == 0, second.stderr
    assert "resumed" in second.stdout

    listing = _run(["sessions", "show", session_id, "--json"], env, workspace)
    payload = json.loads(listing.stdout)
    assert len(payload["messages"]) == 6
    assert payload["session"]["message_count"] == 6


def test_doctor_reports_checks(workspace: Path, tmp_path: Path) -> None:
    env = _env(tmp_path, REPO_ROOT / "examples" / "mock_demo.json")
    result = _run(["doctor", "--json"], env, workspace)
    checks = {item["check"]: item for item in json.loads(result.stdout)}
    assert checks["python"]["status"] == "ok"
    assert checks["tokenizer"]["status"] in ("ok", "warn")
    assert "session index" in checks


def test_tokens_compares_backends(workspace: Path, tmp_path: Path) -> None:
    env = _env(tmp_path, REPO_ROOT / "examples" / "mock_demo.json")
    result = _run(
        ["tokens", "--text", "这是一个中文句子，用来对比 token 估算误差。", "--json"],
        env,
        workspace,
    )
    payload = json.loads(result.stdout)
    assert payload["naive_len_div_4"] < payload["exact_tokens"]
    assert payload["naive_error"] > payload["heuristic_error"]


def test_unknown_session_is_a_clean_error(workspace: Path, tmp_path: Path) -> None:
    env = _env(tmp_path, REPO_ROOT / "examples" / "mock_demo.json")
    result = _run(["resume", "sess-nope", "hi"], env, workspace)
    assert result.returncode == 1
    assert "not found" in result.stderr
