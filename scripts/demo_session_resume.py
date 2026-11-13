"""Demonstrate session resume across a real process restart.

Two independent ``python -m vela`` processes are spawned.  The first creates a
session and finishes; the second is a *different OS process* that loads the same
session id from disk and continues the conversation.

Usage::

    python scripts/demo_session_resume.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _write_script(path: Path, text: str) -> None:
    path.write_text(json.dumps({"turns": [{"text": text}]}), encoding="utf-8")


def _env(home: Path, script: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "VELA_HOME": str(home),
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


def _spawn(args: list[str], env: dict[str, str], cwd: Path) -> tuple[int, str, str]:
    process = subprocess.Popen(
        [sys.executable, "-m", "vela", *args],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stdout, stderr = process.communicate(timeout=120)
    return process.pid, stdout, stderr


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="vela-resume-") as tmp:
        root = Path(tmp)
        home = root / "home"
        workspace = root / "ws"
        workspace.mkdir()
        first_script = root / "first.json"
        second_script = root / "second.json"
        _write_script(first_script, "answer from process A")
        _write_script(second_script, "answer from process B")

        pid_a, out_a, err_a = _spawn(
            ["run", "remember the number 41", "--json"],
            _env(home, first_script),
            workspace,
        )
        if not out_a.strip():
            print(err_a, file=sys.stderr)
            return 1
        result_a = json.loads(out_a)

        pid_b, out_b, err_b = _spawn(
            ["resume", result_a["session_id"], "add one and tell me", "--json"],
            _env(home, second_script),
            workspace,
        )
        if not out_b.strip():
            print(err_b, file=sys.stderr)
            return 1
        result_b = json.loads(out_b)

        _, show_out, _ = _spawn(
            ["sessions", "show", result_a["session_id"], "--json"],
            _env(home, first_script),
            workspace,
        )
        detail = json.loads(show_out)

    evidence = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "process_a": {
            "pid": pid_a,
            "session_id": result_a["session_id"],
            "status": result_a["status"],
            "messages": 2,
        },
        "process_b": {
            "pid": pid_b,
            "session_id": result_b["session_id"],
            "status": result_b["status"],
            "resumed_same_session": result_b["session_id"] == result_a["session_id"],
        },
        "distinct_processes": pid_a != pid_b,
        "final_message_count": detail["session"]["message_count"],
        "roles": [message["role"] for message in detail["messages"]],
        "contents": [
            message["content"] if isinstance(message["content"], str)
            else message["content"][0].get("text", "")
            for message in detail["messages"]
        ],
    }

    output = REPO / "benchmarks" / "results" / "session_resume.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")

    print(f"process A pid={pid_a} created {result_a['session_id']}")
    print(f"process B pid={pid_b} resumed {result_b['session_id']}")
    print(f"distinct processes: {evidence['distinct_processes']}")
    print(f"messages after restart: {evidence['final_message_count']} {evidence['roles']}")
    for content in evidence["contents"]:
        print(f"  - {content}")
    print(f"written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
