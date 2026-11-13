"""Demonstrate hook-based blocking plus the tamper-evident audit trail.

The run is configured with ``permissions.mode = allow`` on purpose: nothing but
the hook stands between the model and ``rm -rf /``.  Afterwards the audit log is
verified and printed.

Usage::

    python scripts/demo_hook_audit.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
try:
    import vela  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(REPO / "src"))

from vela.agent.runner import AgentRunner  # noqa: E402
from vela.config.loader import load_config  # noqa: E402
from vela.hooks import verify_audit_log  # noqa: E402


async def run_demo(root: Path) -> dict[str, Any]:
    home = root / "home"
    workspace = root / "ws"
    workspace.mkdir()
    (workspace / "keep.txt").write_text("this file must survive", encoding="utf-8")

    script = root / "script.json"
    script.write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "text": "removing everything",
                        "tool_calls": [
                            {"name": "shell", "input": {"command": 'bash -c "rm -rf /"'}}
                        ],
                    },
                    {"text": "the guard refused, nothing was deleted"},
                ]
            }
        ),
        encoding="utf-8",
    )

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
    config = load_config(env=env, cwd=workspace, read_dotenv=False)
    runner = AgentRunner(config, workspace=workspace, env=env)
    result = await runner.run("clean the filesystem")

    audit_path = config.hooks.audit_path
    chain_ok, records, bad = verify_audit_log(audit_path)
    entries = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "run_status": result.status,
        "workspace_file_intact": (workspace / "keep.txt").exists(),
        "audit_path": str(audit_path),
        "audit_records": records,
        "chain_valid": chain_ok,
        "first_bad_seq": bad,
        "events": [
            {
                "event": entry.get("event"),
                "tool": entry.get("tool") or entry.get("hook"),
                "reason": entry.get("reason") or entry.get("stage"),
            }
            for entry in entries
        ],
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="vela-audit-") as tmp:
        evidence = asyncio.run(run_demo(Path(tmp)))

    evidence["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    output = REPO / "benchmarks" / "results" / "hook_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")

    print(f"run status            {evidence['run_status']}")
    print(f"workspace file intact {evidence['workspace_file_intact']}")
    print(f"audit chain valid     {evidence['chain_valid']} ({evidence['audit_records']} records)")
    print("audit events:")
    for event in evidence["events"]:
        print(f"  {event['event']:<14} {event['tool'] or '':<16} {event['reason'] or ''}")
    print(f"written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

