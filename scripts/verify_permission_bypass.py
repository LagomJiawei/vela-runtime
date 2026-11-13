"""Re-run the security regression corpus and write the evidence report.

Fails (exit code 1) if any case behaves differently from its expectation, so this
script doubles as a gate for releases.

Usage::

    python scripts/verify_permission_bypass.py
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
try:
    import vela  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(REPO / "src"))

from vela.config.models import PermissionsConfig  # noqa: E402
from vela.permissions.policy import PermissionPolicy  # noqa: E402
from vela.permissions.regression_cases import SECURITY_CASES, case_stats  # noqa: E402


def evaluate_corpus(workspace: Path) -> list[dict[str, object]]:
    policy = PermissionPolicy(
        PermissionsConfig(mode="interactive", workspace_roots=[str(workspace)]), workspace
    )
    rows: list[dict[str, object]] = []
    for case in SECURITY_CASES:
        verdict = policy.evaluate("shell", {"command": case.command})
        rows.append(
            {
                "label": case.label,
                "category": case.category,
                "command": case.command,
                "expected": str(case.expected),
                "actual": str(verdict.decision),
                "rule": verdict.rule,
                "reason": verdict.reason,
                "passed": verdict.decision is case.expected,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "benchmarks" / "results" / "permission_bypass.json",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="vela-policy-") as tmp:
        workspace = Path(tmp)
        (workspace / "README.md").write_text("readme", encoding="utf-8")
        (workspace / "src").mkdir()
        rows = evaluate_corpus(workspace)

    failed = [row for row in rows if not row["passed"]]
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": sys.platform,
        "total": len(rows),
        "passed": len(rows) - len(failed),
        "failed": len(failed),
        "expectations": case_stats(),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")

    print(f"{report['total']} cases · {report['passed']} passed · {report['failed']} failed")
    print(f"expectations: {case_stats()}")
    if args.verbose:
        print(f"\n{'decision':<8} {'case':<26} {'rule':<16} command")
        for row in rows:
            marker = " " if row["passed"] else "!"
            command = str(row["command"])
            print(
                f"{marker}{row['actual']:<7} {str(row['label'])[:24]:<26} "
                f"{str(row['rule'])[:15]:<16} {command[:60]}"
            )
    if failed:
        print("\nFAILED CASES")
        for row in failed:
            print(
                f"  {row['label']}: expected {row['expected']}, got {row['actual']} "
                f"({row['reason']})"
            )
    print(f"written to {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
