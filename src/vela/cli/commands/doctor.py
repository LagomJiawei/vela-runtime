"""``vela doctor`` — environment and configuration diagnostics."""

from __future__ import annotations

import argparse
import platform
import sys
import tempfile
from pathlib import Path

from vela import __version__
from vela.cli import render
from vela.config.loader import load_config
from vela.errors import VelaError
from vela.hooks import verify_audit_log
from vela.llm.registry import ProviderRegistry
from vela.session import SessionIndex
from vela.tokens import TokenCounterRegistry


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``vela doctor``."""
    parser = subparsers.add_parser("doctor", help="check configuration and environment")
    parser.add_argument("--config", help="explicit config TOML path")
    parser.add_argument("--json", action="store_true")
    parser.set_defaults(handler=handle)


def handle(args: argparse.Namespace) -> int:
    """Collect diagnostics and print them for humans or machines."""
    checks: list[dict[str, object]] = []
    ok = True

    def record(name: str, status: str, detail: str) -> None:
        """Append one check result to the report."""
        nonlocal ok
        if status == "fail":
            ok = False
        checks.append({"check": name, "status": status, "detail": detail})

    record(
        "python",
        "ok" if sys.version_info >= (3, 12) else "fail",
        f"{platform.python_version()} on {platform.system()}",
    )
    record("vela", "ok", f"vela-runtime {__version__}")

    try:
        config = load_config(explicit=args.config)
    except VelaError as exc:
        record("config", "fail", str(exc))
        _emit(checks, args.json)
        return 1
    record("config", "ok", ", ".join(config.sources) or "defaults only")

    writable, detail = _check_writable(config.paths.home)
    record("home", "ok" if writable else "fail", f"{config.paths.home} — {detail}")

    tokens = TokenCounterRegistry.from_config(config.tokens)
    try:
        counter = tokens.for_model(config.llm.default_model)
        diagnostics = tokens.diagnostics
        status = "warn" if diagnostics.degraded else "ok"
        detail = f"{counter.name} for {config.llm.default_model}"
        if diagnostics.reasons:
            detail += " (degraded: " + "; ".join(diagnostics.reasons) + ")"
        record("tokenizer", status, detail)
    except VelaError as exc:
        record("tokenizer", "fail", str(exc))

    providers = ProviderRegistry(config.llm, tokens)
    for row in providers.describe():
        present = bool(row["credential_present"])
        detail = f"{row['kind']} · key env {row['api_key_env'] or '—'}"
        record(
            f"provider:{row['provider']}",
            "ok" if present else "warn",
            detail + ("" if present else " · credential missing"),
        )

    try:
        index = SessionIndex(config.paths.index_path)
        sessions, runs = index.count()
        record("session index", "ok", f"{sessions} session(s), {runs} run(s)")
    except Exception as exc:  # pragma: no cover - corrupt db is rare
        record("session index", "fail", str(exc))

    if config.hooks.audit_path.exists():
        chain_ok, count, bad = verify_audit_log(config.hooks.audit_path)
        record(
            "audit chain",
            "ok" if chain_ok else "fail",
            f"{count} record(s)" + ("" if chain_ok else f", first bad seq={bad}"),
        )
    else:
        record("audit chain", "ok", "no records yet")

    record(
        "permissions",
        "ok",
        f"mode={config.permissions.mode}, "
        f"roots={len(config.permissions.workspace_roots)}, "
        f"allowed binaries={len(config.permissions.allowed_binaries)}",
    )
    record(
        "parallelism",
        "ok",
        f"parallel_tools={config.agent.parallel_tools}, "
        f"max_concurrency={config.agent.max_tool_concurrency}",
    )

    subagent = config.subagent
    record(
        "subagents",
        "ok" if subagent.enabled else "warn",
        f"enabled={subagent.enabled}, max_depth={subagent.max_depth}, "
        f"max_steps={subagent.max_steps}, max_parallel={subagent.max_parallel}",
    )

    mcp_servers = [name for name, server in config.mcp.servers.items() if server.enabled]
    if not config.mcp.enabled:
        mcp_detail = "disabled"
    else:
        listed = ", ".join(sorted(mcp_servers)) or "<none>"
        mcp_detail = f"enabled, {len(mcp_servers)} server(s): {listed}"
    record("mcp", "ok" if not config.mcp.enabled else "warn", mcp_detail)

    record(
        "daemon",
        "ok",
        f"{config.daemon.host}:{config.daemon.port or '<auto>'}, "
        f"max_runs={config.daemon.max_concurrent_runs}, state={config.daemon.state_path}",
    )

    _emit(checks, args.json)
    return 0 if ok else 1


def _check_writable(directory: Path) -> tuple[bool, str]:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".doctor-", delete=True):
            pass
        return True, "writable"
    except OSError as exc:
        return False, f"not writable ({exc})"


def _emit(checks: list[dict[str, object]], as_json: bool) -> None:
    if as_json:
        render.print_json(checks)
        return
    for check in checks:
        status = str(check["status"])
        marker = {"ok": render.style(render.glyph("✓", "ok"), "green"),
                  "warn": render.style("!", "yellow"),
                  "fail": render.style(render.glyph("✗", "FAIL"), "red")}.get(status, "?")
        print(f"  {marker} {str(check['check']):<20} {check['detail']}")
