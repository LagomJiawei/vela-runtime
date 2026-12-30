"""Verify the runtime against a real provider: Alibaba Cloud Bailian (DashScope).

Every other benchmark and test in this repository runs offline against the
scripted ``mock`` provider.  That isolates the runtime's own logic but never
exercises the wire against a real service.  This script closes that gap with a
small set of contract checks over DashScope's OpenAI-compatible endpoint:

1. a unary completion returns text and provider-reported usage;
2. streaming emits text deltas whose concatenation equals the unary result;
3. streamed tool-call deltas assemble into a call whose arguments parse;
4. the tokenizer's input estimate is compared with the provider's prompt count;
5. an end-to-end ``AgentRunner`` run writes and reads a file through real tool
   calls, reporting cost, trace events and the persisted session;
6. a bad credential fails fast with HTTP 401 and is not retried.

Requires ``DASHSCOPE_API_KEY`` (and network access).  Usage::

    python scripts/verify_provider_contract.py
    python scripts/verify_provider_contract.py --model qwen-plus --output out.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
try:  # prefer the installed package, fall back to the source tree
    import vela  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(REPO / "src"))

from vela.agent.runner import AgentRunner  # noqa: E402
from vela.config.loader import load_config  # noqa: E402
from vela.config.models import LlmConfig  # noqa: E402
from vela.llm.base import LlmProvider, ProviderError  # noqa: E402
from vela.llm.registry import ProviderRegistry  # noqa: E402
from vela.llm.types import LlmRequest, LlmResponse  # noqa: E402
from vela.tokens import TokenCounterRegistry  # noqa: E402
from vela.tools.builtin import build_tool_registry  # noqa: E402
from vela.tracing import read_trace, summarize  # noqa: E402

PROVIDER = "dashscope"
DEFAULT_MODEL = "qwen-plus"
MARKER = "VELA-CONTRACT-OK"
TEXT_PROMPT = "Reply with exactly this token and nothing else: PONG-VELA"
TOOL_PROMPT = (
    'Call the read_file tool with exactly this argument: {"path": "notes.txt"}. '
    "Make the tool call; do not reply with prose."
)
E2E_GOAL = (
    f"Use write_file to create contract.txt with exactly this content: {MARKER}\n"
    "Then use read_file to read contract.txt back. "
    "Finally reply with the exact content of the file and nothing else."
)
#: Prompt tokens are compared with the provider's own count; template framing
#: differs between tokenizers, so this bounds the sanity check, not accuracy.
ESTIMATE_TOLERANCE_PCT = 25.0


def _check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str = "") -> bool:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})
    return bool(passed)


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


async def _text_checks(
    provider: LlmProvider,
    checks: list[dict[str, Any]],
    measurements: dict[str, Any],
) -> None:
    unary_req = LlmRequest(
        model=provider.model,
        messages=[{"role": "user", "content": TEXT_PROMPT}],
        max_output_tokens=32,
        temperature=0.0,
        stream=False,
    )
    started = time.perf_counter()
    unary = await provider.complete(unary_req)
    unary_ms = _ms_since(started)

    chunks: list[str] = []
    first_token_ms: float | None = None

    async def on_token(text: str) -> None:
        nonlocal first_token_ms
        if first_token_ms is None:
            first_token_ms = _ms_since(started)
        chunks.append(text)

    stream_req = LlmRequest(
        model=provider.model,
        messages=[{"role": "user", "content": TEXT_PROMPT}],
        max_output_tokens=32,
        temperature=0.0,
        stream=True,
    )
    started = time.perf_counter()
    streamed = await provider.complete(stream_req, on_token)
    stream_ms = _ms_since(started)

    unary_text = unary.text.strip()
    stream_text = streamed.text.strip()
    _check(
        checks,
        "unary_text",
        "PONG-VELA" in unary_text,
        f"text={unary_text!r} latency={unary_ms} ms",
    )
    _check(
        checks,
        "stream_text_equals_unary",
        stream_text == unary_text and len(chunks) >= 1,
        f"chunks={len(chunks)} text={stream_text!r} first_token={first_token_ms} ms "
        f"total={stream_ms} ms",
    )
    _check(
        checks,
        "usage_reported_unary_and_stream",
        unary.usage.input_tokens > 0
        and unary.usage.output_tokens > 0
        and streamed.usage.input_tokens > 0
        and streamed.usage.output_tokens > 0,
        f"unary in/out={unary.usage.input_tokens}/{unary.usage.output_tokens} "
        f"stream in/out={streamed.usage.input_tokens}/{streamed.usage.output_tokens}",
    )
    measurements["text"] = {
        "unary_ms": unary_ms,
        "first_token_ms": first_token_ms,
        "stream_ms": stream_ms,
        "stream_chunks": len(chunks),
        "unary_usage": {
            "input_tokens": unary.usage.input_tokens,
            "output_tokens": unary.usage.output_tokens,
            "estimated_input_tokens": unary.usage.estimated_input_tokens,
        },
        "stream_usage": {
            "input_tokens": streamed.usage.input_tokens,
            "output_tokens": streamed.usage.output_tokens,
        },
    }


async def _tool_checks(
    provider: LlmProvider,
    checks: list[dict[str, Any]],
    measurements: dict[str, Any],
) -> None:
    schemas = [
        schema
        for schema in build_tool_registry().schemas()
        if schema["name"] in ("read_file", "write_file")
    ]
    messages = [{"role": "user", "content": TOOL_PROMPT}]

    unary = await provider.complete(
        LlmRequest(
            model=provider.model,
            messages=messages,
            tools=schemas,
            max_output_tokens=128,
            temperature=0.0,
            stream=False,
        )
    )
    streamed = await provider.complete(
        LlmRequest(
            model=provider.model,
            messages=messages,
            tools=schemas,
            max_output_tokens=128,
            temperature=0.0,
            stream=True,
        )
    )

    def _first_call(response: LlmResponse) -> dict[str, Any] | None:
        if not response.tool_calls:
            return None
        call = response.tool_calls[0]
        return {"id": call.id, "name": call.name, "input": call.input}

    unary_call = _first_call(unary)
    stream_call = _first_call(streamed)

    def _is_read_notes(call: dict[str, Any] | None) -> bool:
        return (
            call is not None
            and call["name"] == "read_file"
            and call["input"].get("path") == "notes.txt"
        )

    _check(
        checks,
        "unary_tool_call",
        unary.stop_reason == "tool_use" and _is_read_notes(unary_call),
        f"stop={unary.stop_reason} call={unary_call}",
    )
    _check(
        checks,
        "stream_tool_call_assembled",
        streamed.stop_reason == "tool_use"
        and _is_read_notes(stream_call)
        and bool(stream_call and stream_call["id"]),
        f"stop={streamed.stop_reason} call={stream_call}",
    )
    _check(
        checks,
        "unary_and_stream_tool_input_agree",
        unary_call is not None and stream_call is not None and unary_call["input"] == stream_call["input"],
        f"unary={None if unary_call is None else unary_call['input']} "
        f"stream={None if stream_call is None else stream_call['input']}",
    )

    # Input estimate vs the provider's own prompt count, measured on the tool
    # request (system-less, two tool schemas) so the comparison is meaningful.
    actual = unary.usage.input_tokens
    estimated = unary.usage.estimated_input_tokens
    error_pct = round(abs(estimated - actual) / actual * 100, 1) if actual else 0.0
    _check(
        checks,
        "input_estimate_vs_provider_usage",
        actual > 0 and estimated > 0 and error_pct <= ESTIMATE_TOLERANCE_PCT,
        f"estimated={estimated} actual={actual} error={error_pct}% "
        f"(tolerance {ESTIMATE_TOLERANCE_PCT}%)",
    )
    measurements["tool_calls"] = {
        "unary": {"stop_reason": unary.stop_reason, "call": unary_call},
        "stream": {"stop_reason": streamed.stop_reason, "call": stream_call},
        "usage": {
            "input_tokens": actual,
            "output_tokens": unary.usage.output_tokens,
            "estimated_input_tokens": estimated,
            "estimate_error_pct": error_pct,
        },
    }


async def _e2e_checks(
    provider: LlmProvider,
    checks: list[dict[str, Any]],
    measurements: dict[str, Any],
) -> None:
    model = provider.model
    with tempfile.TemporaryDirectory(prefix="vela-contract-") as tmp:
        root = Path(tmp)
        home = root / "home"
        workspace = root / "ws"
        workspace.mkdir()

        env = dict(os.environ)
        env.update(
            {
                "VELA_HOME": str(home),
                "VELA_LLM__PROVIDER": PROVIDER,
                "VELA_LLM__DEFAULT_MODEL": model,
                "VELA_PERMISSIONS__MODE": "allow",
                "NO_COLOR": "1",
            }
        )
        config = load_config(env=env, cwd=workspace, read_dotenv=False)
        runner = AgentRunner(config, workspace=workspace, env=env, max_steps=6)
        started = time.perf_counter()
        result = await runner.run(E2E_GOAL)
        elapsed_ms = _ms_since(started)

        contract_file = workspace / "contract.txt"
        file_text = contract_file.read_text(encoding="utf-8").strip() if contract_file.exists() else ""
        trace_records = (
            read_trace(Path(result.trace_path)) if result.trace_path else []
        )
        trace_summary = summarize(trace_records)
        event_types = dict(Counter(str(record.get("type")) for record in trace_records))
        session_file = home / "sessions" / str(result.session_id) / "thread.jsonl"

        cost = result.metadata.get("cost_usd")
        recomputed = (
            result.input_tokens / 1_000_000 * (provider.spec.input_price_per_mtok or 0.0)
            + result.output_tokens / 1_000_000 * (provider.spec.output_price_per_mtok or 0.0)
        )
        cost_matches = isinstance(cost, float) and abs(cost - recomputed) < 1e-9

        _check(
            checks,
            "e2e_run_success",
            result.status == "success" and MARKER in result.result,
            f"status={result.status} steps={result.steps} tool_calls={result.tool_calls} "
            f"elapsed={elapsed_ms} ms result={result.result.strip()[:120]!r}",
        )
        _check(
            checks,
            "e2e_file_written_and_read",
            file_text == MARKER and result.tool_calls >= 2,
            f"contract.txt={file_text!r} tool_calls={result.tool_calls}",
        )
        _check(
            checks,
            "e2e_usage_and_cost",
            result.input_tokens > 0 and result.output_tokens > 0 and cost_matches,
            f"in={result.input_tokens} out={result.output_tokens} "
            f"cost_usd={cost} recomputed={round(recomputed, 8)}",
        )
        _check(
            checks,
            "e2e_trace_recorded",
            len(trace_records) > 0 and event_types.get("run.finished", 0) >= 1,
            f"events={len(trace_records)} types={event_types}",
        )
        _check(
            checks,
            "e2e_session_persisted",
            session_file.exists() and session_file.stat().st_size > 0,
            f"thread.jsonl={'present' if session_file.exists() else 'missing'}",
        )

        measurements["e2e"] = {
            "goal": E2E_GOAL,
            "status": result.status,
            "steps": result.steps,
            "tool_calls": result.tool_calls,
            "elapsed_ms": int(elapsed_ms),
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "context_window": result.metadata.get("context_window"),
            "tokenizer": result.metadata.get("tokenizer"),
            "cost_usd": cost,
            "trace_events": len(trace_records),
            "trace_event_types": event_types,
            "trace_tools": trace_summary.get("tools"),
            "session_thread_present": session_file.exists(),
        }


async def _bad_credential_check(
    env: dict[str, str],
    tokens: TokenCounterRegistry,
    model: str,
    checks: list[dict[str, Any]],
    measurements: dict[str, Any],
) -> None:
    bad_env = dict(env)
    bad_env["DASHSCOPE_API_KEY"] = "sk-invalid-contract-check"
    registry = ProviderRegistry(LlmConfig(provider=PROVIDER), tokens, env=bad_env)
    bad_provider = registry.resolve(provider=PROVIDER, model=model)
    started = time.perf_counter()
    status: int | None = None
    retryable = True
    error_text = ""
    try:
        await bad_provider.complete(
            LlmRequest(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                max_output_tokens=8,
                stream=False,
            )
        )
    except ProviderError as exc:
        status = exc.status
        retryable = exc.retryable
        error_text = str(exc)[:200]
    finally:
        await bad_provider.aclose()
    elapsed_ms = _ms_since(started)
    _check(
        checks,
        "bad_credential_fails_fast_without_retry",
        status == 401 and not retryable and elapsed_ms < 5000,
        f"status={status} retryable={retryable} elapsed={elapsed_ms} ms error={error_text!r}",
    )
    measurements["bad_credential"] = {
        "status": status,
        "retryable": retryable,
        "elapsed_ms": elapsed_ms,
    }


async def collect_report(model: str) -> dict[str, Any]:
    env = dict(os.environ)
    checks: list[dict[str, Any]] = []
    measurements: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="vela-contract-home-") as tmp:
        home = Path(tmp)
        env["VELA_HOME"] = str(home)
        config = load_config(env=env, cwd=home, read_dotenv=False)
        tokens = TokenCounterRegistry.from_config(config.tokens)
        registry = ProviderRegistry(config.llm, tokens, env=env)
        provider = registry.resolve(provider=PROVIDER, model=model)
        base_url = provider_base_url(config)
        spec = provider.spec
        try:
            await _text_checks(provider, checks, measurements)
            await _tool_checks(provider, checks, measurements)
            await _e2e_checks(provider, checks, measurements)
        finally:
            await provider.aclose()
        await _bad_credential_check(env, tokens, model, checks, measurements)

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": sys.platform,
        "python": platform.python_version(),
        "provider": PROVIDER,
        "base_url": base_url,
        "model": model,
        "context_window": spec.context_window,
        "pricing_usd_per_mtok": {
            "input": spec.input_price_per_mtok,
            "output": spec.output_price_per_mtok,
        },
        "checks": checks,
        "measurements": measurements,
        "summary": {
            "passed": sum(1 for item in checks if item["passed"]),
            "failed": sum(1 for item in checks if not item["passed"]),
        },
    }


def provider_base_url(config: Any) -> str | None:
    provider = config.llm.providers.get(PROVIDER)
    return provider.base_url if provider is not None else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "benchmarks" / "results" / "provider_contract.json",
    )
    args = parser.parse_args()

    if not os.environ.get("DASHSCOPE_API_KEY", "").strip():
        print("DASHSCOPE_API_KEY is not set — nothing verified", file=sys.stderr)
        return 2

    report = asyncio.run(collect_report(args.model))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"{report['provider']} / {report['model']} @ {report['base_url']}")
    for item in report["checks"]:
        marker = "PASS" if item["passed"] else "FAIL"
        print(f"  [{marker}] {item['name']}: {item['detail']}")
    summary = report["summary"]
    print(f"  {summary['passed']} passed, {summary['failed']} failed")
    print(f"  written to {args.output}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
