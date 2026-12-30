# vela-runtime

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

**English** | [简体中文](README.md)

A Python agent runtime with **dependency-aware parallel tool calls**, a **real hook
pipeline**, **sessions that survive a process restart**, **permissions that hold up
against shell bypasses**, and **multiple providers with a real tokenizer** — plus
**subagents, MCP in both directions, a resident service and a terminal UI**.

> **Positioning**: this project targets **AI platform / agent infrastructure** work.
> Its purpose is to make the runtime's invariants — tool-call governance, durable
> state, permissions and audit, failure isolation — *verifiable*, not to wrap another
> framework. It is not meant to replace LangGraph, the OpenAI Agents SDK or the Claude
> Agent SDK; what it offers instead is reproducible evidence: every design claim maps
> to a test or a benchmark script. Real-model paths are under "Talk to a real model";
> offline evidence lives in [BENCHMARKS.md](BENCHMARKS.md).

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # Windows
python -m pytest -q
```

---

## Capabilities, and what the measurements say

| Capability | How it works | Measured evidence |
| --- | --- | --- |
| **Concurrent tool execution** | Each tool declares its read/write set → conflict graph → greedy batching; bounded concurrency inside a batch, results re-ordered to the original call sequence | 5 independent 200 ms tools: **1029.5 ms serial → 204.1 ms concurrent (5.04×)**, 4.1 ms scheduling overhead |
| **Blocking hook pipeline** | `pre_tool_use` / `post_tool_use` / `tool_error` / `run_*`; blocking, parameter rewriting, failure isolation | With `mode=allow`, `rm -rf /` is still blocked by the guard hook and the workspace file survives; audit log records **5 entries with a valid hash chain** |
| **Durable sessions** | Files are the source of truth (`meta.json` + `thread.jsonl`) plus a rebuildable SQLite index | Two separate processes: pid 10492 creates, pid 14280 resumes — **all 4 messages intact and in order after the restart** |
| **Command-level permissions** | Shell parsing (quotes, pipelines, subshells, interpreter unwrapping, `${IFS}`) + path normalisation (variables, `..`, symlinks) + capability allow-list | **41 of 41 bypass cases pass**: 31 `deny` / 6 `ask` / 4 `allow` |
| **Multiple providers, explicit model metadata** | Provider registry + model catalog (window, output cap, tokenizer, price); unknown models fail loudly | `gpt-4o`=128k, `gpt-4.1`=1047k, `deepseek-chat`=64k switchable within one session; unknown model raises `UnknownModelError` |
| **Real token accounting** | tiktoken counting with a calibrated fallback, covering system prompt, content blocks and tool schemas | Chinese corpus: **`len//4` mean error 70.6% → 6.9%** with the calibrated estimator; 49.0% → 14.8% overall |
| **Real provider path** | Alibaba Cloud Bailian (DashScope compatible mode) `qwen-plus`: unary / streaming / streamed tool-call assembly / end-to-end run | **13 of 13 contract checks pass**: first token 292 ms; end-to-end 2 steps, 2 real tool calls, 2.5 s, **$0.0013**; bad key fails with 401 in 189 ms without retry |

Method, raw data and caveats are in [BENCHMARKS.md](BENCHMARKS.md); the module map
and design trade-offs are in [ARCHITECTURE.md](ARCHITECTURE.md).

### Subagents, MCP and the resident service

- **Subagents** — `spawn_agent` runs a child agent with its own context and session,
  bounded by `subagent.max_depth`, `max_steps` and `max_parallel`. A child failure
  comes back as a tool error, so the parent can carry on.
- **MCP client** — one subprocess per server, requests multiplexed by id, and a
  process death reported with the tail of its stderr. Remote tools are named
  `mcp__<server>__<tool>` and declared opaque, so they never join a parallel batch.
- **MCP server** — `vela mcp serve` reuses the same executor, so hooks, audit and
  permission policy apply to remote calls too. stdio has no interactive channel:
  anything the policy would ask about is refused rather than guessed.
- **Resident service** — `vela serve` binds loopback only and writes its token to
  `~/.vela/daemon.json`. Sessions live on disk, so a restarted daemon can continue
  them; concurrent runs on one session are serialised.
- **Terminal UI** — Textual is an optional extra; streaming, the status bar and the
  approval modal all go through the same runner path as the CLI.

---

## Quick start

### Run everything offline (no API key)

The built-in `mock` provider replays scripted assistant turns, so demos,
integration tests and benchmarks are reproducible without network access:

```bash
python scripts/bench_tool_concurrency.py    # concurrency vs serial
python scripts/demo_session_resume.py       # resume across processes
python scripts/demo_hook_audit.py           # blocking + verifiable audit
python scripts/verify_permission_bypass.py  # 41 bypass cases
```

### Talk to a real model

```bash
export ANTHROPIC_API_KEY=sk-ant-...
vela doctor                                  # env, config sources, tokenizer, credentials, audit chain
vela run "summarise the TODOs under src/" --model claude-sonnet-4-5

export OPENAI_API_KEY=sk-...
vela run "explain this repository's entry point" --provider openai --model gpt-4o

# Alibaba Cloud Bailian (DashScope compatible mode) is a built-in provider — no TOML needed
export DASHSCOPE_API_KEY=sk-...
vela run "explain this repository's entry point" --provider dashscope --model qwen-plus
python scripts/verify_provider_contract.py   # 13 live contract checks, writes benchmarks/results/
```

### Sessions

```bash
vela chat                                    # multi-turn, persisted automatically
vela sessions list                           # indexed lookup
vela sessions show <session-id>              # metadata + recent messages + run records
vela resume <session-id> "continue where we left off"   # works from a new process
vela resume <session-id>                     # interactive continuation
```

### Observability

```bash
vela trace <run-id>                          # event by event
vela trace <run-id> --summary                # tool timings, blocked calls, token totals
vela tokens --text "context compaction needs accurate token counts"   # three estimators side by side
```

Every run reports `RunResult.metadata.cost_usd`, priced from the model catalog and
shown in both the `vela run` summary and `--json` output. A model without a price
returns `null` rather than a fabricated zero.

### Terminal UI, resident service and MCP

```bash
pip install 'vela-runtime[tui]'
vela tui                                     # streaming output + approval modal

vela serve --port 0                          # resident service, writes ~/.vela/daemon.json
vela client ping
vela client run "summarise today's build failures"
vela client stop

vela mcp list --connect                      # configured servers and their tools
vela mcp call demo echo --args '{"text":"hi"}'
vela mcp serve --tools read_file,list_dir    # expose this runtime to other MCP clients
```

---

## Configuration

Precedence: defaults → `~/.vela/config.toml` → `./.vela/config.toml` → `.env` → `VELA_*`
environment variables. **Unknown keys are rejected**, so a typo like `max_step` cannot
silently fall back to the default.

See [`examples/config.toml`](examples/config.toml) for the full surface:

```toml
[agent]
parallel_tools = "auto"          # auto: dependency analysis decides; off: strictly serial
max_tool_concurrency = 4

[llm]
provider = "anthropic"
default_model = "claude-sonnet-4-5"

[llm.providers.deepseek]         # any OpenAI-compatible gateway
kind = "openai"
base_url = "https://api.deepseek.com/v1"
api_key_env = "DEEPSEEK_API_KEY"

[llm.models.internal-model]      # models outside the catalog must declare a window
context_window = 32768
```

Frequently used variables: `VELA_HOME` (runtime state root), `VELA_LLM__PROVIDER`,
`VELA_AGENT__MAX_STEPS`, `VELA_PERMISSIONS__MODE`, `VELA_TOKENS__BACKEND`,
`VELA_MOCK_SCRIPT` (path to an offline script). A double underscore denotes config nesting.

---

## Project layout

```
src/vela/
├── models.py           model catalog (window / output cap / tokenizer / price)
├── events/             event models, async bus, JSONL traces
├── config/             layered configuration with strict validation
├── tokens/             TokenCounter: tiktoken + calibrated fallback
├── llm/                provider registry + anthropic / openai (incl. built-in dashscope) / mock
├── tools/              tool protocol, access declarations, builtins (incl. spawn_agent)
├── permissions/        shell parser, path scope, capabilities, approval, regression corpus
├── hooks/              hook pipeline, hash-chained audit, command guard
├── agent/              context, scheduler, executor, loop, runner
├── context_engine/     budget analysis, result truncation, compaction
├── session/            session model, filesystem store, SQLite index
├── mcp/                MCP client, tool adapter, stdio server
├── daemon/             resident service: protocol, server, client
├── tui/                Textual terminal UI (optional extra)
└── cli/                run / chat / resume / sessions / tokens / trace / mcp / serve / client / tui / doctor
tests/                  unit + integration (loop, runner, CLI, MCP, daemon, TUI, opt-in live contract)
scripts/                benchmarks and demos (write to benchmarks/results/*.json)
```

---

## Security model

Three layers, all on the same code path for every tool call:

1. **Hooks (can block)** — even with `permissions.mode = allow`, `rm -rf /`,
   `curl … | sh`, `mkfs`, `dd of=/dev/*` and fork bombs are refused.
2. **Permissions (deny what cannot be proven safe by default)** — `bash -c`, `eval`,
   `$(…)` and unlisted binaries always `ask`; grants are cached per capability
   (`fs.write:/path`, `proc.exec:git`), so approving one path does not widen to others.
3. **Audit (verifiable)** — every call, including blocked ones, appends to a
   hash-chained log; `verify_audit_log` reports the sequence number of a tampered record.

Boundary: `shell` still runs **on the host**. The permission layer is policy and audit,
not a sandbox — for untrusted input, add a container, a separate user or seccomp rather
than relying on this layer alone.

---

## Tests and benchmarks

```bash
python -m pytest -q          # 317 passed, 2 skipped
python -m ruff check src tests scripts examples
python -m mypy src tests scripts examples
python scripts/bench_tool_concurrency.py
python scripts/verify_provider_contract.py   # needs DASHSCOPE_API_KEY and network
```

The two skips are the opt-in live provider contract tests
(`tests/integration/test_provider_contract.py`, enabled with `VELA_LIVE_CONTRACT=1` and
`DASHSCOPE_API_KEY`; the CI `live-contract` job runs them when the secret is configured).
The symlink-escape case runs wherever symlinks may be created (the Linux CI runner, or
Windows in developer mode). The CI matrix is ubuntu + windows × Python 3.12 / 3.13, see
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

Benchmark artifacts are committed under `benchmarks/results/`; each file carries
`generated_at` and `platform`, so the numbers in this document can be checked directly.

---

## Scope

Included: the core runtime (loop, scheduler, tools, permissions, hooks, sessions,
compaction, tracing, CLI), subagents, MCP in both directions, the resident service
and the terminal UI.

Still out of scope: multi-tenant authentication, a web UI, and running the shell
inside a container or VM. The first two are product work; the third is a deployment
concern — the permission layer is policy and audit, not a sandbox.

---

## Limitations

- Dependency analysis trusts each tool's `ToolAccess` declaration. A wrong declaration
  leads to unsafe concurrency, which is why the builtin `shell` tool always declares
  itself opaque.
- Permission decisions are static heuristics; a Turing-complete payload such as
  `python -c "..."` can only be escalated to human approval.
- Token accuracy uses `cl100k_base` as ground truth. For Anthropic models that is a
  proxy, flagged by `ModelSpec.approximate_tokens`.
- Automatic compaction is off by default (`compaction.auto_threshold = 0`); when enabled,
  quality depends on the summarising model.
- The live provider contract is measured only on Alibaba Cloud Bailian `qwen-plus`
  (13 checks, BENCHMARKS.md §8); other OpenAI-compatible gateways share the same code
  path but were not exercised individually. The tokenizer estimate differs from Qwen's
  reported `usage` by 23.1% on a request with tool schemas: `estimated_input_tokens`
  is a pre-flight gauge only, and context occupancy trusts provider-reported usage.

---

## License

[Apache License 2.0](LICENSE), with [NOTICE](NOTICE).






