"""Configuration data model.

Sections are plain dataclasses so that tests can construct a config without
touching the filesystem, and so that :mod:`vela.config.loader` can validate
field-by-field with precise error messages.

Defaults encode the runtime's stance:

* ``parallel_tools = "auto"`` — dependency analysis decides, not the caller.
* ``tokens.backend = "auto"`` — real tokenizer preferred, never silently
  approximated when a real one is available.
* ``permissions.mode = "interactive"`` — anything not provably safe is asked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

DEFAULT_MODEL = "claude-sonnet-4-5"


@dataclass(slots=True)
class PathsConfig:
    """Filesystem layout rooted at ``VELA_HOME`` (default ``~/.vela``)."""

    home: Path = Path("~/.vela")

    def __post_init__(self) -> None:
        self.home = self.home.expanduser()

    @property
    def sessions_dir(self) -> Path:
        return self.home / "sessions"

    @property
    def index_path(self) -> Path:
        return self.home / "sessions.db"

    @property
    def traces_dir(self) -> Path:
        return self.home / "traces"

    @property
    def audit_path(self) -> Path:
        return self.home / "audit" / "audit.jsonl"

    @property
    def grants_path(self) -> Path:
        return self.home / "grants.json"

    @property
    def config_path(self) -> Path:
        return self.home / "config.toml"

    def ensure(self) -> None:
        for directory in (self.home, self.sessions_dir, self.traces_dir):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class AgentConfig:
    """Loop limits: step budget, parallelism, per-tool timeout and retries."""
    max_steps: int = 24
    parallel_tools: Literal["auto", "off"] = "auto"
    max_tool_concurrency: int = 4
    tool_timeout_s: float = 120.0
    tool_retries: int = 1
    retry_backoff_s: float = 1.0


@dataclass(slots=True)
class SubagentConfig:
    """Child agents spawned through the ``spawn_agent`` tool.

    ``max_depth`` bounds recursion, ``max_steps`` bounds the child budget, and
    ``max_parallel`` bounds how many children one parent may run at once.
    """

    enabled: bool = True
    max_depth: int = 2
    max_steps: int = 8
    max_parallel: int = 2


@dataclass(slots=True)
class McpServerConfig:
    """One MCP server reachable over stdio."""

    name: str
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    timeout_s: float = 30.0
    enabled: bool = True


@dataclass(slots=True)
class McpConfig:
    #: Off by default: connecting to external processes is an explicit opt-in.
    """MCP client settings; inert unless servers are declared explicitly."""
    enabled: bool = False
    servers: dict[str, McpServerConfig] = field(default_factory=dict)
    #: Tool name prefix, so ``mcp__<server>__<tool>`` never collides with builtins.
    tool_prefix: str = "mcp"
    #: A server that fails to start aborts the run instead of degrading silently.
    strict: bool = False


@dataclass(slots=True)
class DaemonConfig:
    """Resident service binding, concurrency and state-file location."""
    host: str = "127.0.0.1"
    port: int = 0  # 0 asks the OS for a free port
    max_concurrent_runs: int = 2
    shutdown_grace_s: float = 5.0
    state_path: Path = Path("~/.vela/daemon.json")

    def __post_init__(self) -> None:
        self.state_path = self.state_path.expanduser()


@dataclass(slots=True)
class ModelOverride:
    """Explicit metadata for a model the built-in catalog does not know.

    This is the supported escape hatch that replaces guessing a 200k window.
    """

    provider: str | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    encoding: str | None = None
    input_price_per_mtok: float | None = None
    output_price_per_mtok: float | None = None


@dataclass(slots=True)
class ProviderConfig:
    """One configured provider endpoint.

    ``kind`` selects the wire protocol (``anthropic``, ``openai``, ``mock``);
    ``name`` is what the user types in ``--provider`` and what the registry
    looks up.
    """

    name: str
    kind: str = "anthropic"
    base_url: str | None = None
    api_key_env: str | None = None
    default_model: str | None = None
    timeout_s: float = 120.0
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class LlmConfig:
    """Default provider/model plus declared providers and model overrides."""
    provider: str = "anthropic"
    default_model: str = DEFAULT_MODEL
    max_output_tokens: int = 4096
    temperature: float | None = None
    stream: bool = True
    providers: dict[str, ProviderConfig] = field(
        default_factory=lambda: {
            "anthropic": ProviderConfig(name="anthropic", kind="anthropic"),
            "openai": ProviderConfig(
                name="openai", kind="openai", base_url="https://api.openai.com/v1"
            ),
            # Alibaba Cloud Bailian (DashScope) speaks the OpenAI wire format.
            "dashscope": ProviderConfig(
                name="dashscope",
                kind="openai",
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                api_key_env="DASHSCOPE_API_KEY",
                default_model="qwen-plus",
            ),
        }
    )
    models: dict[str, ModelOverride] = field(default_factory=dict)


@dataclass(slots=True)
class TokensConfig:
    """Tokenizer backend selection and the calibrated fallback constants."""
    backend: Literal["auto", "tiktoken", "heuristic"] = "auto"
    encoding: str | None = None
    cache_dir: Path | None = None
    # Measured on a mixed Chinese/English corpus; used only by the offline backend.
    fallback_cjk_tokens_per_char: float = 1.05
    fallback_ascii_chars_per_token: float = 4.6


@dataclass(slots=True)
class PermissionsConfig:
    """Policy inputs: mode, roots, allow-listed binaries, grant storage."""
    mode: Literal["interactive", "deny", "allow"] = "interactive"
    timeout_s: float = 60.0
    workspace_roots: list[str] = field(default_factory=lambda: ["."])
    read_roots_extra: list[str] = field(default_factory=list)
    write_roots_extra: list[str] = field(default_factory=list)
    #: Read-only coreutils that may run without a prompt. Write targets are still
    #: governed by the fs capability check, so `cat ../../etc/passwd` still asks.
    allowed_binaries: list[str] = field(
        default_factory=lambda: [
            "ls", "dir", "pwd", "cat", "head", "tail", "wc", "grep", "rg", "file",
            "stat", "du", "tree", "sort", "uniq", "cut", "tr", "diff", "echo", "which",
        ]
    )
    network_hosts: list[str] = field(default_factory=list)
    persist_grants: bool = False
    grants_path: Path = Path("~/.vela/grants.json")

    def __post_init__(self) -> None:
        self.grants_path = self.grants_path.expanduser()


@dataclass(slots=True)
class HooksConfig:
    """Audit and guard hooks plus the shared failure policy."""
    audit_enabled: bool = True
    audit_path: Path = Path("~/.vela/audit/audit.jsonl")
    guard_enabled: bool = True
    timeout_s: float = 5.0
    fail_closed: bool = False
    extra_modules: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.audit_path = self.audit_path.expanduser()


@dataclass(slots=True)
class CompactionConfig:
    """When to compact and how much tool output to keep."""
    auto_threshold: float = 0.0  # 0 disables automatic compaction
    keep_recent_turns: int = 4
    tool_result_limit: int = 8000
    tool_result_keep: int = 3000
    summary_model: str | None = None


@dataclass(slots=True)
class TraceConfig:
    """What the per-run JSONL trace records."""
    enabled: bool = True
    include_llm_payload: bool = False
    include_tokens: bool = False
    fsync: bool = False


@dataclass(slots=True)
class SessionConfig:
    """Session presentation and retention settings."""
    title_max_chars: int = 60
    request_retention_days: int = 0  # 0 keeps sessions forever


@dataclass(slots=True)
class Config:
    """The whole configuration tree; loading and validation live in loader.py."""
    paths: PathsConfig = field(default_factory=PathsConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    subagent: SubagentConfig = field(default_factory=SubagentConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tokens: TokensConfig = field(default_factory=TokensConfig)
    permissions: PermissionsConfig = field(default_factory=PermissionsConfig)
    hooks: HooksConfig = field(default_factory=HooksConfig)
    compaction: CompactionConfig = field(default_factory=CompactionConfig)
    trace: TraceConfig = field(default_factory=TraceConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    #: Where the config was loaded from, for ``vela doctor`` output.
    sources: list[str] = field(default_factory=list)

    def ensure_directories(self) -> None:
        """Create runtime directories.

        Every path goes through ``expanduser()`` here rather than trusting the
        caller: a ``Config`` built directly (not via ``load_config``) still holds
        the literal ``~/.vela/...`` defaults, and ``mkdir`` on that string creates
        a real directory named ``~`` next to the process working directory.
        """
        self.paths.ensure()
        self.hooks.audit_path.expanduser().parent.mkdir(parents=True, exist_ok=True)
        self.permissions.grants_path.expanduser().parent.mkdir(parents=True, exist_ok=True)
