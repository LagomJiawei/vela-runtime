"""Layered configuration loading.

Precedence (later wins)::

    defaults  ->  ~/.vela/config.toml  ->  ./.vela/config.toml
              ->  .env  ->  VELA_* environment variables

An explicit ``VELA_CONFIG`` (or an ``explicit=`` argument) replaces the two TOML
layers.  Unknown keys are rejected rather than ignored: a typo in
``max_steps`` should not silently leave the agent at its default budget.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from vela.config.models import (
    Config,
    DaemonConfig,
    HooksConfig,
    LlmConfig,
    McpConfig,
    McpServerConfig,
    ModelOverride,
    PathsConfig,
    PermissionsConfig,
    ProviderConfig,
)
from vela.errors import ConfigError

Coercer = Callable[[Any, str], Any]


# --------------------------------------------------------------------------- #
# Coercion helpers
# --------------------------------------------------------------------------- #


def _as_str(value: Any, key: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{key} must be a string, got {type(value).__name__}", key=key)
    return value


def _as_bool(value: Any, key: str) -> bool:
    """Accept TOML booleans and the usual textual forms."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
    raise ConfigError(f"{key} must be a boolean, got {value!r}", key=key)


def _as_int(minimum: int | None = None) -> Coercer:
    def coerce(value: Any, key: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{key} must be an integer, got {value!r}", key=key)
        if minimum is not None and value < minimum:
            raise ConfigError(f"{key} must be >= {minimum}, got {value}", key=key)
        return value

    return coerce


def _as_float(minimum: float | None = None, maximum: float | None = None) -> Coercer:
    def coerce(value: Any, key: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{key} must be a number, got {value!r}", key=key)
        result = float(value)
        if minimum is not None and result < minimum:
            raise ConfigError(f"{key} must be >= {minimum}, got {result}", key=key)
        if maximum is not None and result > maximum:
            raise ConfigError(f"{key} must be <= {maximum}, got {result}", key=key)
        return result

    return coerce


def _as_choice(*choices: str) -> Coercer:
    """Restrict a value to a fixed set, lower-cased."""
    allowed = frozenset(choices)

    def coerce(value: Any, key: str) -> str:
        text = _as_str(value, key).strip().lower()
        if text not in allowed:
            joined = " | ".join(sorted(allowed))
            raise ConfigError(f"{key} must be one of {joined}, got {value!r}", key=key)
        return text

    return coerce


def _as_str_list(value: Any, key: str) -> list[str]:
    """Accept either a comma-separated string or an array."""
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    raise ConfigError(f"{key} must be a string or an array of strings", key=key)


def _as_path(value: Any, key: str) -> Path:
    return Path(_as_str(value, key)).expanduser()


# --------------------------------------------------------------------------- #
# Section schemas
# --------------------------------------------------------------------------- #

_AGENT_SCHEMA: dict[str, Coercer] = {
    "max_steps": _as_int(1),
    "parallel_tools": _as_choice("auto", "off"),
    "max_tool_concurrency": _as_int(1),
    "tool_timeout_s": _as_float(0.1),
    "tool_retries": _as_int(0),
    "retry_backoff_s": _as_float(0.0),
}

_SUBAGENT_SCHEMA: dict[str, Coercer] = {
    "enabled": _as_bool,
    "max_depth": _as_int(0),
    "max_steps": _as_int(1),
    "max_parallel": _as_int(1),
}

_MCP_SCHEMA: dict[str, Coercer] = {
    "enabled": _as_bool,
    "tool_prefix": _as_str,
    "strict": _as_bool,
}

_MCP_SERVER_SCHEMA: dict[str, Coercer] = {
    "command": _as_str,
    "args": _as_str_list,
    "cwd": _as_str,
    "timeout_s": _as_float(0.1),
    "enabled": _as_bool,
}

_DAEMON_SCHEMA: dict[str, Coercer] = {
    "host": _as_str,
    "port": _as_int(0),
    "max_concurrent_runs": _as_int(1),
    "shutdown_grace_s": _as_float(0.0),
    "state_path": _as_path,
}

_TOKENS_SCHEMA: dict[str, Coercer] = {
    "backend": _as_choice("auto", "tiktoken", "heuristic"),
    "encoding": _as_str,
    "cache_dir": _as_path,
    "fallback_cjk_tokens_per_char": _as_float(0.1, 3.0),
    "fallback_ascii_chars_per_token": _as_float(1.0, 10.0),
}

_PERMISSIONS_SCHEMA: dict[str, Coercer] = {
    "mode": _as_choice("interactive", "deny", "allow"),
    "timeout_s": _as_float(0.0),
    "workspace_roots": _as_str_list,
    "read_roots_extra": _as_str_list,
    "write_roots_extra": _as_str_list,
    "allowed_binaries": _as_str_list,
    "network_hosts": _as_str_list,
    "persist_grants": _as_bool,
    "grants_path": _as_path,
}

_HOOKS_SCHEMA: dict[str, Coercer] = {
    "audit_enabled": _as_bool,
    "audit_path": _as_path,
    "guard_enabled": _as_bool,
    "timeout_s": _as_float(0.0),
    "fail_closed": _as_bool,
    "extra_modules": _as_str_list,
}

_COMPACTION_SCHEMA: dict[str, Coercer] = {
    "auto_threshold": _as_float(0.0, 1.0),
    "keep_recent_turns": _as_int(0),
    "tool_result_limit": _as_int(1),
    "tool_result_keep": _as_int(1),
    "summary_model": _as_str,
}

_TRACE_SCHEMA: dict[str, Coercer] = {
    "enabled": _as_bool,
    "include_llm_payload": _as_bool,
    "include_tokens": _as_bool,
    "fsync": _as_bool,
}

_SESSION_SCHEMA: dict[str, Coercer] = {
    "title_max_chars": _as_int(1),
    "request_retention_days": _as_int(0),
}

_PATHS_SCHEMA: dict[str, Coercer] = {"home": _as_path}

_LLM_SCHEMA: dict[str, Coercer] = {
    "provider": _as_str,
    "default_model": _as_str,
    "max_output_tokens": _as_int(1),
    "temperature": _as_float(0.0, 2.0),
    "stream": _as_bool,
}

_PROVIDER_SCHEMA: dict[str, Coercer] = {
    "kind": _as_choice("anthropic", "openai", "mock"),
    "base_url": _as_str,
    "api_key_env": _as_str,
    "default_model": _as_str,
    "timeout_s": _as_float(0.1),
}

#: Maps a TOML section name to (target attribute, coercion schema).
_SECTIONS: dict[str, tuple[str, dict[str, Coercer]]] = {
    "agent": ("agent", _AGENT_SCHEMA),
    "subagent": ("subagent", _SUBAGENT_SCHEMA),
    "mcp": ("mcp", _MCP_SCHEMA),
    "daemon": ("daemon", _DAEMON_SCHEMA),
    "tokens": ("tokens", _TOKENS_SCHEMA),
    "permissions": ("permissions", _PERMISSIONS_SCHEMA),
    "hooks": ("hooks", _HOOKS_SCHEMA),
    "compaction": ("compaction", _COMPACTION_SCHEMA),
    "trace": ("trace", _TRACE_SCHEMA),
    "session": ("session", _SESSION_SCHEMA),
    "paths": ("paths", _PATHS_SCHEMA),
    "llm": ("llm", _LLM_SCHEMA),
}

_TOP_LEVEL_KEYS = frozenset(_SECTIONS)


# --------------------------------------------------------------------------- #
# .env parsing (no dependency on python-dotenv)
# --------------------------------------------------------------------------- #


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a dotenv file: ``KEY=value``, optional ``export``, quotes, comments."""
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


# --------------------------------------------------------------------------- #
# TOML application
# --------------------------------------------------------------------------- #


def _apply_schema(
    target: object, data: Mapping[str, Any], section: str, schema: dict[str, Coercer]
) -> None:
    """Coerce one table into a dataclass, rejecting unknown keys."""
    unknown = set(data) - set(schema)
    if unknown:
        raise ConfigError(
            f"unknown keys in [{section}]: {', '.join(sorted(unknown))}", key=section
        )
    for key, value in data.items():
        setattr(target, key, schema[key](value, f"{section}.{key}"))


def _apply_provider(config: LlmConfig, name: str, data: Mapping[str, Any]) -> None:
    """Merge one [llm.providers.*] table and validate its endpoint."""
    key_prefix = f"llm.providers.{name}"
    existing = config.providers.get(name)
    provider = ProviderConfig(name=name) if existing is None else existing
    unknown = set(data) - set(_PROVIDER_SCHEMA)
    if unknown:
        raise ConfigError(
            f"unknown keys in [{key_prefix}]: {', '.join(sorted(unknown))}", key=key_prefix
        )
    for key, value in data.items():
        setattr(provider, key, _PROVIDER_SCHEMA[key](value, f"{key_prefix}.{key}"))
    if provider.kind == "openai" and provider.base_url is None:
        raise ConfigError(
            f"[{key_prefix}] with kind=openai requires base_url", key=f"{key_prefix}.base_url"
        )
    config.providers[name] = provider


def _apply_model(config: LlmConfig, name: str, data: Mapping[str, Any]) -> None:
    """Merge one [llm.models.*] override; a window is mandatory."""
    key_prefix = f"llm.models.{name}"
    unknown = set(data) - {
        "provider",
        "context_window",
        "max_output_tokens",
        "encoding",
        "input_price_per_mtok",
        "output_price_per_mtok",
    }
    if unknown:
        raise ConfigError(
            f"unknown keys in [{key_prefix}]: {', '.join(sorted(unknown))}", key=key_prefix
        )
    override = ModelOverride(
        provider=(
            _as_str(data["provider"], f"{key_prefix}.provider")
            if "provider" in data
            else None
        ),
        context_window=(
            _as_int(1)(data["context_window"], f"{key_prefix}.context_window")
            if "context_window" in data
            else None
        ),
        max_output_tokens=(
            _as_int(1)(data["max_output_tokens"], f"{key_prefix}.max_output_tokens")
            if "max_output_tokens" in data
            else None
        ),
        encoding=(
            _as_str(data["encoding"], f"{key_prefix}.encoding")
            if "encoding" in data
            else None
        ),
        input_price_per_mtok=(
            _as_float(0.0)(data["input_price_per_mtok"], f"{key_prefix}.input_price_per_mtok")
            if "input_price_per_mtok" in data
            else None
        ),
        output_price_per_mtok=(
            _as_float(0.0)(data["output_price_per_mtok"], f"{key_prefix}.output_price_per_mtok")
            if "output_price_per_mtok" in data
            else None
        ),
    )
    if override.context_window is None:
        raise ConfigError(
            f"[{key_prefix}] must declare context_window; unknown models are never guessed",
            key=f"{key_prefix}.context_window",
        )
    config.models[name] = override


def _apply_mcp(config: McpConfig, payload: Mapping[str, Any]) -> None:
    """Merge [mcp] and its servers, validating each command."""
    key_prefix = "mcp"
    unknown = set(payload) - set(_MCP_SCHEMA) - {"servers"}
    if unknown:
        raise ConfigError(
            f"unknown keys in [mcp]: {', '.join(sorted(unknown))}", key=key_prefix
        )
    flat = {key: value for key, value in payload.items() if key != "servers"}
    _apply_schema(config, flat, key_prefix, _MCP_SCHEMA)

    servers = payload.get("servers") or {}
    if not isinstance(servers, Mapping):
        raise ConfigError("[mcp.servers] must be a table", key="mcp.servers")
    for name, data in servers.items():
        if not isinstance(data, Mapping):
            raise ConfigError(f"[mcp.servers.{name}] must be a table", key="mcp.servers")
        unknown = set(data) - set(_MCP_SERVER_SCHEMA) - {"env"}
        if unknown:
            raise ConfigError(
                f"unknown keys in [mcp.servers.{name}]: {', '.join(sorted(unknown))}",
                key=f"mcp.servers.{name}",
            )
        server = McpServerConfig(name=str(name))
        for key, value in data.items():
            if key == "env":
                if not isinstance(value, Mapping) or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in value.items()
                ):
                    raise ConfigError(
                        f"[mcp.servers.{name}.env] must be a table of strings",
                        key=f"mcp.servers.{name}.env",
                    )
                server.env = {str(k): str(v) for k, v in value.items()}
                continue
            setattr(
                server,
                key,
                _MCP_SERVER_SCHEMA[key](value, f"mcp.servers.{name}.{key}"),
            )
        if server.enabled and not server.command.strip():
            raise ConfigError(
                f"[mcp.servers.{name}] requires command", key=f"mcp.servers.{name}.command"
            )
        config.servers[str(name)] = server


def apply_toml(config: Config, data: Mapping[str, Any], *, source: str) -> None:
    """Merge one parsed TOML document into ``config`` in place."""
    unknown = set(data) - _TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(
            f"unknown top-level keys in {source}: {', '.join(sorted(unknown))}",
            key="config",
        )

    for section, (attribute, schema) in _SECTIONS.items():
        if section not in data:
            continue
        payload = data[section]
        if not isinstance(payload, Mapping):
            raise ConfigError(f"[{section}] in {source} must be a table", key=section)
        target = getattr(config, attribute)

        if section == "llm":
            extra = set(payload) - set(_LLM_SCHEMA)
            nested = {"providers", "models"}
            if extra - nested:
                raise ConfigError(
                    f"unknown keys in [llm]: {', '.join(sorted(extra - nested))}",
                    key="llm",
                )
            flat = {k: v for k, v in payload.items() if k not in nested}
            _apply_schema(target, flat, "llm", _LLM_SCHEMA)
            for name, provider_data in (payload.get("providers") or {}).items():
                if not isinstance(provider_data, Mapping):
                    raise ConfigError(
                        f"[llm.providers.{name}] must be a table", key="llm.providers"
                    )
                _apply_provider(target, str(name), provider_data)
            for name, model_data in (payload.get("models") or {}).items():
                if not isinstance(model_data, Mapping):
                    raise ConfigError(f"[llm.models.{name}] must be a table", key="llm.models")
                _apply_model(target, str(name), model_data)
            continue

        if section == "mcp":
            assert isinstance(target, McpConfig)
            _apply_mcp(target, payload)
            continue

        _apply_schema(target, payload, section, schema)
        if section == "paths":
            assert isinstance(target, PathsConfig)
            target.__post_init__()


# --------------------------------------------------------------------------- #
# Environment overrides
# --------------------------------------------------------------------------- #

_ENV_SIMPLE: dict[str, tuple[str, dict[str, Coercer]]] = {
    "AGENT": ("agent", _AGENT_SCHEMA),
    "SUBAGENT": ("subagent", _SUBAGENT_SCHEMA),
    "MCP": ("mcp", _MCP_SCHEMA),
    "DAEMON": ("daemon", _DAEMON_SCHEMA),
    "TOKENS": ("tokens", _TOKENS_SCHEMA),
    "PERMISSIONS": ("permissions", _PERMISSIONS_SCHEMA),
    "HOOKS": ("hooks", _HOOKS_SCHEMA),
    "COMPACTION": ("compaction", _COMPACTION_SCHEMA),
    "TRACE": ("trace", _TRACE_SCHEMA),
    "SESSION": ("session", _SESSION_SCHEMA),
    "LLM": ("llm", _LLM_SCHEMA),
}


def _coerce_env_scalar(current: object, raw: str, key: str) -> object:
    """Convert an environment string to the type the target field expects.

    Environment variables are always strings, so the declared field type drives
    the conversion.  This keeps ``VELA_AGENT__MAX_STEPS=11`` working while a
    genuinely malformed value still produces a pointed error.
    """
    text = raw.strip()
    if isinstance(current, bool):
        return raw
    if isinstance(current, int):
        try:
            return int(text)
        except ValueError as exc:
            raise ConfigError(f"{key} must be an integer, got {raw!r}", key=key) from exc
    if isinstance(current, float):
        try:
            return float(text)
        except ValueError as exc:
            raise ConfigError(f"{key} must be a number, got {raw!r}", key=key) from exc
    if current is None:
        try:
            return float(text)
        except ValueError:
            return raw
    return raw


def apply_env(config: Config, env: Mapping[str, str]) -> None:
    """Apply ``VELA_<SECTION>__<KEY>`` overrides."""
    if "VELA_HOME" in env and env["VELA_HOME"].strip():
        config.paths = PathsConfig(home=Path(env["VELA_HOME"].strip()).expanduser())

    for raw_key, raw_value in env.items():
        if not raw_key.startswith("VELA_") or raw_key == "VELA_HOME":
            continue
        body = raw_key[len("VELA_") :]
        if "__" not in body:
            continue
        section_name, _, key_body = body.partition("__")
        section_name = section_name.lower()

        if section_name == "llm" and key_body.lower().startswith("providers__"):
            _, provider_name, field_name = key_body.split("__", 2)
            provider_name = provider_name.lower()
            field_name = field_name.lower()
            provider = config.llm.providers.get(provider_name) or ProviderConfig(
                name=provider_name
            )
            if field_name == "headers":
                raise ConfigError(
                    "provider headers cannot be set via environment", key=raw_key
                )
            if field_name not in _PROVIDER_SCHEMA:
                raise ConfigError(f"unknown provider field {field_name!r}", key=raw_key)
            setattr(
                provider,
                field_name,
                _PROVIDER_SCHEMA[field_name](
                    _coerce_env_scalar(getattr(provider, field_name, None), raw_value, raw_key),
                    raw_key,
                ),
            )
            config.llm.providers[provider_name] = provider
            continue

        entry = _ENV_SIMPLE.get(section_name.upper())
        if entry is None:
            continue
        _, schema = entry
        key = key_body.lower()
        if key not in schema:
            raise ConfigError(f"unknown config key {raw_key}", key=raw_key)
        target = getattr(config, entry[0])
        current = getattr(target, key, None)
        converted = _coerce_env_scalar(current, raw_value, raw_key)
        try:
            setattr(target, key, schema[key](converted, raw_key))
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{raw_key} has an invalid value: {exc}", key=raw_key) from exc
        if entry[0] == "paths":
            assert isinstance(target, PathsConfig)
            target.__post_init__()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            parsed = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"cannot parse {path}: {exc}", key=str(path)) from exc
    return parsed


def _resolve_derived_paths(config: Config) -> None:
    """Point default audit/grant paths at ``paths.home``.

    ``HooksConfig`` and ``PermissionsConfig`` cannot see ``PathsConfig`` from
    their own defaults, so a naive default of ``~/.vela/...`` would ignore
    ``VELA_HOME`` and leak state (audit logs, grants) outside the configured home.
    An explicitly configured path is left untouched.
    """
    default_audit = HooksConfig().audit_path
    if config.hooks.audit_path == default_audit:
        config.hooks.audit_path = config.paths.home / "audit" / "audit.jsonl"

    default_grants = PermissionsConfig().grants_path
    if config.permissions.grants_path == default_grants:
        config.permissions.grants_path = config.paths.home / "grants.json"

    default_daemon_state = DaemonConfig().state_path
    if config.daemon.state_path == default_daemon_state:
        config.daemon.state_path = config.paths.home / "daemon.json"


def load_config(
    *,
    explicit: str | Path | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    read_dotenv: bool = True,
) -> Config:
    """Build a :class:`Config` from defaults, TOML files, dotenv and environment."""
    working_dir = (cwd or Path.cwd()).resolve()
    environment = dict(os.environ if env is None else env)

    if read_dotenv:
        for candidate in (working_dir / ".env",):
            for key, value in parse_dotenv(candidate).items():
                environment.setdefault(key, value)

    config = Config()
    config.sources = []

    explicit_path = explicit or environment.get("VELA_CONFIG")
    if explicit_path:
        path = Path(explicit_path).expanduser()
        if not path.is_absolute():
            path = working_dir / path
        if not path.exists():
            raise ConfigError(f"config file not found: {path}", key="VELA_CONFIG")
        paths_to_read = [path]
    else:
        home = Path(environment.get("VELA_HOME", "~/.vela")).expanduser()
        home = home if home.is_absolute() else working_dir / home
        paths_to_read = [home / "config.toml", working_dir / ".vela" / "config.toml"]

    for path in paths_to_read:
        if not path.exists():
            continue
        apply_toml(config, _load_toml(path), source=str(path))
        config.sources.append(str(path))

    apply_env(config, environment)
    _resolve_derived_paths(config)
    return config
