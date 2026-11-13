"""Configuration model and layered loader."""

from __future__ import annotations

from vela.config.loader import apply_env, apply_toml, load_config, parse_dotenv
from vela.config.models import (
    AgentConfig,
    CompactionConfig,
    Config,
    HooksConfig,
    LlmConfig,
    ModelOverride,
    PathsConfig,
    PermissionsConfig,
    ProviderConfig,
    SessionConfig,
    TokensConfig,
    TraceConfig,
)

__all__ = [
    "AgentConfig",
    "CompactionConfig",
    "Config",
    "HooksConfig",
    "LlmConfig",
    "ModelOverride",
    "PathsConfig",
    "PermissionsConfig",
    "ProviderConfig",
    "SessionConfig",
    "TokensConfig",
    "TraceConfig",
    "apply_env",
    "apply_toml",
    "load_config",
    "parse_dotenv",
]
