"""Layered configuration: precedence, strict key validation, env overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from vela.config.loader import apply_env, apply_toml, load_config, parse_dotenv
from vela.config.models import Config
from vela.errors import ConfigError


def test_defaults_are_conservative(tmp_path: Path) -> None:
    config = load_config(env={}, cwd=tmp_path, read_dotenv=False)
    assert config.agent.parallel_tools == "auto"
    assert config.agent.max_tool_concurrency >= 2
    assert config.tokens.backend == "auto"
    assert config.permissions.mode == "interactive"
    assert config.llm.provider == "anthropic"


def test_toml_layers_apply_in_order(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.toml").write_text("[agent]\nmax_steps = 7\n", encoding="utf-8")
    project = tmp_path / ".vela"
    project.mkdir()
    (project / "config.toml").write_text("[agent]\nmax_steps = 9\n", encoding="utf-8")

    config = load_config(env={"VELA_HOME": str(home)}, cwd=tmp_path, read_dotenv=False)
    assert config.agent.max_steps == 9
    assert len(config.sources) == 2


def test_explicit_config_replaces_default_layers(tmp_path: Path) -> None:
    explicit = tmp_path / "custom.toml"
    explicit.write_text("[agent]\nmax_steps = 3\n", encoding="utf-8")
    (tmp_path / ".vela").mkdir()
    (tmp_path / ".vela" / "config.toml").write_text("[agent]\nmax_steps = 99\n", encoding="utf-8")

    config = load_config(
        explicit=explicit, env={}, cwd=tmp_path, read_dotenv=False
    )
    assert config.agent.max_steps == 3


def test_env_overrides_toml(tmp_path: Path) -> None:
    (tmp_path / ".vela").mkdir()
    (tmp_path / ".vela" / "config.toml").write_text(
        "[agent]\nmax_steps = 5\nparallel_tools = 'off'\n", encoding="utf-8"
    )
    config = load_config(
        env={"VELA_AGENT__MAX_STEPS": "11", "VELA_AGENT__PARALLEL_TOOLS": "auto"},
        cwd=tmp_path,
        read_dotenv=False,
    )
    assert config.agent.max_steps == 11
    assert config.agent.parallel_tools == "auto"


def test_unknown_top_level_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown top-level keys"):
        apply_toml(Config(), {"agnet": {}}, source="test")


def test_unknown_section_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match=r"unknown keys in \[agent\]"):
        apply_toml(Config(), {"agent": {"max_step": 3}}, source="test")


def test_type_errors_name_the_key() -> None:
    with pytest.raises(ConfigError) as exc_info:
        apply_toml(Config(), {"agent": {"max_steps": "many"}}, source="test")
    assert exc_info.value.key == "agent.max_steps"


def test_unknown_model_requires_explicit_context_window() -> None:
    with pytest.raises(ConfigError, match="context_window"):
        apply_toml(
            Config(), {"llm": {"models": {"my-model": {"provider": "openai"}}}}, source="test"
        )


def test_model_override_is_accepted() -> None:
    config = Config()
    apply_toml(
        config,
        {"llm": {"models": {"my-model": {"provider": "openai", "context_window": 32000}}}},
        source="test",
    )
    assert config.llm.models["my-model"].context_window == 32000


def test_provider_registration_via_toml() -> None:
    config = Config()
    apply_toml(
        config,
        {
            "llm": {
                "provider": "deepseek",
                "providers": {
                    "deepseek": {
                        "kind": "openai",
                        "base_url": "https://api.deepseek.com/v1",
                        "api_key_env": "DEEPSEEK_API_KEY",
                    }
                },
            }
        },
        source="test",
    )
    assert config.llm.provider == "deepseek"
    assert config.llm.providers["deepseek"].base_url == "https://api.deepseek.com/v1"


def test_provider_env_override() -> None:
    config = Config()
    apply_env(
        config,
        {"VELA_LLM__PROVIDERS__MOCK__KIND": "mock", "VELA_LLM__PROVIDERS__MOCK__BASE_URL": "x"},
    )
    assert config.llm.providers["mock"].kind == "mock"


def test_openai_provider_requires_base_url() -> None:
    with pytest.raises(ConfigError, match="base_url"):
        apply_toml(
            Config(), {"llm": {"providers": {"x": {"kind": "openai"}}}}, source="test"
        )


def test_dotenv_parsing(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "# comment\n"
        "export VELA_AGENT__MAX_STEPS=12\n"
        'VELA_LLM__DEFAULT_MODEL="gpt-4o"\n'
        "VELA_TOKENS__BACKEND=heuristic  # inline comment\n",
        encoding="utf-8",
    )
    values = parse_dotenv(path)
    assert values["VELA_AGENT__MAX_STEPS"] == "12"
    assert values["VELA_LLM__DEFAULT_MODEL"] == "gpt-4o"
    assert values["VELA_TOKENS__BACKEND"] == "heuristic"


def test_dotenv_values_lose_to_process_env(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("VELA_AGENT__MAX_STEPS=4\n", encoding="utf-8")
    config = load_config(
        env={"VELA_AGENT__MAX_STEPS": "21"}, cwd=tmp_path, read_dotenv=True
    )
    assert config.agent.max_steps == 21


def test_boolean_coercion_accepts_env_spellings() -> None:
    config = Config()
    apply_env(config, {"VELA_TRACE__ENABLED": "no", "VELA_HOOKS__FAIL_CLOSED": "1"})
    assert config.trace.enabled is False
    assert config.hooks.fail_closed is True


def test_invalid_choice_is_rejected() -> None:
    with pytest.raises(ConfigError, match="parallel_tools"):
        apply_toml(Config(), {"agent": {"parallel_tools": "maybe"}}, source="test")


def test_home_expands_user(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    apply_env(config, {"VELA_HOME": "~/custom-vela"})
    assert not str(config.paths.home).startswith("~")
    assert config.paths.index_path.name == "sessions.db"
