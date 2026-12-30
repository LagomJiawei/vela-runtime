"""Path derivation: VELA_HOME propagation, tilde expansion, example config."""

from __future__ import annotations

from pathlib import Path

import pytest

from vela.config.loader import load_config
from vela.config.models import Config, HooksConfig, PathsConfig, PermissionsConfig
from vela.errors import ConfigError


def test_audit_path_follows_vela_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config = load_config(env={"VELA_HOME": str(home)}, cwd=tmp_path, read_dotenv=False)
    assert config.hooks.audit_path == home / "audit" / "audit.jsonl"
    assert config.permissions.grants_path == home / "grants.json"


def test_explicit_audit_path_is_preserved(tmp_path: Path) -> None:
    (tmp_path / ".vela").mkdir()
    (tmp_path / ".vela" / "config.toml").write_text(
        "[hooks]\naudit_path = 'custom/audit.jsonl'\n", encoding="utf-8"
    )
    config = load_config(
        env={"VELA_HOME": str(tmp_path / "home")}, cwd=tmp_path, read_dotenv=False
    )
    assert config.hooks.audit_path == Path("custom/audit.jsonl")


def test_env_audit_path_is_preserved(tmp_path: Path) -> None:
    config = load_config(
        env={
            "VELA_HOME": str(tmp_path / "home"),
            "VELA_HOOKS__AUDIT_PATH": str(tmp_path / "elsewhere.jsonl"),
        },
        cwd=tmp_path,
        read_dotenv=False,
    )
    assert config.hooks.audit_path == tmp_path / "elsewhere.jsonl"


def test_shipped_example_config_is_valid() -> None:
    """The documented example must actually load — otherwise the docs lie."""
    example = Path(__file__).resolve().parents[2] / "examples" / "config.toml"
    config = load_config(explicit=example, env={}, read_dotenv=False)
    assert config.llm.providers["deepseek"].base_url == "https://api.deepseek.com/v1"
    assert config.llm.providers["dashscope"].base_url == (
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    assert config.llm.models["internal-model"].context_window == 32768
    assert config.agent.parallel_tools == "auto"
    assert config.tokens.backend == "auto"
    assert config.subagent.max_depth == 2
    assert config.mcp.enabled is False
    assert config.daemon.host == "127.0.0.1"


def test_mcp_and_daemon_sections_parse(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        "\n".join(
            [
                "[mcp]",
                "enabled = true",
                'tool_prefix = "mcp"',
                "",
                "[mcp.servers.demo]",
                'command = "python"',
                'args = ["-m", "demo_server"]',
                'env = { FOO = "bar" }',
                "timeout_s = 12.5",
                "",
                "[daemon]",
                "port = 4321",
                "max_concurrent_runs = 3",
                "",
                "[subagent]",
                "max_depth = 1",
                "max_parallel = 4",
            ]
        ),
        encoding="utf-8",
    )
    config = load_config(explicit=path, env={}, read_dotenv=False)
    server = config.mcp.servers["demo"]
    assert config.mcp.enabled is True
    assert server.command == "python"
    assert server.args == ["-m", "demo_server"]
    assert server.env == {"FOO": "bar"}
    assert server.timeout_s == 12.5
    assert config.daemon.port == 4321
    assert config.daemon.max_concurrent_runs == 3
    assert config.subagent.max_depth == 1
    assert config.subagent.max_parallel == 4


def test_mcp_server_requires_a_command(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[mcp]\nenabled = true\n\n[mcp.servers.broken]\ntimeout_s = 5\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="requires command"):
        load_config(explicit=path, env={}, read_dotenv=False)


def test_mcp_unknown_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[mcp]\nenabled = true\n\n[mcp.servers.x]\ncommand = "y"\nbogus = 1\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(explicit=path, env={}, read_dotenv=False)


def test_default_paths_never_leave_a_literal_tilde_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: ``mkdir`` on an unexpanded ``~/.vela`` creates ``<cwd>/~``."""
    monkeypatch.chdir(tmp_path)
    assert not str(HooksConfig().audit_path).startswith("~")
    assert not str(PermissionsConfig().grants_path).startswith("~")

    config = Config(
        paths=PathsConfig(home=tmp_path / "home"),
        hooks=HooksConfig(audit_path=tmp_path / "home" / "audit" / "audit.jsonl"),
        permissions=PermissionsConfig(grants_path=tmp_path / "home" / "grants.json"),
    )
    config.ensure_directories()

    assert (tmp_path / "home" / "audit").is_dir()
    assert not (tmp_path / "~").exists()
