"""Shared fixtures.

Every test runs against a throwaway ``VELA_HOME``; nothing touches the real
``~/.vela`` directory.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from vela.config.loader import load_config
from vela.config.models import Config


@pytest.fixture
def home(tmp_path: Path) -> Path:
    directory = tmp_path / "vela-home"
    directory.mkdir()
    return directory


@pytest.fixture
def config(home: Path, tmp_path: Path) -> Config:
    return load_config(env={"VELA_HOME": str(home)}, cwd=tmp_path, read_dotenv=False)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """Environment with every provider credential removed."""
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "VELA_CONFIG", "VELA_LLM__PROVIDER"):
        monkeypatch.delenv(key, raising=False)
    yield monkeypatch
