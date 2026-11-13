"""``python -m vela`` entry point."""

from __future__ import annotations


def _run() -> int:
    from vela.cli.main import main

    return main()


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(_run())
