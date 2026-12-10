"""Module execution entrypoint for `python3 -m chrome_rect_align`."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from .cli import main

DEFAULT_COMMAND: tuple[str, ...] = ("demo",)


def normalize_argv(argv: Sequence[str] | None) -> list[str]:
    """Normalize explicit argument list or fall back to sys.argv / default demo."""
    if argv is None:
        raw = list(sys.argv[1:])
    else:
        raw = list(argv)
    if not raw:
        return list(DEFAULT_COMMAND)
    return raw


def invoke_module_cli(argv: Sequence[str] | None = None) -> int:
    """Run package CLI with explicit argument list or process sys.argv."""
    effective_args = normalize_argv(argv)
    return main(effective_args)


def _entrypoint() -> None:
    """Execute CLI and propagate exit status to the Python interpreter."""
    try:
        exit_code = invoke_module_cli()
    except KeyboardInterrupt:
        exit_code = 130
    except SystemExit as exc:
        code = exc.code
        exit_code = code if isinstance(code, int) else 1
    sys.exit(exit_code)


if __name__ == "__main__":
    _entrypoint()
