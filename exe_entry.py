"""Точка входа для сборки исполняемого файла (PyInstaller).

При запуске exe без аргументов открывает режим реального времени ``see``.
"""

from __future__ import annotations

import contextlib
import os
import sys


def _fix_stdio() -> None:
    """В frozen-сборке на Windows консоль может быть cp1251 — не даём упасть на кириллице."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def main() -> int:
    _fix_stdio()
    argv = list(sys.argv[1:])
    if not argv:
        argv = ["see"]

    from rlvision.cli import main as cli_main

    try:
        code = int(cli_main(argv) or 0)
    except SystemExit as exc:  # argparse: --help/--version
        code = int(exc.code or 0)
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr)
        code = 1

    if code != 0 and os.name == "nt":
        with contextlib.suppress(Exception):
            if sys.stdin is not None and sys.stdin.isatty():
                input("Нажмите Enter для выхода...")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
