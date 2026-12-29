"""Точка входа для сборки исполняемого файла (PyInstaller).

При запуске exe без аргументов открывает режим реального времени ``see``.
"""

from __future__ import annotations

import os
import sys


def main() -> int:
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
        try:
            if sys.stdin is not None and sys.stdin.isatty():
                input("Нажмите Enter для выхода...")
        except Exception:
            pass
    return code


if __name__ == "__main__":
    raise SystemExit(main())
