"""Сборка standalone-версии RL Vision через PyInstaller.

Использование:
    python scripts/build_exe.py            # onedir + zip-архив
    python scripts/build_exe.py --onefile  # единый .exe (медленный старт)

На Windows получается dist/rlvision/rlvision.exe (и dist/rlvision-windows.zip).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "rlvision" / "weights" / "rlvision.pt"


def _require_weights() -> None:
    if not WEIGHTS.is_file():
        raise SystemExit(f"Не найден файл весов: {WEIGHTS}\nСначала обучите модель: python -m rlvision.train")


def _zip_dir(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(src.parent))


def build(onefile: bool = False, clean: bool = True) -> Path:
    _require_weights()
    try:
        import PyInstaller  # noqa: F401
    except ImportError as exc:
        raise SystemExit("PyInstaller не установлен: pip install pyinstaller") from exc

    if onefile:
        cmd = [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", "--onefile", "--name", "rlvision",
            "--add-data", f"{WEIGHTS}{os.pathsep}rlvision/weights",
            "--collect-submodules", "mss",
            "--exclude-module", "tkinter",
            "--exclude-module", "matplotlib",
            "--exclude-module", "scipy",
            "--exclude-module", "PIL",
            str(ROOT / "exe_entry.py"),
        ]
    else:
        cmd = [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", *(["--clean"] if clean else []),
            str(ROOT / "rlvision.spec"),
        ]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    dist = ROOT / "dist"
    if onefile:
        suffix = ".exe" if os.name == "nt" else ""
        exe_path = dist / f"rlvision{suffix}"
        archive = dist / ("rlvision-windows-onefile.zip" if os.name == "nt" else "rlvision-linux-onefile.zip")
        if not exe_path.is_file():
            raise SystemExit(f"Ожидался файл {exe_path}, но его нет")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.write(exe_path, exe_path.name)
        print(f"Готово: {exe_path}\nАрхив: {archive}")
        return archive

    bundle_dir = dist / "rlvision"
    exe_name = "rlvision.exe" if os.name == "nt" else "rlvision"
    if not (bundle_dir / exe_name).is_file():
        raise SystemExit(f"Сборка не создала {bundle_dir / exe_name}")
    archive = dist / ("rlvision-windows.zip" if os.name == "nt" else "rlvision-linux.zip")
    _zip_dir(bundle_dir, archive)
    print(f"Готово: {bundle_dir / exe_name}\nАрхив: {archive}")
    return archive


def main() -> int:
    p = argparse.ArgumentParser(description="Сборка EXE для RL Vision")
    p.add_argument("--onefile", action="store_true", help="собрать единый исполняемый файл")
    p.add_argument("--no-clean", action="store_true")
    args = p.parse_args()
    archive = build(onefile=args.onefile, clean=not args.no_clean)
    size_mb = archive.stat().st_size / (1024 * 1024)
    print(f"Размер архива: {size_mb:.1f} МБ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
