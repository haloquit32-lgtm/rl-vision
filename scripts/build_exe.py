"""Сборка standalone-версии RL Vision через PyInstaller.

Использование:
    python scripts/build_exe.py                    # onedir + zip, движок ONNX (лёгкий: 82 МБ Windows, старт 0.3 с)
    python scripts/build_exe.py --backend torch    # полная сборка с PyTorch (~450 МБ)
    python scripts/build_exe.py --onefile          # единый исполняемый файл

На Windows получается dist/rlvision/rlvision.exe и архив dist/rlvision-windows.zip.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PT = ROOT / "rlvision" / "weights" / "rlvision.pt"
WEIGHTS_ONNX = ROOT / "rlvision" / "weights" / "rlvision.onnx"


def _ensure_utf8_stdio() -> None:
    """Windows-консоль по умолчанию cp1251/cp1252 — без этого падает печать кириллицы."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def _require_weights(backend: str) -> Path:
    if backend == "onnx":
        if not WEIGHTS_ONNX.is_file():
            raise SystemExit(
                f"Не найден файл ONNX-весов: {WEIGHTS_ONNX}\n"
                "Создайте его: python scripts/export_onnx.py")
        return WEIGHTS_ONNX
    if not WEIGHTS_PT.is_file():
        raise SystemExit(
            f"Не найден файл весов: {WEIGHTS_PT}\n"
            "Сначала обучите модель: python -m rlvision.train")
    return WEIGHTS_PT


def _zip_dir(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(src.parent))


def _archive_name(onefile: bool) -> str:
    os_part = "windows" if os.name == "nt" else "linux"
    return f"rlvision-{os_part}{'-onefile' if onefile else ''}.zip"


def build(onefile: bool = False, clean: bool = True, backend: str = "onnx") -> Path:
    weights = _require_weights(backend)
    try:
        import PyInstaller  # noqa: F401
    except ImportError as exc:
        raise SystemExit("PyInstaller не установлен: pip install pyinstaller") from exc

    if onefile:
        cmd = [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", "--onefile", "--name", "rlvision",
            "--add-data", f"{weights}{os.pathsep}rlvision/weights",
            "--collect-submodules", "mss",
            "--exclude-module", "tkinter",
            "--exclude-module", "matplotlib",
            "--exclude-module", "scipy",
            "--exclude-module", "PIL",
            "--exclude-module", "torch",
            "--exclude-module", "torchvision",
            "--exclude-module", "torchaudio",
            str(ROOT / "exe_entry.py"),
        ]
    else:
        spec = ROOT / ("rlvision_onnx.spec" if backend == "onnx" else "rlvision.spec")
        cmd = [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", *(["--clean"] if clean else []),
            str(spec),
        ]
    print("$", " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    subprocess.run(cmd, cwd=str(ROOT), check=True, env=env)

    dist = ROOT / "dist"
    archive = dist / _archive_name(onefile)
    if onefile:
        exe_path = dist / ("rlvision.exe" if os.name == "nt" else "rlvision")
        if not exe_path.is_file():
            raise SystemExit(f"Ожидался файл {exe_path}, но его нет")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.write(exe_path, exe_path.name)
        print(f"Готово: {exe_path}")
    else:
        bundle_dir = dist / "rlvision"
        exe_name = "rlvision.exe" if os.name == "nt" else "rlvision"
        if not (bundle_dir / exe_name).is_file():
            raise SystemExit(f"Сборка не создала {bundle_dir / exe_name}")
        _zip_dir(bundle_dir, archive)
        print(f"Готово: {bundle_dir / exe_name}")
    print(f"Архив: {archive}")
    return archive


def main() -> int:
    _ensure_utf8_stdio()
    p = argparse.ArgumentParser(description="Сборка EXE для RL Vision")
    p.add_argument("--onefile", action="store_true", help="собрать единый исполняемый файл")
    p.add_argument("--backend", choices=["onnx", "torch"], default="onnx",
                   help="onnx — лёгкая сборка на onnxruntime (по умолчанию), torch — полная")
    p.add_argument("--no-clean", action="store_true")
    args = p.parse_args()
    archive = build(onefile=args.onefile, clean=not args.no_clean, backend=args.backend)
    size_mb = archive.stat().st_size / (1024 * 1024)
    print(f"Размер архива: {size_mb:.1f} МБ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
