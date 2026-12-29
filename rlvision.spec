# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller-спецификация RL Vision (onedir-сборка).

Используется через scripts/build_exe.py или напрямую:
    pyinstaller rlvision.spec --noconfirm --clean
"""

from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve()  # noqa: F821 - задаётся PyInstaller
ICON = ROOT / "assets" / "icon.ico"
# На Linux PyInstaller пытается конвертировать .ico через Pillow — не даём ему это делать.
ICON_ARG = str(ICON) if (ICON.is_file() and sys.platform == "win32") else None

hiddenimports = collect_submodules("mss")

a = Analysis(  # noqa: F821
    [str(ROOT / "exe_entry.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[(str(ROOT / "rlvision" / "weights" / "rlvision.pt"), "rlvision/weights")],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter", "matplotlib", "scipy", "pandas", "PIL", "IPython",
        "pytest", "notebook", "jupyter", "torchvision", "torchaudio",
        "PyQt5", "PySide2", "PySide6", "wx",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="rlvision",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon=ICON_ARG,
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="rlvision",
)
