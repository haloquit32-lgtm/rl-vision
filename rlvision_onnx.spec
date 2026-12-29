# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller-спецификация RL Vision в облегчённой сборке (ONNX Runtime, БЕЗ torch).

Используется через ``python scripts/build_exe.py --backend onnx`` или напрямую:
    pyinstaller rlvision_onnx.spec --noconfirm --clean

Ожидает рядом с exe веса ``rlvision/weights/rlvision.onnx`` (экспорт:
``python scripts/export_onnx.py``), а также веса .pt оговариваются отдельно,
authoritative справка о модели хранится не в exe, а в репозитории.
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve()  # noqa: F821 - задаётся PyInstaller
ICON = ROOT / "assets" / "icon.ico"
ICON_ARG = str(ICON) if (ICON.is_file() and sys.platform == "win32") else None

ONNX_WEIGHTS = ROOT / "rlvision" / "weights" / "rlvision.onnx"
if not ONNX_WEIGHTS.is_file():
    raise SystemExit("Нет rlvision/weights/rlvision.onnx — выполните: python scripts/export_onnx.py")

hiddenimports = collect_submodules("mss") + [
    "rlvision.onnx_runtime",
    "onnxruntime",
    "onnxruntime.capi._pybind_state",
]

a = Analysis(  # noqa: F821
    [str(ROOT / "exe_entry.py")],
    pathex=[str(ROOT)],
    binaries=[],
    # onnx .pt кладём как rlvision.onnx: путь ищется рядом с пакетом
    datas=[(str(ONNX_WEIGHTS), "rlvision/weights")],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter", "matplotlib", "scipy", "pandas", "PIL", "IPython",
        "pytest", "notebook", "jupyter", "torch", "torchvision", "torchaudio",
        "sympy", "networkx", "onnx", "onnxscript",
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
