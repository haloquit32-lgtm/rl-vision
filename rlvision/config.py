"""Общие константы и пути проекта."""

from __future__ import annotations

import sys
from pathlib import Path

# --- Классы объектов, которые видит модель -----------------------------------
CLASSES: tuple[str, ...] = ("ball", "car_blue", "car_orange")
NUM_CLASSES: int = len(CLASSES)
BALL, CAR_BLUE, CAR_ORANGE = 0, 1, 2

CLASS_NAMES_RU: dict[int, str] = {
    BALL: "мяч",
    CAR_BLUE: "синяя машина",
    CAR_ORANGE: "оранжевая машина",
}

# --- Геометрия входа сети ----------------------------------------------------
IMG_W: int = 192
IMG_H: int = 108
STRIDE: int = 4
GRID_W: int = IMG_W // STRIDE  # 48
GRID_H: int = IMG_H // STRIDE  # 27

# Выход сети: heatmap (NUM_CLASSES) + размеры w/h (2) + смещения (2)
WH_CHANNEL: int = NUM_CLASSES
OFF_CHANNEL: int = NUM_CLASSES + 2
OUT_CHANNELS: int = NUM_CLASSES + 2 + 2

# Порог уверенности для декодирования heatmap
DEFAULT_CONF_THRESHOLD: float = 0.35
MAX_DETECTIONS_PER_CLASS: int = 10

# Цвета (BGR) для визуализации
COLORS_BGR: dict[int, tuple[int, int, int]] = {
    BALL: (255, 255, 255),
    CAR_BLUE: (255, 120, 0),
    CAR_ORANGE: (0, 140, 255),
}

# --- Пути ---------------------------------------------------------------------
PACKAGE_DIR: Path = Path(__file__).resolve().parent
REPO_DIR: Path = PACKAGE_DIR.parent


def weights_path() -> Path:
    """Путь к весам по умолчанию с учётом запуска из PyInstaller-сборки."""
    base = getattr(sys, "_MEIPASS", None)
    if base:
        candidate = Path(base) / "rlvision" / "weights" / "rlvision.pt"
        if candidate.exists():
            return candidate
    return PACKAGE_DIR / "weights" / "rlvision.pt"


WEIGHTS_PATH: Path = weights_path()


def is_frozen() -> bool:
    """True, если код запущен из собранного exe (PyInstaller)."""
    return bool(getattr(sys, "frozen", False))
