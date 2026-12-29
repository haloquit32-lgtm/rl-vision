"""Захват экрана (игрового окна) для инференса в реальном времени."""

from __future__ import annotations

import sys
from typing import Any

import cv2
import numpy as np

from rlvision.config import IMG_H, IMG_W


def parse_region(value: str | None) -> dict[str, int] | None:
    """Разобрать строку ``"x,y,w,h"`` в словарь региона для mss."""
    if not value:
        return None
    parts = [p.strip() for p in value.replace(" ", ",").split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError("Регион должен иметь вид x,y,width,height")
    x, y, w, h = (int(float(p)) for p in parts)
    if w <= 0 or h <= 0:
        raise ValueError("Ширина и высота региона должны быть положительными")
    return {"left": x, "top": y, "width": w, "height": h}


def find_window_region(title_substr: str = "Rocket League") -> dict[str, int] | None:
    """Найти клиентскую область окна по подстроке заголовка (только Windows).

    Возвращает словарь ``{'left', 'top', 'width', 'height'}`` или None.
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        try:  # корректные координаты при масштабировании экрана (DPI)
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass

        found: list[int] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_proc(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if title_substr.lower() in buf.value.lower():
                found.append(hwnd)
                return False
            return True

        user32.EnumWindows(_enum_proc, 0)
        if not found:
            return None
        hwnd = found[0]
        rect = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        point = wintypes.POINT(0, 0)
        if not user32.ClientToScreen(hwnd, ctypes.byref(point)):
            return None
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if width <= 0 or height <= 0:
            return None
        return {"left": int(point.x), "top": int(point.y), "width": int(width), "height": int(height)}
    except Exception:
        return None


class ScreenCapture:
    """Захват области экрана через ``mss`` (BGR-кадры numpy).

    Использование::

        with ScreenCapture(region={"left": 100, "top": 100, "width": 1280, "height": 720}) as cap:
            frame = cap.grab()
    """

    def __init__(self, region: dict[str, int] | None = None, monitor: int = 1) -> None:
        self.region = region
        self.monitor = int(monitor)
        self._sct: Any = None

    def _ensure(self) -> Any:
        if self._sct is None:
            try:
                import mss  # type: ignore
            except ImportError as exc:  # pragma: no cover - зависит от окружения
                raise RuntimeError("Для захвата экрана установите пакет mss: pip install mss") from exc
            self._sct = mss.mss()
        return self._sct

    def grab(self) -> np.ndarray:
        """Сделать снимок области и вернуть BGR-кадр (H, W, 3) uint8."""
        sct = self._ensure()
        if self.region is None:
            monitors = sct.monitors
            index = min(max(1, self.monitor), len(monitors) - 1)
            area = monitors[index]
        else:
            area = self.region
        raw = sct.grab(area)
        frame = np.asarray(raw)[:, :, :3]  # BGRA -> BGR
        return np.ascontiguousarray(frame)

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None

    def __enter__(self) -> "ScreenCapture":
        self._ensure()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def fit_16_9(frame_bgr: np.ndarray) -> np.ndarray:
    """Обрезать/дополнить кадр до соотношения 16:9 (полезно для произвольных окон)."""
    h, w = frame_bgr.shape[:2]
    target = 16.0 / 9.0
    current = w / float(h)
    if abs(current - target) < 1e-3:
        return frame_bgr
    if current > target:  # слишком широкий — обрезаем по бокам
        new_w = int(round(h * target))
        x0 = (w - new_w) // 2
        return frame_bgr[:, x0:x0 + new_w]
    new_h = int(round(w / target))
    y0 = (h - new_h) // 2
    return frame_bgr[y0:y0 + new_h]


def resize_max(frame_bgr: np.ndarray, max_width: int) -> np.ndarray:
    """Уменьшить кадр до ``max_width`` по ширине, сохраняя пропорции (если больше)."""
    h, w = frame_bgr.shape[:2]
    if w <= max_width:
        return frame_bgr
    scale = max_width / float(w)
    return cv2.resize(frame_bgr, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def synthetic_frame(width: int = IMG_W, height: int = IMG_H, seed: int | None = None) -> np.ndarray:
    """Быстрый синтетический кадр (для демо/самотестов без игры)."""
    from rlvision.synth import SynthRenderer

    rng = np.random.default_rng(seed)
    return SynthRenderer(width, height).render(rng).image
