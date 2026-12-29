"""Классический CV-детектор по цвету (HSV). Не требует обучения.

Используется в двух ролях:
    * быстрый «нулевой» бейзлайн для сравнения с нейросетью;
    * инструмент псевдоразметки реальных кадров перед дообучением
      (``rlvision collect`` → ``rlvision autolabel`` → ``python -m rlvision.train --real-data ...``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from rlvision.config import BALL, CAR_BLUE, CAR_ORANGE
from rlvision.postproc import Detection


@dataclass(frozen=True)
class ColorSpec:
    """Диапазон HSV (OpenCV: H 0..179, S/V 0..255) и геометрические фильтры."""

    h_lo: int
    h_hi: int
    s_lo: int
    s_hi: int
    v_lo: int
    v_hi: int
    min_area_frac: float
    max_area_frac: float
    min_extent: float  # площадь контура / площадь bbox
    aspect_lo: float
    aspect_hi: float
    ignore_hue: bool = False  # для почти белых объектов (мяч) оттенок не информативен


# Пороговые значения подобраны под типичную палитру Rocket League (стрим 720p-1080p).
SPECS: dict[int, ColorSpec] = {
    # Мяч: светлый серо-голубой, высокая яркость, умеренная насыщенность.
    BALL: ColorSpec(h_lo=85, h_hi=135, s_lo=0, s_hi=95, v_lo=160, v_hi=255,
                    min_area_frac=0.00012, max_area_frac=0.02, min_extent=0.45,
                    aspect_lo=0.65, aspect_hi=1.55, ignore_hue=True),
    # Синяя машина.
    CAR_BLUE: ColorSpec(h_lo=95, h_hi=135, s_lo=105, s_hi=255, v_lo=55, v_hi=255,
                        min_area_frac=0.0006, max_area_frac=0.08, min_extent=0.25,
                        aspect_lo=0.2, aspect_hi=5.0),
    # Оранжевая машина.
    CAR_ORANGE: ColorSpec(h_lo=3, h_hi=27, s_lo=115, s_hi=255, v_lo=95, v_hi=255,
                          min_area_frac=0.0006, max_area_frac=0.08, min_extent=0.25,
                          aspect_lo=0.2, aspect_hi=5.0),
}

MAX_PER_CLASS: int = 4


def _mask_for_spec(hsv: np.ndarray, spec: ColorSpec) -> np.ndarray:
    """Построить бинарную маску для цветового диапазона с морфологической чисткой."""
    if spec.ignore_hue:
        # Почти белые объекты: смотрим только на насыщенность и яркость.
        cond = ((hsv[..., 1] >= spec.s_lo) & (hsv[..., 1] <= spec.s_hi)
                & (hsv[..., 2] >= spec.v_lo) & (hsv[..., 2] <= spec.v_hi))
        mask = cond.astype(np.uint8) * 255
    else:
        lo = np.array([spec.h_lo, spec.s_lo, spec.v_lo], dtype=np.uint8)
        hi = np.array([spec.h_hi, spec.s_hi, spec.v_hi], dtype=np.uint8)
        mask = cv2.inRange(hsv, lo, hi)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def detect_hsv(frame_bgr: np.ndarray, max_per_class: int = MAX_PER_CLASS) -> list[Detection]:
    """Найти мяч и машины по цвету. Координаты — в пикселях ``frame_bgr``."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        raise ValueError("Ожидается BGR-кадр (H, W, 3)")

    h, w = frame_bgr.shape[:2]
    # Работаем на уменьшенной копии: быстрее и устойчивее к шуму.
    max_side = 640
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(frame_bgr, (int(round(w * scale)), int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr
    hsv = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0.0), cv2.COLOR_BGR2HSV)
    sh, sw = small.shape[:2]
    small_area = float(sh * sw)

    detections: list[Detection] = []
    for cls, spec in SPECS.items():
        mask = _mask_for_spec(hsv, spec)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands: list[Detection] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            frac = area / small_area
            if frac < spec.min_area_frac or frac > spec.max_area_frac:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw <= 1 or bh <= 1:
                continue
            extent = area / float(bw * bh)
            if extent < spec.min_extent:
                continue
            aspect = bw / float(bh)
            if aspect < spec.aspect_lo or aspect > spec.aspect_hi:
                continue
            # Уверенность: заполненность bbox + близость к «средней» площади.
            score = float(np.clip(0.45 + 0.4 * extent + 0.15 * min(1.0, frac * 200.0), 0.0, 0.99))
            cx = (x + bw / 2.0) / scale
            cy = (y + bh / 2.0) / scale
            cands.append(Detection(cls, score, cx, cy, bw / scale, bh / scale))
        cands.sort(key=lambda d: -d.score)
        detections.extend(cands[:max_per_class])

    return detections
