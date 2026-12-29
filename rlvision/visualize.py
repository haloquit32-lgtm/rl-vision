"""Отрисовка детекций на кадре."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from rlvision.config import CLASSES, COLORS_BGR
from rlvision.postproc import Detection


def draw_detections(
    frame_bgr: np.ndarray,
    detections: Sequence[Detection],
    show_score: bool = True,
    thickness: int = 2,
    font_scale: float = 0.45,
    fps: float | None = None,
    title: str | None = None,
) -> np.ndarray:
    """Нарисовать рамки и подписи детекций. Возвращает новый кадр (копию)."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    lw = max(1, int(round(min(w, h) / 360 * thickness)))

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        color = COLORS_BGR.get(det.cls, (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, lw, cv2.LINE_AA)
        # Уголки для наглядности.
        corner = max(3, min(12, (x2 - x1) // 4))
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(out, (cx, cy), (cx + dx * corner, cy), color, lw + 1, cv2.LINE_AA)
            cv2.line(out, (cx, cy), (cx, cy + dy * corner), color, lw + 1, cv2.LINE_AA)
        name = CLASSES[det.cls] if 0 <= det.cls < len(CLASSES) else str(det.cls)
        label = f"{name} {det.score:.2f}" if show_score else name
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = y1 - 4 if y1 - th - 6 >= 0 else min(h - 2, y2 + th + 4)
        cv2.rectangle(out, (x1, max(0, ty - th - 3)), (min(w - 1, x1 + tw + 6), min(h - 1, ty + 3)), color, -1)
        cv2.putText(out, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), 1, cv2.LINE_AA)

    overlay = f"{fps:.1f} FPS" if fps is not None else ""
    if title:
        overlay = f"{title} | {overlay}" if overlay else title
    if overlay:
        cv2.putText(out, overlay, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, overlay, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_ground_truth(frame_bgr: np.ndarray,
                      boxes: Sequence[tuple[int, float, float, float, float]]) -> np.ndarray:
    """Нарисовать разметку (cls, cx, cy, w, h) для отладки синтетики."""
    out = frame_bgr.copy()
    for cls, cx, cy, w, h in boxes:
        color = COLORS_BGR.get(int(cls), (0, 255, 0))
        p1 = (int(round(cx - w / 2)), int(round(cy - h / 2)))
        p2 = (int(round(cx + w / 2)), int(round(cy + h / 2)))
        cv2.rectangle(out, p1, p2, color, 1, cv2.LINE_AA)
    return out
