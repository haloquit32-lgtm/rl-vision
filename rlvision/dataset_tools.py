"""Инструменты работы с реальными кадрами: сбор с экрана и псевдоразметка.

Сценарий дообучения на своём геймплее:
    1. ``rlvision collect --out data/real --seconds 30``      — набрать кадров;
    2. ``rlvision autolabel --data data/real``                — разметить HSV-детектором;
    3. ``python -m rlvision.train --init rlvision/weights/rlvision.pt --real-data data/real``
       — дообучить сеть на реальных кадрах (метки можно править вручную в любом редакторе).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rlvision.config import BALL, CAR_BLUE, CAR_ORANGE
from rlvision.detector import detect_hsv
from rlvision.postproc import Detection
from rlvision.visualize import draw_detections


def collect_frames(
    out_dir: str | Path,
    seconds: float = 15.0,
    fps: float = 3.0,
    region: dict[str, int] | None = None,
    monitor: int = 1,
    window: str | None = None,
    on_frame: Callable[[np.ndarray, int], None] | None = None,
) -> int:
    """Сохранить серию кадров с экрана в ``out_dir/images``.

    Возвращает число сохранённых кадров.
    """
    from rlvision.capture import ScreenCapture, find_window_region, fit_16_9

    if region is None and window:
        region = find_window_region(window)

    images_dir = Path(out_dir) / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "labels").mkdir(parents=True, exist_ok=True)

    period = 1.0 / max(0.1, fps)
    saved = 0
    t_end = time.time() + max(0.0, seconds)
    with ScreenCapture(region=region, monitor=monitor) as cap:
        next_shot = time.time()
        while time.time() < t_end:
            frame = fit_16_9(cap.grab())
            name = f"frame_{int(time.time() * 1000):013d}_{saved:04d}.png"
            path = images_dir / name
            if cv2.imwrite(str(path), frame):
                saved += 1
                if on_frame is not None:
                    on_frame(frame, saved)
            next_shot += period
            delay = next_shot - time.time()
            if delay > 0:
                time.sleep(delay)
    return saved


def detections_to_rows(detections: Sequence[Detection]) -> list[list[float]]:
    """Представление детекций для JSON-метки: [[cls, cx, cy, w, h], ...]."""
    return [[int(d.cls), round(float(d.cx), 2), round(float(d.cy), 2),
             round(float(d.w), 2), round(float(d.h), 2)] for d in detections]


def autolabel_dir(
    data_dir: str | Path,
    preview_dir: str | Path | None = None,
    max_frames: int | None = None,
    min_score: float = 0.5,
) -> dict[str, Any]:
    """Разметить все изображения из ``data_dir/images`` HSV-детектором.

    Пишет JSON-метки в ``data_dir/labels/<stem>.json``. Возвращает статистику.
    """
    root = Path(data_dir)
    images_dir = root / "images"
    labels_dir = root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    if preview_dir is not None:
        Path(preview_dir).mkdir(parents=True, exist_ok=True)

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Нет папки с изображениями: {images_dir}")

    files = sorted(p for p in images_dir.iterdir()
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    if max_frames is not None:
        files = files[:max_frames]

    stats = {"images": 0, "ball": 0, "car_blue": 0, "car_orange": 0}
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        dets = [d for d in detect_hsv(image) if d.score >= min_score]
        payload = {
            "image": path.name,
            "width": int(w),
            "height": int(h),
            "source": "hsv-autolabel",
            "boxes": detections_to_rows(dets),
        }
        (labels_dir / f"{path.stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        stats["images"] += 1
        for d in dets:
            if d.cls == BALL:
                stats["ball"] += 1
            elif d.cls == CAR_BLUE:
                stats["car_blue"] += 1
            elif d.cls == CAR_ORANGE:
                stats["car_orange"] += 1

        if preview_dir is not None:
            vis = draw_detections(image, dets)
            cv2.imwrite(str(Path(preview_dir) / f"{path.stem}.jpg"), vis,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return stats


def dataset_summary(data_dir: str | Path) -> dict[str, Any]:
    """Краткая сводка по папке реальных данных (для CLI)."""
    root = Path(data_dir)
    images = list((root / "images").glob("*")) if (root / "images").is_dir() else []
    labels = list((root / "labels").glob("*.json")) if (root / "labels").is_dir() else []
    return {
        "images": len([p for p in images if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]),
        "labels": len(labels),
        "path": str(root),
    }
