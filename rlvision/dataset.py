"""Датасеты и преобразование разметки в таргеты для обучения детектора.

Таргеты повторяют схему CenterNet:
    * ``hm``  — heatmap (NUM_CLASSES, GRID_H, GRID_W), 1.0 в центре объекта,
      гауссово затухание вокруг;
    * ``wh``  — логарифмы ширины и высоты объекта в пикселях входа сети;
    * ``off`` — субпиксельное смещение центра внутри своей клетки (доли клетки).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rlvision.config import (
    GRID_H,
    GRID_W,
    IMG_H,
    IMG_W,
    NUM_CLASSES,
    STRIDE,
)
from rlvision.synth import Box, SynthRenderer

# Нормализация входа: (x / 255 - MEAN) / STD
PIXEL_MEAN: float = 0.5
PIXEL_STD: float = 0.5

# Пределы для регрессии размеров (в пикселях входа) — защита от «взрыва» exp().
MIN_SIZE_PX: float = 1.0
MAX_SIZE_PX: float = 400.0


def preprocess_bgr(image_bgr: np.ndarray, width: int = IMG_W, height: int = IMG_H) -> np.ndarray:
    """Ресайз и нормализация BGR-кадра в CHW float32."""
    if image_bgr.shape[1] != width or image_bgr.shape[0] != height:
        interp = cv2.INTER_AREA if image_bgr.shape[1] > width else cv2.INTER_LINEAR
        image_bgr = cv2.resize(image_bgr, (width, height), interpolation=interp)
    x = image_bgr.astype(np.float32) / 255.0
    x = (x - PIXEL_MEAN) / PIXEL_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def denormalize_to_bgr(tensor_chw: np.ndarray) -> np.ndarray:
    """Обратное преобразование CHW float32 → BGR uint8 (для отладки/визуализации)."""
    x = tensor_chw.transpose(1, 2, 0) * PIXEL_STD + PIXEL_MEAN
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def gaussian_radius(w: float, h: float) -> int:
    """Радиус гауссова пятна в клетках сетки по размеру объекта (в клетках)."""
    r = int(round(0.42 * max(w, h)))
    return max(1, min(3, r))


def make_targets(boxes: Sequence[Box]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Построить таргеты ``(hm, wh, off)`` для списка объектов кадра."""
    hm = np.zeros((NUM_CLASSES, GRID_H, GRID_W), dtype=np.float32)
    wh = np.zeros((2, GRID_H, GRID_W), dtype=np.float32)
    off = np.zeros((2, GRID_H, GRID_W), dtype=np.float32)
    occupied: set[tuple[int, int]] = set()

    for box in boxes:
        if box.cls < 0 or box.cls >= NUM_CLASSES:
            continue
        gx = box.cx / STRIDE
        gy = box.cy / STRIDE
        ix = int(np.clip(math.floor(gx), 0, GRID_W - 1))
        iy = int(np.clip(math.floor(gy), 0, GRID_H - 1))

        w = float(np.clip(box.w, MIN_SIZE_PX, MAX_SIZE_PX))
        h = float(np.clip(box.h, MIN_SIZE_PX, MAX_SIZE_PX))

        r = gaussian_radius(w / STRIDE, h / STRIDE)
        sigma = max(0.6, r / 1.6)
        y0, y1 = max(0, iy - r), min(GRID_H, iy + r + 1)
        x0, x1 = max(0, ix - r), min(GRID_W, ix + r + 1)
        ys = np.arange(y0, y1, dtype=np.float32)[:, None] - iy
        xs = np.arange(x0, x1, dtype=np.float32)[None, :] - ix
        patch = np.exp(-(xs ** 2 + ys ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
        patch[iy - y0, ix - x0] = 1.0  # ровно 1 в центре
        hm[box.cls, y0:y1, x0:x1] = np.maximum(hm[box.cls, y0:y1, x0:x1], patch)

        # Регрессию размеров/смещения пишем только если клетку ещё не занял другой объект.
        if (iy, ix) not in occupied:
            occupied.add((iy, ix))
            wh[0, iy, ix] = math.log(w)
            wh[1, iy, ix] = math.log(h)
            off[0, iy, ix] = float(gx - ix)
            off[1, iy, ix] = float(gy - iy)

    return hm, wh, off


def boxes_from_array(arr: np.ndarray) -> list[Box]:
    """Восстановить список Box из массива [N, 5] (cls, cx, cy, w, h)."""
    out: list[Box] = []
    for row in np.asarray(arr, dtype=np.float32).reshape(-1, 5):
        out.append(Box(int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])))
    return out


def random_photometric(rng: np.random.Generator, image_bgr: np.ndarray) -> np.ndarray:
    """Фотометрические аугментации без изменения геометрии (для реальных кадров)."""
    out = image_bgr
    if rng.random() < 0.8:
        alpha = float(rng.uniform(0.8, 1.2))
        beta = float(rng.uniform(-18, 18))
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    if rng.random() < 0.5:
        gain = rng.uniform(0.9, 1.1, size=3).astype(np.float32)
        out = np.clip(out.astype(np.float32) * gain[None, None, :], 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0.0)
    if rng.random() < 0.3:
        noise = rng.integers(0, 255, size=out.shape[:2], dtype=np.uint8)
        noise3 = cv2.merge([noise, noise, noise])
        out = cv2.addWeighted(out, 1.0, noise3, 0.04, -5.1)
    return out


class SynthDataset:
    """torch Dataset, генерирующий синтетические кадры «на лету»."""

    def __init__(self, length: int = 1024, seed: int = 0, epoch: int = 0) -> None:
        self.length = int(length)
        self.seed = int(seed)
        self.epoch = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def _frame_seed(self, idx: int) -> int:
        return (self.seed * 1_000_003 + self.epoch * 100_003 + int(idx)) % (2 ** 63 - 1)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if idx < 0:
            idx += self.length
        rng = np.random.default_rng(self._frame_seed(idx))
        scene = SynthRenderer(IMG_W, IMG_H).render(rng)
        image = preprocess_bgr(scene.image)
        hm, wh, off = make_targets(scene.boxes)
        return image, hm, wh, off


class RealDataset:
    """Датасет размеченных реальных кадров (для дообучения на своём геймплее).

    Ожидает структуру: ``<root>/images/*.png|jpg`` и ``<root>/labels/*.json``
    с содержимым ``{"boxes": [[cls, cx, cy, w, h], ...]}`` в пикселях кадра.
    """

    def __init__(self, root: str | Path, augment: bool = True, seed: int = 0) -> None:
        self.root = Path(root)
        self.augment = augment
        self.seed = int(seed)
        self.samples: list[tuple[Path, list[Box]]] = []
        images_dir = self.root / "images"
        labels_dir = self.root / "labels"
        if not images_dir.is_dir():
            raise FileNotFoundError(f"Нет папки с изображениями: {images_dir}")
        for img_path in sorted(images_dir.iterdir()):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            label_path = labels_dir / f"{img_path.stem}.json"
            boxes: list[Box] = []
            if label_path.is_file():
                raw = json.loads(label_path.read_text(encoding="utf-8"))
                boxes = boxes_from_array(np.asarray(raw.get("boxes", []), dtype=np.float32))
            self.samples.append((img_path, boxes))

        if not self.samples:
            raise FileNotFoundError(f"В {images_dir} нет изображений")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        img_path, boxes_px = self.samples[idx]
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Не удалось прочитать {img_path}")
        h0, w0 = image.shape[:2]
        sx, sy = IMG_W / w0, IMG_H / h0
        boxes = [b.scaled(sx, sy) for b in boxes_px]

        if self.augment:
            rng = np.random.default_rng(self.seed + idx)
            image = random_photometric(rng, image)

        image_t = preprocess_bgr(image)
        hm, wh, off = make_targets(boxes)
        return image_t, hm, wh, off


class ConcatDataset:
    """Простое объединение датасетов (синтетика + реальные кадры)."""

    def __init__(self, datasets: Sequence[Any]) -> None:
        self.datasets = list(datasets)
        self.cumulative: list[int] = []
        total = 0
        for ds in self.datasets:
            total += len(ds)
            self.cumulative.append(total)

    def __len__(self) -> int:
        return self.cumulative[-1] if self.cumulative else 0

    def set_epoch(self, epoch: int) -> None:
        for ds in self.datasets:
            if hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if idx < 0:
            idx += len(self)
        for i, end in enumerate(self.cumulative):
            if idx < end:
                prev = self.cumulative[i - 1] if i > 0 else 0
                return self.datasets[i][idx - prev]
        raise IndexError(idx)
