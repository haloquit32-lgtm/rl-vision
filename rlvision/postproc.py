"""Декодирование предсказаний детектора в bounding-box'ы и метрики качества."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rlvision.config import (
    DEFAULT_CONF_THRESHOLD,
    MAX_DETECTIONS_PER_CLASS,
    NUM_CLASSES,
    OFF_CHANNEL,
    OUT_CHANNELS,
    STRIDE,
    WH_CHANNEL,
)
from rlvision.dataset import MAX_SIZE_PX, MIN_SIZE_PX


@dataclass(frozen=True)
class Detection:
    """Найденный объект (координаты — в пикселях входного кадра сети)."""

    cls: int
    score: float
    cx: float
    cy: float
    w: float
    h: float

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.cx - self.w / 2.0, self.cy - self.h / 2.0, self.cx + self.w / 2.0, self.cy + self.h / 2.0)

    def scaled(self, sx: float, sy: float) -> Detection:
        return Detection(self.cls, self.score, self.cx * sx, self.cy * sy, self.w * sx, self.h * sy)


def _max_pool_3x3(x: np.ndarray) -> np.ndarray:
    """Максимальный пул 3x3 со страйдом 1 и паддингом (вход: C,H,W)."""
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=-np.inf)
    out = padded[:, 1:-1, 1:-1].copy()
    h, w = x.shape[1], x.shape[2]
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            np.maximum(out, padded[:, dy:dy + h, dx:dx + w], out=out)
    return out


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """IoU двух прямоугольников в формате xyxy."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def nms(detections: Sequence[Detection], iou_thr: float = 0.5) -> list[Detection]:
    """Подавление перекрывающихся детекций одного класса."""
    by_class: dict[int, list[Detection]] = {}
    for d in detections:
        by_class.setdefault(d.cls, []).append(d)
    result: list[Detection] = []
    for cls in sorted(by_class):
        dets = sorted(by_class[cls], key=lambda d: -d.score)
        kept: list[Detection] = []
        for d in dets:
            if all(box_iou(d.xyxy, k.xyxy) < iou_thr for k in kept):
                kept.append(d)
        result.extend(kept)
    return result


def decode_heatmaps(
    hm_logits: np.ndarray,
    wh: np.ndarray,
    off: np.ndarray,
    threshold: float = DEFAULT_CONF_THRESHOLD,
    max_per_class: int = MAX_DETECTIONS_PER_CLASS,
    nms_iou: float = 0.5,
) -> list[Detection]:
    """Декодировать выход сети (C, H, W) + (2, H, W) + (2, H, W) в детекции.

    Координаты результата — в пикселях входного изображения сети (IMG_W x IMG_H).
    """
    hm_logits = np.asarray(hm_logits, dtype=np.float32)
    wh = np.asarray(wh, dtype=np.float32)
    off = np.asarray(off, dtype=np.float32)
    if hm_logits.ndim != 3 or hm_logits.shape[0] != NUM_CLASSES:
        raise ValueError(f"Ожидался тензор (C,H,W) с C={NUM_CLASSES}, получено {hm_logits.shape}")

    prob = 1.0 / (1.0 + np.exp(-np.clip(hm_logits, -30.0, 30.0)))
    pooled = _max_pool_3x3(prob)

    log_min = float(np.log(MIN_SIZE_PX))
    log_max = float(np.log(MAX_SIZE_PX))
    detections: list[Detection] = []

    for cls in range(NUM_CLASSES):
        peaks = (prob[cls] >= pooled[cls]) & (prob[cls] >= threshold)
        ys, xs = np.nonzero(peaks)
        if len(ys) == 0:
            continue
        scores = prob[cls, ys, xs]
        order = np.argsort(-scores)[:max_per_class]
        for i in order:
            iy, ix = int(ys[i]), int(xs[i])
            w = float(np.exp(np.clip(wh[0, iy, ix], log_min, log_max)))
            h = float(np.exp(np.clip(wh[1, iy, ix], log_min, log_max)))
            ox = float(np.clip(off[0, iy, ix], -0.5, 1.5))
            oy = float(np.clip(off[1, iy, ix], -0.5, 1.5))
            cx = (ix + ox) * STRIDE
            cy = (iy + oy) * STRIDE
            detections.append(Detection(cls, float(scores[i]), cx, cy, w, h))

    return nms(detections, nms_iou)


def split_output(output: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Разрезать выход сети (OUT_CHANNELS, H, W) на heatmap / wh / offset."""
    if output.shape[0] != OUT_CHANNELS:
        raise ValueError(f"Ожидалось {OUT_CHANNELS} каналов, получено {output.shape[0]}")
    return (
        output[:NUM_CLASSES],
        output[WH_CHANNEL:WH_CHANNEL + 2],
        output[OFF_CHANNEL:OFF_CHANNEL + 2],
    )


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------


def average_precision(
    predictions: Sequence[Sequence[Detection]],
    ground_truths: Sequence[Sequence[tuple[int, float, float, float, float]]],
    cls: int,
    iou_thr: float = 0.5,
) -> float:
    """AP для одного класса (интегральная precision-recall, жадный матчинг).

    ``ground_truths[i]`` — список (cls, cx, cy, w, h) в пикселях.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("Число предсказаний и разметок должно совпадать")

    gt_boxes: list[list[tuple[float, float, float, float]]] = []
    total_gt = 0
    for gts in ground_truths:
        boxes = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for (c, cx, cy, w, h) in gts if int(c) == cls]
        gt_boxes.append(boxes)
        total_gt += len(boxes)
    if total_gt == 0:
        return float("nan")

    entries: list[tuple[float, int, tuple[float, float, float, float]]] = []
    for img_idx, dets in enumerate(predictions):
        for d in dets:
            if d.cls == cls:
                entries.append((d.score, img_idx, d.xyxy))
    if not entries:
        return 0.0
    entries.sort(key=lambda e: -e[0])

    matched: list[list[bool]] = [[False] * len(b) for b in gt_boxes]
    tp = np.zeros(len(entries), dtype=np.float32)
    fp = np.zeros(len(entries), dtype=np.float32)

    for k, (_, img_idx, box) in enumerate(entries):
        boxes = gt_boxes[img_idx]
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(boxes):
            if matched[img_idx][j]:
                continue
            iou = box_iou(box, gt)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thr:
            matched[img_idx][best_j] = True
            tp[k] = 1.0
        else:
            fp[k] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / total_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    # Интеграл precision по recall (метод «конверта»).
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def mean_average_precision(
    predictions: Sequence[Sequence[Detection]],
    ground_truths: Sequence[Sequence[tuple[int, float, float, float, float]]],
    iou_thr: float = 0.5,
) -> dict[str, float]:
    """mAP@IoU по всем классам (NaN для классов без объектов в выборке)."""
    per_class: dict[str, float] = {}
    values: list[float] = []
    names = ("ball", "car_blue", "car_orange")
    for cls in range(NUM_CLASSES):
        ap = average_precision(predictions, ground_truths, cls, iou_thr)
        per_class[names[cls]] = ap
        if not np.isnan(ap):
            values.append(ap)
    per_class["mAP"] = float(np.mean(values)) if values else float("nan")
    return per_class
