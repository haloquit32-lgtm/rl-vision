"""Инференс: детектор объектов на кадре (нейросеть RL Vision)."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from rlvision.config import (
    DEFAULT_CONF_THRESHOLD,
    IMG_H,
    IMG_W,
    MAX_DETECTIONS_PER_CLASS,
    WEIGHTS_PATH,
)
from rlvision.dataset import preprocess_bgr
from rlvision.model import CenterNet
from rlvision.postproc import Detection, decode_heatmaps, split_output
from rlvision.train import load_checkpoint


class Vision:
    """Обёртка над обученной сетью: кадр BGR → список детекций в пикселях кадра."""

    def __init__(
        self,
        weights: str | Path | None = None,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        threads: int | None = None,
        device: str = "cpu",
    ) -> None:
        path = Path(weights) if weights else WEIGHTS_PATH
        if not path.is_file():
            raise FileNotFoundError(f"Файл весов не найден: {path}")

        if threads is None:
            threads = max(1, min(4, os.cpu_count() or 1))
        with contextlib.suppress(Exception):  # pragma: no cover - зависит от сборки torch
            torch.set_num_threads(int(threads))

        self.device = torch.device(device)
        payload = load_checkpoint(path, map_location="cpu")
        self.model = CenterNet()
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.weights_path = path
        self.conf_threshold = float(conf_threshold)
        self.metrics: dict[str, float] = dict(payload.get("metrics") or {})
        self.trained_step: int = int(payload.get("step", 0))
        self._last_ms: float = 0.0

    # -- основной API -------------------------------------------------------
    @torch.no_grad()
    def predict(self, frame_bgr: np.ndarray, conf_threshold: float | None = None,
                max_per_class: int = MAX_DETECTIONS_PER_CLASS) -> list[Detection]:
        """Найти объекты на кадре. Координаты детекций — в пикселях ``frame_bgr``."""
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Ожидается BGR-кадр формы (H, W, 3)")

        h, w = frame_bgr.shape[:2]
        x = preprocess_bgr(frame_bgr, IMG_W, IMG_H)
        tensor = torch.from_numpy(x).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        out = self.model(tensor)[0].cpu().numpy()
        self._last_ms = (time.perf_counter() - t0) * 1000.0

        hm, wh, off = split_output(out)
        thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        detections = decode_heatmaps(hm, wh, off, threshold=thr, max_per_class=max_per_class)

        sx, sy = w / float(IMG_W), h / float(IMG_H)
        return [d.scaled(sx, sy) for d in detections]

    @torch.no_grad()
    def predict_batch(self, frames: Sequence[np.ndarray],
                      conf_threshold: float | None = None) -> list[list[Detection]]:
        """Батчевый инференс для списка кадров (разного размера допустимо)."""
        if not frames:
            return []
        sizes = [(f.shape[1], f.shape[0]) for f in frames]
        batch = np.stack([preprocess_bgr(f, IMG_W, IMG_H) for f in frames])
        tensor = torch.from_numpy(batch).to(self.device)
        outs = self.model(tensor).cpu().numpy()
        thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)

        results: list[list[Detection]] = []
        for i, (w, h) in enumerate(sizes):
            hm, wh, off = split_output(outs[i])
            dets = decode_heatmaps(hm, wh, off, threshold=thr)
            sx, sy = w / float(IMG_W), h / float(IMG_H)
            results.append([d.scaled(sx, sy) for d in dets])
        return results

    # -- служебное ----------------------------------------------------------
    @property
    def last_inference_ms(self) -> float:
        """Время последнего прямого прохода сети (без препроцессинга)."""
        return self._last_ms

    def describe(self) -> str:
        m = self.metrics
        parts = [
            f"веса: {self.weights_path}",
            f"шаг обучения: {self.trained_step}",
            f"вход: {IMG_W}x{IMG_H}",
            f"порог: {self.conf_threshold:.2f}",
        ]
        if m:
            parts.append("метрики: " + ", ".join(
                f"{k}={v:.3f}" for k, v in m.items() if isinstance(v, (int, float))))
        return "\n".join(parts)


def pick_top(detections: Sequence[Detection]) -> dict[int, Detection]:
    """Лучшая детекция по каждому классу (удобно для быстрых проверок)."""
    best: dict[int, Detection] = {}
    for d in detections:
        if d.cls not in best or d.score > best[d.cls].score:
            best[d.cls] = d
    return best
