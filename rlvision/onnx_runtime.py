"""ONNX-инференс: та же модель детектора, но без PyTorch.

Экспорт выполняется скриптом ``scripts/export_onnx.py`` (нужен torch), а
использование — здесь, в рантайме (нужен только ``onnxruntime``). Это то, что
идёт в exe-сборку: ~10 МБ зависимостей вместо сотен мегабайт torch.

API совпадает с :class:`rlvision.infer.Vision` — те же ``predict`` /
``predict_batch`` / ``describe`` / ``last_inference_ms`` и те же детекции.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from rlvision.config import (
    DEFAULT_CONF_THRESHOLD,
    IMG_H,
    IMG_W,
    MAX_DETECTIONS_PER_CLASS,
    WEIGHTS_PATH,
)
from rlvision.dataset import preprocess_bgr
from rlvision.postproc import Detection, decode_heatmaps, split_output

ONNX_NAME = "rlvision.onnx"


def default_onnx_path() -> Path:
    """Путь к .onnx по умолчанию: рядом с .pt в весах."""
    return WEIGHTS_PATH.with_name(ONNX_NAME)


class OnnxVision:
    """Обёртка над ONNX-моделью: кадр BGR → список детекций в пикселях кадра."""

    def __init__(
        self,
        weights: str | Path | None = None,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        threads: int | None = None,
    ) -> None:
        path = Path(weights) if weights else default_onnx_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"ONNX-модель не найдена: {path}\n"
                "Создайте её командой: python scripts/export_onnx.py")

        import onnxruntime as ort  # импорт здесь: модуль опционален для обучения

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads is not None and threads > 0:
            opts.intra_op_num_threads = int(threads)
            opts.inter_op_num_threads = 1
        opts.log_severity_level = 3

        self._session = ort.InferenceSession(str(path), sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self.weights_path = path
        self.conf_threshold = float(conf_threshold)
        self.metrics: dict[str, float] = {}
        self.trained_step: int = 0
        self.n_params: int = 0
        self._last_ms = 0.0
        self._read_metadata()

    def _read_metadata(self) -> None:
        """Метаданные из ONNX-графа (их пишет scripts/export_onnx.py)."""
        try:
            meta = dict(self._session.get_modelmeta().custom_metadata_map or {})
        except Exception:  # pragma: no cover - зависит от версии onnxruntime
            return
        if "n_params" in meta:
            with contextlib.suppress(ValueError):
                self.n_params = int(meta["n_params"])
        if "step" in meta:
            with contextlib.suppress(ValueError):
                self.trained_step = int(meta["step"])
        for key, value in meta.items():
            if key.startswith("metric_"):
                with contextlib.suppress(ValueError):
                    self.metrics[key[len("metric_"):]] = float(value)

    # -- основной API -------------------------------------------------------
    def predict(self, frame_bgr: np.ndarray, conf_threshold: float | None = None,
                max_per_class: int = MAX_DETECTIONS_PER_CLASS) -> list[Detection]:
        """Найти объекты на кадре. Координаты детекций — в пикселях ``frame_bgr``."""
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Ожидается BGR-кадр формы (H, W, 3)")
        h, w = frame_bgr.shape[:2]
        x = preprocess_bgr(frame_bgr, IMG_W, IMG_H)[None]

        t0 = time.perf_counter()
        out = self._session.run(None, {self._input_name: x})[0][0]
        self._last_ms = (time.perf_counter() - t0) * 1000.0

        hm, wh, off = split_output(out)
        thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        dets = decode_heatmaps(hm, wh, off, threshold=thr, max_per_class=max_per_class)
        sx, sy = w / float(IMG_W), h / float(IMG_H)
        return [d.scaled(sx, sy) for d in dets]

    def predict_batch(self, frames: Sequence[np.ndarray],
                      conf_threshold: float | None = None) -> list[list[Detection]]:
        """Батчевый инференс (размеры кадров могут различаться)."""
        if not frames:
            return []
        sizes = [(f.shape[1], f.shape[0]) for f in frames]
        batch = np.stack([preprocess_bgr(f, IMG_W, IMG_H) for f in frames]).astype(np.float32)
        outs = self._session.run(None, {self._input_name: batch})[0]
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
        return self._last_ms

    def describe(self) -> str:
        parts = [
            "бэкенд: onnxruntime (CPU)",
            f"веса: {self.weights_path}",
            f"шаг обучения: {self.trained_step}",
            f"вход: {IMG_W}x{IMG_H}",
            f"порог: {self.conf_threshold:.2f}",
        ]
        if self.metrics:
            parts.append("метрики: " + ", ".join(f"{k}={v:.3f}" for k, v in self.metrics.items()))
        return "\n".join(parts)
