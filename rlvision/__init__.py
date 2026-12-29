"""RL Vision — компьютерное зрение для Rocket League.

Пакет содержит:
    * синтетический генератор кадров поля (:mod:`rlvision.synth`);
    * нейросеть-детектор объектов (:mod:`rlvision.model`);
    * декодирование предсказаний (:mod:`rlvision.postproc`);
    * захват экрана и инференс (:mod:`rlvision.capture`, :mod:`rlvision.infer`);
    * утилиты обучения и разметки (:mod:`rlvision.train`, :mod:`rlvision.dataset_tools`).
"""

from __future__ import annotations

__version__ = "0.1.0"

from rlvision.config import CLASSES, IMG_H, IMG_W

__all__ = ["__version__", "CLASSES", "IMG_W", "IMG_H"]
