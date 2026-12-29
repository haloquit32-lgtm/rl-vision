"""События статистики: считаем детекции по классам во время работы.

Используется в ``see``/``demo`` для итоговой сводки и в тестах.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from rlvision.config import CLASSES
from rlvision.postproc import Detection


@dataclass
class DetectionStats:
    """Счётчики детекций по классам и кадрам."""

    frames: int = 0
    per_class: dict[int, int] = field(default_factory=lambda: dict.fromkeys(range(len(CLASSES)), 0))

    def update(self, detections: Iterable[Detection]) -> None:
        self.frames += 1
        for d in detections:
            if d.cls in self.per_class:
                self.per_class[d.cls] += 1

    def merge(self, other: DetectionStats) -> None:
        self.frames += other.frames
        for k, v in other.per_class.items():
            self.per_class[k] = self.per_class.get(k, 0) + v

    @property
    def total(self) -> int:
        return sum(self.per_class.values())

    def summary(self) -> str:
        parts = [f"{CLASSES[k] if k < len(CLASSES) else k}: {v}" for k, v in sorted(self.per_class.items())]
        return f"кадров: {self.frames}, детекций: {self.total} (" + ", ".join(parts) + ")"

    def as_dict(self) -> dict[str, int]:
        out = {"frames": self.frames, "total": self.total}
        for k, v in sorted(self.per_class.items()):
            out[CLASSES[k] if k < len(CLASSES) else str(k)] = v
        return out
