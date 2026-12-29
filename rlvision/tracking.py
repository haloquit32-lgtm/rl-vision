"""Прогноз мяча: простая проверка «мяч летит в ворота» — заглушка для планов.

Функция используется только в визуальных демо. Реальная траектория — задача
следующих версий (см. README, раздел «Планы»).
"""

from __future__ import annotations

from collections.abc import Sequence

from rlvision.config import BALL
from rlvision.postproc import Detection


def ball_track(per_frame: Sequence[Sequence[Detection]]) -> list[tuple[float, float] | None]:
    """Вернуть лучшую позицию мяча (cx, cy) для каждого кадра (или None)."""
    track: list[tuple[float, float] | None] = []
    for dets in per_frame:
        cand = [d for d in dets if d.cls == BALL]
        if not cand:
            track.append(None)
            continue
        best = max(cand, key=lambda d: d.score)
        track.append((best.cx, best.cy))
    return track


def ball_velocity(track: Sequence[tuple[float, float] | None]) -> list[tuple[float, float] | None]:
    """Разности позиций мяча между соседними кадрами (None, если мяча нет)."""
    out: list[tuple[float, float] | None] = []
    for i, cur in enumerate(track):
        if i == 0 or cur is None or track[i - 1] is None:
            out.append(None)
            continue
        prev = track[i - 1]
        out.append((cur[0] - prev[0], cur[1] - prev[1]))  # type: ignore[index]
    return out
