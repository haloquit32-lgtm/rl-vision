"""Тесты вспомогательных модулей: статистика и простой трекинг мяча."""

from __future__ import annotations

from rlvision.config import BALL, CAR_BLUE
from rlvision.postproc import Detection
from rlvision.stats import DetectionStats
from rlvision.tracking import ball_track, ball_velocity


def _det(cls: int, cx: float, cy: float, score: float = 0.9) -> Detection:
    return Detection(cls, score, cx, cy, 10.0, 10.0)


def test_stats_counts() -> None:
    st = DetectionStats()
    st.update([_det(BALL, 1, 1), _det(CAR_BLUE, 2, 2)])
    st.update([_det(BALL, 3, 3)])
    assert st.frames == 2
    assert st.per_class[BALL] == 2 and st.per_class[CAR_BLUE] == 1
    assert st.total == 3
    assert "ball: 2" in st.summary()
    d = st.as_dict()
    assert d["frames"] == 2 and d["total"] == 3 and d["ball"] == 2


def test_stats_merge_and_unknown_class() -> None:
    a = DetectionStats()
    a.update([_det(BALL, 0, 0), _det(99, 5, 5)])  # класс вне списка игнорируется в счётчиках
    b = DetectionStats()
    b.update([_det(CAR_BLUE, 1, 1)])
    a.merge(b)
    assert a.frames == 2 and a.per_class[CAR_BLUE] == 1 and a.total == 2


def test_ball_track() -> None:
    frames = [
        [_det(CAR_BLUE, 0, 0), _det(BALL, 10.0, 20.0, 0.8)],
        [_det(BALL, 12.0, 25.0, 0.9), _det(BALL, 99.0, 99.0, 0.5)],
        [_det(CAR_BLUE, 0, 0)],
    ]
    track = ball_track(frames)
    assert track[0] == (10.0, 20.0)
    assert track[1] == (12.0, 25.0)  # выбран мяч с максимальным score
    assert track[2] is None

    vel = ball_velocity(track)
    assert vel[0] is None
    assert vel[1] == (2.0, 5.0)
    assert vel[2] is None
