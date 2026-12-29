"""Тесты декодирования heatmap, NMS и метрик."""

from __future__ import annotations

import numpy as np
import pytest

from rlvision.config import GRID_H, GRID_W, NUM_CLASSES, STRIDE
from rlvision.postproc import (
    Detection,
    _max_pool_3x3,
    average_precision,
    box_iou,
    decode_heatmaps,
    mean_average_precision,
    nms,
    split_output,
)


def _make_peak_output(cls: int, iy: int, ix: int, score_logit: float = 8.0,
                      w: float = 20.0, h: float = 10.0, ox: float = 0.4, oy: float = 0.6):
    hm = np.full((NUM_CLASSES, GRID_H, GRID_W), -12.0, dtype=np.float32)
    hm[cls, iy, ix] = score_logit
    wh = np.zeros((2, GRID_H, GRID_W), dtype=np.float32)
    wh[0, iy, ix] = np.log(w)
    wh[1, iy, ix] = np.log(h)
    off = np.zeros((2, GRID_H, GRID_W), dtype=np.float32)
    off[0, iy, ix] = ox
    off[1, iy, ix] = oy
    return hm, wh, off


def test_decode_single_peak() -> None:
    hm, wh, off = _make_peak_output(cls=1, iy=10, ix=20, w=20.0, h=10.0, ox=0.5, oy=0.25)
    dets = decode_heatmaps(hm, wh, off, threshold=0.5)
    assert len(dets) == 1
    d = dets[0]
    assert d.cls == 1
    assert d.score > 0.5
    assert d.cx == pytest.approx((20 + 0.5) * STRIDE, abs=1e-4)
    assert d.cy == pytest.approx((10 + 0.25) * STRIDE, abs=1e-4)
    assert d.w == pytest.approx(20.0, rel=1e-3)
    assert d.h == pytest.approx(10.0, rel=1e-3)


def test_decode_empty_and_threshold() -> None:
    hm, wh, off = _make_peak_output(cls=0, iy=5, ix=5, score_logit=-12.0)
    assert decode_heatmaps(hm, wh, off, threshold=0.5) == []
    hm, wh, off = _make_peak_output(cls=0, iy=5, ix=5, score_logit=0.0)  # sigmoid = 0.5
    assert len(decode_heatmaps(hm, wh, off, threshold=0.7)) == 0
    assert len(decode_heatmaps(hm, wh, off, threshold=0.4)) == 1


def test_decode_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        decode_heatmaps(np.zeros((2, GRID_H, GRID_W), dtype=np.float32),
                        np.zeros((2, GRID_H, GRID_W), dtype=np.float32),
                        np.zeros((2, GRID_H, GRID_W), dtype=np.float32))


def test_decode_two_classes_and_limits() -> None:
    hm, wh, off = _make_peak_output(cls=0, iy=5, ix=5)
    hm[2, 12, 30] = 7.0
    wh[:, 12, 30] = np.log([30.0, 18.0])
    dets = decode_heatmaps(hm, wh, off, threshold=0.5)
    assert {d.cls for d in dets} == {0, 2}
    assert len(decode_heatmaps(hm, wh, off, threshold=0.5, max_per_class=1)) == 2


def test_size_is_clipped() -> None:
    hm, wh, off = _make_peak_output(cls=0, iy=5, ix=5, w=20.0, h=10.0)
    wh[0, 5, 5] = 100.0  # exp(100) — переполнение без клиппинга
    dets = decode_heatmaps(hm, wh, off, threshold=0.5)
    assert len(dets) == 1
    assert dets[0].w == pytest.approx(400.0, rel=1e-3)


def test_split_output() -> None:
    out = np.zeros((7, GRID_H, GRID_W), dtype=np.float32)
    hm, wh, off = split_output(out)
    assert hm.shape == (3, GRID_H, GRID_W)
    assert wh.shape == (2, GRID_H, GRID_W)
    assert off.shape == (2, GRID_H, GRID_W)
    with pytest.raises(ValueError):
        split_output(np.zeros((3, GRID_H, GRID_W), dtype=np.float32))


def test_max_pool_3x3() -> None:
    x = np.zeros((1, 4, 4), dtype=np.float32)
    x[0, 2, 2] = 5.0
    p = _max_pool_3x3(x)
    assert p.shape == x.shape
    assert np.allclose(p[0, 1:4, 1:4], 5.0)
    assert p[0, 0, 0] == 0.0


def test_box_iou() -> None:
    a = (0.0, 0.0, 10.0, 10.0)
    assert box_iou(a, a) == pytest.approx(1.0)
    assert box_iou(a, (10.0, 0.0, 20.0, 10.0)) == 0.0
    assert box_iou(a, (5.0, 0.0, 15.0, 10.0)) == pytest.approx(50.0 / 150.0)


def test_nms() -> None:
    dets = [
        Detection(0, 0.9, 50.0, 50.0, 20.0, 20.0),
        Detection(0, 0.8, 51.0, 50.0, 20.0, 20.0),   # сильное перекрытие с лучшей → отброшен
        Detection(0, 0.7, 200.0, 50.0, 20.0, 20.0),  # далеко → остаётся
        Detection(1, 0.6, 50.0, 50.0, 20.0, 20.0),   # другой класс → остаётся
    ]
    kept = nms(dets, iou_thr=0.5)
    assert len(kept) == 3
    assert sorted(round(d.score, 1) for d in kept) == [0.6, 0.7, 0.9]


def test_average_precision_perfect_and_empty() -> None:
    gt = [[(0, 50.0, 50.0, 20.0, 20.0)], [(0, 100.0, 60.0, 30.0, 30.0)]]
    preds = [
        [Detection(0, 0.9, 50.0, 50.0, 20.0, 20.0)],
        [Detection(0, 0.8, 100.0, 60.0, 30.0, 30.0)],
    ]
    assert average_precision(preds, gt, cls=0) == pytest.approx(1.0)
    assert average_precision([[], []], gt, cls=0) == 0.0
    # Класс отсутствует в разметке → NaN
    assert np.isnan(average_precision(preds, gt, cls=1))


def test_average_precision_penalizes_false_positive() -> None:
    gt = [[(0, 50.0, 50.0, 20.0, 20.0)]]
    preds_clean = [[Detection(0, 0.9, 50.0, 50.0, 20.0, 20.0)]]
    preds_fp = [[Detection(0, 0.95, 10.0, 10.0, 20.0, 20.0), Detection(0, 0.9, 50.0, 50.0, 20.0, 20.0)]]
    assert average_precision(preds_clean, gt, cls=0) == pytest.approx(1.0)
    assert average_precision(preds_fp, gt, cls=0) == pytest.approx(0.5)


def test_mean_average_precision() -> None:
    gt = [[(0, 50.0, 50.0, 20.0, 20.0), (1, 120.0, 50.0, 30.0, 20.0)]]
    preds = [[Detection(0, 0.9, 50.0, 50.0, 20.0, 20.0), Detection(1, 0.8, 120.0, 50.0, 30.0, 20.0)]]
    m = mean_average_precision(preds, gt)
    assert m["ball"] == pytest.approx(1.0)
    assert m["car_blue"] == pytest.approx(1.0)
    assert np.isnan(m["car_orange"])
    assert m["mAP"] == pytest.approx(1.0)
