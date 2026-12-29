"""Тесты датасетов и преобразования разметки в таргеты."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from rlvision.config import GRID_H, GRID_W, IMG_H, IMG_W, NUM_CLASSES, STRIDE
from rlvision.dataset import (
    ConcatDataset,
    RealDataset,
    SynthDataset,
    denormalize_to_bgr,
    gaussian_radius,
    make_targets,
    preprocess_bgr,
)
from rlvision.synth import Box


def test_preprocess_and_denormalize_roundtrip() -> None:
    img = (np.random.default_rng(0).integers(0, 256, size=(IMG_H, IMG_W, 3))).astype(np.uint8)
    x = preprocess_bgr(img)
    assert x.shape == (3, IMG_H, IMG_W)
    assert x.dtype == np.float32
    assert float(x.min()) >= -1.0 and float(x.max()) <= 1.0
    back = denormalize_to_bgr(x)
    assert np.abs(back.astype(int) - img.astype(int)).max() <= 1


def test_preprocess_resizes() -> None:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    x = preprocess_bgr(img)
    assert x.shape == (3, IMG_H, IMG_W)


def test_make_targets_single_box() -> None:
    box = Box(1, cx=50.0, cy=40.0, w=32.0, h=16.0)
    hm, wh, off = make_targets([box])
    assert hm.shape == (NUM_CLASSES, GRID_H, GRID_W)
    assert wh.shape == (2, GRID_H, GRID_W)
    assert off.shape == (2, GRID_H, GRID_W)

    ix, iy = int(50.0 // STRIDE), int(40.0 // STRIDE)
    assert hm[1, iy, ix] == pytest.approx(1.0)
    assert hm[0, iy, ix] == 0.0
    assert wh[0, iy, ix] == pytest.approx(np.log(32.0), rel=1e-5)
    assert wh[1, iy, ix] == pytest.approx(np.log(16.0), rel=1e-5)
    assert off[0, iy, ix] == pytest.approx((50.0 - ix * STRIDE) / STRIDE, rel=1e-4)
    assert off[1, iy, ix] == pytest.approx((40.0 - iy * STRIDE) / STRIDE, rel=1e-4)
    # Вокруг центра — гауссово затухание (если соседняя клетка внутри сетки)
    r = gaussian_radius(32.0 / STRIDE, 16.0 / STRIDE)
    assert r >= 1
    if ix + 1 < GRID_W:
        assert 0.0 < hm[1, iy, ix + 1] < 1.0


def test_make_targets_empty() -> None:
    hm, wh, off = make_targets([])
    assert hm.sum() == 0.0 and wh.sum() == 0.0 and off.sum() == 0.0


def test_make_targets_two_objects_same_cell() -> None:
    a = Box(0, 20.2, 20.2, 8.0, 8.0)
    b = Box(1, 20.4, 20.4, 16.0, 16.0)
    hm, wh, off = make_targets([a, b])
    iy, ix = int(20.2 // STRIDE), int(20.2 // STRIDE)
    # heatmap содержит оба класса, регрессия записана только для первого объекта
    assert hm[0, iy, ix] == pytest.approx(1.0)
    assert hm[1, iy, ix] == pytest.approx(1.0)
    assert wh[0, iy, ix] == pytest.approx(np.log(8.0), rel=1e-5)


def test_make_targets_ignores_out_of_range_class() -> None:
    hm, wh, _ = make_targets([Box(7, 10.0, 10.0, 8.0, 8.0)])
    assert hm.sum() == 0.0 and wh.sum() == 0.0


def test_synth_dataset_contract() -> None:
    ds = SynthDataset(length=4, seed=3)
    assert len(ds) == 4
    img, hm, wh, off = ds[0]
    assert img.shape == (3, IMG_H, IMG_W)
    assert hm.shape == (NUM_CLASSES, GRID_H, GRID_W)
    assert wh.shape == off.shape == (2, GRID_H, GRID_W)
    # Повторное обращение с теми же seed/epoch даёт тот же кадр
    img2, _, _, _ = ds[0]
    assert np.array_equal(img, img2)
    # Смена эпохи меняет кадр
    ds.set_epoch(1)
    img3, _, _, _ = ds[0]
    assert not np.array_equal(img, img3)


def test_real_dataset(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    rng = np.random.default_rng(0)
    for i in range(2):
        img = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
        cv2.imwrite(str(images / f"f{i}.png"), img)
    (labels / "f0.json").write_text(json.dumps({"boxes": [[0, 640, 360, 40, 40], [1, 200, 200, 160, 120]]}),
                                    encoding="utf-8")

    ds = RealDataset(tmp_path, augment=False)
    assert len(ds) == 2
    img, hm, wh, off = ds[0]
    assert img.shape == (3, IMG_H, IMG_W)
    scale = IMG_W / 1280.0
    ix, iy = int(640 * scale // STRIDE), int(360 * scale // STRIDE)
    assert hm[0, iy, ix] == pytest.approx(1.0)
    assert wh[0, iy, ix] == pytest.approx(np.log(40 * scale), rel=1e-4)

    # Без метки кадр не падает и даёт пустые таргеты
    _, hm1, _, _ = ds[1]
    assert hm1.sum() == 0.0


def test_real_dataset_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        RealDataset(tmp_path / "nope")


def test_concat_dataset() -> None:
    a = SynthDataset(length=3, seed=1)
    b = SynthDataset(length=2, seed=2)
    c = ConcatDataset([a, b])
    assert len(c) == 5
    img_c, _, _, _ = c[3]
    img_b, _, _, _ = b[0]
    assert np.array_equal(img_c, img_b)
    # Отрицательный индекс
    img_neg, _, _, _ = c[-1]
    img_last, _, _, _ = b[-1]
    assert np.array_equal(img_neg, img_last)
    with pytest.raises(IndexError):
        _ = c[5]
