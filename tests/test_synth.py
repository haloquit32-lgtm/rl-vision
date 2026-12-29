"""Тесты синтетического генератора кадров."""

from __future__ import annotations

import numpy as np
import pytest

from rlvision.config import IMG_H, IMG_W, NUM_CLASSES
from rlvision.synth import Box, SynthRenderer, boxes_to_array, generate_scene


def test_scene_shape_and_type() -> None:
    scene = generate_scene(seed=1)
    assert scene.image.shape == (IMG_H, IMG_W, 3)
    assert scene.image.dtype == np.uint8
    assert isinstance(scene.boxes, list) and len(scene.boxes) >= 1


def test_deterministic_by_seed() -> None:
    a = generate_scene(seed=7)
    b = generate_scene(seed=7)
    c = generate_scene(seed=8)
    assert np.array_equal(a.image, b.image)
    assert [tuple(vars(x).values()) for x in a.boxes] == [tuple(vars(x).values()) for x in b.boxes]
    assert not np.array_equal(a.image, c.image) or a.boxes != c.boxes


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_boxes_inside_frame_and_valid(seed: int) -> None:
    scene = generate_scene(seed=seed)
    for box in scene.boxes:
        assert 0 <= box.cls < NUM_CLASSES
        assert box.w > 0 and box.h > 0
        x1, y1, x2, y2 = box.xyxy
        assert -1e-6 <= x1 < x2 <= IMG_W + 1e-6
        assert -1e-6 <= y1 < y2 <= IMG_H + 1e-6


def test_boxes_look_like_objects() -> None:
    """У мяча bbox квадратный, у машин — вытянутый или квадратный, но крупнее мяча."""
    ball_sizes, car_sizes = [], []
    renderer = SynthRenderer()
    rng = np.random.default_rng(0)
    for _ in range(40):
        scene = renderer.render(rng)
        for b in scene.boxes:
            if b.cls == 0:
                ball_sizes.append((b.w, b.h))
            else:
                car_sizes.append((b.w, b.h))
    assert ball_sizes and car_sizes
    for w, h in ball_sizes:
        assert abs(w - h) < 1e-3
    assert np.median([w for w, _ in car_sizes]) > np.median([w for w, _ in ball_sizes])


def test_box_helpers() -> None:
    b = Box(1, 50.0, 40.0, 20.0, 10.0)
    assert b.xyxy == (40.0, 35.0, 60.0, 45.0)
    s = b.scaled(2.0, 0.5)
    assert (s.cx, s.cy, s.w, s.h) == (100.0, 20.0, 40.0, 5.0)
    assert b.clipped(100, 100) is not None
    assert Box(1, -50.0, -50.0, 10.0, 10.0).clipped(100, 100) is None


def test_boxes_to_array() -> None:
    arr = boxes_to_array([Box(0, 1.0, 2.0, 3.0, 4.0), Box(2, 5.0, 6.0, 7.0, 8.0)])
    assert arr.shape == (2, 5)
    assert arr.dtype == np.float32
    assert boxes_to_array([]).shape == (0, 5)


def test_renderer_is_fast_enough() -> None:
    import time

    renderer = SynthRenderer()
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for _ in range(10):
        renderer.render(rng)
    ms = (time.perf_counter() - t0) / 10 * 1000
    assert ms < 60.0, f"Рендер слишком медленный: {ms:.1f} мс"
