"""Тесты HSV-детектора и инструментов разметки."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from rlvision.config import BALL, CAR_BLUE, CAR_ORANGE
from rlvision.detector import SPECS, detect_hsv
from rlvision.dataset_tools import autolabel_dir, detections_to_rows, dataset_summary
from rlvision.postproc import Detection


def _blank(width: int = 640, height: int = 360) -> np.ndarray:
    return np.full((height, width, 3), (40, 90, 45), dtype=np.uint8)  # тёмно-зелёное поле


def test_empty_frame_has_no_detections() -> None:
    assert detect_hsv(_blank()) == []


def test_detects_ball_by_color() -> None:
    img = _blank()
    cv2.circle(img, (320, 200), 14, (225, 232, 240), -1, cv2.LINE_AA)  # светлый мяч
    dets = detect_hsv(img)
    balls = [d for d in dets if d.cls == BALL]
    assert balls, "мяч не найден"
    top = max(balls, key=lambda d: d.score)
    assert top.cx == pytest.approx(320, abs=4)
    assert top.cy == pytest.approx(200, abs=4)
    assert 24 <= top.w <= 34


def test_detects_blue_and_orange_cars() -> None:
    img = _blank()
    cv2.rectangle(img, (100, 100), (150, 135), (250, 110, 20), -1)   # синяя машина (BGR)
    cv2.rectangle(img, (420, 180), (465, 210), (20, 120, 250), -1)   # оранжевая машина
    dets = detect_hsv(img)
    blues = [d for d in dets if d.cls == CAR_BLUE]
    oranges = [d for d in dets if d.cls == CAR_ORANGE]
    assert blues and oranges
    assert blues[0].cx == pytest.approx(125, abs=6)
    assert oranges[0].cx == pytest.approx(442.5, abs=6)


def test_small_noise_is_ignored() -> None:
    img = _blank()
    for i in range(40):
        x, y = 30 + i * 13, 40 + (i * 37) % 250
        cv2.circle(img, (x, y), 1, (255, 255, 255), -1)
    dets = detect_hsv(img)
    assert all(d.cls != BALL for d in dets)


def test_works_on_large_frame() -> None:
    img = cv2.resize(_blank(1280, 720), (1280, 720))
    img = np.full((720, 1280, 3), (40, 90, 45), dtype=np.uint8)
    cv2.circle(img, (640, 400), 24, (228, 234, 242), -1, cv2.LINE_AA)
    dets = detect_hsv(img)
    balls = [d for d in dets if d.cls == BALL]
    assert balls
    assert balls[0].cx == pytest.approx(640, abs=8)


def test_invalid_input() -> None:
    with pytest.raises(ValueError):
        detect_hsv(np.zeros((10, 10), dtype=np.uint8))


def test_specs_are_complete() -> None:
    assert set(SPECS) == {BALL, CAR_BLUE, CAR_ORANGE}
    for spec in SPECS.values():
        assert 0 <= spec.h_lo <= spec.h_hi <= 179
        assert 0 <= spec.s_lo <= spec.s_hi <= 255
        assert 0 <= spec.v_lo <= spec.v_hi <= 255


def test_detections_to_rows() -> None:
    rows = detections_to_rows([Detection(BALL, 0.9, 10.5, 20.25, 8.0, 8.0)])
    assert rows == [[BALL, 10.5, 20.25, 8.0, 8.0]]


def test_autolabel_creates_labels(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    img = _blank()
    cv2.circle(img, (320, 200), 14, (228, 234, 242), -1)
    cv2.rectangle(img, (100, 100), (150, 135), (250, 110, 20), -1)
    cv2.imwrite(str(images / "a.png"), img)
    cv2.imwrite(str(images / "b.png"), _blank())

    previews = tmp_path / "previews"
    stats = autolabel_dir(tmp_path, preview_dir=previews, min_score=0.0)
    assert stats["images"] == 2
    assert stats["ball"] >= 1
    assert stats["car_blue"] >= 1
    labels = sorted((tmp_path / "labels").glob("*.json"))
    assert len(labels) == 2
    payload = json.loads((tmp_path / "labels" / "a.json").read_text(encoding="utf-8"))
    assert payload["width"] == 640 and payload["height"] == 360
    assert payload["source"] == "hsv-autolabel"
    assert len(payload["boxes"]) >= 2
    assert (previews / "a.jpg").is_file()


def test_autolabel_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        autolabel_dir(tmp_path / "nope")


def test_dataset_summary(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images" / "a.png").write_bytes(b"x")
    (tmp_path / "labels" / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "images" / "notes.txt").write_text("ignore", encoding="utf-8")
    summary = dataset_summary(tmp_path)
    assert summary["images"] == 1 and summary["labels"] == 1
