"""Тесты инференса и точки входа CLI (нужны обученные веса)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from rlvision.config import IMG_H, IMG_W, WEIGHTS_PATH
from rlvision.synth import generate_scene

weights_available = pytest.mark.skipif(not WEIGHTS_PATH.is_file(), reason="нет обученных весов")


@pytest.fixture(scope="module")
def vision():
    from rlvision.infer import Vision

    return Vision(conf_threshold=0.35, threads=1)


@weights_available
def test_predict_returns_detections_in_frame_pixels(vision) -> None:
    scene = generate_scene(seed=101, width=IMG_W * 4, height=IMG_H * 4)
    dets = vision.predict(scene.image)
    assert isinstance(dets, list)
    for d in dets:
        assert 0 <= d.cls < 3
        assert 0.0 <= d.score <= 1.0
        x1, y1, x2, y2 = d.xyxy
        assert x2 > x1 and y2 > y1
        assert x1 >= -1 and x2 <= scene.image.shape[1] + 1
        assert y1 >= -1 and y2 <= scene.image.shape[0] + 1


@weights_available
def test_predict_finds_ball_on_clean_scene(vision) -> None:
    from rlvision.postproc import box_iou

    hits, total = 0, 0
    for seed in range(150, 160):
        scene = generate_scene(seed=seed, width=IMG_W * 4, height=IMG_H * 4)
        ball_gt = [b for b in scene.boxes if b.cls == 0]
        if not ball_gt:
            continue
        total += 1
        dets = [d for d in vision.predict(scene.image) if d.cls == 0]
        if any(box_iou(d.xyxy, ball_gt[0].xyxy) > 0.3 for d in dets):
            hits += 1
    assert total > 0
    assert hits / total >= 0.8, f"мяч найден только в {hits}/{total} кадрах"


@weights_available
def test_predict_validates_input(vision) -> None:
    with pytest.raises(ValueError):
        vision.predict(np.zeros((10, 10), dtype=np.uint8))


@weights_available
def test_batch_matches_single(vision) -> None:
    scenes = [generate_scene(seed=s).image for s in (1, 2, 3)]
    batch = vision.predict_batch(scenes)
    assert len(batch) == 3
    for frame, dets_b in zip(scenes, batch, strict=True):
        dets_s = vision.predict(frame)
        assert len(dets_b) == len(dets_s)
        for a, b in zip(dets_b, dets_s, strict=True):
            assert a.cls == b.cls
            assert a.score == pytest.approx(b.score, abs=1e-4)
            assert a.cx == pytest.approx(b.cx, abs=1e-2)


@weights_available
def test_missing_weights_raises(tmp_path: Path) -> None:
    from rlvision.infer import Vision

    with pytest.raises(FileNotFoundError):
        Vision(weights=tmp_path / "nope.pt")


@weights_available
def test_cli_info(capsys) -> None:
    from rlvision.cli import main

    assert main(["info", "--threads", "1"]) == 0
    out = capsys.readouterr().out
    assert "RL Vision" in out and "параметров" in out


@weights_available
def test_cli_demo_saves_grid(tmp_path: Path, capsys) -> None:
    from rlvision.cli import main

    out_file = tmp_path / "grid.png"
    code = main(["demo", "--frames", "2", "--no-display", "--seed", "5", "--out", str(out_file), "--threads", "1"])
    assert code == 0
    assert out_file.is_file() and out_file.stat().st_size > 1000


@weights_available
def test_cli_image(tmp_path: Path, capsys) -> None:
    from rlvision.cli import main

    src = tmp_path / "in.png"
    cv2.imwrite(str(src), generate_scene(seed=3, width=IMG_W * 3, height=IMG_H * 3).image)
    out_file = tmp_path / "out.png"
    code = main(["image", str(src), "--out", str(out_file), "--threads", "1"])
    assert code == 0
    assert out_file.is_file()
    assert "детекций" in capsys.readouterr().out


@weights_available
def test_cli_image_missing_file(tmp_path: Path) -> None:
    from rlvision.cli import main

    assert main(["image", str(tmp_path / "nope.png")]) == 1


@weights_available
def test_cli_eval_writes_json(tmp_path: Path) -> None:
    from rlvision.cli import main

    out_json = tmp_path / "metrics.json"
    code = main(["eval", "--size", "8", "--json", str(out_json), "--threads", "1"])
    assert code == 0
    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    assert "mAP" in metrics
    assert 0.0 <= metrics["mAP"] <= 1.0


@weights_available
def test_cli_video(tmp_path: Path) -> None:
    from rlvision.cli import main

    src = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (IMG_W, IMG_H))
    for s in range(3):
        writer.write(generate_scene(seed=s).image)
    writer.release()

    out_file = tmp_path / "out.avi"
    assert main(["video", str(src), "--out", str(out_file), "--threads", "1"]) == 0
    assert out_file.is_file() and out_file.stat().st_size > 0


def test_cli_see_does_not_crash_without_display(monkeypatch, capsys) -> None:
    """see с заглушкой захвата (без реального экрана) должен корректно отработать 2 кадра."""
    pytest.importorskip("torch")
    if not WEIGHTS_PATH.is_file():
        pytest.skip("нет обученных весов")

    from rlvision import capture
    from rlvision.cli import main

    frames = [generate_scene(seed=s, width=IMG_W, height=IMG_H).image for s in range(3)]

    class FakeCapture:
        def __init__(self, region=None, monitor=1):
            self.i = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def grab(self):
            frame = frames[min(self.i, len(frames) - 1)]
            self.i += 1
            return frame

    monkeypatch.setattr(capture, "ScreenCapture", FakeCapture)
    code = main(["see", "--no-display", "--max-frames", "2", "--threads", "1"])
    assert code == 0
    assert "Обработано кадров: 2" in capsys.readouterr().out


def test_parse_region() -> None:
    from rlvision.capture import parse_region

    assert parse_region("10,20,300,200") == {"left": 10, "top": 20, "width": 300, "height": 200}
    assert parse_region("10 20 300 200") == {"left": 10, "top": 20, "width": 300, "height": 200}
    assert parse_region(None) is None
    with pytest.raises(ValueError):
        parse_region("1,2,3")
    with pytest.raises(ValueError):
        parse_region("1,2,0,4")


def test_fit_16_9_and_resize() -> None:
    from rlvision.capture import fit_16_9, resize_max

    wide = np.zeros((720, 1920, 3), dtype=np.uint8)
    assert fit_16_9(wide).shape == (720, 1280, 3)
    tall = np.zeros((1000, 1200, 3), dtype=np.uint8)
    h, w = fit_16_9(tall).shape[:2]
    assert abs(w / h - 16 / 9) < 0.01
    out = resize_max(np.zeros((720, 1920, 3), dtype=np.uint8), 960)
    assert out.shape == (360, 960, 3)
