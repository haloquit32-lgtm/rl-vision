"""Тесты ONNX-бэкенда: совпадение с torch и API-контракт."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rlvision.config import IMG_H, IMG_W
from rlvision.onnx_runtime import OnnxVision, default_onnx_path
from rlvision.synth import generate_scene

onnx_path = default_onnx_path()
onnx_available = pytest.mark.skipif(not onnx_path.is_file(), reason="нет rlvision.onnx")


def test_default_onnx_path_is_next_to_pt() -> None:
    assert default_onnx_path().name == "rlvision.onnx"
    assert default_onnx_path().parent.name == "weights"


@onnx_available
def test_onnx_vision_metadata() -> None:
    vision = OnnxVision(threads=1)
    assert vision.n_params == 258231
    assert vision.trained_step > 0
    assert "mAP" in vision.metrics and vision.metrics["mAP"] > 0.9
    assert "onnxruntime" in vision.describe()


@onnx_available
def test_onnx_finds_objects_and_coords_in_frame() -> None:
    vision = OnnxVision(threads=1)
    scene = generate_scene(seed=11, width=IMG_W * 4, height=IMG_H * 4)
    dets = vision.predict(scene.image)
    assert dets, "детекций нет на чистом синтетическом кадре"
    h, w = scene.image.shape[:2]
    for d in dets:
        assert 0 <= d.cls < 3
        x1, y1, x2, y2 = d.xyxy
        assert x2 > x1 and y2 > y1
        assert x1 >= -1 and x2 <= w + 1 and y1 >= -1 and y2 <= h + 1


@onnx_available
def test_onnx_batch_matches_single() -> None:
    vision = OnnxVision(threads=1)
    frames = [generate_scene(seed=s).image for s in (5, 6, 7)]
    batch = vision.predict_batch(frames)
    assert len(batch) == 3
    for frame, dets in zip(frames, batch, strict=True):
        single = vision.predict(frame)
        assert len(dets) == len(single)
        for a, b in zip(dets, single, strict=True):
            assert a.cls == b.cls
            assert a.score == pytest.approx(b.score, abs=1e-3)
            assert a.cx == pytest.approx(b.cx, abs=0.2)


@onnx_available
def test_onnx_matches_torch_detections() -> None:
    """ONNX и torch должны давать одинаковые детекции на одних и тех же кадрах."""
    pytest.importorskip("torch")
    from rlvision.infer import Vision

    onnx_v = OnnxVision(threads=1)
    torch_v = Vision(threads=1)
    for seed in (21, 22, 23):
        frame = generate_scene(seed=seed).image
        a = sorted((d.cls, round(d.cx, 1), round(d.cy, 1)) for d in onnx_v.predict(frame))
        b = sorted((d.cls, round(d.cx, 1), round(d.cy, 1)) for d in torch_v.predict(frame))
        assert a == b, f"seed={seed}: onnx {a} != torch {b}"


@onnx_available
def test_onnx_validates_input() -> None:
    vision = OnnxVision(threads=1)
    with pytest.raises(ValueError):
        vision.predict(np.zeros((4, 4), dtype=np.uint8))
    assert vision.predict_batch([]) == []


def test_onnx_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        OnnxVision(weights=tmp_path / "nope.onnx")


@onnx_available
def test_cli_auto_and_forced_backend(capsys) -> None:
    from rlvision.cli import main

    assert main(["info", "--threads", "1"]) == 0
    assert "onnxruntime" in capsys.readouterr().out
    assert main(["info", "--threads", "1", "--backend", "torch"]) == 0
    out = capsys.readouterr().out
    assert "onnxruntime" not in out and "параметров" in out
