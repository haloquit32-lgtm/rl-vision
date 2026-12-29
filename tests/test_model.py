"""Тесты модели, лоссов и чекпоинтов."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rlvision.config import GRID_H, GRID_W, IMG_H, IMG_W, NUM_CLASSES, OUT_CHANNELS
from rlvision.dataset import make_targets
from rlvision.losses import detector_loss, focal_loss
from rlvision.model import CenterNet, model_size_bytes
from rlvision.synth import Box
from rlvision.train import CHECKPOINT_FORMAT, TrainConfig, load_checkpoint, save_checkpoint


@pytest.fixture(scope="module")
def model() -> CenterNet:
    torch.manual_seed(0)
    m = CenterNet()
    m.eval()
    return m


def test_forward_shape(model: CenterNet) -> None:
    with torch.no_grad():
        out = model(torch.zeros(2, 3, IMG_H, IMG_W))
    assert out.shape == (2, OUT_CHANNELS, GRID_H, GRID_W)


def test_forward_odd_size_is_supported(model: CenterNet) -> None:
    """Вход, у которого после /4 получается нечётный размер, не должен ломать сеть."""
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 110, 190))
    assert out.shape[-2:] == (GRID_H, GRID_W)


def test_model_is_compact(model: CenterNet) -> None:
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 1_000_000
    assert model_size_bytes(model) < 8 * 1024 * 1024


def test_loss_is_finite_and_backprops(model: CenterNet) -> None:
    model.train()
    torch.manual_seed(1)
    x = torch.randn(4, 3, IMG_H, IMG_W)
    boxes = [[Box(0, 40.0, 40.0, 12.0, 12.0), Box(1, 120.0, 60.0, 30.0, 20.0)] for _ in range(4)]
    targets = [make_targets(b) for b in boxes]
    hm = torch.from_numpy(np.stack([t[0] for t in targets]))
    wh = torch.from_numpy(np.stack([t[1] for t in targets]))
    off = torch.from_numpy(np.stack([t[2] for t in targets]))

    out = model(x)
    loss, comp = detector_loss(out, hm, wh, off)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert set(comp) == {"hm", "wh", "off", "total"}
    model.eval()


def test_focal_loss_behaviour() -> None:
    target = torch.zeros(1, 1, 4, 4)
    target[0, 0, 2, 2] = 1.0
    perfect = torch.full_like(target, -20.0)
    perfect[0, 0, 2, 2] = 20.0
    bad = torch.full_like(target, 5.0)
    bad[0, 0, 2, 2] = -5.0
    assert float(focal_loss(perfect, target)) < float(focal_loss(bad, target))
    assert torch.isfinite(focal_loss(torch.zeros_like(target), target))


def test_checkpoint_roundtrip(tmp_path: Path, model: CenterNet) -> None:
    path = tmp_path / "m.pt"
    step = 123
    metrics = {"mAP": 0.99, "ball": 0.98, "car_blue": 1.0, "car_orange": float("nan")}
    save_checkpoint(path, model, step, metrics, TrainConfig(steps=10))
    payload = load_checkpoint(path)
    assert payload["format"] == CHECKPOINT_FORMAT
    assert payload["step"] == step
    assert payload["metrics"]["mAP"] == pytest.approx(0.99)
    assert payload["metrics"]["car_orange"] is None  # NaN сериализуется как None
    assert payload["config"]["img_w"] == IMG_W

    restored = CenterNet()
    restored.load_state_dict(payload["state_dict"])
    restored.eval()
    x = torch.rand(1, 3, IMG_H, IMG_W)
    with torch.no_grad():
        assert torch.allclose(model(x), restored(x), atol=1e-5)


def test_checkpoint_rejects_bad_format(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save({"format": "other", "state_dict": {}}, path)
    with pytest.raises(ValueError):
        load_checkpoint(path)


def test_checkpoint_rejects_wrong_geometry(tmp_path: Path, model: CenterNet) -> None:
    path = tmp_path / "geo.pt"
    save_checkpoint(path, model, 0, {})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["config"]["img_w"] = 999
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_checkpoint(path)


def test_checkpoint_ignores_unknown_format_key(tmp_path: Path) -> None:
    path = tmp_path / "weird.pt"
    torch.save([1, 2, 3], path)
    with pytest.raises(ValueError):
        load_checkpoint(path)
