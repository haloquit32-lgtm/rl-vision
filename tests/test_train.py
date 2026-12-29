"""Смоук-тест цикла обучения (несколько шагов, без ожидания сходимости)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rlvision.dataset import SynthDataset
from rlvision.losses import detector_loss
from rlvision.model import CenterNet
from rlvision.train import TrainConfig, build_lr_lambda, load_checkpoint, train


def test_lr_lambda_warmup_and_decay() -> None:
    fn = build_lr_lambda(steps=100, warmup=10)
    assert fn(0) == pytest.approx(0.1)
    assert fn(9) == pytest.approx(1.0)
    mid = fn(55)
    end = fn(100)
    assert 0.0 < end <= 0.06
    assert mid >= end
    # Маленькое число шагов не ломает разогрев
    fn2 = build_lr_lambda(steps=2, warmup=1000)
    assert 0.0 < fn2(0) <= 1.0 and 0.0 < fn2(1) <= 1.0


def test_train_smoke(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = TrainConfig(
        steps=3, batch=4, lr=1e-3, eval_every=3, log_every=1, val_size=4,
        out=str(tmp_path / "w.pt"), threads=1, warmup=2,
    )
    summary = train(cfg)
    assert summary["steps"] == 3
    assert (tmp_path / "w.pt").is_file()
    assert (tmp_path / "w_best.pt").is_file()
    payload = load_checkpoint(tmp_path / "w.pt")
    assert payload["step"] == 3
    assert payload["config"]["img_w"] == 192
    assert "mAP" in payload["metrics"]


def test_loss_decreases_on_tiny_overfit() -> None:
    """На одном фиксированном батче лосс должен заметно упасть за 30 шагов."""
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = CenterNet()
    dataset = SynthDataset(length=4, seed=5)
    images, hm, wh, off = zip(*(dataset[i] for i in range(4)), strict=True)
    import numpy as np

    xb = torch.from_numpy(np.stack(images))
    hmb = torch.from_numpy(np.stack(hm))
    whb = torch.from_numpy(np.stack(wh))
    offb = torch.from_numpy(np.stack(off))

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    first, last = None, None
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss, comp = detector_loss(model(xb), hmb, whb, offb)
        loss.backward()
        opt.step()
        if first is None:
            first = comp["total"]
        last = comp["total"]
    assert first is not None and last is not None
    assert last < first * 0.5, f"лосс почти не упал: {first:.3f} → {last:.3f}"
