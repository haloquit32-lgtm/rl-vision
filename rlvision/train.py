"""Обучение детектора RL Vision (синтетика + опционально реальные кадры).

Пример:
    python -m rlvision.train --steps 2500 --batch 16 --out rlvision/weights/rlvision.pt
    python -m rlvision.train --init weights/rlvision.pt --real-data data/real --steps 600
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rlvision.config import CLASSES, GRID_H, GRID_W, IMG_H, IMG_W, OUT_CHANNELS, STRIDE
from rlvision.dataset import ConcatDataset, RealDataset, SynthDataset, preprocess_bgr
from rlvision.losses import detector_loss
from rlvision.model import CenterNet
from rlvision.postproc import Detection, decode_heatmaps, mean_average_precision, split_output
from rlvision.synth import SynthRenderer, boxes_to_array

CHECKPOINT_FORMAT = "rlvision-v1"


@dataclass
class TrainConfig:
    steps: int = 2500
    batch: int = 16
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    seed: int = 42
    workers: int = 0
    eval_every: int = 250
    log_every: int = 50
    val_size: int = 128
    conf_threshold: float = 0.35
    out: str = "rlvision/weights/rlvision.pt"
    init_from: str = ""
    real_data: str = ""
    threads: int = 2
    grad_clip: float = 10.0
    warmup: int = 150


def build_val_set(size: int, seed: int = 12345) -> list[tuple[np.ndarray, np.ndarray]]:
    """Фиксированный валидационный набор (изображение float32 CHW + GT [N,5])."""
    items: list[tuple[np.ndarray, np.ndarray]] = []
    renderer = SynthRenderer(IMG_W, IMG_H)
    for i in range(size):
        rng = np.random.default_rng(seed + i)
        scene = renderer.render(rng)
        items.append((preprocess_bgr(scene.image), boxes_to_array(scene.boxes)))
    return items


def evaluate(model: torch.nn.Module, val_items: Sequence[tuple[np.ndarray, np.ndarray]],
             conf_threshold: float = 0.35, batch_size: int = 16, iou_thr: float = 0.5) -> dict[str, float]:
    """Посчитать mAP@0.5 (и AP по классам) на валидационном наборе."""
    was_training = model.training
    model.eval()
    predictions: list[list[Detection]] = []
    ground_truths: list[list[tuple[int, float, float, float, float]]] = []

    with torch.no_grad():
        for start in range(0, len(val_items), batch_size):
            chunk = val_items[start:start + batch_size]
            x = torch.from_numpy(np.stack([c[0] for c in chunk]))
            out = model(x).numpy()
            for i in range(len(chunk)):
                hm, wh, off = split_output(out[i])
                predictions.append(decode_heatmaps(hm, wh, off, threshold=conf_threshold))
                gt = chunk[i][1]
                ground_truths.append([(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in gt])

    if was_training:
        model.train()
    return mean_average_precision(predictions, ground_truths, iou_thr=iou_thr)


def save_checkpoint(path: str | Path, model: CenterNet, step: int, metrics: dict[str, float],
                    config: TrainConfig | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "config": {
            "classes": list(CLASSES),
            "img_w": IMG_W,
            "img_h": IMG_H,
            "stride": STRIDE,
            "grid_w": GRID_W,
            "grid_h": GRID_H,
            "out_channels": OUT_CHANNELS,
            "arch": "centernet-lite",
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "step": int(step),
        "metrics": {k: (None if (isinstance(v, float) and math.isnan(v)) else float(v)) for k, v in metrics.items()},
        "train_config": asdict(config) if config is not None else None,
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """Загрузить чекпоинт с проверкой формата и геометрии."""
    payload = torch.load(str(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: неизвестный формат чекпоинта")
    cfg = payload.get("config", {})
    expected = {"img_w": IMG_W, "img_h": IMG_H, "stride": STRIDE, "out_channels": OUT_CHANNELS}
    for key, value in expected.items():
        if key in cfg and int(cfg[key]) != int(value):
            raise ValueError(f"{path}: несовпадение {key}: в чекпоинте {cfg[key]}, ожидается {value}")
    return payload


def build_lr_lambda(steps: int, warmup: int) -> Any:
    """Косинусный график LR с линейным разогревом."""
    warmup = max(1, min(warmup, steps // 4 if steps > 4 else 1))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(1.0, float(step - warmup) / float(max(1, steps - warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def train(cfg: TrainConfig) -> dict[str, Any]:
    """Основной цикл обучения. Возвращает итоговые метрики и путь к чекпоинту."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.threads > 0:
        torch.set_num_threads(int(cfg.threads))

    model = CenterNet()
    if cfg.init_from:
        payload = load_checkpoint(cfg.init_from)
        model.load_state_dict(payload["state_dict"])
        print(f"[init] загружены веса из {cfg.init_from} (step={payload.get('step')})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_lr_lambda(cfg.steps, cfg.warmup))

    # Данные: синтетика «на лету» + опционально реальные размеченные кадры.
    steps_per_epoch = max(1, min(200, cfg.steps))
    synth_len = steps_per_epoch * cfg.batch
    datasets: list[Any] = [SynthDataset(length=synth_len, seed=cfg.seed)]
    if cfg.real_data:
        real_ds = RealDataset(cfg.real_data, augment=True, seed=cfg.seed + 7)
        datasets.append(real_ds)
        print(f"[data] синтетика {synth_len} кадров/эпоху + реальные: {len(real_ds)} кадров")
    dataset: Any = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg.batch, shuffle=False, drop_last=True,
        num_workers=cfg.workers, persistent_workers=False,
    )

    print("[val] генерация валидационного набора...")
    val_items = build_val_set(cfg.val_size)
    metrics = evaluate(model, val_items, conf_threshold=cfg.conf_threshold)
    print(f"[val] старт: mAP@0.5={metrics['mAP']:.4f}")

    best_map = metrics["mAP"] if not math.isnan(metrics["mAP"]) else -1.0
    best_path = Path(cfg.out).with_name(Path(cfg.out).stem + "_best.pt")
    save_checkpoint(cfg.out, model, 0, metrics, cfg)
    save_checkpoint(best_path, model, 0, metrics, cfg)

    model.train()
    step = 0
    ema_loss = 0.0
    t_start = time.time()
    t_log = t_start
    epoch = 0

    while step < cfg.steps:
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        epoch += 1
        for batch in loader:
            if step >= cfg.steps:
                break
            images, hm, wh, off = (torch.from_numpy(np.asarray(b)) for b in batch)
            optimizer.zero_grad(set_to_none=True)
            output = model(images)
            loss, comp = detector_loss(output, hm, wh, off)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1

            ema_loss = comp["total"] if step == 1 else 0.9 * ema_loss + 0.1 * comp["total"]
            if step % cfg.log_every == 0 or step == 1:
                now = time.time()
                speed = (now - t_log) / (cfg.log_every if step > 1 else 1)
                t_log = now
                lr_now = scheduler.get_last_lr()[0]
                print(f"step {step:5d}/{cfg.steps} | loss {ema_loss:7.4f} "
                      f"(hm {comp['hm']:.3f} wh {comp['wh']:.3f} off {comp['off']:.3f}) | "
                      f"lr {lr_now:.2e} | {speed * 1000:.0f} мс/шаг", flush=True)

            if step % cfg.eval_every == 0 or step == cfg.steps:
                metrics = evaluate(model, val_items, conf_threshold=cfg.conf_threshold)
                model.train()
                m = metrics["mAP"]
                print(f"[val] step {step}: mAP@0.5={m:.4f} "
                      f"(ball {metrics['ball']:.3f}, blue {metrics['car_blue']:.3f}, orange {metrics['car_orange']:.3f})",
                      flush=True)
                save_checkpoint(cfg.out, model, step, metrics, cfg)
                if not math.isnan(m) and m > best_map:
                    best_map = m
                    save_checkpoint(best_path, model, step, metrics, cfg)
                    print(f"[val] новый лучший mAP={m:.4f} → {best_path}")

    elapsed = time.time() - t_start
    summary = {
        "steps": cfg.steps,
        "elapsed_sec": round(elapsed, 1),
        "best_mAP": round(float(best_map), 4),
        "last_metrics": {k: (None if math.isnan(v) else round(v, 4)) for k, v in metrics.items()},
        "weights": str(cfg.out),
        "best_weights": str(best_path),
    }
    print("[done]", json.dumps(summary, ensure_ascii=False))
    return summary


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    p = argparse.ArgumentParser(description="Обучение детектора RL Vision")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-size", type=int, default=128)
    p.add_argument("--out", type=str, default="rlvision/weights/rlvision.pt")
    p.add_argument("--init", dest="init_from", type=str, default="")
    p.add_argument("--real-data", type=str, default="")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--warmup", type=int, default=150)
    a = p.parse_args(argv)
    return TrainConfig(
        steps=a.steps, batch=a.batch, lr=a.lr, weight_decay=a.weight_decay, seed=a.seed,
        workers=a.workers, eval_every=a.eval_every, log_every=a.log_every, val_size=a.val_size,
        out=a.out, init_from=a.init_from, real_data=a.real_data, threads=a.threads, warmup=a.warmup,
    )


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
