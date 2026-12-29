"""Экспорт обученной модели PyTorch → ONNX и проверка численного совпадения.

Использование:
    python scripts/export_onnx.py                 # rlvision/weights/rlvision.pt → rlvision.onnx
    python scripts/export_onnx.py --check         # после экспорта сравнить выходы torch и onnxruntime

ONNX-файл нужен для лёгкой exe-сборки (без torch, только onnxruntime).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlvision.config import IMG_H, IMG_W, WEIGHTS_PATH  # noqa: E402
from rlvision.model import CenterNet  # noqa: E402
from rlvision.train import load_checkpoint  # noqa: E402


def export(weights: Path, out: Path, opset: int = 17) -> Path:
    payload = load_checkpoint(weights)
    model = CenterNet()
    model.load_state_dict(payload["state_dict"])
    model.eval()

    dummy = torch.zeros(1, 3, IMG_H, IMG_W, dtype=torch.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(out),
        input_names=["image"], output_names=["output"],
        opset_version=opset, do_constant_folding=True,
        dynamic_axes={"image": {0: "batch"}, "output": {0: "batch"}},
        dynamo=False,
    )
    _write_metadata(out, payload, model)
    return out


def _write_metadata(out: Path, payload: dict, model: torch.nn.Module) -> None:
    """Записать в ONNX-граф метаданные (число параметров, шаг, метрики).

    Их читает OnnxVision через ``session.get_modelmeta().custom_metadata_map``,
    поэтому команда ``rlvision info`` показывает подробности и без torch.
    """
    try:
        import onnx
    except ImportError:  # метаданные необязательны
        return
    n_params = sum(p.numel() for p in model.parameters())
    meta = {"n_params": str(int(n_params)), "format": "rlvision-onnx-v1"}
    if payload.get("step") is not None:
        meta["step"] = str(int(payload["step"]))
    for k, v in (payload.get("metrics") or {}).items():
        if isinstance(v, (int, float)):
            meta[f"metric_{k}"] = f"{float(v):.6f}"
    m = onnx.load(str(out))
    for key, value in meta.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(m, str(out))


def check(weights: Path, onnx_path: Path, atol: float = 1e-3) -> float:
    """Сравнить выходы torch и onnxruntime на случайных входах. Возвращает max |diff|."""
    import onnxruntime as ort

    payload = load_checkpoint(weights)
    model = CenterNet()
    model.load_state_dict(payload["state_dict"])
    model.eval()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    max_diff = 0.0
    for _ in range(4):
        x = rng.standard_normal((2, 3, IMG_H, IMG_W)).astype(np.float32)
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).numpy()
        got = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        assert got.shape == ref.shape, f"форма выхода: onnx {got.shape}, torch {ref.shape}"
        max_diff = max(max_diff, float(np.abs(ref - got).max()))
    if max_diff > atol:
        raise SystemExit(f"ONNX не совпадает с torch: max|diff|={max_diff:.6f} > {atol}")
    return max_diff


def main() -> int:
    p = argparse.ArgumentParser(description="Экспорт RL Vision в ONNX")
    p.add_argument("--weights", default=str(WEIGHTS_PATH))
    p.add_argument("--out", default=None, help="куда сохранить .onnx (по умолчанию рядом с весами)")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--check", action="store_true", help="сравнить выходы с torch")
    args = p.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"Нет файла весов: {weights}")
    out = Path(args.out) if args.out else weights.with_name("rlvision.onnx")
    export(weights, out, opset=args.opset)
    size_kb = out.stat().st_size / 1024.0
    print(f"ONNX сохранён: {out} ({size_kb:.1f} КБ)")

    if args.check:
        diff = check(weights, out)
        print(f"Проверка torch vs onnxruntime: max|diff| = {diff:.6f} — OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
