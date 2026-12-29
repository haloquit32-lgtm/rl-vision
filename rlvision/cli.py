"""Единая командная строка RL Vision.

Команды:
    see         захват экрана/окна и показ детекций в реальном времени
    demo        демонстрация на синтетических кадрах (без игры)
    image       детекция на одном изображении
    video       детекция на видеофайле
    eval        оценка качества на синтетическом (или реальном) наборе
    train       обучение/дообучение сети
    collect     записать кадры с экрана для дообучения
    autolabel   разметить записанные кадры HSV-детектором
    info        сведения о весах и модели
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from rlvision import __version__
from rlvision.config import CLASSES, DEFAULT_CONF_THRESHOLD, IMG_H, IMG_W, WEIGHTS_PATH

# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------


def _open_writer(path: str, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if out_path.suffix.lower() == ".mp4" else "MJPG"))
    writer = cv2.VideoWriter(str(out_path), fourcc, max(1.0, fps), size)
    if not writer.isOpened():
        raise RuntimeError(f"Не удалось открыть видеофайл для записи: {path}")
    return writer


def _print_legend() -> None:
    print("Классы: " + ", ".join(f"{i}={name}" for i, name in enumerate(CLASSES)))
    print("Управление окном: Q/ESC — выход, S — сохранить кадр")


def _load_vision(weights: str | None, conf: float, threads: int | None, backend: str = "auto"):
    """Загрузить детектор: ONNX Runtime (быстрый, без torch) или PyTorch.

    ``backend``: ``auto`` — ONNX, если рядом с весами есть ``.onnx``, иначе torch;
    ``onnx`` / ``torch`` — принудительно.
    """
    if backend in ("auto", "onnx"):
        onnx_path: Path | None = None
        try:
            from rlvision.onnx_runtime import OnnxVision, default_onnx_path
        except ImportError:
            if backend == "onnx":
                raise
            OnnxVision = None  # type: ignore[assignment]
        if OnnxVision is not None:
            onnx_path = Path(weights).with_suffix(".onnx") if weights else default_onnx_path()
            if onnx_path.is_file():
                return OnnxVision(weights=onnx_path, conf_threshold=conf, threads=threads)
            if backend == "onnx":
                raise FileNotFoundError(f"ONNX-модель не найдена: {onnx_path}")

    from rlvision.infer import Vision

    return Vision(weights=weights or None, conf_threshold=conf, threads=threads)


# ---------------------------------------------------------------------------
# Команды
# ---------------------------------------------------------------------------


def cmd_see(args: argparse.Namespace) -> int:
    """Захват экрана/окна и детекция в реальном времени."""
    from rlvision.capture import ScreenCapture, find_window_region, fit_16_9, parse_region, resize_max
    from rlvision.visualize import draw_detections

    region = parse_region(args.region)
    if region is None and args.window:
        region = find_window_region(args.window)
        if region is None:
            print(f"[warn] окно «{args.window}» не найдено, захватываю монитор {args.monitor}")
    vision = _load_vision(args.weights, args.conf, args.threads, getattr(args, "backend", "auto"))
    print(vision.describe())
    _print_legend()

    display = not args.no_display
    writer: cv2.VideoWriter | None = None
    os_dir = Path(args.record) if args.record else None
    if os_dir is not None:
        os_dir.mkdir(parents=True, exist_ok=True)

    frames = 0
    fps_ema: float | None = None
    t_prev = time.perf_counter()
    try:
        with ScreenCapture(region=region, monitor=args.monitor) as cap:
            while True:
                t_now = time.perf_counter()
                dt = max(1e-6, t_now - t_prev)
                t_prev = t_now
                fps_inst = 1.0 / dt
                fps_ema = fps_inst if fps_ema is None else 0.9 * fps_ema + 0.1 * fps_inst

                frame = fit_16_9(cap.grab())
                frame = resize_max(frame, args.max_width)
                if os_dir is not None:
                    cv2.imwrite(str(os_dir / f"frame_{frames:06d}.png"), frame)

                dets = vision.predict(frame)
                vis = draw_detections(frame, dets, fps=fps_ema, title="RL Vision")
                if args.save_video and writer is None:
                    writer = _open_writer(args.save_video, args.fps, (vis.shape[1], vis.shape[0]))
                if writer is not None:
                    writer.write(vis)

                if display:
                    cv2.imshow("RL Vision", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    if key == ord("s"):
                        shot = os_dir or Path(".")
                        shot.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(shot / f"shot_{frames:06d}.png"), vis)
                frames += 1
                if args.max_frames and frames >= args.max_frames:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    print(f"\nОбработано кадров: {frames}, средний FPS: {fps_ema or 0.0:.1f}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Демонстрация на синтетических кадрах."""
    from rlvision.synth import SynthRenderer
    from rlvision.visualize import draw_detections

    vision = _load_vision(args.weights, args.conf, args.threads, getattr(args, "backend", "auto"))
    renderer = SynthRenderer(IMG_W * 4, IMG_H * 4)
    rng = np.random.default_rng(args.seed)

    display = args.show and not args.no_display
    frames: list[np.ndarray] = []
    total_dets = 0
    t0 = time.perf_counter()
    for i in range(args.frames):
        scene = renderer.render(rng)
        dets = vision.predict(scene.image)
        total_dets += len(dets)
        vis = draw_detections(scene.image, dets, fps=None, title=f"RL Vision demo #{i + 1}")
        frames.append(vis)
        if display:
            cv2.imshow("RL Vision demo", vis)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
    elapsed = time.perf_counter() - t0
    if display:
        cv2.destroyAllWindows()
    print(f"Кадров: {len(frames)}, детекций: {total_dets}, "
          f"{elapsed / max(1, len(frames)) * 1000:.0f} мс/кадр (вкл. генерацию)")

    if args.out:
        out_path = Path(args.out)
        if out_path.suffix.lower() in {".mp4", ".avi"} and frames:
            writer = _open_writer(str(out_path), args.fps, (frames[0].shape[1], frames[0].shape[0]))
            for f in frames:
                writer.write(f)
            writer.release()
        elif frames:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cols = min(4, len(frames))
            rows = (len(frames) + cols - 1) // cols
            h, w = frames[0].shape[:2]
            grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
            for idx, f in enumerate(frames):
                r, c = divmod(idx, cols)
                grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = f
            cv2.imwrite(str(out_path), grid)
        print(f"Сохранено: {out_path}")
    return 0


def cmd_image(args: argparse.Namespace) -> int:
    """Детекция на одном изображении."""
    from rlvision.visualize import draw_detections

    image = cv2.imread(args.path, cv2.IMREAD_COLOR)
    if image is None:
        print(f"[error] Не удалось прочитать изображение: {args.path}", file=sys.stderr)
        return 1
    vision = _load_vision(args.weights, args.conf, args.threads, getattr(args, "backend", "auto"))
    t0 = time.perf_counter()
    dets = vision.predict(image)
    dt = (time.perf_counter() - t0) * 1000
    print(f"{args.path}: {len(dets)} детекций за {dt:.1f} мс")
    for d in dets:
        print(f"  {CLASSES[d.cls]:10s} score={d.score:.3f} center=({d.cx:.1f}, {d.cy:.1f}) "
              f"size=({d.w:.1f}x{d.h:.1f})")
    if args.out:
        vis = draw_detections(image, dets, title="RL Vision")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.out, vis)
        print(f"Сохранено: {args.out}")
    return 0


def cmd_video(args: argparse.Namespace) -> int:
    """Детекция на видеофайле."""
    from rlvision.visualize import draw_detections

    cap = cv2.VideoCapture(args.path)
    if not cap.isOpened():
        print(f"[error] Не удалось открыть видео: {args.path}", file=sys.stderr)
        return 1
    vision = _load_vision(args.weights, args.conf, args.threads, getattr(args, "backend", "auto"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer: cv2.VideoWriter | None = None
    display = args.show
    n = 0
    t0 = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = vision.predict(frame)
            vis = draw_detections(frame, dets, title="RL Vision")
            if args.out and writer is None:
                writer = _open_writer(args.out, fps, (vis.shape[1], vis.shape[0]))
            if writer is not None:
                writer.write(vis)
            if display:
                cv2.imshow("RL Vision", vis)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break
            n += 1
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    dt = time.perf_counter() - t0
    print(f"Кадров: {n}, {dt / max(1, n) * 1000:.1f} мс/кадр")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Оценка mAP@IoU на синтетическом и/или реальном наборе."""
    try:
        import torch
    except ImportError:
        print("[error] команда eval требует PyTorch: pip install torch", file=sys.stderr)
        return 1

    from rlvision.dataset import RealDataset
    from rlvision.model import CenterNet
    from rlvision.postproc import Detection, decode_heatmaps, mean_average_precision, split_output
    from rlvision.train import build_val_set, evaluate, load_checkpoint

    payload = load_checkpoint(args.weights or WEIGHTS_PATH)
    model = CenterNet()
    model.load_state_dict(payload["state_dict"])
    model.eval()

    result: dict[str, float] = {}
    if not args.data:
        val_items = build_val_set(args.size, seed=args.seed)
        result = evaluate(model, val_items, conf_threshold=args.conf, iou_thr=args.iou)
        print(f"Синтетика ({args.size} кадров): " +
              ", ".join(f"{k}={v:.4f}" for k, v in result.items()))
    else:
        real_ds = RealDataset(args.data, augment=False)
        preds: list[list[Detection]] = []
        gts: list[list[tuple[int, float, float, float, float]]] = []
        images = []
        for i in range(len(real_ds)):
            img_t, _, _, _ = real_ds[i]
            images.append(torch.from_numpy(img_t))
            boxes = real_ds.samples[i][1]
            gts.append([(b.cls, b.cx, b.cy, b.w, b.h) for b in boxes])
        with torch.no_grad():
            for start in range(0, len(images), 16):
                batch = torch.stack(images[start:start + 16])
                outs = model(batch).numpy()
                for i in range(len(batch)):
                    hm, wh, off = split_output(outs[i])
                    preds.append(decode_heatmaps(hm, wh, off, threshold=args.conf))
        result = mean_average_precision(preds, gts, iou_thr=args.iou)
        print(f"Реальные данные ({len(images)} кадров): " +
              ", ".join(f"{k}={v:.4f}" for k, v in result.items()))
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Метрики записаны: {args.json}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[error] обучение требует PyTorch: pip install torch", file=sys.stderr)
        return 1

    from rlvision.train import main as train_main

    return int(train_main(args.extra) or 0)


def cmd_collect(args: argparse.Namespace) -> int:
    from rlvision.capture import find_window_region, parse_region
    from rlvision.dataset_tools import collect_frames

    region = parse_region(args.region)
    if region is None and args.window:
        region = find_window_region(args.window)
    saved = collect_frames(args.out, seconds=args.seconds, fps=args.fps, region=region, monitor=args.monitor)
    print(f"Сохранено кадров: {saved} → {Path(args.out) / 'images'}")
    return 0


def cmd_autolabel(args: argparse.Namespace) -> int:
    from rlvision.dataset_tools import autolabel_dir

    stats = autolabel_dir(args.data, preview_dir=args.previews,
                          max_frames=args.max_frames, min_score=args.min_score)
    print("Разметка завершена: " + json.dumps(stats, ensure_ascii=False))
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    print(f"RL Vision {__version__}")
    vision = _load_vision(args.weights, DEFAULT_CONF_THRESHOLD, args.threads,
                          getattr(args, "backend", "auto"))
    print(vision.describe())
    model = getattr(vision, "model", None)
    if model is not None:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"параметров: {n_params} (parameters: {n_params})")
        import torch

        dummy = torch.zeros(1, 3, IMG_H, IMG_W)
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(10):
                model(dummy)
            print(f"инференс (CPU): {(time.perf_counter() - t0) / 10 * 1000:.1f} мс/кадр")
    else:
        n_params = int(getattr(vision, "n_params", 0) or 0)
        if n_params:
            print(f"параметров: {n_params} (parameters: {n_params})")
        frame = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        vision.predict(frame)  # прогрев сессии
        t0 = time.perf_counter()
        for _ in range(10):
            vision.predict(frame)
        print(f"инференс (CPU, ONNX): {(time.perf_counter() - t0) / 10 * 1000:.1f} мс/кадр")
    return 0


# ---------------------------------------------------------------------------
# Парсер аргументов
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rlvision", description="RL Vision — компьютерное зрение для Rocket League")
    p.add_argument("--version", action="version", version=f"rlvision {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--weights", default=None, help="путь к .pt/.onnx с весами (по умолчанию встроенные)")
        sp.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD, help="порог уверенности")
        sp.add_argument("--threads", type=int, default=None, help="число потоков CPU")
        sp.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto",
                        help="движок инференса: auto (ONNX, если есть .onnx, иначе torch)")

    sp = sub.add_parser("see", help="захват экрана и детекция в реальном времени")
    add_common(sp)
    sp.add_argument("--region", default=None, help="область захвата x,y,w,h")
    sp.add_argument("--window", default=None, help="подстрока заголовка окна (Windows)")
    sp.add_argument("--monitor", type=int, default=1, help="номер монитора для mss (1 — основной)")
    sp.add_argument("--max-width", type=int, default=960, help="макс. ширина кадра до инференса")
    sp.add_argument("--no-display", action="store_true", help="не открывать окно (для серверов)")
    sp.add_argument("--record", default=None, help="папка для сохранения исходных кадров")
    sp.add_argument("--save-video", default=None, help="путь к mp4 для записи результата")
    sp.add_argument("--max-frames", type=int, default=0, help="остановиться после N кадров (0 — бесконечно)")
    sp.add_argument("--fps", type=float, default=30.0, help="fps для записи видео")
    sp.set_defaults(func=cmd_see)

    sp = sub.add_parser("demo", help="демо на синтетических кадрах")
    add_common(sp)
    sp.add_argument("--frames", type=int, default=8)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default=None, help="сохранить сетку (.png/.jpg) или видео (.mp4/.avi)")
    sp.add_argument("--fps", type=float, default=8.0)
    sp.add_argument("--show", action="store_true", help="показать в окне")
    sp.add_argument("--no-display", action="store_true")
    sp.set_defaults(func=cmd_demo)

    sp = sub.add_parser("image", help="детекция на изображении")
    add_common(sp)
    sp.add_argument("path")
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_image)

    sp = sub.add_parser("video", help="детекция на видео")
    add_common(sp)
    sp.add_argument("path")
    sp.add_argument("--out", default=None)
    sp.add_argument("--show", action="store_true")
    sp.add_argument("--max-frames", type=int, default=0)
    sp.set_defaults(func=cmd_video)

    sp = sub.add_parser("eval", help="оценка mAP")
    add_common(sp)
    sp.add_argument("--size", type=int, default=128, help="размер синтетической выборки")
    sp.add_argument("--seed", type=int, default=12345)
    sp.add_argument("--iou", type=float, default=0.5)
    sp.add_argument("--data", default=None, help="папка с реальными размеченными кадрами")
    sp.add_argument("--json", default=None, help="файл для записи метрик")
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("train", help="обучение сети (аргументы передаются в rlvision.train)")
    sp.add_argument("extra", nargs=argparse.REMAINDER)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("collect", help="записать кадры с экрана")
    sp.add_argument("--out", required=True)
    sp.add_argument("--seconds", type=float, default=15.0)
    sp.add_argument("--fps", type=float, default=3.0)
    sp.add_argument("--region", default=None)
    sp.add_argument("--window", default=None)
    sp.add_argument("--monitor", type=int, default=1)
    sp.set_defaults(func=cmd_collect)

    sp = sub.add_parser("autolabel", help="псевдоразметка записанных кадров HSV-детектором")
    sp.add_argument("--data", required=True)
    sp.add_argument("--previews", default=None)
    sp.add_argument("--max-frames", type=int, default=None)
    sp.add_argument("--min-score", type=float, default=0.5)
    sp.set_defaults(func=cmd_autolabel)

    sp = sub.add_parser("info", help="сведения о модели и весах")
    sp.add_argument("--weights", default=None)
    sp.add_argument("--threads", type=int, default=None)
    sp.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto")
    sp.set_defaults(func=cmd_info)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\nПрервано пользователем")
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI должен показывать понятную ошибку
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
