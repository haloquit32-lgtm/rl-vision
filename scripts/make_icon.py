"""Генерация иконки приложения (assets/icon.ico) без внешних зависимостей.

Рисует узнаваемый знак RL Vision: тёмный фон, перспективное поле,
мяч и две машины. Результат — многоразмерный .ico с PNG-кадрами (Vista+).
"""

from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np

SIZES = (256, 64, 32, 16)


def draw_icon(size: int = 256) -> np.ndarray:
    """Нарисовать иконку в BGR (size x size)."""
    s = float(size)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = (26, 17, 11)  # тёмный фон #0b111a

    def px(v: float) -> int:
        return int(round(v * s))

    # Перспективное поле (трапеция).
    field = np.array([
        [px(0.20), px(0.30)],
        [px(0.80), px(0.30)],
        [px(1.02), px(1.00)],
        [px(-0.02), px(1.00)],
    ], dtype=np.int32)
    cv2.fillPoly(img, [field], (58, 138, 52), cv2.LINE_AA)
    cv2.polylines(img, [field], True, (235, 240, 235), max(1, px(0.02)), cv2.LINE_AA)

    # Линии поля.
    cv2.line(img, (px(0.5), px(0.30)), (px(0.5), px(1.0)), (235, 240, 235), max(1, px(0.018)), cv2.LINE_AA)
    cv2.ellipse(img, (px(0.5), px(0.62)), (px(0.13), px(0.07)), 0, 0, 360,
                (235, 240, 235), max(1, px(0.014)), cv2.LINE_AA)

    # Ворота по краям.
    cv2.rectangle(img, (px(0.10), px(0.30)), (px(0.20), px(0.52)), (250, 120, 30), max(1, px(0.02)))
    cv2.rectangle(img, (px(0.80), px(0.30)), (px(0.90), px(0.52)), (30, 130, 250), max(1, px(0.02)))

    # Машины.
    cv2.ellipse(img, (px(0.33), px(0.72)), (px(0.10), px(0.055)), -20, 0, 360, (250, 118, 25), -1, cv2.LINE_AA)
    cv2.ellipse(img, (px(0.68), px(0.84)), (px(0.11), px(0.06)), 25, 0, 360, (22, 122, 250), -1, cv2.LINE_AA)

    # Мяч в центре.
    cy, cx, r = px(0.52), px(0.50), px(0.13)
    cv2.circle(img, (cx, cy), r, (230, 236, 244), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, (48, 52, 60), max(1, px(0.02)), cv2.LINE_AA)
    cv2.circle(img, (cx - px(0.04), cy - px(0.04)), max(1, px(0.03)), (255, 255, 255), -1, cv2.LINE_AA)
    for ang in (0.6, 2.6, 4.4):
        cv2.circle(img, (int(cx + np.cos(ang) * r * 0.5), int(cy + np.sin(ang) * r * 0.5)),
                   max(1, px(0.035)), (48, 52, 60), -1, cv2.LINE_AA)
    return img


def _decode_rgba(png_bytes: bytes) -> bytes:
    return png_bytes


def write_ico(path: str | Path, sizes: tuple[int, ...] = SIZES) -> Path:
    """Записать многоразмерный .ico с PNG-кадрами (поддерживается Windows Vista+)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[int, bytes]] = []
    for size in sizes:
        img = draw_icon(size)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("Не удалось закодировать PNG")
        frames.append((size, buf.tobytes()))

    header = struct.pack("<HHH", 0, 1, len(frames))
    dir_entries = b""
    payload = b""
    offset = 6 + 16 * len(frames)
    for size, data in frames:
        dim = 0 if size >= 256 else size
        dir_entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        payload += data
        offset += len(data)
    path.write_bytes(header + dir_entries + payload)
    return path


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ico = write_ico(root / "assets" / "icon.ico")
    preview = draw_icon(256)
    cv2.imwrite(str(root / "assets" / "icon.png"), preview)
    print(f"Готово: {ico} ({ico.stat().st_size} байт)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
