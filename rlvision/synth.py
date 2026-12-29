"""Синтетический генератор кадров «поля Rocket League».

Генерирует изображения в перспективе: трапециевидное поле с разметкой,
ворота по краям, мяч, синюю и оранжевую машины. Для каждого кадра возвращает
точные bounding-box'ы объектов, что позволяет обучать детектор без ручной
разметки.

Сцена рисуется в рабочем разрешении 640x360 и уменьшается до размера входа
сети (по умолчанию 192x108) с интерполяцией INTER_AREA — это даёт
антиалиасинг и реалистичную «мелкость» далёких объектов.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from rlvision.config import BALL, CAR_BLUE, CAR_ORANGE, IMG_H, IMG_W

# Рабочее разрешение, в котором выполняется отрисовка сцены.
WORK_W: int = 640
WORK_H: int = 360


@dataclass(frozen=True)
class Box:
    """Прямоугольник объекта в пикселях изображения."""

    cls: int
    cx: float
    cy: float
    w: float
    h: float

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2)

    def scaled(self, sx: float, sy: float) -> Box:
        return Box(self.cls, self.cx * sx, self.cy * sy, self.w * sx, self.h * sy)

    def clipped(self, width: int, height: int) -> Box | None:
        """Обрезает объект по границам кадра; None, если видимая часть слишком мала."""
        x1, y1, x2, y2 = self.xyxy
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(width), x2), min(float(height), y2)
        w, h = x2 - x1, y2 - y1
        if w < 1.0 or h < 1.0:
            return None
        return Box(self.cls, (x1 + x2) / 2, (y1 + y2) / 2, w, h)


@dataclass
class Scene:
    """Сгенерированный кадр и его разметка."""

    image: np.ndarray  # BGR uint8, формы (out_h, out_w, 3)
    boxes: list[Box]


@dataclass(frozen=True)
class _Geometry:
    """Параметры перспективы поля."""

    y_top: float
    cx_top: float
    cx_bottom: float
    half_top: float
    half_bottom: float
    s_top: float

    def t(self, y: float) -> float:
        return float(np.clip((y - self.y_top) / max(1.0, WORK_H - self.y_top), 0.0, 1.0))

    def center_x(self, y: float) -> float:
        k = self.t(y)
        return self.cx_top + (self.cx_bottom - self.cx_top) * k

    def half_width(self, y: float) -> float:
        k = self.t(y)
        return self.half_top + (self.half_bottom - self.half_top) * k

    def x_left(self, y: float) -> float:
        return self.center_x(y) - self.half_width(y)

    def x_right(self, y: float) -> float:
        return self.center_x(y) + self.half_width(y)

    def scale_at(self, y: float) -> float:
        k = self.t(y)
        return self.s_top + (1.0 - self.s_top) * k


# ---------------------------------------------------------------------------
# Вспомогательные примитивы рисования
# ---------------------------------------------------------------------------


def _blend_ellipse(img: np.ndarray, center: tuple[float, float], axes: tuple[float, float],
                   angle: float, color: tuple[int, int, int], alpha: float) -> None:
    """Рисует полупрозрачный эллипс (тень/свечение) без выхода за границы."""
    h, w = img.shape[:2]
    cx, cy = center
    rx, ry = max(1.0, axes[0]), max(1.0, axes[1])
    x1 = int(max(0, math.floor(cx - max(rx, ry) - 2)))
    y1 = int(max(0, math.floor(cy - max(rx, ry) - 2)))
    x2 = int(min(w, math.ceil(cx + max(rx, ry) + 2)))
    y2 = int(min(h, math.ceil(cy + max(rx, ry) + 2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    overlay = roi.copy()
    cv2.ellipse(overlay, (int(round(cx - x1)), int(round(cy - y1))),
                (int(round(rx)), int(round(ry))), angle, 0, 360, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _jitter(rng: np.random.Generator, base: tuple[int, int, int], amount: int) -> tuple[int, int, int]:
    return tuple(int(np.clip(c + rng.integers(-amount, amount + 1), 0, 255)) for c in base)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Генератор сцены
# ---------------------------------------------------------------------------


class SynthRenderer:
    """Рисует случайную сцену поля и возвращает кадр + разметку."""

    def __init__(self, width: int = IMG_W, height: int = IMG_H, seed: int | None = None) -> None:
        self.width = int(width)
        self.height = int(height)
        self._rng = np.random.default_rng(seed)

    # -- публичный API ------------------------------------------------------
    def render(self, rng: np.random.Generator | None = None) -> Scene:
        """Сгенерировать кадр. Если rng не передан — используется внутренний."""
        rng = self._rng if rng is None else rng

        geo = self._sample_geometry(rng)
        img = self._draw_background(rng, geo)
        self._draw_lines(rng, img, geo)
        self._draw_goals(rng, img, geo)

        boxes_work = self._draw_and_place_objects(rng, img, geo)
        img = self._postprocess(rng, img)

        sx = self.width / WORK_W
        sy = self.height / WORK_H
        boxes: list[Box] = []
        for box in boxes_work:
            scaled = box.scaled(sx, sy).clipped(self.width, self.height)
            if scaled is not None:
                boxes.append(scaled)
        return Scene(image=img, boxes=boxes)

    # -- геометрия ----------------------------------------------------------
    @staticmethod
    def _sample_geometry(rng: np.random.Generator) -> _Geometry:
        y_top = WORK_H * float(rng.uniform(0.20, 0.32))
        pan = WORK_W * float(rng.uniform(-0.05, 0.05))
        half_top = WORK_W * float(rng.uniform(0.21, 0.34))
        half_bottom = WORK_W * float(rng.uniform(0.62, 0.80))
        cx_top = WORK_W * 0.5 + pan
        cx_bottom = WORK_W * 0.5 + pan * 0.55
        s_top = float(rng.uniform(0.48, 0.62))
        return _Geometry(y_top, cx_top, cx_bottom, half_top, half_bottom, s_top)

    # -- фон ----------------------------------------------------------------
    def _draw_background(self, rng: np.random.Generator, geo: _Geometry) -> np.ndarray:
        img = np.empty((WORK_H, WORK_W, 3), dtype=np.uint8)
        horizon = int(min(WORK_H, geo.y_top + 2))

        # Тёмный стадион над горизонтом: вертикальный градиент со случайным оттенком.
        top_color = np.array([rng.uniform(6, 22), rng.uniform(8, 26), rng.uniform(14, 40)], dtype=np.float32)
        mid_color = np.array([rng.uniform(26, 52), rng.uniform(30, 62), rng.uniform(40, 88)], dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, horizon, dtype=np.float32)[:, None, None]
        img[:horizon] = np.clip(top_color * (1.0 - ramp) + mid_color * ramp, 0, 255).astype(np.uint8)
        # Ниже горизонта вне поля — тёмный фон стадиона (важно заполнить, а не оставлять np.empty).
        img[horizon:] = np.clip(mid_color * 0.55, 0, 255).astype(np.uint8)

        # Случайные огни трибун.
        for _ in range(int(rng.integers(0, 26))):
            x = int(rng.integers(0, WORK_W))
            y = int(rng.integers(0, max(1, horizon)))
            c = _jitter(rng, (int(rng.integers(120, 230)), int(rng.integers(120, 230)), int(rng.integers(140, 255))), 20)
            cv2.circle(img, (x, y), int(rng.integers(0, 2)) + 1, c, -1, cv2.LINE_AA)

        # Трава: градиентная заливка по яркости с полосами, затем маска-трапеция.
        h_field = WORK_H - horizon
        grass_base = np.array([rng.uniform(34, 62), rng.uniform(96, 142), rng.uniform(38, 78)], dtype=np.float32)  # BGR
        shade = (0.70 + 0.30 * np.linspace(0.0, 1.0, h_field, dtype=np.float32))[:, None, None]
        grass = np.clip(grass_base[None, None, :] * shade, 0, 255).astype(np.uint8)
        grass = np.ascontiguousarray(np.broadcast_to(grass, (h_field, WORK_W, 3)))

        # Стриженые полосы, сходящиеся к горизонту.
        light = np.clip(grass_base * 1.16, 0, 255).astype(np.int32)
        dark = np.clip(grass_base * 0.84, 0, 255).astype(np.int32)
        n_stripes = int(rng.integers(6, 12))
        for i in range(n_stripes):
            k0, k1 = i / n_stripes, (i + 0.5) / n_stripes
            y0, y1 = float(geo.y_top), float(WORK_H)
            band = np.array([
                [geo.center_x(y0) + (2 * k0 - 1) * geo.half_width(y0), y0 - horizon],
                [geo.center_x(y0) + (2 * k1 - 1) * geo.half_width(y0), y0 - horizon],
                [geo.center_x(y1) + (2 * k1 - 1) * geo.half_width(y1), y1 - horizon],
                [geo.center_x(y1) + (2 * k0 - 1) * geo.half_width(y1), y1 - horizon],
            ], dtype=np.float32)
            base = light if i % 2 == 0 else dark
            tone = 0.75 + 0.30 * float(rng.uniform(0.0, 1.0))
            col = tuple(int(np.clip(c * tone, 0, 255)) for c in base)
            cv2.fillPoly(grass, [band.astype(np.int32)], col, cv2.LINE_AA)

        # Маска трапеции поля и копирование травы в кадр.
        y0, y1 = float(geo.y_top), float(WORK_H)
        poly = np.array([
            [geo.x_left(y0), y0 - horizon],
            [geo.x_right(y0), y0 - horizon],
            [geo.x_right(y1), y1 - horizon],
            [geo.x_left(y1), y1 - horizon],
        ], dtype=np.int32)
        mask = np.zeros((h_field, WORK_W), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        view = img[horizon:horizon + h_field]
        cv2.copyTo(grass, mask, view)

        # Текстура травы: быстрый равномерный шум через смешивание с шумовой картой.
        noise = rng.integers(0, 255, size=(h_field, WORK_W), dtype=np.uint8)
        noise3 = cv2.merge([noise, noise, noise])
        img[horizon:horizon + h_field] = cv2.addWeighted(view, 1.0, noise3, 0.06, -7.6)
        return img

    # -- разметка поля ------------------------------------------------------
    def _draw_lines(self, rng: np.random.Generator, img: np.ndarray, geo: _Geometry) -> None:
        layer = img.copy()
        y_top, y_bot = geo.y_top, float(WORK_H)
        thick = int(rng.integers(2, 4))
        line_color = (int(rng.integers(205, 245)), int(rng.integers(205, 245)), int(rng.integers(205, 245)))

        def pt(x: float, y: float) -> tuple[int, int]:
            return int(round(x)), int(round(y))

        # Дальняя и боковые линии.
        cv2.line(layer, pt(geo.x_left(y_top), y_top), pt(geo.x_right(y_top), y_top), line_color, thick, cv2.LINE_AA)
        cv2.line(layer, pt(geo.x_left(y_top), y_top), pt(geo.x_left(y_bot), y_bot), line_color, thick, cv2.LINE_AA)
        cv2.line(layer, pt(geo.x_right(y_top), y_top), pt(geo.x_right(y_bot), y_bot), line_color, thick, cv2.LINE_AA)

        # Центральная линия.
        cv2.line(layer, pt(geo.center_x(y_top), y_top), pt(geo.center_x(y_bot), y_bot), line_color, thick, cv2.LINE_AA)

        # Центральный круг (эллипс в перспективе).
        yc = y_top + (y_bot - y_top) * float(rng.uniform(0.46, 0.56))
        rx = geo.half_width(yc) * float(rng.uniform(0.20, 0.26))
        ry = rx * float(rng.uniform(0.34, 0.46))
        cv2.ellipse(layer, pt(geo.center_x(yc), yc), (int(rx), max(3, int(ry))), 0, 0, 360,
                    line_color, max(1, thick - 1), cv2.LINE_AA)

        # Штрафные площади у левых и правых ворот.
        y_pen = y_top + (y_bot - y_top) * float(rng.uniform(0.28, 0.36))
        for side in (-1, 1):
            width_ratio = float(rng.uniform(0.14, 0.20))
            if side < 0:
                a0, a1 = geo.x_left(y_top), geo.x_left(y_top) + width_ratio * 2 * geo.half_width(y_top)
                b0, b1 = geo.x_left(y_pen), geo.x_left(y_pen) + width_ratio * 2 * geo.half_width(y_pen)
            else:
                a1, a0 = geo.x_right(y_top), geo.x_right(y_top) - width_ratio * 2 * geo.half_width(y_top)
                b1, b0 = geo.x_right(y_pen), geo.x_right(y_pen) - width_ratio * 2 * geo.half_width(y_pen)
            quad = np.array([pt(a0, y_top), pt(a1, y_top), pt(b1, y_pen), pt(b0, y_pen)], dtype=np.int32)
            cv2.polylines(layer, [quad], True, line_color, max(1, thick - 1), cv2.LINE_AA)

        alpha = float(rng.uniform(0.45, 0.78))
        cv2.addWeighted(layer, alpha, img, 1.0 - alpha, 0.0, dst=img)

    # -- ворота -------------------------------------------------------------
    def _draw_goals(self, rng: np.random.Generator, img: np.ndarray, geo: _Geometry) -> None:
        y_top = geo.y_top
        y_bot = y_top + (WORK_H - y_top) * float(rng.uniform(0.34, 0.46))
        ym = (y_top + y_bot) / 2.0
        glow_rects: list[tuple[int, int, int, int, tuple[int, int, int]]] = []

        for side, base in ((-1, (255, 110, 20)), (1, (20, 120, 255))):
            color = _jitter(rng, base, 28)
            frame_color = _jitter(rng, (170, 120, 40) if side < 0 else (40, 130, 190), 30)
            width = geo.half_width(ym) * float(rng.uniform(0.05, 0.08))
            if side < 0:
                x_in = geo.x_left(ym)
                x_out = x_in - width
            else:
                x_in = geo.x_right(ym)
                x_out = x_in + width
            x1 = int(round(min(x_in, x_out)))
            x2 = int(round(max(x_in, x_out)))
            y1 = int(round(y_top - (y_bot - y_top) * 0.12))
            y2 = int(round(y_bot))
            x1c, x2c = max(0, x1), min(WORK_W, x2)
            y1c, y2c = max(0, y1), min(WORK_H, y2)
            if x2c - x1c < 2 or y2c - y1c < 2:
                continue

            # Полупрозрачная заливка «сетки» ворот.
            roi = img[y1c:y2c, x1c:x2c]
            overlay = roi.copy()
            overlay[:] = color
            cv2.addWeighted(overlay, 0.28, roi, 0.72, 0.0, dst=roi)

            # Сетка.
            step = max(4, (y2c - y1c) // 9)
            grid_color = tuple(int(c * 0.6) for c in color)
            for yy in range(y1c, y2c, step):
                cv2.line(img, (x1c, yy), (x2c, yy), grid_color, 1, cv2.LINE_AA)

            # Каркас.
            cv2.rectangle(img, (x1c, y1c), (x2c - 1, y2c - 1), frame_color, 2, cv2.LINE_AA)
            glow_rects.append((x1c, y1c, x2c - 1, y2c - 1, color))

        if not glow_rects:
            return
        # Свечение ворот считаем только в ROI по вертикали (быстрее, чем по всему кадру).
        gy1 = max(0, min(r[1] for r in glow_rects) - 18)
        gy2 = min(WORK_H, max(r[3] for r in glow_rects) + 18)
        roi = img[gy1:gy2]
        glow = roi.copy()
        for x1, y1, x2, y2, color in glow_rects:
            cv2.rectangle(glow, (x1, y1 - gy1), (x2, y2 - gy1), color, 6, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (0, 0), 5.0)
        cv2.addWeighted(glow, 0.22, roi, 0.78, 0.0, dst=roi)

    # -- объекты ------------------------------------------------------------
    def _sample_field_position(self, rng: np.random.Generator, geo: _Geometry,
                               margin: float = 0.04) -> tuple[float, float]:
        """Случайная точка внутри поля, гарантированно не выходящая за кадр."""
        y = float(rng.uniform(geo.y_top + 0.10 * (WORK_H - geo.y_top), WORK_H * 0.92))
        hw = geo.half_width(y)
        cx = geo.center_x(y)
        pad = WORK_W * 0.10
        lo = max(cx - hw * (1 - margin), pad)
        hi = min(cx + hw * (1 - margin), WORK_W - pad)
        if hi <= lo + 1.0:  # страховка для узкой перспективы
            lo, hi = WORK_W * 0.3, WORK_W * 0.7
        x = float(rng.uniform(lo, hi))
        return x, y

    def _place_car(self, rng: np.random.Generator, img: np.ndarray, geo: _Geometry,
                   cls: int, x: float, y: float) -> Box:
        s = geo.scale_at(y)
        length = float(rng.uniform(54.0, 78.0)) * s
        width = length * float(rng.uniform(0.46, 0.58))
        angle = float(rng.uniform(0.0, 360.0))

        base = (250, 118, 25) if cls == CAR_BLUE else (22, 122, 250)
        body = _jitter(rng, base, 26)
        dark = tuple(int(c * 0.45) for c in body)
        glass = _jitter(rng, (70, 62, 58), 20)

        # Тень под машиной.
        _blend_ellipse(img, (x + 0.10 * length, y + 0.30 * width),
                       (length * 0.62, width * 0.62), angle, (0, 0, 0), 0.38)

        box = cv2.boxPoints(((x, y), (length, width), angle)).astype(np.int32)
        cv2.fillPoly(img, [box], body, cv2.LINE_AA)
        cv2.polylines(img, [box], True, dark, max(1, int(round(length / 26))), cv2.LINE_AA)

        # Кабина (смещена к «носу»), стекло.
        cab_center = (x + 0.12 * length * math.cos(math.radians(angle)),
                      y + 0.12 * length * math.sin(math.radians(angle)))
        cab = cv2.boxPoints(((cab_center[0], cab_center[1]), (length * 0.42, width * 0.66), angle)).astype(np.int32)
        cv2.fillPoly(img, [cab], glass, cv2.LINE_AA)
        cv2.polylines(img, [cab], True, dark, 1, cv2.LINE_AA)

        # Колёса по бокам.
        rad = max(1, int(round(width * 0.17)))
        ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        vx, vy = -uy, ux
        for a in (-0.30, 0.28):
            for b in (-0.52, 0.52):
                px = x + a * length * ux + b * width * vx
                py = y + a * length * uy + b * width * vy
                cv2.circle(img, (int(px), int(py)), rad, (22, 22, 26), -1, cv2.LINE_AA)

        # Блик на корпусе.
        hl = (x - 0.12 * length * ux - 0.12 * width * vx,
              y - 0.12 * length * uy - 0.12 * width * vy)
        _blend_ellipse(img, hl, (length * 0.22, width * 0.16), angle,
                       tuple(min(255, int(c * 1.35)) for c in body), 0.55)

        # Честный AABB повёрнутого корпуса (с учётом колёс).
        ang_rad = math.radians(angle)
        ca, sa = abs(math.cos(ang_rad)), abs(math.sin(ang_rad))
        bw = (length * ca + width * sa) * 1.06
        bh = (length * sa + width * ca) * 1.06
        return Box(cls, x, y, bw, bh)

    def _place_ball(self, rng: np.random.Generator, img: np.ndarray, geo: _Geometry,
                    x: float, y: float) -> Box:
        s = geo.scale_at(y)
        radius = max(13.0, float(rng.uniform(13.0, 22.0)) * s)

        tone = _jitter(rng, (216, 222, 230), 14)
        edge = (48, 52, 60)

        # Тень.
        _blend_ellipse(img, (x + 0.22 * radius, y + 0.55 * radius),
                       (radius * 0.95, radius * 0.42), 0.0, (0, 0, 0), 0.42)
        # Основа шара.
        cv2.circle(img, (int(round(x)), int(round(y))), int(round(radius)), tone, -1, cv2.LINE_AA)
        # Объём: затенённая нижняя часть.
        cv2.circle(img, (int(round(x + 0.18 * radius)), int(round(y + 0.22 * radius))),
                   int(round(radius * 0.72)), tuple(int(c * 0.82) for c in tone), -1, cv2.LINE_AA)
        cv2.circle(img, (int(round(x)), int(round(y))), int(round(radius)), tone, -1, cv2.LINE_AA)
        # Тёмные «панели» мяча.
        for _ in range(int(rng.integers(2, 4))):
            ang = rng.uniform(0, 2 * math.pi)
            dist = rng.uniform(0.15, 0.55) * radius
            cv2.circle(img, (int(round(x + dist * math.cos(ang))), int(round(y + dist * math.sin(ang)))),
                       max(1, int(round(radius * rng.uniform(0.13, 0.22)))), edge, -1, cv2.LINE_AA)
        # Блик и обводка.
        cv2.circle(img, (int(round(x - 0.34 * radius)), int(round(y - 0.34 * radius))),
                   max(1, int(round(radius * 0.24))), (250, 252, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(round(x)), int(round(y))), int(round(radius)), edge,
                   max(1, int(round(radius * 0.14))), cv2.LINE_AA)

        d = radius * 2.0
        return Box(BALL, x, y, d, d)

    def _draw_and_place_objects(self, rng: np.random.Generator, img: np.ndarray,
                                geo: _Geometry) -> list[Box]:
        """Размещает машины и мяч, рисуя их в порядке удалённости (сверху вниз)."""
        # Случайный состав кадра: иногда объект «за кадром».
        present: list[int] = []
        if rng.random() < 0.92:
            present.append(BALL)
        if rng.random() < 0.93:
            present.append(CAR_BLUE)
        if rng.random() < 0.93:
            present.append(CAR_ORANGE)
        if rng.random() < 0.15:
            present.append(CAR_BLUE)
        if rng.random() < 0.15:
            present.append(CAR_ORANGE)
        if not present:
            present.append(BALL)

        # Разыгрываем позиции заранее, чтобы отсортировать по глубине.
        plan: list[tuple[float, float, float, int]] = []
        for cls in present:
            margin = 0.04 if cls == BALL else 0.06
            x, y = self._sample_field_position(rng, geo, margin=margin)
            plan.append((y, x, y, cls))
        plan.sort(key=lambda item: item[0])

        boxes: list[Box] = []
        for _, x, y, cls in plan:
            if cls == BALL:
                boxes.append(self._place_ball(rng, img, geo, x, y))
            else:
                boxes.append(self._place_car(rng, img, geo, cls, x, y))
        return boxes

    # -- постобработка ------------------------------------------------------
    def _postprocess(self, rng: np.random.Generator, img: np.ndarray) -> np.ndarray:
        interp = cv2.INTER_AREA if (self.width < WORK_W) else cv2.INTER_LINEAR
        out = cv2.resize(img, (self.width, self.height), interpolation=interp)

        # Яркость/контраст/гамма.
        if rng.random() < 0.8:
            alpha = float(rng.uniform(0.85, 1.15))
            beta = float(rng.uniform(-14, 14))
            out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
        if rng.random() < 0.35:
            gamma = float(rng.uniform(0.82, 1.22))
            lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
            out = cv2.LUT(out, lut)
        # Лёгкий цветовой сдвиг.
        if rng.random() < 0.5:
            gain = rng.uniform(0.92, 1.08, size=3).astype(np.float32)
            out = np.clip(out.astype(np.float32) * gain[None, None, :], 0, 255).astype(np.uint8)
        # Размытие.
        if rng.random() < 0.45:
            k = int(rng.choice([3, 3, 5]))
            out = cv2.GaussianBlur(out, (k, k), float(rng.uniform(0.3, 1.1)))
        # Шум сенсора (быстрый: равномерная шумовая карта + addWeighted).
        if rng.random() < 0.6:
            noise = rng.integers(0, 255, size=self.height * self.width, dtype=np.uint8).reshape(self.height, self.width)
            noise3 = cv2.merge([noise, noise, noise])
            amount = float(rng.uniform(0.015, 0.075))
            out = cv2.addWeighted(out, 1.0, noise3, amount, -amount * 127.5)
        # JPEG-артефакты (частая проблема реальных стримов).
        if rng.random() < 0.30:
            quality = int(rng.integers(45, 90))
            ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return np.ascontiguousarray(out)


# ---------------------------------------------------------------------------
# Функциональные обёртки
# ---------------------------------------------------------------------------


def generate_scene(seed: int | None = None, width: int = IMG_W, height: int = IMG_H) -> Scene:
    """Сгенерировать одну сцену по seed (удобно для тестов и демо)."""
    rng = np.random.default_rng(seed)
    return SynthRenderer(width=width, height=height).render(rng)


def boxes_to_array(boxes: Iterable[Box]) -> np.ndarray:
    """Преобразовать список Box в массив [N, 5]: cls, cx, cy, w, h."""
    rows = [[b.cls, b.cx, b.cy, b.w, b.h] for b in boxes]
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)
