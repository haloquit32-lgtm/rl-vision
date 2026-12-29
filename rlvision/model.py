"""Нейросеть-детектор объектов на поле: облегчённый CenterNet (heatmap-подход).

Вход:  BGR-кадр, приведённый к (3, IMG_H, IMG_W) = (3, 108, 192).
Выход: (OUT_CHANNELS, GRID_H, GRID_W) = (7, 27, 48):
    * 3 канала — логиты heatmap для классов ball / car_blue / car_orange;
    * 2 канала — log(width), log(height) объекта в пикселях входа;
    * 2 канала — субпиксельное смещение центра внутри клетки (доли клетки).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlvision.config import GRID_H, GRID_W, NUM_CLASSES, OUT_CHANNELS


def conv_bn_act(in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1) -> nn.Sequential:
    padding = kernel // 2
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(inplace=True),
    )


class ResBlock(nn.Module):
    """Остаточный блок: две свёртки 3x3 + skip-соединение."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


class CenterNet(nn.Module):
    """Лёгкий FPN-подобный детектор с heatmap-головой (stride 4)."""

    def __init__(self, in_ch: int = 3, out_ch: int = OUT_CHANNELS) -> None:
        super().__init__()
        c = 16
        self.stem = conv_bn_act(in_ch, c, kernel=3, stride=2)        # 1/2
        self.block1 = ResBlock(c, 24, stride=2)                      # 1/4
        self.block2 = ResBlock(24, 48, stride=2)                     # 1/8
        self.block3 = ResBlock(48, 64, stride=2)                     # 1/16
        self.block4 = ResBlock(64, 64, stride=1)                     # 1/16

        self.lateral2 = conv_bn_act(48, 32, kernel=1, stride=1)      # 1/8
        self.lateral1 = conv_bn_act(24, 24, kernel=1, stride=1)      # 1/4

        self.fuse2 = conv_bn_act(64 + 32, 48, kernel=3, stride=1)    # 1/8
        self.fuse1 = conv_bn_act(48 + 24, 32, kernel=3, stride=1)    # 1/4
        self.head_hidden = conv_bn_act(32, 32, kernel=3, stride=1)
        self.head = nn.Conv2d(32, out_ch, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Смещение heatmap к малым вероятностям (фокус-лосс любит старт «почти ноль»).
        nn.init.constant_(self.head.bias[:NUM_CLASSES], -4.0)
        nn.init.zeros_(self.head.bias[NUM_CLASSES:])
        nn.init.normal_(self.head.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.stem(x)               # 1/2
        c2 = self.block1(c1)            # 1/4  (GRID)
        c3 = self.block2(c2)            # 1/8
        c4 = self.block3(c3)            # 1/16
        c4 = self.block4(c4)            # 1/16

        # Апсемплинг строго до размера skip-карты (вход может быть нечётным после /4).
        u3 = F.interpolate(c4, size=c3.shape[-2:], mode="nearest")
        u3 = self.fuse2(torch.cat([u3, self.lateral2(c3)], dim=1))   # 1/8
        u2 = F.interpolate(u3, size=c2.shape[-2:], mode="nearest")
        u2 = self.fuse1(torch.cat([u2, self.lateral1(c2)], dim=1))   # 1/4

        out = self.head(self.head_hidden(u2))
        if out.shape[-2:] != (GRID_H, GRID_W):
            out = F.interpolate(out, size=(GRID_H, GRID_W), mode="bilinear", align_corners=False)
        return out


def model_size_bytes(model: nn.Module) -> int:
    """Размер весов модели в байтах (для README/логов)."""
    return sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in model.buffers()
    )
