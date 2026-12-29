"""Функции потерь для обучения CenterNet-подобного детектора."""

from __future__ import annotations

import torch

from rlvision.config import NUM_CLASSES, OFF_CHANNEL, WH_CHANNEL


def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Модифицированный focal loss из CenterNet (CornerNet).

    ``logits`` — сырые выходы heatmap (B, C, H, W);
    ``target`` — heatmap с 1.0 в центрах объектов и гауссовым затуханием вокруг.
    """
    prob = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)
    pos_mask = (target >= 1.0).float()
    neg_weights = (1.0 - target).pow(4)
    neg_mask = 1.0 - pos_mask

    pos_loss = torch.log(prob) * (1.0 - prob).pow(2) * pos_mask
    neg_loss = torch.log(1.0 - prob) * prob.pow(2) * neg_weights * neg_mask

    num_pos = pos_mask.sum()
    loss = -(pos_loss.sum() + neg_loss.sum()) / num_pos.clamp(min=1.0)
    return loss


def regression_loss(pred_wh: torch.Tensor, pred_off: torch.Tensor,
                    true_wh: torch.Tensor, true_off: torch.Tensor,
                    pos_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """L1-потери по размерам (в log-пространстве) и смещениям, только в центрах."""
    n = pos_mask.sum().clamp(min=1.0)
    wh_l1 = (torch.abs(pred_wh - true_wh) * pos_mask).sum() / n
    off_l1 = (torch.abs(pred_off - true_off) * pos_mask).sum() / n
    return wh_l1, off_l1


def detector_loss(output: torch.Tensor, hm: torch.Tensor, wh: torch.Tensor,
                  off: torch.Tensor,
                  weights: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[torch.Tensor, dict[str, float]]:
    """Полная потеря детектора.

    ``output`` — (B, OUT_CHANNELS, H, W). Возвращает (total_loss, components).
    """
    hm_logits = output[:, :NUM_CLASSES]
    pred_wh = output[:, WH_CHANNEL:WH_CHANNEL + 2]
    pred_off = output[:, OFF_CHANNEL:OFF_CHANNEL + 2]

    # Позитивная маска — клетка с объектом (центр любого класса).
    pos_mask = (hm >= 1.0).float().amax(dim=1, keepdim=True)  # (B, 1, H, W)

    loss_hm = focal_loss(hm_logits, hm)
    loss_wh, loss_off = regression_loss(pred_wh, pred_off, wh, off, pos_mask)

    w_hm, w_wh, w_off = weights
    total = w_hm * loss_hm + w_wh * loss_wh + w_off * loss_off
    with torch.no_grad():
        components = {
            "hm": float(loss_hm.detach()),
            "wh": float(loss_wh.detach()),
            "off": float(loss_off.detach()),
            "total": float(total.detach()),
        }
    return total, components
