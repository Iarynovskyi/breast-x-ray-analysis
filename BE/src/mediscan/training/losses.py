"""Лоси з маскою невизначених міток (-1). ASL перенесено з train_asl.py без змін."""

import torch
import torch.nn as nn


class AsymmetricLossOptimized(nn.Module):
    """Asymmetric Loss (Ridnik et al., 2021), поелементний: x — логіти, y — цілі 0/1."""

    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, x, y):
        xs_pos = torch.sigmoid(x)
        xs_neg = 1.0 - xs_pos

        # Асиметричний margin (відсікає легкі нулі)
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            loss = -one_sided_w * (los_pos + los_neg)
        else:
            loss = -(los_pos + los_neg)

        return loss


AsymmetricLoss = AsymmetricLossOptimized


def masked_mean_loss(criterion, logits, labels, soft_range=(0.55, 0.85)):
    """-1 -> маска 0; ціль для -1 = 0 (не впливає, бо маскується). Середнє по впевнених мітках.

    -2 (SOFT_TARGET, лише train з uncertain_policy soft/per_class) -> НЕ маскується, ціль ~ U(soft_range)
    заново на кожному кроці. ASL коректна для дробових цілей: y·log(p) + (1−y)·log(1−p+clip) з γ, інтерпольованим по y.
    """
    mask = (labels != -1).float()
    clean = torch.where(labels == -1, torch.zeros_like(labels), labels)
    soft = labels == -2
    if soft.any():
        lo, hi = float(soft_range[0]), float(soft_range[1])
        clean = torch.where(soft, torch.empty_like(labels).uniform_(lo, hi), clean)
    loss = criterion(logits, clean)
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def build_loss(train_cfg):
    if train_cfg.loss != "asl":
        raise ValueError(f"невідомий train.loss={train_cfg.loss!r} (підтримується: asl)")
    return AsymmetricLossOptimized(
        gamma_neg=train_cfg.asl_gamma_neg, gamma_pos=train_cfg.asl_gamma_pos, clip=train_cfg.asl_clip
    )
