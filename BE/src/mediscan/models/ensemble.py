"""Ансамбль CV-моделей без перетренування: середнє СИРИХ логітів членів (до калібрування).

Калібрування (Platt) і пороги ансамблю підбираються на val уже для середніх логітів (mediscan ensemble),
тож EnsembleModel повертає логіти — так само, як одиночна MIMICModel, і решта коду (API, doctor, eval)
працює без змін. Grad-CAM: `backbone` ансамблю — це backbone ПЕРШОГО члена (карта першого члена).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EnsembleModel(nn.Module):
    def __init__(self, members: list[nn.Module], names: list[str] | None = None):
        super().__init__()
        if not members:
            raise ValueError("Ансамбль без членів")
        self.members = nn.ModuleList(members)
        self.names = list(names or [f"m{i}" for i in range(len(members))])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x) for m in self.members], dim=0).mean(dim=0)

    @property
    def backbone(self):
        """Для Grad-CAM (explain.gradcam.target_layers): шар першого члена."""
        return self.members[0].backbone

    @property
    def model_name(self) -> str:
        return "ensemble"
