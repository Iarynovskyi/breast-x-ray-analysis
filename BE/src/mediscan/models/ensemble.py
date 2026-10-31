"""Ансамбль CV-моделей без перетренування: середнє СИРИХ логітів членів (до калібрування).

Калібрування (Platt) і пороги ансамблю підбираються на val уже для середніх логітів (mediscan ensemble),
тож EnsembleModel повертає логіти — так само, як одиночна MIMICModel.

Вхід: члени можуть мати РІЗНИЙ препроцесинг (run_047 — 384 px, решта — 256), тому forward приймає
список тензорів — по одному на члена, препроцесованих його PreprocSpec (`specs`, data/preprocess.py).
Один тензор допустимий лише тоді, коли всі специфікації однакові.
Grad-CAM: `backbone` ансамблю — це backbone ПЕРШОГО члена (карта першого члена, на його вході).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EnsembleModel(nn.Module):
    def __init__(self, members: list[nn.Module], names: list[str] | None = None, specs: list | None = None):
        super().__init__()
        if not members:
            raise ValueError("Ансамбль без членів")
        self.members = nn.ModuleList(members)
        self.names = list(names or [f"m{i}" for i in range(len(members))])
        from mediscan.data.preprocess import PreprocSpec

        self.specs = list(specs or [PreprocSpec()] * len(members))
        if len(self.specs) != len(members):
            raise ValueError("specs: по одній специфікації на члена")

    @property
    def heterogeneous(self) -> bool:
        return len(set(self.specs)) > 1

    def forward(self, x) -> torch.Tensor:
        if isinstance(x, list | tuple):
            if len(x) != len(self.members):
                raise ValueError(f"EnsembleModel: {len(x)} входів на {len(self.members)} членів")
            outs = [m(xi) for m, xi in zip(self.members, x, strict=True)]
        else:
            if self.heterogeneous:
                raise ValueError(
                    "Члени ансамблю мають різний препроцесинг "
                    f"({sorted({s.img_size for s in self.specs})} px): потрібен список тензорів (data/preprocess.py)"
                )
            outs = [m(x) for m in self.members]
        return torch.stack(outs, dim=0).mean(dim=0)

    @property
    def backbone(self):
        """Для Grad-CAM (explain.gradcam.target_layers): шар першого члена."""
        return self.members[0].backbone

    @property
    def model_name(self) -> str:
        return "ensemble"
