"""Пікова VRAM одного кроку тренування для конфігу (`mediscan probe-vram experiment=X`).

Синтетичний батч [bs, 3, img, img], повністю розморожена модель, AdamW, кілька кроків forward+backward+step —
як після linear probing у cv_trainer (найважча фаза). Дані MIMIC не читаються.
Запускати, коли GPU вільна: паралельно з тренуванням замір покаже суму й може вибити інший процес в OOM.
"""

from __future__ import annotations

import time

import torch

from mediscan.config import Config
from mediscan.constants import LABELS


def probe_vram(cfg: Config, steps: int = 3, batch_size: int | None = None) -> dict:
    from mediscan.training.cv_trainer import build_model
    from mediscan.training.losses import build_loss, masked_mean_loss

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна — замір VRAM можливий лише на GPU")
    dev = torch.device("cuda")
    bs = batch_size or cfg.train.batch_size
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    model = build_model(cfg, pretrained=False).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    crit = build_loss(cfg.train)
    x = torch.randn(bs, 3, cfg.data.img_size, cfg.data.img_size, device=dev)
    y = (torch.rand(bs, len(LABELS), device=dev) < 0.3).float()
    t0 = time.time()
    for _ in range(steps):
        loss = masked_mean_loss(crit, model(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(dev)
    dt = (time.time() - t0) / steps
    out = {
        "arch": cfg.model.arch,
        "batch_size": bs,
        "img_size": cfg.data.img_size,
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved(dev) / 2**30, 2),
        "total_gb": round(torch.cuda.get_device_properties(dev).total_memory / 2**30, 2),
        "sec_per_step": round(dt, 3),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    }
    del model, opt, x, y
    torch.cuda.empty_cache()
    return out
