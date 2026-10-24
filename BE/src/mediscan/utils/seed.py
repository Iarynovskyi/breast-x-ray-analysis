"""Відтворюваність: seed для python/numpy/torch і для воркерів DataLoader (P1-9)."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Фіксує seed. deterministic=False лишає cudnn.benchmark=True (швидше; зазначити в дипломі)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover - torch є в робочому середовищі
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """`worker_init_fn` для DataLoader: кожен воркер отримує похідний від torch seed."""
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int):
    """`generator` для DataLoader, щоб shuffle був однаковим між запусками."""
    import torch

    g = torch.Generator()
    g.manual_seed(seed)
    return g
