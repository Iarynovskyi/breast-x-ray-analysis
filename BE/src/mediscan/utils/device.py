"""Вибір пристрою в одному місці замість копій у кожному скрипті."""

from __future__ import annotations

_VALID = ("auto", "cuda", "mps", "cpu")


def get_device(preference: str = "auto"):
    """auto: cuda -> mps -> cpu. Явний cuda/mps без підтримки дає помилку, а не тихий cpu."""
    import torch

    pref = preference.lower()
    if pref not in _VALID:
        raise ValueError(f"device має бути одним з {_VALID}, отримано {preference!r}")
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Запитано device=cuda, але CUDA недоступна")
    if pref == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Запитано device=mps, але MPS недоступний")
    return torch.device(pref)
