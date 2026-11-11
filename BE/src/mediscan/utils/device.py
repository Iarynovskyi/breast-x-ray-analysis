"""Вибір пристрою в одному місці замість копій у кожному скрипті."""

from __future__ import annotations

_VALID = ("auto", "cuda", "mps", "cpu")
_FRACTION_SET = False


def _limit_cuda_memory(torch) -> None:
    """MEDISCAN_CUDA_MEM_FRACTION (напр. 0.85): стеля кешу PyTorch на процес, один раз.

    02.11: двічі BSOD 0x116 VIDEO_TDR_FAILURE (0xc000009a — нестача ресурсів) при заповненій на ~7.9 з 8 ГБ VRAM;
    стеля лишає запас драйверу/WDDM. Перевищення дає звичайний OOM у процесі замість тиску на всю систему.
    """
    global _FRACTION_SET
    import os

    frac = os.environ.get("MEDISCAN_CUDA_MEM_FRACTION")
    if _FRACTION_SET or not frac:
        return
    torch.cuda.set_per_process_memory_fraction(float(frac))
    _FRACTION_SET = True


def get_device(preference: str = "auto"):
    """auto: cuda -> mps -> cpu. Явний cuda/mps без підтримки дає помилку, а не тихий cpu."""
    import torch

    pref = preference.lower()
    if pref not in _VALID:
        raise ValueError(f"device має бути одним з {_VALID}, отримано {preference!r}")
    if pref == "auto":
        if torch.cuda.is_available():
            _limit_cuda_memory(torch)
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Запитано device=cuda, але CUDA недоступна")
    if pref == "cuda":
        _limit_cuda_memory(torch)
    if pref == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Запитано device=mps, але MPS недоступний")
    return torch.device(pref)
