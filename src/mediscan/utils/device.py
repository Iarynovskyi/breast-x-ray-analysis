from __future__ import annotations

_VALID = ("auto", "cuda", "mps", "cpu")
_FRACTION_SET = False


def _limit_cuda_memory(torch) -> None:
    global _FRACTION_SET
    import os

    frac = os.environ.get("MEDISCAN_CUDA_MEM_FRACTION")
    if _FRACTION_SET or not frac:
        return
    torch.cuda.set_per_process_memory_fraction(float(frac))
    _FRACTION_SET = True


def get_device(preference: str = "auto"):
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
