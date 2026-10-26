"""Статистика міток сплітів (лише читання; дані не змінюються).

cooccurrence(): матриця співпояв міток = 1 (кількість і частка P(стовпець = 1 | рядок = 1)) і окремо —
скільки знімків мають No Finding = 1 разом з іншим класом = 1. Привід (звіт run_040, F12): на знімках
«Без патологій» модель у 70% випадків передбачає «Перелом» — перевіряємо, чи такі суперечності є в самих мітках.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mediscan.constants import DEVICES, LABELS, NO_FINDING

SHORT = {
    "Atelectasis": "Atel",
    "Cardiomegaly": "Cmeg",
    "Consolidation": "Cons",
    "Edema": "Edem",
    "Enlarged Cardiomediastinum": "EnCM",
    "Fracture": "Frac",
    "Lung Lesion": "LLes",
    "Lung Opacity": "LOpa",
    "No Finding": "NoFi",
    "Pleural Effusion": "PEff",
    "Pleural Other": "POth",
    "Pneumonia": "Pnia",
    "Pneumothorax": "Ptx",
    "Support Devices": "SDev",
}


def cooccurrence(df: pd.DataFrame, labels=LABELS) -> dict:
    """Співпояви міток = 1 (NaN і -1 не рахуються як 1)."""
    names = list(labels)
    pos = (df[names] == 1).to_numpy(dtype=np.int64)
    counts = pos.T @ pos
    diag = np.diag(counts).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(diag[:, None] > 0, counts / diag[:, None], np.nan)
    out: dict = {
        "n": len(df),
        "labels": names,
        "positives": {n: int(diag[i]) for i, n in enumerate(names)},
        "counts": {a: {b: int(counts[i, j]) for j, b in enumerate(names)} for i, a in enumerate(names)},
        "fraction_given_row": {
            a: {b: (None if np.isnan(frac[i, j]) else round(float(frac[i, j]), 4)) for j, b in enumerate(names)}
            for i, a in enumerate(names)
        },
    }
    if NO_FINDING in names:
        nf = pos[:, names.index(NO_FINDING)] == 1
        others = [n for n in names if n != NO_FINDING]
        pathologies = [n for n in others if n not in DEVICES]
        n_nf = int(nf.sum())
        any_other = nf & pos[:, [names.index(n) for n in others]].any(axis=1)
        any_path = nf & pos[:, [names.index(n) for n in pathologies]].any(axis=1)
        out["no_finding"] = {
            "n_no_finding": n_nf,
            "with_any_other": int(any_other.sum()),
            "with_any_pathology": int(any_path.sum()),  # без Support Devices: за CheXpert вони сумісні з No Finding
            "frac_with_any_pathology": round(float(any_path.sum()) / n_nf, 4) if n_nf else None,
            "by_class": {n: int((nf & (pos[:, names.index(n)] == 1)).sum()) for n in others},
            # -1 (невизначено) у патології разом з No Finding = 1 — теж суперечність, але м'якша
            "with_uncertain_pathology": int((nf & (df[pathologies].to_numpy() == -1).any(axis=1)).sum() if n_nf else 0),
        }
    return out


def format_cooccurrence(res: dict, show: str = "fraction") -> str:
    """Таблиця 14×14 для консолі: show = fraction (P(стовпець | рядок), %) або counts."""
    names = res["labels"]
    lines = [f"{'':<6}" + "".join(f"{SHORT.get(n, n[:4]):>6}" for n in names) + f"{'n=1':>8}"]
    for a in names:
        row = []
        for b in names:
            if show == "counts":
                row.append(f"{res['counts'][a][b]:>6}")
            else:
                v = res["fraction_given_row"][a][b]
                row.append(f"{'—':>6}" if v is None else f"{100 * v:>5.0f}%")
        lines.append(f"{SHORT.get(a, a[:4]):<6}" + "".join(row) + f"{res['positives'][a]:>8}")
    return "\n".join(lines)
