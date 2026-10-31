"""Ієрархія міток CheXpert і «порожній батько при позитивній дитині».

Lung Opacity — батько для Edema, Consolidation, Pneumonia, Lung Lesion, Atelectasis;
Enlarged Cardiomediastinum — батько для Cardiomegaly (Irvin et al., 2019, рис. 2).
CheXpert-лейблер ставить батька лише тоді, коли його згадано в тексті: «atelectasis» без слова «opacity»
дає Lung Opacity = NaN. При відновленні міток (21.10) NaN -> 0, тож у strict_*.csv такі знімки — НЕГАТИВИ батька:
модель штрафують за «бачу затемнення» на знімках із затемненням (59% випадків у train для Lung Opacity, 89% для EnlCM).

Розрізнити «не згадано» (NaN) і «лікар написав немає» (0.0) можна лише за сирим mimic-cxr-2.0.0-chexpert.csv.gz:
у strict_*.csv NaN уже немає. Маска `blank_parent_mask` = (сирий батько NaN) & (будь-яка дитина = 1).

Політики (`data.parent_blank_policy`, лише train): zero (як було) | ignore (батько -> -1, маскується) |
propagate (батько -> 1). Явні 0.0 і -1 не чіпаються. Оцінка: основна метрика не змінюється; додатково
`macro_14_consistent` — AUROC, де ті самі клітинки val маскуються.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan.constants import LABELS

PARENT_CHILDREN: dict[str, tuple[str, ...]] = {
    "Lung Opacity": ("Edema", "Consolidation", "Pneumonia", "Lung Lesion", "Atelectasis"),
    "Enlarged Cardiomediastinum": ("Cardiomegaly",),
}
POLICIES = ("zero", "ignore", "propagate")
KEYS = ["subject_id", "study_id"]


@lru_cache(maxsize=4)
def _read_raw(path: str) -> pd.DataFrame:
    cols = KEYS + [p for p in PARENT_CHILDREN]
    return pd.read_csv(path, usecols=cols)


def load_raw_parents(raw_csv: str | Path | None = None) -> pd.DataFrame:
    """Сирі (з NaN) значення батьківських міток по study з mimic-cxr-2.0.0-chexpert.csv.gz."""
    if raw_csv is None:
        from mediscan.data.mimic import CHEXPERT_CSV
        from mediscan.paths import get_paths

        raw_csv = get_paths().raw(CHEXPERT_CSV)
    return _read_raw(str(raw_csv))


def _raw_parent_values(subject_ids, study_ids, raw: pd.DataFrame) -> pd.DataFrame:
    keys = pd.DataFrame(
        {"subject_id": np.asarray(subject_ids, dtype=np.int64), "study_id": np.asarray(study_ids, dtype=np.int64)}
    )
    m = keys.merge(raw, on=KEYS, how="left")
    if len(m) != len(keys):
        raise ValueError("Дублікати study у сирому chexpert.csv: злиття змінило кількість рядків")
    return m


def blank_parent_mask(
    labels: np.ndarray, subject_ids, study_ids, raw: pd.DataFrame | None = None, label_names=LABELS
) -> np.ndarray:
    """bool [N, C]: клітинка батька, яка в сирих даних NaN, а в поточних мітках 0, при будь-якій дитині = 1."""
    raw = load_raw_parents() if raw is None else raw
    rp = _raw_parent_values(subject_ids, study_ids, raw)
    return mask_from_parent_nan(labels, {p: rp[p].isna().to_numpy() for p in PARENT_CHILDREN}, label_names)


def mask_from_parent_nan(labels: np.ndarray, parent_nan: dict[str, np.ndarray], label_names=LABELS) -> np.ndarray:
    """Спільне ядро: parent_nan[батько] — bool [N], чи батько був NaN у СИРИХ мітках джерела
    (MIMIC — сирий chexpert.csv.gz; CheXpert — його власний CSV, де NaN збережено)."""
    names = list(label_names)
    labels = np.asarray(labels)
    mask = np.zeros(labels.shape, dtype=bool)
    for parent, children in PARENT_CHILDREN.items():
        if parent not in names or parent not in parent_nan:
            continue
        pi = names.index(parent)
        child_pos = np.zeros(len(labels), dtype=bool)
        for ch in children:
            if ch in names:
                child_pos |= labels[:, names.index(ch)] == 1
        mask[:, pi] = child_pos & np.asarray(parent_nan[parent], dtype=bool) & (labels[:, pi] == 0)
    return mask


def apply_parent_policy(
    df: pd.DataFrame,
    policy: str,
    raw: pd.DataFrame | None = None,
    parent_nan: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Застосовує політику до DataFrame сплітy (мітки вже NaN->0). Повертає (df, статистика змін).

    parent_nan (CheXpert): NaN батьків із власного CSV джерела; інакше — сирий chexpert MIMIC (raw).
    """
    if policy not in POLICIES:
        raise ValueError(f"data.parent_blank_policy: {policy!r}; доступні {POLICIES}")
    if policy == "zero":
        return df, {}
    names = list(LABELS)
    if parent_nan is not None:
        mask = mask_from_parent_nan(df[names].to_numpy(), parent_nan)
    else:
        mask = blank_parent_mask(df[names].to_numpy(), df["subject_id"], df["study_id"], raw)
    df = df.copy()
    new = -1.0 if policy == "ignore" else 1.0
    stats = {}
    for parent in PARENT_CHILDREN:
        col = mask[:, names.index(parent)]
        df.loc[col, parent] = new
        stats[parent] = int(col.sum())
    return df, stats


def consistent_labels(labels: np.ndarray, subject_ids, study_ids, raw: pd.DataFrame | None = None) -> np.ndarray:
    """Мітки val для macro_14_consistent: «порожній батько + позитивна дитина» -> -1 (маска)."""
    out = np.array(labels, dtype=np.float32, copy=True)
    out[blank_parent_mask(out, subject_ids, study_ids, raw)] = -1
    return out


def analyze_parent_blanks(df: pd.DataFrame, raw: pd.DataFrame | None = None) -> dict:
    """Для кожного батька: скільки знімків з позитивною дитиною, і що з батьком (1 / 0 з NaN / явний 0.0 / -1)."""
    raw = load_raw_parents() if raw is None else raw
    rp = _raw_parent_values(df["subject_id"], df["study_id"], raw)
    out = {}
    for parent, children in PARENT_CHILDREN.items():
        child = (df[list(children)] == 1).any(axis=1).to_numpy()
        par = df[parent].to_numpy()
        zero = child & (par == 0)
        n = int(child.sum())
        out[parent] = {
            "children": list(children),
            "n_child_pos": n,
            "parent_pos": int((child & (par == 1)).sum()),
            "parent_uncertain": int((child & (par == -1)).sum()),
            "parent_zero": int(zero.sum()),
            "parent_zero_frac": round(float(zero.sum()) / n, 4) if n else None,
            "zero_from_raw_nan": int((zero & rp[parent].isna().to_numpy()).sum()),
            "zero_from_raw_explicit_0": int((zero & (rp[parent] == 0).to_numpy()).sum()),
        }
    return out


def format_parent_table(res_by_split: dict[str, dict]) -> str:
    cols = [("спліт", "<6"), ("батько", "<28"), ("дитина=1", ">9"), ("батько=1", ">9"), ("=-1", ">6")]
    cols += [("=0", ">8"), ("частка", ">8"), ("з NaN", ">8"), ("явний 0", ">9")]
    head = "".join(f"{name:{fmt}}" for name, fmt in cols)
    lines = [head, "-" * len(head)]
    for split, res in res_by_split.items():
        for parent, r in res.items():
            lines.append(
                f"{split:<6}{parent:<28}{r['n_child_pos']:>9}{r['parent_pos']:>9}{r['parent_uncertain']:>6}"
                f"{r['parent_zero']:>8}{(r['parent_zero_frac'] or 0):>8.0%}{r['zero_from_raw_nan']:>8}"
                f"{r['zero_from_raw_explicit_0']:>9}"
            )
    return "\n".join(lines)
