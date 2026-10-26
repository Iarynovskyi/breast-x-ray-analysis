"""Адаптер CheXpert-v1.0-small (Stanford; Irvin et al., 2019) для претрейну. Дані НЕ завантажуються автоматично.

Розміщення (paths.chexpert_root, дефолт data/raw/chexpert):
    data/raw/chexpert/CheXpert-v1.0-small/train.csv, valid.csv, train/patient00001/study1/view1_frontal.jpg, valid/...
Колонка `Path` у CSV починається з `CheXpert-v1.0-small/...` — цей префікс відкидається, jpg_path відносний до теки
CheXpert-v1.0-small. Ті самі 14 назв міток, що в MIMIC (NaN = не згадано, -1 = невизначено). Лише фронтальні знімки
(`Frontal/Lateral == Frontal`).

Спліти: train/val — з train.csv за ПАЦІЄНТАМИ (GroupShuffleSplit, частка data.chexpert_val_frac, seed runtime.seed);
test — офіційний valid.csv (234 знімки, розмітка радіологів; лише з --final). Test MIMIC претрейн не чіпає.
Ліцензія CheXpert (Stanford AIMI) — окрема від MIMIC DUA; дані теж не комітити.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan.constants import LABELS

CHEXPERT_DIRNAME = "CheXpert-v1.0-small"
_PAT = re.compile(r"patient(\d+)/study(\d+)/")


def chexpert_dir(paths) -> Path:
    """Тека з train.csv: <chexpert_root>/CheXpert-v1.0-small або сам chexpert_root, якщо CSV лежать прямо там."""
    root = Path(paths.chexpert_root)
    inner = root / CHEXPERT_DIRNAME
    return inner if (inner / "train.csv").exists() or not (root / "train.csv").exists() else root


def read_chexpert_csv(path: str | Path) -> pd.DataFrame:
    """CSV CheXpert -> DataFrame як strict_*.csv: jpg_path, subject_id, study_id, dicom_id, ViewPosition, 14 міток."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path}: CheXpert не знайдено. Розпакуй CheXpert-v1.0-small у data/raw/chexpert/ "
            "(або вкажи paths.chexpert_root / MEDISCAN_CHEXPERT_ROOT), див. README «Як підключити CheXpert»"
        )
    df = pd.read_csv(path)
    missing = [c for c in ("Path", "Frontal/Lateral", *LABELS) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: немає колонок {missing}")
    df = df[df["Frontal/Lateral"] == "Frontal"].copy()
    rel = df["Path"].astype(str).str.replace("\\", "/", regex=False)
    rel = rel.str.replace(rf"^{re.escape(CHEXPERT_DIRNAME)}/", "", regex=True)
    ids = rel.str.extract(_PAT)
    if ids.isna().any().any():
        raise ValueError(f"{path}: Path не у форматі .../patientNNNNN/studyN/... (приклад: {rel.iloc[0]!r})")
    subj = ids[0].astype(np.int64)
    out = pd.DataFrame(
        {
            "dicom_id": rel.to_numpy(),
            "subject_id": subj.to_numpy(),
            "study_id": (subj * 1000 + ids[1].astype(np.int64)).to_numpy(),
            "ViewPosition": df["AP/PA"].fillna("").astype(str).to_numpy() if "AP/PA" in df.columns else "",
            "jpg_path": rel.to_numpy(),
        }
    )
    for k in LABELS:
        out[k] = df[k].to_numpy(dtype=np.float64)
    return out.reset_index(drop=True)


def split_train_val(df: pd.DataFrame, val_frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import GroupShuffleSplit

    tr, va = next(
        GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed).split(df, groups=df["subject_id"])
    )
    return df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)


def load_chexpert_split(paths, split: str, val_frac: float = 0.05, seed: int = 42) -> pd.DataFrame:
    d = chexpert_dir(paths)
    if split == "test":
        return read_chexpert_csv(d / "valid.csv")
    tr, va = split_train_val(read_chexpert_csv(d / "train.csv"), val_frac, seed)
    return tr if split == "train" else va


def chexpert_manifest(cfg, paths) -> dict:
    from mediscan.utils.hashing import file_md5

    d = chexpert_dir(paths)
    files = {}
    for s in ("train", "val", "test"):
        df = load_chexpert_split(paths, s, cfg.data.chexpert_val_frac, cfg.runtime.seed)
        files[s] = {"rows": len(df), "patients": int(df["subject_id"].nunique())}
    return {
        "split": "chexpert_small",
        "dataset": "chexpert",
        "uncertain_policy": cfg.data.uncertain_policy,
        "limit": cfg.data.limit,
        "val_frac": cfg.data.chexpert_val_frac,
        "seed": cfg.runtime.seed,
        "md5": {n: file_md5(d / n) if (d / n).exists() else None for n in ("train.csv", "valid.csv")},
        "files": files,
    }
