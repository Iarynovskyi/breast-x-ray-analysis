"""Джерела даних для CV-тренування: `data.sources` (train) і `data.val_source` (val/test).

Відомі джерела (шляхи — з `paths`):
- mimic    — strict_v2: data/processed/splits/strict_v2/strict_{train,val,test}.csv, знімки paths.images_root;
- chexpert — chexpert_v1 (mediscan data prep-chexpert): data/processed/splits/chexpert_v1/
             chexpert_{train,val}.csv і chexpert_valid_radiologist.csv (як test), знімки data/interim/chexpert_256.

Train — одне або кілька джерел (конкатенація; `data.source_weights` -> WeightedRandomSampler, щоб CheXpert не
задавив цільовий домен). Val і test — ЗАВЖДИ одне джерело `data.val_source`, дефолт mimic: усі рани порівнювані
з run_041 / ens_002. Виняток — претрейн (`val_source: chexpert`): val = chexpert_val, промоушну немає.

Кожен рядок отримує колонки `source` і `_images_root` (MIMICDataset бере корінь знімка з рядка).
Політики міток (data.uncertain_policy, data.parent_blank_policy) застосовуються до train КОЖНОГО джерела однаково;
для «порожнього батька» MIMIC бере NaN із сирого chexpert.csv.gz, CheXpert — зі свого CSV (NaN там збережено).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mediscan.constants import LABELS
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
SOURCES = ("mimic", "chexpert")


def source_csv(cfg, paths, name: str, split: str) -> Path:
    if name == "mimic":
        return Path(
            paths.split({"train": cfg.data.train_csv, "val": cfg.data.val_csv, "test": cfg.data.test_csv}[split])
        )
    if name == "chexpert":
        from mediscan.data.chexpert import RADIOLOGIST_CSV, TRAIN_CSV, VAL_CSV

        f = Path(paths.chexpert_splits_root) / {"train": TRAIN_CSV, "val": VAL_CSV, "test": RADIOLOGIST_CSV}[split]
        if not f.exists():
            raise FileNotFoundError(f"{f}: спершу mediscan data prep-chexpert (README «Як підключити CheXpert»)")
        return f
    raise ValueError(f"невідоме джерело {name!r}; доступні {SOURCES}")


def source_images_root(paths, name: str) -> str:
    return str(paths.images_root if name == "mimic" else paths.chexpert_images_root)


def _read_source(cfg, paths, name: str, split: str) -> pd.DataFrame:
    """Сирий CSV джерела + маска «батько NaN» (до NaN -> 0) + політики (лише train)."""
    from mediscan.data.hierarchy import PARENT_CHILDREN, apply_parent_policy
    from mediscan.data.labels import apply_uncertain_policy, load_labels

    df = pd.read_csv(source_csv(cfg, paths, name, split))
    if cfg.data.limit:
        df = df.head(cfg.data.limit).copy()
    parent_nan = {p: df[p].isna().to_numpy() for p in PARENT_CHILDREN} if name != "mimic" else None
    df = load_labels(df)
    if split == "train":
        # спершу невизначені, потім батьки: інакше «ignore» батька (-1) перетворився б політикою ones/zeros
        df, ust = apply_uncertain_policy(df, cfg.data.uncertain_policy, cfg.data.uncertain_map)
        if ust:
            log.info("Невизначені (%s train, %s): %s", name, cfg.data.uncertain_policy, ust)
        if cfg.data.parent_blank_policy != "zero":
            raw = None
            if name == "mimic":
                from mediscan.data.hierarchy import load_raw_parents
                from mediscan.data.mimic import CHEXPERT_CSV

                raw = load_raw_parents(paths.raw(CHEXPERT_CSV))
            df, pst = apply_parent_policy(df, cfg.data.parent_blank_policy, raw, parent_nan=parent_nan)
            log.info("Порожній батько (%s train, %s): %s", name, cfg.data.parent_blank_policy, pst)
    df["source"] = name
    df["_images_root"] = source_images_root(paths, name)
    return df


def load_sources(cfg, paths, split: str) -> pd.DataFrame:
    names = list(cfg.data.sources) if split == "train" else [cfg.data.val_source]
    parts = [_read_source(cfg, paths, n, split) for n in names]
    df = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    if len(parts) > 1:
        log.info("Train з джерел: %s", {n: len(p) for n, p in zip(names, parts, strict=True)})
    return df


def sample_weights(df: pd.DataFrame, source_weights: dict) -> np.ndarray | None:
    """Ваги для WeightedRandomSampler: частка джерела у вибірці = його вага (рівномірно всередині джерела).

    {"mimic": 0.5, "chexpert": 0.5} -> у середньому половина батча з MIMIC. Порожньо -> None (звичайний shuffle).
    """
    if not source_weights or "source" not in df:
        return None
    counts = df["source"].value_counts()
    unknown = set(counts.index) - set(source_weights)
    if unknown:
        raise ValueError(f"data.source_weights без ваги для джерел {sorted(unknown)}")
    total = sum(float(source_weights[s]) for s in counts.index)
    w = df["source"].map(lambda s: float(source_weights[s]) / total / counts[s])
    return w.to_numpy(dtype=np.float64)


def manifest(cfg, paths) -> dict:
    """Опис джерел для split_manifest.json: md5 і розміри CSV кожного джерела і спліту."""
    from mediscan.utils.hashing import file_md5

    out = {}
    for name in dict.fromkeys([*cfg.data.sources, cfg.data.val_source]):
        splits = (["train"] if name in cfg.data.sources else []) + (
            ["val", "test"] if name == cfg.data.val_source else []
        )
        out[name] = {}
        for s in splits:
            try:
                f = source_csv(cfg, paths, name, s)
            except FileNotFoundError:
                out[name][s] = None
                continue
            df = pd.read_csv(f, usecols=["subject_id"])
            out[name][s] = {
                "file": f.name,
                "md5": file_md5(f),
                "rows": len(df),
                "patients": int(df["subject_id"].nunique()),
            }
    return out


LABEL_COLUMNS = list(LABELS)
