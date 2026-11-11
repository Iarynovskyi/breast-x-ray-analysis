"""Перетин strict-сплітів з ОФІЦІЙНИМ розбиттям MIMIC-CXR (mimic-cxr-2.0.0-split.csv.gz), 02.11.2026.

Навіщо: готові VLM (LLaVA-Rad, MAIRA, CheXagent, MedGemma) навчались на офіційному train MIMIC-CXR. Чесно
порівнювати їх з нашими моделями можна лише на знімках, яких вони не бачили, тобто на офіційному test, і
водночас наші моделі теж не бачили (strict_val / strict_test). Звідси «чисті» підмножини:

- strict_test ∩ official_test -> data/processed/splits/strict_v2/strict_test_official_test.csv (лише фінальні звіти,
  правило 7);
- strict_val ∩ official_test  -> strict_val_official_test.csv (для вибору налаштувань на етапі 2);
- official_overlap.json — повна таблиця strict_{train,val,test} × official {train,validate,test} за знімками,
  дослідженнями й пацієнтами + md5 нових CSV.

Колонки нових CSV ті самі, що в strict_*.csv (+ official_split). Самі strict_*.csv і manifest.json не змінюються.
Зіставлення — за dicom_id (у CSV MIMIC він унікальний); study_id/subject_id перевіряються на збіг.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

OFFICIAL_SPLIT_FILE = "mimic-cxr-2.0.0-split.csv.gz"
OFFICIAL_SPLITS = ("train", "validate", "test")
STRICT_SPLITS = ("train", "val", "test")
OVERLAP_JSON = "official_overlap.json"


def subset_csv_name(strict: str, official: str = "test") -> str:
    return f"strict_{strict}_official_{official}.csv"


def read_official_split(paths) -> pd.DataFrame:
    f = Path(paths.raw(OFFICIAL_SPLIT_FILE))
    if not f.exists():
        raise FileNotFoundError(
            f"{f}: поклади mimic-cxr-2.0.0-split.csv.gz (PhysioNet, MIMIC-CXR-JPG 2.1.0) у {f.parent}"
        )
    df = pd.read_csv(f, dtype={"dicom_id": str})
    missing = {"dicom_id", "study_id", "subject_id", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"{f}: немає колонок {sorted(missing)}")
    if df["dicom_id"].duplicated().any():
        raise ValueError(f"{f}: dicom_id не унікальні")
    return df


def attach_official(strict: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    """strict + колонка official_split (NaN — знімка немає в офіційному файлі)."""
    o = official.set_index("dicom_id")
    out = strict.copy()
    out["official_split"] = out["dicom_id"].astype(str).map(o["split"])
    hit = out["official_split"].notna()
    ids = out.loc[hit, "dicom_id"].astype(str)
    bad = (o.loc[ids, "study_id"].to_numpy() != out.loc[hit, "study_id"].to_numpy()) | (
        o.loc[ids, "subject_id"].to_numpy() != out.loc[hit, "subject_id"].to_numpy()
    )
    if bad.any():
        raise ValueError(f"{int(bad.sum())} знімків мають інший study_id/subject_id в офіційному спліті")
    return out


def overlap_table(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """{official_split|missing: {images, studies, patients}} для одного strict-спліту."""
    out = {}
    key = df["official_split"].fillna("missing")
    for s in (*OFFICIAL_SPLITS, "missing"):
        part = df[key == s]
        out[s] = {
            "images": len(part),
            "studies": int(part["study_id"].nunique()),
            "patients": int(part["subject_id"].nunique()),
        }
    return out


def build_official_overlap(paths, write: bool = True) -> dict:
    """Рахує перетини й (write=True) пише чисті підмножини та official_overlap.json у теку strict-сплітів."""
    from mediscan.utils.hashing import file_md5

    official = read_official_split(paths)
    res: dict = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "official_file": OFFICIAL_SPLIT_FILE,
        "official_counts": {
            s: {
                "images": int((official["split"] == s).sum()),
                "studies": int(official.loc[official["split"] == s, "study_id"].nunique()),
                "patients": int(official.loc[official["split"] == s, "subject_id"].nunique()),
            }
            for s in OFFICIAL_SPLITS
        },
        "strict": {},
        "subsets": {},
    }
    pairs_csv = Path(paths.nlp("multimodal_dataset.csv"))
    with_report = set(pd.read_csv(pairs_csv, usecols=["jpg_path"])["jpg_path"]) if pairs_csv.exists() else None
    for s in STRICT_SPLITS:
        f = Path(paths.split(f"strict_{s}.csv"))
        df = attach_official(pd.read_csv(f, dtype={"dicom_id": str}), official)
        res["strict"][s] = {
            "file_md5": file_md5(f),
            "images": len(df),
            "overlap": overlap_table(df),
            "in_official_train_frac": round(float((df["official_split"] == "train").mean()), 4),
        }
        if s in ("val", "test"):
            sub = df[df["official_split"] == "test"].reset_index(drop=True)
            name = subset_csv_name(s)
            entry = {
                "rows": len(sub),
                "studies": int(sub["study_id"].nunique()),
                "patients": int(sub["subject_id"].nunique()),
                "views": {k: int(v) for k, v in sub["ViewPosition"].value_counts().items()}
                if "ViewPosition" in sub
                else {},
                # знімків зі звітом (пари NLP, multimodal_dataset.csv) — для оцінки генерації звітів
                "with_report": int(sub["jpg_path"].isin(with_report).sum()) if with_report is not None else None,
            }
            if write:
                out = Path(paths.split(name))
                sub.to_csv(out, index=False)
                entry["md5"] = file_md5(out)
            res["subsets"][name] = entry
    res["note"] = (
        "strict-спліт розбито за пацієнтами з ~18% знімків MIMIC; офіційний спліт теж за пацієнтами. "
        "Підмножини strict_{val,test}_official_test не бачили ні наші моделі (train = strict_train), "
        "ні моделі, навчені на офіційному train. Решта strict_val/strict_test майже повністю лежить в "
        "офіційному train (in_official_train_frac), тобто сторонні VLM їх бачили: порівнювати VLM на "
        "повних strict_val/strict_test некоректно."
    )
    if write:
        Path(paths.split(OVERLAP_JSON)).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def format_overlap(res: dict) -> str:
    head = f"{'strict \\ official':<18}" + "".join(f"{s:>22}" for s in (*OFFICIAL_SPLITS, "missing"))
    lines = ["знімки / дослідження / пацієнти", head, "-" * len(head)]
    for s, r in res["strict"].items():
        cells = "".join(
            f"{'{} / {} / {}'.format(v['images'], v['studies'], v['patients']):>22}" for v in r["overlap"].values()
        )
        lines.append(f"strict_{s:<11}{cells}")
    lines.append("")
    for name, e in res["subsets"].items():
        lines.append(
            f"{name}: {e['rows']} знімків, {e['studies']} досліджень, {e['patients']} пацієнтів, "
            f"зі звітом {e.get('with_report')}, проєкції {e['views']}"
        )
    lines.append(
        "частка в офіційному train: "
        + ", ".join(f"strict_{s} {r['in_official_train_frac']:.1%}" for s, r in res["strict"].items())
    )
    return "\n".join(lines)
