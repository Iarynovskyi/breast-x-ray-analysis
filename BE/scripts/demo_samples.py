"""Знімки для ручної перевірки API/фронту + «правильна відповідь» до них.

Два режими (запуск з теки BE):

  python scripts/demo_samples.py --n 10
      Копіює N випадкових знімків з MIMIC **val** (модель їх не бачила під час навчання) у
      data/interim/demo_val/ і пише поруч truth.csv: мітки лікаря (1 / 0 / -1 невизначено / порожньо),
      проєкцію і текст звіту радіолога. Ці файли й завантажуй в API або фронт.
      --positive "Pleural Effusion"  — брати лише знімки з цією патологією (=1).

  python scripts/demo_samples.py --dicom <dicom_id або ім'я файлу .jpg>
      Показує, з якого спліту знімок, його мітки і звіт радіолога.
      Якщо спліт = train, модель цей знімок бачила, тож результат на ньому оптимістичний.

Дані під PhysioNet DUA: data/interim/ вже в .gitignore, нікуди не викладати.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

BE = Path(__file__).resolve().parents[1]
SPLITS = BE / "data" / "processed" / "splits" / "strict_v2"
IMAGES = BE / "data" / "raw" / "mimic-cxr-jpg" / "files"
REPORTS = BE / "data" / "processed" / "nlp" / "reports_clean.csv"
OUT = BE / "data" / "interim" / "demo_val"
LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
    "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
    "Pneumothorax", "Support Devices",
]


def load(split: str) -> pd.DataFrame:
    df = pd.read_csv(SPLITS / f"strict_{split}.csv")
    df["split"] = split
    return df


def reports() -> pd.DataFrame:
    if not REPORTS.exists():
        return pd.DataFrame(columns=["study_id", "findings", "impression"])
    return pd.read_csv(REPORTS, usecols=["study_id", "findings", "impression"])


def fmt_labels(row) -> str:
    pos = [k for k in LABELS if row[k] == 1]
    unc = [k for k in LABELS if row[k] == -1]
    s = "ПОЗИТИВНІ: " + (", ".join(pos) if pos else "—")
    if unc:
        s += " | невизначені (-1): " + ", ".join(unc)
    return s


def show(row, rep: pd.DataFrame) -> None:
    print(f"\n{row['dicom_id']}  |  спліт: {row['split']}  |  {row.get('ViewPosition', '')}  |  study {row['study_id']}")
    if row["split"] == "train":
        print("  ⚠ цей знімок був у train — модель його бачила")
    print("  " + fmt_labels(row))
    r = rep[rep["study_id"] == row["study_id"]]
    if len(r):
        f, i = r.iloc[0]["findings"], r.iloc[0]["impression"]
        if isinstance(f, str) and f:
            print(f"  FINDINGS:   {f}")
        if isinstance(i, str) and i:
            print(f"  IMPRESSION: {i}")
    else:
        print("  (звіту немає або без секцій FINDINGS/IMPRESSION)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--positive", default=None, help="лише знімки з цією патологією = 1")
    ap.add_argument("--dicom", default=None, help="показати правильну відповідь для одного знімка")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rep = reports()

    if args.dicom:
        d = Path(args.dicom).stem
        df = pd.concat([load(s) for s in ("train", "val", "test")])
        hit = df[df["dicom_id"] == d]
        if hit.empty:
            raise SystemExit(f"{d}: немає в strict-сплітах (можливо, це знімок CheXpert або чужий файл)")
        show(hit.iloc[0], rep)
        return

    val = load("val")
    if args.positive:
        if args.positive not in LABELS:
            raise SystemExit(f"Невідомий клас. Доступні: {', '.join(LABELS)}")
        val = val[val[args.positive] == 1]
    pick = val.sample(n=min(args.n, len(val)), random_state=args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in pick.iterrows():
        src = IMAGES / row["jpg_path"]
        if not src.exists():
            print(f"  пропущено, файлу немає: {src}")
            continue
        dst = OUT / f"{row['dicom_id']}.jpg"
        shutil.copy2(src, dst)
        show(row, rep)
        r = rep[rep["study_id"] == row["study_id"]]
        rows.append({
            "file": dst.name, "view": row.get("ViewPosition", ""),
            "positives": ", ".join(k for k in LABELS if row[k] == 1) or "—",
            "uncertain": ", ".join(k for k in LABELS if row[k] == -1),
            "findings": r.iloc[0]["findings"] if len(r) else "",
            "impression": r.iloc[0]["impression"] if len(r) else "",
            **{k: row[k] for k in LABELS},
        })
    pd.DataFrame(rows).to_csv(OUT / "truth.csv", index=False, encoding="utf-8-sig")
    print(f"\nСкопійовано {len(rows)} знімків -> {OUT}\nПравильні відповіді: {OUT / 'truth.csv'} (відкривається в Excel)")


if __name__ == "__main__":
    main()
