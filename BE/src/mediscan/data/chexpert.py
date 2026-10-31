"""CheXpert-v1.0-small (Stanford; Irvin et al., 2019) як ДРУГЕ джерело train / претрейн. Дані не завантажуються.

Угода Stanford (Research Use Agreement): лише некомерційне дослідження; знімки й похідні зображення (Grad-CAM)
не поширювати й не публікувати; дані лежать у data/ (у .gitignore).

Сирі дані (paths.chexpert_root, дефолт data/raw/chexpert): train.csv (223 414 рядків), valid.csv (234),
train/, valid/, опційно train_cheXbert.csv (офіційні мітки CheXbert). `Path` у train.csv має префікс
`CheXpert-v1.0-small/`, у train_cheXbert.csv — `CheXpert-v1.0/`; файли розпаковано БЕЗ цієї теки. Усе
нормалізується до ключа `train/patientXXXXX/studyY/viewZ_*.jpg` (`normalize_key`).

`mediscan data prep-chexpert` (prep_chexpert):
- лише фронтальні знімки (191 027 з 64 534 пацієнтів; бокові 32 387 виключено — у MIMIC-сплітах лише AP/PA);
- LongestMaxSize 256 + JPEG q95, як завантажені знімки MIMIC (legacy/scripts_data_prep/download_and_resize.py)
  -> data/interim/chexpert_256/<ключ> (наявні файли пропускаються, паралельно, з прогресом);
- data/processed/splits/chexpert_v1/{chexpert_train.csv, chexpert_val.csv} — спліт за пацієнтами ~95/5 (seed 42)
  для early stopping претрейну; chexpert_valid_radiologist.csv — офіційний valid.csv (202 фронтальні, мітки радіологів),
  лише для додаткової зовнішньої оцінки;
- колонки сумісні з strict_*.csv: dicom_id, subject_id (`chx_00001`), study_id (`chx_00001_s1`), ViewPosition (AP/PA),
  jpg_path (відносно data/interim/chexpert_256), 14 міток. Мітки СИРІ (NaN збережено): NaN потрібен політиці
  «порожнього батька» (data/hierarchy.py), а NaN -> 0 робить load_labels при читанні, як для MIMIC.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan.constants import LABELS
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
CHEXPERT_DIRNAME = "CheXpert-v1.0-small"
TARGET_LONG_SIDE = 256  # = LongestMaxSize(256) у трансформах і як у MIMIC
JPEG_QUALITY = 95
TRAIN_CSV, VAL_CSV, RADIOLOGIST_CSV = "chexpert_train.csv", "chexpert_val.csv", "chexpert_valid_radiologist.csv"
_KEY = re.compile(r"(?:^|/)((?:train|valid)/patient(\d+)/study(\d+)/[^/]+)$")


def chexpert_dir(paths) -> Path:
    """Тека з train.csv: <chexpert_root>/CheXpert-v1.0-small або сам chexpert_root (файли розпаковано без теки)."""
    root = Path(paths.chexpert_root)
    inner = root / CHEXPERT_DIRNAME
    return inner if (inner / "train.csv").exists() or not (root / "train.csv").exists() else root


def normalize_key(path: str) -> str:
    """`CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg` (або `CheXpert-v1.0/...`) -> `train/...`."""
    m = _KEY.search(str(path).replace("\\", "/"))
    if not m:
        raise ValueError(f"Path не у форматі .../(train|valid)/patientNNNNN/studyN/<файл>: {path!r}")
    return m.group(1)


def read_chexpert_csv(path: str | Path, labels_csv: str | Path | None = None) -> pd.DataFrame:
    """CSV CheXpert -> DataFrame у форматі strict_*.csv (лише фронтальні, мітки сирі з NaN).

    labels_csv (train_cheXbert.csv): мітки беруться звідти за спільним ключем, решта метаданих — з `path`.
    """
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
    key = df["Path"].map(normalize_key)
    ids = key.str.extract(_KEY)
    pat, st = ids[1].astype(np.int64), ids[2].astype(np.int64)
    out = pd.DataFrame(
        {
            "dicom_id": key.to_numpy(),
            "subject_id": [f"chx_{p:05d}" for p in pat],
            "study_id": [f"chx_{p:05d}_s{s}" for p, s in zip(pat, st, strict=True)],
            "ViewPosition": df["AP/PA"].fillna("").astype(str).to_numpy() if "AP/PA" in df.columns else "",
            "jpg_path": key.to_numpy(),
        }
    )
    if labels_csv is None:
        for k in LABELS:
            out[k] = df[k].to_numpy(dtype=np.float64)
    else:
        lab = pd.read_csv(labels_csv)
        lab["dicom_id"] = lab["Path"].map(normalize_key)
        lab = lab.drop_duplicates("dicom_id").set_index("dicom_id")[list(LABELS)]
        miss = ~out["dicom_id"].isin(lab.index)
        if miss.any():
            log.warning("%s: %d фронтальних знімків без міток CheXbert — виключено", labels_csv, int(miss.sum()))
            out = out[~miss]
        out = out.join(lab, on="dicom_id")
    return out.reset_index(drop=True)


def label_counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """{клас: {"1": n, "0": n, "-1": n, "NaN": n}} — як лейблер кодує мітки."""
    out = {}
    for k in LABELS:
        v = df[k]
        out[k] = {
            "1": int((v == 1).sum()),
            "0": int((v == 0).sum()),
            "-1": int((v == -1).sum()),
            "NaN": int(v.isna().sum()),
        }
    return out


def compare_labelers(paths) -> dict:
    """train.csv (лейблер CheXpert) vs train_cheXbert.csv на тих самих фронтальних знімках."""
    d = chexpert_dir(paths)
    a = read_chexpert_csv(d / "train.csv")
    b = read_chexpert_csv(d / "train.csv", labels_csv=d / "train_cheXbert.csv")
    return {"chexpert": label_counts(a), "chexbert": label_counts(b), "n": len(a), "n_chexbert": len(b)}


def format_labeler_table(res: dict) -> str:
    head = f"{'клас':<28}" + "".join(
        f"{h:>9}" for h in ("1 lbl", "1 cxb", "Δ", "-1 lbl", "-1 cxb", "NaN lbl", "NaN cxb")
    )
    lines = [head, "-" * len(head)]
    for k in LABELS:
        a, b = res["chexpert"][k], res["chexbert"][k]
        lines.append(
            f"{k:<28}{a['1']:>9}{b['1']:>9}{b['1'] - a['1']:>+9}{a['-1']:>9}{b['-1']:>9}{a['NaN']:>9}{b['NaN']:>9}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- препроцесинг
def resize_keep_aspect(img, long_side: int = TARGET_LONG_SIDE):
    """Як legacy download_and_resize: лише зменшення, пропорції зберігаються (= A.LongestMaxSize)."""
    import cv2

    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
    return img


def _resize_one(src: Path, dst: Path) -> str:
    import cv2

    if dst.exists():
        return "skipped"
    img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    if img is None or min(img.shape[:2]) < 50:
        return "decode_failed"
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst), resize_keep_aspect(img), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return "ok" if ok else "write_failed"


def resize_all(keys: list[str], src_root: Path, dst_root: Path, workers: int = 8) -> dict[str, list[str]]:
    from tqdm import tqdm

    status: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:  # cv2 відпускає GIL на I/O і декодуванні
        it = ex.map(lambda k: (k, _resize_one(src_root / k, dst_root / k)), keys)
        for k, s in tqdm(it, total=len(keys), desc="CheXpert -> 256 px", unit="img"):
            status.setdefault(s, []).append(k)
    return status


def image_hw(path: Path) -> tuple[int, int] | None:
    """(h, w) з заголовка JPEG (PIL читає лише заголовок); None — файлу немає або не читається."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
            return h, w
    except Exception:
        return None


def find_small(keys: list[str], root: Path, min_side: int, workers: int = 16) -> dict[str, str]:
    """{ключ: "HxW" | "missing"} для знімків, у яких коротша сторона < min_side (після ресайзу до 256).

    Такі кадри (напр. 88x256 — дуже витягнуті) MIMICDataset відкидає як «биті» й валить тренування (run_048,
    27.10); для класифікації грудної клітки вони однаково непридатні.
    """
    with ThreadPoolExecutor(max_workers=workers) as ex:
        sizes = list(ex.map(lambda k: image_hw(root / k), keys))
    return {
        k: ("missing" if s is None else f"{s[0]}x{s[1]}")
        for k, s in zip(keys, sizes, strict=True)
        if s is None or min(s) < min_side
    }


def split_by_patient(df: pd.DataFrame, val_frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import GroupShuffleSplit

    tr, va = next(
        GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed).split(df, groups=df["subject_id"])
    )
    return df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)


def prep_chexpert(
    paths,
    labels: str = "chexpert",
    workers: int = 8,
    limit: int | None = None,
    val_frac: float = 0.05,
    seed: int = 42,
    min_side: int | None = None,
) -> dict:
    """Ресайз фронтальних знімків + спліти chexpert_v1. limit — перші N фронтальних знімків train (smoke).

    min_side (дефолт = MIN_SIDE з data/dataset.py, 100 px): знімки з коротшою стороною менше після ресайзу
    виключаються зі сплітів (список — excluded_small.csv); самі файли не видаляються.
    """
    from mediscan.data.dataset import MIN_SIDE
    from mediscan.utils.hashing import file_md5

    min_side = MIN_SIDE if min_side is None else min_side

    if labels not in ("chexpert", "chexbert"):
        raise ValueError("labels: chexpert | chexbert")
    d = chexpert_dir(paths)
    lab_csv = d / "train_cheXbert.csv" if labels == "chexbert" else None
    if lab_csv is not None and not lab_csv.exists():
        raise FileNotFoundError(f"{lab_csv}: поклади train_cheXbert.csv (Stanford AIMI) у {d}")
    train = read_chexpert_csv(d / "train.csv", labels_csv=lab_csv)
    valid = read_chexpert_csv(d / "valid.csv")
    if limit:
        train = train.head(limit).copy()
    out_img = Path(paths.chexpert_images_root)
    log.info("CheXpert: %d фронтальних train + %d valid -> %s", len(train), len(valid), out_img)
    status = resize_all([*train["jpg_path"], *valid["jpg_path"]], d, out_img, workers)
    bad = {k for s, ks in status.items() if s not in ("ok", "skipped") for k in ks}
    if bad:
        log.warning("Не оброблено %d знімків (виключено зі сплітів): %s", len(bad), sorted(bad)[:5])
    train, valid = train[~train["jpg_path"].isin(bad)], valid[~valid["jpg_path"].isin(bad)]
    small = find_small([*train["jpg_path"], *valid["jpg_path"]], out_img, min_side)
    if small:
        log.warning("Знімків з коротшою стороною < %d px: %d — виключено зі сплітів", min_side, len(small))
    train, valid = train[~train["jpg_path"].isin(small)], valid[~valid["jpg_path"].isin(small)]
    tr, va = split_by_patient(train, val_frac, seed)
    out_split = Path(paths.chexpert_splits_root)
    out_split.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"jpg_path": k, "size_hw": v} for k, v in sorted(small.items())], columns=["jpg_path", "size_hw"]
    ).to_csv(out_split / "excluded_small.csv", index=False)
    tr.to_csv(out_split / TRAIN_CSV, index=False)
    va.to_csv(out_split / VAL_CSV, index=False)
    valid.to_csv(out_split / RADIOLOGIST_CSV, index=False)
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": str(d),
        "labels": labels,
        "limit": limit,
        "val_frac": val_frac,
        "seed": seed,
        "images_root": str(out_img),
        "resize": {"long_side": TARGET_LONG_SIDE, "jpeg_quality": JPEG_QUALITY},
        "status": {s: len(ks) for s, ks in status.items()},
        "excluded_small": {"min_side": min_side, "count": len(small), "list": "excluded_small.csv"},
        "files": {
            n: {"rows": len(x), "patients": int(x["subject_id"].nunique()), "md5": file_md5(out_split / n)}
            for n, x in ((TRAIN_CSV, tr), (VAL_CSV, va), (RADIOLOGIST_CSV, valid))
        },
        "views": {k: int(v) for k, v in train["ViewPosition"].value_counts().items()},
    }
    (out_split / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
