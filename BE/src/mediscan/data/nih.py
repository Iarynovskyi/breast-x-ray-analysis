"""NIH ChestX-ray14 (Wang et al., 2017) — ЗОВНІШНІЙ тест (02.11.2026). Лише офіційний test_list.txt, без train.

Ліцензія NIH: дані можна використовувати без обмежень, але треба цитувати Wang et al. (CVPR 2017) і NIH Clinical
Center. Знімки однаково лежать у data/ (у .gitignore) і не комітяться.

Сирі дані (paths.nih_root, дефолт data/raw/nih-cxr14), Kaggle `nih-chest-xrays/data`. Підтримуються обидва варіанти:
- розпакована тека: Data_Entry_2017.csv, test_list.txt, images_001/images/*.png … images_012/images/*.png;
- архів *.zip у цій теці (як качає Kaggle), той самий вміст; знімки читаються прямо з архіву, розпаковувати
  ~45 GB не треба.

`mediscan data prep-nih` (prep_nih):
- test_list.txt (25 596 знімків, 2 797 пацієнтів; офіційне розбиття за пацієнтами);
- PNG 1024x1024 -> LongestMaxSize 256 + JPEG q95 -> data/interim/nih_256/<Image Index>.jpg (як MIMIC/CheXpert);
- фільтр малих знімків (коротша сторона < 100 px після ресайзу), як у prep-chexpert;
- data/processed/splits/nih_cxr14/nih_test.csv у форматі strict_*.csv + manifest.json.

Мапінг класів NIH -> наші 14 (NIH_TO_OURS): Atelectasis, Cardiomegaly, Consolidation, Edema, Pneumonia, Pneumothorax
напряму; Effusion -> Pleural Effusion; Mass | Nodule -> Lung Lesion; Pleural_Thickening -> Pleural Other;
«No Finding» -> No Finding. Класів, яких у NIH немає (Enlarged Cardiomediastinum, Fracture, Lung Opacity, Support
Devices), = -1 (маскуються в метриках). Emphysema, Fibrosis, Hernia, Infiltration у 14 не входять; Infiltration,
Mass, Nodule зберігаються окремими колонкою (nih_*) для додаткових рядків eval-domains (Infiltration НЕ мапиться на
Lung Opacity — спірне рішення, лише окремий рядок).

ЧЕСНО: мітки NIH теж автоматичні (NLP зі звітів, заявлена точність лейблера > 90%, але переоцінки радіологами
показали помітний шум, напр. Oakden-Rayner 2019). Це зовнішня, але шумна перевірка.
"""

from __future__ import annotations

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from mediscan.constants import LABELS
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
ENTRY_CSV, TEST_LIST = "Data_Entry_2017.csv", "test_list.txt"
TEST_CSV = "nih_test.csv"
TARGET_LONG_SIDE, JPEG_QUALITY = 256, 95

# NIH-клас -> наш клас (Lung Lesion = Mass АБО Nodule)
NIH_TO_OURS = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Pneumonia": "Pneumonia",
    "Pneumothorax": "Pneumothorax",
    "Effusion": "Pleural Effusion",
    "Mass": "Lung Lesion",
    "Nodule": "Lung Lesion",
    "Pleural_Thickening": "Pleural Other",
    "No Finding": "No Finding",
}
NIH_CLASSES = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
    "No Finding",
)
MASKED = tuple(k for k in LABELS if k not in set(NIH_TO_OURS.values()))  # -1: класу в NIH немає
EXTRA = ("Infiltration", "Mass", "Nodule")  # окремі колонки nih_<клас>; додаткові рядки eval-domains
# додатковий рядок eval-domains: (колонка міток NIH, наш клас, чий скор беремо)
EXTRA_ROWS = (
    ("nih_Infiltration", "Lung Opacity"),
    ("nih_Mass", "Lung Lesion"),
    ("nih_Nodule", "Lung Lesion"),
)


# ---------------------------------------------------------------- джерело (тека або zip)
class NIHSource:
    """Читає Data_Entry_2017.csv, test_list.txt і PNG з теки або з .zip (одне джерело на prep)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.zip: zipfile.ZipFile | None = None
        self.dir: Path | None = None
        self.members: dict[str, str] = {}  # basename -> шлях усередині джерела
        if (self.root / ENTRY_CSV).exists():
            self.dir = self.root
        else:
            zips = sorted(self.root.glob("*.zip"))
            if not zips:
                raise FileNotFoundError(
                    f"{self.root}: немає {ENTRY_CSV} і архіву *.zip. Скачай Kaggle nih-chest-xrays/data у цю теку "
                    "(див. README «NIH ChestX-ray14»)"
                )
            try:
                self.zip = zipfile.ZipFile(zips[0])
            except zipfile.BadZipFile as e:
                raise FileNotFoundError(f"{zips[0]}: не zip або ще не докачаний ({e})") from e
        self._index()

    def _index(self) -> None:
        if self.zip is not None:
            names = self.zip.namelist()
        else:
            names = [p.relative_to(self.dir).as_posix() for p in self.dir.glob("images_*/images/*.png")]
            names += [n for n in (ENTRY_CSV, TEST_LIST) if (self.dir / n).exists()]
        for n in names:
            base = PurePosixPath(n).name
            if base.lower().endswith(".png") or base in (ENTRY_CSV, TEST_LIST):
                # у Kaggle-архіві CSV лежить у корені; якщо є дублікати — перший за алфавітом шлях
                self.members.setdefault(base, n)

    @property
    def kind(self) -> str:
        return "zip" if self.zip is not None else "dir"

    def read_bytes(self, name: str) -> bytes:
        member = self.members.get(name)
        if member is None:
            raise FileNotFoundError(f"{name} немає в {self.root} ({self.kind})")
        if self.zip is not None:
            return self.zip.read(member)  # ZipFile безпечний для читання з кількох потоків (спільний lock)
        return (self.dir / member).read_bytes()

    def read_text(self, name: str) -> str:
        return self.read_bytes(name).decode("utf-8")

    def close(self) -> None:
        if self.zip is not None:
            self.zip.close()


# ---------------------------------------------------------------- мітки
def parse_entries(entries: pd.DataFrame, test_names: list[str]) -> pd.DataFrame:
    """Data_Entry_2017 (рядки test_list) -> формат strict_*.csv: dicom_id, subject_id (`nih_00001`),
    study_id (`nih_00001_f000` — follow-up), ViewPosition (PA/AP), jpg_path (`<stem>.jpg`), 14 міток + nih_*."""
    need = {"Image Index", "Finding Labels", "Patient ID", "View Position"}
    missing = need - set(entries.columns)
    if missing:
        raise ValueError(f"{ENTRY_CSV}: немає колонок {sorted(missing)}")
    df = entries.set_index("Image Index").loc[list(dict.fromkeys(test_names))].reset_index()
    findings = df["Finding Labels"].fillna("").astype(str).str.split("|")
    sets = [set(f.strip() for f in fs if f.strip()) for fs in findings]
    unknown = set().union(*sets) - set(NIH_CLASSES) if sets else set()
    if unknown:
        raise ValueError(f"{ENTRY_CSV}: невідомі класи {sorted(unknown)}")
    stem = df["Image Index"].astype(str).str.replace(r"\.png$", "", regex=True)
    pid = df["Patient ID"].astype(np.int64)
    fu = df["Follow-up #"].astype(np.int64) if "Follow-up #" in df else pd.Series(0, index=df.index)
    out = pd.DataFrame(
        {
            "dicom_id": stem.to_numpy(),
            "subject_id": [f"nih_{p:05d}" for p in pid],
            "study_id": [f"nih_{p:05d}_f{f:03d}" for p, f in zip(pid, fu, strict=True)],
            "ViewPosition": df["View Position"].fillna("").astype(str).to_numpy(),
            "jpg_path": (stem + ".jpg").to_numpy(),
            "nih_labels": df["Finding Labels"].astype(str).to_numpy(),
        }
    )
    for k in LABELS:
        if k in MASKED:
            out[k] = -1.0
            continue
        srcs = [n for n, o in NIH_TO_OURS.items() if o == k]
        out[k] = np.array([float(any(s in st for s in srcs)) for st in sets])
    for k in EXTRA:
        out[f"nih_{k}"] = np.array([float(k in st) for st in sets])
    return out


def label_summary(df: pd.DataFrame) -> dict[str, int]:
    """Позитиви на клас (наші 14 без замаскованих + nih_*)."""
    out = {k: int((df[k] == 1).sum()) for k in LABELS if k not in MASKED}
    out.update({c: int(df[c].sum()) for c in df.columns if c.startswith("nih_") and c != "nih_labels"})
    return out


# ---------------------------------------------------------------- препроцесинг
def _resize_one(src: NIHSource, name: str, dst: Path) -> str:
    import cv2

    from mediscan.data.chexpert import resize_keep_aspect

    if dst.exists():
        return "skipped"
    try:
        buf = np.frombuffer(src.read_bytes(name), np.uint8)
    except FileNotFoundError:
        return "missing"
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)  # частина PNG NIH — RGBA; беремо яскравість
    if img is None or min(img.shape[:2]) < 50:
        return "decode_failed"
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst), resize_keep_aspect(img, TARGET_LONG_SIDE), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return "ok" if ok else "write_failed"


def prep_nih(paths, workers: int = 8, limit: int | None = None, min_side: int | None = None) -> dict:
    """Ресайз знімків офіційного test_list + nih_test.csv + manifest.json. limit — перші N (smoke)."""
    from tqdm import tqdm

    from mediscan.data.chexpert import find_small
    from mediscan.data.dataset import MIN_SIDE
    from mediscan.utils.hashing import file_md5

    min_side = MIN_SIDE if min_side is None else min_side
    src = NIHSource(Path(paths.nih_root))
    try:
        if ENTRY_CSV not in src.members or TEST_LIST not in src.members:
            raise FileNotFoundError(f"{src.root} ({src.kind}): немає {ENTRY_CSV} або {TEST_LIST}")
        import io

        entries = pd.read_csv(io.StringIO(src.read_text(ENTRY_CSV)))
        names = [ln.strip() for ln in src.read_text(TEST_LIST).splitlines() if ln.strip()]
        if limit:
            names = names[:limit]
        df = parse_entries(entries, names)
        out_img = Path(paths.nih_images_root)
        log.info("NIH test: %d знімків (%s) -> %s", len(df), src.kind, out_img)
        status: dict[str, list[str]] = {}
        png = [f"{s}.png" for s in df["dicom_id"]]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            it = ex.map(lambda n: (n, _resize_one(src, n, out_img / n.replace(".png", ".jpg"))), png)
            for n, s in tqdm(it, total=len(png), desc="NIH -> 256 px", unit="img"):
                status.setdefault(s, []).append(n.replace(".png", ".jpg"))
    finally:
        src.close()
    bad = {k for s, ks in status.items() if s not in ("ok", "skipped") for k in ks}
    if bad:
        log.warning("Не оброблено %d знімків (виключено): %s", len(bad), sorted(bad)[:5])
    df = df[~df["jpg_path"].isin(bad)]
    small = find_small(df["jpg_path"].tolist(), out_img, min_side)
    if small:
        log.warning("Знімків з коротшою стороною < %d px: %d — виключено", min_side, len(small))
    df = df[~df["jpg_path"].isin(small)].reset_index(drop=True)
    out_split = Path(paths.nih_splits_root)
    out_split.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"jpg_path": k, "size_hw": v} for k, v in sorted(small.items())], columns=["jpg_path", "size_hw"]
    ).to_csv(out_split / "excluded_small.csv", index=False)
    df.to_csv(out_split / TEST_CSV, index=False)
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": str(src.root),
        "source_kind": src.kind,
        "split": "official test_list.txt",
        "limit": limit,
        "images_root": str(out_img),
        "resize": {"long_side": TARGET_LONG_SIDE, "jpeg_quality": JPEG_QUALITY},
        "status": {s: len(ks) for s, ks in status.items()},
        "excluded_small": {"min_side": min_side, "count": len(small), "list": "excluded_small.csv"},
        "files": {
            TEST_CSV: {
                "rows": len(df),
                "patients": int(df["subject_id"].nunique()),
                "md5": file_md5(out_split / TEST_CSV),
            }
        },
        "views": {k: int(v) for k, v in df["ViewPosition"].value_counts().items()},
        "label_map": NIH_TO_OURS,
        "masked": list(MASKED),
        "positives": label_summary(df),
    }
    (out_split / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
