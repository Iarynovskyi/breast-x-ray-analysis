"""Одноразовий фікс 27.10.2026: прибрати зі сплітів CheXpert знімки з короткою стороною < 100 px.

Чому: деякі знімки CheXpert дуже витягнуті (напр. 88x256 після LongestMaxSize 256), а MIMICDataset
відкидає зображення з h або w < 100 як «бите» і валить усе тренування (run_048 упав на
train/patient27936/study1/view2_frontal.jpg). Такі кадри для класифікації грудної клітки однаково непридатні.

Що робить: читає лише заголовки JPEG (швидко), викидає такі рядки з chexpert_train/val/valid_radiologist.csv,
зберігає старі CSV як *.bak_20261027, дописує список викинутих у manifest.json і excluded_small.csv.
Сами знімки не видаляє.

Запуск з теки BE:  python scripts/one_off/2026-10-27_filter_small_chexpert.py
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

MIN_SIDE = 100  # той самий поріг, що в mediscan/data/dataset.py
BE = Path(__file__).resolve().parents[2]
SPLITS = BE / "data" / "processed" / "splits" / "chexpert_v1"
FILES = ["chexpert_train.csv", "chexpert_val.csv", "chexpert_valid_radiologist.csv"]


def image_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image

        with Image.open(path) as im:  # читає лише заголовок
            w, h = im.size
            return h, w
    except ImportError:
        import cv2

        img = cv2.imread(str(path))
        return None if img is None else img.shape[:2]
    except Exception:
        return None


def main() -> None:
    manifest_path = SPLITS / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(manifest["images_root"])
    excluded = []

    for name in FILES:
        csv = SPLITS / name
        df = pd.read_csv(csv)
        paths = [root / p for p in df["jpg_path"]]
        with ThreadPoolExecutor(max_workers=16) as ex:
            sizes = list(ex.map(image_size, paths))
        bad = [s is None or min(s) < MIN_SIDE for s in sizes]
        n_bad = sum(bad)
        print(f"{name}: {len(df)} рядків, викидаю {n_bad}")
        if n_bad:
            for p, s, b in zip(df["jpg_path"], sizes, bad):
                if b:
                    excluded.append({"split": name, "jpg_path": p, "size_hw": "missing" if s is None else f"{s[0]}x{s[1]}"})
            backup = csv.with_name(csv.name + ".bak_20261027")
            if not backup.exists():
                shutil.copy2(csv, backup)
            df[[not b for b in bad]].to_csv(csv, index=False)

    if excluded:
        pd.DataFrame(excluded).to_csv(SPLITS / "excluded_small.csv", index=False)
    manifest["excluded_small"] = {"min_side": MIN_SIDE, "count": len(excluded), "list": "excluded_small.csv"}
    import hashlib

    for name in FILES:
        if name in manifest.get("files", {}):
            manifest["files"][name]["rows"] = int(len(pd.read_csv(SPLITS / name, usecols=["jpg_path"])))
            manifest["files"][name]["md5"] = hashlib.md5((SPLITS / name).read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово: викинуто {len(excluded)} знімків (список у {SPLITS / 'excluded_small.csv'})")


if __name__ == "__main__":
    main()
