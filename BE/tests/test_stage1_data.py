"""Етап 1 (02.11): перетин з офіційним сплітом MIMIC, адаптер NIH ChestX-ray14, домен nih_test. CPU, синтетика."""

import json
import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest

from mediscan.constants import LABELS


def _paths(tmp_path, **kw):
    from mediscan.config import PathsConfig
    from mediscan.paths import get_paths

    return get_paths(PathsConfig(**kw), root=tmp_path)


# ---------------------------------------------------------------- офіційний спліт MIMIC
def _strict(n, start, rng):
    rows = []
    for i in range(n):
        pid = start + i // 2
        rows.append(
            {
                "dicom_id": f"d{start + i:05d}",
                "subject_id": pid,
                "study_id": 50_000_000 + start + i,
                "ViewPosition": "AP" if i % 3 else "PA",
                "jpg_path": f"p10/p{pid}/s{50_000_000 + start + i}/d{start + i:05d}.jpg",
                **{k: float(rng.integers(0, 2)) for k in LABELS},
            }
        )
    return pd.DataFrame(rows)


def test_official_overlap_counts_and_subsets(tmp_path, rng):
    from mediscan.data.official_split import build_official_overlap, format_overlap

    (tmp_path / "splits").mkdir()
    (tmp_path / "raw").mkdir()
    (tmp_path / "nlp").mkdir()
    parts = {"train": _strict(10, 0, rng), "val": _strict(6, 100, rng), "test": _strict(6, 200, rng)}
    for s, df in parts.items():
        df.to_csv(tmp_path / "splits" / f"strict_{s}.csv", index=False)
    allimg = pd.concat(parts.values())
    # офіційний: val пацієнт 100 і test пацієнти 200, 201 -> test; решта train; один знімок train -> validate
    split = np.where(allimg["subject_id"].isin([100, 200, 201]), "test", "train").astype(object)
    split[0] = "validate"
    off = allimg[["dicom_id", "study_id", "subject_id"]].assign(split=split)
    off.to_csv(tmp_path / "raw" / "mimic-cxr-2.0.0-split.csv.gz", index=False, compression="gzip")
    pairs = parts["test"].head(3)[["jpg_path"]]
    pairs.to_csv(tmp_path / "nlp" / "multimodal_dataset.csv", index=False)
    paths = _paths(tmp_path, splits_root="splits", raw_root="raw", nlp_root="nlp")
    res = build_official_overlap(paths)
    assert res["strict"]["val"]["overlap"]["test"] == {"images": 2, "studies": 2, "patients": 1}
    assert res["strict"]["train"]["overlap"]["validate"]["images"] == 1
    sub = pd.read_csv(tmp_path / "splits" / "strict_test_official_test.csv")
    assert (
        len(sub) == 4
        and set(sub["official_split"]) == {"test"}
        and list(sub.columns[:5]) == list(parts["test"].columns[:5])
    )
    assert res["subsets"]["strict_test_official_test.csv"]["with_report"] == 3
    assert (tmp_path / "splits" / "official_overlap.json").exists()
    assert "strict_val" in format_overlap(res)
    # невідповідність study_id -> помилка
    off.loc[off.index[-1], "study_id"] = 1
    off.to_csv(tmp_path / "raw" / "mimic-cxr-2.0.0-split.csv.gz", index=False, compression="gzip")
    with pytest.raises(ValueError):
        build_official_overlap(paths, write=False)


# ---------------------------------------------------------------- NIH
_ENTRIES = [
    ("00000001_000.png", "Cardiomegaly|Effusion", 0, 1, "PA"),
    ("00000001_001.png", "Mass|Infiltration", 1, 1, "PA"),
    ("00000002_000.png", "No Finding", 0, 2, "AP"),
    ("00000003_000.png", "Nodule|Pleural_Thickening|Hernia", 0, 3, "PA"),
    ("00000004_000.png", "Pneumothorax", 0, 4, "AP"),
    ("00000005_000.png", "Edema", 0, 5, "PA"),  # не в test_list
]


def _png(h=1024, w=1024, seed=0):
    img = (np.random.default_rng(seed).random((h, w)) * 255).astype(np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def _nih_files(small: str | None = "00000004_000.png"):
    csv = "Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,Patient Gender,View Position\n" + "".join(
        f"{n},{lab},{fu},{pid},50,M,{v}\n" for n, lab, fu, pid, v in _ENTRIES
    )
    test = "\n".join(n for n, *_ in _ENTRIES[:5]) + "\n"
    imgs = {n: _png(80 if n == small else 512, 512, i) for i, (n, *_) in enumerate(_ENTRIES)}
    return csv, test, imgs


def test_nih_parse_mapping():
    from mediscan.data.nih import MASKED, parse_entries

    csv, test, _ = _nih_files()
    import io

    df = parse_entries(pd.read_csv(io.StringIO(csv)), test.split())
    assert len(df) == 5 and df["subject_id"].tolist()[:2] == ["nih_00001", "nih_00001"]
    assert df["study_id"].tolist()[1] == "nih_00001_f001" and df["jpg_path"][0] == "00000001_000.jpg"
    r = df.set_index("dicom_id")
    assert r.loc["00000001_000", "Pleural Effusion"] == 1 and r.loc["00000001_000", "Cardiomegaly"] == 1
    assert r.loc["00000001_001", "Lung Lesion"] == 1 and r.loc["00000001_001", "nih_Infiltration"] == 1
    assert r.loc["00000003_000", "Lung Lesion"] == 1 and r.loc["00000003_000", "Pleural Other"] == 1
    assert r.loc["00000002_000", "No Finding"] == 1 and r.loc["00000001_000", "No Finding"] == 0
    assert set(MASKED) == {"Enlarged Cardiomediastinum", "Fracture", "Lung Opacity", "Support Devices"}
    assert (df[list(MASKED)] == -1).all().all()
    assert (df["Lung Opacity"] == -1).all()  # Infiltration НЕ мапиться на Lung Opacity
    with pytest.raises(ValueError):
        parse_entries(pd.read_csv(io.StringIO(csv.replace("Pneumothorax", "Unicorn"))), test.split())


@pytest.mark.parametrize("kind", ["dir", "zip"])
def test_prep_nih_from_dir_and_zip(tmp_path, kind):
    from mediscan.data.nih import prep_nih

    csv, test, imgs = _nih_files()
    raw = tmp_path / "raw_nih"
    raw.mkdir()
    if kind == "dir":
        (raw / "Data_Entry_2017.csv").write_text(csv, encoding="utf-8")
        (raw / "test_list.txt").write_text(test, encoding="utf-8")
        for i, (n, b) in enumerate(imgs.items()):
            d = raw / f"images_{1 + i % 2:03d}" / "images"
            d.mkdir(parents=True, exist_ok=True)
            (d / n).write_bytes(b)
    else:
        with zipfile.ZipFile(raw / "archive.zip", "w") as z:
            z.writestr("Data_Entry_2017.csv", csv)
            z.writestr("test_list.txt", test)
            for i, (n, b) in enumerate(imgs.items()):
                z.writestr(f"images_{1 + i % 2:03d}/images/{n}", b)
    paths = _paths(
        tmp_path, nih_root=str(raw), nih_images_root=str(tmp_path / "nih256"), nih_splits_root=str(tmp_path / "nihs")
    )
    m = prep_nih(paths, workers=2)
    assert m["source_kind"] == kind and m["status"]["ok"] == 5
    out = pd.read_csv(tmp_path / "nihs" / "nih_test.csv")
    assert len(out) == 4 and "00000004_000.jpg" not in set(out["jpg_path"])  # малий (80x512 -> 40x256) виключено
    img = cv2.imread(str(tmp_path / "nih256" / "00000001_000.jpg"), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (256, 256)
    man = json.loads((tmp_path / "nihs" / "manifest.json").read_text(encoding="utf-8"))
    assert man["excluded_small"]["count"] == 1 and man["positives"]["Lung Lesion"] == 2
    assert prep_nih(paths, workers=2)["status"] == {"skipped": 5}  # повторний запуск нічого не перераховує


def test_nih_missing_or_partial_zip(tmp_path):
    from mediscan.data.nih import NIHSource

    with pytest.raises(FileNotFoundError):
        NIHSource(tmp_path)
    (tmp_path / "nih.zip").write_bytes(b"PK\x03\x04" + b"\0" * 100)  # недокачаний архів
    with pytest.raises(FileNotFoundError, match="докачаний"):
        NIHSource(tmp_path)


def test_nih_extra_rows_and_domain_csv(tmp_path):
    from mediscan.evaluation.domains import DEFAULT_DOMAINS, DOMAINS, domain_csv, extra_rows

    assert "nih_test" in DOMAINS and "nih_test" not in DEFAULT_DOMAINS
    paths = _paths(tmp_path, nih_splits_root=str(tmp_path / "nihs"), nih_images_root=str(tmp_path / "img"))
    with pytest.raises(FileNotFoundError, match="prep-nih"):
        domain_csv(paths, "nih_test")
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, n).astype(float)
    df = pd.DataFrame({"nih_Infiltration": y, "nih_Mass": np.zeros(n), "nih_Nodule": y[::-1]})
    scores = rng.normal(size=(n, 14))
    scores[:, LABELS.index("Lung Opacity")] = y * 2 + rng.normal(size=n)  # корисний скор
    ex = extra_rows(df, scores, [f"p{i // 2}" for i in range(n)], n_boot=50)
    inf = ex["Infiltration (NIH) <- скор Lung Opacity"]
    assert inf["auroc"] > 0.8 and inf["ci"][0] < inf["auroc"] < inf["ci"][1]
    assert ex["Mass (NIH) <- скор Lung Lesion"]["auroc"] is None  # немає позитивів
