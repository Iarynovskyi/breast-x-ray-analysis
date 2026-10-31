"""CheXpert-v1.0-small: prep (ресайз + спліти chexpert_v1), кілька джерел у train, val завжди MIMIC, init_from.

Усе на фейковій міні-структурі в tmp (як справжня: файли розпаковано без теки CheXpert-v1.0-small, а Path у CSV
має префікс CheXpert-v1.0-small/, у train_cheXbert.csv — CheXpert-v1.0/).
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from mediscan.constants import LABELS
from tests.test_pipeline import _make_split


def _fake_chexpert(root: Path, n_patients=12, rng=None) -> Path:
    rng = rng or np.random.default_rng(0)
    fields = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", *LABELS]
    for part, n_pat, prefix, fname in (
        ("train", n_patients, "CheXpert-v1.0-small", "train.csv"),
        ("valid", 3, "CheXpert-v1.0-small", "valid.csv"),
        ("train", n_patients, "CheXpert-v1.0", "train_cheXbert.csv"),
    ):
        rows = []
        for p in range(1, n_pat + 1):
            for st in (1, 2):
                for view, fl in (("view1_frontal", "Frontal"), ("view2_lateral", "Lateral")):
                    rel = f"{part}/patient{p:05d}/study{st}/{view}.jpg"
                    if fname != "train_cheXbert.csv":
                        (root / rel).parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(root / rel), (rng.random((390, 320)) * 255).astype(np.uint8))
                    lab = {k: rng.choice(["", "1.0", "0.0", "-1.0"], p=[0.5, 0.25, 0.15, 0.1]) for k in LABELS}
                    lab[LABELS[0]] = str(float((p + st) % 2))
                    if p == 1 and st == 1:  # «порожній батько»: дитина = 1, Lung Opacity = NaN
                        lab.update({"Atelectasis": "1.0", "Lung Opacity": ""})
                    if p == 1 and st == 2:  # явний 0 у батька — політика не чіпає
                        lab.update({"Edema": "1.0", "Lung Opacity": "0.0"})
                    if fname == "train_cheXbert.csv":
                        lab["Fracture"] = "1.0"  # відрізняємо CheXbert від train.csv
                    ap = "AP" if fl == "Frontal" else ""
                    rows.append(
                        {"Path": f"{prefix}/{rel}", "Sex": "F", "Age": 60, "Frontal/Lateral": fl, "AP/PA": ap, **lab}
                    )
        with open(root / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return root


@pytest.fixture
def chex(tmp_path):
    from mediscan.config import PathsConfig
    from mediscan.paths import get_paths

    _fake_chexpert(tmp_path / "raw_chex")
    (tmp_path / "data").mkdir()
    rng = np.random.default_rng(1)
    for name, n in (("train", 16), ("val", 12), ("test", 8)):
        _make_split(tmp_path, name, n, rng)
    pc = PathsConfig(
        chexpert_root=str(tmp_path / "raw_chex"),
        chexpert_images_root=str(tmp_path / "chex256"),
        chexpert_splits_root=str(tmp_path / "chexpert_v1"),
        splits_root=str(tmp_path / "data"),
        images_root=str(tmp_path),
    )
    return tmp_path, get_paths(pc, root=tmp_path)


def test_normalize_key_and_reader(chex):
    from mediscan.data.chexpert import chexpert_dir, normalize_key, read_chexpert_csv

    tmp, paths = chex
    k = "train/patient00007/study3/view1_frontal.jpg"
    assert normalize_key(f"CheXpert-v1.0-small/{k}") == k == normalize_key(f"CheXpert-v1.0/{k}") == normalize_key(k)
    with pytest.raises(ValueError):
        normalize_key("foo/bar.jpg")
    d = chexpert_dir(paths)
    assert d == tmp / "raw_chex"  # файли розпаковано без теки CheXpert-v1.0-small
    a = read_chexpert_csv(d / "train.csv")
    assert len(a) == 24 and a["jpg_path"].str.contains("frontal").all()  # лише фронтальні
    assert a["subject_id"].iloc[0] == "chx_00001" and a["study_id"].iloc[0] == "chx_00001_s1"
    assert a["Lung Opacity"].isna().any()  # NaN зберігаються
    b = read_chexpert_csv(d / "train.csv", labels_csv=d / "train_cheXbert.csv")
    assert (b["Fracture"] == 1).all() and (b["jpg_path"] == a["jpg_path"]).all()


def test_prep_resizes_splits_and_skips_existing(chex):
    import mediscan.data.chexpert as C

    tmp, paths = chex
    m = C.prep_chexpert(paths, workers=2, val_frac=0.25)
    assert m["status"] == {"ok": 24 + 6}
    img = cv2.imread(str(tmp / "chex256" / "train/patient00001/study1/view1_frontal.jpg"), cv2.IMREAD_UNCHANGED)
    assert max(img.shape[:2]) == 256 and img.shape[:2] == (256, 210)  # 390x320 -> 256 по довшій, пропорції
    split = tmp / "chexpert_v1"
    tr, va = pd.read_csv(split / C.TRAIN_CSV), pd.read_csv(split / C.VAL_CSV)
    rad = pd.read_csv(split / C.RADIOLOGIST_CSV)
    assert len(tr) + len(va) == 24 and set(tr["subject_id"]).isdisjoint(va["subject_id"]) and len(rad) == 6
    assert set(tr.columns) >= {"dicom_id", "subject_id", "study_id", "ViewPosition", "jpg_path", *LABELS}
    assert tr[list(LABELS)].isna().any().any()  # сирі мітки
    man = json.loads((split / "manifest.json").read_text(encoding="utf-8"))
    assert man["labels"] == "chexpert" and man["files"][C.TRAIN_CSV]["md5"]
    again = C.prep_chexpert(paths, workers=2, val_frac=0.25, labels="chexbert")  # наявні знімки пропускаються
    assert again["status"] == {"skipped": 30} and (pd.read_csv(split / C.TRAIN_CSV)["Fracture"] == 1).all()


def test_sources_val_always_mimic_and_policies(chex):
    import mediscan.data.chexpert as C
    from mediscan.config import load_experiment
    from mediscan.data.sources import load_sources, sample_weights

    tmp, paths = chex
    C.prep_chexpert(paths, workers=2, val_frac=0.25)
    cfg = load_experiment("mixed_mimic_chexpert", ["data.parent_blank_policy=ignore", "data.uncertain_policy=ones"])
    # MIMIC-частина політики батька потребує сирого chexpert MIMIC — у тесті його немає, тож лише chexpert + zero
    cfg_c = load_experiment(
        "mixed_mimic_chexpert",
        ["data.sources=[chexpert]", "data.source_weights={}", "data.parent_blank_policy=ignore"],
    )
    tr = load_sources(cfg_c, paths, "train")
    assert (tr["source"] == "chexpert").all() and (tr["_images_root"] == str(tmp / "chex256")).all()
    row = tr[tr["dicom_id"] == "train/patient00001/study1/view1_frontal.jpg"]
    if len(row):  # потрапив у train-спліт
        assert row["Lung Opacity"].iloc[0] == -1  # NaN-батько при дитині = 1 -> маска
    row0 = tr[tr["dicom_id"] == "train/patient00001/study2/view1_frontal.jpg"]
    if len(row0):
        assert row0["Lung Opacity"].iloc[0] == 0  # явний 0 не чіпаємо
    assert not tr[list(LABELS)].isna().any().any()

    cfg_m = load_experiment("mixed_mimic_chexpert", [])
    both = load_sources(cfg_m, paths, "train")
    assert set(both["source"]) == {"mimic", "chexpert"}
    val = load_sources(cfg_m, paths, "val")
    assert (val["source"] == "mimic").all() and len(val) == 12  # val — завжди MIMIC
    w = sample_weights(both, cfg_m.data.source_weights)
    for s in ("mimic", "chexpert"):
        assert w[(both["source"] == s).to_numpy()].sum() == pytest.approx(0.5)
    assert cfg.data.sources == ["mimic", "chexpert"]


def test_config_validation_sources():
    from mediscan.config import ConfigError, config_from_dict

    for bad in (
        {"data": {"sources": []}},
        {"data": {"sources": ["mimic", "mimic"]}},
        {"data": {"sources": ["padchest"]}},
        {"data": {"val_source": "nih"}},
        {"data": {"sources": ["mimic", "chexpert"], "source_weights": {"mimic": 1.0}}},
        {"data": {"samples_per_epoch": -5}},
    ):
        with pytest.raises(ConfigError):
            config_from_dict(bad)


def test_pretrain_mixed_and_finetune_end_to_end(chex):
    import torch

    import mediscan.data.chexpert as C
    from mediscan.config import load_experiment
    from mediscan.training.pipeline import run_experiment

    tmp, paths = chex
    C.prep_chexpert(paths, workers=2, val_frac=0.25)
    common = [
        f"paths.runs_root={tmp / 'runs'}",
        f"paths.models_root={tmp / 'models'}",
        f"paths.splits_root={tmp / 'data'}",
        f"paths.images_root={tmp}",
        f"paths.chexpert_root={tmp / 'raw_chex'}",
        f"paths.chexpert_images_root={tmp / 'chex256'}",
        f"paths.chexpert_splits_root={tmp / 'chexpert_v1'}",
        "runtime.device=cpu",
        "runtime.num_workers=0",
        "model.arch=resnet18",
        "model.pretrained=false",
        "train.batch_size=4",
        "train.accum_steps=1",
        "train.epochs=2",
        "train.warmup_epochs=1",
        "train.ema=false",
    ]
    pre = run_experiment(
        load_experiment("chexpert_pretrain_convnext_small", [*common, "experiment.tag=t"]), promote=True
    )
    assert not (tmp / "models" / "champion.json").exists()  # val не MIMIC -> без промоушну
    man = json.loads((pre / "split_manifest.json").read_text(encoding="utf-8"))
    assert man["val_source"] == "chexpert" and man["sources"]["chexpert"]["train"]["md5"]
    pv = np.load(pre / "predictions_val.npz")
    assert str(pv["subject_id"][0]).startswith("chx_")  # рядкові id CheXpert зберігаються в npz

    mixed = run_experiment(
        load_experiment("mixed_mimic_chexpert", [*common, "experiment.tag=m", "data.samples_per_epoch=20"]),
        promote=False,
    )
    hm = json.loads((mixed / "metrics.json").read_text(encoding="utf-8"))
    assert hm["config"]["train_sources"] == ["mimic", "chexpert"] and hm["val_summary"]["n"] == 12  # val = MIMIC

    ft = load_experiment("mimic_finetune_from_chexpert", common)
    with pytest.raises(FileNotFoundError, match="init_from"):
        run_experiment(ft, promote=False)
    from mediscan.training.cv_trainer import build_model

    ft = load_experiment("mimic_finetune_from_chexpert", [*common, f"model.init_from={pre / 'best.pth'}"])
    m = build_model(ft, init=True)
    ref = torch.load(pre / "best.pth", weights_only=True)
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in ref.items())


def test_prep_excludes_small_images(chex):
    import mediscan.data.chexpert as C

    tmp, paths = chex
    C.prep_chexpert(paths, workers=2, val_frac=0.25)
    key = "train/patient00002/study1/view1_frontal.jpg"
    cv2.imwrite(str(tmp / "chex256" / key), np.zeros((79, 256), np.uint8))  # як 88x256 у справжньому CheXpert
    m = C.prep_chexpert(paths, workers=2, val_frac=0.25)  # наявні файли пропускаються, але розмір перевіряється
    assert m["excluded_small"] == {"min_side": 100, "count": 1, "list": "excluded_small.csv"}
    split = tmp / "chexpert_v1"
    ex = pd.read_csv(split / "excluded_small.csv")
    assert ex.to_dict("records") == [{"jpg_path": key, "size_hw": "79x256"}]
    rows = pd.concat([pd.read_csv(split / n) for n in (C.TRAIN_CSV, C.VAL_CSV)])
    assert key not in set(rows["jpg_path"]) and len(rows) == 23
    m = C.prep_chexpert(paths, workers=2, val_frac=0.25, min_side=50)  # поріг налаштовується
    assert m["excluded_small"]["count"] == 0
