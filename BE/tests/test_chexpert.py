"""CheXpert-v1.0-small: адаптер на фейковій міні-структурі в tmp, наскрізний претрейн (CPU) і init_from для MIMIC."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from mediscan.constants import LABELS


def _fake_chexpert(root: Path, n_patients=12, rng=None) -> Path:
    rng = rng or np.random.default_rng(0)
    d = root / "CheXpert-v1.0-small"
    fields = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", *LABELS]
    for part, n_pat in (("train", n_patients), ("valid", 3)):
        rows = []
        for p in range(1, n_pat + 1):
            for st in (1, 2):
                for view, fl in (("view1_frontal", "Frontal"), ("view2_lateral", "Lateral")):
                    rel = f"{part}/patient{p:05d}/study{st}/{view}.jpg"
                    (d / rel).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / rel), (rng.random((150, 130)) * 255).astype(np.uint8))
                    lab = {k: rng.choice(["", "1.0", "0.0", "-1.0"], p=[0.5, 0.25, 0.15, 0.1]) for k in LABELS}
                    lab[LABELS[0]] = str(float((p + st) % 2))
                    rows.append(
                        {
                            "Path": f"CheXpert-v1.0-small/{rel}",
                            "Sex": "F",
                            "Age": 60,
                            "Frontal/Lateral": fl,
                            "AP/PA": "AP" if fl == "Frontal" else "",
                            **lab,
                        }
                    )
        with open(d / f"{part}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return root


def test_adapter_frontal_only_and_patient_split(tmp_path):
    from mediscan.config import PathsConfig
    from mediscan.data.chexpert import chexpert_dir, load_chexpert_split, read_chexpert_csv
    from mediscan.paths import get_paths

    _fake_chexpert(tmp_path / "chex")
    paths = get_paths(PathsConfig(chexpert_root=str(tmp_path / "chex")), root=tmp_path)
    assert chexpert_dir(paths).name == "CheXpert-v1.0-small"
    df = read_chexpert_csv(chexpert_dir(paths) / "train.csv")
    assert len(df) == 24 and df["jpg_path"].str.startswith("train/patient").all()  # лише фронтальні, без префікса
    assert df["jpg_path"].str.contains("frontal").all() and (df["ViewPosition"] == "AP").all()
    assert df[list(LABELS)].isna().any().any()  # NaN зберігаються до load_labels
    assert df["study_id"].nunique() == 24 and df["subject_id"].nunique() == 12
    tr = load_chexpert_split(paths, "train", 0.25, 42)
    va = load_chexpert_split(paths, "val", 0.25, 42)
    assert set(tr["subject_id"]).isdisjoint(va["subject_id"]) and len(tr) + len(va) == 24
    te = load_chexpert_split(paths, "test")
    assert len(te) == 6 and te["jpg_path"].str.startswith("valid/").all()
    assert (chexpert_dir(paths) / tr["jpg_path"].iloc[0]).exists()


def test_missing_chexpert_has_helpful_error(tmp_path):
    from mediscan.config import PathsConfig
    from mediscan.data.chexpert import load_chexpert_split
    from mediscan.paths import get_paths

    paths = get_paths(PathsConfig(chexpert_root=str(tmp_path / "nothing")), root=tmp_path)
    with pytest.raises(FileNotFoundError, match="Як підключити CheXpert"):
        load_chexpert_split(paths, "train")


def test_pretrain_on_chexpert_then_init_mimic(tmp_path):
    import torch

    from mediscan.config import ConfigError, load_experiment
    from mediscan.training.pipeline import run_experiment

    _fake_chexpert(tmp_path / "chex")
    common = [
        f"paths.runs_root={tmp_path / 'runs'}",
        f"paths.models_root={tmp_path / 'models'}",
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
    cfg = load_experiment(
        "chexpert_pretrain_convnext_small",
        [*common, f"paths.chexpert_root={tmp_path / 'chex'}", "data.chexpert_val_frac=0.25", "experiment.tag=t"],
    )
    assert cfg.data.dataset == "chexpert" and cfg.train.temperature == "platt"
    run_dir = run_experiment(cfg, promote=True)
    assert (run_dir / "best.pth").exists() and not (tmp_path / "models" / "champion.json").exists()  # без промоушну
    man = __import__("json").loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert man["dataset"] == "chexpert" and man["files"]["test"]["rows"] == 6 and man["md5"]["train.csv"]

    # донавчання: init_from обов'язковий і перевіряється ДО створення теки рану
    ft = load_experiment("mimic_finetune_from_chexpert", common)
    n_before = len(list((tmp_path / "runs").iterdir()))
    with pytest.raises(FileNotFoundError, match="init_from"):
        run_experiment(ft, promote=False)
    assert len(list((tmp_path / "runs").iterdir())) == n_before
    ft = load_experiment("mimic_finetune_from_chexpert", [*common, f"model.init_from={run_dir / 'best.pth'}"])
    from mediscan.training.cv_trainer import build_model

    m = build_model(ft, init=True)
    ref = torch.load(run_dir / "best.pth", weights_only=True)
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in ref.items())
    with pytest.raises(ConfigError):
        load_experiment("chexpert_pretrain_convnext_small", ["data.parent_blank_policy=ignore"])
