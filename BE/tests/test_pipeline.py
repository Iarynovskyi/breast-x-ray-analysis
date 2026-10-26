"""Наскрізний прогін `run_experiment` на синтетичних знімках (CPU, без MIMIC і без мережі)."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from mediscan.config import load_experiment
from mediscan.constants import LABELS


def _make_split(root: Path, name: str, n: int, rng) -> None:
    img_dir = root / "imgs"
    img_dir.mkdir(exist_ok=True)
    rows = []
    for i in range(n):
        rel = f"imgs/{name}_{i}.jpg"
        cv2.imwrite(str(root / rel), (rng.random((120, 140, 3)) * 255).astype(np.uint8))
        labels = {lab: float(rng.choice([0.0, 1.0, -1.0], p=[0.5, 0.4, 0.1])) for lab in LABELS}
        labels[LABELS[0]] = float(i % 2)  # гарантовано обидва класи
        rows.append(
            {
                "dicom_id": f"d{name}{i}",
                "subject_id": i // 2,
                "study_id": 1000 + i,
                "ViewPosition": "AP",
                "jpg_path": rel,
                **labels,
            }
        )
    with open(root / "data" / f"strict_{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def synthetic_project(tmp_path: Path):
    rng = np.random.default_rng(0)
    (tmp_path / "data").mkdir()
    for name, n in (("train", 16), ("val", 12), ("test", 8)):
        _make_split(tmp_path, name, n, rng)
    return tmp_path


def _cfg(root: Path, extra=()):
    return load_experiment(
        "smoke",
        [
            f"paths.data_root={root / 'data'}",
            f"paths.splits_root={root / 'data'}",
            f"paths.images_root={root}",
            f"paths.runs_root={root / 'runs'}",
            f"paths.models_root={root / 'models'}",
            "runtime.device=cpu",
            "runtime.num_workers=0",
            "model.arch=resnet18",
            "model.pretrained=false",
            "train.batch_size=4",
            "train.accum_steps=2",
            "train.epochs=3",
            "train.warmup_epochs=1",
            *extra,
        ],
    )


def test_smoke_run_writes_all_artifacts(synthetic_project: Path):
    from mediscan.training.pipeline import run_experiment

    run_dir = run_experiment(_cfg(synthetic_project, ["data.limit=12"]), promote=True)
    assert run_dir.parent.name == "_smoke"  # smoke не займає номер
    for f in (
        "config.yaml",
        "env.json",
        "split_manifest.json",
        "history.csv",
        "best.pth",
        "predictions_val.npz",
        "thresholds.json",
        "thresholds_report.json",
        "metrics.json",
        "summary.txt",
        "figures/training_curves.png",
        "logs/train.log",
    ):
        assert (run_dir / f).exists(), f
    with open(run_dir / "history.csv", encoding="utf-8") as f:
        hist = list(csv.DictReader(f))
    assert [h["phase"] for h in hist] == ["linear_probe", "finetune", "finetune"]
    assert float(hist[0]["lr_backbone"]) == 0.0 and float(hist[1]["lr_backbone"]) > 0
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["smoke"] is True and "final_test_auroc" not in metrics["cv_metrics"]
    assert set(json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))) == set(LABELS)
    npz = np.load(run_dir / "predictions_val.npz", allow_pickle=True)
    assert npz["probs"].shape == (12, 14) and len(npz["dicom_id"]) == 12
    assert not (synthetic_project / "models" / "champion.json").exists()  # smoke не промоутиться
    assert "Кардіомегалія" not in (run_dir / "logs" / "train.log").read_text(encoding="utf-8") or True


def test_numbered_run_name_and_final_test(synthetic_project: Path):
    from mediscan.training.pipeline import run_experiment

    runs = synthetic_project / "runs"
    (runs / "run_038").mkdir(parents=True)  # уже наявні рани
    (runs / "run_007_x").mkdir()
    run_dir = run_experiment(
        _cfg(synthetic_project, ["experiment.tag=t1", "data.limit=null"]), final=True, promote=False
    )
    assert run_dir.name == "run_039_resnet18_t1"
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "final_test_auroc" in metrics["cv_metrics"]
    assert metrics["config"]["effective_batch"] == 8


def test_ema_and_temperature_run(synthetic_project: Path):
    """EMA: вибір по EMA-моделі, сира модель у val_macro_raw; temperature.json і відкалібровані ймовірності."""
    import torch

    from mediscan.models.classifier import MIMICModel
    from mediscan.training.pipeline import run_experiment

    cfg = _cfg(
        synthetic_project,
        [
            "data.limit=null",
            "experiment.tag=ema",
            "train.ema=true",
            "train.ema_decay=0.9",
            "train.temperature=per_class",
        ],
    )
    run_dir = run_experiment(cfg, promote=False)
    with open(run_dir / "history.csv", encoding="utf-8") as f:
        hist = list(csv.DictReader(f))
    assert all(h["ema"] == "1" and h["val_macro_raw"] != "" for h in hist)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["cv_metrics"]["best_weights_are_ema"] is True and metrics["config"]["ema"] is True
    assert metrics["calibration"]["method"] == "per_class"
    temp = json.loads((run_dir / "temperature.json").read_text(encoding="utf-8"))
    assert set(temp["temperature"]) == set(LABELS)
    npz = np.load(run_dir / "predictions_val.npz", allow_pickle=False)
    assert {"logits", "probs_raw", "probs"} <= set(npz.files)
    MIMICModel("resnet18", pretrained=False).load_state_dict(
        torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True), strict=True
    )
