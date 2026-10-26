"""Синтетичні «рани» для тестів compare / ensemble / report (без моделей і без даних MIMIC)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan.constants import LABELS
from mediscan.evaluation.calibration import sigmoid

VAL_MD5 = "f" * 32
SPLIT_MD5 = {"strict_train.csv": "a" * 32, "strict_val.csv": VAL_MD5, "strict_test.csv": "b" * 32}


def synthetic_val(n: int = 600, seed: int = 0, uncertain: float = 0.05):
    """Мітки 14 класів (з -1), «справжній» сигнал і ідентифікатори (3 знімки на пацієнта)."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(0, 1.5, (n, len(LABELS)))
    y = (rng.random((n, len(LABELS))) < sigmoid(signal - 1.0)).astype(np.float32)
    y[rng.random(y.shape) < uncertain] = -1
    df = pd.DataFrame(
        {
            "dicom_id": [f"d{i:05d}" for i in range(n)],
            "subject_id": np.arange(n) // 3,
            "study_id": np.arange(n),
            "ViewPosition": np.where(np.arange(n) % 4 == 0, "PA", "AP"),
            "jpg_path": [f"files/p10/x{i}.jpg" for i in range(n)],
        }
    )
    return signal, y, df


def make_run(
    runs_root: Path,
    name: str,
    logits: np.ndarray,
    labels: np.ndarray,
    df: pd.DataFrame,
    split_md5: dict | None = None,
    arch: str = "resnet18",
    weights: bool = True,
    val_auroc: float | None = None,
) -> Path:
    """Тека рану: predictions_val.npz (некалібровані probs + logits), metrics.json, thresholds.json, config.yaml."""
    from mediscan.evaluation.metrics import masked_macro_weighted_auroc
    from mediscan.evaluation.predict import save_predictions

    split_md5 = split_md5 or SPLIT_MD5
    run_dir = Path(runs_root) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    probs = sigmoid(logits).astype(np.float32)
    save_predictions(
        run_dir / "predictions_val.npz",
        probs,
        labels,
        df,
        logits=logits,
        meta={"run": name, "split": "val", "split_md5": split_md5["strict_val.csv"], "calibrated": False},
    )
    macro, _, _ = masked_macro_weighted_auroc(labels, probs, list(LABELS))
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "run_name": name,
                "model_name": arch,
                "split_md5": split_md5,
                "cv_metrics": {"val_auroc": [val_auroc if val_auroc is not None else macro], "train_loss": [0.2]},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "thresholds.json").write_text(json.dumps({k: 0.5 for k in LABELS}), encoding="utf-8")
    if weights:
        import torch

        from mediscan.models.classifier import MIMICModel

        torch.manual_seed(0)
        torch.save(MIMICModel(arch, pretrained=False).state_dict(), run_dir / "best.pth")
    return run_dir
