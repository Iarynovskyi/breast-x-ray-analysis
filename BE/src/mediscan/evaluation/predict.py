"""Інференс: модель + DataLoader -> (probs[N,14], labels[N,14]); predictions_<split>.npz для звітів.

npz містить probs, labels і ідентифікатори (dicom_id, subject_id, study_id, ViewPosition, jpg_path),
щоб фігури й Grad-CAM будувались без повторного інференсу. Це похідні дані MIMIC: не комітити.
Якщо ран відкалібровано (temperature.json: temperature або Platt): probs — ВІДКАЛІБРОВАНІ (як віддає API),
probs_raw — sigmoid(logits),
logits — сирі логіти (для повторного калібрування).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ID_COLUMNS = ("dicom_id", "subject_id", "study_id", "ViewPosition", "jpg_path")


@torch.no_grad()
def predict_loader(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    from mediscan.data.preprocess import to_device

    model.eval()
    probs, labels = [], []
    for images, y in loader:  # images: тензор або список тензорів (ансамбль з різним препроцесингом)
        probs.append(torch.sigmoid(model(to_device(images, device))).float().cpu().numpy())
        labels.append(y.numpy())
    return np.vstack(probs), np.vstack(labels)


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Як predict_loader, але сирі логіти (для калібрування й ансамблів)."""
    from mediscan.data.preprocess import to_device

    model.eval()
    logits, labels = [], []
    for images, y in loader:
        logits.append(model(to_device(images, device)).float().cpu().numpy())
        labels.append(y.numpy())
    return np.vstack(logits), np.vstack(labels)


def save_predictions(
    path: str | Path,
    probs: np.ndarray,
    labels: np.ndarray,
    df=None,
    meta=None,
    logits: np.ndarray | None = None,
    probs_raw: np.ndarray | None = None,
) -> Path:
    path = Path(path)
    extra = {}
    if logits is not None:
        extra["logits"] = logits.astype(np.float32)
    if probs_raw is not None:
        extra["probs_raw"] = probs_raw.astype(np.float32)
    if df is not None:
        for col in ID_COLUMNS:
            if col in df.columns:
                # явні numpy-типи: pandas 3 віддає рядки як object, а npz тоді вимагає pickle
                from pandas.api.types import is_numeric_dtype

                numeric = col in ("subject_id", "study_id") and is_numeric_dtype(df[col])
                # CheXpert: subject_id = "chx_00001" (рядок), MIMIC — int
                extra[col] = (
                    df[col].to_numpy(dtype=np.int64)
                    if numeric
                    else np.asarray(df[col].astype(str).tolist(), dtype=np.str_)
                )
    if meta is not None:
        extra["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez_compressed(path, probs=probs.astype(np.float32), labels=labels.astype(np.float32), **extra)
    return path


def load_predictions(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    if "meta" in out:
        out["meta"] = json.loads(str(out["meta"]))
    return out


def run_arch(run_dir: Path) -> str:
    """Архітектура рану: config.yaml (нові рани) або metrics.json (старі)."""
    cfg = run_dir / "config.yaml"
    if cfg.exists():
        import yaml

        return yaml.safe_load(cfg.read_text(encoding="utf-8"))["model"]["arch"]
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["model_name"]


def predict_run(run: str, split: str = "val", final: bool = False, num_workers: int = 2, batch_size: int = 32) -> Path:
    """Ваги рану (best.pth) на спліті -> <run_dir>/predictions_<split>.npz. Test лише з final=True."""
    from torch.utils.data import DataLoader

    from mediscan.data.dataset import MIMICDataset
    from mediscan.data.labels import load_labels
    from mediscan.models.registry import build_model, find_run_dir
    from mediscan.paths import get_paths
    from mediscan.utils.device import get_device
    from mediscan.utils.hashing import file_md5

    if split not in ("val", "test"):
        raise ValueError(f"split має бути val або test, отримано {split!r}")
    if split == "test" and not final:
        raise PermissionError("Передбачення на test лише з --final (правило 7)")
    paths = get_paths()
    run_dir = Path(find_run_dir(run))
    weights = run_dir / "best.pth"
    if not weights.exists():
        raise FileNotFoundError(f"{weights} немає (для старих ранів: mediscan promote --from-weights ...)")
    arch = run_arch(run_dir)
    device = get_device()
    model = build_model(arch, str(weights), device)
    df = load_labels(str(paths.split(f"strict_{split}.csv")))
    from mediscan.data.preprocess import eval_transform, spec_from_run

    spec = spec_from_run(run_dir)  # img_size / CLAHE рану (run_047: 384 px)
    ds = MIMICDataset(df, str(paths.images_root), eval_transform(spec))
    from mediscan.evaluation.calibration import apply_calibration, apply_temperature, load_run_calibration

    logits, labels = predict_logits(model, DataLoader(ds, batch_size=batch_size, num_workers=num_workers), device)
    calibration = load_run_calibration(run_dir)
    probs = apply_calibration(logits, calibration)
    out = run_dir / f"predictions_{split}.npz"
    save_predictions(
        out,
        probs,
        labels,
        df,
        logits=logits,
        probs_raw=apply_temperature(logits, None) if calibration is not None else None,
        meta={
            "calibrated": calibration is not None,
            "calibration_method": calibration["method"] if calibration else None,
            "run": run_dir.name,
            "arch": arch,
            "split": split,
            "weights_md5": file_md5(weights),
            "split_md5": file_md5(paths.split(f"strict_{split}.csv")),
            "eval_transform": f"get_transforms(is_train=False, img_size={spec.img_size}): CLAHE fixed "
            f"({spec.clahe_clip_eval}, {spec.clahe_clip_eval}) [P1-0]",
            "preprocess": spec.to_dict(),
        },
    )
    return out
