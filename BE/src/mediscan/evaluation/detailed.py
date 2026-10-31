"""Детальні метрики по 14 класах (колишній scripts_evaluation/evaluate_detailed_metrics.py, логіка та сама).

AUROC [95% CI по пацієнтах] / AUPRC / TP / FP / FN / TN / чутливість / специфічність за порогами,
macro і weighted AUROC з маскою -1, macro core-12. Test — лише з final=True (правило 7).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from torch.utils.data import DataLoader

from mediscan.constants import LABELS, NON_PATHOLOGY, UKR_LABELS
from mediscan.data.labels import load_labels
from mediscan.evaluation.metrics import bootstrap_auroc_ci, masked_macro_weighted_auroc
from mediscan.models.classifier import MIMICModel
from mediscan.paths import get_paths
from mediscan.utils.device import get_device
from mediscan.utils.logging import get_logger

log = get_logger(__name__)


def _fmt_ci(ci) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci and ci[0] is not None else "н/д"


def evaluate_detailed(
    split: str = "val",
    model_name: str | None = None,
    weights_path: str | None = None,
    thresholds_path: str | None = None,
    n_boot: int = 1000,
    limit: int | None = None,
    out_path: str | None = None,
    final: bool = False,
    num_workers: int = 2,
) -> dict[str, Any]:
    if split == "test" and not final:
        raise PermissionError("Оцінка на test дозволена лише з --final (правило 7): рішення приймаються на val")
    from mediscan.models.registry import champion_thresholds, load_champion

    paths = get_paths()
    device = get_device()
    champ = None
    weights_path_is_champion = weights_path is None  # ваги чемпіона -> застосовуємо його температуру
    if model_name is None or weights_path is None:
        champ = load_champion()
        model_name = model_name or champ["arch"]
        if champ.get("kind") != "ensemble":
            weights_path = weights_path or str(paths.root / champ["weights"])

    if thresholds_path:
        thresholds = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
        thr_src = thresholds_path
    elif champ is not None and champion_thresholds(champ):
        thresholds, thr_src = champion_thresholds(champ), f"champion.json ({champ['run']})"
    else:
        log.warning("Порогів немає ні в champion.json, ні в --thresholds — беру 0.5 для всіх класів")
        thresholds, thr_src = {}, "default 0.5"

    log.info("Детальний аудит: %s | спліт %s | пороги: %s", model_name, split, thr_src)
    df = load_labels(str(paths.split(f"strict_{split}.csv")))
    if limit:
        df = df.head(limit).copy()
    from mediscan.data.preprocess import MultiSpecDataset, PreprocSpec, to_device
    from mediscan.models.registry import champion_specs

    if weights_path is None:  # чемпіон-ансамбль: середнє логітів членів
        from mediscan.models.registry import load_champion_model

        model, _ = load_champion_model(device)
    else:
        model = MIMICModel(model_name=model_name, num_classes=len(LABELS), pretrained=False)
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
        model.to(device).eval()
    # препроцесинг: ваги чемпіона -> специфікації з champion.json (по члену для ансамблю); інші ваги — дефолт 256
    specs = (
        champion_specs(champ)
        if champ is not None and weights_path_is_champion
        else [PreprocSpec(is_xrv=model_name == "xrv_densenet121")]
    )
    loader = DataLoader(
        MultiSpecDataset(df, str(paths.images_root), specs),
        batch_size=32,
        shuffle=False,
        num_workers=num_workers,
    )

    ys, ps = [], []
    with torch.no_grad():
        for images, labels in loader:
            ps.append(model(to_device(images, device)).float().cpu().numpy())  # логіти; калібрування нижче
            ys.append(labels.numpy())
    from mediscan.evaluation.calibration import apply_calibration
    from mediscan.models.registry import champion_calibration

    # Пороги чемпіона — на відкаліброваній шкалі, тож і ймовірності калібруємо тією ж T (AUROC не змінюється)
    calibration = champion_calibration(champ) if champ is not None and weights_path_is_champion else None
    y_all, p_all = np.vstack(ys), apply_calibration(np.vstack(ps), calibration)

    names = list(LABELS)
    macro, weighted, per_class = masked_macro_weighted_auroc(y_all, p_all, names)
    macro12, weighted12, _ = masked_macro_weighted_auroc(y_all, p_all, names, exclude=NON_PATHOLOGY)
    ci = None
    if n_boot and n_boot > 0:
        log.info("Bootstrap CI: %d ресемплів по пацієнтах", n_boot)
        ci = bootstrap_auroc_ci(
            y_all, p_all, names, groups=df["subject_id"].values, n_boot=n_boot, exclude_sets={"12": NON_PATHOLOGY}
        )

    rows = []
    for i, disease in enumerate(names):
        mask = y_all[:, i] != -1
        y_true, y_prob = y_all[mask, i].astype(int), p_all[mask, i]
        thresh = float(thresholds.get(disease, 0.5))
        n_pos = int(y_true.sum())
        n_neg = len(y_true) - n_pos
        tn, fp, fn, tp = confusion_matrix(y_true, (y_prob >= thresh).astype(int), labels=[0, 1]).ravel()
        auprc = float(average_precision_score(y_true, y_prob)) if 0 < n_pos < len(y_true) else None
        cls_ci = ci["per_class"][disease] if ci else None
        rows.append(
            {
                "disease_en": disease,
                "disease_uk": UKR_LABELS[disease],
                "auroc": None if per_class[disease] is None else round(per_class[disease], 4),
                "auroc_ci95": None if not cls_ci or cls_ci[0] is None else [round(cls_ci[0], 4), round(cls_ci[1], 4)],
                "auprc": None if auprc is None else round(auprc, 4),
                "baseline_auprc": round(n_pos / max(len(y_true), 1), 4),
                "threshold": round(thresh, 4),
                "n_certain": len(y_true),
                "n_uncertain_masked": int((~mask).sum()),
                "positives": n_pos,
                "true_positives": int(tp),
                "false_negatives": int(fn),
                "false_positives": int(fp),
                "true_negatives": int(tn),
                "sensitivity": round(tp / n_pos * 100 if n_pos else 0.0, 2),
                "specificity": round(tn / n_neg * 100 if n_neg else 0.0, 2),
            }
        )
        log.info(
            "%-24s AUROC %s %-18s AUPRC %s поріг %5.1f%% | TP %4d FN %4d FP %4d",
            UKR_LABELS[disease],
            f"{per_class[disease]:.4f}" if per_class[disease] else " н/д ",
            _fmt_ci(cls_ci),
            f"{auprc:.4f}" if auprc else " н/д ",
            thresh * 100,
            tp,
            fn,
            fp,
        )

    summary = {
        "macro_auroc_14": round(macro, 4),
        "weighted_auroc_14": round(weighted, 4),
        "macro_auroc_12": round(macro12, 4),
        "weighted_auroc_12": round(weighted12, 4),
    }
    if ci:
        summary.update(
            {
                "macro_auroc_14_ci95": [round(x, 4) for x in ci["macro"]],
                "weighted_auroc_14_ci95": [round(x, 4) for x in ci["weighted"]],
                "macro_auroc_12_ci95": [round(x, 4) for x in ci["macro_12"]],
                "bootstrap": {"n_boot": ci["n_boot"], "n_patients": ci["n_patients"], "unit": "subject_id"},
            }
        )
    log.info(
        "Macro AUROC (14) %.4f %s | weighted %.4f | core-12 %.4f %s",
        macro,
        _fmt_ci(ci["macro"]) if ci else "",
        weighted,
        macro12,
        _fmt_ci(ci["macro_12"]) if ci else "",
    )

    result = {
        "model": model_name,
        "weights": os.path.relpath(weights_path, paths.root).replace("\\", "/"),
        "run": champ["run"] if champ else None,
        "split": split,
        "n_images": len(df),
        "thresholds_source": thr_src,
        "calibration_applied": None if calibration is None else calibration["method"],
        "summary": summary,
        "per_class": rows,
    }
    if out_path is None:
        suffix = f"_limit{limit}" if limit else ""
        # чемпіон -> у теку його рану; довільні ваги -> runs/_eval/
        out_dir = paths.root / champ["run_dir"] if champ else paths.runs_root / "_eval"
        out_path = str(out_dir / f"detailed_metrics_{split}{suffix}.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=4), encoding="utf-8")
    log.info("Збережено: %s", out_path)
    result["_out_path"] = out_path
    return result
