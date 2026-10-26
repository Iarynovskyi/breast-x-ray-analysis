"""Друга метрика `macro_14_consistent` (data/hierarchy.py): AUROC на val, де клітинки «сирий батько NaN +
позитивна дитина» маскуються (-1). Основна метрика (macro_14) не змінюється — лишається порівнянною з усіма ранами.

`mediscan rescore --run X` перераховує обидві метрики з predictions_val.npz без перетренування й БЕЗ запису в теку
рану: результат — <runs_root>/_rescore/<ран>.json (його читають leaderboard і звіт).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from mediscan.constants import LABELS, NON_PATHOLOGY
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
RESCORE_DIR = "_rescore"


def consistent_from_preds(preds: dict, raw=None) -> np.ndarray:
    """Мітки val з маскою «порожнього батька» для npz (потрібні subject_id і study_id)."""
    from mediscan.data.hierarchy import consistent_labels

    if "study_id" not in preds or "subject_id" not in preds:
        raise KeyError("predictions_*.npz без subject_id/study_id — перерахуй mediscan predict")
    return consistent_labels(preds["labels"], preds["subject_id"], preds["study_id"], raw)


def consistent_summary(labels, probs, labels_consistent) -> dict[str, Any]:
    from mediscan.evaluation.metrics import masked_macro_weighted_auroc

    names = list(LABELS)
    m14, _, pc = masked_macro_weighted_auroc(labels_consistent, probs, names)
    m12, _, _ = masked_macro_weighted_auroc(labels_consistent, probs, names, exclude=NON_PATHOLOGY)
    masked = (labels_consistent == -1) & (np.asarray(labels) != -1)
    return {
        "macro_14_consistent": m14,
        "macro_12_consistent": m12,
        "per_class_consistent": pc,
        "n_masked": {n: int(masked[:, i].sum()) for i, n in enumerate(names) if masked[:, i].any()},
    }


def try_consistent(labels, probs, subject_ids, study_ids, raw_csv=None) -> dict[str, Any] | None:
    """Те саме для пайплайна/звіту; None, якщо сирого chexpert.csv немає (напр. синтетичний проєкт у тестах)."""
    from mediscan.data.hierarchy import consistent_labels, load_raw_parents

    try:
        raw = load_raw_parents(raw_csv)
    except (FileNotFoundError, OSError) as e:
        log.warning("macro_14_consistent не пораховано: немає сирого chexpert.csv (%s)", e)
        return None
    return consistent_summary(labels, probs, consistent_labels(labels, subject_ids, study_ids, raw))


def rescore_run(run: str, n_boot: int = 1000, runs_root: Path | None = None) -> tuple[Path, dict]:
    from mediscan.evaluation.compare import load_run_predictions
    from mediscan.evaluation.metrics import bootstrap_auroc_ci, masked_macro_weighted_auroc
    from mediscan.paths import get_paths

    run_dir, pr = load_run_predictions(run)
    y, p = pr["labels"], pr["probs"]
    yc = consistent_from_preds(pr)
    names = list(LABELS)
    m14, w14, pc = masked_macro_weighted_auroc(y, p, names)
    m12, _, _ = masked_macro_weighted_auroc(y, p, names, exclude=NON_PATHOLOGY)
    res: dict[str, Any] = {
        "run": run_dir.name,
        "macro_14": m14,
        "macro_12": m12,
        "weighted_14": w14,
        "per_class": pc,
        **consistent_summary(y, p, yc),
        "n": len(y),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "macro_14_consistent: на val маскуються батьки (Lung Opacity, EnlCM) з сирим NaN при дитині = 1",
    }
    if n_boot:
        g = pr["subject_id"]
        a = bootstrap_auroc_ci(y, p, names, g, n_boot=n_boot, exclude_sets={"12": NON_PATHOLOGY})
        b = bootstrap_auroc_ci(yc, p, names, g, n_boot=n_boot, exclude_sets={"12": NON_PATHOLOGY})
        res.update(ci_macro_14=a["macro"], ci_macro_12=a["macro_12"], ci_macro_14_consistent=b["macro"], n_boot=n_boot)
    out_dir = Path(runs_root or get_paths().runs_root) / RESCORE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{run_dir.name}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return out, res


def load_rescore(run_name: str, runs_root: Path) -> dict | None:
    p = Path(runs_root) / RESCORE_DIR / f"{run_name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
