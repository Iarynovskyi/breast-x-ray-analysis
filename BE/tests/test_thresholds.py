"""Пороги: паритет зі старими скриптами (find_thresholds = youden, tune_optimal_thresholds = f1_grid)."""

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from mediscan.constants import LABELS
from mediscan.evaluation.thresholds import compute_thresholds, operating_points


def _legacy_youden(all_labels, all_preds, names):
    """Дослівна копія циклу з scripts_evaluation/find_thresholds.py (до фази 3)."""
    out = {}
    for i, disease in enumerate(names):
        mask = all_labels[:, i] != -1
        y_true, y_probs = all_labels[mask, i], all_preds[mask, i]
        if len(np.unique(y_true)) <= 1:
            out[disease] = 0.50
            continue
        if disease == "No Finding":
            precision, recall, thr = precision_recall_curve(y_true, y_probs)
            f = (1 + 0.5**2) * (precision * recall) / ((0.5**2 * precision) + recall + 1e-8)
            best = float(np.clip(float(thr[np.argmax(f[:-1])]), 0.35, 0.95))
        else:
            fpr, tpr, thr = roc_curve(y_true, y_probs)
            best = float(np.clip(float(thr[np.argmax(tpr - fpr)]), 0.01, 0.99))
        out[disease] = round(best, 4)
    return out


def _legacy_f1_grid(y, p, names):
    """Дослівна логіка tune_optimal_thresholds.py."""
    out = {}
    for i, disease in enumerate(names):
        mask = y[:, i] != -1
        yt, yp = y[mask, i], p[mask, i]
        best_score, best_t = -1.0, 0.50
        for t in np.linspace(0.15, 0.85, 141):
            _tn, fp, fn, tp = confusion_matrix(yt, (yp >= t).astype(int), labels=[0, 1]).ravel()
            sens, prec = tp / (tp + fn + 1e-8), tp / (tp + fp + 1e-8)
            if disease == "No Finding" and t < 0.35:
                continue
            score = (2 * prec * sens) / (prec + sens + 1e-8)
            if score > best_score:
                best_score, best_t = score, t
        out[disease] = round(float(best_t), 4)
    return out


def _synthetic(seed, n=500):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 14)) < rng.uniform(0.05, 0.5, 14)).astype(float)
    y[rng.random((n, 14)) < 0.08] = -1
    p = np.clip(0.3 * (y == 1) + rng.random((n, 14)) * rng.uniform(0.5, 1.2), 0, 1)
    return y, p


@pytest.mark.parametrize("seed", range(5))
def test_youden_matches_legacy(seed):
    y, p = _synthetic(seed)
    assert compute_thresholds(y, p, list(LABELS), "youden") == _legacy_youden(y, p, list(LABELS))


@pytest.mark.parametrize("seed", range(2))
def test_f1_grid_matches_legacy(seed):
    y, p = _synthetic(seed, n=300)
    # у легасі клас з одним значенням не оброблявся окремо; на цих даних обидва класи є завжди
    assert compute_thresholds(y, p, list(LABELS), "f1_grid") == _legacy_f1_grid(y, p, list(LABELS))


def test_single_class_gets_half_and_no_finding_floor():
    y, p = _synthetic(0)
    y[:, 3] = 0
    thr = compute_thresholds(y, p, list(LABELS))
    assert thr[LABELS[3]] == 0.5
    assert thr["No Finding"] >= 0.35


def test_unknown_method():
    y, p = _synthetic(0, n=50)
    with pytest.raises(ValueError):
        compute_thresholds(y, p, list(LABELS), "magic")


def test_operating_points_ranges():
    y, p = _synthetic(1)
    thr = compute_thresholds(y, p, list(LABELS))
    ops = operating_points(y, p, list(LABELS), thr)
    assert set(ops) == set(LABELS)
    assert all(0.0 <= v <= 1.0 for d in ops.values() for v in d.values())
