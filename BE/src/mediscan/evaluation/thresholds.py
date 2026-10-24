"""Пороги класів на val. Зливає два старі скрипти без зміни їхньої логіки:

- `youden` (за замовчуванням, = scripts_evaluation/find_thresholds.py, ним пораховано пороги чемпіона):
  max(TPR - FPR), clip [0.01, 0.99]; для No Finding — max F0.5 з підлогою 0.35 (clip [0.35, 0.95]).
- `f1_grid` (= tune_optimal_thresholds.py): сітка 0.15…0.85 крок 0.005, max F1; No Finding лише t >= 0.35.
- `fbeta`: як f1_grid, але F-beta з параметром beta.

Невизначені мітки (-1) виключаються. Клас з одним значенням міток -> 0.5.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from mediscan.constants import NO_FINDING

METHODS = ("youden", "f1_grid", "fbeta")
F1_GRID = np.linspace(0.15, 0.85, 141)


def _youden(name, y_true, y_prob) -> float:
    if name == NO_FINDING:
        precision, recall, thr = precision_recall_curve(y_true, y_prob)
        f = (1 + 0.5**2) * (precision * recall) / ((0.5**2 * precision) + recall + 1e-8)
        return float(np.clip(float(thr[int(np.argmax(f[:-1]))]), 0.35, 0.95))
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return float(np.clip(float(thr[int(np.argmax(tpr - fpr))]), 0.01, 0.99))


def _grid(name, y_true, y_prob, beta: float) -> float:
    best_score, best_t = -1.0, 0.50
    b2 = beta**2
    for t in F1_GRID:
        if name == NO_FINDING and t < 0.35:
            continue
        _tn, fp, fn, tp = confusion_matrix(y_true, (y_prob >= t).astype(int), labels=[0, 1]).ravel()
        sens = tp / (tp + fn + 1e-8)
        prec = tp / (tp + fp + 1e-8)
        score = (1 + b2) * prec * sens / (b2 * prec + sens + 1e-8)
        if score > best_score:
            best_score, best_t = score, t
    return float(best_t)


def compute_thresholds(labels, probs, label_names, method: str = "youden", beta: float = 1.0) -> dict[str, float]:
    if method not in METHODS:
        raise ValueError(f"невідомий метод порогів {method!r}; доступні: {METHODS}")
    out: dict[str, float] = {}
    for i, name in enumerate(label_names):
        mask = labels[:, i] != -1
        y_true, y_prob = labels[mask, i], probs[mask, i]
        if len(np.unique(y_true)) <= 1:
            out[name] = 0.50
            continue
        if method == "youden":
            t = _youden(name, y_true, y_prob)
        else:
            t = _grid(name, y_true, y_prob, beta=1.0 if method == "f1_grid" else beta)
        out[name] = round(t, 4)
    return out


def operating_points(labels, probs, label_names, thresholds: dict[str, float]) -> dict[str, dict[str, float]]:
    """Чутливість / специфічність / PPV / NPV / F1 на порогах (для thresholds.json і звітів)."""
    res = {}
    for i, name in enumerate(label_names):
        mask = labels[:, i] != -1
        y_true = labels[mask, i].astype(int)
        y_pred = (probs[mask, i] >= thresholds.get(name, 0.5)).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        ppv = tp / (tp + fp) if tp + fp else 0.0
        npv = tn / (tn + fn) if tn + fn else 0.0
        f1 = 2 * ppv * sens / (ppv + sens) if ppv + sens else 0.0
        res[name] = {
            k: round(float(v), 4)
            for k, v in {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv, "f1": f1}.items()
        }
    return res
