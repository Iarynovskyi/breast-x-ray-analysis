"""Пороги класів на val. Зливає два старі скрипти без зміни їхньої логіки:

- `youden` (за замовчуванням, = scripts_evaluation/find_thresholds.py, ним пораховано пороги чемпіона):
  max(TPR - FPR), clip [0.01, 0.99]; для No Finding — max F0.5 з підлогою 0.35 (clip [0.35, 0.95]).
- `f1_grid` (= tune_optimal_thresholds.py): сітка 0.15…0.85 крок 0.005, max F1; No Finding лише t >= 0.35.
- `fbeta`: як f1_grid, але F-beta з параметром beta.
- `f1` (29.10): точний максимум F1 по всіх порогах кривої precision-recall (без сітки й без підлоги для
  No Finding), clip [0.01, 0.99]. Дефолтний набір для застосунку (api.threshold_method).
- `spec90` (29.10): найнижчий поріг, за якого специфічність на val >= 0.90 (тобто <= 10% негативів класу
  дають тривогу). Найбільша чутливість серед порогів із FPR <= 0.10.

Невизначені мітки (-1) виключаються. Клас з одним значенням міток -> 0.5.

`decision_matrix` повторює правило API (No Finding лише без патологій, Support Devices не враховується),
`threshold_summary` рахує «як у застосунку»: позитивів / хибних тривог на знімок, macro sens/spec/F1.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from mediscan.constants import DEVICES, NO_FINDING

METHODS = ("youden", "f1", "spec90", "f1_grid", "fbeta")
APP_METHODS = ("youden", "f1", "spec90")  # набори, які пишуться в champion.json -> thresholds_sets
F1_GRID = np.linspace(0.15, 0.85, 141)
SPEC_TARGET = 0.90
LEVELS = ("unlikely", "possible", "likely")


def _youden(name, y_true, y_prob) -> float:
    if name == NO_FINDING:
        precision, recall, thr = precision_recall_curve(y_true, y_prob)
        f = (1 + 0.5**2) * (precision * recall) / ((0.5**2 * precision) + recall + 1e-8)
        return float(np.clip(float(thr[int(np.argmax(f[:-1]))]), 0.35, 0.95))
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return float(np.clip(float(thr[int(np.argmax(tpr - fpr))]), 0.01, 0.99))


def _midpoint_below(y_prob, t: float) -> float:
    """Поріг посередині між значенням t і найближчим нижчим значенням ймовірності: ті самі рішення на val,
    але округлення в json (6 знаків) не перескакує через граничний знімок."""
    lower = y_prob[y_prob < t]
    return float((t + lower.max()) / 2) if len(lower) else float(t)


def _f1_exact(y_true, y_prob) -> float:
    precision, recall, thr = precision_recall_curve(y_true, y_prob)
    f = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    t = _midpoint_below(y_prob, float(thr[int(np.argmax(f))]))
    return float(np.clip(t, 0.01, 0.99))


def _spec_at(y_true, y_prob, target: float = SPEC_TARGET) -> float:
    """Найнижчий поріг t (рішення p >= t) зі специфічністю >= target."""
    fpr, _tpr, thr = roc_curve(y_true, y_prob, drop_intermediate=False)
    idx = int(np.flatnonzero(fpr <= 1.0 - target + 1e-12)[-1])  # fpr[0] = 0 завжди
    if not np.isfinite(thr[idx]):  # навіть найвищий поріг дає забагато тривог (не буває при target < 1)
        return 0.99
    return float(np.clip(_midpoint_below(y_prob, float(thr[idx])), 0.01, 0.99))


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
        elif method == "f1":
            t = _f1_exact(y_true, y_prob)
        elif method == "spec90":
            t = _spec_at(y_true, y_prob, SPEC_TARGET)
        else:
            t = _grid(name, y_true, y_prob, beta=1.0 if method == "f1_grid" else beta)
        out[name] = round(t, 4 if method in ("youden", "f1_grid", "fbeta") else 6)  # старі — як були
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


def _path_cols(label_names) -> list[int]:
    return [i for i, n in enumerate(label_names) if n != NO_FINDING and n not in DEVICES]


def decision_matrix(probs: np.ndarray, thresholds: dict[str, float], label_names) -> np.ndarray:
    """Бінарні рішення [N, C] за правилом API: No Finding лише якщо немає патології (без Support Devices)."""
    thr = np.array([float(thresholds.get(n, 0.5)) for n in label_names], dtype=np.float64)
    pred = np.asarray(probs) >= thr[None, :]
    if NO_FINDING in label_names:
        nf = list(label_names).index(NO_FINDING)
        pred[:, nf] &= ~pred[:, _path_cols(label_names)].any(axis=1)
    return pred


def level_matrix(probs: np.ndarray, sets: dict[str, dict[str, float]], label_names, pred=None) -> np.ndarray:
    """Рівні 0/1/2 (unlikely/possible/likely) з двох наборів порогів: f1 і spec90.

    likely — перевищено обидва пороги (і F1-оптимум, і поріг зі специфічністю >= 90%); possible — лише нижчий
    з двох; unlikely — жоден. Для No Finding, якщо є патологія (pred — рішення decision_matrix), рівень не вище
    possible (як і is_detected = false).
    """
    a = np.array([float(sets["f1"].get(n, 0.5)) for n in label_names])
    b = np.array([float(sets["spec90"].get(n, 0.5)) for n in label_names])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    p = np.asarray(probs)
    lev = (p >= lo[None, :]).astype(np.int8) + (p >= hi[None, :]).astype(np.int8)
    if NO_FINDING in label_names and pred is not None:
        nf = list(label_names).index(NO_FINDING)
        blocked = pred[:, _path_cols(label_names)].any(axis=1)
        lev[blocked, nf] = np.minimum(lev[blocked, nf], 1)
    return lev


def threshold_summary(labels: np.ndarray, probs: np.ndarray, thresholds: dict[str, float], label_names) -> dict:
    """Зведення «як у застосунку» на спліті: що побачить користувач при цих порогах.

    pos_per_image — скільки класів позначено на знімок (усі 14, правило No Finding як в API);
    fp_per_image — хибні тривоги на знімок (лише клітинки з міткою 0; -1 не рахуються);
    true_pos_per_image — скільки справжніх позитивних міток на знімок (довідково);
    macro_* — середнє по класах (маска -1), на тих самих рішеннях.
    """
    pred = decision_matrix(probs, thresholds, label_names)
    pos, neg = labels == 1, labels == 0
    per = {}
    for i, n in enumerate(label_names):
        tp = int((pred[:, i] & pos[:, i]).sum())
        fp = int((pred[:, i] & neg[:, i]).sum())
        fn = int((~pred[:, i] & pos[:, i]).sum())
        tn = int((~pred[:, i] & neg[:, i]).sum())
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        ppv = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * ppv * sens / (ppv + sens) if ppv + sens else 0.0
        per[n] = {"sensitivity": sens, "specificity": spec, "ppv": ppv, "f1": f1}
    macro = {k: float(np.mean([v[k] for v in per.values()])) for k in ("sensitivity", "specificity", "ppv", "f1")}
    return {
        "n_images": len(labels),
        "pos_per_image": round(float(pred.sum(axis=1).mean()), 3),
        "fp_per_image": round(float((pred & neg).sum(axis=1).mean()), 3),
        "tp_per_image": round(float((pred & pos).sum(axis=1).mean()), 3),
        "true_pos_per_image": round(float(pos.sum(axis=1).mean()), 3),
        "images_without_alarm": round(float((pred.sum(axis=1) == 0).mean()), 4),
        **{f"macro_{k}": round(v, 4) for k, v in macro.items()},
        "per_class": {n: {k: round(float(v), 4) for k, v in d.items()} for n, d in per.items()},
    }


def level_summary(labels: np.ndarray, probs: np.ndarray, sets: dict, active: str, label_names) -> dict:
    """Скільки класів на знімок має кожен рівень і яка частка справжніх позитивів серед них (PPV рівня)."""
    pred = decision_matrix(probs, sets[active], label_names)
    lev = level_matrix(probs, sets, label_names, pred=pred)
    out = {}
    for code, name in enumerate(LEVELS):
        m = lev == code
        known = m & (labels != -1)
        out[name] = {
            "per_image": round(float(m.sum(axis=1).mean()), 3),
            "share_true_positive": round(float((known & (labels == 1)).sum() / max(int(known.sum()), 1)), 4),
        }
    return out


def format_summary_table(rows: dict[str, dict]) -> str:
    """Таблиця методів (консоль і docs): метод -> threshold_summary."""
    head = (
        f"{'метод':<8} {'позит./знімок':>13} {'хибн./знімок':>12} {'без тривог':>10} "
        f"{'sens':>6} {'spec':>6} {'PPV':>6} {'F1':>6}"
    )
    lines = [head, "-" * len(head)]
    for m, r in rows.items():
        lines.append(
            f"{m:<8} {r['pos_per_image']:>13.2f} {r['fp_per_image']:>12.2f} {r['images_without_alarm']:>10.1%} "
            f"{r['macro_sensitivity']:>6.3f} {r['macro_specificity']:>6.3f} {r['macro_ppv']:>6.3f} "
            f"{r['macro_f1']:>6.3f}"
        )
    return chr(10).join(lines)
