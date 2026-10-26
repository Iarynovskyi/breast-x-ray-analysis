"""Метрики з маскою невизначених міток (-1): per-class / macro / weighted AUROC, bootstrap CI.

Перенесено з main.py без зміни логіки.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


def masked_auroc_per_class(all_labels, all_preds, label_names):
    """
    Рахує AUROC по кожному класу, ВИКЛЮЧАЮЧИ рядки з -1 (а не занулюючи їх).
    Повертає dict {назва: auroc або None}.
    """
    results = {}
    for i, name in enumerate(label_names):
        y_true = all_labels[:, i]
        y_prob = all_preds[:, i]
        mask = y_true != -1
        yt, yp = y_true[mask], y_prob[mask]
        if len(np.unique(yt)) < 2:
            results[name] = None
        else:
            results[name] = float(roc_auc_score(yt, yp))
    return results


def masked_macro_weighted_auroc(all_labels, all_preds, label_names, exclude=()):
    """
    Macro = просте середнє masked per-class AUROC; weighted = зважене кількістю позитивів (=1)
    серед впевнених міток. -1 виключаються (sklearn average='macro' на них падає).
    exclude: класи, які не враховуються (напр. ('No Finding', 'Support Devices')).
    """
    per_class = masked_auroc_per_class(all_labels, all_preds, label_names)
    aucs, weights = [], []
    for i, name in enumerate(label_names):
        if name in exclude or per_class[name] is None:
            continue
        aucs.append(per_class[name])
        weights.append(float((all_labels[:, i] == 1).sum()))
    if not aucs:
        return float("nan"), float("nan"), per_class
    macro = float(np.mean(aucs))
    weighted = float(np.average(aucs, weights=weights)) if sum(weights) > 0 else float("nan")
    return macro, weighted, per_class


def patient_bootstrap_indices(groups, n_boot: int, seed: int = 42):
    """Генератор індексів знімків для bootstrap з ресемплінгом ПАЦІЄНТІВ (знімки пацієнта йдуть разом).

    Повертає (n_patients, iterator). Для парного порівняння двох моделей ті самі індекси
    застосовуються до обох (див. paired_bootstrap_delta).
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n_pat = len(uniq)

    def _it():
        for _ in range(n_boot):
            pats = rng.integers(0, n_pat, n_pat)
            yield np.concatenate([order[starts[p] : starts[p] + counts[p]] for p in pats])

    return n_pat, _it()


def fast_auroc(y_true, y_score) -> float:
    """AUROC через ранги (Манн-Уітні, нічиї — середній ранг): те саме, що roc_auc_score, але в ~10× швидше.

    Використовується в bootstrap-циклах; тест перевіряє збіг із sklearn.
    """
    from scipy.stats import rankdata

    y = np.asarray(y_true) == 1
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    r = rankdata(y_score)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _per_class_auroc_row(Y, P) -> np.ndarray:
    """AUROC по класах на (ре)вибірці з маскою -1; nan, якщо в класі лише одне значення мітки."""
    out = np.full(Y.shape[1], np.nan)
    for c in range(Y.shape[1]):
        m = Y[:, c] != -1
        yt = Y[m, c]
        if yt.size and 0 < yt.sum() < yt.size:
            out[c] = fast_auroc(yt, P[m, c])
    return out


def _ci(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return (float(np.percentile(x, q[0])), float(np.percentile(x, q[1]))) if x.size else (None, None)


def bootstrap_auroc_ci(all_labels, all_preds, label_names, groups, n_boot=1000, seed=42, alpha=0.05, exclude_sets=None):
    """
    95% bootstrap CI з ресемплінгом ПАЦІЄНТІВ (groups = subject_id), а не знімків:
    знімки одного пацієнта корельовані.
    Повертає {'per_class': {name: (lo, hi)}, 'macro': (lo, hi), 'weighted': (lo, hi),
              'macro_<key>': (lo, hi) для кожного exclude_sets[key]}.
    """
    exclude_sets = exclude_sets or {}
    n_cls = len(label_names)
    n_pat, it = patient_bootstrap_indices(groups, n_boot, seed)
    per_class_samples = np.full((n_boot, n_cls), np.nan)
    for b, idx in enumerate(it):
        per_class_samples[b] = _per_class_auroc_row(all_labels[idx], all_preds[idx])

    pos = np.array([float((all_labels[:, c] == 1).sum()) for c in range(n_cls)])

    def ci(x):
        return _ci(x, alpha)

    out = {
        "per_class": {name: ci(per_class_samples[:, c]) for c, name in enumerate(label_names)},
        "n_boot": n_boot,
        "n_patients": int(n_pat),
        "alpha": alpha,
    }
    out["macro"] = ci(np.nanmean(per_class_samples, axis=1))
    w = np.where(np.isnan(per_class_samples), 0.0, pos[None, :])
    out["weighted"] = ci(np.nansum(per_class_samples * w, axis=1) / w.sum(axis=1))
    for key, excl in exclude_sets.items():
        keep = [c for c, n in enumerate(label_names) if n not in excl]
        out[f"macro_{key}"] = ci(np.nanmean(per_class_samples[:, keep], axis=1))
    return out


def paired_bootstrap_delta(
    all_labels, preds_a, preds_b, label_names, groups, n_boot=2000, seed=42, alpha=0.05, exclude_sets=None
) -> dict:
    """Парний bootstrap Δ = AUROC(A) − AUROC(B) на ТИХ САМИХ знімках (ті самі індекси пацієнтів для обох).

    Повертає точкові Δ (на всій вибірці), 95% CI і одностороннє p = частка ресемплів з Δ ≤ 0
    (H1: A краща за B) для macro-14, кожного exclude_sets[key] (напр. core-12) і кожного класу.
    """
    exclude_sets = exclude_sets or {}
    names = list(label_names)
    n_cls = len(names)
    n_pat, it = patient_bootstrap_indices(groups, n_boot, seed)
    da = np.full((n_boot, n_cls), np.nan)
    db = np.full((n_boot, n_cls), np.nan)
    for b, idx in enumerate(it):
        Y = all_labels[idx]
        da[b] = _per_class_auroc_row(Y, preds_a[idx])
        db[b] = _per_class_auroc_row(Y, preds_b[idx])
    d = da - db  # nan в однакових місцях: мітки спільні

    def block(point_a, point_b, samples):
        s = samples[~np.isnan(samples)]
        return {
            "a": point_a,
            "b": point_b,
            "delta": None if point_a is None or point_b is None else float(point_a - point_b),
            "ci": _ci(s, alpha),
            "p_one_sided": float(np.mean(s <= 0)) if s.size else None,
        }

    ma, _, pa = masked_macro_weighted_auroc(all_labels, preds_a, names)
    mb, _, pb = masked_macro_weighted_auroc(all_labels, preds_b, names)
    out = {
        "n_boot": n_boot,
        "n_patients": int(n_pat),
        "n_images": len(all_labels),
        "alpha": alpha,
        "seed": seed,
        "macro_14": block(ma, mb, np.nanmean(d, axis=1)),
        "per_class": {n: block(pa[n], pb[n], d[:, c]) for c, n in enumerate(names)},
    }
    for key, excl in exclude_sets.items():
        keep = [c for c, n in enumerate(names) if n not in excl]
        xa, _, _ = masked_macro_weighted_auroc(all_labels, preds_a, names, exclude=tuple(excl))
        xb, _, _ = masked_macro_weighted_auroc(all_labels, preds_b, names, exclude=tuple(excl))
        out[f"macro_{key}"] = block(xa, xb, np.nanmean(d[:, keep], axis=1))
    return out


def calibration_bins(y_true, y_prob, n_bins=10):
    """Рівні кошики [0,1]: (середня ймовірність, частка позитивів, кількість) — для reliability diagram."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)
    conf, acc, cnt = np.full(n_bins, np.nan), np.full(n_bins, np.nan), np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = idx == b
        cnt[b] = int(m.sum())
        if cnt[b]:
            conf[b] = float(y_prob[m].mean())
            acc[b] = float(y_true[m].mean())
    return conf, acc, cnt


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """ECE = Σ (n_b / N) · |acc_b − conf_b| на рівних кошиках."""
    conf, acc, cnt = calibration_bins(y_true, y_prob, n_bins)
    n = cnt.sum()
    if n == 0:
        return float("nan")
    m = cnt > 0
    return float(np.sum(cnt[m] / n * np.abs(acc[m] - conf[m])))


def masked_ece_per_class(all_labels, all_preds, label_names, n_bins=10):
    out = {}
    for i, name in enumerate(label_names):
        m = all_labels[:, i] != -1
        out[name] = expected_calibration_error(all_labels[m, i], all_preds[m, i], n_bins) if m.any() else None
    return out
