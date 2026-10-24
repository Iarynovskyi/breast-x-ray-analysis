"""Метрики `mediscan.evaluation.metrics` (колишні функції з main.py)."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score


def _synthetic(rng, n=400, k=4):
    y = (rng.random((n, k)) < 0.3).astype(float)
    p = np.clip(0.35 * y + rng.random((n, k)), 0, 1)
    return y, p


def test_masked_auroc_excludes_uncertain_rows(rng):
    from mediscan.evaluation.metrics import masked_auroc_per_class

    y, p = _synthetic(rng)
    y_masked = y.copy()
    y_masked[:60, 0] = -1  # перші 60 рядків класу 0 — невизначені
    res = masked_auroc_per_class(y_masked, p, ["a", "b", "c", "d"])
    assert res["a"] == pytest.approx(roc_auc_score(y[60:, 0], p[60:, 0]))
    # -1 не замінюється на 0 чи 1: результат відрізняється від «занулення»
    zeroed = np.where(y_masked == -1, 0, y_masked)
    assert res["a"] != pytest.approx(roc_auc_score(zeroed[:, 0], p[:, 0]))
    assert res["b"] == pytest.approx(roc_auc_score(y[:, 1], p[:, 1]))


def test_masked_auroc_none_for_single_class():
    from mediscan.evaluation.metrics import masked_auroc_per_class

    y = np.array([[0.0], [0.0], [-1.0], [0.0]])
    p = np.array([[0.1], [0.4], [0.9], [0.2]])
    assert masked_auroc_per_class(y, p, ["only_neg"]) == {"only_neg": None}


def test_known_auroc_value():
    from mediscan.evaluation.metrics import masked_auroc_per_class

    y = np.array([[0.0], [0.0], [1.0], [1.0], [-1.0]])
    p = np.array([[0.1], [0.4], [0.35], [0.8], [0.0]])
    # пари (pos, neg): (0.35>0.1) (0.35<0.4) (0.8>0.1) (0.8>0.4) -> 3/4
    assert masked_auroc_per_class(y, p, ["x"])["x"] == pytest.approx(0.75)


def test_macro_weighted_match_sklearn_without_uncertain(rng):
    from mediscan.evaluation.metrics import masked_macro_weighted_auroc

    y, p = _synthetic(rng, k=5)
    macro, weighted, _ = masked_macro_weighted_auroc(y, p, list("abcde"))
    assert macro == pytest.approx(roc_auc_score(y, p, average="macro"))
    assert weighted == pytest.approx(roc_auc_score(y, p, average="weighted"))


def test_macro_exclude(rng):
    from mediscan.evaluation.metrics import masked_auroc_per_class, masked_macro_weighted_auroc

    y, p = _synthetic(rng, k=3)
    names = ["a", "No Finding", "c"]
    macro, _, _ = masked_macro_weighted_auroc(y, p, names, exclude=("No Finding",))
    pc = masked_auroc_per_class(y, p, names)
    assert macro == pytest.approx(np.mean([pc["a"], pc["c"]]))


def test_bootstrap_ci_contains_point_estimate(rng):
    from mediscan.evaluation.metrics import bootstrap_auroc_ci, masked_macro_weighted_auroc

    y, p = _synthetic(rng, n=300, k=3)
    groups = np.arange(300) // 3  # по 3 знімки на «пацієнта»
    macro, _, _ = masked_macro_weighted_auroc(y, p, list("abc"))
    ci = bootstrap_auroc_ci(y, p, list("abc"), groups=groups, n_boot=100, seed=1)
    lo, hi = ci["macro"]
    assert lo <= macro <= hi
    assert ci["n_patients"] == 100
    # детермінованість за seed
    ci2 = bootstrap_auroc_ci(y, p, list("abc"), groups=groups, n_boot=100, seed=1)
    assert ci2["macro"] == ci["macro"]
