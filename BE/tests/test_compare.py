"""`mediscan compare`: парний bootstrap, вирівнювання за dicom_id, відмова для різних сплітів."""

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from mediscan.constants import LABELS
from tests.fake_runs import SPLIT_MD5, make_run, synthetic_val


@pytest.fixture
def runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    monkeypatch.setenv("MEDISCAN_RUNS_ROOT", str(root))
    signal, y, df = synthetic_val(n=900)
    rng = np.random.default_rng(1)
    good = signal + rng.normal(0, 0.6, signal.shape)  # A: менше шуму -> кращий AUROC
    bad = signal + rng.normal(0, 1.6, signal.shape)
    make_run(root, "run_101_a", good, y, df, weights=False)
    make_run(root, "run_102_b", bad, y, df, weights=False)
    return root, signal, y, df, good, bad


def test_paired_bootstrap_identical_runs_zero_delta(rng):
    from mediscan.evaluation.metrics import paired_bootstrap_delta

    y = (rng.random((300, 3)) < 0.3).astype(float)
    p = rng.random((300, 3))
    res = paired_bootstrap_delta(y, p, p, ["a", "b", "c"], np.arange(300) // 2, n_boot=50)
    assert res["macro_14"]["delta"] == 0 and res["macro_14"]["ci"] == (0.0, 0.0)
    assert res["macro_14"]["p_one_sided"] == 1.0  # Δ ≤ 0 у кожному ресемплі


def test_bootstrap_ci_unchanged_by_refactor(rng):
    """Спільний генератор індексів дає ті самі ресемпли, що й стара реалізація (seed 42)."""
    from sklearn.metrics import roc_auc_score

    from mediscan.evaluation.metrics import bootstrap_auroc_ci

    y = (rng.random((200, 2)) < 0.4).astype(float)
    p = rng.random((200, 2))
    groups = np.arange(200) // 4
    res = bootstrap_auroc_ci(y, p, ["a", "b"], groups, n_boot=30)
    # стара логіка напряму
    r = np.random.default_rng(42)
    uniq, inv = np.unique(groups, return_inverse=True)
    order, counts = np.argsort(inv, kind="stable"), np.bincount(inv)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    vals = []
    for _ in range(30):
        pats = r.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[q] : starts[q] + counts[q]] for q in pats])
        vals.append(roc_auc_score(y[idx, 0], p[idx, 0]))
    assert res["per_class"]["a"] == pytest.approx((np.percentile(vals, 2.5), np.percentile(vals, 97.5)))


def test_fast_auroc_matches_sklearn(rng):
    from sklearn.metrics import roc_auc_score

    from mediscan.evaluation.metrics import fast_auroc

    y = (rng.random(500) < 0.3).astype(float)
    p = np.round(rng.random(500), 2)  # з нічиїми
    assert fast_auroc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)


def test_compare_runs_detects_better(runs):
    from mediscan.evaluation.compare import compare_runs, format_comparison

    res = compare_runs("run_101", "run_102", n_boot=200)
    m = res["macro_14"]
    assert m["delta"] > 0 and m["ci"][0] > 0 and m["p_one_sided"] < 0.05
    assert set(res["per_class"]) == set(LABELS) and "macro_12" in res
    txt = format_comparison(res)
    assert "Macro-14" in txt and "значуще краща" in txt


def test_compare_aligns_shuffled_dicom_ids(runs):
    from mediscan.evaluation.compare import compare_runs

    root, _signal, y, df, _good, bad = runs
    perm = np.random.default_rng(3).permutation(len(df))
    make_run(root, "run_103_shuffled", bad[perm], y[perm], df.iloc[perm].reset_index(drop=True), weights=False)
    a = compare_runs("run_101", "run_102", n_boot=100)
    b = compare_runs("run_101", "run_103", n_boot=100)
    assert a["macro_14"]["delta"] == pytest.approx(b["macro_14"]["delta"], abs=1e-12)
    assert a["macro_14"]["ci"] == pytest.approx(b["macro_14"]["ci"])


def test_compare_refuses_other_split_and_other_images(runs):
    from mediscan.evaluation.compare import IncomparableRuns, compare_runs

    root, _signal, y, df, _good, bad = runs
    make_run(root, "run_104_othersplit", bad, y, df, split_md5={**SPLIT_MD5, "strict_val.csv": "0" * 32}, weights=False)
    with pytest.raises(IncomparableRuns, match="strict_val"):
        compare_runs("run_101", "run_104")
    make_run(root, "run_105_subset", bad[:500], y[:500], df.iloc[:500], weights=False)
    with pytest.raises(IncomparableRuns, match="Різні набори"):
        compare_runs("run_101", "run_105")


def test_cli_compare_json(runs, tmp_path):
    from mediscan.cli import app

    out = tmp_path / "cmp.json"
    res = CliRunner().invoke(app, ["compare", "run_101", "run_102", "--n-boot", "50", "--json", "--out", str(out)])
    assert res.exit_code == 0, res.output
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["run_a"] == "run_101_a" and data["n_boot"] == 50
    bad = CliRunner().invoke(app, ["compare", "run_101", "run_999"])
    assert bad.exit_code == 1
