"""Парний bootstrap метрик звітів (report_compare, 03.11). CPU, синтетика."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from mediscan.constants import LABELS
from mediscan.evaluation.report_compare import (
    _binary,
    _metrics,
    compare_runs,
    format_compare,
    load_samples,
    paired_bootstrap_reports,
    write_samples,
)


def _samples(tmp_path, name, hyp_codes, ref_codes, rad, n_pat=20):
    n = len(hyp_codes)
    df = pd.DataFrame(
        {"jpg_path": [f"p{i}.jpg" for i in range(n)], "subject_id": np.arange(n) % n_pat, "study_id": np.arange(n)}
    )
    per = {"hyp_codes": hyp_codes, "ref_codes": ref_codes, "radgraph_partial": rad, "bertscore_f1": rad / 2 + 0.5}
    d = tmp_path / name
    write_samples(d / "nlp_samples_findings.csv.gz", df, [f"text {i}" for i in range(n)], per)
    return d


@pytest.fixture
def codes():
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 4, (120, len(LABELS))).astype(np.int8)
    good = ref.copy()
    flip = rng.random(ref.shape) < 0.15
    good[flip] = rng.integers(0, 4, flip.sum())
    bad = ref.copy()
    flip = rng.random(ref.shape) < 0.6
    bad[flip] = rng.integers(0, 4, flip.sum())
    return ref, good, bad


def test_roundtrip_and_f1_matches_sklearn(tmp_path, codes):
    ref, good, _ = codes
    d = _samples(tmp_path, "a", good, ref, np.linspace(0, 1, len(ref), dtype=np.float32))
    s = load_samples(d / "nlp_samples_findings.csv.gz")
    assert s["hyp"].iloc[3] == "text 3" and len(s) == len(ref)
    for unc in ("positive", "negative"):
        h, r = _binary(s, "hyp", unc), _binary(s, "ref", unc)
        m = _metrics(h, r, {})
        assert m["micro_f1_14"] == pytest.approx(f1_score(r, h, average="micro", zero_division=0))
        assert m["macro_f1_14"] == pytest.approx(f1_score(r, h, average="macro", zero_division=0))
        five = [LABELS.index(k) for k in ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")]
        assert m["macro_f1_5"] == pytest.approx(f1_score(r[:, five], h[:, five], average="macro", zero_division=0))


def test_paired_bootstrap_detects_better_model(tmp_path, codes):
    ref, good, bad = codes
    rad = np.full(len(ref), 0.3, dtype=np.float32)
    a = load_samples(_samples(tmp_path, "a", good, ref, rad + 0.1) / "nlp_samples_findings.csv.gz")
    b = load_samples(_samples(tmp_path, "b", bad, ref, rad) / "nlp_samples_findings.csv.gz")
    r = paired_bootstrap_reports(a, b, n_boot=200)
    m = r["metrics"]["micro_f1_14"]
    assert m["delta"] > 0 and m["ci"][0] > 0 and m["p_one_sided"] < 0.05
    assert r["metrics"]["radgraph_partial"]["delta"] == pytest.approx(0.1, abs=1e-6)
    assert r["n_patients"] == 20
    same = paired_bootstrap_reports(a, a, n_boot=50)["metrics"]["macro_f1_14"]
    assert same["delta"] == 0 and same["ci"] == [0.0, 0.0]


def test_compare_runs_writes_json_and_rejects_mismatch(tmp_path, codes):
    ref, good, bad = codes
    rad = np.zeros(len(ref), dtype=np.float32)
    da, db = _samples(tmp_path, "a", good, ref, rad), _samples(tmp_path, "b", bad, ref, rad)
    res = compare_runs(da, db, out_dir=tmp_path / "out", n_boot=50)
    assert (tmp_path / "out" / "a__vs__b_findings.json").exists()
    assert any("micro_f1_14" in line for line in format_compare(res))
    other = ref.copy()
    other[:, 0] = (other[:, 0] + 1) % 4
    dc = _samples(tmp_path, "c", bad, other, rad)
    with pytest.raises(ValueError, match="референсів"):
        compare_runs(da, dc, n_boot=10)
    short = load_samples(da / "nlp_samples_findings.csv.gz").iloc[:-1]
    with pytest.raises(ValueError, match="різних знімках"):
        paired_bootstrap_reports(short, load_samples(db / "nlp_samples_findings.csv.gz").iloc[:-1].iloc[::-1])


def test_promote_nlp_cli(tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from mediscan.cli import app

    runs, models = tmp_path / "runs", tmp_path / "models"
    monkeypatch.setenv("MEDISCAN_RUNS_ROOT", str(runs))
    monkeypatch.setenv("MEDISCAN_MODELS_ROOT", str(models))
    rd = runs / "nlp_x"
    rd.mkdir(parents=True)
    (rd / "nlp.pth").write_bytes(b"new")
    (rd / "vocab.json").write_text("{}", encoding="utf-8")
    (rd / "nlp_config.json").write_text(
        json.dumps({"decoder": "transformer", "section": "both", "encoder_run": "run_1", "history": {}}),
        encoding="utf-8",
    )
    (models / "nlp").mkdir(parents=True)
    (models / "nlp" / "nlp.pth").write_bytes(b"old")
    (models / "champion.json").write_text(json.dumps({"run": "run_2"}), encoding="utf-8")
    res = CliRunner().invoke(app, ["promote-nlp", "nlp_x"])
    assert res.exit_code == 0, res.output
    assert (models / "nlp" / "nlp.pth").read_bytes() == b"new"
    assert any(p.name.startswith("nlp.pth.bak_") for p in (models / "nlp").iterdir())
    cfg = json.loads((models / "nlp" / "nlp_config.json").read_text(encoding="utf-8"))
    assert cfg["source_run"] == "nlp_x" and "history" not in cfg
    assert CliRunner().invoke(app, ["promote-nlp", "nlp_missing"]).exit_code == 1
