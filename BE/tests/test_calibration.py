"""Temperature scaling: відновлення відомої T, незмінний AUROC, падіння ECE, post-hoc калібрування рану."""

import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from mediscan.constants import LABELS
from mediscan.evaluation.calibration import (
    apply_temperature,
    calibrate,
    fit_temperature,
    logits_from_probs,
    sigmoid,
    temperature_vector,
)


def _synthetic(n=4000, true_t=(2.5, 0.6), seed=0):
    """Логіти моделі z; справжня ймовірність sigmoid(z / T0) -> модель над/недовпевнена."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 3, (n, 2))
    y = (rng.random((n, 2)) < sigmoid(z / np.array(true_t))).astype(float)
    y[rng.random((n, 2)) < 0.05] = -1  # невизначені маскуються
    groups = np.arange(n) // 2
    return z, y, groups


def test_fit_recovers_known_temperature():
    z, y, _ = _synthetic()
    t = fit_temperature(z, y, "per_class")
    assert t[0] == pytest.approx(2.5, rel=0.12) and t[1] == pytest.approx(0.6, rel=0.12)
    g = fit_temperature(z, y, "global")
    assert np.allclose(g, g[0]) and fit_temperature(z, y, "none") is None


def test_auroc_unchanged_and_ece_drops():
    z, y, groups = _synthetic()
    rep = calibrate(z, y, groups, "per_class", label_names=["a", "b"])
    t = temperature_vector(rep["temperature"], ["a", "b"])
    p0, p1 = apply_temperature(z, None), apply_temperature(z, t)
    for c in range(2):
        m = y[:, c] != -1
        assert roc_auc_score(y[m, c], p0[m, c]) == pytest.approx(roc_auc_score(y[m, c], p1[m, c]), abs=1e-9)
    mm = rep["mean"]
    assert mm["ece_after_crossfit"] < mm["ece_before"] * 0.5
    assert mm["nll_after"] < mm["nll_before"]
    assert mm["ece_after_insample"] <= mm["ece_after_crossfit"] + 0.02


def test_formats_and_logit_inverse():
    assert temperature_vector(None) is None
    assert temperature_vector(2.0).shape == (14,)
    v = temperature_vector({"Edema": 3.0})
    assert v[LABELS.index("Edema")] == 3.0 and v[0] == 1.0
    p = np.array([[0.1, 0.5, 0.9]])
    assert np.allclose(sigmoid(logits_from_probs(p)), p, atol=1e-6)


def test_calibrate_run_posthoc(tmp_path, monkeypatch):
    """Як для run_039: є лише predictions_val.npz (старий формат, без логітів) і thresholds.json."""
    import mediscan.models.registry as reg
    from mediscan.evaluation.calibration import calibrate_run
    from mediscan.evaluation.predict import load_predictions, save_predictions

    rng = np.random.default_rng(1)
    n = 1500
    z = rng.normal(0, 3, (n, 14))
    y = (rng.random((n, 14)) < sigmoid(z / 2.0)).astype(float)
    runs = tmp_path / "runs"
    run = runs / "run_050_x"
    run.mkdir(parents=True)
    import pandas as pd

    df = pd.DataFrame({"dicom_id": [f"d{i}" for i in range(n)], "subject_id": np.arange(n) // 3})
    save_predictions(run / "predictions_val.npz", apply_temperature(z, None), y, df)
    (run / "thresholds.json").write_text(json.dumps({k: 0.5 for k in LABELS}), encoding="utf-8")
    monkeypatch.setenv("MEDISCAN_RUNS_ROOT", str(runs))
    monkeypatch.setattr(reg, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(reg, "CHAMPION_JSON", str(tmp_path / "champion.json"))
    (tmp_path / "champion.json").write_text(
        json.dumps({"run_dir": "runs/run_050_x", "arch": "x", "run": "run_050_x"}), encoding="utf-8"
    )
    out = calibrate_run("run_050", "per_class")
    assert out["ece_after_crossfit"] < out["ece_before"] and out["champion_updated"]
    assert out["decision_agreement_mean"] > 0.97  # монотонне перетворення: рішення майже ті самі
    assert (run / "temperature.json").exists() and list(run.glob("thresholds.json.bak_*"))
    pr = load_predictions(run / "predictions_val.npz")
    assert {"logits", "probs_raw"} <= set(pr) and pr["meta"]["calibrated"]
    champ = json.loads((tmp_path / "champion.json").read_text(encoding="utf-8"))
    assert champ["calibration"]["method"] == "per_class" and "temperature" not in champ
    assert champ["calibration"]["params"]["temperature"]["Edema"] == pytest.approx(2.0, rel=0.15)
    assert "ece_mean_crossfit" in champ

    # повторно — Platt: старий temperature.json -> .bak, champion.json у новому форматі
    out = calibrate_run("run_050", "platt")
    champ = json.loads((tmp_path / "champion.json").read_text(encoding="utf-8"))
    assert champ["calibration"]["method"] == "platt" and set(champ["calibration"]["params"]) == {"a", "b"}
    assert len(list(run.glob("temperature.json.bak_*"))) >= 1
    # predictions: logits збережено, probs — на шкалі Platt
    pr = load_predictions(run / "predictions_val.npz")
    from mediscan.evaluation.calibration import apply_calibration

    assert np.allclose(pr["probs"], apply_calibration(pr["logits"], champ["calibration"]), atol=1e-6)


def _shifted(n=6000, seed=0):
    """Модель «зсунута»: справжня ймовірність sigmoid(z - 2) — temperature це не виправить, Platt — так."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.0, (n, 3))
    y = (rng.random((n, 3)) < sigmoid(np.array([1.0, 0.7, 1.5]) * z - np.array([2.0, 1.5, -1.0]))).astype(float)
    y[rng.random((n, 3)) < 0.05] = -1
    return z, y, np.arange(n) // 2


def test_platt_beats_temperature_on_shift():
    z, y, g = _shifted()
    names = ["a", "b", "c"]
    t = calibrate(z, y, g, "per_class", label_names=names)
    pl = calibrate(z, y, g, "platt", label_names=names)
    assert pl["mean"]["ece_after_crossfit"] < 0.5 * t["mean"]["ece_after_crossfit"]
    assert pl["mean"]["nll_after"] < t["mean"]["nll_after"]
    a, b = pl["params"]["a"], pl["params"]["b"]
    assert a["a"] == pytest.approx(1.0, abs=0.12) and b["a"] == pytest.approx(-2.0, abs=0.2)
    assert pl["temperature"] is None
    # AUROC збігається до 1e-9 (a > 0 -> монотонно)
    from mediscan.evaluation.calibration import apply_calibration

    p0 = apply_calibration(z, None, label_names=names, dtype=np.float64)
    p1 = apply_calibration(z, pl, label_names=names, dtype=np.float64)
    for c in range(3):
        m = y[:, c] != -1
        assert roc_auc_score(y[m, c], p0[m, c]) == pytest.approx(roc_auc_score(y[m, c], p1[m, c]), abs=1e-9)


def test_platt_regularized_on_degenerate_class():
    """Майже без позитивів / ідеально розділений клас: параметри скінченні, a > 0."""
    from mediscan.evaluation.calibration import A_MAX, A_MIN, fit_platt

    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, (400, 2))
    y = np.zeros((400, 2))
    y[:2, 0] = 1  # 2 позитиви
    y[:, 1] = (z[:, 1] > 0).astype(float)  # ідеальне розділення
    a, b = fit_platt(z, y)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    assert np.all(a >= A_MIN) and np.all(a <= A_MAX)


def test_old_formats_still_read():
    from mediscan.evaluation.calibration import apply_calibration, normalize_spec, param_strings

    temps = {k: 2.0 for k in LABELS}
    old_run = {"method": "per_class", "temperature": temps, "mean": {}}  # temperature.json run_039/040
    old_champ = {"temperature": temps, "temperature_method": "per_class", "run": "x"}  # champion.json до 26.10
    z = np.random.default_rng(0).normal(0, 2, (5, 14))
    expected = apply_temperature(z, temperature_vector(temps))
    for obj in (old_run, old_champ, temps, 2.0):
        spec = normalize_spec(obj)
        assert spec["params"]["temperature"] is not None
        assert np.allclose(apply_calibration(z, spec), expected, atol=1e-6)
    assert normalize_spec(None) is None and normalize_spec({"method": "none", "params": None}) is None
    assert param_strings(old_run)["Edema"] == "T 2.000"


def test_boundary_warning_for_saturated_temperature():
    from mediscan.evaluation.calibration import T_MAX, boundary_warnings

    temps = {k: 1.0 for k in LABELS} | {"Lung Opacity": T_MAX}
    w = boundary_warnings({"method": "per_class", "temperature": temps})
    assert len(w) == 1 and "Lung Opacity" in w[0] and "Platt" in w[0]
    assert boundary_warnings({"method": "platt", "params": {"a": {"Edema": 1.0}, "b": {"Edema": 0.3}}}) == []


def test_champion_calibration_old_and_new():
    from mediscan.models.registry import champion_calibration, champion_temperature

    old = {"temperature": {k: 3.0 for k in LABELS}, "temperature_method": "per_class"}
    assert champion_calibration(old)["method"] == "per_class" and champion_temperature(old)[0] == 3.0
    new = {"calibration": {"method": "platt", "params": {"a": {"Edema": 2.0}, "b": {"Edema": -1.0}}}}
    assert champion_calibration(new)["method"] == "platt" and champion_temperature(new) is None
    assert champion_calibration({"run": "x"}) is None
