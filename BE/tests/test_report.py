"""Звіт рану й лідерборд на синтетиці (без MIMIC): справжній пайплайн на CPU -> predict -> report."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import mediscan.models.registry as reg
from mediscan.constants import LABELS
from tests.test_pipeline import _cfg, _make_split


@pytest.fixture
def project(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(1)
    (tmp_path / "data").mkdir()
    for name, n in (("train", 16), ("val", 24), ("test", 8)):
        _make_split(tmp_path, name, n, rng)
    for k, v in {
        "DATA_ROOT": "data",
        "SPLITS_ROOT": "data",
        "IMAGES_ROOT": ".",
        "RUNS_ROOT": "runs",
        "MODELS_ROOT": "models",
    }.items():
        monkeypatch.setenv(f"MEDISCAN_{k}", str(tmp_path / v))
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(reg, "CHAMPION_JSON", str(tmp_path / "models" / "champion.json"))
    monkeypatch.setattr(reg, "WEIGHTS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(reg, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(reg, "PROJECT_ROOT", str(tmp_path))
    return tmp_path


def _train(project: Path) -> Path:
    from mediscan.training.pipeline import run_experiment

    (project / "runs" / "run_038").mkdir(parents=True, exist_ok=True)  # як у справжньому проєкті
    return run_experiment(_cfg(project, ["data.limit=null", "experiment.tag=rep"]), promote=False)


def test_full_report_for_new_run(project: Path):
    from mediscan.evaluation.predict import load_predictions, predict_run
    from mediscan.reporting.run_report import build_run_report

    run_dir = _train(project)
    (run_dir / "predictions_val.npz").unlink()  # перевіряємо саме predict_run
    out = predict_run(run_dir.name, "val", num_workers=0)
    preds = load_predictions(out)
    assert preds["probs"].shape == (24, 14) and len(preds["jpg_path"]) == 24
    assert preds["meta"]["split"] == "val"
    with pytest.raises(PermissionError):
        predict_run(run_dir.name, "test")

    res = build_run_report(run_dir.name, cam=True, n_boot=50)
    html_text = res["html"].read_text(encoding="utf-8")
    for fid in ("F1", "F2", "F3", "F4", "F5", "F6", "F7a", "F7b", "F8", "F9", "F10", "F11", "F12", "F14", "F15"):
        assert f"{fid}." in html_text, fid
    assert html_text.count(";base64,") >= 15  # self-contained
    assert "Не публікувати" in html_text and "FINAL: test" not in html_text
    # temperature scaling (train.temperature=per_class успадковано з asl_default): ECE до -> після у звіті
    assert "ECE до → після" in html_text and "Калібрування ймовірностей" in html_text
    assert preds["meta"]["calibrated"] is True and "probs_raw" in preds
    assert any((run_dir / "figures" / "gradcam").glob("F13_*.png"))
    md = res["md"].read_text(encoding="utf-8")
    assert "## 6. Автоматичні висновки" in md and "figures/F06_roc.png" in md
    data = json.loads(res["data"].read_text(encoding="utf-8"))
    assert set(r["name"] for r in data["rows"]) == set(LABELS)
    assert data["regime"] == "restored"


def test_report_for_legacy_run_without_history(project: Path):
    """Як run_037: є лише metrics.json старого формату, best.pth і predictions_val.npz."""
    from mediscan.reporting.run_report import build_run_report

    new_run = _train(project)
    legacy = project / "runs" / "run_037"
    legacy.mkdir()
    for f in ("best.pth", "predictions_val.npz", "thresholds.json"):
        shutil.copy2(new_run / f, legacy / f)
    m = json.loads((new_run / "metrics.json").read_text(encoding="utf-8"))
    cv = m["cv_metrics"]
    (legacy / "metrics.json").write_text(
        json.dumps(
            {
                "run_name": "run_037",
                "model_name": "resnet18",
                "parameters": {"model": "resnet18", "epochs": 3, "batch_size": 4, "lr": 1e-4, "seed": 42},
                "cv_metrics": {k: cv[k] for k in ("train_loss", "val_loss", "val_auroc")} | {"final_test_auroc": 0.99},
            }
        ),
        encoding="utf-8",
    )
    res = build_run_report("run_037", cam=False, n_boot=20)
    text = res["html"].read_text(encoding="utf-8")
    assert "Реконструйовано з рецепту" in text  # F3 без history.csv
    assert "до фази 3 per-class AUROC" in text  # F4 недоступна
    assert "u_ones_contaminated" in text
    assert "0.99" not in text  # історичний test не показується без --final


def test_leaderboard(project: Path):
    from mediscan.reporting.leaderboard import build_leaderboard

    _train(project)
    out = build_leaderboard()
    with open(out["index"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and rows[0]["run_id"].startswith("run_039") and rows[0]["label_regime"] == "restored"
    assert out["figure"].exists() and "Лідерборд" in out["html"].read_text(encoding="utf-8")


def test_gradcam_selection_is_deterministic():
    from mediscan.explain.gradcam import select_examples

    rng = np.random.default_rng(0)
    y = (rng.random((200, 14)) < 0.4).astype(float)
    p = rng.random((200, 14))
    a = select_examples(y, p, "Edema", 0.5)
    assert a == select_examples(y, p, "Edema", 0.5)
    i = LABELS.index("Edema")
    assert all(y[j, i] == 1 and p[j, i] >= 0.5 for j in a["TP"]) and len(a["TP"]) == 3
    assert all(y[j, i] == 0 and p[j, i] >= 0.5 for j in a["FP"])
    assert all(y[j, i] == 1 and p[j, i] < 0.5 for j in a["FN"])
    assert p[a["TP"][0], i] >= p[a["TP"][-1], i]


def test_report_compares_champion_with_previous_champion(project: Path):
    """Ран-чемпіон порівнюється з previous_champion (парний bootstrap), а не сам із собою; --vs перекриває."""
    from mediscan.evaluation.predict import load_predictions, save_predictions
    from mediscan.reporting.run_report import build_run_report

    run_dir = _train(project)
    prev = project / "runs" / "run_030_prev"
    shutil.copytree(run_dir, prev)
    pr = load_predictions(prev / "predictions_val.npz")
    noisy = np.clip(pr["probs"] + np.random.default_rng(5).normal(0, 0.3, pr["probs"].shape), 0, 1)
    ids = {k: pr[k] for k in ("dicom_id", "subject_id", "study_id", "ViewPosition", "jpg_path")}
    import pandas as pd

    save_predictions(prev / "predictions_val.npz", noisy, pr["labels"], pd.DataFrame(ids), meta=pr["meta"])
    reg.promote_to_champion(str(prev), "resnet18", 0.5)
    reg.promote_to_champion(str(run_dir), "resnet18", 0.6)  # previous_champion = run_030_prev

    res = build_run_report(run_dir.name, cam=False, n_boot=30)
    data = json.loads(res["data"].read_text(encoding="utf-8"))
    assert data["reference"]["run"] == "run_030_prev" and data["reference"]["role"] == "previous_champion"
    assert "paired" in data["reference"]
    text = res["html"].read_text(encoding="utf-8")
    assert "попереднього чемпіона" in text and "парний bootstrap" in text
    assert not any("сам із собою" in c for c in data["conclusions"])

    res = build_run_report(run_dir.name, cam=False, n_boot=30, vs="run_030")
    data = json.loads(res["data"].read_text(encoding="utf-8"))
    assert data["reference"]["role"] == "vs"


def test_calibration_conclusions_rules():
    from mediscan.reporting.run_report import calibration_conclusions

    ece_bad = {k: 0.2 for k in LABELS}
    # некалібрований ран -> рекомендація калібрувати (Platt)
    out = calibration_conclusions(None, ece_bad, "run_x")
    assert "--method platt" in out[0]
    mean = {
        "ece_before": 0.25,
        "ece_after_crossfit": 0.15,
        "ece_after_insample": 0.14,
        "nll_before": 1,
        "nll_after": 0.9,
    }
    temps = {k: 1.0 for k in LABELS} | {"Lung Opacity": 20.0}
    calib = {"method": "per_class", "temperature": temps, "mean": mean, "ece_after_crossfit": ece_bad}
    out = " ".join(calibration_conclusions(calib, ece_bad, "run_x"))
    assert "Рекомендовано temperature scaling" not in out
    assert "рекомендовано Platt" in out and "Lung Opacity: T = 20.00" in out
    ok = {k: 0.05 for k in LABELS}
    platt = {"method": "platt", "params": {"a": {}, "b": {}}, "mean": mean, "ece_after_crossfit": ok}
    out = " ".join(calibration_conclusions(platt, ece_bad, "run_x"))
    assert "Platt scaling" in out and "ECE ≤ 0.10 у всіх класах" in out and "рекомендовано" not in out


def test_report_for_ensemble(project: Path):
    """mediscan report --run ens_NNN: F1–F4 пропущено з поясненням, Grad-CAM по першому члену, промоушн."""
    from mediscan.evaluation.ensemble import create_ensemble
    from mediscan.evaluation.predict import load_predictions, save_predictions
    from mediscan.reporting.leaderboard import build_leaderboard
    from mediscan.reporting.run_report import build_run_report

    run_dir = _train(project)
    other = project / "runs" / "run_040_copy"
    shutil.copytree(run_dir, other)
    pr = load_predictions(other / "predictions_val.npz")
    z = pr["logits"] + np.random.default_rng(3).normal(0, 0.5, pr["logits"].shape)
    import pandas as pd

    ids = pd.DataFrame({k: pr[k] for k in ("dicom_id", "subject_id", "study_id", "ViewPosition", "jpg_path")})
    save_predictions(other / "predictions_val.npz", 1 / (1 + np.exp(-z)), pr["labels"], ids, meta=pr["meta"], logits=z)
    ens = create_ensemble([run_dir.name, "run_040"], tag="rep", n_boot=20)

    res = build_run_report(ens.name, cam=True, n_boot=20)
    text = res["html"].read_text(encoding="utf-8")
    assert "Ансамбль не тренується" in text and "по першому члену ансамблю" in text
    assert any((ens / "figures" / "gradcam").glob("F13_*.png"))
    data = json.loads(res["data"].read_text(encoding="utf-8"))
    assert data["kind"] == "ensemble" and data["members"] == [run_dir.name, "run_040_copy"]
    assert data["regime"] == "restored"
    with open(build_leaderboard()["index"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert any(r["kind"] == "ensemble" and r["run_id"] == ens.name for r in rows)
