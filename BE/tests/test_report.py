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
