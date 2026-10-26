"""`mediscan ensemble`: середнє сирих логітів, перевірки сумісності, промоушн ансамблю і API з ансамблем."""

import json

import numpy as np
import pytest
import torch

import mediscan.models.registry as reg
from mediscan.constants import LABELS
from tests.fake_runs import SPLIT_MD5, make_run, synthetic_val


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    data = tmp_path / "data"
    models = tmp_path / "models"
    data.mkdir()
    models.mkdir()
    for name in reg.SPLIT_CSVS:
        (data / name).write_text(f"{name}\n", encoding="utf-8")
    monkeypatch.setenv("MEDISCAN_RUNS_ROOT", str(root))
    monkeypatch.setattr(reg, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(reg, "DATA_DIR", str(data))
    monkeypatch.setattr(reg, "WEIGHTS_DIR", str(models))
    monkeypatch.setattr(reg, "CHAMPION_JSON", str(models / "champion.json"))
    md5 = reg.split_hashes()
    signal, y, df = synthetic_val(n=600)
    rng = np.random.default_rng(2)
    logits = [signal + rng.normal(0, 1.0, signal.shape) for _ in range(3)]
    for i, z in enumerate(logits):
        make_run(root, f"run_20{i}_m{i}", z, y, df, split_md5=md5)
    return {"root": root, "y": y, "df": df, "logits": logits, "md5": md5, "tmp": tmp_path}


def test_create_ensemble_mean_logits_and_files(env):
    from mediscan.evaluation.ensemble import create_ensemble
    from mediscan.evaluation.predict import load_predictions

    d = create_ensemble(["run_200", "run_201", "run_202"], tag="t", n_boot=50)
    assert d.name == "ens_001_t"
    for f in (
        "members.json",
        "predictions_val.npz",
        "temperature.json",
        "thresholds.json",
        "metrics.json",
        "summary.txt",
    ):
        assert (d / f).exists(), f
    pr = load_predictions(d / "predictions_val.npz")
    assert np.allclose(pr["logits"], np.mean(env["logits"], axis=0), atol=1e-5)
    assert pr["meta"]["ensemble"] and pr["meta"]["calibration_method"] == "platt"
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    assert m["kind"] == "ensemble" and len(m["members"]) == 3 and m["members"][0]["weights_md5"]
    single = max(x["val_macro_14"] for x in m["members"])
    assert m["val_summary"]["macro_auroc_14"] > single  # незалежний шум -> ансамбль кращий
    assert m["vs_best_member"]["macro_14"]["delta"] > 0
    assert create_ensemble(["run_200", "run_201"], n_boot=20).name == "ens_002_200-201"


def test_ensemble_aligns_and_refuses_incompatible(env):
    from mediscan.evaluation.compare import IncomparableRuns
    from mediscan.evaluation.ensemble import create_ensemble

    root, y, df = env["root"], env["y"], env["df"]
    perm = np.random.default_rng(0).permutation(len(df))
    make_run(
        root,
        "run_210_perm",
        env["logits"][1][perm],
        y[perm],
        df.iloc[perm].reset_index(drop=True),
        split_md5=env["md5"],
    )
    a = create_ensemble(["run_200", "run_201"], tag="a", n_boot=10)
    b = create_ensemble(["run_200", "run_210"], tag="b", n_boot=10)
    ma = json.loads((a / "metrics.json").read_text(encoding="utf-8"))["val_summary"]["macro_auroc_14"]
    mb = json.loads((b / "metrics.json").read_text(encoding="utf-8"))["val_summary"]["macro_auroc_14"]
    assert ma == pytest.approx(mb, abs=1e-9)

    make_run(root, "run_211_other", env["logits"][0], y, df, split_md5={**SPLIT_MD5, "strict_val.csv": "1" * 32})
    with pytest.raises(IncomparableRuns):
        create_ensemble(["run_200", "run_211"])
    with pytest.raises(ValueError, match="щонайменше 2"):
        create_ensemble(["run_200"])
    with pytest.raises(ValueError, match="двічі"):
        create_ensemble(["run_200", "run_200_m0"])


def test_promote_ensemble_and_load_champion(env):
    from mediscan.evaluation.ensemble import create_ensemble
    from mediscan.models.ensemble import EnsembleModel

    d = create_ensemble(["run_200", "run_201"], tag="p", n_boot=10)
    info = reg.promote_run("ens_001")
    assert info["kind"] == "ensemble" and [m["run"] for m in info["members"]] == ["run_200_m0", "run_201_m1"]
    for m in info["members"]:
        assert (env["tmp"] / m["weights"]).exists() and m["weights"].startswith("models/ensemble/ens_001_p/")
    assert info["calibration"]["method"] == "platt" and info["thresholds"]
    model, _ = reg.load_champion_model(torch.device("cpu"))
    assert isinstance(model, EnsembleModel) and len(model.members) == 2
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        expected = (model.members[0](x) + model.members[1](x)) / 2
        assert torch.allclose(model(x), expected, atol=1e-6)
    # одиночний ран після ансамблю: previous_champion = ансамбль
    with pytest.raises(ValueError, match="Поточний чемпіон"):
        reg.promote_run("run_202", val_auroc=0.1)
    single = reg.promote_run("run_202", val_auroc=0.1, force=True)
    assert single["previous_champion"]["run"] == d.name and single["previous_champion"]["kind"] == "ensemble"


def test_api_service_with_ensemble_champion(env):
    import cv2

    from mediscan.api.service import MediScanService
    from mediscan.evaluation.ensemble import create_ensemble

    create_ensemble(["run_200", "run_201"], tag="api", n_boot=10)
    reg.promote_run("ens_001")
    svc = MediScanService.from_champion(torch.device("cpu"), use_nlp=False)
    h = svc.health()
    assert (
        h["kind"] == "ensemble" and h["members"] == ["run_200_m0", "run_201_m1"] and h["calibration_method"] == "platt"
    )
    img = (np.random.default_rng(1).random((300, 280, 3)) * 255).astype(np.uint8)
    data = cv2.imencode(".jpg", img)[1].tobytes()
    res = svc.analyze(data)
    assert len(res["predictions"]) == len(LABELS)
    assert svc.heatmap(data, 3)[:2] == b"\xff\xd8"  # Grad-CAM по першому члену працює


def test_leaderboard_lists_ensembles(env):
    from mediscan.evaluation.ensemble import create_ensemble
    from mediscan.reporting.leaderboard import build_leaderboard, collect_runs

    create_ensemble(["run_200", "run_201"], tag="lb", n_boot=10)
    rows = collect_runs(env["root"])
    kinds = {r["run_id"]: r["kind"] for r in rows}
    assert kinds["ens_001_lb"] == "ensemble" and kinds["run_200_m0"] == "single"
    out = build_leaderboard(env["root"])
    assert "<h2>Ансамблі</h2>" in out["html"].read_text(encoding="utf-8")
