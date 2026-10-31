"""Пороги для застосунку (29.10): f1 / spec90, рівні unlikely|possible|likely, набори в champion.json,
пост-обробка звіту NLP. CPU, синтетика."""

import json

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import mediscan.models.registry as reg
from mediscan.api.app import create_app
from mediscan.api.service import MediScanService, decide
from mediscan.constants import LABEL_TO_INDEX, LABELS
from mediscan.evaluation.thresholds import (
    compute_thresholds,
    decision_matrix,
    format_summary_table,
    level_matrix,
    level_summary,
    threshold_summary,
)
from mediscan.models.captioner import strip_comparisons
from mediscan.models.classifier import MIMICModel

NAMES = list(LABELS)


def _synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    labels = (rng.random((n, 14)) < np.linspace(0.05, 0.45, 14)).astype(np.float32)
    labels[rng.random((n, 14)) < 0.05] = -1  # невизначені
    probs = np.clip(0.35 * (labels == 1) + rng.random((n, 14)) * 0.7, 0, 1).astype(np.float32)
    return labels, probs


def test_spec90_is_lowest_threshold_with_spec_090():
    labels, probs = _synthetic()
    thr = compute_thresholds(labels, probs, NAMES, method="spec90")
    for i, n in enumerate(NAMES):
        m = labels[:, i] != -1
        y, p = labels[m, i], probs[m, i]
        neg = p[y == 0]
        assert (neg < thr[n]).mean() >= 0.90 - 1e-9
        lower = neg[neg < thr[n]]
        if len(lower):  # наступний нижчий кандидат уже порушує специфічність
            assert (neg < lower.max()).mean() < 0.90


def test_f1_is_exact_maximum():
    labels, probs = _synthetic(seed=1)
    thr = compute_thresholds(labels, probs, NAMES, method="f1")
    for i, n in enumerate(NAMES):
        m = labels[:, i] != -1
        y, p = labels[m, i].astype(int), probs[m, i]

        def f1(t, y=y, p=p):
            pred = p >= t
            tp = (pred & (y == 1)).sum()
            return 2 * tp / (pred.sum() + (y == 1).sum())

        best = max(f1(t) for t in np.unique(p))
        assert f1(thr[n]) == pytest.approx(best, abs=1e-4)


def test_decision_matrix_no_finding_rule():
    thr = {k: 0.5 for k in NAMES}
    p = np.full((3, 14), 0.1)
    nf, sd, ed = LABEL_TO_INDEX["No Finding"], LABEL_TO_INDEX["Support Devices"], LABEL_TO_INDEX["Edema"]
    p[:, nf] = 0.9
    p[1, sd] = 0.9  # пристрої не вимикають No Finding
    p[2, ed] = 0.9  # патологія вимикає
    d = decision_matrix(p, thr, NAMES)
    assert d[0, nf] and d[1, nf] and d[1, sd] and not d[2, nf] and d[2, ed]


def test_levels_consistent_with_f1_detection():
    labels, probs = _synthetic(seed=2)
    sets = {m: compute_thresholds(labels, probs, NAMES, method=m) for m in ("f1", "spec90")}
    pred = decision_matrix(probs, sets["f1"], NAMES)
    lev = level_matrix(probs, sets, NAMES, pred=pred)
    assert lev.min() >= 0 and lev.max() <= 2
    assert pred[lev == 2].all()  # likely => is_detected
    assert not pred[lev == 0].any()  # unlikely => не is_detected
    nf = LABEL_TO_INDEX["No Finding"]
    blocked = pred[:, [i for i, n in enumerate(NAMES) if n not in ("No Finding", "Support Devices")]].any(axis=1)
    assert (lev[blocked, nf] <= 1).all()


def test_summary_counts():
    names = ["Edema", "Fracture"]
    labels = np.array([[1, 0], [0, 0], [-1, 1]], dtype=np.float32)
    probs = np.array([[0.9, 0.9], [0.9, 0.1], [0.9, 0.9]], dtype=np.float32)
    s = threshold_summary(labels, probs, {"Edema": 0.5, "Fracture": 0.5}, names)
    assert s["pos_per_image"] == pytest.approx(5 / 3, abs=1e-3)
    assert s["fp_per_image"] == pytest.approx(2 / 3, abs=1e-3)  # (0,1) Fracture і (1,0) Edema; -1 не рахується
    assert s["per_class"]["Edema"]["sensitivity"] == 1.0 and s["per_class"]["Edema"]["specificity"] == 0.0
    assert s["images_without_alarm"] == 0.0
    assert "метод" in format_summary_table({"f1": s})
    labels14, probs14 = _synthetic(seed=3)
    sets = {m: compute_thresholds(labels14, probs14, NAMES, method=m) for m in ("f1", "spec90")}
    lv = level_summary(labels14, probs14, sets, "f1", NAMES)
    assert set(lv) == {"unlikely", "possible", "likely"}
    assert lv["likely"]["share_true_positive"] >= lv["unlikely"]["share_true_positive"]


def test_decide_levels_and_fallback():
    thr = {k: 0.5 for k in NAMES}
    sets = {"f1": {k: 0.5 for k in NAMES}, "spec90": {k: 0.7 for k in NAMES}}
    p = np.full(14, 0.1)
    p[LABEL_TO_INDEX["Edema"]] = 0.6
    p[LABEL_TO_INDEX["Fracture"]] = 0.8
    rows = {r["name_en"]: r for r in decide(p, thr, sets)}
    assert rows["Edema"]["level"] == "possible" and rows["Edema"]["is_detected"]
    assert rows["Fracture"]["level"] == "likely" and rows["Atelectasis"]["level"] == "unlikely"
    assert all(r["level"] is None for r in decide(p, thr))  # без наборів — null


@pytest.fixture
def tmp_registry(tmp_path, monkeypatch):
    weights, data = tmp_path / "weights", tmp_path / "data"
    weights.mkdir()
    data.mkdir()
    for name in reg.SPLIT_CSVS:
        (data / name).write_text(f"{name}\n", encoding="utf-8")
    monkeypatch.setattr(reg, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(reg, "DATA_DIR", str(data))
    monkeypatch.setattr(reg, "WEIGHTS_DIR", str(weights))
    monkeypatch.setattr(reg, "CHAMPION_JSON", str(weights / "champion.json"))
    return tmp_path


def test_threshold_sets_bound_to_run(tmp_registry):
    run = tmp_registry / "runs" / "run_001"
    run.mkdir(parents=True)
    (run / "best.pth").write_bytes(b"w")
    for fname, v in (("thresholds.json", 0.2), ("thresholds_f1.json", 0.4), ("thresholds_spec90.json", 0.6)):
        (run / fname).write_text(json.dumps({"Edema": v}), encoding="utf-8")
    (run / "metrics.json").write_text(
        json.dumps({"model_name": "convnext_small", "cv_metrics": {"val_auroc": [0.8]}}), encoding="utf-8"
    )
    reg.promote_run(str(run), force=True)
    info = reg.load_champion()
    assert info["thresholds_sets_run"] == "run_001"
    assert reg.champion_threshold_sets() == {"youden": {"Edema": 0.2}, "f1": {"Edema": 0.4}, "spec90": {"Edema": 0.6}}
    reg.update_champion(run="run_002")  # набори іншого рану ігноруються, лишається youden з thresholds
    assert reg.champion_threshold_sets() == {"youden": {"Edema": 0.2}}


def test_strip_comparisons():
    text = (
        "As compared to the previous radiograph, the left chest tube has been removed.\n"
        "The left lung is unremarkable.\n"
        "In comparison with the study of ___, there is no change.\n"
        "Compared to ___ the effusion is smaller.\n"
        "Dr. ___ was paged at ___.\n"
        "No pneumothorax.\n"
        "Fluid in the fissure, since the prior exam."
    )
    assert strip_comparisons(text) == "The left lung is unremarkable.\nNo pneumothorax."
    assert strip_comparisons("Retrocardiac compartment is clear.") == "Retrocardiac compartment is clear."
    assert strip_comparisons("Compared to prior, unchanged.") == ""
    assert strip_comparisons("") == ""


class _FakeCaptioner:
    def generate(self, x, vocab, **kw):
        return [["as", "compared", "to", "the", "previous", "radiograph", ",", "no", "change", ".", "no", "effusion"]]


@pytest.mark.parametrize("strip", [True, False])
def test_service_report_strip_and_health(strip):
    from mediscan.api.service import NLPComponents

    torch.manual_seed(0)
    model = MIMICModel("resnet18", pretrained=False)
    sets = {"f1": {k: 0.5 for k in NAMES}, "spec90": {k: 0.7 for k in NAMES}}
    svc = MediScanService(
        model,
        "resnet18",
        sets["f1"],
        torch.device("cpu"),
        info={"run": "run_test"},
        nlp=NLPComponents(_FakeCaptioner(), None),
        threshold_sets=sets,
        threshold_method="f1",
        strip_comparisons=strip,
    )
    img = (np.random.default_rng(0).random((300, 260, 3)) * 255).astype(np.uint8)
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    with TestClient(create_app(service=svc)) as c:
        j = c.post("/api/analyze", files={"file": ("x.jpg", jpeg, "image/jpeg")}).json()
        h = c.get("/api/health").json()
    assert all(p["level"] in ("unlikely", "possible", "likely") for p in j["predictions"])
    assert ("compared" in j["global_report"].lower()) is not strip
    assert "No effusion." in j["global_report"]
    assert h["threshold_method"] == "f1" and h["levels"] is True and h["strip_comparisons"] is strip
