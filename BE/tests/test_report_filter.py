"""Фільтр узгодженості звіту NLP з класифікатором (29.10b). CPU, синтетика."""

import json

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from mediscan.api.app import create_app
from mediscan.api.service import MediScanService, NLPComponents
from mediscan.constants import LABELS
from mediscan.evaluation.report_filter import (
    evaluate_filters,
    format_filters,
    inconsistent_classes,
    postprocess_report,
    split_levels,
)
from mediscan.evaluation.text_metrics import mention_labels
from mediscan.models.classifier import MIMICModel


def _levels(**over):
    lv = dict.fromkeys(LABELS, "likely")
    lv.update(over)
    return lv


def test_mention_labels_negation_and_uncertainty():
    m = mention_labels("No pneumothorax. Small left pleural effusion. Possible pneumonia.")
    assert m["Pneumothorax"] == 0.0 and m["Pleural Effusion"] == 1.0 and m["Pneumonia"] == -1.0


def test_inconsistent_only_positive_assertions():
    lv = _levels(Pneumothorax="unlikely", Pneumonia="unlikely", Edema="possible")
    assert inconsistent_classes("There is a small right pneumothorax.", lv) == ["Pneumothorax"]
    assert inconsistent_classes("No pneumothorax.", lv) == []  # заперечення не чіпаємо
    assert inconsistent_classes("Possible pneumonia.", lv) == []  # невизначене — лише з drop_uncertain
    assert inconsistent_classes("Possible pneumonia.", lv, drop_uncertain=True) == ["Pneumonia"]
    assert inconsistent_classes("Mild pulmonary edema.", lv) == []  # possible — лишається


def test_postprocess_report_reasons():
    text = (
        "As compared to the previous radiograph, the tube has been removed.\n"
        "Small right pneumothorax.\n"
        "No pleural effusion.\n"
        "Mild pulmonary edema and right pneumothorax."
    )
    lv = _levels(Pneumothorax="unlikely", **{"Pleural Effusion": "unlikely"})
    out, removed = postprocess_report(text, lv, strip_comparisons=True, consistency=True)
    assert out == "No pleural effusion."
    assert [r["reason"] for r in removed] == ["comparison", "inconsistent", "inconsistent"]
    assert removed[1] == {
        "sentence": "Small right pneumothorax.",
        "reason": "inconsistent",
        "classes": ["Pneumothorax"],
    }
    # вимкнено / немає рівнів -> нічого не прибирається
    assert postprocess_report(text, lv)[0] == text
    assert postprocess_report(text, dict.fromkeys(LABELS), consistency=True)[1] == []


def test_evaluate_filters_removes_contradictions():
    hyps = ["Right pneumothorax.\nNo effusion.", "Left pleural effusion.", "Compared to ___, stable effusion."]
    refs = ["No pneumothorax.", "Left pleural effusion.", "Effusion."]
    levels = [_levels(Pneumothorax="unlikely"), _levels(), _levels()]
    res = evaluate_filters(hyps, refs, levels)
    assert set(res) == {"none", "comparisons", "consistency", "consistency+uncertain", "comparisons+consistency"}
    assert res["none"]["reports_with_contradiction"] == pytest.approx(1 / 3, abs=1e-3)
    assert res["consistency"]["reports_with_contradiction"] == 0.0
    assert res["consistency"]["removed_by_reason"]["inconsistent"] == 1
    assert res["comparisons+consistency"]["empty_reports"] == pytest.approx(1 / 3, abs=1e-3)
    assert "фільтри" in format_filters(res)


def test_split_levels_from_cached_logits(tmp_path):
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(3, 14)).astype(np.float32)
    np.savez(
        tmp_path / "predictions_val.npz",
        logits=logits,
        labels=np.zeros((3, 14), np.float32),
        jpg_path=np.array(["a.jpg", "b.jpg", "c.jpg"]),
    )
    (tmp_path / "thresholds_f1.json").write_text(json.dumps(dict.fromkeys(LABELS, 0.5)), encoding="utf-8")
    (tmp_path / "thresholds_spec90.json").write_text(json.dumps(dict.fromkeys(LABELS, 0.7)), encoding="utf-8")
    lv = split_levels(tmp_path, ["c.jpg", "a.jpg"])
    p = 1 / (1 + np.exp(-logits[2]))  # без temperature.json — сирий sigmoid
    i = LABELS.index("Edema")
    want = "likely" if p[i] >= 0.7 else ("possible" if p[i] >= 0.5 else "unlikely")
    assert len(lv) == 2 and lv[0]["Edema"] == want
    with pytest.raises(KeyError):
        split_levels(tmp_path, ["zzz.jpg"])


class _FakeCaptioner:
    def __init__(self, words):
        self.words = words

    def generate(self, x, vocab, **kw):
        return [self.words]


def test_api_removed_sentences():
    torch.manual_seed(0)
    model = MIMICModel("resnet18", pretrained=False)
    # spec90 = 0.99 і f1 = 0.98 -> на випадковій моделі всі класи unlikely
    sets = {"f1": dict.fromkeys(LABELS, 0.98), "spec90": dict.fromkeys(LABELS, 0.99)}
    words = [
        "right",
        "pneumothorax",
        ".",
        "no",
        "pleural",
        "effusion",
        ".",
        "as",
        "compared",
        "to",
        "the",
        "previous",
        "radiograph",
        ",",
        "no",
        "change",
    ]
    svc = MediScanService(
        model,
        "resnet18",
        sets["f1"],
        torch.device("cpu"),
        info={"run": "run_test"},
        nlp=NLPComponents(_FakeCaptioner(words), None),
        threshold_sets=sets,
        threshold_method="f1",
        strip_comparisons=True,
        report_consistency=True,
    )
    img = (np.random.default_rng(0).random((300, 260, 3)) * 255).astype(np.uint8)
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    with TestClient(create_app(service=svc)) as c:
        j = c.post("/api/analyze", files={"file": ("x.jpg", jpeg, "image/jpeg")}).json()
        h = c.get("/api/health").json()
    assert j["global_report"] == "No pleural effusion."
    assert [(r["reason"], r["classes"]) for r in j["removed_sentences"]] == [
        ("inconsistent", ["Pneumothorax"]),
        ("comparison", []),
    ]
    assert h["report_consistency"] is True
