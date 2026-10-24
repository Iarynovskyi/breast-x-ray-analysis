import numpy as np
import pytest

from mediscan.constants import LABELS
from mediscan.evaluation.text_metrics import (
    clinical_consistency,
    corpus_bleu,
    label_report,
    rouge_l,
    text_report_metrics,
)


def test_identical_texts_score_one():
    ref = ["the heart size is normal . no pleural effusion ."]
    b = corpus_bleu(ref, ref)
    assert all(b[f"bleu_{n}"] == pytest.approx(1.0) for n in range(1, 5))
    assert rouge_l(ref, ref) == pytest.approx(1.0)


def test_unrelated_texts_score_low():
    b = corpus_bleu(["the heart size is normal"], ["bilateral pneumothorax with fracture"])
    assert b["bleu_1"] < 0.2 and b["bleu_4"] < 0.1
    assert rouge_l(["a b c d"], ["a x c y"]) == pytest.approx(0.5, abs=0.01)


def test_labeler_negation_and_uncertainty():
    lab = label_report("No pleural effusion or pneumothorax. Mild cardiomegaly. Possible pneumonia. ET tube in place.")
    assert lab["Pleural Effusion"] == 0 and lab["Pneumothorax"] == 0
    assert lab["Cardiomegaly"] == 1 and lab["Pneumonia"] == -1 and lab["Support Devices"] == 1
    assert lab["No Finding"] == 0
    assert label_report("The lungs are clear. No acute cardiopulmonary process.")["No Finding"] == 1


def test_clinical_consistency_shapes():
    texts = ["Large left pleural effusion.", "No effusion."]
    ref = np.zeros((2, 14))
    ref[0, LABELS.index("Pleural Effusion")] = 1
    out = clinical_consistency(texts, ref)
    assert out["per_class"]["Pleural Effusion"]["f1"] == pytest.approx(1.0)
    assert "rule-based" in out["labeler"]


def test_text_report_metrics_keys():
    out = text_report_metrics(["heart normal ."], ["heart normal ."])
    assert {"bleu_1", "bleu_4", "rouge_l", "meteor", "n"} <= set(out)
