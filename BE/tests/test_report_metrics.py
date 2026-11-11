"""Метрики звітів як у літературі (02.11): CheXbert F1, RadGraph F1, BERTScore; секції й підмножини eval-nlp.

CPU. Моделі (CheXbert, RadGraph) — лише якщо ваги вже в локальному кеші Hugging Face (тести нічого не качають).
Тексти — синтетичні речення, не MIMIC.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mediscan.constants import LABELS
from mediscan.evaluation.report_metrics import (
    FIVE,
    NEG,
    POS,
    UNC,
    binarize,
    chexbert_f1,
    format_literature,
    parse_metrics,
)

HYPS = [
    "Small left pleural effusion. No pneumothorax.",
    "The heart is enlarged. Mild pulmonary edema.",
    "No acute cardiopulmonary process.",
    "",
]
REFS = [
    "Left pleural effusion is small. There is no pneumothorax.",
    "Cardiomegaly with mild edema.",
    "Possible right lower lobe pneumonia.",
    "Right chest tube in place.",
]


def _cached(filename):
    try:
        from huggingface_hub import try_to_load_from_cache

        p = try_to_load_from_cache("StanfordAIMI/RRG_scorers", filename)
        return isinstance(p, str)
    except Exception:
        return False


def test_binarize_and_f1_math():
    ref = np.zeros((4, 14), np.int8)
    hyp = np.zeros((4, 14), np.int8)
    e, a = LABELS.index("Edema"), LABELS.index("Atelectasis")
    ref[0, e], hyp[0, e] = POS, POS  # TP
    ref[1, e], hyp[1, e] = UNC, POS  # TP лише якщо невизначене = позитив
    ref[2, a], hyp[2, a] = NEG, UNC  # FP лише якщо невизначене = позитив
    assert binarize(ref, "positive")[1, e] == 1 and binarize(ref, "negative")[1, e] == 0
    with pytest.raises(ValueError):
        binarize(ref, "maybe")
    r = chexbert_f1(hyp, ref)
    up, un = r["uncertain_positive"], r["uncertain_negative"]
    # positive: TP 2, FP 1 (Atelectasis) -> micro F1 = 2*2 / (2*2 + 1) = 0.8
    assert up["micro_f1_14"] == pytest.approx(0.8) and up["micro_f1_5"] == pytest.approx(0.8)
    # negative: hyp Edema [1,1,0,0], ref [1,0,0,0] -> TP 1, FP 1 -> 2/3
    assert un["micro_f1_14"] == pytest.approx(2 / 3, abs=1e-4)
    assert set(FIVE) <= set(up["per_class_f1"]) and up["per_class_f1"]["Edema"] == 1.0


def test_parse_metrics():
    assert parse_metrics("all") == ("chexbert", "radgraph", "bertscore")
    assert parse_metrics("none") == () and parse_metrics("chexbert") == ("chexbert",)
    with pytest.raises(ValueError):
        parse_metrics("bleu")


def test_literature_reports_errors_instead_of_failing(monkeypatch):
    import mediscan.evaluation.report_metrics as rm

    def boom(*a, **k):
        raise ImportError("no package")

    monkeypatch.setattr(rm, "radgraph_f1", boom)
    res = rm.literature_metrics(REFS, HYPS, "cpu", metrics=("radgraph",))
    assert "error" in res["radgraph"] and "н/д" in format_literature(res)[0]


@pytest.mark.skipif(not _cached("chexbert.pth"), reason="ваг CheXbert немає в кеші HF")
def test_chexbert_batched_equals_single(tmp_path):
    pytest.importorskip("f1chexbert")
    from mediscan.evaluation.report_metrics import CheXbertLabeler, cached_codes, literature_metrics

    lab = CheXbertLabeler("cpu")
    batch = lab.codes(HYPS + REFS, batch_size=3)
    single = np.concatenate([lab.codes([t]) for t in HYPS + REFS])
    assert np.array_equal(batch, single)  # паддінг + маска не змінюють розмітку
    eff, ptx = LABELS.index("Pleural Effusion"), LABELS.index("Pneumothorax")
    assert batch[0, eff] == POS and batch[0, ptx] == NEG
    c1 = cached_codes(lab, REFS, tmp_path)
    assert len(list(tmp_path.glob("chexbert_*.npy"))) == 1 and np.array_equal(c1, cached_codes(lab, REFS, tmp_path))
    res = literature_metrics(REFS, HYPS, "cpu", metrics=("chexbert",), labeler=lab)
    assert 0 <= res["chexbert"]["uncertain_positive"]["micro_f1_14"] <= 1


def _radgraph_cached():
    try:
        from radgraph.radgraph import CACHE_DIR
    except Exception:
        return False
    d = Path(CACHE_DIR) / "radgraph"
    return d.is_dir() and any(d.iterdir())


@pytest.mark.skipif(not _radgraph_cached(), reason="ваг RadGraph немає в кеші пакета radgraph")
def test_radgraph_runs_on_cpu():
    pytest.importorskip("radgraph")
    from mediscan.evaluation.report_metrics import radgraph_f1

    r = radgraph_f1(REFS[:3], HYPS[:3], "cpu")
    assert 0 < r["partial"] <= 1 and set(r) >= {"simple", "partial", "complete"}
    same = radgraph_f1(REFS[:1], REFS[:1], "cpu")
    assert same["complete"] == pytest.approx(1.0)


def test_select_section_and_subset(tmp_path):
    from mediscan.config import PathsConfig
    from mediscan.paths import get_paths
    from mediscan.training.nlp_trainer import select_section, select_subset

    df = pd.DataFrame(
        {
            "jpg_path": ["a.jpg", "b.jpg", "c.jpg"],
            "findings": ["Lungs clear.", "", None],
            "impression": ["No acute process.", "Edema.", "Effusion."],
            "full_report": ["Lungs clear. No acute process.", "Edema.", "Effusion."],
        }
    )
    assert select_section(df, "both")["target"].tolist() == df["full_report"].tolist()
    f = select_section(df, "findings")
    assert f["jpg_path"].tolist() == ["a.jpg"] and f["target"].tolist() == ["Lungs clear."]
    assert len(select_section(df, "impression")) == 3
    with pytest.raises(ValueError):
        select_section(df, "history")
    paths = get_paths(PathsConfig(splits_root=str(tmp_path)), root=tmp_path)
    with pytest.raises(FileNotFoundError, match="official-split"):
        select_subset(df, paths, "val", "official_test")
    pd.DataFrame({"jpg_path": ["b.jpg"]}).to_csv(tmp_path / "strict_val_official_test.csv", index=False)
    assert select_subset(df, paths, "val", "official_test")["jpg_path"].tolist() == ["b.jpg"]
    assert select_subset(df, paths, "val", None) is df
