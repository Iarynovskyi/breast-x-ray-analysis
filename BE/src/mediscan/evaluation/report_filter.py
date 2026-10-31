"""Пост-обробка згенерованого звіту NLP (29.10): прибрати речення, що суперечать класифікатору.

Два фільтри, обидва — на рівні цілих речень (`models.captioner.split_sentences`):
- `comparison` (api.strip_comparisons): порівняння з попереднім знімком і речення з анонімізованим «___»;
- `inconsistent` (api.report_consistency): речення СТВЕРДЖУЄ клас (rule-based розмітник
  `evaluation.text_metrics.mention_labels`, той самий, що рахує клінічну узгодженість; з урахуванням заперечень
  і невизначеності), а класифікатор дав цьому класу level = "unlikely". Заперечення («no pneumothorax») і
  невизначені згадки («possible pneumonia») не чіпаються (невизначені — лише з drop_uncertain=True).

Речення з кількома класами прибирається цілком, якщо хоч один стверджений клас — unlikely.
Кожне прибране речення повертається з причиною і класами (поле removed_sentences у відповіді API).
"""

from __future__ import annotations

from typing import Any

from mediscan.evaluation.text_metrics import mention_labels
from mediscan.models.captioner import is_comparison_sentence, split_sentences

REASONS = ("comparison", "inconsistent")


def inconsistent_classes(sentence: str, levels: dict[str, str | None], drop_uncertain: bool = False) -> list[str]:
    """Класи, які речення стверджує (або, з drop_uncertain, згадує невизначено), а класифікатор вважає unlikely."""
    bad = (1.0, -1.0) if drop_uncertain else (1.0,)
    return [k for k, v in mention_labels(sentence).items() if v in bad and levels.get(k) == "unlikely"]


def postprocess_report(
    text: str,
    levels: dict[str, str | None] | None = None,
    strip_comparisons: bool = False,
    consistency: bool = False,
    drop_uncertain: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """-> (звіт без прибраних речень, [{sentence, reason, classes}]). Може повернути порожній звіт.

    consistency без levels (немає наборів порогів f1/spec90) нічого не робить.
    """
    kept: list[str] = []
    removed: list[dict[str, Any]] = []
    use_consistency = consistency and bool(levels) and any(v is not None for v in levels.values())
    for s in split_sentences(text):
        if strip_comparisons and is_comparison_sentence(s):
            removed.append({"sentence": s, "reason": "comparison", "classes": []})
            continue
        bad = inconsistent_classes(s, levels, drop_uncertain) if use_consistency else []
        if bad:
            removed.append({"sentence": s, "reason": "inconsistent", "classes": bad})
            continue
        kept.append(s)
    return "\n".join(kept), removed


# ---------------------------------------------------------------- оцінка на спліті (eval-nlp --consistency)
VARIANTS = {  # (strip_comparisons, consistency, drop_uncertain)
    "none": (False, False, False),
    "comparisons": (True, False, False),
    "consistency": (False, True, False),
    "consistency+uncertain": (False, True, True),  # ще й невизначені згадки unlikely-класів (не в API)
    "comparisons+consistency": (True, True, False),  # як в API за дефолтом
}


def split_levels(cv_run_dir, jpg_paths: list[str], split: str = "val", active: str = "f1") -> list[dict[str, str]]:
    """Рівні класифікатора (як в API) для знімків NLP-спліту: логіти з <cv_run>/predictions_<split>.npz,
    калібрування рану, пороги thresholds_f1.json + thresholds_spec90.json рану. GPU не потрібна."""
    import json
    from pathlib import Path

    import numpy as np

    from mediscan.constants import LABELS
    from mediscan.evaluation.calibration import apply_calibration, load_run_calibration
    from mediscan.evaluation.thresholds import LEVELS, decision_matrix, level_matrix

    run_dir = Path(cv_run_dir)
    sets = {}
    for m, fname in (("youden", "thresholds.json"), ("f1", "thresholds_f1.json"), ("spec90", "thresholds_spec90.json")):
        f = run_dir / fname
        if f.exists():
            sets[m] = json.loads(f.read_text(encoding="utf-8"))
    if not {"f1", "spec90"} <= set(sets):
        raise FileNotFoundError(f"{run_dir.name}: немає thresholds_f1/spec90.json (mediscan thresholds --method all)")
    npz = run_dir / f"predictions_{split}.npz"
    if not npz.exists():
        raise FileNotFoundError(f"{npz} немає: mediscan predict --run {run_dir.name} --split {split}")
    d = np.load(npz, allow_pickle=False)
    probs = apply_calibration(d["logits"], load_run_calibration(run_dir))
    index = {p: i for i, p in enumerate(d["jpg_path"].tolist())}
    missing = [p for p in jpg_paths if p not in index]
    if missing:
        raise KeyError(f"{len(missing)} знімків NLP-спліту немає в {npz.name} (напр. {missing[0]})")
    pr = probs[[index[p] for p in jpg_paths]]
    lev = level_matrix(pr, sets, list(LABELS), pred=decision_matrix(pr, sets.get(active, sets["f1"]), list(LABELS)))
    return [{k: LEVELS[int(v)] for k, v in zip(LABELS, row, strict=True)} for row in lev]


def evaluate_filters(
    hyps: list[str], refs: list[str], levels: list[dict[str, str]], chexpert_labels=None
) -> dict[str, dict[str, Any]]:
    """Метрики звітів для кожного варіанта фільтрів (VARIANTS): клінічна узгодженість (rule-based) з мітками
    CheXpert і з мітками референсного тексту, BLEU-4/ROUGE-L, частка порожніх звітів і прибраних речень,
    частка звітів зі ствердженням unlikely-класу (суперечність класифікатору)."""
    import numpy as np

    from mediscan.constants import LABELS
    from mediscan.evaluation.text_metrics import clinical_consistency, corpus_bleu, label_report, rouge_l

    ref_lab = np.array([[label_report(r)[k] for k in LABELS] for r in refs])
    n_sent = sum(len(split_sentences(h)) for h in hyps)
    out: dict[str, dict[str, Any]] = {}
    for name, (strip, cons, unc) in VARIANTS.items():
        texts, n_removed, by_reason = [], 0, dict.fromkeys(REASONS, 0)
        for h, lv in zip(hyps, levels, strict=True):
            t, rem = postprocess_report(h, lv, strip_comparisons=strip, consistency=cons, drop_uncertain=unc)
            texts.append(t)
            n_removed += len(rem)
            for r in rem:
                by_reason[r["reason"]] += 1
        contra = sum(
            any(inconsistent_classes(s, lv) for s in split_sentences(t)) for t, lv in zip(texts, levels, strict=True)
        )
        res: dict[str, Any] = {
            "empty_reports": round(sum(not t.strip() for t in texts) / len(texts), 4),
            "sentences_removed": round(n_removed / max(n_sent, 1), 4),
            "removed_by_reason": by_reason,
            "reports_with_contradiction": round(contra / len(texts), 4),
            "clinical_vs_reference_text": clinical_consistency(texts, ref_lab)["macro_f1"],
            "bleu_4": corpus_bleu(refs, texts)["bleu_4"],
            "rouge_l": rouge_l(refs, texts),
        }
        if chexpert_labels is not None:
            cc = clinical_consistency(texts, chexpert_labels)
            res["clinical_vs_chexpert_labels"] = cc["macro_f1"]
            # micro по позитивних твердженнях звіту (13 класів, -1 в еталоні маскується): яка частка тверджень
            # правильна (precision) і яку частку справжніх позитивів звіт називає (recall)
            ref = np.asarray(chexpert_labels, dtype=float)
            pred = np.array([[label_report(t)[k] == 1.0 for k in LABELS] for t in texts])
            cols = [i for i, k in enumerate(LABELS) if k != "No Finding"]
            known, pos = ref[:, cols] != -1, ref[:, cols] == 1
            claims = pred[:, cols] & known
            tp = int((claims & pos).sum())
            res["chexpert_micro_precision"] = round(tp / max(int(claims.sum()), 1), 4)
            res["chexpert_micro_recall"] = round(tp / max(int(pos.sum()), 1), 4)
            res["chexpert_claims_per_report"] = round(float(claims.sum(axis=1).mean()), 3)
            res["chexpert_per_class"] = {
                k: {m: round(v[m], 4) for m in ("precision", "recall", "f1")} | {"support": v["support"]}
                for k, v in cc["per_class"].items()
            }
        out[name] = res
    return out


def format_filters(res: dict[str, dict[str, Any]]) -> str:
    head = (
        f"{'фільтри':<26}{'F1 CheXpert':>12}{'F1 реф.текст':>13}{'BLEU-4':>8}{'ROUGE-L':>8}"
        f"{'порожніх':>9}{'прибрано реч.':>14}{'суперечать':>11}{'micro P':>9}{'micro R':>9}"
    )
    lines = [head, "-" * len(head)]
    for name, r in res.items():
        f1c = r.get("clinical_vs_chexpert_labels")
        lines.append(
            f"{name:<26}{(f'{f1c:.4f}' if f1c is not None else 'н/д'):>12}{r['clinical_vs_reference_text']:>13.4f}"
            f"{r['bleu_4']:>8.4f}{r['rouge_l']:>8.4f}{r['empty_reports']:>9.1%}{r['sentences_removed']:>14.1%}"
            f"{r['reports_with_contradiction']:>11.1%}"
            + "".join(
                f"{r[k]:>9.3f}" if r.get(k) is not None else f"{'н/д':>9}"
                for k in ("chexpert_micro_precision", "chexpert_micro_recall")
            )
        )
    return "\n".join(lines)
