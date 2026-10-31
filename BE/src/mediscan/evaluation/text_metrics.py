"""Метрики якості згенерованих звітів (CLAUDE.md, розділ 8.9).

- BLEU-1..4 (корпусний, brevity penalty, згладжування Chen&Cherry method1) — без зовнішніх залежностей;
- ROUGE-L (F-міра на найдовшій спільній підпослідовності);
- METEOR — лише якщо встановлено nltk з WordNet (інакше None, без завантажень з мережі);
- клінічна узгодженість: мітки CheXpert, витягнуті з тексту ПРОСТИМ rule-based розмітником
  (ключові слова + заперечення + невизначеність), порівняні з мітками-еталоном або з рішеннями CV.
  Це наближення справжнього CheXpert labeler (NegBio): у дипломі так і називати.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from mediscan.constants import LABELS

# ---------------------------------------------------------------- BLEU / ROUGE / METEOR


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[.,]", text.lower())


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(references: list[str], hypotheses: list[str], max_n: int = 4) -> dict[str, float]:
    """BLEU-1..max_n на корпусі (одне посилання на гіпотезу)."""
    clipped = [0] * max_n
    total = [0] * max_n
    ref_len = hyp_len = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        r, h = _tok(ref), _tok(hyp)
        ref_len += len(r)
        hyp_len += len(h)
        for n in range(1, max_n + 1):
            hn, rn = _ngrams(h, n), _ngrams(r, n)
            clipped[n - 1] += sum(min(c, rn[g]) for g, c in hn.items())
            total[n - 1] += max(len(h) - n + 1, 0)
    bp = 1.0 if hyp_len > ref_len else (math.exp(1 - ref_len / hyp_len) if hyp_len else 0.0)
    out = {}
    for n in range(1, max_n + 1):
        logs = []
        for k in range(n):
            num, den = clipped[k], total[k]
            if den == 0:
                logs.append(-math.inf)
                continue
            logs.append(math.log((num if num > 0 else 0.1) / den))  # method1: 0 -> eps
        out[f"bleu_{n}"] = bp * math.exp(sum(logs) / n) if all(math.isfinite(x) for x in logs) else 0.0
    return out


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(references: list[str], hypotheses: list[str], beta: float = 1.2) -> float:
    scores = []
    for ref, hyp in zip(references, hypotheses, strict=True):
        r, h = _tok(ref), _tok(hyp)
        if not r or not h:
            scores.append(0.0)
            continue
        lcs = _lcs(r, h)
        p, rc = lcs / len(h), lcs / len(r)
        scores.append(0.0 if lcs == 0 else (1 + beta**2) * p * rc / (rc + beta**2 * p))
    return sum(scores) / len(scores) if scores else 0.0


def meteor(references: list[str], hypotheses: list[str]) -> float | None:
    try:
        from nltk.translate.meteor_score import meteor_score

        vals = [meteor_score([_tok(r)], _tok(h)) for r, h in zip(references, hypotheses, strict=True)]
        return sum(vals) / len(vals) if vals else None
    except Exception:  # немає nltk або WordNet — не качаємо з мережі
        return None


# ---------------------------------------------------------------- rule-based розмітник звітів
PATTERNS: dict[str, list[str]] = {
    "Atelectasis": [r"atelecta"],
    "Cardiomegaly": [
        r"cardiomegaly",
        r"(heart|cardiac)( size| silhouette)? (is |appears )?(enlarged|large)",
        r"enlarged (heart|cardiac)",
    ],
    "Consolidation": [r"consolidat"],
    "Edema": [r"edema", r"(vascular|pulmonary) congestion", r"chf\b"],
    "Enlarged Cardiomediastinum": [r"(widen|enlarg)\w* (cardio)?mediastin", r"mediastin\w* widen"],
    "Fracture": [r"fractur"],
    "Lung Lesion": [r"nodul", r"mass\b", r"lesion"],
    "Lung Opacity": [r"opacit", r"infiltrat", r"haziness"],
    "Pleural Effusion": [r"effusion"],
    "Pleural Other": [r"pleural thicken", r"fibrothorax"],
    "Pneumonia": [r"pneumonia"],
    "Pneumothorax": [r"pneumothora"],
    "Support Devices": [r"\b(tube|line|catheter|pacemaker|pacer|clip|wire|stent|port|device)s?\b"],
}
NEGATION = re.compile(r"\b(no|not|without|negative for|free of|clear of|resolved|absence of|rather than)\b")
UNCERTAIN = re.compile(
    r"\b(may|might|possibl|cannot be (excluded|ruled out)|could|questionable|suggest|likely|"
    r"versus|vs|concern for|not excluded)\w*"
)


def _clause_value(s: str, pats: list[str]) -> float:
    """Один фрагмент (уже в нижньому регістрі): 1 — стверджено, -1 — невизначено, 0 — заперечено / не згадано.

    Перший збіг без заперечення у вікні 60 символів перед ним вирішує: -1, якщо у фрагменті є маркер
    невизначеності, інакше 1.
    """
    for p in pats:
        m = re.search(p, s)
        if not m:
            continue
        if NEGATION.search(s[max(0, m.start() - 60) : m.start()]):
            continue
        return -1.0 if UNCERTAIN.search(s) else 1.0
    return 0.0


def mention_labels(text: str) -> dict[str, float]:
    """Згадки 13 класів із PATTERNS (без No Finding): 1, якщо хоч один фрагмент стверджує; інакше -1, якщо хоч
    один невизначений; інакше 0. Фрагменти — по «.», «;» і новому рядку (як у label_report)."""
    clauses = [s.strip() for s in re.split(r"[.\n;]", text.lower()) if s.strip()]
    out: dict[str, float] = {}
    for name, pats in PATTERNS.items():
        vals = [_clause_value(s, pats) for s in clauses]
        out[name] = 1.0 if 1.0 in vals else (-1.0 if -1.0 in vals else 0.0)
    return out


def label_report(text: str) -> dict[str, float]:
    """Мітки 13 патологій + No Finding з тексту: 1 / 0 (заперечено або не згадано) / -1 (невизначено)."""
    out = mention_labels(text)
    pathologies = [k for k in LABELS if k not in ("No Finding", "Support Devices")]
    out["No Finding"] = 1.0 if all(out[k] == 0.0 for k in pathologies) else 0.0
    return {k: out[k] for k in LABELS}


def clinical_consistency(texts: list[str], reference_labels) -> dict:
    """Збіг міток із тексту з еталоном (масив N x 14 з 1/0/-1; -1 в еталоні маскується).

    Повертає per-class precision/recall/F1 позитивів і macro-F1 (класи, де в еталоні є позитиви).
    """
    import numpy as np

    pred = np.array([[1.0 if label_report(t)[k] == 1.0 else 0.0 for k in LABELS] for t in texts])
    ref = np.asarray(reference_labels, dtype=float)
    per = {}
    f1s = []
    for i, k in enumerate(LABELS):
        m = ref[:, i] != -1
        y, p = ref[m, i] == 1, pred[m, i] == 1
        tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[k] = {"precision": prec, "recall": rec, "f1": f1, "support": int(y.sum())}
        if y.sum():
            f1s.append(f1)
    return {
        "per_class": per,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "labeler": "rule-based (keywords + negation/uncertainty), not the official CheXpert labeler",
    }


def text_report_metrics(references: list[str], hypotheses: list[str]) -> dict:
    out = corpus_bleu(references, hypotheses)
    out["rouge_l"] = rouge_l(references, hypotheses)
    out["meteor"] = meteor(references, hypotheses)
    out["n"] = len(hypotheses)
    return out
