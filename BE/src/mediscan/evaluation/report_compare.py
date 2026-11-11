"""Парне порівняння двох декодерів звітів на тих самих знімках (03.11.2026).

`eval-nlp` пише поруч з nlp_metrics*.json файл nlp_samples*.csv.gz. У ньому для кожного знімка:
- ключі (jpg_path, subject_id, study_id);
- згенерований текст (hyp), тобто вихід моделі, а не текст MIMIC;
- коди CheXbert гіпотези й референсу (hyp_*/ref_*, 0 blank, 1 pos, 2 neg, 3 uncertain);
- поприкладні RadGraph F1 і BERTScore F1.
Файл лежить у runs/ і не комітиться: у ньому похідні мітки референсів MIMIC.

`paired_bootstrap_reports` ресемплить ПАЦІЄНТІВ (ті самі індекси для обох моделей). Для кожної метрики
повертає точкову Δ = A − B, 95% CI і одностороннє p (частка ресемплів з Δ ≤ 0, H1: A краща).
micro/macro F1 рахуються з сум TP/FP/FN по класах (як sklearn, zero_division=0), RadGraph і BERTScore —
як середнє поприкладних F1 (так само, як у пакетах).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mediscan.constants import LABELS
from mediscan.evaluation.metrics import _ci, patient_bootstrap_indices

KEYS = ("jpg_path", "subject_id", "study_id")
FIVE = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")
SCALARS = ("radgraph_simple", "radgraph_partial", "radgraph_complete", "bertscore_f1")


def _col(prefix: str, label: str) -> str:
    return f"{prefix}_{label.replace(' ', '_')}"


def write_samples(path: Path, df: pd.DataFrame, hyps: list[str], per_sample: dict[str, Any]) -> Path:
    out = pd.DataFrame({k: df[k].to_numpy() for k in KEYS if k in df.columns})
    out["hyp"] = hyps
    for prefix in ("hyp", "ref"):
        codes = per_sample.get(f"{prefix}_codes")
        if codes is not None:
            for i, lab in enumerate(LABELS):
                out[_col(prefix, lab)] = np.asarray(codes)[:, i].astype(np.int8)
    for k in SCALARS:
        if k in per_sample:
            out[k] = per_sample[k]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, compression="gzip")
    return path


def load_samples(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip")


def _binary(df: pd.DataFrame, prefix: str, uncertain: str) -> np.ndarray:
    c = df[[_col(prefix, lab) for lab in LABELS]].to_numpy()
    pos = c == 1
    if uncertain == "positive":
        pos |= c == 3
    return pos


def _f1_from_counts(tp, fp, fn, cols) -> tuple[np.ndarray, np.ndarray]:
    """tp/fp/fn: [..., 14] -> (micro, macro) F1 по cols; zero_division=0 як у sklearn."""
    tp, fp, fn = tp[..., cols], fp[..., cols], fn[..., cols]
    d = 2 * tp.sum(-1) + fp.sum(-1) + fn.sum(-1)
    micro = np.divide(2 * tp.sum(-1), d, out=np.zeros_like(d, dtype=float), where=d > 0)
    dc = 2 * tp + fp + fn
    per = np.divide(2 * tp, dc, out=np.zeros_like(dc, dtype=float), where=dc > 0)
    return micro, per.mean(-1)


def _metrics(h: np.ndarray, r: np.ndarray, scal: dict[str, np.ndarray], idx=None) -> dict[str, float]:
    if idx is not None:
        h, r = h[idx], r[idx]
        scal = {k: v[idx] for k, v in scal.items()}
    tp = (h & r).sum(0).astype(float)
    fp = (h & ~r).sum(0).astype(float)
    fn = (~h & r).sum(0).astype(float)
    five = [LABELS.index(k) for k in FIVE]
    m14, M14 = _f1_from_counts(tp, fp, fn, list(range(len(LABELS))))
    m5, M5 = _f1_from_counts(tp, fp, fn, five)
    out = {"micro_f1_14": float(m14), "macro_f1_14": float(M14), "micro_f1_5": float(m5), "macro_f1_5": float(M5)}
    out.update({k: float(v.mean()) for k, v in scal.items()})
    return out


def paired_bootstrap_reports(
    a: pd.DataFrame,
    b: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    uncertain: str = "positive",
) -> dict[str, Any]:
    """Парний bootstrap Δ = metric(A) − metric(B) з ресемплінгом пацієнтів. A і B — nlp_samples на тих самих знімках."""
    if list(a["jpg_path"]) != list(b["jpg_path"]):
        raise ValueError("A і B оцінено на різних знімках або в різному порядку (порівняй однакові --section/--subset)")
    ref_a, ref_b = _binary(a, "ref", uncertain), _binary(b, "ref", uncertain)
    if not np.array_equal(ref_a, ref_b):
        raise ValueError("розмітки референсів різні: A і B оцінено з різною секцією")
    ha, hb = _binary(a, "hyp", uncertain), _binary(b, "hyp", uncertain)
    keys = [k for k in SCALARS if k in a.columns and k in b.columns]
    sa = {k: a[k].to_numpy(float) for k in keys}
    sb = {k: b[k].to_numpy(float) for k in keys}
    pa, pb = _metrics(ha, ref_a, sa), _metrics(hb, ref_a, sb)
    n_pat, it = patient_bootstrap_indices(a["subject_id"].to_numpy(), n_boot, seed)
    names = list(pa)
    d = np.zeros((n_boot, len(names)))
    for i, idx in enumerate(it):
        ma, mb = _metrics(ha, ref_a, sa, idx), _metrics(hb, ref_a, sb, idx)
        d[i] = [ma[k] - mb[k] for k in names]
    out: dict[str, Any] = {
        "n_images": len(a),
        "n_patients": int(n_pat),
        "n_boot": n_boot,
        "seed": seed,
        "alpha": alpha,
        "uncertain": uncertain,
        "metrics": {},
    }
    for j, k in enumerate(names):
        lo, hi = _ci(d[:, j], alpha)
        out["metrics"][k] = {
            "a": round(pa[k], 4),
            "b": round(pb[k], 4),
            "delta": round(pa[k] - pb[k], 4),
            "ci": [round(lo, 4), round(hi, 4)],
            "p_one_sided": round(float(np.mean(d[:, j] <= 0)), 4),
        }
    return out


def compare_runs(
    run_a: Path,
    run_b: Path,
    samples_name: str = "nlp_samples_findings.csv.gz",
    out_dir: Path | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    a, b = load_samples(Path(run_a) / samples_name), load_samples(Path(run_b) / samples_name)
    res = {
        "a": Path(run_a).name,
        "b": Path(run_b).name,
        "samples": samples_name,
        "uncertain_positive": paired_bootstrap_reports(a, b, n_boot, seed, uncertain="positive"),
        "uncertain_negative": paired_bootstrap_reports(a, b, n_boot, seed, uncertain="negative"),
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = samples_name.replace("nlp_samples", "").replace(".csv.gz", "")
        f = out_dir / f"{Path(run_a).name}__vs__{Path(run_b).name}{stem}.json"
        f.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        res["saved_to"] = str(f)
    return res


def format_compare(res: dict[str, Any]) -> list[str]:
    lines = [f"A = {res['a']}", f"B = {res['b']}"]
    for unc in ("uncertain_positive", "uncertain_negative"):
        r = res[unc]
        lines.append(f"[{unc}] {r['n_images']} знімків, {r['n_patients']} пацієнтів, {r['n_boot']} ресемплів")
        for k, m in r["metrics"].items():
            lines.append(
                f"  {k:<18} A {m['a']:.4f}  B {m['b']:.4f}  Δ {m['delta']:+.4f} "
                f"[{m['ci'][0]:+.4f}, {m['ci'][1]:+.4f}]  p {m['p_one_sided']:.3f}"
            )
    return lines
