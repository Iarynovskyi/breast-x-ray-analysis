"""Парне порівняння двох ранів на тих самих знімках val: `mediscan compare RUN_A RUN_B`.

Δ = AUROC(A) − AUROC(B): A — кандидат, B — база. Bootstrap по пацієнтах (subject_id) з тими самими
індексами для обох ранів (парний), тож корельованість помилок двох моделей на тих самих знімках
врахована — CI вужчий і чесніший, ніж «чи перетинаються два окремі CI».
Вхід — <run_dir>/predictions_val.npz обох ранів (mediscan predict --run RUN --split val).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mediscan.constants import LABELS, NON_PATHOLOGY, UKR_LABELS
from mediscan.utils.logging import get_logger

log = get_logger(__name__)


class IncomparableRuns(ValueError):
    """Рани не можна порівнювати парно (різний спліт або набір знімків)."""


def load_run_predictions(run: str, split: str = "val") -> tuple[Path, dict]:
    from mediscan.evaluation.predict import load_predictions
    from mediscan.models.registry import find_run_dir

    run_dir = Path(find_run_dir(run))
    p = run_dir / f"predictions_{split}.npz"
    if not p.exists():
        raise FileNotFoundError(f"Немає {p}. Спершу: mediscan predict --run {run_dir.name} --split {split}")
    return run_dir, load_predictions(p)


def split_md5_of(run_dir: Path, preds: dict, split: str = "val") -> str | None:
    """md5 strict_<split>.csv, на якому пораховано передбачення: meta npz, інакше metrics.json/champion.json рану."""
    from mediscan.models.registry import run_split_md5

    meta = preds.get("meta") or {}
    if meta.get("split_md5"):
        return meta["split_md5"]
    return (run_split_md5(str(run_dir)) or {}).get(f"strict_{split}.csv")


def align_predictions(pa: dict, pb: dict, names: tuple[str, str] = ("A", "B")) -> dict[str, np.ndarray]:
    """Вирівнює B під порядок A за dicom_id. Падає з ясною помилкою, якщо набори знімків різні."""
    if "dicom_id" not in pa or "dicom_id" not in pb:
        if len(pa["labels"]) != len(pb["labels"]) or not np.array_equal(pa["labels"], pb["labels"]):
            raise IncomparableRuns(
                f"У predictions_val.npz {names[0]}/{names[1]} немає dicom_id, а мітки різні: перерахуй mediscan predict"
            )
        log.warning("Немає dicom_id — порівнюю за порядком рядків (мітки збігаються)")
        order = np.arange(len(pb["labels"]))
    else:
        ida, idb = np.asarray(pa["dicom_id"]).astype(str), np.asarray(pb["dicom_id"]).astype(str)
        if np.array_equal(ida, idb):
            order = np.arange(len(idb))
        else:
            sa, sb = set(ida), set(idb)
            if sa != sb or len(sa) != len(ida) or len(sb) != len(idb):
                raise IncomparableRuns(
                    f"Різні набори знімків: {names[0]} {len(ida)}, {names[1]} {len(idb)}, спільних {len(sa & sb)}. "
                    "Порівнювати можна лише передбачення на тому самому strict_val.csv."
                )
            pos = {d: i for i, d in enumerate(idb)}
            order = np.array([pos[d] for d in ida])
            log.info("Порядок dicom_id відрізняється — вирівняно %s під %s", names[1], names[0])
    yb = pb["labels"][order]
    if not np.array_equal(pa["labels"], yb):
        raise IncomparableRuns("Після вирівнювання за dicom_id мітки не збігаються (різні версії міток?)")
    groups = pa.get("subject_id")
    if groups is None:
        raise IncomparableRuns("Немає subject_id у predictions_val.npz — bootstrap по пацієнтах неможливий")
    out = {"labels": pa["labels"], "groups": np.asarray(groups), "order_b": order}
    if "study_id" in pa:
        out["study_id"] = np.asarray(pa["study_id"])
    for k in ("probs", "probs_raw", "logits"):
        if k in pa and k in pb:
            out[f"{k}_a"], out[f"{k}_b"] = pa[k], pb[k][order]
    return out


def compare_predictions(
    pa: dict,
    pb: dict,
    n_boot: int = 2000,
    seed: int = 42,
    names: tuple[str, str] = ("A", "B"),
    consistent: bool = True,
) -> dict[str, Any]:
    """consistent=True: ще парний Δ на мітках без «порожнього батька» (macro_14_consistent), якщо є сирий chexpert."""
    from mediscan.evaluation.metrics import paired_bootstrap_delta

    al = align_predictions(pa, pb, names)
    # AUROC інваріантний до монотонного калібрування, тож беремо probs як є
    res = paired_bootstrap_delta(
        al["labels"],
        al["probs_a"],
        al["probs_b"],
        list(LABELS),
        al["groups"],
        n_boot=n_boot,
        seed=seed,
        exclude_sets={"12": NON_PATHOLOGY},
    )
    res["run_a"], res["run_b"] = names
    if consistent and "study_id" in al:
        from mediscan.data.hierarchy import consistent_labels, load_raw_parents

        try:
            yc = consistent_labels(al["labels"], al["groups"], al["study_id"], load_raw_parents())
        except (FileNotFoundError, OSError) as e:
            log.warning("consistent-порівняння пропущено: %s", e)
        else:
            rc = paired_bootstrap_delta(
                yc,
                al["probs_a"],
                al["probs_b"],
                list(LABELS),
                al["groups"],
                n_boot=n_boot,
                seed=seed,
                exclude_sets={"12": NON_PATHOLOGY},
            )
            res["consistent"] = {"macro_14": rc["macro_14"], "macro_12": rc["macro_12"], "per_class": rc["per_class"]}
    return res


def compare_runs(run_a: str, run_b: str, n_boot: int = 2000, seed: int = 42, domains: bool = True) -> dict[str, Any]:
    da, pa = load_run_predictions(run_a)
    db, pb = load_run_predictions(run_b)
    ma, mb = split_md5_of(da, pa), split_md5_of(db, pb)
    if ma and mb and ma != mb:
        raise IncomparableRuns(
            f"Різний strict_val.csv: {da.name} md5 {ma[:8]}…, {db.name} md5 {mb[:8]}…. Парне порівняння некоректне."
        )
    if not (ma and mb):
        log.warning("md5 спліту відомий не для обох ранів — покладаюсь на перевірку dicom_id")
    res = compare_predictions(pa, pb, n_boot=n_boot, seed=seed, names=(da.name, db.name))
    res["split_md5_val"] = ma or mb
    if domains:
        res["generalization"] = generalization_block(run_a, run_b, da, db, n_boot=min(n_boot, 1000), seed=seed)
    return res


def generalization_block(run_a: str, run_b: str, da: Path, db: Path, n_boot: int = 1000, seed: int = 42) -> dict:
    """Домени CheXpert (парний Δ з кешів eval-domains) і середнє падіння стійкості (robustness.json) обох ранів."""
    from mediscan.evaluation.domains import compare_domains
    from mediscan.evaluation.robustness import load_robustness

    try:
        dom = compare_domains(run_a, run_b, n_boot=n_boot, seed=seed)
    except (FileNotFoundError, ValueError) as e:
        log.warning("порівняння доменів пропущено: %s", e)
        dom = {}
    ra, rb = load_robustness(da), load_robustness(db)
    return {
        "domains": dom,
        "robust_mean_drop": {
            "a": ra.get("mean_drop") if ra else None,
            "b": rb.get("mean_drop") if rb else None,
        },
    }


def _fmt(v, nd=4, sign=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "н/д"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def _fmt_ci(ci, nd=4):
    return "н/д" if not ci or ci[0] is None else f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def format_comparison(res: dict) -> str:
    """Таблиця для консолі: A, B, Δ, 95% CI, p(Δ ≤ 0)."""
    head = f"{'':<30}{'A':>8}{'B':>8}{'Δ A−B':>9}  {'95% CI':<20}{'p(Δ≤0)':>8}"
    lines = [
        f"A = {res['run_a']}",
        f"B = {res['run_b']}",
        f"Парний bootstrap: {res['n_boot']} ресемплів по {res['n_patients']} пацієнтах ({res['n_images']} знімків val)",
        "",
        head,
        "-" * len(head),
    ]

    def row(label, b):
        return (
            f"{label:<30}{_fmt(b['a']):>8}{_fmt(b['b']):>8}{_fmt(b['delta'], sign=True):>9}  "
            f"{_fmt_ci(b['ci']):<20}{_fmt(b['p_one_sided'], 3):>8}"
        )

    lines.append(row("Macro-14", res["macro_14"]))
    lines.append(row("Core-12", res["macro_12"]))
    if res.get("consistent"):
        lines.append(row("Macro-14 consistent*", res["consistent"]["macro_14"]))
        lines.append(row("Core-12 consistent*", res["consistent"]["macro_12"]))
    lines.append("-" * len(head))
    for n, b in res["per_class"].items():
        lines.append(row(UKR_LABELS.get(n, n), b))
    m = res["macro_14"]
    lo, hi = m["ci"]
    if lo is not None:
        verdict = (
            "A значуще краща (CI вище 0)"
            if lo > 0
            else ("A значуще гірша (CI нижче 0)" if hi < 0 else "різниця статистично не підтверджена (CI містить 0)")
        )
        lines += ["", f"Висновок (macro-14): {verdict}."]
    if res.get("consistent"):
        lines.append("* consistent: на val замасковано «порожнього батька при позитивній дитині» (data/hierarchy.py)")
    gen = res.get("generalization")
    if gen:
        lines += ["", "Узагальнення (mediscan eval-domains / robustness):"]
        titles = {"chexpert_val": "CheXpert val (лейблер)", "chexpert_valid_radiologist": "CheXpert valid (радіологи)"}
        for d, t in titles.items():
            b = (gen.get("domains") or {}).get(d)
            if b:
                lines.append(row(f"{t} ({len(b['valid_classes'])} кл.)", b["macro"]))
            else:
                lines.append(f"{t:<30}н/д (спершу mediscan eval-domains --run для обох)")
        rd = gen.get("robust_mean_drop") or {}
        a_, b_ = rd.get("a"), rd.get("b")
        if a_ is not None or b_ is not None:
            diff = None if a_ is None or b_ is None else a_ - b_
            lines.append(
                f"{'Сер. падіння robustness':<30}{_fmt(a_):>8}{_fmt(b_):>8}{_fmt(diff, sign=True):>9}  "
                "(менше = стійкіше; без CI)"
            )
        else:
            lines.append(f"{'Сер. падіння robustness':<30}н/д (спершу mediscan robustness --run для обох)")
    return "\n".join(lines)


def comparison_summary(res: dict) -> dict:
    """Стисла версія для звіту / JSON у report_data."""
    better = [n for n, b in res["per_class"].items() if b["ci"][0] is not None and b["ci"][0] > 0]
    worse = [n for n, b in res["per_class"].items() if b["ci"][1] is not None and b["ci"][1] < 0]
    return {
        "run_a": res["run_a"],
        "run_b": res["run_b"],
        "n_boot": res["n_boot"],
        "macro_14": res["macro_14"],
        "macro_12": res["macro_12"],
        "consistent": {k: v for k, v in (res.get("consistent") or {}).items() if k != "per_class"} or None,
        "significantly_better": better,
        "significantly_worse": worse,
    }
