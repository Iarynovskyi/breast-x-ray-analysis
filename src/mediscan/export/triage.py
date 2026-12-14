from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mediscan.constants import DEVICES, LABELS, NO_FINDING

TARGETS = (0.95, 0.98)
PREVALENCES = (0.10, 0.30, 0.50)
SCORES = ("one_minus_no_finding", "max_pathology")
PATHOLOGIES = tuple(n for n in LABELS if n != NO_FINDING and n not in DEVICES)


def triage_labels(labels: np.ndarray) -> np.ndarray:
    lab = np.asarray(labels, dtype=float)
    p = lab[:, [LABELS.index(n) for n in PATHOLOGIES]]
    nf = lab[:, LABELS.index(NO_FINDING)]
    abnormal = (p == 1).any(axis=1)
    normal = (nf == 1) & ~((p == 1) | (p == -1)).any(axis=1)
    out = np.full(len(lab), -1, dtype=np.int8)
    out[abnormal] = 1
    out[normal & ~abnormal] = 0
    return out


def triage_score(probs: np.ndarray, kind: str) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if kind == "one_minus_no_finding":
        return 1.0 - p[:, LABELS.index(NO_FINDING)]
    if kind == "max_pathology":
        return p[:, [LABELS.index(n) for n in PATHOLOGIES]].max(axis=1)
    raise ValueError(f"score: {SCORES}")


def threshold_for_sensitivity(scores_abnormal: np.ndarray, target: float) -> float:
    s = np.sort(np.asarray(scores_abnormal, dtype=np.float64))
    k = int(np.floor((1.0 - target) * len(s) + 1e-9))
    if k <= 0:
        return float(s[0] / 2) if s[0] > 0 else 0.0
    return float((s[k] + s[k - 1]) / 2) if s[k] > s[k - 1] else float(s[k])


def npv(sens: float, spec: float, prevalence: float) -> float:
    num = spec * (1 - prevalence)
    den = num + (1 - sens) * prevalence
    return float(num / den) if den > 0 else float("nan")


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


def operating_point(y: np.ndarray, score: np.ndarray, thr: float) -> dict[str, float]:
    m = y >= 0
    yy, ss = y[m], score[m]
    sens = float((ss[yy == 1] >= thr).mean())
    spec = float((ss[yy == 0] < thr).mean())
    out = {
        "sensitivity": sens,
        "specificity": spec,
        "deferred_share_all": float((score < thr).mean()),
        "deferred_share_labeled": float((ss < thr).mean()),
        "missed_abnormal": int(((ss < thr) & (yy == 1)).sum()),
        "deferred_normal": int(((ss < thr) & (yy == 0)).sum()),
        "npv_dataset": float((yy[ss < thr] == 0).mean()) if (ss < thr).any() else float("nan"),
    }
    for pi in PREVALENCES:
        out[f"npv_prev_{int(pi * 100)}"] = npv(sens, spec, pi)
    return out


def bootstrap_point(
    y: np.ndarray, score: np.ndarray, subjects: np.ndarray, thr: float, n_boot: int = 1000, seed: int = 42
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(subjects, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    keys = None
    vals: list[list[float]] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        yb, sb = y[idx], score[idx]
        if not ((yb == 1).any() and (yb == 0).any()):
            continue
        op = operating_point(yb, sb, thr)
        m = yb >= 0
        op["auroc"] = _auroc(yb[m], sb[m])
        keys = keys or list(op)
        vals.append([op[k] for k in keys])
    arr = np.array(vals)
    return {
        k: [float(np.nanpercentile(arr[:, j], 2.5)), float(np.nanpercentile(arr[:, j], 97.5))]
        for j, k in enumerate(keys or [])
    }


def _load_split(run_dir: Path, split: str, calibration) -> dict[str, np.ndarray]:
    from mediscan.evaluation.calibration import apply_calibration

    d = np.load(run_dir / f"predictions_{split}.npz", allow_pickle=False)
    return {
        "probs": apply_calibration(d["logits"], calibration),
        "labels": d["labels"],
        "subject_id": d["subject_id"],
    }


def compute_triage(
    run_dir: str | Path, calibration, splits=("val", "test"), n_boot: int = 1000, seed: int = 42
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    data = {s: _load_split(run_dir, s, calibration) for s in splits if (run_dir / f"predictions_{s}.npz").exists()}
    if "val" not in data:
        raise FileNotFoundError(f"{run_dir}/predictions_val.npz: потрібен для підбору порогів")
    res: dict[str, Any] = {"scores": {}}
    for kind in SCORES:
        per: dict[str, Any] = {"thresholds": {}, "splits": {}}
        v = data["val"]
        yv = triage_labels(v["labels"])
        sv = triage_score(v["probs"], kind)
        for t in TARGETS:
            per["thresholds"][f"sens_{round(t * 100)}"] = threshold_for_sensitivity(sv[yv == 1], t)
        for split, d in data.items():
            y = triage_labels(d["labels"])
            s = triage_score(d["probs"], kind)
            m = y >= 0
            info = {
                "n_images": len(y),
                "n_abnormal": int((y == 1).sum()),
                "n_normal": int((y == 0).sum()),
                "n_excluded": int((y == -1).sum()),
                "abnormal_share_labeled": float((y[m] == 1).mean()),
                "n_patients": len(np.unique(d["subject_id"])),
                "auroc": _auroc(y[m], s[m]),
                "points": {},
            }
            for key, thr in per["thresholds"].items():
                op = operating_point(y, s, thr)
                op["ci95"] = bootstrap_point(y, s, d["subject_id"], thr, n_boot=n_boot, seed=seed)
                info["points"][key] = op
            info["auroc_ci95"] = info["points"][next(iter(per["thresholds"]))]["ci95"].get("auroc")
            per["splits"][split] = info
        res["scores"][kind] = per
    best = max(SCORES, key=lambda k: res["scores"][k]["splits"]["val"]["auroc"])
    res["selected_score"] = best
    res["selection_rule"] = "більша AUROC норма vs аномальний на val (test на вибір не впливає)"
    return res


def bundle_triage(full: dict[str, Any], default_target: str = "sens_95") -> dict[str, Any]:
    kind = full["selected_score"]
    sel = full["scores"][kind]
    classes = [NO_FINDING] if kind == "one_minus_no_finding" else list(PATHOLOGIES)
    return {
        "score": {
            "kind": kind,
            "classes": classes,
            "formula": "1 - P(No Finding)" if kind == "one_minus_no_finding" else "max P(12 патологій)",
            "probabilities": "відкалібровані (calibration.json), як у відповіді API",
        },
        "rule": "deferrable = score < thresholds[target]: знімок можна відкласти (модель нічого не знайшла)",
        "thresholds": sel["thresholds"],
        "default_target": default_target,
        "labels": {
            "abnormal": "будь-яка з 12 патологій = 1 (No Finding і Support Devices не рахуються)",
            "normal": "No Finding = 1 і жодна з 12 патологій не 1 і не -1",
            "excluded": "решта (лише невизначені патології тощо): поза sens/spec, але в deferred_share_all",
        },
        "metrics": sel["splits"],
        "alternatives": {
            k: {
                "thresholds": v["thresholds"],
                "auroc": {s: v["splits"][s]["auroc"] for s in v["splits"]},
                **{
                    f"{s}_{p}": {
                        m: v["splits"][s]["points"][p][m] for m in ("sensitivity", "specificity", "deferred_share_all")
                    }
                    for s in v["splits"]
                    for p in v["thresholds"]
                },
            }
            for k, v in full["scores"].items()
            if k != kind
        },
        "selection_rule": full["selection_rule"],
        "npv_formula": "NPV = spec*(1-prev) / (spec*(1-prev) + (1-sens)*prev), prev: частка аномальних",
        "bootstrap": "95% CI, 1000 ресемплів пацієнтів (subject_id), seed 42, поріг фіксований",
        "note": (
            "У нашому MIMIC-сплітi ~92% знімків з мітками норма/аномальний є аномальними (вибірка зміщена харвестом), "
            "тож NPV на самому датасеті низький і частка відпущених мала. Режим має сенс у популяціях з більшою "
            "часткою здорових (скринінг, амбулаторія): див. npv_prev_10 / 30 / 50. Це допоміжне сортування черги, "
            "а не діагноз; відкладений знімок однаково має переглянути лікар."
        ),
    }
