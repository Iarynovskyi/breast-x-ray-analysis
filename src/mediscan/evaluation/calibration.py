from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mediscan.constants import LABELS
from mediscan.evaluation.metrics import expected_calibration_error
from mediscan.utils.logging import get_logger

log = get_logger(__name__)

METHODS = ("none", "global", "per_class", "platt")
TEMPERATURE_METHODS = ("global", "per_class")
T_MIN, T_MAX = 0.05, 20.0
A_MIN, A_MAX = 1.0 / T_MAX, 1.0 / T_MIN
B_MAX = 15.0
PLATT_L2 = 1e-3
_EPS = 1e-6
_BOUND_TOL = 0.01
METHOD_UK = {
    "none": "без калібрування",
    "global": "temperature scaling (спільна T)",
    "per_class": "temperature scaling (T по класах)",
    "platt": "Platt scaling (a, b по класах)",
}


def logits_from_probs(probs: np.ndarray, eps: float = _EPS) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def apply_affine(logits: np.ndarray, scale, bias, dtype=np.float32) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    return sigmoid(z * np.asarray(scale, dtype=np.float64) + np.asarray(bias, dtype=np.float64)).astype(dtype)


def apply_temperature(logits: np.ndarray, temperature) -> np.ndarray:
    if temperature is None:
        return sigmoid(np.asarray(logits, dtype=np.float64)).astype(np.float32)
    return apply_affine(logits, 1.0 / np.asarray(temperature, dtype=np.float64), 0.0)


def raw_logits(pr: dict) -> np.ndarray:
    if "logits" in pr:
        return pr["logits"].astype(np.float64)
    return logits_from_probs(pr.get("probs_raw", pr["probs"]))


def _nll(z: np.ndarray, y: np.ndarray, scale: float, bias: float = 0.0) -> float:
    s = z * scale + bias
    return float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))


def _fit_one(z: np.ndarray, y: np.ndarray) -> float:
    if len(y) == 0 or y.min() == y.max():
        return 1.0
    lo, hi = math.log(T_MIN), math.log(T_MAX)
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = _nll(z, y, 1 / math.exp(a)), _nll(z, y, 1 / math.exp(b))
    for _ in range(80):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = _nll(z, y, 1 / math.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = _nll(z, y, 1 / math.exp(b))
    return float(math.exp((lo + hi) / 2))


def _fit_platt_one(z: np.ndarray, y: np.ndarray, l2: float = PLATT_L2) -> tuple[float, float]:
    from scipy.optimize import minimize

    if len(y) == 0 or y.min() == y.max():
        return 1.0, 0.0
    z = z.astype(np.float64)
    y = y.astype(np.float64)
    n = len(y)

    def f(theta):
        alpha, b = theta
        a = math.exp(alpha)
        s = a * z + b
        loss = np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))) + l2 * ((a - 1) ** 2 + b**2)
        r = sigmoid(s) - y
        ga = float(r @ z) / n * a + l2 * 2 * (a - 1) * a
        gb = float(r.sum()) / n + l2 * 2 * b
        return float(loss), np.array([ga, gb])

    res = minimize(
        f,
        x0=np.array([0.0, 0.0]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(math.log(A_MIN), math.log(A_MAX)), (-B_MAX, B_MAX)],
    )
    return float(math.exp(res.x[0])), float(res.x[1])


def fit_temperature(logits: np.ndarray, labels: np.ndarray, method: str = "per_class") -> np.ndarray | None:
    if method not in METHODS:
        raise ValueError(f"temperature: {method!r}; доступні {METHODS}")
    if method == "none":
        return None
    if method == "platt":
        raise ValueError("platt не температура, використовуй fit_platt / fit_calibrator")
    logits, labels = np.asarray(logits, dtype=np.float64), np.asarray(labels)
    n_cls = logits.shape[1]
    if method == "global":
        m = labels != -1
        t = _fit_one(logits[m], labels[m].astype(np.float64))
        return np.full(n_cls, t)
    out = np.ones(n_cls)
    for c in range(n_cls):
        m = labels[:, c] != -1
        out[c] = _fit_one(logits[m, c], labels[m, c].astype(np.float64))
    return out


def fit_platt(logits: np.ndarray, labels: np.ndarray, l2: float = PLATT_L2) -> tuple[np.ndarray, np.ndarray]:
    logits, labels = np.asarray(logits, dtype=np.float64), np.asarray(labels)
    a, b = np.ones(logits.shape[1]), np.zeros(logits.shape[1])
    for c in range(logits.shape[1]):
        m = labels[:, c] != -1
        a[c], b[c] = _fit_platt_one(logits[m, c], labels[m, c], l2)
    return a, b


def _fit_affine(logits, labels, method) -> tuple[np.ndarray, np.ndarray] | None:
    if method not in METHODS:
        raise ValueError(f"калібрування: {method!r}; доступні {METHODS}")
    if method == "none":
        return None
    if method == "platt":
        return fit_platt(logits, labels)
    t = fit_temperature(logits, labels, method)
    return 1.0 / t, np.zeros_like(t)


def _named(vals, names) -> dict[str, float]:
    return {n: round(float(v), 5) for n, v in zip(names, vals, strict=True)}


def make_spec(method: str, scale: np.ndarray, bias: np.ndarray, label_names=LABELS) -> dict:
    names = list(label_names)
    if method == "platt":
        return {"method": "platt", "params": {"a": _named(scale, names), "b": _named(bias, names)}}
    return {"method": method, "params": {"temperature": _named(1.0 / np.asarray(scale), names)}}


def _vec(d, names, default: float) -> np.ndarray:
    if isinstance(d, dict):
        return np.array([float(d.get(n, default)) for n in names])
    if isinstance(d, int | float):
        return np.full(len(names), float(d))
    return np.asarray(d, dtype=np.float64)


def normalize_spec(obj: Any) -> dict | None:
    if obj is None:
        return None
    if isinstance(obj, int | float):
        return {"method": "global", "params": {"temperature": float(obj)}}
    if not isinstance(obj, dict):
        return {"method": "per_class", "params": {"temperature": dict(zip(LABELS, map(float, obj), strict=True))}}
    if "params" in obj:
        return (
            None
            if obj.get("method") in (None, "none") or not obj["params"]
            else {
                "method": obj["method"],
                "params": obj["params"],
            }
        )
    if "temperature" in obj:
        t = obj["temperature"]
        if t is None:
            return None
        if isinstance(t, list | tuple):
            t = dict(zip(LABELS, map(float, t), strict=True))
        return {
            "method": obj.get("temperature_method") or obj.get("method") or "per_class",
            "params": {"temperature": t},
        }
    if obj and all(isinstance(v, int | float) for v in obj.values()) and set(obj) <= set(LABELS):
        return {"method": "per_class", "params": {"temperature": obj}}
    return None


def spec_affine(spec, label_names=LABELS) -> tuple[np.ndarray, np.ndarray] | None:
    spec = normalize_spec(spec)
    if spec is None:
        return None
    names = list(label_names)
    p = spec["params"]
    if spec["method"] == "platt":
        return _vec(p.get("a", 1.0), names, 1.0), _vec(p.get("b", 0.0), names, 0.0)
    t = _vec(p["temperature"], names, 1.0)
    return 1.0 / t, np.zeros_like(t)


def apply_calibration(logits: np.ndarray, spec, label_names=LABELS, dtype=np.float32) -> np.ndarray:
    aff = spec_affine(spec, label_names)
    if aff is None:
        return sigmoid(np.asarray(logits, dtype=np.float64)).astype(dtype)
    return apply_affine(logits, *aff, dtype=dtype)


def temperature_vector(temp: dict | list | float | None, label_names=LABELS) -> np.ndarray | None:
    if temp is None:
        return None
    if isinstance(temp, dict):
        return np.array([float(temp.get(n, 1.0)) for n in label_names])
    if isinstance(temp, int | float):
        return np.full(len(label_names), float(temp))
    return np.asarray(temp, dtype=np.float64)


def param_strings(spec, label_names=LABELS) -> dict[str, str]:
    spec = normalize_spec(spec)
    if spec is None:
        return {}
    aff = spec_affine(spec, label_names)
    out = {}
    for i, n in enumerate(label_names):
        if spec["method"] == "platt":
            out[n] = f"a {aff[0][i]:.2f} · b {aff[1][i]:+.2f}"
        else:
            out[n] = f"T {1 / aff[0][i]:.3f}"
    return out


def boundary_warnings(spec, label_names=LABELS) -> list[str]:
    spec = normalize_spec(spec)
    if spec is None:
        return []
    aff = spec_affine(spec, label_names)
    out = []
    for i, n in enumerate(label_names):
        if spec["method"] == "platt":
            a, b = aff[0][i], aff[1][i]
            if a <= A_MIN * (1 + _BOUND_TOL) or a >= A_MAX * (1 - _BOUND_TOL):
                out.append(f"{n}: Platt a = {a:.3f} на межі [{A_MIN}, {A_MAX}]: логіти класу майже не несуть сигналу.")
            if abs(b) >= B_MAX * (1 - _BOUND_TOL):
                out.append(f"{n}: Platt b = {b:+.2f} на межі ±{B_MAX}.")
        else:
            t = 1 / aff[0][i]
            if t <= T_MIN * (1 + _BOUND_TOL) or t >= T_MAX * (1 - _BOUND_TOL):
                out.append(
                    f"{n}: T = {t:.2f} уперлася в межу [{T_MIN}, {T_MAX}]: ймовірності класу стиснуто до ~0.5; "
                    "температура не виправляє зсув, потрібен Platt (--method platt)."
                )
    return out


def _per_class(fn, labels, probs) -> np.ndarray:
    vals = []
    for c in range(labels.shape[1]):
        m = labels[:, c] != -1
        vals.append(fn(labels[m, c], probs[m, c]) if m.any() else np.nan)
    return np.array(vals, dtype=np.float64)


def _nll_per_class(labels, logits, aff) -> np.ndarray:
    n = labels.shape[1]
    scale, bias = (np.ones(n), np.zeros(n)) if aff is None else aff
    out = []
    for c in range(n):
        m = labels[:, c] != -1
        out.append(_nll(logits[m, c], labels[m, c].astype(float), scale[c], bias[c]))
    return np.array(out)


def crossfit_probs(
    logits: np.ndarray, labels: np.ndarray, groups: np.ndarray, method: str, folds: int = 2, seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    fold_of = dict(zip(uniq, rng.integers(0, folds, len(uniq)), strict=True))
    f = np.array([fold_of[g] for g in groups])
    out = np.zeros_like(logits, dtype=np.float32)
    for k in range(folds):
        test = f == k
        aff = _fit_affine(logits[~test], labels[~test], method)
        out[test] = apply_temperature(logits[test], None) if aff is None else apply_affine(logits[test], *aff)
    return out


def calibrate(
    logits: np.ndarray, labels: np.ndarray, groups: np.ndarray, method: str = "per_class", label_names=LABELS
) -> dict[str, Any]:
    logits = np.asarray(logits, dtype=np.float64)
    names = list(label_names)
    aff = _fit_affine(logits, labels, method)
    raw = apply_temperature(logits, None)
    cal = raw if aff is None else apply_affine(logits, *aff)
    oof = crossfit_probs(logits, labels, groups, method) if aff is not None else raw
    ece_b = _per_class(expected_calibration_error, labels, raw)
    ece_in = _per_class(expected_calibration_error, labels, cal)
    ece_cv = _per_class(expected_calibration_error, labels, oof)
    nll_b, nll_a = _nll_per_class(labels, logits, None), _nll_per_class(labels, logits, aff)
    spec = None if aff is None else make_spec(method, *aff, label_names=names)
    report = {
        "method": method,
        "params": None if spec is None else spec["params"],
        "temperature": None if spec is None or method == "platt" else spec["params"]["temperature"],
        "fitted_on": "val",
        "ece_before": {n: float(v) for n, v in zip(names, ece_b, strict=True)},
        "ece_after_insample": {n: float(v) for n, v in zip(names, ece_in, strict=True)},
        "ece_after_crossfit": {n: float(v) for n, v in zip(names, ece_cv, strict=True)},
        "nll_before": {n: float(v) for n, v in zip(names, nll_b, strict=True)},
        "nll_after": {n: float(v) for n, v in zip(names, nll_a, strict=True)},
        "mean": {
            "ece_before": float(np.nanmean(ece_b)),
            "ece_after_insample": float(np.nanmean(ece_in)),
            "ece_after_crossfit": float(np.nanmean(ece_cv)),
            "nll_before": float(np.nanmean(nll_b)),
            "nll_after": float(np.nanmean(nll_a)),
        },
        "note": "AUROC не змінюється (монотонне перетворення); пороги рахуються на відкаліброваних ймовірностях",
    }
    report["warnings"] = boundary_warnings(spec, names) if spec else []
    for w in report["warnings"]:
        log.warning("Калібрування: %s", w)
    return report


def load_run_calibration(run_dir: str | Path) -> dict | None:
    p = Path(run_dir) / "temperature.json"
    if not p.exists():
        return None
    return normalize_spec(json.loads(p.read_text(encoding="utf-8")))


def load_run_temperature(run_dir: str | Path) -> np.ndarray | None:
    spec = load_run_calibration(run_dir)
    if spec is None or spec["method"] == "platt":
        return None
    return temperature_vector(spec["params"]["temperature"])


def calibrate_run(run: str, method: str = "per_class") -> dict[str, Any]:
    import shutil
    from datetime import datetime

    from mediscan.evaluation.predict import load_predictions, save_predictions
    from mediscan.evaluation.thresholds import compute_thresholds, operating_points
    from mediscan.models import registry

    if method == "none":
        raise ValueError("method=none нічого не калібрує")
    if method not in METHODS:
        raise ValueError(f"method: {method!r}; доступні {METHODS[1:]}")
    run_dir = Path(registry.find_run_dir(run))
    npz_path = run_dir / "predictions_val.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"{npz_path}: спершу mediscan predict --run {run_dir.name} --split val")
    pr = load_predictions(npz_path)
    logits = raw_logits(pr)
    labels, groups = pr["labels"], pr["subject_id"]
    report = calibrate(logits, labels, groups, method)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name in ("temperature.json", "thresholds.json", "thresholds_report.json"):
        p = run_dir / name
        if p.exists():
            shutil.copy2(p, run_dir / f"{name}.bak_{stamp}")
    (run_dir / "temperature.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    probs_raw = apply_temperature(logits, None)
    probs = apply_calibration(logits, report)
    old_thr = compute_thresholds(labels, probs_raw, list(LABELS))
    thr = compute_thresholds(labels, probs, list(LABELS))
    (run_dir / "thresholds.json").write_text(json.dumps(thr, indent=4), encoding="utf-8")
    (run_dir / "thresholds_report.json").write_text(
        json.dumps(
            {
                "method": "youden",
                "split": "val",
                "calibrated": True,
                "calibration_method": method,
                "thresholds": thr,
                "operating_points": operating_points(labels, probs, list(LABELS), thr),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ids = {k: pr[k] for k in ("dicom_id", "subject_id", "study_id", "ViewPosition", "jpg_path") if k in pr}
    meta = {**(pr.get("meta") or {}), "calibrated": True, "calibration_method": method}
    import pandas as pd

    save_predictions(
        npz_path, probs, labels, pd.DataFrame(ids) if ids else None, meta=meta, logits=logits, probs_raw=probs_raw
    )

    agree = []
    for c, n in enumerate(LABELS):
        m = labels[:, c] != -1
        agree.append(float(np.mean((probs_raw[m, c] >= old_thr[n]) == (probs[m, c] >= thr[n]))))
    out = {
        "run": run_dir.name,
        "method": method,
        **report["mean"],
        "warnings": report["warnings"],
        "decision_agreement_min": min(agree),
        "decision_agreement_mean": float(np.mean(agree)),
        "active_updated": False,
    }
    try:
        active_info = registry.load_active()
        if Path(registry._abs(active_info["run_dir"])).resolve() == run_dir.resolve():
            registry.update_active(
                remove=("temperature", "temperature_method"),
                thresholds=thr,
                thresholds_method="Youden J на відкаліброваних ймовірностях val",
                **registry.run_calibration_extra(run_dir),
            )
            out["active_updated"] = True
    except FileNotFoundError:
        pass
    return out
