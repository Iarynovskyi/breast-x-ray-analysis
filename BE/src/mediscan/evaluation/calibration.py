"""Post-hoc калібрування мультилейбл-сигмоїд на val: p = sigmoid(a·logit + b) по кожному класу.

Методи (`train.temperature` у конфігу, `mediscan calibrate --method`):
- `none`      — без калібрування;
- `global`    — одна температура T на всі класи: a = 1/T, b = 0 (Guo et al., 2017);
- `per_class` — окрема T для кожного класу;
- `platt`     — Platt scaling по класах: окремі (a, b). На відміну від температури, зсув b виправляє
  систематично завищені/занижені ймовірності (ASL з clip зсуває їх; temperature у такому разі впирається в межу).

Усі методи підбираються мінімізацією BCE (NLL) з маскою -1. a > 0, тож перетворення монотонне в межах класу:
AUROC і порядок ймовірностей НЕ змінюються; змінюються калібрування (ECE) і шкала порогів — тому пороги
рахуються ПІСЛЯ калібрування. Platt регуляризовано малим L2 на (a − 1) і b, щоб рідкісні класи не вироджувались.
Чесна оцінка: ECE «після» рахується крос-фітом (параметри з однієї половини ПАЦІЄНТІВ val, оцінка на іншій).

Формат (temperature.json рану, поле `calibration` у models/champion.json):
    {"method": "platt", "params": {"a": {клас: a}, "b": {клас: b}}}
    {"method": "per_class" | "global", "params": {"temperature": {клас: T}}}
Старий формат (до 26.10: temperature.json з полем `temperature`, champion.json з `temperature` +
`temperature_method`) читається й далі — normalize_spec().
"""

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
A_MIN, A_MAX = 1.0 / T_MAX, 1.0 / T_MIN  # той самий діапазон нахилу, що й для температури
B_MAX = 15.0
PLATT_L2 = 1e-3
_EPS = 1e-6
_BOUND_TOL = 0.01  # параметр у межах 1% від межі -> попередження
METHOD_UK = {
    "none": "без калібрування",
    "global": "temperature scaling (спільна T)",
    "per_class": "temperature scaling (T по класах)",
    "platt": "Platt scaling (a, b по класах)",
}


# ---------------------------------------------------------------- базові перетворення
def logits_from_probs(probs: np.ndarray, eps: float = _EPS) -> np.ndarray:
    """Для старих predictions_*.npz без логітів: logit = log(p) - log(1-p) (з обрізанням країв)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def apply_affine(logits: np.ndarray, scale, bias, dtype=np.float32) -> np.ndarray:
    """sigmoid(scale·z + bias) по класах (scale, bias — скаляр або [C]).

    dtype=float32 (як у npz/API): біля 0 і 1 округлення може дати нічиї, тож AUROC збігається з сирим до ~1e-7;
    у float64 перетворення строго монотонне (збіг до 1e-9).
    """
    z = np.asarray(logits, dtype=np.float64)
    return sigmoid(z * np.asarray(scale, dtype=np.float64) + np.asarray(bias, dtype=np.float64)).astype(dtype)


def apply_temperature(logits: np.ndarray, temperature) -> np.ndarray:
    """logits [N,C] / T (скаляр або [C]) -> ймовірності. T=None -> без калібрування."""
    if temperature is None:
        return sigmoid(np.asarray(logits, dtype=np.float64)).astype(np.float32)
    return apply_affine(logits, 1.0 / np.asarray(temperature, dtype=np.float64), 0.0)


def raw_logits(pr: dict) -> np.ndarray:
    """Сирі логіти з predictions_*.npz: поле logits, інакше logit(probs_raw | probs) (старі npz)."""
    if "logits" in pr:
        return pr["logits"].astype(np.float64)
    return logits_from_probs(pr.get("probs_raw", pr["probs"]))


# ---------------------------------------------------------------- підбір параметрів
def _nll(z: np.ndarray, y: np.ndarray, scale: float, bias: float = 0.0) -> float:
    s = z * scale + bias
    # стабільна BCE з логітів: max(s,0) - s*y + log(1+exp(-|s|))
    return float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))


def _fit_one(z: np.ndarray, y: np.ndarray) -> float:
    """Температура одного класу: золотий перетин по log T на [T_MIN, T_MAX] (NLL унімодальна по T)."""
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
    """(a, b) одного класу: min NLL(sigmoid(a z + b)) + l2·((a−1)² + b²), a = e^α ∈ [A_MIN, A_MAX] (a > 0)."""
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
        r = sigmoid(s) - y  # dL/ds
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
    """Повертає T розміру [C] (для `global` — однакові значення) або None для `none`."""
    if method not in METHODS:
        raise ValueError(f"temperature: {method!r}; доступні {METHODS}")
    if method == "none":
        return None
    if method == "platt":
        raise ValueError("platt — не температура: використовуй fit_platt / fit_calibrator")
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
    """Будь-який метод -> (scale[C], bias[C]) або None."""
    if method not in METHODS:
        raise ValueError(f"калібрування: {method!r}; доступні {METHODS}")
    if method == "none":
        return None
    if method == "platt":
        return fit_platt(logits, labels)
    t = fit_temperature(logits, labels, method)
    return 1.0 / t, np.zeros_like(t)


# ---------------------------------------------------------------- формат {method, params}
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
    """Будь-який збережений формат -> {"method", "params"} або None (некалібровано).

    Приймає: новий формат; temperature.json старого формату ({"method", "temperature": {...}});
    champion.json старого формату ({"temperature", "temperature_method"}); голий {клас: T}; скаляр T.
    """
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
    """spec (будь-який формат) -> (scale[C], bias[C]) для p = sigmoid(scale·z + bias)."""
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
    """Ймовірності з логітів за збереженим калібруванням (None -> просто sigmoid)."""
    aff = spec_affine(spec, label_names)
    if aff is None:
        return sigmoid(np.asarray(logits, dtype=np.float64)).astype(dtype)
    return apply_affine(logits, *aff, dtype=dtype)


def temperature_vector(temp: dict | list | float | None, label_names=LABELS) -> np.ndarray | None:
    """Формат зі сховища ({клас: T} / список / скаляр) -> вектор [C] або None."""
    if temp is None:
        return None
    if isinstance(temp, dict):
        return np.array([float(temp.get(n, 1.0)) for n in label_names])
    if isinstance(temp, int | float):
        return np.full(len(label_names), float(temp))
    return np.asarray(temp, dtype=np.float64)


def param_strings(spec, label_names=LABELS) -> dict[str, str]:
    """Для таблиці звіту: {клас: "T 0.893"} або {клас: "a 1.12 · b −0.85"}."""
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
    """Класи, де параметр уперся в межу пошуку (напр. T = 20 для Lung Opacity у run_040)."""
    spec = normalize_spec(spec)
    if spec is None:
        return []
    aff = spec_affine(spec, label_names)
    out = []
    for i, n in enumerate(label_names):
        if spec["method"] == "platt":
            a, b = aff[0][i], aff[1][i]
            if a <= A_MIN * (1 + _BOUND_TOL) or a >= A_MAX * (1 - _BOUND_TOL):
                out.append(f"{n}: Platt a = {a:.3f} на межі [{A_MIN}, {A_MAX}] — логіти класу майже не несуть сигналу.")
            if abs(b) >= B_MAX * (1 - _BOUND_TOL):
                out.append(f"{n}: Platt b = {b:+.2f} на межі ±{B_MAX}.")
        else:
            t = 1 / aff[0][i]
            if t <= T_MIN * (1 + _BOUND_TOL) or t >= T_MAX * (1 - _BOUND_TOL):
                out.append(
                    f"{n}: T = {t:.2f} уперлася в межу [{T_MIN}, {T_MAX}] — ймовірності класу стиснуто до ~0.5; "
                    "температура не виправляє зсув, потрібен Platt (--method platt)."
                )
    return out


# ---------------------------------------------------------------- звіт калібрування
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
    """Out-of-fold відкалібровані ймовірності: параметри підбираються на інших пацієнтах (без витоку в ECE)."""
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
    """Підбір на всьому val + звіт ECE/NLL до, після (in-sample) і після (крос-фіт по пацієнтах).

    Результат — вміст temperature.json: {"method", "params", ...метрики}; для температурних методів
    додатково "temperature" (як у старому форматі, для зворотної сумісності).
    """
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
    """Калібрування рану з temperature.json (будь-який формат) або None."""
    p = Path(run_dir) / "temperature.json"
    if not p.exists():
        return None
    return normalize_spec(json.loads(p.read_text(encoding="utf-8")))


def load_run_temperature(run_dir: str | Path) -> np.ndarray | None:
    """Сумісність: вектор T рану (лише для температурних методів)."""
    spec = load_run_calibration(run_dir)
    if spec is None or spec["method"] == "platt":
        return None
    return temperature_vector(spec["params"]["temperature"])


def calibrate_run(run: str, method: str = "per_class") -> dict[str, Any]:
    """Post-hoc калібрування наявного рану за його predictions_val.npz (без моделі, лише CPU).

    Пише temperature.json, перераховує пороги Youden на відкаліброваній шкалі (старі -> *.bak_<час>),
    оновлює predictions_val.npz (probs = відкалібровані, probs_raw, logits) і champion.json, якщо ран — чемпіон.
    Рішення «вище/нижче порогу» майже не змінюються (монотонне перетворення);
    частку збігів повертає `decision_agreement_*`.
    """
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
        "champion_updated": False,
    }
    try:
        champ = registry.load_champion()
        if Path(registry._abs(champ["run_dir"])).resolve() == run_dir.resolve():
            registry.update_champion(
                remove=("temperature", "temperature_method"),
                thresholds=thr,
                thresholds_method="Youden J на відкаліброваних ймовірностях val",
                **registry.run_calibration_extra(run_dir),
            )
            out["champion_updated"] = True
    except FileNotFoundError:
        pass
    return out
