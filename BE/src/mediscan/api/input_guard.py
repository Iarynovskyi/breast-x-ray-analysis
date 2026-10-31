"""Захист входу API: попередження про якість знімка і оцінка «чи це фронтальний рентген грудей» (OOD).

Нічого не блокує: API завжди повертає передбачення, а до відповіді додає
- input_warnings: [{code, severity, message}] — евристики якості (quality_warnings);
- ood_score ∈ [0, 1] — max(p(не фронтальний CXR) від детектора проєкцій, відстань фіч від фронтальних знімків);
- unreliable — ood_score ≥ OOD_UNRELIABLE або є попередження severity="severe".

Евристики рахуються на декодованому RGB до препроцесингу. Пороги підібрано за розподілом на чистих знімках
MIMIC val і CheXpert val (див. QUALITY_REF: перцентилі 0.5% / 99.5%), тож на звичайних рентгенах вони майже не
спрацьовують; це груба перевірка, а не класифікатор якості.

Детектор проєкцій (ViewDetector) — логістична регресія на заморожених pooled-фічах CV-чемпіона (для ансамблю —
першого члена), натренована на CheXpert frontal vs lateral (`mediscan train-view-detector`, training/view_detector.py).
Він прив'язаний до ваг енкодера (encoder_weights_md5): якщо чемпіон змінився, детектор вимикається з попередженням
у лозі, доки його не перенавчити. «Не рентген грудей» (фото кота, документ) детектор бачив лише опосередковано —
через відстань фіч від розподілу фронтальних знімків (feature_score).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mediscan.utils.logging import get_logger

log = get_logger(__name__)

OOD_UNRELIABLE = 0.5
VIEW_DETECTOR_FILE = "view_detector.json"

# Довідка (перцентилі на 2×1000 чистих знімках MIMIC val + CheXpert val, 28.10.2026; scripts: train-view-detector
# пише свіжі значення в view_detector.json -> quality_ref). Пороги нижче — з запасом за межами цих діапазонів.
QUALITY_REF = {
    "mean": (31.0, 196.0),
    "std": (33.0, 92.0),
    "lap_var": (18.0, 3200.0),
    "colorfulness": (0.0, 0.0),
}
THRESHOLDS = {
    "min_side_warn": 200,  # px: менше — «низька роздільність» (MIMIC/CheXpert на диску ~256 по довшій стороні)
    "min_side_severe": 100,  # px: менше — непридатне (як MIN_SIDE у датасеті)
    "dark_mean": 25.0,
    "bright_mean": 215.0,
    "low_std": 20.0,
    "blur_lap_var": 8.0,  # дисперсія лапласіана на знімку 256 px; нижче — сильне розмиття
    "color_warn": 6.0,  # середня різниця каналів (рентген — сірий, ≈0)
    "color_severe": 25.0,
}

MESSAGES = {
    "low_resolution": "Низька роздільність знімка ({h}x{w} px): дрібні деталі (переломи, вузлики) можуть загубитися.",
    "too_small": "Зображення замале ({h}x{w} px) для аналізу: результат ненадійний.",
    "too_dark": "Знімок занадто темний (середня яскравість {mean:.0f}/255).",
    "too_bright": "Знімок занадто світлий / пересвічений (середня яскравість {mean:.0f}/255).",
    "low_contrast": "Дуже низький контраст (std {std:.0f}): можливо, фото з екрана або вицвіла плівка.",
    "blurry": "Знімок сильно розмитий (дисперсія лапласіана {lap:.1f}).",
    "colored": "Кольорове зображення: рентген має бути відтінками сірого. Можливо, це фото екрана або не рентген.",
    "not_xray_color": "Яскраво кольорове зображення — схоже, це не рентгенівський знімок.",
    "not_frontal": "Схоже, це не фронтальна (PA/AP) рентгенограма грудної клітки (бічна проєкція або інше зображення).",
    "unusual_image": "Зображення суттєво відрізняється від рентгенограм, на яких навчалася модель.",
}


def _warn(code: str, severity: str, **fmt) -> dict:
    return {"code": code, "severity": severity, "message": MESSAGES[code].format(**fmt)}


def image_stats(rgb: np.ndarray) -> dict[str, float]:
    """Статистики якості: на сірому знімку, зменшеному до 256 px по довшій стороні (як дані тренування)."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = 256.0 / max(h, w)
    g = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    f = rgb.astype(np.int16)
    colorfulness = float(
        (np.abs(f[..., 0] - f[..., 1]) + np.abs(f[..., 1] - f[..., 2]) + np.abs(f[..., 0] - f[..., 2])).mean() / 3
    )
    return {
        "h": float(h),
        "w": float(w),
        "mean": float(g.mean()),
        "std": float(g.std()),
        "lap_var": float(cv2.Laplacian(g, cv2.CV_64F).var()),
        "colorfulness": colorfulness,
    }


def quality_warnings(rgb: np.ndarray, thresholds: dict | None = None) -> tuple[list[dict], dict]:
    t = {**THRESHOLDS, **(thresholds or {})}
    s = image_stats(rgb)
    h, w = int(s["h"]), int(s["w"])
    out = []
    if min(h, w) < t["min_side_severe"]:
        out.append(_warn("too_small", "severe", h=h, w=w))
    elif min(h, w) < t["min_side_warn"] and max(h, w) < 256:
        out.append(_warn("low_resolution", "warning", h=h, w=w))
    if s["mean"] < t["dark_mean"]:
        out.append(_warn("too_dark", "warning", mean=s["mean"]))
    elif s["mean"] > t["bright_mean"]:
        out.append(_warn("too_bright", "warning", mean=s["mean"]))
    if s["std"] < t["low_std"]:
        out.append(_warn("low_contrast", "warning", std=s["std"]))
    if s["lap_var"] < t["blur_lap_var"]:
        out.append(_warn("blurry", "warning", lap=s["lap_var"]))
    if s["colorfulness"] >= t["color_severe"]:
        out.append(_warn("not_xray_color", "severe"))
    elif s["colorfulness"] >= t["color_warn"]:
        out.append(_warn("colored", "warning"))
    return out, s


# ---------------------------------------------------------------- детектор проєкцій / OOD
@dataclass
class ViewDetector:
    """p(не фронтальний CXR) = sigmoid(w · f + b) (логістична голова на сирих pooled-фічах);
    feature_distance = (Mahalanobis у PCA-просторі фронтальних знімків / k + залишок поза PCA / його середнє) / 2
    (≈ 1 на типовому фронтальному знімку); feature_score — 0 до 99-го перцентиля фронтальних, далі лінійно до 1."""

    mean: np.ndarray  # середнє фіч фронтальних train
    components: np.ndarray  # [k, D] головні компоненти фронтальних
    eigvals: np.ndarray  # [k] дисперсії вздовж компонент
    res_scale: float  # середній квадрат залишку поза PCA на фронтальних train
    w: np.ndarray  # [D] голова
    b: float
    dist_q50: float
    dist_q99: float
    encoder_weights_md5: str
    meta: dict

    _ARRAYS = ("mean", "components", "eigvals", "w")

    @classmethod
    def from_dict(cls, d: dict) -> ViewDetector:
        return cls(
            np.asarray(d["mean"], np.float32),
            np.asarray(d["components"], np.float32),
            np.asarray(d["eigvals"], np.float32),
            float(d["res_scale"]),
            np.asarray(d["w"], np.float32),
            float(d["b"]),
            float(d["dist_q50"]),
            float(d["dist_q99"]),
            str(d.get("encoder_weights_md5", "")),
            {k: v for k, v in d.items() if k not in cls._ARRAYS},
        )

    @classmethod
    def load(cls, path: str | Path) -> ViewDetector:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def params(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "components": self.components.tolist(),
            "eigvals": self.eigvals.tolist(),
            "res_scale": float(self.res_scale),
            "w": self.w.tolist(),
            "b": float(self.b),
            "dist_q50": float(self.dist_q50),
            "dist_q99": float(self.dist_q99),
        }

    def distance(self, feats: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(feats).astype(np.float64) - self.mean
        proj = z @ self.components.T.astype(np.float64)
        maha = np.mean(proj * proj / self.eigvals.astype(np.float64), axis=1)
        res = np.maximum(np.sum(z * z, axis=1) - np.sum(proj * proj, axis=1), 0.0) / self.res_scale
        return (maha + res) / 2.0

    def scores(self, feats: np.ndarray) -> dict[str, np.ndarray]:
        f = np.atleast_2d(feats).astype(np.float64)
        p_not_frontal = 1.0 / (1.0 + np.exp(-(f @ self.w.astype(np.float64) + self.b)))
        dist = self.distance(f)
        span = max(self.dist_q99 - self.dist_q50, 1e-6)
        feature_score = np.clip((dist - self.dist_q99) / (2 * span), 0.0, 1.0)
        return {
            "p_not_frontal": p_not_frontal,
            "feature_distance": dist,
            "feature_score": feature_score,
            "ood_score": np.maximum(p_not_frontal, feature_score),
        }


def fit_feature_model(f_front: np.ndarray, k: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """PCA фронтальних фіч: (mean, components[k, D], eigvals[k], res_scale)."""
    mean = f_front.mean(0)
    z = f_front - mean
    _, sv, vt = np.linalg.svd(z, full_matrices=False)
    k = min(k, vt.shape[0])
    comps = vt[:k]
    eig = (sv[:k] ** 2) / max(len(z) - 1, 1) + 1e-6
    proj = z @ comps.T
    res = np.sum(z * z, axis=1) - np.sum(proj * proj, axis=1)
    return mean, comps, eig, float(max(res.mean(), 1e-6))


def find_view_detector(encoder_md5: str | None) -> Path | None:
    """models/view_detector.json (якщо скопійовано вручну), інакше найсвіжіший runs/view_detector_*/ з тим самим
    encoder_weights_md5, що й ваги енкодера чемпіона."""
    from mediscan.paths import get_paths

    paths = get_paths()
    cands = [Path(paths.models_root) / VIEW_DETECTOR_FILE]
    runs = Path(paths.runs_root)
    if runs.is_dir():
        cands += sorted(runs.glob(f"view_detector_*/{VIEW_DETECTOR_FILE}"), reverse=True)
    for c in cands:
        if not c.exists():
            continue
        try:
            md5 = json.loads(c.read_text(encoding="utf-8")).get("encoder_weights_md5")
        except json.JSONDecodeError:
            continue
        if encoder_md5 is None or md5 == encoder_md5:
            return c
        log.info("%s: енкодер %s… ≠ чемпіон %s… — пропущено", c, str(md5)[:8], encoder_md5[:8])
    return None


def guard_verdict(warnings: list[dict], ood: dict | None) -> tuple[list[dict], float | None, bool]:
    """Попередження + ood_score -> (warnings з OOD-попередженнями, ood_score, unreliable)."""
    warnings = list(warnings)
    score = None
    if ood is not None:
        score = float(ood["ood_score"])
        if float(ood["p_not_frontal"]) >= OOD_UNRELIABLE:
            warnings.append(_warn("not_frontal", "severe"))
        elif float(ood["feature_score"]) >= OOD_UNRELIABLE:
            warnings.append(_warn("unusual_image", "severe"))
    unreliable = any(w["severity"] == "severe" for w in warnings) or (score is not None and score >= OOD_UNRELIABLE)
    return warnings, score, bool(unreliable)
