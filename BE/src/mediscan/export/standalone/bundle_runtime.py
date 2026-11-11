"""Еталонний інференс за пакетом моделі (`mediscan export-app`) БЕЗ пакета mediscan.

Залежності: лише numpy, opencv-python(-headless), onnxruntime (класифікатор) і torch (Grad-CAM, декодер звіту).
Файл копіюється в пакет як `bundle_runtime.py`; новий сервіс інференсу може взяти його як є або переписати,
звіряючись з еталонними відповідями (`mediscan export-golden`).

Відтворює `POST /api/analyze` і `POST /api/heatmap` поточного API (mediscan.api.service) крок у крок:
  bytes -> cv2.imdecode (BGR) -> RGB -> preprocess (preprocess.json) -> класифікатор (logits, карта ознак, pooled)
  -> калібрування Platt -> рішення за порогами + рівні -> звіт (декодер + правила report_rules.py)
  -> захист входу (input_guard.json).

Цей модуль НЕ імпортує mediscan (перевіряється тестом і bundle_smoke.py).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BUNDLE_FORMAT = 1


# ---------------------------------------------------------------- препроцесинг (preprocess.json)
def decode_image(image_bytes: bytes) -> np.ndarray:
    """Байти JPEG/PNG -> RGB uint8 [H, W, 3] (як MediScanService._decode). None -> ValueError."""
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR) if image_bytes else None
    if img is None:
        raise ValueError("Файл не є зображенням (JPEG/PNG)")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess(rgb: np.ndarray, spec: dict) -> np.ndarray:
    """RGB uint8 [H, W, 3] -> float32 [1, 3, S, S]. Побітово як albumentations 2.0.8 eval-трансформи
    (LongestMaxSize -> PadIfNeeded -> CLAHE на L у LAB -> Normalize через LUT float32 -> HWC->CHW)."""
    size = int(spec["img_size"])
    h, w = rgb.shape[:2]
    scale = size / max(h, w)  # python float (double), як у albumentations
    # як albumentations MaxSizeTransform.apply: round() Python (банківське: 0.5 -> до парного), мінімум 1
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    img = rgb
    if (new_h, new_w) != (h, w):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    top = int((size - h) / 2.0) if h < size else 0
    bottom = size - h - top if h < size else 0
    left = int((size - w) / 2.0) if w < size else 0
    right = size - w - left if w < size else 0
    if top or bottom or left or right:
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    c = spec["clahe"]
    clahe = cv2.createCLAHE(clipLimit=float(c["clip_limit"]), tileGridSize=tuple(c["tile_grid_size"]))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    n = spec["normalize"]
    mean = np.array(n["mean"], dtype=np.float32) * float(n["max_pixel_value"])
    den = np.reciprocal(np.array(n["std"], dtype=np.float32) * float(n["max_pixel_value"]))
    luts = (np.arange(0, 256, dtype=np.float32) - mean.reshape(-1, 1)) * den.reshape(-1, 1)
    out = cv2.merge([cv2.LUT(img[:, :, i], luts[i]) for i in range(3)])
    return np.ascontiguousarray(out.transpose(2, 0, 1)[None], dtype=np.float32)


def denormalize(x: np.ndarray, spec: dict) -> np.ndarray:
    """[1, 3, S, S] -> RGB float32 [0, 1] для накладання CAM (як mediscan.explain.gradcam.denormalize)."""
    n = spec["normalize"]
    img = x[0].transpose(1, 2, 0)
    return np.clip(img * np.array(n["std"]) + np.array(n["mean"]), 0, 1).astype(np.float32)


# ---------------------------------------------------------------- калібрування, пороги, рівні
def calibrate(logits: np.ndarray, calib: dict, labels: list[str]) -> np.ndarray:
    """p = sigmoid(a·logit + b) по класах (float32, як в API)."""
    a = np.array([calib["params"]["a"][k] for k in labels], dtype=np.float32)
    b = np.array([calib["params"]["b"][k] for k in labels], dtype=np.float32)
    z = np.asarray(logits, dtype=np.float32) * a + b
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _pathology_idx(labels: list[str], no_finding: str, devices: list[str]) -> list[int]:
    return [i for i, n in enumerate(labels) if n != no_finding and n not in devices]


def decide(probs: np.ndarray, thr: dict, lab: dict) -> list[dict[str, Any]]:
    """Рядки `predictions` відповіді /api/analyze (рішення активного набору + level з f1 і spec90)."""
    labels, nf, devices = lab["labels"], lab["no_finding"], lab["devices"]
    active = thr["sets"][thr["active"]]
    path = _pathology_idx(labels, nf, devices)
    t_act = [float(active.get(n, thr["default_threshold"])) for n in labels]
    pathology = any(float(probs[i]) >= t_act[i] for i in path)
    levels = None
    if all(k in thr["sets"] for k in thr["level_rule"]["sets"]):
        p = np.asarray(probs, dtype=np.float64)
        a = np.array([float(thr["sets"]["f1"].get(n, 0.5)) for n in labels])
        b = np.array([float(thr["sets"]["spec90"].get(n, 0.5)) for n in labels])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        lev = (p >= lo).astype(np.int8) + (p >= hi).astype(np.int8)
        pred = p >= np.array(t_act)
        if pred[path].any():
            j = labels.index(nf)
            lev[j] = min(lev[j], 1)
        levels = [thr["level_rule"]["names"][int(v)] for v in lev]
    rows = []
    for i, name in enumerate(labels):
        prob, t = float(probs[i]), t_act[i]
        detected = (prob >= t and not pathology) if name == nf else prob >= t
        rows.append(
            {
                "id": i,
                "name_en": name,
                "name_uk": lab["name_uk"].get(name, name),
                "probability": prob,
                "threshold": t,
                "is_detected": bool(detected),
                "level": None if levels is None else levels[i],
            }
        )
    rows.sort(key=lambda r: (r["is_detected"], r["probability"]), reverse=True)
    return rows


# ---------------------------------------------------------------- захист входу (input_guard.json)
def image_stats(rgb: np.ndarray) -> dict[str, float]:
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


def _warn(guard: dict, code: str, severity: str, **fmt) -> dict:
    return {"code": code, "severity": severity, "message": guard["messages"][code].format(**fmt)}


def quality_warnings(rgb: np.ndarray, guard: dict) -> list[dict]:
    t = guard["quality_thresholds"]
    s = image_stats(rgb)
    h, w = int(s["h"]), int(s["w"])
    out = []
    if min(h, w) < t["min_side_severe"]:
        out.append(_warn(guard, "too_small", "severe", h=h, w=w))
    elif min(h, w) < t["min_side_warn"] and max(h, w) < 256:
        out.append(_warn(guard, "low_resolution", "warning", h=h, w=w))
    if s["mean"] < t["dark_mean"]:
        out.append(_warn(guard, "too_dark", "warning", mean=s["mean"]))
    elif s["mean"] > t["bright_mean"]:
        out.append(_warn(guard, "too_bright", "warning", mean=s["mean"]))
    if s["std"] < t["low_std"]:
        out.append(_warn(guard, "low_contrast", "warning", std=s["std"]))
    if s["lap_var"] < t["blur_lap_var"]:
        out.append(_warn(guard, "blurry", "warning", lap=s["lap_var"]))
    if s["colorfulness"] >= t["color_severe"]:
        out.append(_warn(guard, "not_xray_color", "severe"))
    elif s["colorfulness"] >= t["color_warn"]:
        out.append(_warn(guard, "colored", "warning"))
    return out


class ViewDetector:
    """p(не фронтальний) = sigmoid(w·f + b); відстань фіч у PCA-просторі фронтальних знімків (див. input_guard.json)."""

    def __init__(self, p: dict):
        # ті самі типи, що й mediscan.api.input_guard.ViewDetector.from_dict (масиви float32, скаляри float)
        self.mean = np.asarray(p["mean"], np.float32)
        self.components = np.asarray(p["components"], np.float32)
        self.eigvals = np.asarray(p["eigvals"], np.float32)
        self.w = np.asarray(p["w"], np.float32)
        self.res_scale, self.b = float(p["res_scale"]), float(p["b"])
        self.dist_q50, self.dist_q99 = float(p["dist_q50"]), float(p["dist_q99"])

    def scores(self, feats: np.ndarray) -> dict[str, float]:
        f = np.atleast_2d(feats).astype(np.float64)
        p_not_frontal = 1.0 / (1.0 + np.exp(-(f @ self.w.astype(np.float64) + self.b)))
        z = f - self.mean
        proj = z @ self.components.T.astype(np.float64)
        maha = np.mean(proj * proj / self.eigvals.astype(np.float64), axis=1)
        res = np.maximum(np.sum(z * z, axis=1) - np.sum(proj * proj, axis=1), 0.0) / self.res_scale
        dist = (maha + res) / 2.0
        span = max(self.dist_q99 - self.dist_q50, 1e-6)
        feature_score = np.clip((dist - self.dist_q99) / (2 * span), 0.0, 1.0)
        return {
            "p_not_frontal": float(p_not_frontal[0]),
            "feature_distance": float(dist[0]),
            "feature_score": float(feature_score[0]),
            "ood_score": float(np.maximum(p_not_frontal, feature_score)[0]),
        }


def guard_verdict(warnings: list[dict], ood: dict | None, guard: dict) -> dict:
    warnings = list(warnings)
    lim = float(guard["ood_unreliable"])
    score = None
    if ood is not None:
        score = float(ood["ood_score"])
        if float(ood["p_not_frontal"]) >= lim:
            warnings.append(_warn(guard, "not_frontal", "severe"))
        elif float(ood["feature_score"]) >= lim:
            warnings.append(_warn(guard, "unusual_image", "severe"))
    unreliable = any(w["severity"] == "severe" for w in warnings) or (score is not None and score >= lim)
    return {"input_warnings": warnings, "ood_score": score, "unreliable": bool(unreliable)}


# ---------------------------------------------------------------- Grad-CAM (як pytorch_grad_cam 1.5.7 GradCAM)
def _scale_cam(cam: np.ndarray, target_size: tuple[int, int] | None = None) -> np.ndarray:
    out = []
    for img in cam:
        img = img - np.min(img)
        img = img / (1e-7 + np.max(img))
        if target_size is not None:
            img = cv2.resize(np.float32(img), target_size)
        out.append(img)
    return np.float32(out)


def gradcam_from_grads(activations: np.ndarray, grads: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """activations / grads [B, C, h, w] (float32) -> CAM [B, H, W] у [0, 1]; size = (W, H) входу."""
    weights = np.mean(grads, axis=(2, 3))
    cam = (weights[:, :, None, None] * activations).sum(axis=1)
    cam = np.maximum(cam, 0)
    scaled = _scale_cam(cam, size)[:, None, :]
    agg = np.mean(np.maximum(np.concatenate([scaled], axis=1), 0), axis=1)
    return _scale_cam(agg)


def show_cam_on_image(img: np.ndarray, mask: np.ndarray, image_weight: float = 0.5) -> np.ndarray:
    """RGB float [0,1] + маска [0,1] -> RGB uint8 (COLORMAP_JET, use_rgb=True)."""
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = np.float32(heatmap) / 255
    cam = (1 - image_weight) * heatmap + image_weight * img
    cam = cam / np.max(cam)
    return np.uint8(255 * cam)


# ---------------------------------------------------------------- декодування звіту (nlp/decoding.json)
def banned_by_ngram(tokens: list[int], n: int) -> set[int]:
    if n <= 0 or len(tokens) < n - 1:
        return set()
    prefix = tuple(tokens[len(tokens) - (n - 1) :]) if n > 1 else ()
    banned = set()
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i : i + n - 1]) == prefix:
            banned.add(tokens[i + n - 1])
    return banned


def greedy_decode(decoder, g, spatial, decoding: dict, special: dict) -> list[int]:
    """Greedy (batch 1) як CustomMedicalCaptioner._batched_greedy: повний перерахунок префікса на кожному кроці,
    заборона повтору n-грам лише серед змістовних токенів (id >= n_special)."""
    import torch

    start, mem = decoder.memory(g, spatial)
    sos, eos = int(special["sos"]), int(special["eos"])
    n_special = int(special["n_special"])
    seq = torch.full((1, int(decoding["sos_prefix"])), sos, dtype=torch.long)
    out: list[int] = []
    for _ in range(int(decoding["max_len"])):
        lp = torch.log_softmax(decoder(start, mem, seq).float(), dim=-1)[0]
        for t in banned_by_ngram([t for t in out if t >= n_special], int(decoding["no_repeat_ngram"])):
            lp[t] = -math.inf
        nxt = int(torch.argmax(lp))
        if nxt == eos:
            break
        out.append(nxt)
        seq = torch.cat((seq, torch.tensor([[nxt]], dtype=torch.long)), dim=1)
    return out


# ---------------------------------------------------------------- пакет
class Bundle:
    """Завантажений пакет. Бекенди класифікатора: "onnx" (onnxruntime, CPU) або "torchscript"."""

    def __init__(self, root: str | Path, backend: str = "onnx", nlp: bool = True, threads: int | None = None):
        self.root = Path(root)
        rd = self._json
        self.card = rd("model_card.json")
        if int(self.card.get("bundle_format", 0)) != BUNDLE_FORMAT:
            raise ValueError(f"bundle_format {self.card.get('bundle_format')} != {BUNDLE_FORMAT}")
        self.labels = rd("labels.json")
        self.spec = rd("preprocess.json")
        self.calib = rd("calibration.json")
        self.thr = rd("thresholds.json")
        self.guard = rd("input_guard.json")
        self.triage = rd("triage.json") if (self.root / "triage.json").exists() else None
        self.names = list(self.labels["labels"])
        self.view_detector = (
            ViewDetector(self.guard["view_detector"]["params"]) if self.guard.get("view_detector") else None
        )
        self.backend = backend
        self._ort = self._ts = self._decoder = None
        self.threads = threads
        self.rules = self._load_rules()
        self.nlp = None
        if nlp and (self.root / "nlp" / "decoder.pt").exists():
            self.nlp = {
                "vocab": rd("nlp/vocab.json")["itos"],
                "decoding": rd("nlp/decoding.json"),
            }

    def _json(self, name: str) -> dict:
        return json.loads((self.root / name).read_text(encoding="utf-8"))

    def _load_rules(self):
        path = self.root / "report_rules" / "report_rules.py"
        spec = importlib.util.spec_from_file_location("mediscan_bundle_report_rules", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    # -------------------------------------------------------------- моделі (ліниво)
    @property
    def ort_session(self):
        if self._ort is None:
            import onnxruntime as ort

            so = ort.SessionOptions()
            if self.threads:
                so.intra_op_num_threads = int(self.threads)
            self._ort = ort.InferenceSession(str(self.root / "classifier.onnx"), so, providers=["CPUExecutionProvider"])
        return self._ort

    @property
    def torchscript(self):
        if self._ts is None:
            import torch

            self._ts = torch.jit.load(str(self.root / "classifier_cam.pt"), map_location="cpu").eval()
        return self._ts

    @property
    def decoder(self):
        if self._decoder is None:
            import torch

            self._decoder = torch.jit.load(str(self.root / "nlp" / "decoder.pt"), map_location="cpu").eval()
        return self._decoder

    def classify(self, x: np.ndarray, backend: str | None = None) -> dict[str, np.ndarray]:
        """x [B, 3, S, S] -> {"logits" [B, 14], "features" [B, 768, 8, 8], "pooled" [B, 768]} (float32)."""
        backend = backend or self.backend
        if backend == "onnx":
            outs = self.ort_session.run(None, {"image": np.ascontiguousarray(x, dtype=np.float32)})
            names = [o.name for o in self.ort_session.get_outputs()]
            return dict(zip(names, outs, strict=True))
        import torch

        with torch.no_grad():
            lg, f, p = self.torchscript(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)))
        return {"logits": lg.numpy(), "features": f.numpy(), "pooled": p.numpy()}

    # -------------------------------------------------------------- операції API
    def gradcam(self, x: np.ndarray, class_id: int) -> np.ndarray:
        """CAM [S, S] у [0, 1] для класу class_id: активації — вихід останньої стадії ConvNeXt,
        градієнти d logit_c / d A — autograd через голову (classifier_cam.pt::head)."""
        import torch

        ts = self.torchscript
        with torch.no_grad():
            _, feats, _ = ts(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)))
        a = feats.detach().clone().requires_grad_(True)
        logits = ts.head(a)
        logits[0, int(class_id)].backward()
        size = (x.shape[3], x.shape[2])
        return gradcam_from_grads(a.detach().numpy(), a.grad.numpy(), size)[0]

    def heatmap(self, image_bytes: bytes, class_id: int) -> bytes:
        if not 0 <= int(class_id) < len(self.names):
            raise ValueError(f"disease_id має бути в межах 0..{len(self.names) - 1}")
        x = preprocess(decode_image(image_bytes), self.spec)
        vis = show_cam_on_image(denormalize(x, self.spec), self.gradcam(x, class_id))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Не вдалося закодувати JPEG")
        return buf.tobytes()

    def report(self, out: dict[str, np.ndarray], levels: dict[str, str | None]) -> tuple[str, list[dict], str]:
        """-> (global_report, removed_sentences, сирий текст до фільтрів)."""
        if self.nlp is None:
            return "", [], ""
        import torch

        logits = torch.from_numpy(out["logits"][:1]).float()
        g = torch.cat((torch.from_numpy(out["pooled"][:1]).float(), torch.sigmoid(logits)), dim=1)
        f = torch.from_numpy(out["features"][:1]).float()
        spatial = f.flatten(2).transpose(1, 2)
        dec = self.nlp["decoding"]
        with torch.no_grad():
            toks = greedy_decode(self.decoder, g, spatial, dec, dec["special_tokens"])
        itos = self.nlp["vocab"]
        words = [itos[t] for t in toks if t >= int(dec["special_tokens"]["n_special"])]
        if not words:
            return "", [], ""
        raw = self.rules.detokenize(words)
        filt = self.card["api_settings"]
        text, removed = self.rules.postprocess_report(
            raw,
            levels=levels,
            strip_comparisons=bool(filt["strip_comparisons"]),
            consistency=bool(filt["report_consistency"]),
        )
        return text, removed, raw

    def analyze(self, image_bytes: bytes, backend: str | None = None, debug: bool = False) -> dict[str, Any]:
        """Те саме, що повертає POST /api/analyze; debug=True додає "_debug" з проміжними масивами."""
        rgb = decode_image(image_bytes)
        x = preprocess(rgb, self.spec)
        out = self.classify(x, backend)
        probs = calibrate(out["logits"], self.calib, self.names)[0]
        rows = decide(probs, self.thr, self.labels)
        levels = {r["name_en"]: r["level"] for r in rows}
        text, removed, raw = self.report(out, levels)
        warnings = quality_warnings(rgb, self.guard) if self.guard.get("enabled", True) else []
        ood = self.view_detector.scores(out["pooled"][0]) if self.view_detector is not None else None
        res = {"status": "success", "global_report": text, "predictions": rows, "removed_sentences": removed}
        res.update(guard_verdict(warnings, ood, self.guard))
        if debug:
            res["_debug"] = {"x": x, "logits": out["logits"][0], "probs": probs, "raw_report": raw, "ood": ood}
        return res

    def triage_decision(self, probs: np.ndarray, target: str | None = None) -> dict | None:
        """Режим сортування: score і чи можна «відкласти» знімок (score < поріг цільової чутливості)."""
        if self.triage is None:
            return None
        t = self.triage
        idx = [self.names.index(n) for n in t["score"]["classes"]]
        p = np.asarray(probs, dtype=np.float64)
        score = 1.0 - p[idx[0]] if t["score"]["kind"] == "one_minus_no_finding" else float(np.max(p[idx]))
        key = target or t["default_target"]
        thr = float(t["thresholds"][key])
        return {"score": float(score), "threshold": thr, "target": key, "deferrable": bool(score < thr)}
