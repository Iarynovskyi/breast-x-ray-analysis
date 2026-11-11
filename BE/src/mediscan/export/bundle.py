"""`mediscan export-app`: самодостатній пакет моделі для окремого сервісу інференсу (без імпорту mediscan).

Склад (див. docs/reports/2026-11-11_app_bundle.md):
    classifier.onnx        image [B,3,256,256] -> logits [B,14], features [B,768,8,8], pooled [B,768]
    classifier_cam.pt      TorchScript: forward(image) -> (logits, features, pooled); head(features) -> logits
                           (Grad-CAM: d logit_c / d features через autograd лише по голові)
    preprocess.json, calibration.json, thresholds.json, labels.json, input_guard.json, triage.json
    nlp/decoder.pt         TorchScript-крок декодера: memory(g, spatial) -> (start, memory); forward(start, memory,
                           tokens) -> logits останньої позиції [B, V]; g = [pooled ‖ sigmoid(logits)], spatial =
                           features.flatten(2).transpose(1, 2)
    nlp/vocab.json, nlp/decoding.json
    report_rules/report_rules.py   (автогенерація з mediscan, rules_gen.py)
    bundle_runtime.py      еталонний інференс лише на numpy / opencv / onnxruntime / torch
    model_card.json        походження, метрики, md5 усіх файлів, розбіжності експорту проти PyTorch

Енкодер NLP-моделі має бути побітово тим самим, що й класифікатор-чемпіон (інакше потрібна друга мережа) —
перевіряється під час експорту.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from mediscan.utils.logging import get_logger

log = get_logger(__name__)

BUNDLE_FORMAT = 1
STANDALONE = Path(__file__).parent / "standalone"


# ---------------------------------------------------------------- обгортки для експорту
class ClassifierCam(nn.Module):
    """MIMICModel (timm ConvNeXt) -> (logits, features останньої стадії, pooled). Dropout голови в eval — no-op."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.backbone = model.backbone
        self.fc = model.classifier[1]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.backbone.forward_features(x)
        pooled = self.backbone.forward_head(f)
        return self.fc(pooled), f, pooled

    def head(self, f: torch.Tensor) -> torch.Tensor:
        return self.fc(self.backbone.forward_head(f))


class DecoderStep(nn.Module):
    """TransformerDecoder (models/captioner.py) як два методи для TorchScript, ті самі операції й порядок."""

    def __init__(self, dec: nn.Module):
        super().__init__()
        self.start = dec.start
        self.mem_proj = dec.mem_proj
        self.mem_pos = dec.mem_pos
        self.embed = dec.embed
        self.pos = dec.pos
        self.dec = dec.dec
        self.out = dec.out
        self.scale = float(math.sqrt(dec.d_model))
        self.max_len = int(dec.max_len)

    @torch.jit.export
    def memory(self, g: torch.Tensor, spatial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        st = self.start(g.float()).unsqueeze(1)
        m = self.mem_proj(spatial.float())
        if m.shape[1] == self.mem_pos.shape[1]:
            m = m + self.mem_pos
        return st, torch.cat((st, m), dim=1)

    def forward(self, start: torch.Tensor, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        x = torch.cat((start, self.embed(tokens) * self.scale), dim=1)
        t = x.shape[1]
        if t > self.max_len:
            raise ValueError("sequence longer than max_len")
        x = x + self.pos(torch.arange(t, device=x.device))
        mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device, dtype=x.dtype), diagonal=1)
        h = self.dec(x, memory, tgt_mask=mask, tgt_is_causal=True)
        return self.out(h)[:, -1]


# ---------------------------------------------------------------- допоміжне
def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(root: Path) -> dict[str, Any]:
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        dirty = bool(
            subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout.strip()
        )
        return {"commit": sha or "unknown", "dirty_worktree": dirty}
    except Exception:
        return {"commit": "unknown", "dirty_worktree": None}


def _write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _maxdiff(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def check_inputs(n: int = 3, size: int = 256) -> list[np.ndarray]:
    """Тестові входи для звірки експорту: перші n знімків strict_val (якщо є на диску), інакше синтетика."""
    import cv2
    import pandas as pd

    from mediscan.paths import get_paths

    out = []
    try:
        paths = get_paths()
        df = pd.read_csv(paths.split("strict_val.csv"), usecols=["jpg_path"]).head(50)
        for p in df["jpg_path"]:
            img = cv2.imread(str(Path(paths.images_root) / p))
            if img is not None:
                out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if len(out) == n:
                break
    except Exception as e:  # немає даних (CI) — синтетика
        log.warning("export: знімки val недоступні (%s) — звіряю на синтетиці", e)
    rng = np.random.default_rng(0)
    while len(out) < n:
        out.append(rng.integers(0, 256, (size + 40, size, 3), dtype=np.uint8))
    return out


# ---------------------------------------------------------------- JSON-описи
def preprocess_spec(spec) -> dict[str, Any]:
    from mediscan.constants import IMAGENET_MEAN, IMAGENET_STD

    if spec.is_xrv:
        raise ValueError("XRV-препроцесинг пакет не підтримує (чемпіон має бути timm-моделлю)")
    s = int(spec.img_size)
    return {
        "img_size": s,
        "source": "mediscan.data.transforms.get_transforms(is_train=False) = albumentations 2.0.8 Compose",
        "steps": [
            {
                "op": "decode",
                "how": "cv2.imdecode(bytes, cv2.IMREAD_COLOR) -> BGR uint8; cv2.cvtColor(BGR2RGB)",
                "note": "сірий JPEG стає 3 однаковими каналами; альфа-канал PNG відкидається",
            },
            {
                "op": "longest_max_size",
                "max_size": s,
                "interpolation": "cv2.INTER_LINEAR",
                "how": "scale = S / max(h, w) (double); "
                "new_h, new_w = max(1, round(h*scale)), max(1, round(w*scale)) — "
                "round() Python, тобто банківське округлення (x.5 -> до парного; у JS Math.round інакше!); "
                "якщо (new_h, new_w) == (h, w) — без змін; і зменшення, і збільшення; cv2.resize(dsize=(new_w, new_h))",
            },
            {
                "op": "pad_if_needed",
                "min_height": s,
                "min_width": s,
                "border": "cv2.BORDER_CONSTANT",
                "fill": 0,
                "position": "center",
                "how": "top = int((S - h) / 2.0), bottom = S - h - top; left/right так само",
            },
            {
                "op": "clahe",
                "space": "LAB (cv2.COLOR_RGB2LAB), лише канал L, назад cv2.COLOR_LAB2RGB",
                "clip_limit": float(spec.clahe_clip_eval),
                "tile_grid_size": [8, 8],
                "how": "cv2.createCLAHE(clipLimit, tileGridSize).apply(L) — детерміновано (eval)",
            },
            {
                "op": "normalize",
                "how": "LUT у float32: lut[c] = (arange(256, f32) - mean[c]*255) * (1 / (std[c]*255)); "
                "mean*255 і 1/(std*255) рахуються у float32; cv2.LUT по каналах",
            },
            {"op": "to_tensor", "how": "HWC -> CHW, float32, батч [1, 3, S, S], канали RGB"},
        ],
        "clahe": {"clip_limit": float(spec.clahe_clip_eval), "tile_grid_size": [8, 8]},
        "normalize": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "max_pixel_value": 255.0},
        "channel_order": "RGB",
        "layout": "NCHW",
        "dtype": "float32",
        "reference": "bundle_runtime.preprocess (побітово = albumentations, перевіряється тестом)",
    }


def labels_spec() -> dict[str, Any]:
    from mediscan.constants import DEVICES, LABELS, NO_FINDING, UKR_LABELS

    return {
        "labels": list(LABELS),
        "name_uk": dict(UKR_LABELS),
        "no_finding": NO_FINDING,
        "devices": list(DEVICES),
        "pathologies": [n for n in LABELS if n != NO_FINDING and n not in DEVICES],
        "note": "порядок = порядок виходів моделі (logits[i]); id у відповіді API = цей індекс",
    }


def thresholds_spec(info: dict, active: str) -> dict[str, Any]:
    from mediscan.evaluation.thresholds import LEVELS
    from mediscan.models.registry import champion_threshold_sets

    sets = champion_threshold_sets(info)
    if active not in sets:
        active = "youden"
    return {
        "sets": sets,
        "active": active,
        "default_threshold": 0.5,
        "scale": "відкалібровані ймовірності (calibration.json)",
        "source": {
            "run": info.get("thresholds_sets_run"),
            "split": info.get("thresholds_sets_split"),
            "at": info.get("thresholds_sets_at"),
        },
        "decision_rule": "is_detected = p >= sets[active][клас]; No Finding — лише якщо жодна патологія "
        "(усі класи крім No Finding і Support Devices) не над порогом активного набору",
        "level_rule": {
            "sets": ["f1", "spec90"],
            "names": list(LEVELS),
            "how": "lo, hi = min/max(f1[k], spec90[k]); level = (p >= lo) + (p >= hi) -> 0 unlikely, 1 possible, "
            "2 likely; No Finding при наявності патології (за активним набором) — не вище possible",
        },
        "order": "predictions сортуються за (is_detected, probability) спаданням",
    }


def calibration_spec(info: dict) -> dict[str, Any]:
    from mediscan.constants import LABELS
    from mediscan.evaluation.calibration import normalize_spec
    from mediscan.models.registry import champion_calibration

    spec = normalize_spec(champion_calibration(info))
    if spec is None or spec["method"] != "platt":
        raise ValueError(f"пакет очікує Platt-калібрування чемпіона, а є {spec and spec['method']}")
    return {
        "method": "platt",
        "params": {k: {n: float(spec["params"][k][n]) for n in LABELS} for k in ("a", "b")},
        "formula": "p[k] = sigmoid(a[k] * logit[k] + b[k]) — на сирих logits класифікатора (float32)",
        "fit": "на val чемпіона (mediscan calibrate); ECE val до/після: "
        f"{info.get('ece_mean_before')} -> {info.get('ece_mean_crossfit')} (крос-фіт)",
        "nlp_note": "декодер звіту отримує sigmoid(logits) БЕЗ калібрування (так навчався)",
    }


def input_guard_spec(settings: dict, info: dict) -> dict[str, Any]:
    from mediscan.api.input_guard import (
        MESSAGES,
        OOD_UNRELIABLE,
        QUALITY_REF,
        THRESHOLDS,
        ViewDetector,
        find_view_detector,
    )

    vd_path = find_view_detector(info.get("weights_md5"))
    vd = None
    if vd_path is not None:
        det = ViewDetector.load(vd_path)
        vd = {
            "source": str(vd_path.relative_to(vd_path.parents[2])).replace("\\", "/"),
            "encoder_weights_md5": det.encoder_weights_md5,
            "features": "pooled (вихід classifier.onnx `pooled` = вхід лінійної голови, 768) того самого знімка",
            "params": det.params(),
            "dtypes": "mean, components, eigvals, w — привести до float32, далі рахувати у float64 (як в API)",
            "formula": {
                "p_not_frontal": "sigmoid(f · w + b)",
                "feature_distance": "z = f - mean; proj = z @ components.T; maha = mean(proj^2 / eigvals); "
                "res = max(|z|^2 - |proj|^2, 0) / res_scale; dist = (maha + res) / 2",
                "feature_score": "clip((dist - dist_q99) / (2 * max(dist_q99 - dist_q50, 1e-6)), 0, 1)",
                "ood_score": "max(p_not_frontal, feature_score)",
            },
            "meta": {k: v for k, v in det.meta.items() if k not in ("quality_ref_mimic",)},
        }
    return {
        "enabled": True,
        "quality_thresholds": dict(THRESHOLDS),
        "quality_reference": {k: list(v) for k, v in QUALITY_REF.items()},
        "quality_stats": "на декодованому RGB: gray = cv2.cvtColor(RGB2GRAY), зменшення до 256 по довшій стороні "
        "(cv2.INTER_AREA, розміри round()), mean, std, var(cv2.Laplacian(CV_64F)); colorfulness — "
        "середнє |R-G|, |G-B|, |R-B| / 3 на повному знімку",
        "quality_rules": [
            "min(h, w) < min_side_severe -> too_small (severe); інакше min(h, w) < min_side_warn і max(h, w) < 256 "
            "-> low_resolution",
            "mean < dark_mean -> too_dark; інакше mean > bright_mean -> too_bright",
            "std < low_std -> low_contrast",
            "lap_var < blur_lap_var -> blurry",
            "colorfulness >= color_severe -> not_xray_color (severe); інакше >= color_warn -> colored",
        ],
        "messages": dict(MESSAGES),
        "ood_unreliable": OOD_UNRELIABLE,
        "verdict_rule": "p_not_frontal >= ood_unreliable -> not_frontal (severe); "
        "інакше feature_score >= ood_unreliable "
        "-> unusual_image (severe); unreliable = є severe або ood_score >= ood_unreliable",
        "view_detector": vd,
        "note": "передбачення ніколи не блокуються — лише попередження (як в API)",
    }


def decoding_spec(cfg: dict) -> dict[str, Any]:
    from mediscan.models.captioner import SPECIALS

    dec = cfg.get("decoding") or {}
    return {
        "method": "greedy",
        "max_len": int(dec.get("max_len", 160)),
        "no_repeat_ngram": int(dec.get("no_repeat_ngram", 3)),
        "beam_size": int(dec.get("beam_size", 3)),
        "beam_note": "API використовує greedy; beam у пакеті не реалізовано (див. captioner._beam, якщо знадобиться)",
        "sos_prefix": int(cfg.get("sos_prefix", 1)),
        "special_tokens": {"pad": 0, "sos": 1, "eos": 2, "unk": 3, "n_special": len(SPECIALS), "names": list(SPECIALS)},
        "algorithm": [
            "g = concat(pooled, sigmoid(logits)) [1, 782]; spatial = features.flatten(2).transpose(1, 2) [1, 64, 768]",
            "start, memory = decoder.memory(g, spatial)",
            "seq = [sos] * sos_prefix; out = []",
            "повторити max_len разів: lp = log_softmax(decoder(start, memory, seq)); заборонити (-inf) токени, що "
            "утворили б n-граму (no_repeat_ngram), уже наявну серед out з id >= n_special; nxt = argmax(lp); "
            "eos -> стоп; інакше out += nxt, seq += nxt",
            "words = [vocab[t] for t in out]; текст = report_rules.detokenize(words); далі "
            "report_rules.postprocess_report(текст, levels, strip_comparisons, consistency)",
        ],
        "section": cfg.get("section"),
        "decoder": cfg.get("decoder"),
        "source_run": cfg.get("source_run"),
    }


# ---------------------------------------------------------------- головна функція
@torch.no_grad()
def export_app(out_dir: str | Path | None = None, n_check: int = 3, triage_boot: int = 1000) -> dict[str, Any]:
    from mediscan.api.app import load_settings
    from mediscan.data.preprocess import eval_transform
    from mediscan.export.rules_gen import generate_report_rules
    from mediscan.export.triage import bundle_triage, compute_triage
    from mediscan.models.registry import (
        _abs,
        champion_calibration,
        champion_specs,
        is_ensemble,
        load_champion,
        load_champion_model,
        nlp_config_path,
    )
    from mediscan.models.report_models import build_report_model
    from mediscan.paths import get_paths

    paths = get_paths()
    out = Path(out_dir) if out_dir else paths.root / "export" / "app_bundle"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    settings = load_settings()
    info = load_champion()
    if is_ensemble(info):
        raise ValueError("export-app: чемпіон — ансамбль; пакет підтримує лише одиночну модель")
    dev = torch.device("cpu")
    model, info = load_champion_model(dev)
    model.eval()
    spec = champion_specs(info)[0]
    check: dict[str, Any] = {"device": "cpu", "n_inputs": n_check}

    # ---- класифікатор
    wrap = ClassifierCam(model).eval()
    feats_hook: dict[str, torch.Tensor] = {}
    h = model.backbone.stages[-1].register_forward_hook(lambda m, i, o: feats_hook.__setitem__("f", o))
    tf = eval_transform(spec)
    xs = [tf(image=img)["image"].unsqueeze(0) for img in check_inputs(n_check, spec.img_size)]
    ref = [model(x) for x in xs]
    ref_f = []
    for x in xs:
        model(x)
        ref_f.append(feats_hook["f"].clone())
    h.remove()
    lg, ff, _ = wrap(xs[0])
    check["wrapper_vs_model_logits"] = _maxdiff(lg, ref[0])
    check["features_equal_stage_output"] = bool(torch.equal(ff, ref_f[0]))
    if not check["features_equal_stage_output"]:
        raise RuntimeError("forward_features != вихід stages[-1]: Grad-CAM-шар не збігається з виходом features")

    x0 = xs[0]
    with torch.enable_grad():
        traced = torch.jit.trace_module(wrap, {"forward": x0, "head": ff.detach()}, check_trace=False)
    ts_path = out / "classifier_cam.pt"
    torch.jit.save(traced, str(ts_path))
    ts = torch.jit.load(str(ts_path), map_location="cpu").eval()
    d_ts = {"logits": 0.0, "features": 0.0, "pooled": 0.0, "head_logits": 0.0}
    for x, r in zip(xs, ref, strict=True):
        a, f, p = ts(x)
        _, g, q = wrap(x)
        d_ts["logits"] = max(d_ts["logits"], _maxdiff(a, r))
        d_ts["features"] = max(d_ts["features"], _maxdiff(f, g))
        d_ts["pooled"] = max(d_ts["pooled"], _maxdiff(p, q))
        d_ts["head_logits"] = max(d_ts["head_logits"], _maxdiff(ts.head(f), r))
    check["torchscript_vs_pytorch"] = d_ts

    onnx_path = out / "classifier.onnx"
    torch.onnx.export(
        wrap,
        (x0,),
        str(onnx_path),
        input_names=["image"],
        output_names=["logits", "features", "pooled"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"}, "pooled": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    d_onnx = {"logits": 0.0, "features": 0.0, "pooled": 0.0}
    for x in xs:
        o = dict(zip(["logits", "features", "pooled"], sess.run(None, {"image": x.numpy()}), strict=True))
        r = dict(zip(["logits", "features", "pooled"], wrap(x), strict=True))
        for k in d_onnx:
            d_onnx[k] = max(d_onnx[k], _maxdiff(o[k], r[k]))
    o2 = sess.run(None, {"image": torch.cat(xs[:2]).numpy()})[0]  # батч 2
    d_onnx["batch2_logits"] = _maxdiff(o2, torch.cat(ref[:2]))
    check["onnx_vs_pytorch"] = d_onnx
    check["onnxruntime"] = ort.__version__

    # ---- NLP
    nlp_info: dict[str, Any] = {}
    if settings.get("nlp", True):
        cfg_path = Path(nlp_config_path())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("decoder") != "transformer":
            raise ValueError(f"export-app підтримує NLP-декодер transformer, а в models/nlp — {cfg.get('decoder')}")
        cap, vocab = build_report_model(cfg, cfg_path.parent, dev)
        enc_sd, cls_sd = cap.encoder.state_dict(), model.state_dict()
        same = set(enc_sd) == set(cls_sd) and all(torch.equal(enc_sd[k], cls_sd[k]) for k in cls_sd)
        if not same:
            raise RuntimeError("енкодер NLP ≠ класифікатор-чемпіон: пакету потрібна окрема мережа енкодера")
        step = torch.jit.script(DecoderStep(cap.decoder).eval())
        (out / "nlp").mkdir()
        dec_path = out / "nlp" / "decoder.pt"
        torch.jit.save(step, str(dec_path))
        step = torch.jit.load(str(dec_path), map_location="cpu").eval()
        vocab.save(out / "nlp" / "vocab.json")
        decoding = decoding_spec(cfg)
        _write_json(out / "nlp" / "decoding.json", decoding)

        from mediscan.export.standalone.bundle_runtime import greedy_decode

        same_tokens, max_step = True, 0.0
        for x in xs:
            words_ref = cap.generate(
                x,
                vocab,
                method="greedy",
                max_len=decoding["max_len"],
                sos_prefix=decoding["sos_prefix"],
                no_repeat_ngram=decoding["no_repeat_ngram"],
            )[0]
            a, f, p = ts(x)
            g = torch.cat((p, torch.sigmoid(a)), dim=1)
            sp = f.flatten(2).transpose(1, 2)
            toks = greedy_decode(step, g, sp, decoding, decoding["special_tokens"])
            words = [vocab.itos[t] for t in toks if t >= 4]
            same_tokens &= words == words_ref
            g2, sp2 = cap.spatial_and_global(x)
            s1, m1 = cap.decoder.memory(g2, sp2)
            seq = torch.tensor([[1, *toks[:20]]])
            max_step = max(max_step, _maxdiff(step(*step.memory(g, sp), seq), cap.decoder.logits(s1, m1, seq)[:, -1]))
        check["nlp"] = {"same_words_as_captioner_generate": bool(same_tokens), "step_logits_maxdiff": max_step}
        nlp_info = {
            "source_run": cfg.get("source_run"),
            "decoder": cfg.get("decoder"),
            "section": cfg.get("section"),
            "vocab_size": len(vocab),
            "encoder_equals_classifier": True,
            "best_val_loss": cfg.get("best_val_loss"),
            "promoted_at": cfg.get("promoted_at"),
        }

    # ---- JSON-описи і правила
    commit = git_commit(paths.root)
    _write_json(out / "preprocess.json", preprocess_spec(spec))
    _write_json(out / "labels.json", labels_spec())
    _write_json(out / "calibration.json", calibration_spec(info))
    _write_json(out / "thresholds.json", thresholds_spec(info, settings.get("threshold_method", "f1")))
    _write_json(out / "input_guard.json", input_guard_spec(settings, info))
    (out / "report_rules").mkdir()
    (out / "report_rules" / "report_rules.py").write_text(generate_report_rules(commit["commit"]), encoding="utf-8")
    run_dir = Path(_abs(info["run_dir"]))
    full = compute_triage(run_dir, champion_calibration(info), n_boot=triage_boot)
    _write_json(out / "triage.json", bundle_triage(full))
    shutil.copy2(STANDALONE / "bundle_runtime.py", out / "bundle_runtime.py")

    # ---- model card
    card = {
        "bundle_format": BUNDLE_FORMAT,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "repo": {"name": "breast-x-ray-analysis (дослідницький)", **commit},
        "classifier": {
            "run": info["run"],
            "arch": info["arch"],
            "weights_md5": info.get("weights_md5"),
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "input": [1, 3, spec.img_size, spec.img_size],
            "promoted_at": info.get("promoted_at"),
            "split_md5": info.get("split_md5"),
        },
        "nlp": nlp_info,
        "api_settings": {
            k: settings.get(k)
            for k in (
                "threshold_method",
                "strip_comparisons",
                "report_consistency",
                "cam_method",
                "nlp",
                "max_upload_mb",
            )
        },
        "metrics": model_metrics(run_dir, info, full),
        "export_check": check,
        "hardware_exported_on": {
            "cpu": platform.processor(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "license_note": (
            "Ваги похідні від MIMIC-CXR-JPG v2.1.0 (PhysioNet Credentialed Health Data License / DUA) і "
            "CheXpert-v1.0-small (Stanford Research Use Agreement): НЕ публікувати й не поширювати пакет, "
            "лише локальне використання автором для дипломної роботи. Не медичний виріб."
        ),
    }
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "model_card.json")
    card["files"] = {
        str(p.relative_to(out)).replace("\\", "/"): {"md5": md5(p), "bytes": p.stat().st_size} for p in files
    }
    _write_json(out / "model_card.json", card)
    return {"out": str(out), "check": check, "triage_selected": full["selected_score"], "files": card["files"]}


def model_metrics(run_dir: Path, info: dict, triage_full: dict) -> dict[str, Any]:
    """Метрики чемпіона з наявних файлів рану (жодних нових прогонів моделі): val/test AUROC, NIH, triage."""
    from mediscan.constants import LABELS
    from mediscan.evaluation.metrics import masked_auroc_per_class

    res: dict[str, Any] = {"val_macro_auroc_champion_json": info.get("val_auroc")}
    for split in ("val", "test"):
        f = run_dir / f"predictions_{split}.npz"
        if f.exists():
            d = np.load(f, allow_pickle=False)
            per = masked_auroc_per_class(d["labels"], d["logits"], list(LABELS))
            vals = [v for v in per.values() if v is not None]
            res[f"{split}_macro_auroc_14"] = round(float(np.mean(vals)), 4)
            res[f"{split}_n_images"] = len(d["labels"])
            res[f"{split}_per_class_auroc"] = {k: (None if v is None else round(float(v), 4)) for k, v in per.items()}
    res["test_note"] = (
        "test — з наявного кешу логітів predictions_test.npz (модель не переоцінювалась; вибір моделі, порогів, "
        "калібрування і triage-порогів — лише на val)"
    )
    nih = run_dir / "domains_nih.json"
    if nih.exists():
        d = json.loads(nih.read_text(encoding="utf-8"))["domains"].get("nih_test", {})
        res["nih_test"] = {
            "macro_auroc_10_classes": d.get("macro"),
            "macro_ci95": d.get("macro_ci"),
            "n_images": d.get("n_images"),
            "n_patients": d.get("n_patients"),
            "classes": d.get("valid_classes"),
        }
    res["triage_auroc"] = {
        k: {s: round(v["splits"][s]["auroc"], 4) for s in v["splits"]} for k, v in triage_full["scores"].items()
    }
    return res
