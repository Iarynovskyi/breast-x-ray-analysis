"""Звіт рану: report.md + report.html (self-contained, base64-картинки) + report_data.json.

Склад — docs/REFACTOR_PLAN.md, розділ 5.3: шапка, дані, навчання (F1–F4), результати на val
(таблиця 14 класів + F5–F12, F14, F16), пояснюваність (F13), автоматичні висновки, test лише з --final.

Вхід: <run_dir>/predictions_val.npz (mediscan predict --run RUN --split val), metrics.json, history.csv
(якщо є), thresholds.json, weights/champion.json. Звіт містить похідні зображення MIMIC (Grad-CAM):
НЕ комітити й не публікувати (PhysioNet DUA).
"""

from __future__ import annotations

import base64
import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mediscan.constants import LABELS, NON_PATHOLOGY, UKR_LABELS
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
TEMPLATES = Path(__file__).parent / "templates"
U_ONES_LAST_RUN = 37  # до run_037 включно мітки в train були частково U-Ones (CLAUDE.md, розділ 5)
LOW_AUROC = 0.70
HIGH_ECE = 0.10


# ---------------------------------------------------------------- допоміжне
def _run_number(name: str) -> int | None:
    m = re.match(r"^run_(\d{3})", name)
    return int(m.group(1)) if m else None


def label_regime(name: str) -> str:
    n = _run_number(name)
    if n is None:
        return "unknown"
    return "u_ones_contaminated" if n <= U_ONES_LAST_RUN else "restored"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run_config(run_dir: Path, metrics: dict):
    """Config рану: config.yaml (нові рани) або реконструкція зі старого metrics.json + поточного рецепту."""
    from mediscan.config import config_from_dict, deep_merge, read_yaml
    from mediscan.paths import project_root

    cfg_file = run_dir / "config.yaml"
    if cfg_file.exists():
        return config_from_dict(read_yaml(cfg_file)), False
    configs = project_root() / "configs"
    params = metrics.get("parameters") or {}
    arch = metrics.get("model_name") or params.get("model")
    merged = read_yaml(configs / "base.yaml")
    for ref in ("data/strict_v2", f"model/{arch}", "train/asl_default"):
        p = configs / f"{ref}.yaml"
        if p.exists():
            merged = deep_merge(merged, read_yaml(p))
    merged = deep_merge(
        merged,
        {
            "model": {"arch": arch},
            "train": {
                k: params[v]
                for k, v in (("epochs", "epochs"), ("batch_size", "batch_size"), ("lr", "lr"))
                if v in params
            },
            "runtime": {"seed": params.get("seed", 42)},
            "experiment": {"name": f"legacy:{run_dir.name}", "description": "реконструйовано з metrics.json"},
        },
    )
    return config_from_dict(merged), True


def reconstruct_lr(cfg, n_epochs: int) -> list[dict]:
    """LR по епохах за рецептом train_asl: linear probing, потім CosineAnnealingLR (крок після епохи)."""
    t, m = cfg.train, cfg.model
    rows = []
    T = max(t.epochs - t.warmup_epochs, 1)
    for e in range(n_epochs):
        if e < t.warmup_epochs:
            rows.append({"epoch": e + 1, "lr_head": t.lr * t.head_warmup_lr_mult, "lr_backbone": 0.0})
            continue
        k = e - t.warmup_epochs
        f = (1 + math.cos(math.pi * k / T)) / 2
        rows.append(
            {
                "epoch": e + 1,
                "lr_head": t.eta_min + (t.lr - t.eta_min) * f,
                "lr_backbone": t.eta_min + (t.lr * m.backbone_lr_mult - t.eta_min) * f,
            }
        )
    return rows


def _history(run_dir: Path, metrics: dict) -> tuple[dict, list[dict] | None]:
    cv = metrics.get("cv_metrics") or {}
    hist = {k: cv.get(k, []) for k in ("train_loss", "val_loss", "val_auroc")}
    per_class = cv.get("per_class_val_auroc")
    lr_rows = None
    hpath = run_dir / "history.csv"
    if hpath.exists():
        with open(hpath, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        lr_rows = [
            {"epoch": int(r["epoch"]), "lr_head": float(r["lr_head"]), "lr_backbone": float(r["lr_backbone"])}
            for r in rows
        ]
        if not per_class:
            per_class = [{k: (float(r[f"val_{k}"]) if r[f"val_{k}"] else None) for k in LABELS} for r in rows]
        hist["img_per_sec"] = float(np.mean([float(r["img_per_sec"]) for r in rows])) if rows else None
    hist["per_class_val_auroc"] = per_class
    return hist, lr_rows


def split_stats(paths) -> dict:
    out = {}
    for s in ("train", "val", "test"):
        df = pd.read_csv(paths.split(f"strict_{s}.csv"))
        lab = df[list(LABELS)]
        out[s] = {
            "rows": len(df),
            "patients": int(df["subject_id"].nunique()),
            "positive": {n: float((lab[n] == 1).mean()) for n in LABELS},
            "uncertain": {n: float((lab[n] == -1).mean()) for n in LABELS},
        }
    return out


def class_table(y, p, thresholds, ci, calib: dict | None = None) -> tuple[list[dict], dict]:
    from sklearn.metrics import average_precision_score

    from mediscan.evaluation.calibration import param_strings
    from mediscan.evaluation.metrics import masked_ece_per_class, masked_macro_weighted_auroc
    from mediscan.evaluation.thresholds import operating_points

    macro, weighted, per = masked_macro_weighted_auroc(y, p, list(LABELS))
    macro12, _, _ = masked_macro_weighted_auroc(y, p, list(LABELS), exclude=NON_PATHOLOGY)
    ops = operating_points(y, p, list(LABELS), thresholds)
    ece = masked_ece_per_class(y, p, list(LABELS))
    cparams = param_strings(calib) if calib else {}
    rows = []
    for i, k in enumerate(LABELS):
        m = y[:, i] != -1
        yt, yp = y[m, i], p[m, i]
        rows.append(
            {
                "name": k,
                "name_uk": UKR_LABELS[k],
                "auroc": per[k],
                "ci": (ci or {}).get(k),
                "auprc": float(average_precision_score(yt, yp)) if 0 < yt.sum() < len(yt) else None,
                "prevalence": float(yt.mean()),
                "n_pos": int(yt.sum()),
                "n_certain": int(m.sum()),
                "n_uncertain": int((~m).sum()),
                "threshold": float(thresholds.get(k, 0.5)),
                **ops[k],
                "ece": ece[k],
                # з калібруванням: ECE до (сирі sigmoid) і після (крос-фіт по пацієнтах, чесна оцінка)
                "ece_before": (calib or {}).get("ece_before", {}).get(k),
                "ece_after_cv": (calib or {}).get("ece_after_crossfit", {}).get(k),
                "temperature": ((calib or {}).get("temperature") or {}).get(k),
                "calib_param": cparams.get(k, "н/д"),
            }
        )
    return rows, {
        "macro_14": macro,
        "weighted_14": weighted,
        "macro_12": macro12,
        "per_class": per,
        "ops": ops,
        "ece": ece,
    }


REF_ROLE_UK = {"vs": "рану", "previous_champion": "попереднього чемпіона", "champion": "чемпіона"}


def resolve_reference(run_dir: Path, vs: str | None, cinfo: dict | None) -> dict | None:
    """З чим порівнювати ран у звіті (F5, F16, висновки).

    --vs Y -> Y; ран сам чемпіон -> previous_champion з champion.json; інакше -> чемпіон.
    """
    from mediscan.models import registry

    if vs:
        d = Path(registry.find_run_dir(vs))
        return {"run": d.name, "run_dir": d, "role": "vs", "val_auroc": None}
    if not cinfo:
        return None
    is_this = Path(registry._abs(cinfo["run_dir"])).resolve() == run_dir.resolve()
    if not is_this:
        return {
            "run": cinfo["run"],
            "run_dir": Path(registry._abs(cinfo["run_dir"])),
            "role": "champion",
            "val_auroc": cinfo.get("val_auroc"),
        }
    prev = cinfo.get("previous_champion")
    if prev and prev.get("run_dir"):
        return {
            "run": prev["run"],
            "run_dir": Path(registry._abs(prev["run_dir"])),
            "role": "previous_champion",
            "val_auroc": prev.get("val_auroc"),
        }
    return None


def _calib_method_uk(method: str | None) -> str:
    return {
        "platt": "Platt scaling",
        "per_class": "temperature scaling (по класах)",
        "global": "temperature scaling",
    }.get(method or "", str(method))


def conclusions(ctx: dict) -> list[str]:
    """Автоматичні висновки за правилами (без LLM)."""
    out = []
    s, champ, ref = ctx["summary"], ctx["champion"], ctx.get("reference") or {}
    paired = ref.get("paired")
    if paired:
        m = paired["macro_14"]
        lo, hi = m["ci"]
        verdict = "значуще краще" if lo > 0 else ("значуще гірше" if hi < 0 else "різниця статистично не підтверджена")
        txt = (
            f"Δ macro AUROC до {REF_ROLE_UK[ref['role']]} {ref['run']} (парний bootstrap по пацієнтах, "
            f"{paired['n_boot']} ресемплів, ті самі знімки val): {m['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}], "
            f"p(Δ ≤ 0) = {m['p_one_sided']:.3f} — {verdict}."
        )
        if paired["significantly_better"] or paired["significantly_worse"]:
            txt += (
                " Значуще краще: "
                + (", ".join(UKR_LABELS[k] for k in paired["significantly_better"]) or "—")
                + "; значуще гірше: "
                + (", ".join(UKR_LABELS[k] for k in paired["significantly_worse"]) or "—")
                + "."
            )
        out.append(txt)
    elif ref.get("macro_14") is not None:
        d = s["macro_14"] - ref["macro_14"]
        overlap = None
        if s.get("ci_macro_14") and ref.get("ci_macro_14"):
            a, b = s["ci_macro_14"], ref["ci_macro_14"]
            overlap = not (a[0] > b[1] or b[0] > a[1])
        txt = f"Δ macro AUROC до {REF_ROLE_UK[ref['role']]} {ref['run']} (непарно: {ref.get('error')}): {d:+.4f}"
        if overlap is not None:
            txt += (
                " — 95% CI перетинаються, різниця статистично не підтверджена"
                if overlap
                else " — 95% CI не перетинаються"
            )
        out.append(txt + ".")
    elif champ.get("is_this_run"):
        out.append(
            "Ран є поточним чемпіоном, а попереднього чемпіона в champion.json не записано: порівняння пропущено "
            f"(вкажи явно: mediscan report --run {ctx['run']} --vs RUN)."
        )
    low = [UKR_LABELS[r["name"]] + f" ({r['auroc']:.3f})" for r in ctx["rows"] if r["auroc"] and r["auroc"] < LOW_AUROC]
    out.append(f"Класи з AUROC < {LOW_AUROC:.2f}: " + (", ".join(low) if low else "немає") + ".")
    h = ctx["history"]
    if h.get("val_loss") and h.get("train_loss"):
        tl, vl, va = h["train_loss"], h["val_loss"], h["val_auroc"]
        gap = vl[-1] - tl[-1]
        rising = len(vl) >= 3 and vl[-1] > min(vl) + 0.002 and int(np.argmin(vl)) < len(vl) - 2
        plateau = len(va) >= 4 and (max(va[-3:]) - max(va[:-3])) < 0.002
        if rising and gap > 0.02:
            out.append(
                f"Ознаки перенавчання: val loss зростає після мінімуму (епоха {int(np.argmin(vl)) + 1}), "
                f"розрив val − train = {gap:.3f}."
            )
        elif abs(gap) < 0.01 and plateau:
            out.append(
                f"Train ≈ val (розрив {gap:+.3f}) і val AUROC на плато останні 3 епохи: модель, найімовірніше, "
                "недонавчається (рецепт/LR, див. CLAUDE.md P1-1)."
            )
        else:
            out.append(f"Явних ознак пере- чи недонавчання немає (розрив val − train = {gap:+.3f}).")
    out.extend(calibration_conclusions(ctx.get("calibration"), ctx["metrics"]["ece"], ctx["run"]))
    if champ.get("is_this_run"):
        out.append("Рішення про промоушн: ран уже є чемпіоном.")
    elif not champ.get("same_split", True):
        out.append("Рішення про промоушн: спліт відрізняється від чемпіона — порівнювати не можна.")
    elif champ.get("val_auroc") is not None:
        better = round(s["macro_14"], 4) > champ["val_auroc"]
        txt = f"Рішення про промоушн: {'кандидат (val кращий)' if better else 'не промоутити (val не кращий)'}"
        if paired and ref.get("role") == "champion":
            txt += "; різниця з чемпіоном " + (
                "значуща" if paired["macro_14"]["ci"][0] > 0 else "статистично не підтверджена"
            )
        out.append(txt + ".")
    if ctx["regime"] == "u_ones_contaminated":
        out.append(
            "Ран натреновано на частково U-Ones мітках (до відновлення 21.10); оцінка тут — на відновлених "
            "мітках val, тож вона чесна, але навчання не відтворює поточний рецепт міток."
        )
    return out


def calibration_conclusions(calib: dict | None, ece_raw: dict, run: str) -> list[str]:
    """Висновки про калібрування: що зроблено, параметри на межі, і що рекомендувати далі.

    Некалібрований ран -> рекомендація калібрувати; уже відкалібрований -> рекомендація temperature scaling
    НЕ друкується; якщо ECE після (крос-фіт) > 0.10 і метод не Platt -> рекомендується Platt.
    """
    from mediscan.evaluation.calibration import boundary_warnings

    out = []
    if not calib:
        bad = [UKR_LABELS[k] + f" ({v:.2f})" for k, v in ece_raw.items() if v is not None and v > HIGH_ECE]
        out.append(
            (
                "Ран не відкалібровано; ECE > 0.10 у класах: " + ", ".join(bad) + ". Рекомендовано калібрування на val "
                f"перед використанням ймовірностей в API: mediscan calibrate --run {run} --method platt."
            )
            if bad
            else "Калібрування прийнятне без post-hoc корекції: ECE ≤ 0.10 у всіх класах."
        )
        return out
    mm = calib["mean"]
    out.append(
        f"Калібрування — {_calib_method_uk(calib.get('method'))}: середній ECE {mm['ece_before']:.3f} -> "
        f"{mm['ece_after_crossfit']:.3f} (крос-фіт по пацієнтах; in-sample {mm['ece_after_insample']:.3f}), "
        f"NLL {mm['nll_before']:.4f} -> {mm['nll_after']:.4f}. AUROC не змінився (монотонне перетворення); "
        "пороги — на відкаліброваній шкалі."
    )
    for w in boundary_warnings(calib):
        out.append("⚠ " + w)
    bad = [
        UKR_LABELS[k] + f" ({v:.2f})"
        for k, v in (calib.get("ece_after_crossfit") or {}).items()
        if v is not None and v > HIGH_ECE
    ]
    if not bad:
        out.append("Після калібрування ECE ≤ 0.10 у всіх класах.")
    elif calib.get("method") != "platt":
        out.append(
            "Навіть після калібрування ECE > 0.10 у класах: " + ", ".join(bad) + ". Temperature scaling лише масштабує "
            f"логіти й не виправляє зсув: рекомендовано Platt (mediscan calibrate --run {run} --method platt)."
        )
    else:
        out.append(
            "Навіть після Platt ECE > 0.10 у класах: " + ", ".join(bad) + ". Ймовірності цих класів в API "
            "трактувати як бали ризику, а не як частоти."
        )
    return out


def _b64(path: Path, max_width: int = 1600) -> str:
    """PNG для вбудовування в HTML: зменшений до max_width (файли 300 dpi для диплома лишаються як є)."""
    import io

    from PIL import Image

    with Image.open(path) as im:
        if im.width > max_width:
            im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        if "gradcam" in Path(path).parts:  # знімки + теплові карти: JPEG
            im.convert("RGB").save(buf, format="JPEG", quality=85, optimize=True)
            mime = "image/jpeg"
        else:  # діаграми: мало кольорів -> палітра 256, у рази менше
            im.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(
                buf, format="PNG", optimize=True
            )
            mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------- основна функція
def build_run_report(
    run: str,
    final: bool = False,
    cam: bool = True,
    cam_method: str = "gradcam",
    n_boot: int = 1000,
    vs: str | None = None,
) -> dict[str, Path]:
    """vs: з яким раном порівнювати (F5, F16, висновки); дефолт — чемпіон, а для самого чемпіона — попередній."""
    import jinja2

    from mediscan.evaluation.metrics import bootstrap_auroc_ci
    from mediscan.evaluation.predict import load_predictions, predict_run, run_arch
    from mediscan.evaluation.thresholds import compute_thresholds
    from mediscan.models import registry
    from mediscan.paths import get_paths
    from mediscan.reporting import figures as F
    from mediscan.training.cv_trainer import resolved_hparams
    from mediscan.utils.hashing import file_md5, files_md5

    paths = get_paths()
    run_dir = Path(registry.find_run_dir(run))
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    metrics = _read_json(run_dir / "metrics.json")
    arch = run_arch(run_dir)
    from mediscan.evaluation.ensemble import is_ensemble_dir, load_members, predict_ensemble

    ens = load_members(run_dir) if is_ensemble_dir(run_dir) else None
    if ens:  # ансамбль: препроцесинг і дані — як у першого члена; гіперпараметри — склад ансамблю
        member0 = Path(registry.find_run_dir(ens["members"][0]["run"]))
        cfg, cfg_reconstructed = run_config(member0, _read_json(member0 / "metrics.json"))
        hparams = {
            "тип": "ансамбль без перетренування: середнє сирих логітів членів",
            **{
                f"член {i + 1}": f"{m['run']} ({m['arch']}, val macro {m['val_macro_14']:.4f})"
                for i, m in enumerate(ens["members"])
            },
            "калібрування": ens.get("calibration_method"),
            "img_size": cfg.data.img_size,
        }
    else:
        member0 = None
        cfg, cfg_reconstructed = run_config(run_dir, metrics)
        hparams = resolved_hparams(cfg)

    pred_path = run_dir / "predictions_val.npz"
    if not pred_path.exists():
        raise FileNotFoundError(f"Немає {pred_path}. Спершу: mediscan predict --run {run_dir.name} --split val")
    preds = load_predictions(pred_path)
    calib_path = run_dir / "temperature.json"
    calibration = _read_json(calib_path) if calib_path.exists() else None
    from mediscan.evaluation.calibration import METHOD_UK, boundary_warnings, normalize_spec

    calib_spec = normalize_spec(calibration) if calibration else None
    if calib_spec is None:
        calibration = None
    else:  # старий temperature.json (run_039/040) теж підходить
        calibration["method"] = calib_spec["method"]
        calibration["params"] = calib_spec["params"]
        calibration["method_uk"] = METHOD_UK.get(calib_spec["method"], calib_spec["method"])
        calibration["warnings"] = boundary_warnings(calib_spec)
        for w in calibration["warnings"]:
            log.warning("Калібрування %s: %s", run_dir.name, w)
    y, p = preds["labels"], preds["probs"]
    cur_val_md5 = file_md5(paths.split("strict_val.csv"))
    meta = preds.get("meta") or {}
    if meta.get("split_md5") and meta["split_md5"] != cur_val_md5:
        log.warning("predictions_val.npz пораховано на іншому strict_val.csv — перерахуй mediscan predict")

    thr_path = run_dir / "thresholds.json"
    if thr_path.exists():
        thresholds, thr_src = _read_json(thr_path), "thresholds.json рану (Youden на val)"
    else:
        thresholds, thr_src = compute_thresholds(y, p, list(LABELS)), "пораховано зараз (Youden на val)"

    log.info("Bootstrap CI (%d ресемплів по пацієнтах)...", n_boot)
    ci = bootstrap_auroc_ci(
        y, p, list(LABELS), groups=preds["subject_id"], n_boot=n_boot, exclude_sets={"12": NON_PATHOLOGY}
    )
    rows, m = class_table(y, p, thresholds, ci["per_class"], calibration)
    summary = {
        "macro_14": m["macro_14"],
        "weighted_14": m["weighted_14"],
        "macro_12": m["macro_12"],
        "ci_macro_14": ci["macro"],
        "ci_macro_12": ci["macro_12"],
        "ci_weighted_14": ci["weighted"],
        "n": len(y),
        "patients": int(ci["n_patients"]),
        "macro_14_consistent": None,
        "macro_12_consistent": None,
    }
    if "study_id" in preds:  # друга метрика: val без «порожнього батька при позитивній дитині»
        from mediscan.evaluation.rescore import try_consistent

        cons = try_consistent(y, p, preds["subject_id"], preds["study_id"])
        if cons:
            summary.update(
                macro_14_consistent=cons["macro_14_consistent"],
                macro_12_consistent=cons["macro_12_consistent"],
                n_masked_consistent=cons["n_masked"],
            )

    # чемпіон (статус) і опорний ран для порівняння (--vs / попередній чемпіон / чемпіон)
    champ: dict[str, Any] = {}
    cinfo = None
    try:
        cinfo = registry.load_champion()
        champ = {
            "run": cinfo["run"],
            "arch": cinfo["arch"],
            "val_auroc": cinfo.get("val_auroc"),
            "is_this_run": Path(registry._abs(cinfo["run_dir"])).resolve() == run_dir.resolve(),
            "same_split": cinfo.get("split_md5") == files_md5(paths.splits_root),
            "previous": (cinfo.get("previous_champion") or {}).get("run"),
        }
    except FileNotFoundError:
        champ = {}
    reference: dict[str, Any] = {}
    ref = resolve_reference(run_dir, vs, cinfo)
    if ref and ref["run_dir"].resolve() == run_dir.resolve():
        log.warning("Опорний ран збігається з цим раном — порівняння пропущено")
        ref = None
    if ref:
        reference = {"run": ref["run"], "role": ref["role"], "role_uk": REF_ROLE_UK[ref["role"]]}
        rnpz = ref["run_dir"] / "predictions_val.npz"
        if not rnpz.exists():
            reference["error"] = f"немає predictions_val.npz у {ref['run']}"
            log.warning("Порівняння з %s пропущено: %s", ref["run"], reference["error"])
        else:
            rp = load_predictions(rnpz)
            _, rm = class_table(rp["labels"], rp["probs"], {}, None)
            reference.update(macro_14=rm["macro_14"], per_class=rm["per_class"])
            from mediscan.evaluation.compare import IncomparableRuns, compare_predictions, comparison_summary

            try:
                full = compare_predictions(preds, rp, n_boot=n_boot, names=(run_dir.name, ref["run"]))
                reference["paired"] = comparison_summary(full)
                reference["paired_per_class"] = {k: v["ci"] for k, v in full["per_class"].items()}
                reference["delta_per_class"] = {k: v["delta"] for k, v in full["per_class"].items()}
            except IncomparableRuns as e:  # інший спліт / набір знімків: лише непарне порівняння
                reference["error"] = str(e)
                rci = bootstrap_auroc_ci(
                    rp["labels"], rp["probs"], list(LABELS), groups=rp["subject_id"], n_boot=n_boot
                )
                reference["ci_macro_14"] = rci["macro"]

    history, lr_rows = _history(run_dir, metrics)
    va = history.get("val_auroc") or []
    best_epoch = int(np.argmax(va)) + 1 if va else None
    stats = split_stats(paths)
    views = preds.get("ViewPosition")

    # ---------------------------------------------------------------- фігури
    figs: list[dict] = []

    def add(fid, title, path, note=None):
        figs.append({"id": fid, "title": title, "path": path, "note": note})

    if ens:
        for fid, title in (
            ("F1", "Функція втрат"),
            ("F2", "Val macro AUROC по епохах"),
            ("F3", "LR по групах параметрів"),
            ("F4", "Val AUROC по класах і епохах"),
        ):
            add(fid, title, None, "Ансамбль не тренується: криві навчання — у звітах членів")
    if va:
        add("F1", "Функція втрат", F.f1_loss(history, fig_dir / "F01_loss.png", cfg.train.warmup_epochs, best_epoch))
        add(
            "F2",
            "Val macro AUROC по епохах",
            F.f2_auroc(history, fig_dir / "F02_val_auroc.png", cfg.train.warmup_epochs, best_epoch),
            None if history.get("per_class_val_auroc") else "core-12 по епохах недоступний: per-class не логувався",
        )
        rec = lr_rows is None
        add(
            "F3",
            "LR по групах параметрів",
            F.f3_lr(lr_rows or reconstruct_lr(cfg, len(va)), fig_dir / "F03_lr.png", reconstructed=rec),
            "Реконструйовано з рецепту train_asl (припущення: рецепт на 24.10)" if rec else None,
        )
    if not ens:
        f4 = F.f4_perclass_heatmap(history.get("per_class_val_auroc"), fig_dir / "F04_perclass_epochs.png")
        add(
            "F4",
            "Val AUROC по класах і епохах",
            f4,
            None if f4 else "Немає даних: до фази 3 per-class AUROC по епохах не зберігався",
        )
    add(
        "F5",
        "AUROC по класах з 95% CI",
        F.f5_perclass_bar(
            m["per_class"],
            ci["per_class"],
            fig_dir / "F05_perclass_auroc.png",
            reference.get("per_class"),
            reference.get("run", ""),
        ),
    )
    add("F6", "ROC-криві", F.f6_roc_grid(y, p, thresholds, fig_dir / "F06_roc.png"))
    add("F7a", "PR-криві", F.f7_pr_grid(y, p, fig_dir / "F07a_pr.png"))
    add("F7b", "AUROC/AUPRC vs поширеність", F.f7_vs_prevalence(y, p, fig_dir / "F07b_vs_prevalence.png"))
    add(
        "F8",
        "Калібрування" + (f" до і після ({calibration['method_uk']})" if calibration else ""),
        F.f8_reliability(y, p, fig_dir / "F08_reliability.png", p_raw=preds.get("probs_raw") if calibration else None),
    )
    add("F9", "Розподіли ймовірностей", F.f9_distributions(y, p, thresholds, fig_dir / "F09_distributions.png"))
    add("F10", "Робочі точки на порогах", F.f10_threshold_table(thresholds, m["ops"], fig_dir / "F10_thresholds.png"))
    add("F11", "Матриця співпояв", F.f11_cooccurrence(y, p, thresholds, fig_dir / "F11_cooccurrence.png"))
    add("F12", "«Чиста» матриця помилок", F.f12_pure(y, p, thresholds, fig_dir / "F12_pure_confusion.png"))
    sub = F.subgroup_auroc(y, p, views) if views is not None else {}
    counts = {g: int((np.asarray(views) == g).sum()) for g in sub} if sub else {}
    f14 = F.f14_subgroups(sub, counts, fig_dir / "F14_ap_pa.png") if sub else None
    add("F14", "Підгрупи AP vs PA", f14, None if f14 else "Немає ViewPosition у predictions_val.npz")
    add("F15", "Поширеність міток по сплітах", F.f15_data(stats, fig_dir / "F15_data.png"))
    if reference.get("per_class"):
        add(
            "F16",
            f"Δ до {reference['role_uk']} по класах",
            F.f16_delta(
                m["per_class"],
                reference["per_class"],
                fig_dir / "F16_delta_champion.png",
                reference["run"],
                ci=reference.get("paired_per_class"),
                role=reference["role_uk"],
            ),
            "Вуса — 95% CI парного bootstrap по пацієнтах"
            if reference.get("paired_per_class")
            else f"Без CI: {reference.get('error')}",
        )
    elif champ.get("is_this_run"):
        add(
            "F16",
            "Δ до попереднього чемпіона по класах",
            None,
            f"Попереднього чемпіона не записано в champion.json: mediscan report --run {run_dir.name} --vs RUN",
        )
    else:
        add("F16", "Δ до чемпіона по класах", None, reference.get("error") or "Немає чемпіона")

    cam_figs: list[dict] = []
    cam_note = None
    if cam:
        if "jpg_path" not in preds:
            log.warning("У predictions_val.npz немає jpg_path — Grad-CAM пропущено (перерахуй mediscan predict)")
        else:
            from mediscan.data.preprocess import spec_from_run
            from mediscan.explain.gradcam import render_gallery
            from mediscan.utils.device import get_device

            device = get_device()
            if ens:  # Grad-CAM — по першому члену (ймовірності/пороги галереї — ансамблю)
                m0 = ens["members"][0]
                model = registry.build_model(m0["arch"], str(member0 / "best.pth"), device)
                cam_note = (
                    f"Grad-CAM побудовано по першому члену ансамблю ({m0['run']}, {m0['arch']}); "
                    "приклади TP/FP/FN обрано за ймовірностями й порогами ансамблю."
                )
            else:
                model = registry.build_model(arch, str(run_dir / "best.pth"), device)
            cam_figs = render_gallery(
                model,
                preds,
                thresholds,
                paths.images_root,
                fig_dir / "gradcam",
                device,
                method=cam_method,
                is_xrv=(ens["members"][0]["arch"] if ens else arch) == "xrv_densenet121",
                spec=spec_from_run(member0 if ens else run_dir),
            )

    test_block = None
    if final:
        tp = run_dir / "predictions_test.npz"
        if not tp.exists():
            (predict_ensemble if ens else predict_run)(run_dir.name, "test", final=True)
        tpr = load_predictions(tp)
        trows, tm = class_table(tpr["labels"], tpr["probs"], thresholds, None)
        test_block = {"rows": trows, "macro_14": tm["macro_14"], "macro_12": tm["macro_12"], "n": len(tpr["labels"])}

    env = _read_json(run_dir / "env.json")
    manifest = _read_json(run_dir / "split_manifest.json")
    ctx = {
        "run": run_dir.name,
        "arch": arch,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "date": metrics.get("run_date")
        or datetime.fromtimestamp((run_dir / "best.pth").stat().st_mtime).date().isoformat(),
        "duration": metrics.get("duration"),
        "git": metrics.get("git_commit") or (env.get("git") or {}).get("commit"),
        "gpu": (env.get("torch") or {}).get("gpu"),
        "hparams": hparams,
        "cfg_reconstructed": cfg_reconstructed,
        "experiment": cfg.experiment.name,
        "regime": label_regime(member0.name if ens else run_dir.name),
        "kind": "ensemble" if ens else "single",
        "members": [m["run"] for m in ens["members"]] if ens else None,
        "cam_note": cam_note,
        "split_md5": manifest.get("md5") or files_md5(paths.splits_root),
        "stats": stats,
        "uncertain_policy": cfg.data.uncertain_policy,
        "img_size": cfg.data.img_size,
        "history": history,
        "best_epoch": best_epoch,
        "epochs_run": "—" if ens else len(va),
        "epochs_planned": "—" if ens else cfg.train.epochs,
        "summary": summary,
        "rows": rows,
        "metrics": m,
        "thresholds_source": thr_src,
        "champion": champ,
        "reference": reference,
        "figs": figs,
        "cam_figs": cam_figs,
        "cam_method": cam_method,
        "test": test_block,
        "final": final,
        "pred_meta": meta,
        "calibration": calibration,
    }
    ctx["conclusions"] = conclusions(ctx)

    jenv = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATES)),
        autoescape=jinja2.select_autoescape(["html"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    jenv.filters["f4"] = lambda v: "н/д" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"
    jenv.filters["f3"] = lambda v: "н/д" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"
    jenv.filters["pct"] = lambda v: "н/д" if v is None else f"{v * 100:.1f}%"
    jenv.filters["ci"] = lambda c: "н/д" if not c or c[0] is None else f"[{c[0]:.3f}, {c[1]:.3f}]"
    jenv.filters["rel"] = lambda pth: Path(pth).relative_to(run_dir).as_posix()
    jenv.filters["b64"] = lambda pth: _b64(Path(pth))
    jenv.filters["uk"] = lambda k: UKR_LABELS.get(k, k)

    md_path = run_dir / "report.md"
    html_path = run_dir / "report.html"
    md_path.write_text(jenv.get_template("run_report.md.j2").render(**ctx), encoding="utf-8")
    html_path.write_text(jenv.get_template("run_report.html.j2").render(**ctx), encoding="utf-8")
    data = {
        k: ctx[k]
        for k in (
            "run",
            "arch",
            "regime",
            "summary",
            "rows",
            "thresholds_source",
            "conclusions",
            "best_epoch",
            "epochs_run",
            "split_md5",
            "kind",
            "members",
        )
    }
    data["champion"] = champ
    data["reference"] = {k: v for k, v in reference.items() if k not in ("per_class", "paired_per_class")}
    data["calibration"] = (
        None
        if not calibration
        else {
            "method": calibration["method"],
            **calibration["mean"],
            "params": calibration["params"],
            "warnings": calibration["warnings"],
        }
    )
    (run_dir / "report_data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    log.info("Звіт: %s", html_path)
    return {"html": html_path, "md": md_path, "data": run_dir / "report_data.json"}
