"""Крос-доменна оцінка `mediscan eval-domains --run X` (ран або ансамбль ens_*).

Домени (лише val-подібні; test MIMIC тут не використовується, правило 7):
- mimic_val                   — strict_val.csv (основна метрика, як у всіх ранах); для рану з val_source=mimic
                                береться його predictions_val.npz, тож число збігається з metrics.json;
- chexpert_val                — chexpert_v1/chexpert_val.csv: відкладені 5% пацієнтів CheXpert, мітки лейблера
                                (-1 маскується, як у MIMIC);
- chexpert_valid_radiologist  — офіційний valid CheXpert (202 фронтальні знімки, мітки консенсусу радіологів);
- nih_test (02.11, лише явно: --domains nih_test) — офіційний test NIH ChestX-ray14 (~25.6k знімків, data/nih.py):
                                ПОВНІСТЮ зовнішній домен (жодна наша модель NIH не бачила), але мітки теж
                                автоматичні (NLP зі звітів) і лише 10 з 14 класів; додаткові рядки (extra) — AUROC
                                нашого скору Lung Opacity проти NIH Infiltration і Lung Lesion проти Mass / Nodule
                                окремо.

Для кожного домену: per-class AUROC лише для класів із ≥ min_count позитивів І ≥ min_count негативів (решта —
«н/д»), macro по цих класах з bootstrap 95% CI по пацієнтах, і macro по СПІЛЬНИХ класах (валідних у всіх
доменах) — його можна порівнювати між доменами (з nih_test спільних класів менше: 4 класи в NIH замасковано,
тому NIH краще рахувати окремим запуском у domains_nih.json, --out-name).

ЧЕСНО: CheXpert — інша лікарня (Stanford), ніж MIMIC (Beth Israel), але моделі з CheXpert-претрейном або
змішаним train бачили пацієнтів CheXpert train. chexpert_val і radiologist-valid з ними не перетинаються за
пацієнтами, проте це той самий домен (апаратура, протоколи, лейблер). Для таких моделей CheXpert —
«не повністю зовнішній домен» (поле chexpert_exposure у domains.json). Повністю зовнішній — nih_test.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mediscan.constants import LABELS, UKR_LABELS
from mediscan.utils.logging import get_logger

log = get_logger(__name__)

DOMAINS = ("mimic_val", "chexpert_val", "chexpert_valid_radiologist", "nih_test")
DEFAULT_DOMAINS = DOMAINS[:3]  # nih_test — лише явно (потрібен mediscan data prep-nih)
DOMAIN_TITLES = {
    "mimic_val": "MIMIC val (свій домен)",
    "chexpert_val": "CheXpert val (лейблер)",
    "chexpert_valid_radiologist": "CheXpert valid (радіологи)",
    "nih_test": "NIH ChestX-ray14 test",
}
SHORT = {"mimic_val": "MIMIC", "chexpert_val": "CXP-val", "chexpert_valid_radiologist": "CXP-rad", "nih_test": "NIH"}
NIH_NOTE = (
    "NIH ChestX-ray14 — повністю зовнішній домен (жодна модель його не бачила), але мітки автоматичні (NLP зі "
    "звітів, шумні); Enlarged Cardiomediastinum, Fracture, Lung Opacity, Support Devices у NIH немає (маскуються)"
)
MIN_COUNT = 10


def domain_csv(paths, domain: str) -> tuple[Path, str]:
    from mediscan.data.chexpert import RADIOLOGIST_CSV, VAL_CSV

    if domain == "mimic_val":
        return Path(paths.split("strict_val.csv")), str(paths.images_root)
    if domain == "nih_test":
        from mediscan.data.nih import TEST_CSV

        f = Path(paths.nih_splits_root) / TEST_CSV
        if not f.exists():
            raise FileNotFoundError(f"{f}: спершу mediscan data prep-nih")
        return f, str(paths.nih_images_root)
    root = Path(paths.chexpert_splits_root)
    f = root / {"chexpert_val": VAL_CSV, "chexpert_valid_radiologist": RADIOLOGIST_CSV}[domain]
    if not f.exists():
        raise FileNotFoundError(f"{f}: спершу mediscan data prep-chexpert")
    return f, str(paths.chexpert_images_root)


def domain_frame(paths, domain: str, limit: int | None = None) -> tuple[pd.DataFrame, Path]:
    from mediscan.data.labels import load_labels

    csv, root = domain_csv(paths, domain)
    df = pd.read_csv(csv)
    if limit:
        df = df.head(limit).copy()
    df = load_labels(df)
    df["_images_root"] = root
    return df.reset_index(drop=True), csv


# ---------------------------------------------------------------- логіти
def _reuse_val_npz(member, df: pd.DataFrame) -> np.ndarray | None:
    """predictions_val.npz рану, якщо він рахувався на MIMIC val і на тих самих знімках (порядок dicom_id)."""
    from mediscan.evaluation.calibration import raw_logits
    from mediscan.evaluation.predict import load_predictions
    from mediscan.evaluation.targets import _run_config

    p = member.run_dir / "predictions_val.npz"
    if not p.exists() or (_run_config(member.run_dir).get("data") or {}).get("val_source", "mimic") != "mimic":
        return None
    pr = load_predictions(p)
    if "dicom_id" not in pr or len(pr["dicom_id"]) != len(df):
        return None
    ids = np.asarray(pr["dicom_id"]).astype(str)
    want = df["dicom_id"].astype(str).to_numpy()
    if not np.array_equal(ids, want):
        if set(ids) != set(want):
            return None
        pos = {d: i for i, d in enumerate(ids)}
        return raw_logits(pr)[[pos[d] for d in want]]
    return raw_logits(pr)


def member_domain_logits(
    member, domain: str, df: pd.DataFrame, csv: Path, device, cache: bool, batch_size: int, num_workers: int
) -> np.ndarray:
    from mediscan.evaluation.targets import (
        FrameDataset,
        cache_valid,
        infer_logits,
        load_logits,
        load_member_model,
        save_logits,
    )
    from mediscan.utils.hashing import file_md5

    if domain == "mimic_val" and cache:
        z = _reuse_val_npz(member, df)
        if z is not None:
            log.info("%s / %s: predictions_val.npz", member.run, domain)
            return z
    path = member.run_dir / f"predictions_{domain}.npz"
    meta = {
        "domain": domain,
        "weights_md5": member.weights_md5,
        "preprocess": member.spec.to_dict(),
        "csv_md5": file_md5(csv),
        "n": len(df),
    }
    if cache and cache_valid(path, meta):
        log.info("%s / %s: кеш %s", member.run, domain, path.name)
        return load_logits(path)
    log.info("%s / %s: інференс %d знімків на %s", member.run, domain, len(df), device)
    model = load_member_model(member, device)
    z = infer_logits(model, FrameDataset(df, "", member.spec), device, batch_size, num_workers)
    if cache:
        save_logits(
            path, z, df, {**meta, "run": member.run, "created_at": datetime.now().isoformat(timespec="seconds")}
        )
    return z.astype(np.float64)


# ---------------------------------------------------------------- метрики
def class_counts(labels: np.ndarray) -> dict[str, tuple[int, int]]:
    return {n: (int((labels[:, c] == 1).sum()), int((labels[:, c] == 0).sum())) for c, n in enumerate(LABELS)}


def valid_classes(labels: np.ndarray, min_count: int) -> list[str]:
    return [n for n, (p, q) in class_counts(labels).items() if p >= min_count and q >= min_count]


def score_domain(
    labels: np.ndarray, scores: np.ndarray, groups, valid: list[str], common: list[str], n_boot: int, seed: int = 42
) -> dict[str, Any]:
    from mediscan.evaluation.metrics import bootstrap_auroc_ci, masked_auroc_per_class

    per = masked_auroc_per_class(labels, scores, list(LABELS))
    counts = class_counts(labels)
    macro = float(np.mean([per[n] for n in valid])) if valid else None
    macro_common = float(np.mean([per[n] for n in common])) if common else None
    out: dict[str, Any] = {
        "n_images": len(labels),
        "n_patients": len(np.unique(np.asarray(groups).astype(str))),
        "valid_classes": valid,
        "macro": macro,
        "macro_common": macro_common,
        "per_class": {
            n: {"auroc": per[n] if n in valid else None, "pos": counts[n][0], "neg": counts[n][1]} for n in LABELS
        },
    }
    if n_boot and valid:
        ex_valid = [n for n in LABELS if n not in valid]
        ex_common = [n for n in LABELS if n not in common]
        ci = bootstrap_auroc_ci(
            labels,
            scores,
            list(LABELS),
            np.asarray(groups).astype(str),
            n_boot=n_boot,
            seed=seed,
            exclude_sets={"valid": ex_valid, "common": ex_common},
        )
        out["macro_ci"] = list(ci["macro_valid"])
        out["macro_common_ci"] = list(ci["macro_common"]) if common else None
        for n in valid:
            out["per_class"][n]["ci"] = list(ci["per_class"][n])
        out["n_boot"] = n_boot
    return out


def extra_rows(df: pd.DataFrame, scores: np.ndarray, groups, n_boot: int, seed: int = 42) -> dict[str, Any]:
    """Додаткові рядки NIH (data/nih.EXTRA_ROWS): AUROC нашого скору класу проти окремої мітки NIH, + CI."""
    from sklearn.metrics import roc_auc_score

    from mediscan.data.nih import EXTRA_ROWS

    out: dict[str, Any] = {}
    g = np.asarray(groups).astype(str)
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(g, return_inverse=True)
    idx_by = [np.flatnonzero(inv == i) for i in range(len(uniq))] if n_boot else []
    for col, ours in EXTRA_ROWS:
        if col not in df:
            continue
        y = df[col].to_numpy(dtype=float)
        s = scores[:, LABELS.index(ours)]
        pos, neg = int((y == 1).sum()), int((y == 0).sum())
        name = f"{col.removeprefix('nih_')} (NIH) <- скор {ours}"
        if min(pos, neg) == 0:
            out[name] = {"auroc": None, "pos": pos, "neg": neg}
            continue
        r: dict[str, Any] = {"auroc": float(roc_auc_score(y, s)), "pos": pos, "neg": neg}
        if n_boot:
            vals = []
            for _ in range(n_boot):
                ix = np.concatenate([idx_by[i] for i in rng.integers(0, len(uniq), size=len(uniq))])
                if 0 < y[ix].sum() < len(ix):
                    vals.append(roc_auc_score(y[ix], s[ix]))
            r["ci"] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None
        out[name] = r
    return out


def eval_domains(
    run: str,
    domains: tuple[str, ...] = DEFAULT_DOMAINS,
    device=None,
    n_boot: int = 1000,
    min_count: int = MIN_COUNT,
    limit: int | None = None,
    batch_size: int = 64,
    num_workers: int = 4,
    out_dir: Path | None = None,
    out_name: str = "domains.json",
) -> tuple[Path, dict]:
    """Логіти кожного члена на кожному домені (кеш у теці члена) -> метрики -> <run_dir>/domains.json.

    limit (smoke): лише перші N знімків домену, без кешу, результат у runs/_smoke/domains_<ран>/.
    """
    from mediscan.evaluation.targets import ensemble_logits, resolve_target
    from mediscan.paths import get_paths
    from mediscan.utils.device import get_device

    paths = get_paths()
    device = device or get_device()
    target = resolve_target(run)
    cache = not limit
    if out_dir is None:
        out_dir = target.run_dir if not limit else paths.runs_root / "_smoke" / f"domains_{target.name}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    frames: dict[str, pd.DataFrame] = {}
    for d in domains:
        df, csv = domain_frame(paths, d, limit)
        if target.kind == "ensemble" and d == "mimic_val" and cache:
            ens_z = _reuse_val_npz(target, df) if (target.run_dir / "predictions_val.npz").exists() else None
        else:
            ens_z = None
        if ens_z is not None:
            z = ens_z
        else:
            z = ensemble_logits(
                [member_domain_logits(m, d, df, csv, device, cache, batch_size, num_workers) for m in target.members]
            )
        raw[d] = (df[list(LABELS)].to_numpy(dtype=np.float32), z, df["subject_id"].astype(str).to_numpy())
        frames[d] = df

    valid = {d: valid_classes(y, min_count) for d, (y, _, _) in raw.items()}
    common = [n for n in LABELS if all(n in v for v in valid.values())]
    res: dict[str, Any] = {
        "run": target.name,
        "kind": target.kind,
        "members": [m.run for m in target.members],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "min_count": min_count,
        "limit": limit,
        "common_classes": common,
        "chexpert_exposure": target.chexpert_exposure,
        "chexpert_note": (
            "не повністю зовнішній домен: модель бачила пацієнтів CheXpert train (val/radiologist не перетинаються "
            "за пацієнтами, але це та сама лікарня)"
            if target.saw_chexpert
            else "модель не бачила CheXpert: CheXpert — зовнішній домен для неї"
        ),
        **({"nih_note": NIH_NOTE} if "nih_test" in raw else {}),
        "score": "AUROC інваріантний до калібрування: рахується на сирих логітах (ансамбль — середнє логітів членів)",
        "domains": {},
    }
    for d, (y, z, g) in raw.items():
        res["domains"][d] = {"title": DOMAIN_TITLES[d], **score_domain(y, z, g, valid[d], common, n_boot)}
        if d == "nih_test":
            res["domains"][d]["extra"] = extra_rows(frames[d], z, g, n_boot)
    out = out_dir / out_name
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return out, res


# ---------------------------------------------------------------- вивід
def _f(v, nd=4):
    return "н/д" if v is None else f"{v:.{nd}f}"


def _ci(ci):
    return "" if not ci or ci[0] is None else f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def format_domains(res: dict) -> str:
    ds = list(res["domains"])
    lines = [
        f"Ран: {res['run']} ({res['kind']}"
        + (f", члени: {', '.join(res['members'])}" if res["kind"] == "ensemble" else "")
        + ")",
        f"CheXpert: {res['chexpert_note']}",
    ]
    if res["chexpert_exposure"]:
        lines.append("  " + "; ".join(res["chexpert_exposure"]))
    if res.get("nih_note"):
        lines.append(f"NIH: {res['nih_note']}")
    lines.append("")
    head = f"{'домен':<30}{'знімків':>8}{'класів':>8}{'macro':>8}  {'95% CI':<18}{'спільні':>9}  {'95% CI':<18}"
    lines += [head, "-" * len(head)]
    for d in ds:
        r = res["domains"][d]
        lines.append(
            f"{r['title']:<30}{r['n_images']:>8}{len(r['valid_classes']):>8}{_f(r['macro']):>8}  "
            f"{_ci(r.get('macro_ci')):<18}{_f(r['macro_common']):>9}  {_ci(r.get('macro_common_ci')):<18}"
        )
    lines += ["", f"Спільні класи ({len(res['common_classes'])}): {', '.join(res['common_classes'])}", ""]
    head = f"{'клас':<30}" + "".join(f"{SHORT.get(d, d):>10}" for d in ds)
    lines += [head, "-" * len(head)]
    for n in LABELS:
        cells = []
        for d in ds:
            pc = res["domains"][d]["per_class"][n]
            cells.append(f"{_f(pc['auroc']):>10}")
        lines.append(f"{UKR_LABELS.get(n, n):<30}" + "".join(cells))
    lines.append(f"н/д — менше {res['min_count']} позитивів або негативів у домені; macro — по валідних класах домену.")
    for d in ds:
        extra = res["domains"][d].get("extra")
        if extra:
            lines += ["", f"Додаткові рядки {SHORT.get(d, d)} (не входять у macro):"]
            for name, r in extra.items():
                lines.append(
                    f"  {name:<44}{_f(r['auroc']):>8}  {_ci(r.get('ci')):<18} (pos {r['pos']}, neg {r['neg']})"
                )
    return "\n".join(lines)


def load_domains(run_dir: Path) -> dict | None:
    p = Path(run_dir) / "domains.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return None if d.get("limit") else d


def cached_target_logits(run: str, domain: str) -> dict | None:
    """Логіти рану / ансамблю на домені лише з кешів predictions_<domain>.npz членів (без інференсу); None — немає."""
    from mediscan.evaluation.targets import cache_valid, ensemble_logits, resolve_target

    target = resolve_target(run)
    zs, ref = [], None
    for m in target.members:
        p = m.run_dir / f"predictions_{domain}.npz"
        if not cache_valid(p, {"domain": domain, "weights_md5": m.weights_md5, "preprocess": m.spec.to_dict()}):
            return None
        with np.load(p, allow_pickle=False) as z:
            cur = {k: z[k] for k in ("logits", "labels", "dicom_id", "subject_id")}
        if ref is not None and not np.array_equal(ref["dicom_id"], cur["dicom_id"]):
            return None
        ref = ref or cur
        zs.append(cur["logits"].astype(np.float64))
    return {
        "logits": ensemble_logits(zs),
        "labels": ref["labels"],
        "dicom_id": ref["dicom_id"],
        "subject_id": ref["subject_id"],
    }


def compare_domains(run_a: str, run_b: str, n_boot: int = 1000, seed: int = 42, min_count: int = MIN_COUNT) -> dict:
    """Парний Δ macro (валідні класи домену) A − B на доменах CheXpert з кешів eval-domains."""
    from mediscan.evaluation.metrics import paired_bootstrap_delta

    out = {}
    for d in DOMAINS:
        if d == "mimic_val":
            continue  # MIMIC val — основне порівняння compare_runs
        a, b = cached_target_logits(run_a, d), cached_target_logits(run_b, d)
        if a is None or b is None:
            out[d] = None
            continue
        if not np.array_equal(a["dicom_id"], b["dicom_id"]):
            out[d] = None
            continue
        valid = valid_classes(a["labels"], min_count)
        res = paired_bootstrap_delta(
            a["labels"],
            a["logits"],
            b["logits"],
            list(LABELS),
            a["subject_id"].astype(str),
            n_boot=n_boot,
            seed=seed,
            exclude_sets={"valid": [n for n in LABELS if n not in valid]},
        )
        out[d] = {"macro": res["macro_valid"], "valid_classes": valid, "n_images": res["n_images"]}
    return out
