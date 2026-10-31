"""`mediscan ensemble RUN1 RUN2 ... [--tag TAG]`: ансамбль наявних ранів без перетренування і без GPU.

Створює <runs_root>/ens_NNN_<tag>/:
    members.json         рани-члени, архітектури, md5 ваг, val macro кожного
    predictions_val.npz  logits = середнє СИРИХ логітів членів; probs — відкалібровані (Platt), probs_raw
    temperature.json     калібрування на val (як у звичайного рану; назва файлу історична)
    thresholds.json      Youden на val (на відкаліброваній шкалі) + thresholds_report.json
    metrics.json         macro-14 / core-12 / weighted з bootstrap CI, парний Δ до найкращого члена
    summary.txt
Члени мають бути пораховані на тому самому strict_val.csv (md5) і з тими самими dicom_id.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mediscan.constants import LABELS, NON_PATHOLOGY
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
_ENS_RE = re.compile(r"^ens_(\d{3})(?:_|$)")
ID_COLUMNS = ("dicom_id", "subject_id", "study_id", "ViewPosition", "jpg_path")


def is_ensemble_dir(run_dir: str | Path) -> bool:
    return (Path(run_dir) / "members.json").exists()


def load_members(run_dir: str | Path) -> dict:
    return json.loads((Path(run_dir) / "members.json").read_text(encoding="utf-8"))


def next_ensemble_dir(runs_root: Path, tag: str) -> Path:
    from mediscan.training.pipeline import _slug

    runs_root.mkdir(parents=True, exist_ok=True)
    nums = [int(m.group(1)) for d in runs_root.iterdir() if (m := _ENS_RE.match(d.name))]
    d = runs_root / f"ens_{max(nums, default=0) + 1:03d}_{_slug(tag)}"
    d.mkdir(parents=False, exist_ok=False)
    return d


def _short(name: str) -> str:
    m = re.match(r"^run_(\d{3})", name)
    return m.group(1) if m else name


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def collect_member_predictions(runs: list[str], split: str = "val") -> tuple[list[Path], list[dict], str | None]:
    """Передбачення членів, вирівняні за dicom_id першого; перевіряє md5 спліту й однаковий препроцесинг."""
    from mediscan.evaluation.compare import IncomparableRuns, align_predictions, load_run_predictions, split_md5_of
    from mediscan.evaluation.predict import run_arch

    if len(runs) < 2:
        raise ValueError("Ансамбль потребує щонайменше 2 рани")
    dirs, preds = [], []
    for r in runs:
        d, p = load_run_predictions(r, split)
        if is_ensemble_dir(d):
            raise ValueError(f"{d.name} уже є ансамблем — вкажи його члени напряму")
        dirs.append(d)
        preds.append(p)
    if len({d.resolve() for d in dirs}) != len(dirs):
        raise ValueError("Один і той самий ран указано двічі")
    md5s = {d.name: split_md5_of(d, p, split) for d, p in zip(dirs, preds, strict=True)}
    known = {v for v in md5s.values() if v}
    if len(known) > 1:
        raise IncomparableRuns(f"Рани пораховані на різних strict_{split}.csv: {md5s}")
    xrv = {run_arch(d) == "xrv_densenet121" for d in dirs}
    if len(xrv) > 1:
        raise ValueError("Не можна змішувати xrv_densenet121 з іншими архітектурами: різний препроцесинг входу")
    aligned = [preds[0]]
    for d, p in zip(dirs[1:], preds[1:], strict=True):
        al = align_predictions(preds[0], p, (dirs[0].name, d.name))
        aligned.append(
            {k: (v[al["order_b"]] if isinstance(v, np.ndarray) and v.ndim >= 1 else v) for k, v in p.items()}
        )
    return dirs, aligned, next(iter(known), None)


def mean_logits(aligned: list[dict]) -> np.ndarray:
    from mediscan.evaluation.calibration import raw_logits

    return np.mean([raw_logits(p) for p in aligned], axis=0)


def create_ensemble(
    runs: list[str],
    tag: str | None = None,
    method: str = "platt",
    n_boot: int = 1000,
    runs_root: Path | None = None,
) -> Path:
    from mediscan.data.preprocess import spec_from_run
    from mediscan.evaluation.calibration import apply_calibration, apply_temperature, calibrate
    from mediscan.evaluation.compare import compare_predictions, comparison_summary
    from mediscan.evaluation.metrics import bootstrap_auroc_ci, masked_macro_weighted_auroc
    from mediscan.evaluation.predict import run_arch, save_predictions
    from mediscan.evaluation.thresholds import compute_thresholds, operating_points
    from mediscan.models.registry import _rel, run_split_md5
    from mediscan.paths import get_paths
    from mediscan.utils.hashing import file_md5

    dirs, aligned, val_md5 = collect_member_predictions(runs)
    runs_root = Path(runs_root or get_paths().runs_root)
    ens_dir = next_ensemble_dir(runs_root, tag or "-".join(_short(d.name) for d in dirs))
    log.info("Ансамбль %s: %s", ens_dir.name, ", ".join(d.name for d in dirs))

    y = aligned[0]["labels"]
    groups = aligned[0]["subject_id"]
    names = list(LABELS)
    members = []
    for d, p in zip(dirs, aligned, strict=True):
        w = d / "best.pth"
        macro, _, _ = masked_macro_weighted_auroc(y, p["probs"], names)
        members.append(
            {
                "run": d.name,
                "run_dir": _rel(str(d)),
                "arch": run_arch(d),
                "weights": _rel(str(w)) if w.exists() else None,
                "weights_md5": file_md5(w) if w.exists() else None,
                "val_macro_14": round(macro, 4),
                "preprocess": spec_from_run(d).to_dict(),  # кожен член — зі своїм img_size / CLAHE
            }
        )
    _write_json(
        ens_dir / "members.json",
        {
            "kind": "ensemble",
            "combine": "mean_raw_logits",
            "calibration_method": method,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "split_md5_val": val_md5,
            "members": members,
        },
    )

    logits = mean_logits(aligned)
    calib = calibrate(logits, y, groups, method) if method != "none" else None
    if calib:
        _write_json(ens_dir / "temperature.json", calib)
    probs = apply_calibration(logits, calib)
    ids = pd.DataFrame({k: aligned[0][k] for k in ID_COLUMNS if k in aligned[0]})
    save_predictions(
        ens_dir / "predictions_val.npz",
        probs,
        y,
        ids,
        logits=logits,
        probs_raw=apply_temperature(logits, None) if calib else None,
        meta={
            "run": ens_dir.name,
            "split": "val",
            "ensemble": True,
            "members": [m["run"] for m in members],
            "split_md5": val_md5,
            "calibrated": calib is not None,
            "calibration_method": method if calib else None,
        },
    )
    thresholds = compute_thresholds(y, probs, names, method="youden")
    _write_json(ens_dir / "thresholds.json", thresholds)
    _write_json(
        ens_dir / "thresholds_report.json",
        {
            "method": "youden",
            "split": "val",
            "thresholds": thresholds,
            "operating_points": operating_points(y, probs, names, thresholds),
        },
    )

    macro, weighted, per_class = masked_macro_weighted_auroc(y, probs, names)
    macro12, _, _ = masked_macro_weighted_auroc(y, probs, names, exclude=NON_PATHOLOGY)
    ci = bootstrap_auroc_ci(y, probs, names, groups, n_boot=n_boot, exclude_sets={"12": NON_PATHOLOGY})
    best_i = int(np.argmax([m["val_macro_14"] for m in members]))
    vs_best = comparison_summary(
        compare_predictions(
            {"labels": y, "probs": probs, "dicom_id": ids["dicom_id"].to_numpy(), "subject_id": groups},
            aligned[best_i],
            n_boot=n_boot,
            names=(ens_dir.name, members[best_i]["run"]),
        )
    )
    member_metrics = (
        json.loads((dirs[0] / "metrics.json").read_text(encoding="utf-8"))
        if (dirs[0] / "metrics.json").exists()
        else {}
    )
    metrics = {
        "run_name": ens_dir.name,
        "kind": "ensemble",
        "model_name": "ensemble",
        "run_date": datetime.now().date().isoformat(),
        "members": members,
        "combine": "mean_raw_logits",
        "split_md5": run_split_md5(str(dirs[0])) or member_metrics.get("split_md5"),
        "img_size": (member_metrics.get("config") or {}).get("img_size", 256),
        "val_summary": {
            "macro_auroc_14": macro,
            "weighted_auroc_14": weighted,
            "macro_auroc_12": macro12,
            "ci_macro_14": ci["macro"],
            "ci_macro_12": ci["macro_12"],
            "per_class": per_class,
            "n": len(y),
            "n_boot": n_boot,
        },
        "vs_best_member": vs_best,
        "optimal_thresholds": thresholds,
        "calibration": None if calib is None else {"method": method, **calib["mean"]},
        "cv_metrics": {},
    }
    _write_json(ens_dir / "metrics.json", metrics)

    d = vs_best["macro_14"]
    lines = [
        "=" * 60,
        f"Ensemble: {ens_dir.name} | середнє сирих логітів {len(members)} ранів | калібрування {method}",
        *[f"  {m['run']:<40} {m['arch']:<18} val macro {m['val_macro_14']:.4f}" for m in members],
        f"Val macro AUROC (14): {macro:.4f} [{ci['macro'][0]:.4f}, {ci['macro'][1]:.4f}] | "
        f"core-12: {macro12:.4f} | weighted: {weighted:.4f}",
        f"Δ до найкращого члена {members[best_i]['run']} (парний bootstrap): {d['delta']:+.4f} "
        f"[{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}], p(Δ≤0) = {d['p_one_sided']:.3f}",
    ]
    if calib:
        mm = calib["mean"]
        lines.append(f"ECE {mm['ece_before']:.3f} -> {mm['ece_after_crossfit']:.3f} (крос-фіт)")
    lines += ["Test: не рахувався (лише mediscan report --run ... --final)", "=" * 60]
    (ens_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("\n%s", "\n".join(lines))
    return ens_dir


def predict_ensemble(ens: str, split: str = "test", final: bool = False) -> Path:
    """Передбачення ансамблю на спліті: npz членів (за потреби predict_run кожного) -> середнє логітів."""
    from mediscan.evaluation.calibration import apply_calibration, apply_temperature, load_run_calibration
    from mediscan.evaluation.predict import predict_run, save_predictions
    from mediscan.models.registry import find_run_dir

    if split == "test" and not final:
        raise PermissionError("Передбачення на test лише з --final (правило 7)")
    ens_dir = Path(find_run_dir(ens))
    info = load_members(ens_dir)
    runs = [m["run"] for m in info["members"]]
    for r in runs:
        if not (Path(find_run_dir(r)) / f"predictions_{split}.npz").exists():
            predict_run(r, split, final=final)
    _, aligned, md5 = collect_member_predictions(runs, split)
    logits = mean_logits(aligned)
    calib = load_run_calibration(ens_dir)
    out = ens_dir / f"predictions_{split}.npz"
    ids = pd.DataFrame({k: aligned[0][k] for k in ID_COLUMNS if k in aligned[0]})
    save_predictions(
        out,
        apply_calibration(logits, calib),
        aligned[0]["labels"],
        ids,
        logits=logits,
        probs_raw=apply_temperature(logits, None) if calib else None,
        meta={"run": ens_dir.name, "split": split, "ensemble": True, "members": runs, "split_md5": md5},
    )
    return out
