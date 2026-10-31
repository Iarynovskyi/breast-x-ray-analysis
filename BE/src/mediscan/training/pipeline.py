"""Оркестрація рану: train -> predict val -> пороги -> метрики/звіт -> (промоушн).

Папка рану (у paths.runs_root):
    run_{NNN}_{arch}[_{tag}]/   звичайний ран (номер — наступний після наявних run_XXX)
    _smoke/<час>_<arch>/        smoke-ран (data.limit задано): не займає номер, не промоутиться
Вміст: config.yaml, env.json, split_manifest.json, history.csv, best.pth, predictions_val.npz,
thresholds.json (+ thresholds_report.json), metrics.json, summary.txt, figures/training_curves.png, logs/train.log
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from mediscan.config import Config
from mediscan.constants import CORE_12, LABELS
from mediscan.paths import ProjectPaths, get_paths
from mediscan.utils.env_capture import capture_env
from mediscan.utils.hashing import files_md5
from mediscan.utils.logging import get_logger, setup_logging

log = get_logger(__name__)
_RUN_RE = re.compile(r"^run_(\d{3})(?:_|$)")


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")


def next_run_dir(runs_root: Path, arch: str, tag: str = "", smoke: bool = False) -> Path:
    if smoke:
        d = runs_root / "_smoke" / f"{datetime.now():%Y%m%d_%H%M%S}_{_slug(arch)}"
        d.mkdir(parents=True, exist_ok=False)
        return d
    runs_root.mkdir(parents=True, exist_ok=True)
    from mediscan.models.registry import max_run_number

    # нумерація продовжує мігровані рани (runs/legacy/, а також старий run_038 у runs/_smoke/)
    name = f"run_{max_run_number(runs_root) + 1:03d}_{_slug(arch)}" + (f"_{_slug(tag)}" if tag else "")
    d = runs_root / name
    d.mkdir(parents=False, exist_ok=False)
    return d


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def split_manifest(cfg: Config, paths: ProjectPaths) -> dict[str, Any]:
    import pandas as pd

    from mediscan.data.sources import manifest as sources_manifest

    names = [cfg.data.train_csv, cfg.data.val_csv, cfg.data.test_csv]
    out: dict[str, Any] = {
        "split": cfg.data.split,
        "uncertain_policy": cfg.data.uncertain_policy,
        "parent_blank_policy": cfg.data.parent_blank_policy,
        "limit": cfg.data.limit,
        # md5 MIMIC strict_v2 — ключ порівнюваності ранів і промоушну (val/test завжди звідси, крім претрейну)
        "md5": files_md5(paths.splits_root, names),
        "sources": sources_manifest(cfg, paths),
        "val_source": cfg.data.val_source,
        "files": {},
    }
    for n in names:
        df = pd.read_csv(paths.split(n), usecols=["subject_id"])
        out["files"][n] = {"rows": len(df), "patients": int(df["subject_id"].nunique())}
    return out


def run_experiment(cfg: Config, final: bool = False, promote: bool = True) -> Path:
    from mediscan.data.dataset import MIMICDataset
    from mediscan.evaluation.calibration import apply_calibration, apply_temperature, calibrate
    from mediscan.evaluation.metrics import masked_macro_weighted_auroc
    from mediscan.evaluation.predict import predict_logits, save_predictions
    from mediscan.evaluation.thresholds import compute_thresholds, operating_points
    from mediscan.models.registry import git_commit_hash, maybe_promote, run_calibration_extra
    from mediscan.reporting.figures import plot_training_curves
    from mediscan.training.cv_trainer import (
        _loader,
        build_model,
        build_transforms,
        images_root,
        load_split,
        resolved_hparams,
        train_cv,
    )
    from mediscan.utils.device import get_device

    paths = get_paths(cfg.paths)
    if cfg.model.init_from:  # перевірити ДО створення теки рану
        src = Path(cfg.model.init_from)
        src = src if src.is_absolute() else paths.root / src
        if not src.exists():
            raise FileNotFoundError(
                f"model.init_from={cfg.model.init_from}: файлу немає. Вкажи ваги претрейн-рану, напр. "
                "model.init_from=runs/run_NNN_convnext_small_chexpert_pre/best.pth"
            )
    smoke = bool(cfg.data.limit)
    run_dir = next_run_dir(paths.runs_root, cfg.model.arch, cfg.experiment.tag, smoke=smoke)
    setup_logging(cfg.logging.level, log_file=run_dir / "logs" / "train.log", console=cfg.logging.console)
    log.info("Ран %s (експеримент %s)%s", run_dir.name, cfg.experiment.name, " [SMOKE]" if smoke else "")
    start = datetime.now()

    (run_dir / "config.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
    _write_json(run_dir / "env.json", capture_env(paths.root, include_all_packages=True))
    manifest = split_manifest(cfg, paths)
    _write_json(run_dir / "split_manifest.json", manifest)

    history = train_cv(cfg, paths, run_dir, final=final)

    # Пороги й підсумкові метрики на val для найкращих ваг (одна прогонка, як і раніше)
    device = get_device(cfg.runtime.device)
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True), strict=True)
    model.to(device)
    val_df = load_split(cfg, paths, "val")
    val_ds = MIMICDataset(val_df, image_dir=images_root(cfg, paths), transform=build_transforms(cfg, False))
    logits, labels = predict_logits(model, _loader(val_ds, 32, False, cfg.runtime.num_workers, 4), device)
    # Калібрування на val (temperature / Platt; AUROC не змінюється); пороги — на ВІДКАЛІБРОВАНИХ ймовірностях, як в API
    calibration = None
    if cfg.train.temperature != "none":
        calibration = calibrate(logits, labels, val_df["subject_id"].to_numpy(), cfg.train.temperature)
        _write_json(run_dir / "temperature.json", calibration)
        m = calibration["mean"]
        log.info(
            "Калібрування (%s): ECE %.3f -> %.3f (крос-фіт по пацієнтах), NLL %.4f -> %.4f",
            cfg.train.temperature,
            m["ece_before"],
            m["ece_after_crossfit"],
            m["nll_before"],
            m["nll_after"],
        )
    probs = apply_calibration(logits, calibration)
    save_predictions(
        run_dir / "predictions_val.npz",
        probs,
        labels,
        val_df,
        logits=logits,
        probs_raw=apply_temperature(logits, None) if calibration is not None else None,
        meta={
            "calibrated": calibration is not None,
            "calibration_method": cfg.train.temperature,
            "run": run_dir.name,
            "split": "val",
            "split_md5": manifest["md5"].get(cfg.data.val_csv),
        },
    )
    thresholds = compute_thresholds(labels, probs, list(LABELS), method="youden")
    _write_json(run_dir / "thresholds.json", thresholds)
    _write_json(
        run_dir / "thresholds_report.json",
        {
            "method": "youden",
            "split": "val",
            "thresholds": thresholds,
            "operating_points": operating_points(labels, probs, list(LABELS), thresholds),
        },
    )
    macro, weighted, per_class = masked_macro_weighted_auroc(labels, probs, list(LABELS))
    macro12, _, _ = masked_macro_weighted_auroc(
        labels, probs, list(LABELS), exclude=tuple(x for x in LABELS if x not in CORE_12)
    )
    # друга метрика: val без «порожнього батька при позитивній дитині» (основна лишається порівнянною з усіма ранами)
    from mediscan.data.mimic import CHEXPERT_CSV
    from mediscan.evaluation.rescore import try_consistent

    cons = {}
    if cfg.data.val_source == "mimic":
        cons = try_consistent(labels, probs, val_df["subject_id"], val_df["study_id"], paths.raw(CHEXPERT_CSV)) or {}
    cons_line = (
        f"Val macro AUROC (14) consistent (без порожніх батьків): {cons['macro_14_consistent']:.4f} | "
        f"core-12: {cons['macro_12_consistent']:.4f}\n"
        if cons
        else ""
    )

    (run_dir / "figures").mkdir(exist_ok=True)
    fig = plot_training_curves(
        history,
        run_dir / "figures" / "training_curves.png",
        title=cfg.model.arch,
        warmup_epochs=cfg.train.warmup_epochs,
    )
    duration = datetime.now() - start
    metrics = {
        "run_name": run_dir.name,
        "experiment": cfg.experiment.name,
        "model_name": cfg.model.arch,
        "parameters": cfg.to_dict(),
        "config": resolved_hparams(cfg),
        "git_commit": git_commit_hash(),
        "split_md5": manifest["md5"],
        "split_rebuilt": False,
        "weights_path": str(run_dir / "best.pth"),
        "duration": str(duration),
        "smoke": smoke,
        "cv_metrics": history,
        "val_summary": {
            "macro_auroc_14": macro,
            "weighted_auroc_14": weighted,
            "macro_auroc_12": macro12,
            "per_class": per_class,
            "n": len(val_df),
            "macro_auroc_14_consistent": cons.get("macro_14_consistent"),
            "macro_auroc_12_consistent": cons.get("macro_12_consistent"),
            "per_class_consistent": cons.get("per_class_consistent"),
        },
        "optimal_thresholds": thresholds,
        "calibration": None if calibration is None else {"method": calibration["method"], **calibration["mean"]},
    }
    _write_json(run_dir / "metrics.json", metrics)

    test_line = (
        f"Test macro AUROC (FINAL): {history['final_test_auroc']:.4f}\n"
        if "final_test_auroc" in history
        else "Test: не рахувався (лише з --final)\n"
    )
    summary = (
        f"{'=' * 60}\nRun: {run_dir.name} | {cfg.model.arch} | експеримент {cfg.experiment.name}\n"
        f"Тривалість: {duration}\n"
        f"Епох: {history['epochs_run']}/{cfg.train.epochs}, best epoch {history['best_epoch']}\n"
        f"Val macro AUROC (14): {macro:.4f} | core-12: {macro12:.4f} | weighted: {weighted:.4f}\n{cons_line}"
        f"Best val AUROC під час тренування: {history['best_val_auroc']:.4f}\n{test_line}"
        f"Графік: {fig}\n{'=' * 60}\n"
    )
    (run_dir / "summary.txt").write_text(summary, encoding="utf-8")
    log.info("\n%s", summary)

    if smoke:
        log.info("Smoke-ран: промоушн пропущено")
    elif cfg.data.val_source != "mimic":
        log.info("Val = %s (претрейн): не порівнюваний з MIMIC, промоушн пропущено", cfg.data.val_source)
    elif promote:
        maybe_promote(
            str(run_dir),
            cfg.model.arch,
            history["best_val_auroc"],
            test_auroc=history.get("final_test_auroc"),
            img_size=cfg.data.img_size,
            thresholds=thresholds,
            extra=run_calibration_extra(run_dir) or None,
        )
    return run_dir
