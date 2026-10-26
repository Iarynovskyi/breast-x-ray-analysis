"""CLI `mediscan` (typer). Запуск: `mediscan <команда>` або `python -m mediscan <команда>`.

    mediscan train experiment=smoke                      # smoke-ран < 5 хв, у <runs_root>/_smoke/
    mediscan train experiment=convnext_small_baseline train.epochs=20
    mediscan config experiment=convnextv2_tiny_run037    # показати злитий конфіг без запуску
    mediscan eval --split val                            # детальні метрики чемпіона (test лише з --final)
    mediscan thresholds --champion                       # пороги чемпіона на val -> champion.json
    mediscan predict path/to/x.jpg [--cam out_dir]
    mediscan caption path/to/x.jpg
    mediscan serve
    mediscan inspect --dicom <id>
    mediscan promote run_039 [--force]
    mediscan calibrate --run run_039 --method platt      # калібрування наявного рану (CPU): platt | per_class | global
    mediscan compare run_041 run_039 [--json]            # парний bootstrap Δ AUROC (A − B) по пацієнтах
    mediscan report --run run_041 [--vs run_039]         # звіт рану (дефолт порівняння: чемпіон / попередній чемпіон)
    mediscan ensemble run_041 run_045 [--tag TAG]        # ансамбль без перетренування -> runs/ens_NNN_<tag>/
    mediscan train-nlp [--encoder-run RUN] [--decoder lstm|attn] [--cache-features] [--limit 200 --epochs 1] [--promote]
    mediscan eval-nlp --run nlp_... [--decoding greedy|beam --beam-size 3 --max-len 160] [--out f.json]
    mediscan rescore --all                               # macro_14_consistent для наявних ранів -> runs/_rescore/
    mediscan probe-vram experiment=densenet121_ema       # пікова VRAM кроку тренування (GPU має бути вільна)
    mediscan doctor
    mediscan data stats [--cooccur]
    mediscan data parents                                # «порожній батько при позитивній дитині» (NaN vs 0.0)

Усі точки входу — під `if __name__ == "__main__"` / console script, тож DataLoader зі spawn на Windows працює.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from mediscan.utils.logging import get_logger, setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True, help="MediScan AI: CXR-класифікація (MIMIC-CXR)")
data_app = typer.Typer(no_args_is_help=True, help="Дані: статистика сплітів, md5")
app.add_typer(data_app, name="data")
log = get_logger("cli")


def _load_cfg(overrides: list[str] | None):
    from mediscan.config import load_experiment, split_experiment_override

    exp, rest = split_experiment_override(overrides or [])
    return load_experiment(exp, rest)


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v", help="DEBUG-логування")) -> None:
    setup_logging("DEBUG" if verbose else "INFO")


@app.command(context_settings={"allow_extra_args": False})
def train(
    overrides: list[str] = typer.Argument(None, help="experiment=NAME і key.sub=value"),
    final: bool = typer.Option(False, "--final", help="Порахувати test наприкінці (лише фінальний звіт)"),
    no_promote: bool = typer.Option(False, "--no-promote", help="Не робити ран чемпіоном"),
) -> None:
    """Тренування CV-моделі за конфігом експерименту."""
    from mediscan.training.pipeline import run_experiment

    cfg = _load_cfg(overrides)
    run_dir = run_experiment(cfg, final=final, promote=not no_promote)
    typer.echo(f"Готово: {run_dir}")


@app.command("probe-vram")
def probe_vram_cmd(
    overrides: list[str] = typer.Argument(None, help="experiment=NAME і key.sub=value"),
    steps: int = typer.Option(3),
    batch_sizes: str = typer.Option(None, "--batch-sizes", help="Через кому, напр. 8,16 (дефолт — з конфігу)"),
) -> None:
    """Пікова VRAM кроку тренування (синтетичний батч). Лише коли GPU вільна від інших тренувань!"""
    from mediscan.training.vram import probe_vram

    cfg = _load_cfg(overrides)
    sizes = [int(b) for b in batch_sizes.split(",")] if batch_sizes else [cfg.train.batch_size]
    for bs in sizes:
        try:
            r = probe_vram(cfg, steps=steps, batch_size=bs)
        except torch_oom() as e:
            typer.echo(f"{cfg.model.arch} bs{bs}: OOM ({str(e).splitlines()[0][:80]})")
            continue
        eff = bs * cfg.train.accum_steps
        typer.echo(
            f"{r['arch']} bs{bs} @{r['img_size']}px: peak allocated {r['peak_allocated_gb']} ГБ, reserved "
            f"{r['peak_reserved_gb']} ГБ з {r['total_gb']} ГБ; {r['sec_per_step']} с/крок; {r['params_m']}M пар.; "
            f"ефективний батч з accum {cfg.train.accum_steps}: {eff}"
        )


def torch_oom():
    import torch

    return torch.cuda.OutOfMemoryError


@app.command()
def config(overrides: list[str] = typer.Argument(None, help="experiment=NAME і key.sub=value")) -> None:
    """Показати злитий конфіг і ефективні гіперпараметри (нічого не запускає)."""
    from mediscan.training.cv_trainer import resolved_hparams

    cfg = _load_cfg(overrides)
    typer.echo(cfg.to_yaml())
    typer.echo("# resolved hyperparameters")
    typer.echo(json.dumps(resolved_hparams(cfg), indent=2, ensure_ascii=False))


@app.command("eval")
def eval_cmd(
    split: str = typer.Option("val", help="val | test (test лише з --final)"),
    final: bool = typer.Option(False, "--final"),
    model: str = typer.Option(None, help="Архітектура (дефолт: чемпіон)"),
    weights: str = typer.Option(None, help="Ваги (дефолт: чемпіон)"),
    thresholds: str = typer.Option(None, help="JSON з порогами (дефолт: champion.json)"),
    n_boot: int = typer.Option(1000, help="Bootstrap-ресемплів (0 = без CI)"),
    limit: int = typer.Option(None),
    out: str = typer.Option(None),
) -> None:
    """Детальні метрики: AUROC [CI], AUPRC, sens/spec за порогами, macro/weighted, core-12."""
    from mediscan.evaluation.detailed import evaluate_detailed

    try:
        res = evaluate_detailed(
            split=split,
            model_name=model,
            weights_path=weights,
            thresholds_path=thresholds,
            n_boot=n_boot,
            limit=limit,
            out_path=out,
            final=final,
        )
    except PermissionError as e:
        typer.echo(f"Відмовлено: {e}", err=True)
        raise typer.Exit(2) from e
    s = res["summary"]
    typer.echo(
        f"{split}: macro14 {s['macro_auroc_14']} | weighted {s['weighted_auroc_14']} | core12 {s['macro_auroc_12']}"
    )


@app.command("thresholds")
def thresholds_cmd(
    run: str = typer.Option(None, help="Ран (run_XXX...), для ваг якого рахувати пороги"),
    champion: bool = typer.Option(False, "--champion", help="Пороги чемпіона -> його run_dir і champion.json"),
    method: str = typer.Option("youden", help="youden | f1_grid | fbeta"),
    beta: float = typer.Option(1.0, help="beta для fbeta"),
) -> None:
    """Пороги класів на val (Youden — метод, яким пораховано пороги чемпіона)."""
    from torch.utils.data import DataLoader

    from mediscan.constants import LABELS
    from mediscan.data.dataset import MIMICDataset
    from mediscan.data.labels import load_labels
    from mediscan.data.transforms import get_transforms
    from mediscan.evaluation.predict import predict_logits
    from mediscan.evaluation.thresholds import compute_thresholds, operating_points
    from mediscan.models import registry
    from mediscan.paths import get_paths
    from mediscan.utils.device import get_device

    if bool(run) == champion:
        raise typer.BadParameter("вкажи або --run, або --champion")
    paths = get_paths()
    device = get_device()
    if champion:
        model, info = registry.load_champion_model(device)  # одиночна модель або ансамбль
        run_dir, arch = Path(registry._abs(info["run_dir"])), info["arch"]
    else:
        run_dir = Path(registry.find_run_dir(run))
        if (run_dir / "members.json").exists():
            raise typer.BadParameter("для ансамблю пороги рахує mediscan ensemble (або --champion, якщо він чемпіон)")
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        arch = metrics["model_name"]
        model = registry.build_model(arch, str(run_dir / "best.pth"), device)
    df = load_labels(str(paths.split("strict_val.csv")))
    ds = MIMICDataset(df, str(paths.images_root), get_transforms(False, arch == "xrv_densenet121"))
    from mediscan.evaluation.calibration import apply_calibration, load_run_calibration

    logits, labels = predict_logits(model, DataLoader(ds, batch_size=32, num_workers=2), device)
    # Пороги рахуються на ВІДКАЛІБРОВАНИХ ймовірностях рану (якщо є temperature.json), як їх бачить API
    probs = apply_calibration(logits, load_run_calibration(run_dir))
    thr = compute_thresholds(labels, probs, list(LABELS), method=method, beta=beta)
    suffix = "" if method == "youden" else f"_{method}"
    out = run_dir / f"thresholds{suffix}.json"
    out.write_text(json.dumps(thr, indent=4), encoding="utf-8")
    (run_dir / f"thresholds_report{suffix}.json").write_text(
        json.dumps(
            {
                "method": method,
                "beta": beta,
                "split": "val",
                "thresholds": thr,
                "operating_points": operating_points(labels, probs, list(LABELS), thr),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    typer.echo(f"Пороги ({method}) -> {out}")
    if champion and method == "youden":
        from mediscan.evaluation.metrics import masked_macro_weighted_auroc

        macro, _, _ = masked_macro_weighted_auroc(labels, probs, list(LABELS))
        registry.update_champion(
            thresholds=thr,
            thresholds_file=registry._rel(str(out)),
            thresholds_method="Youden J на strict_val (No Finding: F0.5, >=0.35)",
            val_auroc_recomputed=round(macro, 4),
        )
        typer.echo(f"champion.json оновлено (val macro {macro:.4f})")


@app.command()
def predict(
    images: list[Path] = typer.Argument(None, exists=True, dir_okay=False, help="JPG/PNG знімки"),
    run: str = typer.Option(None, "--run", help="Ран: прогнати його ваги на спліті -> predictions_<split>.npz"),
    split: str = typer.Option("val", help="val | test (test лише з --final)"),
    final: bool = typer.Option(False, "--final"),
    as_json: bool = typer.Option(False, "--json", help="Вивести JSON"),
    cam_dir: str = typer.Option(None, "--cam", help="Тека для Grad-CAM виявлених класів (JPEG)"),
    device: str = typer.Option("auto", help="auto | cuda | cpu"),
) -> None:
    """Передбачення: чемпіон на знімках (+ --cam) АБО ваги рану на спліті (`--run RUN --split val`)."""
    if run:
        from mediscan.evaluation.predict import predict_run

        try:
            out = predict_run(run, split=split, final=final)
        except PermissionError as e:
            typer.echo(f"Відмовлено: {e}", err=True)
            raise typer.Exit(2) from e
        typer.echo(f"Передбачення -> {out}")
        return
    if not images:
        raise typer.BadParameter("вкажи знімки або --run RUN")
    from mediscan.api.service import MediScanService
    from mediscan.utils.device import get_device

    svc = MediScanService.from_champion(get_device(device), use_nlp=False)
    results = {}
    for path in images:
        data = path.read_bytes()
        rows = svc.analyze(data)["predictions"]  # те саме правило, що в API
        results[str(path)] = rows
        if cam_dir:
            out_dir = Path(cam_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            targets = [r for r in rows if r["is_detected"]] or rows[:1]
            for r in targets:
                (out_dir / f"{path.stem}_{r['name_en'].replace(' ', '_')}.jpg").write_bytes(svc.heatmap(data, r["id"]))
    if as_json:
        typer.echo(
            json.dumps(
                {"model": svc.arch, "run": svc.info.get("run"), "results": results}, ensure_ascii=False, indent=2
            )
        )
        return
    for path, rows in results.items():
        typer.echo(f"\n{path}  ({svc.arch}, {svc.info.get('run')})")
        for r in rows:
            mark = "✔" if r["is_detected"] else " "
            typer.echo(f"  {mark} {r['name_uk']:<28} {r['probability']:.3f}  (поріг {r['threshold']:.3f})")
    if cam_dir:
        typer.echo(f"Grad-CAM -> {cam_dir} (похідні знімків MIMIC: не публікувати)")


@app.command()
def serve(
    host: str = typer.Option(None, help="Дефолт з configs/api.yaml"),
    port: int = typer.Option(None),
    device: str = typer.Option(None, help="auto | cuda | cpu"),
) -> None:
    """Запустити API (FastAPI + uvicorn): /api/analyze, /api/heatmap, /api/health."""
    import uvicorn

    from mediscan.api.app import create_app, load_settings

    settings = load_settings()
    if device:
        settings["device"] = device
    uvicorn.run(create_app(settings=settings), host=host or settings["host"], port=port or settings["port"])


@app.command()
def caption(
    images: list[Path] = typer.Argument(..., exists=True, dir_okay=False, help="JPG/PNG знімки"),
    method: str = typer.Option(None, help="greedy | beam | sampling (дефолт з nlp_config.json)"),
    device: str = typer.Option("auto", help="auto | cuda | cpu"),
) -> None:
    """Згенерувати текстовий звіт для знімків (NLP-модель з models/nlp/)."""
    from mediscan.api.service import MediScanService
    from mediscan.utils.device import get_device

    svc = MediScanService.from_champion(get_device(device), use_nlp=True)
    if method:
        svc.nlp.decoding = {**svc.nlp.decoding, "method": method}
    for path in images:
        x = svc.preprocess(path.read_bytes())
        typer.echo(f"\n{path} [{svc.nlp.decoding['method']}]\n{svc.report(x)}")


@app.command("train-nlp")
def train_nlp_cmd(
    encoder_run: str = typer.Option(None, help="CV-ран енкодера (дефолт: чемпіон; ансамбль -> найкращий член)"),
    epochs: int = typer.Option(10),
    batch_size: int = typer.Option(32),
    lr: float = typer.Option(3e-4),
    patience: int = typer.Option(3, help="Early stopping по val loss (0 = вимкнено)"),
    limit: int = typer.Option(None, help="Smoke: не більше N пар на спліт (ран -> runs/_smoke/)"),
    cache_features: bool = typer.Option(
        False, "--cache-features", help="Один прохід енкодера -> data/interim/nlp_features/ (train без аугментацій)"
    ),
    promote: bool = typer.Option(False, "--promote", help="Скопіювати результат у models/nlp/ (старе -> .bak_<дата>)"),
    device: str = typer.Option("auto", help="auto | cuda | cpu"),
    num_workers: int = typer.Option(2),
    decoder: str = typer.Option("lstm", help="lstm (один вектор) | attn (Show-Attend-Tell по карті 8x8)"),
) -> None:
    """Тренування NLP-декодера звітів (LSTM або LSTM з увагою) на замороженому CV-енкодері. Довге — з дозволу автора."""
    from datetime import datetime

    from mediscan.paths import get_paths
    from mediscan.training.nlp_trainer import promote_nlp, resolve_encoder, train_nlp

    if promote and limit:
        raise typer.BadParameter("--promote несумісний з --limit (smoke-ран не промоутиться)")
    run_name, arch, weights = resolve_encoder(encoder_run)
    paths = get_paths()
    base = paths.runs_root / "_smoke" if limit else paths.runs_root
    run_dir = base / (f"nlp_{datetime.now():%Y%m%d_%H%M%S}_{arch}" + ("" if decoder == "lstm" else f"_{decoder}"))
    typer.echo(f"Енкодер: {run_name} ({arch}) -> {run_dir}")
    out = train_nlp(
        arch,
        weights,
        run_dir=run_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience or None,
        limit=limit,
        cache_features=cache_features,
        encoder_run=run_name,
        device=device,
        num_workers=num_workers,
        decoder=decoder,
    )
    cfg = json.loads((out / "nlp_config.json").read_text(encoding="utf-8"))
    typer.echo(
        f"Готово: {out}\nbest val loss {cfg['best_val_loss']:.4f} (епоха {cfg['best_epoch']}/{cfg['epochs_run']}), "
        f"словник {cfg['vocab_size']}, пари {cfg['splits']}"
    )
    if promote:
        typer.echo(f"Промоутнуто в {promote_nlp(out)}")
    typer.echo(f"Оцінка: mediscan eval-nlp --run {out if limit else out.name}")


@app.command("eval-nlp")
def eval_nlp_cmd(
    run: str = typer.Option(..., "--run", help="NLP-ран (nlp_...) або шлях до нього"),
    split: str = typer.Option("val", help="val | test (test лише з --final)"),
    final: bool = typer.Option(False, "--final"),
    limit: int = typer.Option(None, help="Не більше N пар (швидка перевірка)"),
    method: str = typer.Option("greedy", "--decoding", "--method", help="greedy | beam"),
    beam_size: int = typer.Option(3, help="Ширина beam search"),
    max_len: int = typer.Option(None, help="Макс. довжина звіту в токенах (дефолт 160 = p95 + запас)"),
    out: str = typer.Option(None, help="Куди писати метрики (дефолт: <ран>/nlp_metrics[_beamK][_test].json)"),
    examples: int = typer.Option(5, help="Скільки прикладів «референс / згенероване» показати (0 = жодного)"),
    batch_size: int = typer.Option(32),
    device: str = typer.Option("auto", help="auto | cuda | cpu"),
    num_workers: int = typer.Option(2),
) -> None:
    """Генерація звітів (greedy) + BLEU-1..4, ROUGE-L, METEOR, клінічна узгодженість -> nlp_metrics.json."""
    from mediscan.models.registry import find_run_dir
    from mediscan.training.nlp_trainer import evaluate_nlp

    run_dir = Path(run) if Path(run).is_dir() else Path(find_run_dir(run))
    try:
        res, ex = evaluate_nlp(
            run_dir,
            split=split,
            final=final,
            limit=limit,
            method=method,
            beam_size=beam_size,
            max_len=max_len,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
            n_examples=examples,
            out_path=Path(out) if out else None,
        )
    except PermissionError as e:
        typer.echo(f"Відмовлено: {e}", err=True)
        raise typer.Exit(2) from e
    t = res["text"]
    meteor = "н/д" if t["meteor"] is None else f"{t['meteor']:.4f}"
    typer.echo(
        f"{run_dir.name} [{split}, n={res['n']}, {res['decoding']['method']}]: "
        + " | ".join(f"BLEU-{n} {t[f'bleu_{n}']:.4f}" for n in range(1, 5))
        + f" | ROUGE-L {t['rouge_l']:.4f} | METEOR {meteor}"
    )
    for key, title in (
        ("clinical_vs_chexpert_labels", "мітки CheXpert"),
        ("clinical_vs_reference_text", "мітки з референсного тексту"),
    ):
        f1 = (res.get(key) or {}).get("macro_f1")
        if f1 is not None:
            typer.echo(f"Клінічна узгодженість ({title}, rule-based): macro-F1 {f1:.4f}")
    for i, (ref, hyp) in enumerate(ex, 1):  # тексти MIMIC: лише в консоль, не публікувати (DUA)
        typer.echo(f"\n--- приклад {i}\nРЕФЕРЕНС:    {ref}\nЗГЕНЕРОВАНО: {hyp}")
    typer.echo(f"\nМетрики -> {res['saved_to']}")


@app.command()
def inspect(
    dicom: str = typer.Option(..., "--dicom", help="dicom_id знімка"),
) -> None:
    """Сирі мітки CheXpert (-1/0/1/NaN) і належність до спліту для знімка (заміна check_truth.py, без U-Ones)."""
    import pandas as pd

    from mediscan.constants import LABELS
    from mediscan.paths import get_paths

    paths = get_paths()
    found = False
    for s in ("train", "val", "test"):
        df = pd.read_csv(paths.split(f"strict_{s}.csv"))
        row = df[df["dicom_id"] == dicom]
        if len(row):
            found = True
            r = row.iloc[0]
            typer.echo(f"{dicom}: спліт {s}, subject {r['subject_id']}, study {r['study_id']}, {r['ViewPosition']}")
            typer.echo(f"  jpg_path: {r['jpg_path']}")
            for k in LABELS:
                v = r[k]
                typer.echo(f"  {k:<28} {'NaN' if pd.isna(v) else int(v):>4}")
    if not found:
        typer.echo(f"{dicom}: немає в strict-сплітах", err=True)
        raise typer.Exit(1)


@app.command()
def calibrate(
    run: str = typer.Option(..., "--run", help="Ран з predictions_val.npz (напр. run_039)"),
    method: str = typer.Option("platt", help="platt | per_class | global"),
) -> None:
    """Калібрування наявного рану на val (лише CPU, без моделі): temperature.json, пороги, champion.json."""
    from mediscan.evaluation.calibration import calibrate_run

    try:
        out = calibrate_run(run, method)
    except (ValueError, FileNotFoundError) as e:
        typer.echo(f"Не відкалібровано: {e}", err=True)
        raise typer.Exit(1) from e
    for w in out["warnings"]:
        typer.echo(f"⚠ {w}", err=True)
    typer.echo(
        f"{out['run']} [{out['method']}]: ECE {out['ece_before']:.3f} -> {out['ece_after_crossfit']:.3f} "
        f"(крос-фіт; in-sample {out['ece_after_insample']:.3f}), NLL {out['nll_before']:.4f} -> {out['nll_after']:.4f}"
    )
    typer.echo(
        f"Рішення за порогами збігаються: в середньому {out['decision_agreement_mean']:.1%} "
        f"(мін. по класу {out['decision_agreement_min']:.1%}); champion.json оновлено: {out['champion_updated']}"
    )


@app.command()
def compare(
    run_a: str = typer.Argument(..., help="Кандидат A (run_041...)"),
    run_b: str = typer.Argument(..., help="База B (run_039...)"),
    n_boot: int = typer.Option(2000, help="Bootstrap-ресемплів по пацієнтах"),
    seed: int = typer.Option(42),
    as_json: bool = typer.Option(False, "--json", help="Вивести JSON замість таблиці"),
    out: str = typer.Option(None, help="Зберегти JSON у файл"),
) -> None:
    """Парний bootstrap Δ AUROC (A − B) на тих самих знімках val: macro-14, core-12, класи; p = P(Δ ≤ 0)."""
    from mediscan.evaluation.compare import IncomparableRuns, compare_runs, format_comparison

    try:
        res = compare_runs(run_a, run_b, n_boot=n_boot, seed=seed)
    except (IncomparableRuns, FileNotFoundError, ValueError) as e:
        typer.echo(f"Порівняння неможливе: {e}", err=True)
        raise typer.Exit(1) from e
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    typer.echo(text if as_json else format_comparison(res))


@app.command()
def rescore(
    runs: list[str] = typer.Argument(None, help="Рани (run_046 ens_002 ...)"),
    run: str = typer.Option(None, "--run", help="Один ран (альтернатива позиційним)"),
    all_runs: bool = typer.Option(False, "--all", help="Усі рани й ансамблі з predictions_val.npz (без legacy)"),
    n_boot: int = typer.Option(1000, help="Bootstrap для CI (0 = без CI)"),
) -> None:
    """macro_14 і macro_14_consistent з predictions_val.npz без перетренування -> runs/_rescore/<ран>.json."""
    from mediscan.evaluation.rescore import rescore_run
    from mediscan.paths import get_paths

    names = list(runs or []) + ([run] if run else [])
    if all_runs:
        root = get_paths().runs_root
        names += sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "predictions_val.npz").exists())
    if not names:
        raise typer.BadParameter("вкажи рани, --run або --all")
    typer.echo(f"{'ран':<40}{'macro-14':>10}{'consistent':>12}{'Δ':>9}{'core-12':>9}{'cons-12':>9}")
    for n in dict.fromkeys(names):
        out, r = rescore_run(n, n_boot=n_boot)
        typer.echo(
            f"{r['run']:<40}{r['macro_14']:>10.4f}{r['macro_14_consistent']:>12.4f}"
            f"{r['macro_14_consistent'] - r['macro_14']:>+9.4f}{r['macro_12']:>9.4f}{r['macro_12_consistent']:>9.4f}"
        )
    typer.echo(f"-> {out.parent}")


@app.command()
def ensemble(
    runs: list[str] = typer.Argument(..., help="Рани-члени (≥ 2): run_041 run_045 ..."),
    tag: str = typer.Option(None, help="Суфікс теки ens_NNN_<tag> (дефолт: номери членів)"),
    method: str = typer.Option("platt", help="Калібрування середніх логітів: platt | per_class | global | none"),
    n_boot: int = typer.Option(1000, help="Bootstrap-ресемплів для CI і Δ до найкращого члена"),
) -> None:
    """Ансамбль без перетренування (CPU): середнє сирих логітів predictions_val.npz -> runs/ens_NNN_<tag>/."""
    from mediscan.evaluation.compare import IncomparableRuns
    from mediscan.evaluation.ensemble import create_ensemble

    try:
        out = create_ensemble(runs, tag=tag, method=method, n_boot=n_boot)
    except (IncomparableRuns, FileNotFoundError, ValueError) as e:
        typer.echo(f"Ансамбль не створено: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"Готово: {out}\nЗвіт: mediscan report --run {out.name}   Промоушн: mediscan promote {out.name}")


@app.command()
def promote(
    run: str = typer.Argument(..., help="run_XXX[...] або шлях"),
    arch: str = typer.Option(None),
    from_weights: str = typer.Option(None, help="Для старих ранів: скопіювати ці ваги в run_dir/best.pth"),
    val_auroc: float = typer.Option(None),
    test_auroc: float = typer.Option(None),
    force: bool = typer.Option(False, "--force", help="Навіть якщо val гірший за чемпіона"),
) -> None:
    """Зареєструвати ран чемпіоном (weights/champion.json + champion_<arch>.pth)."""
    from mediscan.models.registry import promote_run

    try:
        info = promote_run(
            run, arch=arch, from_weights=from_weights, val_auroc=val_auroc, test_auroc=test_auroc, force=force
        )
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        typer.echo(f"Не промоутнуто: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"Чемпіон: {info['arch']} ({info['run']}) val {info['val_auroc']}")


@app.command()
def doctor(
    final: bool = typer.Option(False, "--final", help="Також оцінити чемпіона на test"),
    skip: list[str] = typer.Option([], help="Пропустити перевірку (env, imports, weights_match, ...)"),
    tolerance: float = typer.Option(0.0005, help="Допуск для val AUROC чемпіона"),
    device: str = typer.Option(None, help="cpu — не чіпати GPU (напр. коли йде тренування)"),
    skip_legacy: bool = typer.Option(False, "--skip-legacy", help="Не перевіряти імпорт легасі-скриптів"),
) -> None:
    """Read-only перевірка проєкту; код виходу 1, якщо щось не так."""
    from mediscan.doctor import run_doctor

    res, out = run_doctor(
        final=final, skip=tuple(skip), tolerance=tolerance, device=device, skip_legacy_imports=skip_legacy
    )
    s = res["_summary"]
    ce = res.get("champion_eval", {}).get("result") or {}
    if ce.get("val"):
        typer.echo(
            f"Чемпіон {ce['arch']} val {ce['val']['macro_auroc']} (еталон {ce['reference_val_auroc']}, "
            f"Δ {ce.get('val_delta')})"
        )
    typer.echo(f"doctor: {'OK' if s['ok'] else 'FAIL ' + str(s['failed'])} -> {out}")
    raise typer.Exit(0 if s["ok"] else 1)


@app.command()
def report(
    target: str = typer.Argument(None, help="`leaderboard` — зведення всіх ранів; інакше потрібен --run"),
    run: str = typer.Option(None, "--run", help="Ран для звіту (потрібен predictions_val.npz)"),
    final: bool = typer.Option(False, "--final", help="Додати розділ Test (одна фінальна оцінка)"),
    cam: bool = typer.Option(True, "--cam/--no-cam", help="Галерея Grad-CAM (F13)"),
    cam_method: str = typer.Option("gradcam", help="gradcam | hirescam"),
    n_boot: int = typer.Option(1000, help="Bootstrap-ресемплів для CI"),
    vs: str = typer.Option(None, "--vs", help="З яким раном порівняти (дефолт: чемпіон / попередній чемпіон)"),
) -> None:
    """Звіт рану (report.md + report.html) або лідерборд усіх ранів."""
    if target == "leaderboard":
        from mediscan.reporting.leaderboard import build_leaderboard

        out = build_leaderboard()
        typer.echo(f"index.csv -> {out['index']}\nleaderboard.html -> {out['html']}")
        return
    if target is not None or not run:
        raise typer.BadParameter("використання: mediscan report --run RUN  або  mediscan report leaderboard")
    from mediscan.reporting.run_report import build_run_report

    try:
        out = build_run_report(run, final=final, cam=cam, cam_method=cam_method, n_boot=n_boot, vs=vs)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(f"report.html -> {out['html']}\nreport.md -> {out['md']}")


@data_app.command("stats")
def data_stats(
    out: str = typer.Option(None, help="Зберегти JSON"),
    cooccur: bool = typer.Option(False, "--cooccur", help="Матриця співпояв міток =1 і No Finding vs інші класи"),
    split: str = typer.Option("train", help="Спліт для --cooccur: train | val | test"),
) -> None:
    """Розміри сплітів, пацієнти, AP/PA, поширеність =1 і частка -1 по класах (на сирих мітках). Лише читання."""
    import pandas as pd

    from mediscan.constants import LABELS, UKR_LABELS
    from mediscan.paths import get_paths

    paths = get_paths()
    if cooccur:
        from mediscan.data.stats import SHORT, cooccurrence, format_cooccurrence

        res = cooccurrence(pd.read_csv(paths.split(f"strict_{split}.csv")))
        typer.echo(f"Співпояви міток = 1, {split} ({res['n']} знімків). Рядок A, стовпець B: P(B = 1 | A = 1)")
        typer.echo(format_cooccurrence(res, "fraction"))
        typer.echo("\nКількість знімків з A = 1 і B = 1:")
        typer.echo(format_cooccurrence(res, "counts"))
        typer.echo("Скорочення: " + ", ".join(f"{v} = {k}" for k, v in SHORT.items()))
        nf = res["no_finding"]
        frac = nf["frac_with_any_pathology"] or 0
        typer.echo(
            f"\nNo Finding = 1: {nf['n_no_finding']} знімків; з них з будь-якою іншою міткою = 1: "
            f"{nf['with_any_other']}, з патологією = 1 (без Support Devices): {nf['with_any_pathology']} "
            f"({frac:.1%}), з невизначеною (-1) патологією: {nf['with_uncertain_pathology']}"
        )
        for k, v in sorted(nf["by_class"].items(), key=lambda kv: -kv[1]):
            typer.echo(f"  No Finding = 1 і {UKR_LABELS[k]:<28} = 1: {v}")
        if out:
            Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    stats = {}
    for s in ("train", "val", "test"):
        df = pd.read_csv(paths.split(f"strict_{s}.csv"))
        lab = df[list(LABELS)]
        stats[s] = {
            "rows": len(df),
            "patients": int(df["subject_id"].nunique()),
            "views": {k: round(v, 4) for k, v in df["ViewPosition"].value_counts(normalize=True).items()},
            "positive": {n: round(float((lab[n] == 1).mean()), 4) for n in LABELS},
            "uncertain": {n: round(float((lab[n] == -1).mean()), 4) for n in LABELS},
        }
    typer.echo(f"{'Клас':<28}" + "".join(f"{s + ' =1':>10}{s + ' -1':>10}" for s in stats))
    for n in LABELS:
        typer.echo(f"{n:<28}" + "".join(f"{v['positive'][n]:>10.3f}{v['uncertain'][n]:>10.3f}" for v in stats.values()))
    for s, v in stats.items():
        typer.echo(f"{s}: {v['rows']} знімків, {v['patients']} пацієнтів, views {v['views']}")
    if out:
        Path(out).write_text(json.dumps(stats, indent=2), encoding="utf-8")


@data_app.command("parents")
def data_parents(out: str = typer.Option(None, help="Зберегти JSON")) -> None:
    """«Порожній батько при позитивній дитині» (Lung Opacity, Enl. CM): скільки нулів були NaN у сирому chexpert.csv."""
    from mediscan.data.hierarchy import analyze_parent_blanks, format_parent_table, load_raw_parents
    from mediscan.data.labels import load_labels
    from mediscan.paths import get_paths

    paths = get_paths()
    raw = load_raw_parents()
    res = {s: analyze_parent_blanks(load_labels(str(paths.split(f"strict_{s}.csv"))), raw) for s in ("train", "val")}
    typer.echo(format_parent_table(res))
    typer.echo(
        "=0: батько = 0 у strict_*.csv при дитині = 1; з NaN — у сирому chexpert.csv не згадано; явний 0 — «немає»."
    )
    if out:
        Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


@data_app.command("md5")
def data_md5() -> None:
    """md5 сплітів і порівняння з champion.json (чи порівнянні рани)."""
    from mediscan.models.registry import load_champion
    from mediscan.paths import get_paths
    from mediscan.utils.hashing import files_md5

    cur = files_md5(get_paths().splits_root)
    typer.echo(json.dumps(cur, indent=2))
    try:
        same = load_champion().get("split_md5") == cur
        typer.echo(f"Збігається з чемпіоном: {same}")
    except FileNotFoundError:
        typer.echo("Чемпіона немає")


def main() -> None:
    app()


if __name__ == "__main__":
    sys.exit(main())
