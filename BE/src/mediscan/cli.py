"""CLI `mediscan` (typer). Запуск: `mediscan <команда>` або `python -m mediscan <команда>`.

    mediscan train experiment=smoke                      # smoke-ран < 5 хв, у <runs_root>/_smoke/
    mediscan train experiment=convnext_small_baseline train.epochs=20
    mediscan config experiment=convnextv2_tiny_run037    # показати злитий конфіг без запуску
    mediscan eval --split val                            # детальні метрики чемпіона (test лише з --final)
    mediscan thresholds --champion                       # пороги чемпіона на val -> champion.json
    mediscan thresholds --champion --method all          # youden + f1 + spec90 -> champion.json thresholds_sets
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
    mediscan promote-nlp nlp_...                         # наявний NLP-ран -> models/nlp/ (API), без перетренування
    mediscan compare-nlp nlp_A nlp_B [--samples nlp_samples.csv.gz]   # парний bootstrap Δ метрик звітів
    mediscan eval-nlp --run nlp_... [--decoding greedy|beam --beam-size 3 --max-len 160] [--out f.json]
    mediscan eval-nlp --run nlp_... --consistency [--cv-run run_059]   # + метрики з фільтрами звіту API
    mediscan rescore --all                               # macro_14_consistent для наявних ранів -> runs/_rescore/
    mediscan eval-domains --run run_055 [--device cpu]  # MIMIC val + CheXpert val + CheXpert радіологи -> domains.json
    mediscan robustness --run ens_004                    # стійкість до фото-артефактів -> robustness.json
    mediscan train-view-detector [--device cpu]          # детектор «фронтальний CXR / ні» для API (input guard)
    mediscan probe-vram experiment=densenet121_ema       # пікова VRAM кроку тренування (GPU має бути вільна)
    mediscan doctor
    mediscan data stats [--cooccur]
    mediscan data parents                                # «порожній батько при позитивній дитині» (NaN vs 0.0)
    mediscan data chexpert-labelers                      # CheXpert labeler vs CheXbert
    mediscan data prep-chexpert [--labels chexbert] [--limit N]   # CheXpert -> 256 px + спліти chexpert_v1
    mediscan export-app [--out export/app_bundle]        # пакет моделі для окремого сервісу (ONNX/TorchScript/JSON)
    mediscan export-golden [--out export/golden]         # еталонні відповіді API (локально, MIMIC DUA)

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


def _cached_val_logits(run_dir: Path, weight_files: list[Path]):
    """(logits, labels) з <run_dir>/predictions_val.npz, якщо кеш чесний; інакше None.

    Умови: є сирі logits, md5 strict_val.csv той самий, npz новіший за всі файли ваг (ваги не мінялись після).
    """
    import numpy as np

    from mediscan.models import registry

    npz = run_dir / "predictions_val.npz"
    if not npz.exists():
        return None
    d = np.load(npz, allow_pickle=False)
    if "logits" not in d.files or "meta" not in d.files:
        return None
    meta = json.loads(str(d["meta"]))
    if meta.get("split_md5") != registry.split_hashes().get("strict_val.csv"):
        return None
    if any(not w.exists() or w.stat().st_mtime > npz.stat().st_mtime for w in weight_files):
        return None
    return d["logits"].astype(np.float32), d["labels"].astype(np.float32)


@app.command("thresholds")
def thresholds_cmd(
    run: str = typer.Option(None, help="Ран (run_XXX...), для ваг якого рахувати пороги"),
    champion: bool = typer.Option(False, "--champion", help="Пороги чемпіона -> його run_dir і champion.json"),
    method: str = typer.Option(
        "youden", help="youden | f1 | spec90 | f1_grid | fbeta; кілька через кому або all (= youden,f1,spec90)"
    ),
    beta: float = typer.Option(1.0, help="beta для fbeta"),
    use_cache: bool = typer.Option(
        True, "--cache/--no-cache", help="Логіти val з predictions_val.npz рану (без GPU), якщо кеш свіжий"
    ),
    device: str = typer.Option("auto", help="auto | cuda | cpu (лише якщо кешу немає)"),
) -> None:
    """Пороги класів на val + таблиця «як у застосунку» (позитивів/хибних тривог на знімок, macro sens/spec/F1).

    youden -> thresholds.json (+ поле thresholds у champion.json, як раніше); f1 / spec90 -> thresholds_<m>.json.
    З --champion усі пораховані набори з APP_METHODS пишуться в champion.json -> thresholds_sets; активний набір
    для API вибирає configs/api.yaml (api.threshold_method).
    """
    from datetime import datetime

    from mediscan.constants import LABELS
    from mediscan.evaluation.calibration import apply_calibration, load_run_calibration
    from mediscan.evaluation.thresholds import (
        APP_METHODS,
        METHODS,
        compute_thresholds,
        format_summary_table,
        level_summary,
        operating_points,
        threshold_summary,
    )
    from mediscan.models import registry

    if bool(run) == champion:
        raise typer.BadParameter("вкажи або --run, або --champion")
    methods = list(APP_METHODS) if method == "all" else [m.strip() for m in method.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        raise typer.BadParameter(f"невідомі методи {bad}; доступні: {METHODS} або all")
    info = registry.load_champion() if champion else None
    if champion:
        run_dir = Path(registry._abs(info["run_dir"]))
        weight_files = (
            [Path(registry._abs(m["weights"])) for m in info["members"]]
            if registry.is_ensemble(info)
            else [Path(registry._abs(info["weights"])), run_dir / "best.pth"]
        )
    else:
        run_dir = Path(registry.find_run_dir(run))
        if (run_dir / "members.json").exists():
            raise typer.BadParameter("для ансамблю пороги рахує mediscan ensemble (або --champion, якщо він чемпіон)")
        weight_files = [run_dir / "best.pth"]

    cached = _cached_val_logits(run_dir, weight_files) if use_cache else None
    if cached is not None:
        logits, labels = cached
        typer.echo(f"Логіти val з кешу {run_dir.name}/predictions_val.npz (GPU не потрібна)")
    else:
        from torch.utils.data import DataLoader

        from mediscan.data.labels import load_labels
        from mediscan.data.preprocess import MultiSpecDataset, spec_from_run
        from mediscan.evaluation.predict import predict_logits
        from mediscan.paths import get_paths
        from mediscan.utils.device import get_device

        dev = get_device(device)
        paths = get_paths()
        if champion:
            model, info = registry.load_champion_model(dev)  # одиночна модель або ансамбль
            specs = registry.champion_specs(info)  # свій img_size кожній моделі
        else:
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            model = registry.build_model(metrics["model_name"], str(run_dir / "best.pth"), dev)
            specs = [spec_from_run(run_dir)]
        df = load_labels(str(paths.split("strict_val.csv")))
        ds = MultiSpecDataset(df, str(paths.images_root), specs)
        logits, labels = predict_logits(model, DataLoader(ds, batch_size=32, num_workers=2), dev)
        del model
    # Пороги рахуються на ВІДКАЛІБРОВАНИХ ймовірностях рану (temperature.json), як їх бачить API
    probs = apply_calibration(logits, load_run_calibration(run_dir))

    sets, summaries = {}, {}
    for m in methods:
        thr = compute_thresholds(labels, probs, list(LABELS), method=m, beta=beta)
        suffix = "" if m == "youden" else f"_{m}"
        out = run_dir / f"thresholds{suffix}.json"
        out.write_text(json.dumps(thr, indent=4), encoding="utf-8")
        summaries[m] = threshold_summary(labels, probs, thr, list(LABELS))
        (run_dir / f"thresholds_report{suffix}.json").write_text(
            json.dumps(
                {
                    "method": m,
                    "beta": beta,
                    "split": "val",
                    "thresholds": thr,
                    "operating_points": operating_points(labels, probs, list(LABELS), thr),
                    "summary": summaries[m],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        sets[m] = thr
        typer.echo(f"Пороги ({m}) -> {out}")

    current = run_dir / "thresholds.json"
    if "youden" not in sets and current.exists():  # для порівняння: пороги, які зараз у рані (Youden)
        cur = json.loads(current.read_text(encoding="utf-8"))
        summaries = {"поточні": threshold_summary(labels, probs, cur, list(LABELS)), **summaries}
    true_pos = summaries[methods[0]]["true_pos_per_image"]
    typer.echo(f"\nval ({len(labels)} знімків; справжніх позитивних міток на знімок {true_pos:.2f}):")
    typer.echo(format_summary_table(summaries))
    levels = None
    if {"f1", "spec90"} <= set(sets):
        levels = level_summary(labels, probs, sets, "f1", list(LABELS))
        typer.echo(
            "\nРівні (f1 + spec90): "
            + "; ".join(
                f"{k}: {v['per_image']:.2f}/знімок, справжніх позитивів {v['share_true_positive']:.0%}"
                for k, v in levels.items()
            )
        )
    (run_dir / "thresholds_summary.json").write_text(
        json.dumps({"split": "val", "methods": summaries, "levels": levels}, indent=2), encoding="utf-8"
    )

    if champion:
        from mediscan.evaluation.metrics import masked_macro_weighted_auroc

        macro, _, _ = masked_macro_weighted_auroc(labels, probs, list(LABELS))
        fields = {"val_auroc_recomputed": round(macro, 4)}
        if "youden" in sets:
            fields.update(
                thresholds=sets["youden"],
                thresholds_file=registry._rel(str(run_dir / "thresholds.json")),
                thresholds_method="Youden J на strict_val (No Finding: F0.5, >=0.35)",
            )
        app_sets = {m: t for m, t in sets.items() if m in APP_METHODS}
        if app_sets:
            prev = registry.champion_threshold_sets(info)
            prev.update(app_sets)
            fields.update(
                thresholds_sets=prev,
                thresholds_sets_run=info["run"],
                thresholds_sets_split="val",
                thresholds_sets_at=datetime.now().isoformat(timespec="seconds"),
            )
        registry.update_champion(**fields)
        typer.echo(f"\nchampion.json оновлено ({', '.join(sets)}; val macro {macro:.4f})")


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
    from mediscan.api.app import load_settings
    from mediscan.api.service import MediScanService
    from mediscan.utils.device import get_device

    settings = load_settings()  # той самий набір порогів, що в API (api.threshold_method)
    svc = MediScanService.from_champion(
        get_device(device), use_nlp=False, threshold_method=settings["threshold_method"]
    )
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
        typer.echo(f"\n{path}  ({svc.arch}, {svc.info.get('run')}, пороги {svc.threshold_method})")
        for r in rows:
            mark = "✔" if r["is_detected"] else " "
            level = f"  {r['level']}" if r.get("level") else ""
            typer.echo(f"  {mark} {r['name_uk']:<28} {r['probability']:.3f}  (поріг {r['threshold']:.3f}){level}")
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
    strip: bool = typer.Option(
        None, "--strip/--no-strip", help="Прибрати речення-порівняння (дефолт: api.strip_comparisons)"
    ),
) -> None:
    """Згенерувати текстовий звіт для знімків (NLP-модель з models/nlp/)."""
    from mediscan.api.app import load_settings
    from mediscan.api.service import MediScanService
    from mediscan.utils.device import get_device

    strip = load_settings()["strip_comparisons"] if strip is None else strip
    svc = MediScanService.from_champion(get_device(device), use_nlp=True, strip_comparisons=strip)
    if method:
        svc.nlp.decoding = {**svc.nlp.decoding, "method": method}
    for path in images:
        x = svc.preprocess_nlp(path.read_bytes())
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
    decoder: str = typer.Option(
        "lstm",
        help="lstm | attn (Show-Attend-Tell) | transformer (B1) | llm (B2: мала LLM + LoRA) "
        "| vlm-ft (B3: SmolVLM + LoRA)",
    ),
    section: str = typer.Option("both", help="Ціль: both (findings + impression) | findings | impression"),
    n_layers: int = typer.Option(4, help="transformer: шарів"),
    d_model: int = typer.Option(512, help="transformer: розмірність"),
    base_model: str = typer.Option(
        None, help="llm: HuggingFaceTB/SmolLM2-360M-Instruct | Qwen/Qwen2.5-0.5B-Instruct; vlm-ft: SmolVLM-256M/500M"
    ),
    grad_accum: int = typer.Option(4, help="llm / vlm-ft: накопичення градієнта"),
    lora_r: int = typer.Option(16, help="llm / vlm-ft: ранг LoRA"),
    max_steps: int = typer.Option(None, help="llm / vlm-ft: макс. кроків оптимізатора на епоху (заміри, smoke)"),
    init_from: str = typer.Option(
        None, help="llm / vlm-ft: продовжити з рану (тека nlp_*): LoRA + префікс, новий цикл warmup+cosine"
    ),
    val_limit: int = typer.Option(None, help="llm / vlm-ft: не більше N пар val для val loss"),
    max_target_tokens: int = typer.Option(256, help="llm / vlm-ft: макс. субтокенів цілі"),
    image_longest: int = typer.Option(512, help="vlm-ft: довша сторона знімка"),
    no_grad_ckpt: bool = typer.Option(False, "--no-grad-ckpt", help="llm / vlm-ft: без gradient checkpointing"),
) -> None:
    """Тренування NLP-декодера звітів на замороженому CV-енкодері (або VLM з LoRA). Довге — з дозволу автора."""
    from datetime import datetime

    from mediscan.paths import get_paths
    from mediscan.training.nlp_trainer import promote_nlp, resolve_encoder, train_nlp

    if promote and limit:
        raise typer.BadParameter("--promote несумісний з --limit (smoke-ран не промоутиться)")
    paths = get_paths()
    base = paths.runs_root / "_smoke" if (limit or max_steps) else paths.runs_root
    if decoder in ("llm", "vlm-ft"):
        from mediscan.training.lm_trainer import train_lm_decoder

        bm = base_model or (
            "HuggingFaceTB/SmolLM2-360M-Instruct" if decoder == "llm" else "HuggingFaceTB/SmolVLM-256M-Instruct"
        )
        tag = bm.split("/")[-1].replace("-Instruct", "").lower()
        run_dir = base / f"nlp_{datetime.now():%Y%m%d_%H%M%S}_{decoder}_{tag}_{section}"
        typer.echo(f"{decoder}: {bm} -> {run_dir}")
        out = train_lm_decoder(
            decoder,
            bm,
            run_dir,
            section=section,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            lr=lr,
            lora_r=lora_r,
            lora_alpha=2 * lora_r,
            limit=limit,
            val_limit=val_limit,
            patience=patience or None,
            device=device,
            num_workers=num_workers,
            encoder_run=encoder_run,
            max_target_tokens=max_target_tokens,
            image_longest=image_longest,
            gradient_checkpointing=not no_grad_ckpt,
            max_steps=max_steps,
            init_from=(get_paths().runs_root / init_from) if init_from else None,
        )
        cfg = json.loads((out / "nlp_config.json").read_text(encoding="utf-8"))
        typer.echo(
            f"Готово: {out}\nbest val loss {cfg['best_val_loss']:.4f} (епоха {cfg['best_epoch']}/{cfg['epochs_run']}), "
            f"пари {cfg['splits']}, параметри {cfg['params']}, пік VRAM {cfg['peak_vram_mb']} МБ, "
            f"зразків/с {cfg['history']['samples_per_s']}, повна епоха ≈ {cfg['est_full_epoch_seconds']} с"
        )
        if promote:
            typer.echo(f"Промоутнуто в {promote_nlp(out)}")
        typer.echo(f"Оцінка: mediscan eval-nlp --run {out if (limit or max_steps) else out.name}")
        return
    run_name, arch, weights = resolve_encoder(encoder_run)
    run_dir = base / (
        f"nlp_{datetime.now():%Y%m%d_%H%M%S}_{arch}"
        + ("" if decoder == "lstm" else f"_{decoder}")
        + ("" if section == "both" else f"_{section}")
    )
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
        section=section,
        transformer_cfg={"n_layers": n_layers, "d_model": d_model, "ff_dim": 4 * d_model}
        if decoder == "transformer"
        else None,
    )
    cfg = json.loads((out / "nlp_config.json").read_text(encoding="utf-8"))
    typer.echo(
        f"Готово: {out}\nbest val loss {cfg['best_val_loss']:.4f} (епоха {cfg['best_epoch']}/{cfg['epochs_run']}), "
        f"словник {cfg['vocab_size']}, пари {cfg['splits']}"
    )
    if promote:
        typer.echo(f"Промоутнуто в {promote_nlp(out)}")
    typer.echo(f"Оцінка: mediscan eval-nlp --run {out if limit else out.name}")


@app.command("nlp-zeroshot")
def nlp_zeroshot_cmd(
    base_model: str = typer.Option(..., help="Готова VLM з HF, напр. google/medgemma-4b-it"),
    name: str = typer.Option(..., help="Коротка назва для теки рану"),
    section: str = typer.Option("findings"),
    quant: str = typer.Option("4bit", help="4bit (bitsandbytes) | none"),
    prompt: str = typer.Option(None, help="Промпт (дефолт — за секцією)"),
    system_prompt: str = typer.Option("You are an expert radiologist.", help="Системний промпт ('' — без нього)"),
    image_longest: int = typer.Option(None, help="Довша сторона знімка перед процесором моделі (дефолт — як є)"),
) -> None:
    """B4: тека рану для готової VLM без донавчання (decoder vlm-zs) -> mediscan eval-nlp --subset official_test."""
    from mediscan.training.lm_trainer import create_zeroshot_run

    d = create_zeroshot_run(
        base_model,
        name,
        section=section,
        quant=None if quant == "none" else quant,
        prompt=prompt,
        system_prompt=system_prompt or None,
        image_longest=image_longest,
    )
    typer.echo(
        f"-> {d}\nОцінка (лише чистий перетин з офіційним test): mediscan eval-nlp --run {d.name} "
        f"--section {section} --subset official_test --batch-size 4"
    )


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
    consistency: bool = typer.Option(
        False, "--consistency", help="Ще й метрики з фільтрами звіту API (порівняння, узгодженість з класифікатором)"
    ),
    cv_run: str = typer.Option(None, help="CV-ран для рівнів (дефолт: чемпіон); потрібні його npz і пороги f1/spec90"),
    section: str = typer.Option(
        "both", help="Референс: both (findings + impression) | findings (як LLaVA-Rad / MAIRA) | impression"
    ),
    subset: str = typer.Option(None, help="official_test: лише strict_<split> ∩ офіційний test MIMIC-CXR"),
    lit_metrics: str = typer.Option(
        "all", "--lit-metrics", help="Метрики як у статтях: all | none | chexbert,radgraph,bertscore"
    ),
    bertscore_model: str = typer.Option(None, help="Модель BERTScore (дефолт distilroberta-base)"),
    lit_device: str = typer.Option(None, help="Пристрій для CheXbert / RadGraph / BERTScore (дефолт = --device; cpu)"),
) -> None:
    """Генерація звітів (greedy) + BLEU-1..4, ROUGE-L, METEOR, клінічна узгодженість -> nlp_metrics.json.

    Метрики як у літературі (CheXbert F1 micro/macro 14 і 5 класів, RadGraph F1, BERTScore) — --lit-metrics;
    ваги з Hugging Face (StanfordAIMI/RRG_scorers, distilroberta-base), тексти нікуди не надсилаються.
    """
    from mediscan.evaluation.report_metrics import format_literature, parse_metrics
    from mediscan.models import registry
    from mediscan.models.registry import find_run_dir
    from mediscan.training.nlp_trainer import evaluate_nlp

    try:
        lit = parse_metrics(lit_metrics)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e

    run_dir = Path(run) if Path(run).is_dir() else Path(find_run_dir(run))
    cons_dir, active = None, "f1"
    if consistency:
        from mediscan.api.app import load_settings

        active = load_settings()["threshold_method"]
        cons_dir = Path(find_run_dir(cv_run)) if cv_run else Path(registry._abs(registry.load_champion()["run_dir"]))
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
            consistency_run=cons_dir,
            active_method=active,
            section=section,
            subset=subset,
            lit_metrics=lit,
            bertscore_model=bertscore_model,
            lit_device=lit_device,
        )
    except PermissionError as e:
        typer.echo(f"Відмовлено: {e}", err=True)
        raise typer.Exit(2) from e
    t = res["text"]
    meteor = "н/д" if t["meteor"] is None else f"{t['meteor']:.4f}"
    typer.echo(
        f"{run_dir.name} [{split}{'/' + subset if subset else ''}, секція {section}, n={res['n']}, "
        f"{res['decoding']['method']}]: "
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
    for line in format_literature(res.get("literature") or {}):
        typer.echo(line)
    if res.get("filters"):
        from mediscan.evaluation.report_filter import format_filters

        meta = res["filters_meta"]
        typer.echo(
            f"\nФільтри звіту (рівні {meta['cv_run']}, пороги {meta['active_thresholds']}; rule-based macro-F1):"
        )
        typer.echo(format_filters(res["filters"]))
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
    domains: bool = typer.Option(True, "--domains/--no-domains", help="Ще домени CheXpert і стійкість (з кешів)"),
) -> None:
    """Парний bootstrap Δ AUROC (A − B) на тих самих знімках val: macro-14, core-12, класи; p = P(Δ ≤ 0).

    З --domains (дефолт): ще парний Δ на CheXpert val / radiologist-valid (кеші mediscan eval-domains) і середнє
    падіння macro AUROC у mediscan robustness обох ранів."""
    from mediscan.evaluation.compare import IncomparableRuns, compare_runs, format_comparison

    try:
        res = compare_runs(run_a, run_b, n_boot=n_boot, seed=seed, domains=domains)
    except (IncomparableRuns, FileNotFoundError, ValueError) as e:
        typer.echo(f"Порівняння неможливе: {e}", err=True)
        raise typer.Exit(1) from e
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    typer.echo(text if as_json else format_comparison(res))


@app.command("compare-nlp")
def compare_nlp(
    run_a: str = typer.Argument(..., help="Кандидат A (тека nlp_*)"),
    run_b: str = typer.Argument(..., help="База B (тека nlp_*)"),
    samples: str = typer.Option(
        "nlp_samples_findings.csv.gz", help="Файл поприкладних метрик з eval-nlp (однаковий для A і B)"
    ),
    n_boot: int = typer.Option(2000, help="Bootstrap-ресемплів по пацієнтах"),
    seed: int = typer.Option(42),
) -> None:
    """Парний bootstrap Δ (A − B) метрик звітів на тих самих знімках: CheXbert micro/macro-14/5, RadGraph, BERTScore.

    Потрібні nlp_samples*.csv.gz обох ранів (пише eval-nlp --lit-metrics). JSON -> runs/_compare_nlp/."""
    from mediscan.evaluation.report_compare import compare_runs, format_compare
    from mediscan.paths import get_paths

    root = get_paths().runs_root
    try:
        res = compare_runs(root / run_a, root / run_b, samples, out_dir=root / "_compare_nlp", n_boot=n_boot, seed=seed)
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"Порівняння неможливе: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo("\n".join(format_compare(res)))
    typer.echo(f"-> {res['saved_to']}")


@app.command("promote-nlp")
def promote_nlp_cmd(run: str = typer.Argument(..., help="Тека nlp_* у runs/")) -> None:
    """Зробити NLP-ран активним для API: runs/<run> -> models/nlp/ (старі файли -> *.bak_<дата>). Без перетренування."""
    import json

    from mediscan.paths import get_paths
    from mediscan.training.nlp_trainer import promote_nlp

    paths = get_paths()
    run_dir = paths.runs_root / run
    if not (run_dir / "nlp_config.json").exists():
        typer.echo(f"Немає {run_dir / 'nlp_config.json'}", err=True)
        raise typer.Exit(1)
    cfg = json.loads((run_dir / "nlp_config.json").read_text(encoding="utf-8"))
    champ = paths.models_root / "champion.json"
    champ_run = json.loads(champ.read_text(encoding="utf-8")).get("run") if champ.exists() else None
    if cfg.get("encoder_run") and champ_run and cfg["encoder_run"] != champ_run:
        typer.echo(f"Увага: енкодер NLP {cfg['encoder_run']} != CV-чемпіон {champ_run}", err=True)
    try:
        dst = promote_nlp(run_dir, paths)
    except ValueError as e:
        typer.echo(f"Не промоутнуто: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"Промоутнуто {run} ({cfg.get('decoder')}, секція {cfg.get('section', 'both')}) -> {dst}")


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


def _devices(device: str):
    from mediscan.utils.device import get_device

    return get_device(device)


@app.command()
def benchmark(
    targets: str = typer.Option("champion,ens_004_chx4", help="Рани / ансамблі через кому (champion = поточний)"),
    device: str = typer.Option("cuda,cpu", help="cuda,cpu | cpu"),
    n_runs: int = typer.Option(100, help="Прогонів batch=1 на GPU (після warm-up)"),
    cpu_runs: int = typer.Option(100, help="Прогонів batch=1 на CPU"),
    api_images: int = typer.Option(20, help="Знімків val для NLP і API (на CPU — вдвічі менше)"),
    nlp_api: bool = typer.Option(True, "--nlp-api/--no-nlp-api", help="NLP-генерація і повний час API"),
    onnx: bool = typer.Option(True, "--onnx/--no-onnx", help="Експорт першого рану в ONNX + onnxruntime на CPU"),
    force: bool = typer.Option(False, "--force", help="Міряти, навіть якщо GPU зайнята"),
    out: str = typer.Option(None, help="JSON (дефолт ../docs/reports/benchmark_<дата>.json)"),
    nlp_runs: str = typer.Option(
        None, help="Етап 2: лише NLP-рани через кому (будь-які декодери) -> ../docs/reports/benchmark_nlp_<дата>.json"
    ),
) -> None:
    """Швидкодія: параметри, розмір ваг, GFLOPs, затримка (GPU fp32/fp16, CPU), throughput, VRAM, NLP, API."""
    from mediscan.evaluation.benchmark import format_benchmark, gpu_status, run_benchmark
    from mediscan.models import registry

    devs = tuple(d.strip() for d in device.split(",") if d.strip())
    st = gpu_status()
    if "cuda" in devs and st and (st["util_pct"] > 10 or st["mem_used_mb"] > 1500) and not force:
        typer.echo(
            f"GPU зайнята ({st['util_pct']}%, {st['mem_used_mb']} MiB): заміри будуть некоректні. "
            "Дочекайся, поки звільниться, або --device cpu / --force",
            err=True,
        )
        raise typer.Exit(2)
    if nlp_runs:
        from datetime import datetime

        from mediscan.evaluation.benchmark import bench_nlp_run, format_nlp_runs, hardware_info

        rows = []
        for r in (x.strip() for x in nlp_runs.split(",") if x.strip()):
            for d in devs:
                rows.append(bench_nlp_run(r, d, n_images=api_images if d == "cuda" else max(5, api_images // 2)))
        path = (
            Path(out)
            if out
            else registry.get_paths().root.parent
            / "docs"
            / "reports"
            / (f"benchmark_nlp_{datetime.now():%Y-%m-%d}.json")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        keep = [
            r for r in old.get("runs", []) if (r["run"], r["device"]) not in {(x["run"], x["device"]) for x in rows}
        ]
        res = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "hardware": hardware_info(),
            "runs": keep + rows,
        }
        path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        typer.echo(format_nlp_runs(res["runs"]))
        typer.echo(f"\n-> {path}")
        return
    ts = []
    for t in (x.strip() for x in targets.split(",") if x.strip()):
        ts.append(Path(registry._abs(registry.load_champion()["run_dir"])).name if t == "champion" else t)
    path, res = run_benchmark(
        tuple(ts),
        devs,
        n_runs=n_runs,
        cpu_runs=cpu_runs,
        api_images=api_images,
        with_nlp_api=nlp_api,
        with_onnx=onnx,
        out=Path(out) if out else None,
    )
    typer.echo(format_benchmark(res))
    typer.echo(f"\n-> {path}")


@app.command("eval-domains")
def eval_domains_cmd(
    run: str = typer.Option(..., "--run", help="Ран або ансамбль: run_055, ens_004 ..."),
    device: str = typer.Option("auto", help="auto | cuda | cpu (cpu — якщо GPU зайнята тренуванням)"),
    domains: str = typer.Option(
        "mimic_val,chexpert_val,chexpert_valid_radiologist",
        help="Домени через кому; nih_test — зовнішній NIH ChestX-ray14 (після mediscan data prep-nih)",
    ),
    n_boot: int = typer.Option(1000, help="Bootstrap по пацієнтах (0 = без CI)"),
    min_count: int = typer.Option(10, help="Мін. позитивів і негативів класу в домені, інакше «н/д»"),
    limit: int = typer.Option(None, help="Smoke: перші N знімків домену (без кешу, у runs/_smoke/)"),
    batch_size: int = typer.Option(64),
    num_workers: int = typer.Option(4),
    out_name: str = typer.Option("domains.json", help="Ім'я файлу результату в теці рану"),
) -> None:
    """Крос-доменна оцінка: MIMIC val, CheXpert val, CheXpert valid (радіологи), NIH test -> <run_dir>/domains.json.

    NIH краще окремо: `--domains nih_test --out-name domains_nih.json` (інакше «спільних» класів менше, а
    domains.json рану, який читають report і compare, перепишеться).
    """
    from mediscan.evaluation.domains import DOMAINS, eval_domains, format_domains

    ds = tuple(d.strip() for d in domains.split(",") if d.strip())
    bad = [d for d in ds if d not in DOMAINS]
    if bad:
        raise typer.BadParameter(f"невідомі домени {bad}; доступні {DOMAINS}")
    out, res = eval_domains(
        run,
        ds,
        _devices(device),
        n_boot=n_boot,
        min_count=min_count,
        limit=limit,
        batch_size=batch_size,
        num_workers=num_workers,
        out_name=out_name,
    )
    typer.echo(format_domains(res))
    typer.echo(f"-> {out}")


@app.command()
def robustness(
    run: str = typer.Option(..., "--run", help="Ран або ансамбль: run_055, ens_004 ..."),
    device: str = typer.Option("auto", help="auto | cuda | cpu"),
    only: str = typer.Option(None, help="Лише ці спотворення через кому (jpeg,rotate,...)"),
    n_boot: int = typer.Option(200, help="Парний bootstrap для CI падіння (0 = без CI)"),
    limit: int = typer.Option(None, help="Smoke: перші N знімків val (без кешу, у runs/_smoke/)"),
    clahe_n: int = typer.Option(128, help="Знімків для перевірки, чи CLAHE маскує спотворення (0 = пропустити)"),
    batch_size: int = typer.Option(64),
    num_workers: int = typer.Option(4),
) -> None:
    """Стійкість до «фото з телефона»: MIMIC val зі спотвореннями -> падіння macro AUROC, <run_dir>/robustness.json."""
    from mediscan.evaluation.robustness import format_robustness, run_robustness

    out, res = run_robustness(
        run,
        [x.strip() for x in only.split(",")] if only else None,
        _devices(device),
        n_boot=n_boot,
        limit=limit,
        batch_size=batch_size,
        num_workers=num_workers,
        clahe_n=clahe_n,
    )
    typer.echo(format_robustness(res))
    typer.echo(f"-> {out}")


@app.command("train-view-detector")
def train_view_detector_cmd(
    device: str = typer.Option("auto", help="auto | cuda | cpu (на CPU ~5–10 хв)"),
    n_train: int = typer.Option(3000, help="Знімків кожного класу (frontal / lateral) для train"),
    n_val: int = typer.Option(600, help="Знімків кожного класу з відкладених пацієнтів (оцінка)"),
    n_mimic: int = typer.Option(500, help="Фронтальних MIMIC val для перевірки хибних тривог"),
    num_workers: int = typer.Option(0),
) -> None:
    """Детектор «фронтальний CXR / ні» на заморожених фічах чемпіона (CheXpert frontal vs lateral) для API."""
    from mediscan.training.view_detector import train_view_detector

    out, rep = train_view_detector(
        _devices(device), n_train=n_train, n_val=n_val, n_mimic=n_mimic, num_workers=num_workers
    )
    typer.echo(json.dumps(rep["metrics"], ensure_ascii=False, indent=2))
    typer.echo(f"-> {out}  (API знайде його сам за md5 енкодера; закріпити: скопіюй view_detector.json у models/)")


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


@app.command("export-app")
def export_app_cmd(
    out: str = typer.Option(None, help="Тека пакета (дефолт BE/export/app_bundle/; стара тека перезаписується)"),
    n_check: int = typer.Option(3, help="Скільки знімків val для звірки ONNX / TorchScript з PyTorch"),
    triage_boot: int = typer.Option(1000, help="Bootstrap-ресемплів пацієнтів для triage.json"),
) -> None:
    """Пакет моделі для окремого сервісу інференсу (CPU): ONNX + TorchScript + JSON-описи, без імпорту mediscan.

    Береться те, що зараз обслуговує `mediscan serve`: champion.json, models/nlp/, configs/api.yaml."""
    from mediscan.export.bundle import export_app

    res = export_app(out, n_check=n_check, triage_boot=triage_boot)
    c = res["check"]
    typer.echo(f"-> {res['out']}  ({len(res['files'])} файлів)")
    typer.echo(f"ONNX проти PyTorch, max |Δ|: {json.dumps(c['onnx_vs_pytorch'])}")
    typer.echo(f"TorchScript проти PyTorch, max |Δ|: {json.dumps(c['torchscript_vs_pytorch'])}")
    if "nlp" in c:
        typer.echo(f"NLP: {json.dumps(c['nlp'])}")
    typer.echo(f"triage: обрано {res['triage_selected']}")
    typer.echo("Перевірка без mediscan: python scripts/bundle_smoke.py --bundle <тека> [--golden export/golden]")


@app.command("export-golden")
def export_golden_cmd(
    out: str = typer.Option(None, help="Тека (дефолт BE/export/golden/; лише локально — MIMIC DUA)"),
    device: str = typer.Option("cpu", help="cpu (дефолт, детерміновано) | cuda | auto"),
    seed: int = typer.Option(2026, help="random_state вибору знімків val"),
) -> None:
    """Еталонні відповіді поточного API (TestClient, налаштування serve): 10 знімків val + 2 синтетичні."""
    from mediscan.export.golden import export_golden

    res = export_golden(out, device=device, seed=seed)
    for it in res["items"]:
        typer.echo(f"{it['id']:<22} {it['why']:<34} виявлено {it['n_detected']:>2}  unreliable={it['unreliable']}")
    typer.echo(f"-> {res['out']} ({res['n']} входів, {res['device']})")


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


@data_app.command("prep-chexpert")
def data_prep_chexpert(
    labels: str = typer.Option(
        "chexpert", help="chexpert (train.csv, лейблер як у MIMIC) | chexbert (train_cheXbert.csv)"
    ),
    workers: int = typer.Option(8, help="Потоків ресайзу"),
    limit: int = typer.Option(None, help="Smoke: лише перші N фронтальних знімків train"),
    val_frac: float = typer.Option(0.05, help="Частка пацієнтів у chexpert_val (early stopping претрейну)"),
    seed: int = typer.Option(42),
    min_side: int = typer.Option(100, help="Виключити знімки з коротшою стороною < N px (після ресайзу)"),
) -> None:
    """CheXpert-v1.0-small: фронтальні -> 256 px JPEG q95 (data/interim/chexpert_256) + спліти chexpert_v1."""
    from mediscan.data.chexpert import compare_labelers, format_labeler_table, prep_chexpert
    from mediscan.paths import get_paths

    paths = get_paths()
    if labels == "chexbert":
        typer.echo("Мітки CheXbert vs лейблер CheXpert (фронтальні train, кількості):")
        typer.echo(format_labeler_table(compare_labelers(paths)))
    m = prep_chexpert(
        paths, labels=labels, workers=workers, limit=limit, val_frac=val_frac, seed=seed, min_side=min_side
    )
    typer.echo(f"Знімки: {m['status']} -> {m['images_root']}")
    ex = m["excluded_small"]
    typer.echo(f"Виключено малих (коротша сторона < {ex['min_side']} px): {ex['count']} -> excluded_small.csv")
    for n, f in m["files"].items():
        typer.echo(f"  {n}: {f['rows']} знімків, {f['patients']} пацієнтів")
    typer.echo(f"Проєкції train: {m['views']}; manifest -> {paths.chexpert_splits_root / 'manifest.json'}")


@data_app.command("prep-nih")
def data_prep_nih(
    workers: int = typer.Option(8, help="Потоків ресайзу"),
    limit: int = typer.Option(None, help="Smoke: лише перші N знімків test_list.txt"),
    min_side: int = typer.Option(100, help="Виключити знімки з коротшою стороною < N px (після ресайзу)"),
) -> None:
    """NIH ChestX-ray14: офіційний test_list -> 256 px JPEG q95 (data/interim/nih_256) + nih_cxr14/nih_test.csv.

    Джерело — data/raw/nih-cxr14: розпакований Kaggle-датасет або сам архів *.zip (читається без розпакування).
    """
    from mediscan.data.nih import prep_nih
    from mediscan.paths import get_paths

    paths = get_paths()
    try:
        m = prep_nih(paths, workers=workers, limit=limit, min_side=min_side)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e
    typer.echo(f"Джерело: {m['source_kind']} {m['source']}; знімки: {m['status']} -> {m['images_root']}")
    ex = m["excluded_small"]
    typer.echo(f"Виключено малих (коротша сторона < {ex['min_side']} px): {ex['count']}")
    for n, f in m["files"].items():
        typer.echo(f"  {n}: {f['rows']} знімків, {f['patients']} пацієнтів; проєкції {m['views']}")
    typer.echo(f"Позитиви: {m['positives']}")
    typer.echo(f"Замасковано (у NIH немає): {', '.join(m['masked'])}")
    typer.echo(f"manifest -> {paths.nih_splits_root / 'manifest.json'}")


@data_app.command("official-split")
def data_official_split(
    dry_run: bool = typer.Option(False, "--dry-run", help="Лише порахувати, нічого не писати"),
) -> None:
    """Перетин strict_{train,val,test} з офіційним сплітом MIMIC-CXR + чисті strict_{val,test}_official_test.csv."""
    from mediscan.data.official_split import OVERLAP_JSON, build_official_overlap, format_overlap
    from mediscan.paths import get_paths

    paths = get_paths()
    try:
        res = build_official_overlap(paths, write=not dry_run)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e
    typer.echo(format_overlap(res))
    if not dry_run:
        typer.echo(f"-> {paths.split(OVERLAP_JSON)} + {', '.join(res['subsets'])}")


@data_app.command("chexpert-labelers")
def data_chexpert_labelers() -> None:
    """Як CheXbert (train_cheXbert.csv) кодує 1 / -1 / NaN порівняно з лейблером CheXpert (train.csv), по класах."""
    from mediscan.data.chexpert import compare_labelers, format_labeler_table
    from mediscan.paths import get_paths

    res = compare_labelers(get_paths())
    typer.echo(
        f"Фронтальні train: {res['n']} (з мітками CheXbert: {res['n_chexbert']}); lbl = train.csv, cxb = CheXbert"
    )
    typer.echo(format_labeler_table(res))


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
