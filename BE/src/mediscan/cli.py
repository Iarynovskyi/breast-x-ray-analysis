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
    mediscan doctor
    mediscan data stats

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
    from mediscan.evaluation.predict import predict_loader
    from mediscan.evaluation.thresholds import compute_thresholds, operating_points
    from mediscan.models import registry
    from mediscan.paths import get_paths
    from mediscan.utils.device import get_device

    if bool(run) == champion:
        raise typer.BadParameter("вкажи або --run, або --champion")
    paths = get_paths()
    if champion:
        info = registry.load_champion()
        run_dir, arch, weights = Path(paths.root / info["run_dir"]), info["arch"], paths.root / info["weights"]
    else:
        run_dir = Path(registry.find_run_dir(run))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        arch, weights = metrics["model_name"], run_dir / "best.pth"
    device = get_device()
    model = registry.build_model(arch, str(weights), device)
    df = load_labels(str(paths.split("strict_val.csv")))
    ds = MIMICDataset(df, str(paths.images_root), get_transforms(False, arch == "xrv_densenet121"))
    probs, labels = predict_loader(model, DataLoader(ds, batch_size=32, num_workers=2), device)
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
        out = build_run_report(run, final=final, cam=cam, cam_method=cam_method, n_boot=n_boot)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(f"report.html -> {out['html']}\nreport.md -> {out['md']}")


@data_app.command("stats")
def data_stats(out: str = typer.Option(None, help="Зберегти JSON")) -> None:
    """Розміри сплітів, пацієнти, AP/PA, поширеність =1 і частка -1 по класах (на сирих мітках)."""
    import pandas as pd

    from mediscan.constants import LABELS
    from mediscan.paths import get_paths

    paths = get_paths()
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
