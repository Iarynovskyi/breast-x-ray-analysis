"""Фаза 5 (docs/REFACTOR_PLAN.md): перенесення даних, ранів і ваг у нову структуру BE/.

Одноразовий скрипт. За замовчуванням dry-run (лише друкує план); `--apply` виконує.
- Лише переміщення (os.replace у межах диска D: = миттєвий rename). Нічого не видаляється.
- Перед кожним кроком: джерело існує, призначення ще НЕ існує (інакше — зупинка без змін далі).
- Журнал усіх кроків: data/interim/logs/phase5_migration_<час>.json (для відкату: dst -> src).
- Вміст теки p1x не читається й не перелічується (правило 1 CLAUDE.md): переносяться теки цілком.

Запуск з BE/:  python scripts/one_off/2026-10-24_phase5_migrate_layout.py [--apply]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

BE = Path(__file__).resolve().parents[2]
U_ONES_LAST_RUN = 37


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def plan() -> list[tuple[str, str]]:
    """(звідки, куди) відносно BE/. Порядок важливий: спершу дані, потім рани/ваги."""
    m: list[tuple[str, str]] = []
    for i in range(10, 20):
        m.append((f"p{i}", f"data/raw/mimic-cxr-jpg/files/p{i}"))
    for f in ("mimic-cxr-2.0.0-chexpert.csv.gz", "mimic-cxr-2.0.0-metadata.csv.gz",
              "mimic-cxr-2.1.0-test-set-labeled.csv"):
        m.append((f"data/{f}", f"data/raw/mimic-cxr-jpg/{f}"))
    for f in ("strict_train.csv", "strict_val.csv", "strict_test.csv", "mini_metadata_labels_final.csv"):
        m.append((f"data/{f}", f"data/processed/splits/strict_v2/{f}"))
    for f in ("reports_clean.csv", "multimodal_dataset.csv"):
        m.append((f"data/{f}", f"data/processed/nlp/{f}"))
    for f in ("targeted_download_urls.txt", "targeted_new_metadata.csv", "targeted_report_urls.txt"):
        m.append((f"data/{f}", f"data/interim/harvest/{f}"))
    for f in ("urls_to_download.txt", "urls_reports.txt", "download_failures.csv", "broken_strict_train.txt",
              "broken_strict_val.txt"):
        m.append((f"data/{f}", f"data/interim/downloads/{f}"))
    for f in ("download_retry.log", "harvest_full.log", "wget-log", "wget-log.1"):
        m.append((f, f"data/interim/logs/{f}"))
    legacy = [f"curriculum_phase_{i}.csv" for i in range(1, 5)] + [f"strict_phase_{i}.csv" for i in range(1, 5)]
    legacy += ["blind_100_labels.csv", "blind_100_urls.txt", "kfold_history.json", "test_detailed_metrics.json",
               "optimal_thresholds.json", "optimal_thresholds.json.bak_20261024",
               "optimal_thresholds.json.bak_20261024_pre_p1_0"]
    for f in legacy:
        m.append((f"data/{f}", f"data/legacy/{f}"))
    m.append(("data/interesting", "data/legacy/notes/interesting"))
    m.append(("data/interesting_results.txt", "data/legacy/notes/interesting_results.txt"))
    intr = BE / "data" / "intresting"
    if intr.exists():  # одна підтека з битою назвою -> ASCII
        subs = [p.name for p in intr.iterdir() if p.is_dir()]
        if len(subs) == 1:
            m.append((f"data/intresting/{subs[0]}", "data/legacy/notes/class_count_dependency"))
    m.append(("data/plots", "data/legacy/plots"))
    # рани
    exp = BE / "data" / "experiments"
    if exp.exists():
        for d in sorted(p.name for p in exp.iterdir() if p.is_dir()):
            if d == "_smoke":
                for s in sorted(p.name for p in (exp / "_smoke").iterdir() if p.is_dir()):
                    m.append((f"data/experiments/_smoke/{s}", f"runs/_smoke/{s}"))
            elif d == "run_038":
                m.append(("data/experiments/run_038", "runs/_smoke/run_038_legacy_smoke"))
            else:
                m.append((f"data/experiments/{d}", f"runs/legacy/{d}"))
        for f in ("index.csv", "leaderboard.html", "leaderboard.png"):
            m.append((f"data/experiments/{f}", f"runs/legacy/_old_{f}"))
    for d in ("mimic_advanced_focal", "mimic_experiment_1"):
        m.append((f"runs/{d}", f"runs/legacy/tensorboard_mac/{d}"))
    # ваги
    for f in ("champion.json", "champion_convnextv2_tiny.pth", "champion.json.bak_20261024_pre_p1_0"):
        m.append((f"weights/{f}", f"models/{f}"))
    m.append(("weights/custom_nlp_weights.pth", "models/nlp/nlp.pth"))
    m.append(("weights/custom_nlp_config.json", "models/nlp/nlp_config.json"))
    for f in ("advanced_weights.pth", "best_densenet121.pth", "best_efficientnet_b0.pth", "best_resnet50.pth",
              "best_xrv_densenet121.pth", "curriculum_weights.pth", "kfold_best_weights.pth",
              "multimodal_weights.pth", "strict_curriculum_weights.pth"):
        m.append((f"weights/{f}", f"models/legacy/{f}"))
    for f in ("baseline_weights.pth", "expert_pleural_effusion.pth"):
        m.append((f"archive_experiments/{f}", f"models/legacy/{f}"))
    return m


def migrated_json(run_dir: Path, champion: dict) -> dict:
    m = re.match(r"^run_(\d{3})", run_dir.name)
    n = int(m.group(1)) if m else None
    metrics = {}
    if (run_dir / "metrics.json").exists():
        try:
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    split_md5 = metrics.get("split_md5")
    if not split_md5 and champion.get("run") == run_dir.name:
        split_md5 = champion.get("split_md5")
    return {
        "migrated_at": datetime.now().isoformat(timespec="seconds"),
        "from": f"data/experiments/{run_dir.name}",
        "label_regime": ("u_ones_contaminated" if n is not None and n <= U_ONES_LAST_RUN else
                         "restored" if n is not None else "unknown"),
        "weights_available": (run_dir / "best.pth").exists(),
        "split_md5": split_md5,
        "note": "мігровано у фазі 5; метрики в metrics.json — як пораховані під час рану",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="Виконати (без нього — dry-run)")
    a = ap.parse_args()
    os.chdir(BE)
    steps = plan()
    done = [s for s, d in steps if not (BE / s).exists() and (BE / d).exists()]  # уже перенесено (відновлення)
    missing = [s for s, d in steps if not (BE / s).exists() and not (BE / d).exists()]
    clash = [d for s, d in steps if (BE / s).exists() and (BE / d).exists()]
    print(f"Уже перенесено раніше: {len(done)}")
    print(f"Кроків: {len(steps)} | джерел немає: {len(missing)} | призначення вже існують: {len(clash)}")
    for s in missing:
        print("  [немає джерела, пропускаю]", s)
    for d in clash:
        print("  [ПРИЗНАЧЕННЯ ІСНУЄ]", d)
    if clash:
        print("Зупинка: призначення вже існують — нічого не переміщено.")
        return 1
    split_md5_before = {f: md5(BE / "data" / f) for f in ("strict_train.csv", "strict_val.csv", "strict_test.csv")
                        if (BE / "data" / f).exists()}
    for s, d in steps:
        if (BE / s).exists():
            print(f"  {s}  ->  {d}")
    if not a.apply:
        print("\nDry-run. Запусти з --apply, щоб виконати.")
        return 0

    log = {"started": datetime.now().isoformat(timespec="seconds"), "moves": [], "split_md5_before": split_md5_before}
    log_dir = BE / "data" / "interim" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"phase5_migration_{datetime.now():%Y%m%d_%H%M%S}.json"
    try:
        for s, d in steps:
            src, dst = BE / s, BE / d
            if not src.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(1, 6):
                try:
                    os.replace(src, dst)  # той самий том -> атомарний rename
                    break
                except PermissionError:
                    if attempt == 5:
                        print(f"Не вдалося перенести {s}: тека зайнята іншим процесом (PyCharm/Провідник/антивірус?).")
                        raise
                    time.sleep(3)
            log["moves"].append({"from": s, "to": d})
    finally:
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    # migrated.json у кожен легасі-ран
    champion = json.loads((BE / "models" / "champion.json").read_text(encoding="utf-8"))
    for run_dir in sorted((BE / "runs" / "legacy").glob("*")):
        if run_dir.is_dir() and not run_dir.name.startswith(("_", "tensorboard")):
            (run_dir / "migrated.json").write_text(json.dumps(migrated_json(run_dir, champion), ensure_ascii=False,
                                                              indent=2), encoding="utf-8")

    # champion.json і NLP-конфіг: нові шляхи (вміст ваг і md5 сплітів не змінюються)
    champion.update(weights="models/champion_convnextv2_tiny.pth", run_dir="runs/legacy/run_037",
                    thresholds_file="runs/legacy/run_037/thresholds.json",
                    paths_migrated_at=datetime.now().isoformat(timespec="seconds"))
    (BE / "models" / "champion.json").write_text(json.dumps(champion, ensure_ascii=False, indent=4), encoding="utf-8")
    nlp_cfg_path = BE / "models" / "nlp" / "nlp_config.json"
    nlp_cfg = json.loads(nlp_cfg_path.read_text(encoding="utf-8"))
    nlp_cfg.update(weights="models/nlp/nlp.pth", vocab_source="data/processed/nlp/multimodal_dataset.csv")
    nlp_cfg_path.write_text(json.dumps(nlp_cfg, ensure_ascii=False, indent=4), encoding="utf-8")

    # маніфест сплітів (md5 мають збігтися з champion.json.split_md5)
    sp = BE / "data" / "processed" / "splits" / "strict_v2"
    import pandas as pd

    files = {}
    for f in ("strict_train.csv", "strict_val.csv", "strict_test.csv"):
        df = pd.read_csv(sp / f, usecols=["subject_id"])
        files[f] = {"md5": md5(sp / f), "rows": len(df), "patients": int(df["subject_id"].nunique())}
    manifest = {
        "split": "strict_v2", "created": "2026-09 (GroupShuffleSplit по subject_id, seed 42); мітки відновлено 2026-10-21",
        "uncertain_policy": "U-Ignore: -1 зберігається в CSV, маскується в лосі й метриках",
        "master": {"file": "mini_metadata_labels_final.csv", "md5": md5(sp / "mini_metadata_labels_final.csv")},
        "files": files, "matches_champion_split_md5": {k: v["md5"] for k, v in files.items()} == champion["split_md5"],
        "moved_at": datetime.now().isoformat(timespec="seconds"),
    }
    (sp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    plots_readme = BE / "data" / "legacy" / "plots" / "README.md"
    if plots_readme.parent.exists() and not plots_readme.exists():
        plots_readme.write_text(
            "# Не для диплома\n\nЦі PNG згенеровано `legacy/archive_experiments/plot_diploma_graphs.py` із "
            "**захардкоджених чисел** (див. docs/REFACTOR_PLAN.md, розділ 4). Вони не відтворюються з даних. "
            "Актуальні фігури: `mediscan report --run RUN`.\n", encoding="utf-8")
    print(f"\nГотово: {len(log['moves'])} переміщень. Журнал: {log_path}")
    print("Маніфест збігається з champion.json.split_md5:", manifest["matches_champion_split_md5"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
