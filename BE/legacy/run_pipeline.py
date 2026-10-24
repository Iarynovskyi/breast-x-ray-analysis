import os
import sys
import json
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import argparse

from scripts_data_prep.build_curriculum_strict import build_strict_curriculum
from scripts_training.train_asl import train_asl
from scripts_evaluation.find_thresholds import find_optimal_thresholds
from scripts_training.train_custom_nlp import train_nlp
from mediscan.models.registry import git_commit_hash, split_hashes, maybe_promote, SPLIT_CSVS

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10


def plot_experiment(cv_history, nlp_history, run_dir, model_name):
    if nlp_history is None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), dpi=300)
        epochs_cv = list(range(1, len(cv_history['train_loss']) + 1))

        ax1.plot(epochs_cv, cv_history['train_loss'], color='blue', label='Train Loss')
        ax1.plot(epochs_cv, cv_history['val_loss'], color='orange', label='Val Loss')
        ax1.set_title(f'Loss: {model_name}', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(epochs_cv, cv_history['val_auroc'], marker='o', color='dodgerblue', label='Val AUROC')
        test_score = cv_history.get('final_test_auroc', 0.0)
        ax2.plot(epochs_cv[-1], test_score, '*', color='gold', markersize=16, markeredgecolor='black',
                 label=f'Test AUROC: {test_score:.4f}')
        ax2.set_title(f'AUROC (Hold-out Test): {model_name}', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
    else:
        fig = plt.figure(figsize=(14, 9), dpi=300)
        epochs_cv = list(range(1, len(cv_history['train_loss']) + 1))
        epochs_nlp = list(range(1, len(nlp_history['train_loss']) + 1))

        ax1 = plt.subplot2grid((2, 2), (0, 0))
        ax1.plot(epochs_cv, cv_history['train_loss'], color='blue', label='Train Loss')
        ax1.plot(epochs_cv, cv_history['val_loss'], color='orange', label='Val Loss')
        ax1.set_title(f'Loss CV ({model_name})', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2 = plt.subplot2grid((2, 2), (0, 1))
        ax2.plot(epochs_nlp, nlp_history['train_loss'], color='blue', label='Train Loss')
        ax2.plot(epochs_nlp, nlp_history['val_loss'], color='orange', label='Val Loss')
        ax2.set_title('Loss NLP (LSTM Scribe)', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        ax3 = plt.subplot2grid((2, 2), (1, 0), colspan=2)
        ax3.plot(epochs_cv, cv_history['val_auroc'], marker='o', color='dodgerblue', label='Val AUROC')
        test_score = cv_history.get('final_test_auroc', 0.0)
        ax3.plot(epochs_cv[-1], test_score, '*', color='gold', markersize=16, markeredgecolor='black',
                 label=f'Test AUROC: {test_score:.4f}')
        ax3.set_title(f'AUROC ({model_name}) and Final Control', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

    plt.tight_layout()
    plot_path = os.path.join(run_dir, 'training_evaluation_plot.png')
    plt.savefig(plot_path, dpi=300)
    plt.close()
    return plot_path


def backup_split_csvs():
    """Бекап strict_*.csv перед перебудовою (правило 2 CLAUDE.md). Існуючий бекап не перезаписує."""
    import shutil
    from mediscan.paths import get_paths

    data_dir = str(get_paths().splits_root)
    stamp = datetime.now().strftime('%Y%m%d')
    for name in SPLIT_CSVS:
        src = os.path.join(data_dir, name)
        if not os.path.exists(src):
            continue
        dst = f"{src}.bak_{stamp}"
        i = 1
        while os.path.exists(dst):
            dst = f"{src}.bak_{stamp}_{i}"
            i += 1
        shutil.copy2(src, dst)
        print(f"💾 Бекап {name} -> {os.path.basename(dst)}")


def get_experiment_dir(model_name, smoke=False):
    from mediscan.paths import get_paths

    base_dir = str(get_paths().runs_root)
    os.makedirs(base_dir, exist_ok=True)
    if smoke:
        # Smoke-рани не займають номер run_XXX (A8 у docs/REFACTOR_PLAN.md)
        run_name = f"smoke_{datetime.now():%Y%m%d_%H%M%S}_{model_name}"
        run_dir = os.path.join(base_dir, "_smoke", run_name)
        os.makedirs(run_dir, exist_ok=False)
        return run_name, run_dir
    from mediscan.models.registry import max_run_number

    next_num = max_run_number(base_dir) + 1
    run_name = f"run_{next_num:03d}"
    run_dir = os.path.join(base_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    return run_name, run_dir


def main():
    parser = argparse.ArgumentParser(description="MediScan AI Master Pipeline")
    parser.add_argument('--model', type=str, default='densenet121',
                        choices=['densenet121', 'resnet50', 'efficientnet_b0', 'xrv_densenet121', 'convnext_tiny', 'convnextv2_tiny', 'convnext_small'], help="Model architecture")
    parser.add_argument('--epochs', type=int, default=12, help="Number of epochs for CV")
    parser.add_argument('--batch-size', type=int, default=16, help="Batch size")
    parser.add_argument('--lr', type=float, default=1e-4, help="Learning Rate")
    parser.add_argument('--skip-nlp', action='store_true', help="Skip NLP training (only CV)")
    parser.add_argument('--seed', type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument('--rebuild-split', action='store_true',
                        help="ПЕРЕБУДУВАТИ strict_{train,val,test}.csv (робить бекап *.bak_YYYYMMDD). "
                             "Без цього прапорця спліт не чіпається.")
    parser.add_argument('--skip-data-prep', action='store_true',
                        help="Застарілий: тепер це поведінка за замовчуванням (лишено для сумісності)")
    parser.add_argument('--limit', type=int, default=None, help="Smoke-test: лише перші N рядків кожного спліту")
    parser.add_argument('--no-promote', action='store_true', help="Не робити ран чемпіоном навіть при кращому val")
    args = parser.parse_args()

    print("=" * 70)
    print(f"🚀 START PIPELINE: MODEL {args.model.upper()}")
    print("=" * 70)

    run_name, run_dir = get_experiment_dir(args.model, smoke=bool(args.limit))
    print(f"📁 Run Name: {run_name} | Directory: {run_dir}")
    start_time = datetime.now()

    split_md5_before = split_hashes()
    if args.rebuild_split:
        # Фаза 5: build_curriculum_strict (scripts_data_prep) ще пише спліти за старими шляхами data/.
        # Поки підготовка даних не перенесена в пакет (data/splits.py), перебудову заблоковано.
        parser.error("--rebuild-split тимчасово вимкнено після фази 5: scripts_data_prep ще не знає нових шляхів "
                     "(data/processed/splits/strict_v2). Див. docs/REFACTOR_PLAN.md, data/splits.py.")
        if args.skip_data_prep:
            parser.error("--rebuild-split і --skip-data-prep суперечать одне одному")
        backup_split_csvs()
        build_strict_curriculum()
        if split_hashes() != split_md5_before:
            print("⚠️ Спліт ЗМІНИВСЯ: цей ран не можна порівнювати з попередніми напряму.")
    else:
        print(f"🔒 Спліт не чіпаємо (md5: {split_md5_before})")

    cv_history = train_asl(
        model_name=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        run_dir=run_dir,
        limit=args.limit,
    )
    best_weights = cv_history['best_weights_path']

    # Пороги рахуються на val саме для ваг цього рану -> run_dir/thresholds.json
    thresholds, _ = find_optimal_thresholds(model_name=args.model, weights_path=best_weights,
                                            out_path=os.path.join(run_dir, 'thresholds.json'), limit=args.limit)

    nlp_history = None
    if not args.skip_nlp:
        nlp_history = train_nlp(num_epochs=10, model_name=args.model,
                                encoder_weights_path=best_weights, run_dir=run_dir)
    else:
        print("\n[3/4] ⏩ NLP training skipped with --skip-nlp")

    plot_file = plot_experiment(cv_history, nlp_history, run_dir, args.model)
    total_time = datetime.now() - start_time

    metrics = {
        "run_name": run_name,
        "model_name": args.model,
        "parameters": vars(args),
        "config": cv_history.get('config'),
        "git_commit": git_commit_hash(),
        "split_md5": split_hashes(),
        "split_md5_before_run": split_md5_before,
        "split_rebuilt": bool(args.rebuild_split),
        "weights_path": best_weights,
        "duration": str(total_time),
        "cv_metrics": cv_history,
        "nlp_metrics": nlp_history,
        "optimal_thresholds": thresholds
    }

    with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)

    summary_txt = f"""======================================================
Report: {run_name} | MODEL: {args.model.upper()}
Time: {total_time}
======================================================
Hold-out Test AUROC (10% Unseen): {cv_history.get('final_test_auroc'):.4f}
Best Validation AUROC:       {max(cv_history['val_auroc']):.4f}
Plot: {plot_file}
======================================================
"""
    with open(os.path.join(run_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(summary_txt)

    if not args.no_promote and not args.limit:
        maybe_promote(run_dir, args.model, cv_history['best_val_auroc'],
                      test_auroc=cv_history.get('final_test_auroc'),
                      img_size=(cv_history.get('config') or {}).get('img_size', 256),
                      thresholds=thresholds)

    print("\n" + summary_txt)
    print(f"🎉 COMPLETED! All artifacts in directory: {run_dir}")


if __name__ == "__main__":
    main()
