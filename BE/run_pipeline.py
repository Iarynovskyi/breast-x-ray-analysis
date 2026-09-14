# import os
# import sys
# import json
# import matplotlib.pyplot as plt
# import numpy as np
# from datetime import datetime
#
# # Імпортуємо кроки
# from scripts_data_prep.build_curriculum_strict import build_strict_curriculum
# # from scripts_training.train_curriculum_strict import train_strict
# from scripts_training.train_asl import train_asl
# from scripts_evaluation.find_thresholds import find_optimal_thresholds
# from scripts_training.train_custom_nlp import train_nlp
#
# # Налаштування стилю під університетський формат
# plt.rcParams['font.family'] = 'DejaVu Sans'
# plt.rcParams['font.size'] = 10
#
#
# def get_next_run_dir(base_dir="data/experiments"):
#     os.makedirs(base_dir, exist_ok=True)
#     existing_runs = [d for d in os.listdir(base_dir) if d.startswith("run_")]
#     run_numbers = [int(d.split("_")[1]) for d in existing_runs if d.split("_")[1].isdigit()]
#     next_num = max(run_numbers, default=0) + 1
#     run_name = f"run_{next_num:03d}"
#     run_dir = os.path.join(base_dir, run_name)
#     os.makedirs(run_dir, exist_ok=True)
#     return run_name, run_dir
#
#
# def plot_experiment(cv_history, nlp_history, run_dir):
#     fig = plt.figure(figsize=(14, 9), dpi=300)
#
#     # ВЕРХНІЙ ЛІВИЙ: Loss CV
#     ax1 = plt.subplot2grid((2, 2), (0, 0))
#     epochs_cv = list(range(1, len(cv_history['train_loss']) + 1))
#     ax1.plot(epochs_cv, cv_history['train_loss'], color='blue', label='Train Loss', linewidth=1.8)
#     ax1.plot(epochs_cv, cv_history['val_loss'], color='orange', label='Validation Loss', linewidth=1.8)
#     ax1.set_title('Графік втрат (Loss): CV Модель (DenseNet-121)', fontsize=11, fontweight='bold')
#     ax1.set_xlabel('Епохи')
#     ax1.set_ylabel('BCE Loss')
#     ax1.grid(True, linestyle='-', alpha=0.3)
#     ax1.legend(loc='upper right')
#
#     # ВЕРХНІЙ ПРАВИЙ: Loss NLP
#     ax2 = plt.subplot2grid((2, 2), (0, 1))
#     epochs_nlp = list(range(1, len(nlp_history['train_loss']) + 1))
#     ax2.plot(epochs_nlp, nlp_history['train_loss'], color='blue', label='Train Loss', linewidth=1.8)
#     ax2.plot(epochs_nlp, nlp_history['val_loss'], color='orange', label='Validation Loss', linewidth=1.8)
#     ax2.set_title('Графік втрат (Loss): NLP Модель (LSTM Scribe)', fontsize=11, fontweight='bold')
#     ax2.set_xlabel('Епохи')
#     ax2.set_ylabel('Cross-Entropy Loss')
#     ax2.grid(True, linestyle='-', alpha=0.3)
#     ax2.legend(loc='upper right')
#
#     # НИЖНІЙ: AUROC + Фази + Фінальний Тест
#     ax3 = plt.subplot2grid((2, 2), (1, 0), colspan=2)
#     ax3.plot(epochs_cv, cv_history['val_auroc'], color='blue', marker='o', label='Валідація (10% Clean Val)',
#              linewidth=2)
#
#     # Золота зірочка фінального тесту
#     test_score = cv_history.get('final_test_auroc', 0.0)
#     ax3.plot(epochs_cv[-1], test_score, '*', color='gold', markersize=16, markeredgecolor='black',
#              label=f'Фінальний Hold-out TEST (10% Unseen): {test_score:.4f}')
#
#     # Вертикальні роздільники фаз
#     # for phase_step in [3.5, 6.5, 9.5]:
#     #     ax3.axvline(x=phase_step, color='gray', linestyle=':', linewidth=1.5)
#
#     ax3.set_title('Динаміка якості за етапами Curriculum Learning та Фінальний контроль', fontsize=11,
#                   fontweight='bold')
#     ax3.set_xlabel('Епохи навчання')
#     ax3.set_ylabel('Mean AUROC')
#     ax3.set_ylim(0.50, 1.0)
#     ax3.grid(True, linestyle='-', alpha=0.3)
#     ax3.legend(loc='lower right')
#
#     plt.tight_layout()
#     plot_path = os.path.join(run_dir, 'training_evaluation_plot.png')
#     plt.savefig(plot_path, dpi=300)
#     plt.close()
#     return plot_path
#
#
# def main():
#     print("=" * 70)
#     print("🚀 СТАРТ ЕКСПЕРИМЕНТАЛЬНОГО ПАЙПЛАЙНУ (MLOps PIPELINE)")
#     print("=" * 70)
#
#     run_name, run_dir = get_next_run_dir()
#     print(f"📁 Новий запуск зареєстровано як: {run_name}")
#     print(f"📂 Результати будуть збережені у: {run_dir}")
#
#     start_time = datetime.now()
#
#     # Крок 0: Підготовка даних 80/10/10
#     build_strict_curriculum()
#
#     # Крок 1: Навчання CV
#     # cv_history = train_strict(epochs_per_phase=3)
#     cv_history = train_asl(num_epochs=12)
#
#     # Крок 2: Пошук порогів
#     thresholds = find_optimal_thresholds()
#
#     # Крок 3: Навчання NLP
#     nlp_history = train_nlp(num_epochs=10)
#
#     # Крок 4: Побудова графіків
#     print("\n[4/4] 📊 Побудова наукового графіка...")
#     plot_file = plot_experiment(cv_history, nlp_history, run_dir)
#
#     total_time = datetime.now() - start_time
#
#     # Крок 5: Збереження повного звіту
#     metrics = {
#         "run_name": run_name,
#         "timestamp": str(datetime.now()),
#         "duration": str(total_time),
#         "cv_metrics": cv_history,
#         "nlp_metrics": nlp_history,
#         "optimal_thresholds": thresholds
#     }
#
#     with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
#         json.dump(metrics, f, indent=4)
#
#     summary_txt = f"""======================================================
# ЗВІТ ЕКСПЕРИМЕНТУ: {run_name}
# Час виконання: {total_time}
# ======================================================
# 1. Комп'ютерний зір (DenseNet121):
#    - Фінальний Hold-out Test AUROC (10% Unseen): {cv_history.get('final_test_auroc'):.4f}
#    - Найкращий Validation AUROC: {max(cv_history['val_auroc']):.4f}
#
# 2. Мовна модель (LSTM Medical Scribe):
#    - Початковий Loss: {nlp_history['train_loss'][0]:.4f}
#    - Фінальний Loss:   {nlp_history['train_loss'][-1]:.4f}
#
# 3. Графік: збережено у {plot_file}
# ======================================================
# """
#     with open(os.path.join(run_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
#         f.write(summary_txt)
#
#     print("\n" + summary_txt)
#     print(f"🎉 ПАЙПЛАЙН УСПІШНО ЗАВЕРШЕНО! Усі артефакти у папці: {run_dir}")
#
#
# if __name__ == "__main__":
#     main()

import os
import sys
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

from scripts_data_prep.build_curriculum_strict import build_strict_curriculum
from scripts_training.train_asl import train_asl
from scripts_evaluation.find_thresholds import find_optimal_thresholds
from scripts_training.train_custom_nlp import train_nlp

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10


def get_experiment_dir(model_name, base_dir="data/experiments"):
    os.makedirs(base_dir, exist_ok=True)
    # Шукаємо існуючі папки саме для цієї моделі (напр. densenet121_run_001)
    prefix = f"{model_name}"
    existing_runs = [d for d in os.listdir(base_dir) if d.startswith(prefix)]

    run_numbers = []
    for d in existing_runs:
        try:
            num = int(d.split("_")[-1])
            run_numbers.append(num)
        except ValueError:
            continue

    next_num = max(run_numbers, default=0) + 1
    run_name = f"{prefix}_run_{next_num:03d}"
    run_dir = os.path.join(base_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    return run_name, run_dir


def plot_experiment(cv_history, nlp_history, run_dir, model_name):
    if nlp_history is None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), dpi=300)
        epochs_cv = list(range(1, len(cv_history['train_loss']) + 1))

        ax1.plot(epochs_cv, cv_history['train_loss'], color='blue', label='Train Loss')
        ax1.plot(epochs_cv, cv_history['val_loss'], color='orange', label='Val Loss')
        ax1.set_title(f'Втрати (Loss): {model_name}', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(epochs_cv, cv_history['val_auroc'], marker='o', color='dodgerblue', label='Val AUROC')
        test_score = cv_history.get('final_test_auroc', 0.0)
        ax2.plot(epochs_cv[-1], test_score, '*', color='gold', markersize=16, markeredgecolor='black',
                 label=f'Test AUROC: {test_score:.4f}')
        ax2.set_title(f'Якість AUROC (Hold-out Test): {model_name}', fontweight='bold')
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
        ax3.set_title(f'Якість AUROC ({model_name}) та Фінальний контроль', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

    plt.tight_layout()
    plot_path = os.path.join(run_dir, 'training_evaluation_plot.png')
    plt.savefig(plot_path, dpi=300)
    plt.close()
    return plot_path


def main():
    parser = argparse.ArgumentParser(description="MediScan AI Master Pipeline")
    parser.add_argument('--model', type=str, default='densenet121',
                        choices=['densenet121', 'resnet50', 'efficientnet_b0'], help="Архітектура моделі")
    parser.add_argument('--epochs', type=int, default=12, help="Кількість епох для CV")
    parser.add_argument('--batch-size', type=int, default=16, help="Розмір батчу")
    parser.add_argument('--lr', type=float, default=1e-4, help="Learning Rate")
    parser.add_argument('--skip-nlp', action='store_true', help="Пропустити навчання NLP (тільки CV)")
    parser.add_argument('--skip-data-prep', action='store_true', help="Не перерозбивати датасет заново")
    args = parser.parse_args()

    print("=" * 70)
    print(f"🚀 СТАРТ ПАЙПЛАЙНУ: МОДЕЛЬ {args.model.upper()}")
    print("=" * 70)

    run_name, run_dir = get_experiment_dir(args.model)
    print(f"📁 Назва запуску: {run_name} | Папка: {run_dir}")
    start_time = datetime.now()

    if not args.skip_data_prep:
        build_strict_curriculum()

    cv_history = train_asl(
        model_name=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )

    thresholds = find_optimal_thresholds(model_name=args.model)

    nlp_history = None
    if not args.skip_nlp:
        nlp_history = train_nlp(num_epochs=10, model_name=args.model)
    else:
        print("\n[3/4] ⏩ Навчання NLP пропущено за прапорцем --skip-nlp")

    plot_file = plot_experiment(cv_history, nlp_history, run_dir, args.model)
    total_time = datetime.now() - start_time

    metrics = {
        "run_name": run_name,
        "model_name": args.model,
        "parameters": vars(args),
        "duration": str(total_time),
        "cv_metrics": cv_history,
        "nlp_metrics": nlp_history,
        "optimal_thresholds": thresholds
    }

    with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)

    summary_txt = f"""======================================================
ЗВІТ: {run_name} | МОДЕЛЬ: {args.model.upper()}
Час: {total_time}
======================================================
Hold-out Test AUROC (10% Unseen): {cv_history.get('final_test_auroc'):.4f}
Найкращий Validation AUROC:       {max(cv_history['val_auroc']):.4f}
Графік: {plot_file}
======================================================
"""
    with open(os.path.join(run_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(summary_txt)

    print("\n" + summary_txt)
    print(f"🎉 ЗАВЕРШЕНО! Усі артефакти у папці: {run_dir}")


if __name__ == "__main__":
    main()