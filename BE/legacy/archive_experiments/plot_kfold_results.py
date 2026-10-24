import os
import sys
import json
import matplotlib.pyplot as plt
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir

def plot_kfold():
    json_path = os.path.join(project_root, 'data', 'kfold_history.json')
    if not os.path.exists(json_path):
        print(f"❌ Файл {json_path} не знайдено! Спочатку запусти train_kfold_cv.py")
        return

    with open(json_path, 'r') as f:
        history = json.load(f)

    folds = [f"Фолд {i+1}" for i in range(len(history['fold_auroc']))]
    auroc_scores = history['fold_auroc']
    mean_auroc = history.get('final_kfold_auroc', np.mean(auroc_scores))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    plt.style.use('seaborn-v0_8-paper' if 'seaborn-v0_8-paper' in plt.style.available else 'default')

    # 1. Стовпчаста діаграма AUROC по фолдах
    bars = ax1.bar(folds, auroc_scores, color='dodgerblue', edgecolor='navy', alpha=0.85)
    ax1.axhline(y=mean_auroc, color='red', linestyle='--', linewidth=2, label=f'Середній AUROC ({mean_auroc:.4f})')
    ax1.set_ylim(0.50, 0.85)
    ax1.set_ylabel('Mean AUROC')
    ax1.set_title('Якість розпізнавання (AUROC) по 5 фолдах', fontweight='bold')
    ax1.grid(axis='y', linestyle=':', alpha=0.6)
    ax1.legend(loc='lower right')

    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.4f}',
                 ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 2. Помилка Loss (Train vs Val) по фолдах
    x = np.arange(len(folds))
    width = 0.35

    ax2.bar(x - width/2, history['avg_train_loss'], width, label='Train Loss', color='crimson', alpha=0.8)
    ax2.bar(x + width/2, history['avg_val_loss'], width, label='Val Loss', color='darkred', alpha=0.8)

    ax2.set_ylabel('Loss')
    ax2.set_title('Порівняння Помилки (Train vs Val) по фолдах', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(folds)
    ax2.set_ylim(0, 0.9)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)
    ax2.legend()

    plt.suptitle('Результати 5-Fold Крос-Валідації (Чесна оцінка без витоку даних)', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    out_img = os.path.join(project_root, 'data', 'plots', 'kfold_cross_validation_results.png')
    os.makedirs(os.path.dirname(out_img), exist_ok=True)
    plt.savefig(out_img, dpi=300, bbox_inches='tight')
    print(f"✅ Графік 5-Fold Крос-Валідації збережено у: {out_img}")

if __name__ == "__main__":
    plot_kfold()