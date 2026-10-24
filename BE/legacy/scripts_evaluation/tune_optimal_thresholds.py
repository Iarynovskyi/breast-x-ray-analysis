import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from mediscan.models.classifier import MIMICModel
from mediscan.data.dataset import MIMICDataset
from mediscan.data.transforms import get_transforms
from mediscan.data.labels import load_and_clean_labels

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]

UKR_LABELS = [
    'Ателектаз', 'Кардіомегалія', 'Консолідація', 'Набряк',
    'Середостіння', 'Перелом', 'Ураження', 'Затемнення',
    'Здоровий', 'Випіт', 'Інші плевр.', 'Пневмонія',
    'Пневмоторакс', 'Пристрої'
]


def optimize_and_evaluate(model_name='convnext_tiny', weights_file='strict_curriculum_weights.pth'):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n{'=' * 90}")
    print(f"🔬 СІТКОВИЙ ПОШУК ІДЕАЛЬНИХ ПОРОГІВ (GRID SEARCH) ДЛЯ {model_name.upper()}")
    print(f"{'=' * 90}")

    # 1. Завантаження моделі
    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
    weights_path = os.path.join(project_root, 'weights', weights_file)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device).eval()

    # 2. Збір ймовірностей на валідаційному сеті (Val)
    val_csv = os.path.join(project_root, 'data', 'strict_val.csv')
    val_df = load_and_clean_labels(pd.read_csv(val_csv))
    is_xrv = (model_name == 'xrv_densenet121')
    val_dataset = MIMICDataset(val_df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=is_xrv))
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    print(f"Збираємо передбачення на Val-сеті ({len(val_df)} фото)...")
    val_labels, val_preds = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images.to(device))
            val_labels.append(labels.numpy())
            val_preds.append(torch.sigmoid(outputs).cpu().numpy())

    y_val_true = np.vstack(val_labels)
    y_val_prob = np.vstack(val_preds)

    # 3. Grid Search по сітці порогів від 0.15 до 0.85
    threshold_grid = np.linspace(0.15, 0.85, 141)  # крок 0.005
    best_thresholds = {}

    print("\n🔍 Запуск перебору варіантів по кожній патології...")
    print(f"{'Патологія':<26} | {'Оптимальний поріг':<18} | {'Best F1-Score':<13} | {'Чутливість (Recall)':<20} | {'Точність (Precision)'}")
    print("-" * 105)

    for i, disease in enumerate(ALL_LABELS):
        mask = (y_val_true[:, i] != -1)
        yt = y_val_true[mask, i]
        yp = y_val_prob[mask, i]

        best_score = -1.0
        best_t = 0.50
        best_sens, best_prec = 0.0, 0.0

        for t in threshold_grid:
            pred_bin = (yp >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt, pred_bin, labels=[0, 1]).ravel()

            sens = tp / (tp + fn + 1e-8)
            prec = tp / (tp + fp + 1e-8)

            if disease == 'No Finding':
                # Для здорових шукаємо баланс, але ставимо умову:
                # точність має бути високою, а поріг не нижче 35%
                if t < 0.35:
                    continue
                score = (2 * prec * sens) / (prec + sens + 1e-8)
            else:
                # F1-score: ідеальний баланс між максимумом попадань і мінімумом промахів
                score = (2 * prec * sens) / (prec + sens + 1e-8)

            if score > best_score:
                best_score = score
                best_t = t
                best_sens = sens
                best_prec = prec

        best_thresholds[disease] = round(float(best_t), 4)
        print(f"{disease:<26} | {best_t * 100:>6.1f}%            | {best_score:>10.3f}   | {best_sens * 100:>16.1f}%   | {best_prec * 100:>16.1f}%")

    # Зберігаємо новий optimal_thresholds.json
    out_json = os.path.join(project_root, 'data', 'optimal_thresholds.json')
    with open(out_json, 'w') as f:
        json.dump(best_thresholds, f, indent=4)
    print(f"\n💾 Нові відкалібровані пороги збережено у: {out_json}")

    # 4. Фінальний контроль на Hold-out Test (5296 незнайомих фото)
    print(f"\n{'=' * 90}")
    print("📈 ТЕСТУВАННЯ НОВИХ ПОРОГІВ НА СЛІПОМУ TEST-СЕТІ (5 296 ФОТО)...")
    print(f"{'=' * 90}")

    test_csv = os.path.join(project_root, 'data', 'strict_test.csv')
    test_df = load_and_clean_labels(pd.read_csv(test_csv))
    test_dataset = MIMICDataset(test_df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=is_xrv))
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    test_labels, test_preds = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            test_labels.append(labels.numpy())
            test_preds.append(torch.sigmoid(outputs).cpu().numpy())

    y_test_true = np.vstack(test_labels)
    y_test_prob = np.vstack(test_preds)

    # Розрахунок матриці 14x14
    y_test_pred_bin = np.zeros_like(y_test_prob)
    for i, disease in enumerate(ALL_LABELS):
        th = best_thresholds[disease]
        y_test_pred_bin[:, i] = (y_test_prob[:, i] >= th).astype(int)

    n_classes = len(ALL_LABELS)
    matrix = np.zeros((n_classes, n_classes))

    for i in range(n_classes):
        pos_mask = (y_test_true[:, i] == 1)
        total_pos = np.sum(pos_mask)
        if total_pos > 0:
            for j in range(n_classes):
                matrix[i, j] = np.sum(y_test_pred_bin[pos_mask, j] == 1) / total_pos * 100

    # Побудова оновленої матриці
    plt.figure(figsize=(13, 10), dpi=300)
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=UKR_LABELS,
        yticklabels=UKR_LABELS,
        cbar_kws={'label': 'Відсоток передбачення (%)'}
    )
    plt.title(f"Оптимізована матриця перехресних патологій ({model_name.upper()})\n(Максимізація влучань F1-Score на Val-сеті)", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Передбачено моделлю (ШІ)", fontsize=11, fontweight='bold')
    plt.ylabel("Реальний діагноз пацієнта (Лікарі)", fontsize=11, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    out_img = os.path.join(project_root, 'data', 'multilabel_confusion_matrix.png')
    plt.savefig(out_img, dpi=300)
    plt.close()
    print(f"🎉 Оновлена графічна матриця збережена у:\n👉 {out_img}")


if __name__ == "__main__":
    optimize_and_evaluate(model_name='convnext_tiny')