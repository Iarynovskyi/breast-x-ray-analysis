import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader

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


def generate_multilabel_confusion_matrix(model_name='convnext_tiny', weights_file='strict_curriculum_weights.pth'):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📊 ГЕНЕРАЦІЯ МАТРИЦІ ПЕРЕХРЕСНИХ ПОМИЛОК ДЛЯ {model_name.upper()}...")

    # 1. Завантаження даних
    test_csv = os.path.join(project_root, 'data', 'strict_test.csv')
    test_df = load_and_clean_labels(pd.read_csv(test_csv))
    is_xrv = (model_name == 'xrv_densenet121')
    dataset = MIMICDataset(test_df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=is_xrv))
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    # 2. Завантаження порогів
    thresh_path = os.path.join(project_root, 'data', 'optimal_thresholds.json')
    with open(thresh_path, 'r') as f:
        thresholds = json.load(f)

    # 3. Завантаження моделі
    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
    weights_path = os.path.join(project_root, 'weights', weights_file)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device).eval()

    print(f"Збір прогнозів для {len(test_df)} тестових пацієнтів...")
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            all_labels.append(labels.numpy())
            all_preds.append(torch.sigmoid(outputs).cpu().numpy())

    y_true = np.vstack(all_labels)
    y_prob = np.vstack(all_preds)

    # Застосовуємо пороги для бінарного висновку (0 або 1)
    y_pred = np.zeros_like(y_prob)
    for i, disease in enumerate(ALL_LABELS):
        th = thresholds.get(disease, 0.5)
        y_pred[:, i] = (y_prob[:, i] >= th).astype(int)

    # 4. Розрахунок нормованої матриці ко-окурентних помилок 14x14
    n_classes = len(ALL_LABELS)
    matrix = np.zeros((n_classes, n_classes))

    for i in range(n_classes):
        # Пацієнти, які реально мають хворобу i (виключаємо -1)
        pos_mask = (y_true[:, i] == 1)
        total_pos = np.sum(pos_mask)

        if total_pos > 0:
            # Скільки разів модель передбачила хворобу j для цих пацієнтів
            for j in range(n_classes):
                matrix[i, j] = np.sum(y_pred[pos_mask, j] == 1) / total_pos * 100

    # 5. Малюємо красиву теплову карту
    plt.figure(figsize=(13, 10), dpi=300)
    sns.set_theme(style="white")

    ax = sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=UKR_LABELS,
        yticklabels=UKR_LABELS,
        cbar_kws={'label': 'Відсоток передбачення (%)'}
    )

    plt.title(
        f"Матриця перехресних патологій та помилок ({model_name.upper()})\n(Діагональ = Чутливість / Поза діагоналлю = Перехресні спрацювання)",
        fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Передбачено моделлю (ШІ)", fontsize=11, fontweight='bold')
    plt.ylabel("Реальний діагноз пацієнта (Лікарі)", fontsize=11, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    out_path = os.path.join(project_root, 'data', 'multilabel_confusion_matrix.png')
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"\n✅ Матрицю успішно створено і збережено у:\n👉 {out_path}")


if __name__ == "__main__":
    generate_multilabel_confusion_matrix(model_name='convnext_tiny')