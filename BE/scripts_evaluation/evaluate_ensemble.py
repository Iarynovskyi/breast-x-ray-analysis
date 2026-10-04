import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from cv_model import MIMICModel
from main import MIMICDataset, get_transforms, load_and_clean_labels, masked_auroc_per_class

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


def evaluate_ensemble():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("=" * 80)
    print("🤝 АНСАМБЛЬНЕ ТЕСТУВАННЯ: CONVNEXT_TINY (65%) + DENSENET121 (35%)")
    print(f"Пристрій: {device}")
    print("=" * 80)

    # 1. Завантажуємо Модель 1 (ConvNeXt-Tiny)
    print("\n1️⃣ Завантаження ConvNeXt-Tiny (106 MB)...")
    model_conv = MIMICModel(model_name='convnext_tiny', num_classes=14, pretrained=False)
    weights_conv = os.path.join(project_root, 'weights', 'strict_curriculum_weights.pth')
    model_conv.load_state_dict(torch.load(weights_conv, map_location=device, weights_only=True))
    model_conv.to(device).eval()

    # 2. Завантажуємо Модель 2 (XRV DenseNet-121)
    print("2️⃣ Завантаження XRV DenseNet-121 (27 MB)...")
    model_dense = MIMICModel(model_name='xrv_densenet121', num_classes=14, pretrained=False)
    weights_dense = os.path.join(project_root, 'weights', 'best_xrv_densenet121.pth')
    model_dense.load_state_dict(torch.load(weights_dense, map_location=device, weights_only=True), strict=False)
    model_dense.to(device).eval()

    # 3. Датасет для ConvNeXt (RGB + CLAHE)
    test_csv = os.path.join(project_root, 'data', 'strict_test.csv')
    test_df = load_and_clean_labels(pd.read_csv(test_csv))

    ds_conv = MIMICDataset(test_df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=False))
    ds_dense = MIMICDataset(test_df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=True))

    loader_conv = DataLoader(ds_conv, batch_size=32, shuffle=False)
    loader_dense = DataLoader(ds_dense, batch_size=32, shuffle=False)

    print(f"\nТестування консиліуму на {len(test_df)} незнайомих пацієнтах...")

    preds_conv, preds_dense, labels_all = [], [], []

    # Отримуємо передбачення ConvNeXt
    print("• Обробка через ConvNeXt-Tiny...")
    with torch.no_grad():
        for images, labels in loader_conv:
            outputs = model_conv(images.to(device))
            preds_conv.append(torch.sigmoid(outputs).cpu().numpy())
            labels_all.append(labels.numpy())

    # Отримуємо передбачення DenseNet
    print("• Обробка через DenseNet-121...")
    with torch.no_grad():
        for images, _ in loader_dense:
            outputs = model_dense(images.to(device))
            preds_dense.append(torch.sigmoid(outputs).cpu().numpy())

    y_conv = np.vstack(preds_conv)
    y_dense = np.vstack(preds_dense)
    y_true = np.vstack(labels_all)

    # 4. ОБ'ЄДНАННЯ (АНСАМБЛЬ)
    w_conv = 0.65
    w_dense = 0.35
    y_ensemble = (w_conv * y_conv) + (w_dense * y_dense)

    # Розрахунок метрик
    auroc_conv = masked_auroc_per_class(y_true, y_conv, ALL_LABELS)
    auroc_dense = masked_auroc_per_class(y_true, y_dense, ALL_LABELS)
    auroc_ens = masked_auroc_per_class(y_true, y_ensemble, ALL_LABELS)

    # 5. Вивід порівняльної таблиці
    print("\n" + "=" * 95)
    print(f"{'Патологія':<26} | {'ConvNeXt-Tiny':<15} | {'DenseNet-121':<15} | {'АНСАМБЛЬ (Консиліум)':<22}")
    print("-" * 95)

    scores_conv, scores_dense, scores_ens = [], [], []

    for disease in ALL_LABELS:
        sc_c = auroc_conv.get(disease, 0.0)
        sc_d = auroc_dense.get(disease, 0.0)
        sc_e = auroc_ens.get(disease, 0.0)

        scores_conv.append(sc_c)
        scores_dense.append(sc_d)
        scores_ens.append(sc_e)

        diff = sc_e - max(sc_c, sc_d)
        boost = f" (🟢 +{diff * 100:.1f}%)" if diff > 0.001 else ""

        print(f"{disease:<26} | {sc_c:>10.4f}      | {sc_d:>10.4f}      | {sc_e:>12.4f}{boost}")

    mean_c = np.mean(scores_conv)
    mean_d = np.mean(scores_dense)
    mean_e = np.mean(scores_ens)

    print("=" * 95)
    print(f"{'СЕРЕДНІЙ БАЛ (MACRO AUROC)':<26} | {mean_c:>10.4f}      | {mean_d:>10.4f}      | {mean_e:>12.4f} 🏆")
    print(f"{'ЗВАЖЕНИЙ БАЛ (WEIGHTED)':<26} | {roc_auc_score(y_true, y_conv, average='weighted'):>10.4f}      | {roc_auc_score(y_true, y_dense, average='weighted'):>10.4f}      | {roc_auc_score(y_true, y_ensemble, average='weighted'):>12.4f} 🌟")
    print("=" * 95)


if __name__ == "__main__":
    evaluate_ensemble()