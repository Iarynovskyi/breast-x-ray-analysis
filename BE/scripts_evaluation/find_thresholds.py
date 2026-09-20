import os
import sys
import torch
import numpy as np
import json
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from main import MIMICDataset, get_transforms, load_and_clean_labels
from cv_model import MIMICModel

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


def find_optimal_thresholds(model_name='xrv_densenet121'):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n[2/4] ⚖️ КАЛІБРУВАННЯ ПОРОГІВ (Youden's J) ДЛЯ {model_name.upper()}...")

    # ❗ КАЛІБРУЄМО ПО ВСІЙ БАЗІ, ЩОБ ГАРАНТУВАТИ ДОСТАТНЮ КІЛЬКІСТЬ ХВОРИХ
    csv_path = os.path.join(project_root, 'data', 'strict_val.csv')
    df = pd.read_csv(csv_path)
    existing = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = load_and_clean_labels(df[existing].copy())

    is_xrv = (model_name == 'xrv_densenet121')
    dataset = MIMICDataset(df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=is_xrv))
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
    weights_path = os.path.join(project_root, 'weights', 'strict_curriculum_weights.pth')
    missing, unexpected = model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True), strict=False)
    assert not missing and not unexpected, f"Ваги завантажились неправильно! missing={missing}, unexpected={unexpected}"
    model.to(device).eval()

    print(f"Збираємо передбачення для {len(df)} фотографій...")
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            all_labels.append(labels.numpy())
            all_preds.append(torch.sigmoid(outputs).cpu().numpy())

    all_labels = np.vstack(all_labels)
    all_preds = np.vstack(all_preds)

    print("\n--- Розраховані гармонійні пороги (Youden's J Statistic) ---")
    optimal_thresholds = {}

    for i, disease in enumerate(ALL_LABELS):
        mask = (all_labels[:, i] != -1)
        y_true = all_labels[mask, i]
        y_probs = all_preds[mask, i]

        if len(np.unique(y_true)) <= 1:
            optimal_thresholds[disease] = 0.50
            continue

        fpr, tpr, thresholds_roc = roc_curve(y_true, y_probs)
        j_scores = tpr - fpr

        best_idx = np.argmax(j_scores)
        best_thresh = float(thresholds_roc[best_idx])

        # БЕЗ ЖОРСТКИХ ОБМЕЖЕНЬ! Тільки захист від повного нуля або одиниці.
        best_thresh = float(np.clip(best_thresh, 0.05, 0.95))
        optimal_thresholds[disease] = round(best_thresh, 4)

        print(f" {disease:<28}: Поріг = {best_thresh * 100:>4.1f}%")

    json_path = os.path.join(project_root, 'data', 'optimal_thresholds.json')
    with open(json_path, 'w') as f:
        json.dump(optimal_thresholds, f, indent=4)

    print(f"\n✅ Ідеальні пороги збережено у {json_path}")
    return optimal_thresholds


if __name__ == "__main__":
    find_optimal_thresholds(model_name='xrv_densenet121')