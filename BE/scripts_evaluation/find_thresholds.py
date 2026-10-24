import os
import sys
import torch
import numpy as np
import json
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, precision_recall_curve

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from main import MIMICDataset, get_transforms, load_and_clean_labels, masked_auroc_per_class
from cv_model import MIMICModel

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


def find_optimal_thresholds(model_name, weights_path, out_path, limit=None):
    """
    Пороги за Youden (No Finding: F0.5, >=0.35) на strict_val для конкретних ваг.
    Пише out_path (зазвичай run_dir/thresholds.json). Спільний data/optimal_thresholds.json
    більше не перезаписується. Повертає (thresholds, val_macro_auroc).
    """
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n[2/4] ⚖️ КАЛІБРУВАННЯ ПОРОГІВ (Youden's J) ДЛЯ {model_name.upper()} <- {weights_path}")

    csv_path = os.path.join(project_root, 'data', 'strict_val.csv')
    df = pd.read_csv(csv_path)
    existing = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = load_and_clean_labels(df[existing].copy())
    if limit:
        df = df.head(limit).copy()

    is_xrv = (model_name == 'xrv_densenet121')
    dataset = MIMICDataset(df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=is_xrv))
    num_workers = 2 if sys.platform == 'win32' else 4
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=num_workers)

    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True), strict=True)
    model.to(device).eval()

    print(f"Збираємо передбачення для {len(df)} фотографій валідації...")
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            all_labels.append(labels.numpy())
            all_preds.append(torch.sigmoid(outputs).cpu().numpy())

    all_labels = np.vstack(all_labels)
    all_preds = np.vstack(all_preds)

    print("\n--- Розраховані чесні пороги ---")
    optimal_thresholds = {}

    for i, disease in enumerate(ALL_LABELS):
        mask = (all_labels[:, i] != -1)
        y_true = all_labels[mask, i]
        y_probs = all_preds[mask, i]

        if len(np.unique(y_true)) <= 1:
            optimal_thresholds[disease] = 0.50
            continue

        if disease == 'No Finding':
            # ЄДИНЕ ШТУЧНЕ ОБМЕЖЕННЯ:
            # Для "Здоровий" оптимізуємо точність і ставимо клінічну підлогу не менше 35%
            precision, recall, thresholds_pr = precision_recall_curve(y_true, y_probs)
            f_scores = (1 + 0.5**2) * (precision * recall) / ((0.5**2 * precision) + recall + 1e-8)
            best_idx = np.argmax(f_scores[:-1])
            best_thresh = float(thresholds_pr[best_idx])
            best_thresh = float(np.clip(best_thresh, 0.35, 0.95))
            tag = " [Клінічний захист >= 35%]"
        else:
            # 100% ЧИСТА МАТЕМАТИКА (YOUDEN'S J): скільки дасть формула, стільки й буде!
            fpr, tpr, thresholds_roc = roc_curve(y_true, y_probs)
            j_scores = tpr - fpr
            best_idx = np.argmax(j_scores)
            best_thresh = float(thresholds_roc[best_idx])
            # Лише технічний захист від крайнощів 0% і 100%
            best_thresh = float(np.clip(best_thresh, 0.01, 0.99))
            tag = ""

        optimal_thresholds[disease] = round(best_thresh, 4)
        print(f" {disease:<28}: Поріг = {best_thresh * 100:>4.1f}%{tag}")

    per_class = masked_auroc_per_class(all_labels, all_preds, ALL_LABELS)
    scores = [v for v in per_class.values() if v is not None]
    val_auroc = float(np.mean(scores)) if scores else float('nan')

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(optimal_thresholds, f, indent=4)

    print(f"\n✅ Пороги збережено у {out_path} (val macro AUROC = {val_auroc:.4f})")
    return optimal_thresholds, val_auroc


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    find_optimal_thresholds(a.model, a.weights, a.out, limit=a.limit)