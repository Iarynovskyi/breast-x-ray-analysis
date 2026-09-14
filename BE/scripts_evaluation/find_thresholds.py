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

from main import MIMICDataset, get_transforms, preprocess_labels
from cv_model import MIMICModel

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


def find_optimal_thresholds(model_name='densenet121'):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n[2/4] (Youden's J) {model_name.upper()}")

    val_csv = os.path.join(project_root, 'data', 'strict_val.csv')
    val_df = preprocess_labels(pd.read_csv(val_csv))
    val_dataset = MIMICDataset(val_df, image_dir=project_root, transform=get_transforms(is_train=False))
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
    weights_path = os.path.join(project_root, 'weights', 'strict_curriculum_weights.pth')

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"File foundг {weights_path}")

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device).eval()

    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            all_labels.append(labels.numpy())
            all_preds.append(torch.sigmoid(model(images.to(device))).cpu().numpy())

    all_labels, all_preds = np.vstack(all_labels), np.vstack(all_preds)
    optimal_thresholds = {}

    for i, disease in enumerate(ALL_LABELS):
        y_true = all_labels[:, i]
        y_probs = all_preds[:, i]

        if len(np.unique(y_true)) <= 1:
            optimal_thresholds[disease] = 0.50
            continue

        fpr, tpr, thresholds_roc = roc_curve(y_true, y_probs)
        j_scores = tpr - fpr

        best_idx = np.argmax(j_scores)
        best_threshold = thresholds_roc[best_idx]

        best_threshold = float(np.clip(best_threshold, 0.15, 0.70))
        optimal_thresholds[disease] = round(best_threshold, 4)
        print(f" {disease:<28}: Threshold = {best_threshold * 100:>4.1f}%")

    json_path = os.path.join(project_root, 'data', 'optimal_thresholds.json')
    with open(json_path, 'w') as f:
        json.dump(optimal_thresholds, f, indent=4)

    print("Saved to data/optimal_thresholds.json")
    return optimal_thresholds


if __name__ == "__main__":
    find_optimal_thresholds(model_name='resnet50')