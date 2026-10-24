import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

from mediscan.models.classifier import MIMICDenseNet
from mediscan.data.dataset import MIMICDataset
from mediscan.data.transforms import get_transforms
from main_legacy import preprocess_labels

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


def run_mass_blind_test():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = os.path.join(project_root, 'data', 'blind_100_labels.csv')
    df = pd.read_csv(csv_path)
    df = preprocess_labels(df)

    existing_files = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = df[existing_files].copy()
    print(f"Find {len(df)} photos for blind test (out of 100)")

    dataset = MIMICDataset(df, image_dir=project_root, transform=get_transforms(is_train=False))
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    model = MIMICDenseNet(num_classes=14, pretrained=False)
    weights_path = os.path.join(project_root, 'weights', 'curriculum_weights.pth')
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs).cpu().numpy()

            all_labels.append(labels.numpy())
            all_preds.append(probs)

    all_labels = np.vstack(all_labels)
    all_preds = np.vstack(all_preds)

    print("\nResults:")
    auroc_scores = []

    for i, disease in enumerate(ALL_LABELS):
        y_true = all_labels[:, i]
        y_probs = all_preds[:, i]

        if len(np.unique(y_true)) > 1:
            score = roc_auc_score(y_true, y_probs)
            auroc_scores.append(score)
            print(f" {disease:<28}: AUROC = {score:.4f}")
        else:
            print(f" {disease:<28}: AUROC = N/A (only one class present)")

    real_mean_auroc = np.mean(auroc_scores)
    print("-" * 50)
    print(f"Middle AUROC: {real_mean_auroc:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    run_mass_blind_test()